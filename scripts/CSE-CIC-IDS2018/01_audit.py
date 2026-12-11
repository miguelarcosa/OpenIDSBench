#!/usr/bin/env python3
"""
OpenIDSBench - CSE-CIC-IDS2018 - Step 01: source audit.

Designed for the official "Processed Traffic Data for ML Algorithms" CSVs.

Key design choices
------------------
1. Raw files are never modified.
2. All files are processed in chunks; the ~6.5 GB corpus is never loaded at once.
3. The common benchmark feature schema is the intersection of columns across all
   ten daily CSVs, excluding:
       - Label
       - Timestamp
   Timestamp is retained in schema documentation but excluded from the model
   feature fingerprint because it is a temporal identifier and must not become a
   predictive feature in the benchmark.
4. Day-specific identifier/address columns (e.g. Flow ID, Src IP, Src Port,
   Dst IP in 20-Feb) are documented but excluded automatically because they are
   not present in every source.
5. Duplicate/conflict analysis uses a dual 64-bit deterministic row fingerprint
   over the common model feature vector. This gives a 128-bit composite key and
   allows an external-memory SQLite audit without holding the corpus in RAM.
6. Binary label mapping:
       BENIGN -> 0
       every other non-missing label -> 1
7. After successful completion, raw CSVs are changed to read-only (0444).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import os
import re
import sqlite3
import stat
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = "CSE-CIC-IDS2018"
LABEL_COL = "Label"
TIMESTAMP_COL = "Timestamp"
DEFAULT_CHUNK_SIZE = 100_000

DATE_RE = re.compile(r"(\d{2}-\d{2}-\d{4})")


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd

    raise RuntimeError("Could not locate OpenIDSBench project root.")


def source_date(path: Path) -> datetime:
    match = DATE_RE.search(path.name)
    if not match:
        return datetime.max
    return datetime.strptime(match.group(1), "%d-%m-%Y")


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def normalize_columns(columns) -> list[str]:
    return [str(c).strip() for c in columns]


def read_header(path: Path) -> list[str]:
    header = pd.read_csv(path, nrows=0)
    return normalize_columns(header.columns)


def binary_label(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NA, index=series.index, dtype="Int8")
    valid = s.notna()
    out.loc[valid] = (s.loc[valid].str.casefold() != "benign").astype("int8")
    return out


def numeric_feature_frame(chunk: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return a canonical float64 feature frame for stable cross-chunk hashing."""
    out = chunk[features].copy()

    for col in features:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    return out


def dual_fingerprint(features_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h1 = pd.util.hash_pandas_object(
        features_df,
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64, copy=False)

    h2 = pd.util.hash_pandas_object(
        features_df[features_df.columns[::-1]],
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64, copy=False)

    return (
        h1.view(np.int64),
        h2.view(np.int64),
    )


def open_db(path: Path) -> sqlite3.Connection:
    if path.exists():
        path.unlink()

    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-262144")
    conn.execute(
        """
        CREATE TABLE global_fp (
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            benign_count INTEGER NOT NULL DEFAULT 0,
            attack_count INTEGER NOT NULL DEFAULT 0,
            total_count INTEGER NOT NULL DEFAULT 0,
            source_mask INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (h1, h2)
        ) WITHOUT ROWID
        """
    )
    conn.execute(
        """
        CREATE TABLE local_fp (
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            benign_count INTEGER NOT NULL DEFAULT 0,
            attack_count INTEGER NOT NULL DEFAULT 0,
            total_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (h1, h2)
        ) WITHOUT ROWID
        """
    )
    return conn


GLOBAL_UPSERT = """
INSERT INTO global_fp (
    h1, h2, benign_count, attack_count, total_count, source_mask
)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(h1, h2) DO UPDATE SET
    benign_count = benign_count + excluded.benign_count,
    attack_count = attack_count + excluded.attack_count,
    total_count = total_count + excluded.total_count,
    source_mask = source_mask | excluded.source_mask
"""

LOCAL_UPSERT = """
INSERT INTO local_fp (
    h1, h2, benign_count, attack_count, total_count
)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(h1, h2) DO UPDATE SET
    benign_count = benign_count + excluded.benign_count,
    attack_count = attack_count + excluded.attack_count,
    total_count = total_count + excluded.total_count
"""


def aggregate_chunk_fingerprints(
    h1: np.ndarray,
    h2: np.ndarray,
    y_bin: pd.Series,
) -> pd.DataFrame:
    tmp = pd.DataFrame({
        "h1": h1,
        "h2": h2,
        "y": y_bin.to_numpy(dtype="int8", na_value=-1),
    })

    grouped_total = (
        tmp.groupby(["h1", "h2"], sort=False)
        .size()
        .rename("total_count")
        .reset_index()
    )

    valid = tmp[tmp["y"] >= 0]

    if valid.empty:
        grouped_total["benign_count"] = 0
        grouped_total["attack_count"] = 0
        return grouped_total

    label_counts = (
        valid.groupby(["h1", "h2", "y"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    if 0 not in label_counts.columns:
        label_counts[0] = 0
    if 1 not in label_counts.columns:
        label_counts[1] = 0

    label_counts = label_counts.rename(columns={
        0: "benign_count",
        1: "attack_count",
    })

    merged = grouped_total.merge(
        label_counts[["h1", "h2", "benign_count", "attack_count"]],
        on=["h1", "h2"],
        how="left",
    )

    merged[["benign_count", "attack_count"]] = (
        merged[["benign_count", "attack_count"]]
        .fillna(0)
        .astype("int64")
    )

    return merged


def insert_fingerprints(
    conn: sqlite3.Connection,
    grouped: pd.DataFrame,
    source_bit: int,
):
    global_rows = [
        (
            int(r.h1),
            int(r.h2),
            int(r.benign_count),
            int(r.attack_count),
            int(r.total_count),
            int(source_bit),
        )
        for r in grouped.itertuples(index=False)
    ]

    local_rows = [
        (
            int(r.h1),
            int(r.h2),
            int(r.benign_count),
            int(r.attack_count),
            int(r.total_count),
        )
        for r in grouped.itertuples(index=False)
    ]

    conn.executemany(GLOBAL_UPSERT, global_rows)
    conn.executemany(LOCAL_UPSERT, local_rows)


def local_duplicate_stats(conn: sqlite3.Connection) -> dict:
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS unique_predictor_fp,
            COALESCE(SUM(total_count - 1), 0) AS predictor_only_duplicate_rows,
            COALESCE(SUM(
                CASE WHEN benign_count > 1 THEN benign_count - 1 ELSE 0 END
                +
                CASE WHEN attack_count > 1 THEN attack_count - 1 ELSE 0 END
            ), 0) AS predictor_label_duplicate_rows,
            COALESCE(SUM(
                CASE WHEN benign_count > 0 AND attack_count > 0 THEN 1 ELSE 0 END
            ), 0) AS conflict_fingerprints,
            COALESCE(SUM(
                CASE WHEN benign_count > 0 AND attack_count > 0
                     THEN total_count ELSE 0 END
            ), 0) AS conflict_rows
        FROM local_fp
        """
    ).fetchone()

    keys = [
        "unique_predictor_fingerprints",
        "predictor_only_duplicate_rows",
        "predictor_label_duplicate_rows",
        "conflict_fingerprints",
        "conflict_rows",
    ]

    return dict(zip(keys, map(int, row)))


def reset_local(conn: sqlite3.Connection):
    conn.execute("DELETE FROM local_fp")
    conn.commit()


def global_duplicate_stats_and_overlap(
    conn: sqlite3.Connection,
    sources: list[Path],
) -> tuple[dict, pd.DataFrame]:
    stats = {
        "unique_predictor_fingerprints": 0,
        "predictor_only_duplicate_rows": 0,
        "predictor_label_duplicate_rows": 0,
        "conflict_fingerprints": 0,
        "conflict_rows": 0,
        "cross_source_overlap_fingerprints": 0,
    }

    pair_counts = Counter()

    cursor = conn.execute(
        """
        SELECT
            benign_count,
            attack_count,
            total_count,
            source_mask
        FROM global_fp
        """
    )

    for benign_count, attack_count, total_count, mask in cursor:
        stats["unique_predictor_fingerprints"] += 1
        stats["predictor_only_duplicate_rows"] += max(int(total_count) - 1, 0)
        stats["predictor_label_duplicate_rows"] += (
            max(int(benign_count) - 1, 0)
            + max(int(attack_count) - 1, 0)
        )

        if benign_count > 0 and attack_count > 0:
            stats["conflict_fingerprints"] += 1
            stats["conflict_rows"] += int(total_count)

        source_idxs = [
            i
            for i in range(len(sources))
            if int(mask) & (1 << i)
        ]

        if len(source_idxs) > 1:
            stats["cross_source_overlap_fingerprints"] += 1

            for i, j in itertools.combinations(source_idxs, 2):
                pair_counts[(i, j)] += 1

    overlap_rows = []

    for (i, j), count in sorted(pair_counts.items()):
        overlap_rows.append({
            "source_a": sources[i].name,
            "source_b": sources[j].name,
            "overlap_predictor_fingerprints": int(count),
        })

    return stats, pd.DataFrame(overlap_rows)


def write_audit_table(path: Path, inventory: pd.DataFrame):
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{CSE-CIC-IDS2018 source-level audit of the official processed traffic CSV files.}",
        r"\label{tab:csecic2018-audit}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Source date & Raw rows & Valid rows & Header rows & Benign & Attack \\",
        r"\midrule",
    ]

    for _, r in inventory.iterrows():
        lines.append(
            f"{r['source_date']} & "
            f"{int(r['raw_rows']):,} & "
            f"{int(r['rows']):,} & "
            f"{int(r['repeated_header_rows']):,} & "
            f"{int(r['benign']):,} & "
            f"{int(r['attack']):,} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def write_schema_table(
    path: Path,
    common_features: list[str],
    schema_df: pd.DataFrame,
):
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{CSE-CIC-IDS2018 schema harmonization audit. The benchmark uses the common feature intersection and excludes Timestamp from predictive modeling.}",
        r"\label{tab:csecic2018-schema}",
        r"\begin{tabular}{lrrp{7.5cm}}",
        r"\toprule",
        r"Source & Columns & Common model features & Source-specific columns \\",
        r"\midrule",
    ]

    for _, r in schema_df.iterrows():
        extra = str(r["source_specific_columns"]) or "--"
        extra = extra.replace("_", r"\_")
        lines.append(
            f"{r['source_date']} & "
            f"{int(r['columns'])} & "
            f"{len(common_features)} & "
            f"{extra} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def write_attack_fraction_figure(path: Path, csv_name: str):
    tex = rf"""
\begin{{figure*}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    width=0.97\textwidth,
    height=7.5cm,
    ylabel={{Attack fraction}},
    xlabel={{Source date}},
    symbolic x coords={{
        2018-02-14,2018-02-15,2018-02-16,2018-02-20,2018-02-21,
        2018-02-22,2018-02-23,2018-02-28,2018-03-01,2018-03-02
    }},
    xtick=data,
    x tick label style={{rotate=45,anchor=east}},
    ymin=0,
    ymax=1,
    grid=major,
]
\addplot table[
    x=source_date,
    y=attack_fraction,
    col sep=comma
]{{paper/figure_data/{csv_name}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{Attack prevalence by source day in CSE-CIC-IDS2018.}}
\label{{fig:csecic2018-attack-fraction}}
\end{{figure*}}
"""

    path.write_text(textwrap.dedent(tex).strip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )
    parser.add_argument(
        "--skip-deep-fingerprints",
        action="store_true",
        help="Run schema/label/NaN/Inf audit without duplicate/conflict fingerprints.",
    )
    args = parser.parse_args()

    root = project_root()
    raw_dir = (
        root
        / "datasets"
        / DATASET
        / "raw"
        / "ProcessedTraffic"
    )
    audit_dir = root / "datasets" / DATASET / "audit"
    tables_dir = root / "paper" / "latex" / "tables"
    figures_dir = root / "paper" / "latex" / "figures"
    figure_data_dir = root / "paper" / "figure_data"

    for d in [audit_dir, tables_dir, figures_dir, figure_data_dir]:
        d.mkdir(parents=True, exist_ok=True)

    sources = sorted(
        raw_dir.glob("*.csv"),
        key=source_date,
    )

    if len(sources) != 10:
        raise RuntimeError(
            f"Expected 10 official CSV files, found {len(sources)} in {raw_dir}"
        )

    print("Step 01 - CSE-CIC-IDS2018 audit")
    print(f"Sources: {len(sources)}")
    print(f"Chunk size: {args.chunk_size:,}")

    hashes = []
    headers = {}

    for path in sources:
        print(f"[HASH] {path.name}", flush=True)
        digest = sha256_file(path)
        hashes.append((digest, path.name))
        headers[path.name] = read_header(path)

    (audit_dir / "source_hashes.sha256").write_text(
        "\n".join(
            f"{digest}  {name}"
            for digest, name in hashes
        ) + "\n",
        encoding="utf-8",
    )

    common_cols = set(headers[sources[0].name])
    for path in sources[1:]:
        common_cols &= set(headers[path.name])

    if LABEL_COL not in common_cols:
        raise RuntimeError("Label is not common to all source files.")

    common_order = [
        c
        for c in headers[sources[0].name]
        if c in common_cols
    ]

    common_model_features = [
        c
        for c in common_order
        if c not in {LABEL_COL, TIMESTAMP_COL}
    ]

    print(
        f"Common columns: {len(common_order)} | "
        f"Common model features (Label/Timestamp excluded): "
        f"{len(common_model_features)}"
    )

    pd.DataFrame({
        "feature_order": np.arange(1, len(common_model_features) + 1),
        "feature": common_model_features,
    }).to_csv(
        audit_dir / "schema_common_features.csv",
        index=False,
    )

    schema_rows = []
    union_cols = set().union(*(set(v) for v in headers.values()))

    for path in sources:
        cols = headers[path.name]
        extra = [c for c in cols if c not in common_cols]
        missing_vs_union = [c for c in union_cols if c not in cols]

        schema_rows.append({
            "source": path.name,
            "source_date": source_date(path).strftime("%Y-%m-%d"),
            "columns": len(cols),
            "common_columns": len(common_order),
            "common_model_features": len(common_model_features),
            "source_specific_columns": "; ".join(extra),
            "missing_vs_union": "; ".join(sorted(missing_vs_union)),
        })

    schema_df = pd.DataFrame(schema_rows)
    schema_df.to_csv(
        audit_dir / "schema_by_source.csv",
        index=False,
    )

    db_path = audit_dir / "_fingerprint_audit.sqlite"
    conn = None

    if not args.skip_deep_fingerprints:
        conn = open_db(db_path)

    feature_stats = {
        col: {
            "missing": 0,
            "pos_inf": 0,
            "neg_inf": 0,
            "finite_count": 0,
            "min": None,
            "max": None,
        }
        for col in common_model_features
    }

    inventory_rows = []
    label_rows = []
    source_duplicate_rows = []

    for source_idx, path in enumerate(sources):
        print(f"[SCAN] {path.name}", flush=True)

        raw_rows = 0
        total_rows = 0
        repeated_header_rows = 0
        benign = 0
        attack = 0
        missing_label = 0
        label_counter = Counter()

        if conn is not None:
            reset_local(conn)

        usecols = common_model_features + [LABEL_COL]

        reader = pd.read_csv(
            path,
            usecols=usecols,
            chunksize=args.chunk_size,
            low_memory=False,
        )

        for chunk_idx, chunk in enumerate(reader, start=1):
            chunk.columns = normalize_columns(chunk.columns)

            raw_rows += len(chunk)

            # Some official CSVs contain repeated embedded header rows.  They
            # present the literal value "Label" in the Label column and must
            # not be interpreted as attacks or included in feature statistics
            # / duplicate fingerprints.
            labels_raw_all = chunk[LABEL_COL].astype("string").str.strip()
            repeated_header_mask = (
                labels_raw_all.str.casefold().eq("label").fillna(False)
            )
            repeated_header_rows += int(repeated_header_mask.sum())

            if repeated_header_mask.any():
                chunk = chunk.loc[~repeated_header_mask].copy()

            total_rows += len(chunk)

            labels_raw = chunk[LABEL_COL].astype("string").str.strip()
            label_counter.update(
                labels_raw.dropna().astype(str).tolist()
            )

            y_bin = binary_label(chunk[LABEL_COL])
            missing_label += int(y_bin.isna().sum())
            benign += int((y_bin == 0).sum())
            attack += int((y_bin == 1).sum())

            features = numeric_feature_frame(
                chunk,
                common_model_features,
            )

            for col in common_model_features:
                values = features[col].to_numpy(dtype=np.float64, copy=False)
                nan_mask = np.isnan(values)
                pos_inf_mask = np.isposinf(values)
                neg_inf_mask = np.isneginf(values)
                finite_mask = np.isfinite(values)

                st = feature_stats[col]
                st["missing"] += int(nan_mask.sum())
                st["pos_inf"] += int(pos_inf_mask.sum())
                st["neg_inf"] += int(neg_inf_mask.sum())

                finite = values[finite_mask]

                if finite.size:
                    cmin = float(np.min(finite))
                    cmax = float(np.max(finite))
                    st["finite_count"] += int(finite.size)
                    st["min"] = cmin if st["min"] is None else min(st["min"], cmin)
                    st["max"] = cmax if st["max"] is None else max(st["max"], cmax)

            if conn is not None:
                h1, h2 = dual_fingerprint(features)

                grouped = aggregate_chunk_fingerprints(
                    h1,
                    h2,
                    y_bin,
                )

                insert_fingerprints(
                    conn,
                    grouped,
                    1 << source_idx,
                )

                conn.commit()

            if chunk_idx % 10 == 0:
                print(
                    f"    chunks={chunk_idx} raw_rows={raw_rows:,} "
                    f"valid_rows={total_rows:,}",
                    flush=True,
                )

        if conn is not None:
            local_stats = local_duplicate_stats(conn)
        else:
            local_stats = {
                "unique_predictor_fingerprints": np.nan,
                "predictor_only_duplicate_rows": np.nan,
                "predictor_label_duplicate_rows": np.nan,
                "conflict_fingerprints": np.nan,
                "conflict_rows": np.nan,
            }

        source_duplicate_rows.append({
            "source": path.name,
            "source_date": source_date(path).strftime("%Y-%m-%d"),
            **local_stats,
        })

        attack_fraction = (
            attack / (benign + attack)
            if (benign + attack) > 0
            else np.nan
        )

        inventory_rows.append({
            "source": path.name,
            "source_date": source_date(path).strftime("%Y-%m-%d"),
            "bytes": path.stat().st_size,
            "columns": len(headers[path.name]),
            "raw_rows": raw_rows,
            "rows": total_rows,
            "repeated_header_rows": repeated_header_rows,
            "benign": benign,
            "attack": attack,
            "missing_label": missing_label,
            "attack_fraction": attack_fraction,
        })

        for label, count in sorted(label_counter.items()):
            label_rows.append({
                "source": path.name,
                "source_date": source_date(path).strftime("%Y-%m-%d"),
                "label": label,
                "count": int(count),
                "binary_label": 0 if label.strip().casefold() == "benign" else 1,
            })

        print(
            f"    raw_rows={raw_rows:,} valid_rows={total_rows:,} "
            f"repeated_headers={repeated_header_rows:,} "
            f"benign={benign:,} attack={attack:,} "
            f"attack_fraction={attack_fraction:.6f}",
            flush=True,
        )

    inventory = pd.DataFrame(inventory_rows)
    label_df = pd.DataFrame(label_rows)
    source_dup_df = pd.DataFrame(source_duplicate_rows)

    inventory.to_csv(
        audit_dir / "source_inventory.csv",
        index=False,
    )
    label_df.to_csv(
        audit_dir / "label_distribution.csv",
        index=False,
    )
    source_dup_df.to_csv(
        audit_dir / "duplicate_conflict_by_source.csv",
        index=False,
    )

    inventory[
        [
            "source",
            "source_date",
            "raw_rows",
            "rows",
            "repeated_header_rows",
        ]
    ].to_csv(
        audit_dir / "structural_invalid_rows.csv",
        index=False,
    )

    feature_rows = []
    constant_rows = []

    total_corpus_rows = int(inventory["rows"].sum())

    for col, st in feature_stats.items():
        all_missing = st["finite_count"] == 0 and (
            st["pos_inf"] + st["neg_inf"] == 0
        )

        has_inf = (st["pos_inf"] + st["neg_inf"]) > 0

        is_constant = (
            not all_missing
            and not has_inf
            and st["finite_count"] > 0
            and st["min"] == st["max"]
            and st["missing"] + st["finite_count"] == total_corpus_rows
        )

        feature_rows.append({
            "feature": col,
            "missing": int(st["missing"]),
            "positive_inf": int(st["pos_inf"]),
            "negative_inf": int(st["neg_inf"]),
            "finite_count": int(st["finite_count"]),
            "finite_min": st["min"],
            "finite_max": st["max"],
            "all_missing": bool(all_missing),
            "globally_constant": bool(is_constant),
        })

        if all_missing or is_constant:
            constant_rows.append({
                "feature": col,
                "all_missing": bool(all_missing),
                "globally_constant": bool(is_constant),
                "finite_value": st["min"] if is_constant else np.nan,
            })

    feature_df = pd.DataFrame(feature_rows)
    constant_df = pd.DataFrame(constant_rows)

    feature_df.to_csv(
        audit_dir / "missing_inf_by_feature.csv",
        index=False,
    )
    constant_df.to_csv(
        audit_dir / "constant_features.csv",
        index=False,
    )

    if conn is not None:
        print("[GLOBAL] aggregating duplicate/conflict/overlap statistics", flush=True)

        global_stats, overlap_df = global_duplicate_stats_and_overlap(
            conn,
            sources,
        )

        duplicate_summary = pd.DataFrame([
            {
                "scope": "combined_corpus",
                "rows": total_corpus_rows,
                **global_stats,
                "fingerprint_method": "dual_uint64_pandas_hash_canonical_float64",
                "fingerprint_feature_count": len(common_model_features),
            }
        ])

        duplicate_summary.to_csv(
            audit_dir / "duplicate_conflict_summary.csv",
            index=False,
        )

        overlap_df.to_csv(
            audit_dir / "cross_source_overlap.csv",
            index=False,
        )

        conn.close()
        conn = None

        try:
            db_path.unlink()
        except FileNotFoundError:
            pass

    else:
        global_stats = None
        pd.DataFrame().to_csv(
            audit_dir / "duplicate_conflict_summary.csv",
            index=False,
        )
        pd.DataFrame().to_csv(
            audit_dir / "cross_source_overlap.csv",
            index=False,
        )

    fig_data = inventory[
        ["source_date", "attack_fraction", "benign", "attack", "rows"]
    ].copy()

    fig_csv_name = "fig_csecic2018_attack_fraction_by_source.csv"

    fig_data.to_csv(
        figure_data_dir / fig_csv_name,
        index=False,
    )

    write_audit_table(
        tables_dir / "table_csecic2018_audit.tex",
        inventory,
    )

    write_schema_table(
        tables_dir / "table_csecic2018_schema.tex",
        common_model_features,
        schema_df,
    )

    write_attack_fraction_figure(
        figures_dir / "fig_csecic2018_attack_fraction_by_source.tex",
        fig_csv_name,
    )

    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 01 Audit",
        "=" * 78,
        "",
        f"Official CSV files: {len(sources)}",
        f"Total bytes: {int(inventory['bytes'].sum()):,}",
        f"Raw rows: {int(inventory['raw_rows'].sum()):,}",
        f"Valid rows after embedded-header exclusion: {total_corpus_rows:,}",
        f"Repeated embedded header rows excluded: {int(inventory['repeated_header_rows'].sum()):,}",
        f"Union columns: {len(union_cols)}",
        f"Common columns: {len(common_order)}",
        f"Common model features: {len(common_model_features)}",
        f"Fingerprint numeric dtype: canonical float64",
        f"Timestamp excluded from predictive feature set: {TIMESTAMP_COL in common_order}",
        "",
        "SOURCE SCHEMA",
    ]

    for _, r in schema_df.iterrows():
        extra = r["source_specific_columns"] or "--"
        lines.append(
            f"{r['source_date']}: columns={int(r['columns'])}, "
            f"source_specific={extra}"
        )

    lines += [
        "",
        "BINARY LABEL DISTRIBUTION",
    ]

    for _, r in inventory.iterrows():
        lines.append(
            f"{r['source_date']}: raw_rows={int(r['raw_rows']):,}, "
            f"valid_rows={int(r['rows']):,}, "
            f"repeated_headers={int(r['repeated_header_rows']):,}, "
            f"benign={int(r['benign']):,}, attack={int(r['attack']):,}, "
            f"attack_fraction={r['attack_fraction']:.6f}"
        )

    problem_features = feature_df[
        (feature_df["missing"] > 0)
        | (feature_df["positive_inf"] > 0)
        | (feature_df["negative_inf"] > 0)
    ]

    lines += [
        "",
        f"Features with missing/Inf: {len(problem_features)}",
        f"Globally constant/all-missing features: {len(constant_df)}",
    ]

    if global_stats is not None:
        lines += [
            "",
            "DUPLICATE / CONFLICT AUDIT",
            f"Unique predictor fingerprints: "
            f"{global_stats['unique_predictor_fingerprints']:,}",
            f"Predictor-only duplicate rows removable after first occurrence: "
            f"{global_stats['predictor_only_duplicate_rows']:,}",
            f"Predictor+binary-label duplicate rows removable after first occurrence per label: "
            f"{global_stats['predictor_label_duplicate_rows']:,}",
            f"Conflicting predictor fingerprints: "
            f"{global_stats['conflict_fingerprints']:,}",
            f"Rows belonging to conflicting fingerprints: "
            f"{global_stats['conflict_rows']:,}",
            f"Predictor fingerprints present in >1 source: "
            f"{global_stats['cross_source_overlap_fingerprints']:,}",
            "",
            "Fingerprint note: duplicate/conflict analysis uses a deterministic "
            "dual-64-bit composite row fingerprint over the canonical float64 "
            "common model-feature vector to support external-memory auditing.",
        ]

    lines += [
        "",
        "RAW PROTECTION",
        "After this successful audit, official CSVs were set to read-only (0444).",
    ]

    (audit_dir / "audit_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    for path in sources:
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    print()
    print("Audit completed successfully.")
    print(f"Raw rows: {int(inventory['raw_rows'].sum()):,}")
    print(f"Valid rows: {total_corpus_rows:,}")
    print(
        "Repeated embedded header rows excluded: "
        f"{int(inventory['repeated_header_rows'].sum()):,}"
    )
    print(f"Common model features: {len(common_model_features)}")
    print("Paper artifacts generated: 4")
    print(f"Raw CSVs set to read-only: {len(sources)}")


if __name__ == "__main__":
    main()
