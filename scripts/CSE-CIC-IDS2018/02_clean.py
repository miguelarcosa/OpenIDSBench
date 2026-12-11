#!/usr/bin/env python3
"""
OpenIDSBench - CSE-CIC-IDS2018 - Step 02: deterministic cleaning.

Input
-----
datasets/CSE-CIC-IDS2018/raw/ProcessedTraffic/*.csv

Output
------
datasets/CSE-CIC-IDS2018/interim/cleaned_by_source/*.csv
datasets/CSE-CIC-IDS2018/audit/cleaning_by_source.csv
datasets/CSE-CIC-IDS2018/audit/cleaning_summary.txt
datasets/CSE-CIC-IDS2018/audit/cleaning_invariants.txt
paper/latex/tables/table_csecic2018_cleaning.tex
paper/latex/figures/fig_csecic2018_cleaning_reduction.tex
paper/figure_data/fig_csecic2018_cleaning_reduction.csv

Frozen cleaning policy
----------------------
1. Remove repeated embedded header rows (Label == "Label") from every protocol.
   These are structural artifacts, not observations.
2. For the CLEAN corpus only, remove rows containing physically impossible
   negative values in temporal/rate fields listed in INVALID_NEGATIVE_FEATURES.
   Sentinel -1 values in Init Fwd/Bwd Win Byts are NOT treated as invalid.
3. Build a global binary predictor->label conflict set using the 78 common model
   features from Step 01. If the same predictor fingerprint occurs with both
   benign and attack labels anywhere in the corpus, remove ALL occurrences.
4. Within each source/day, exact-deduplicate predictor+binary-label rows,
   keeping the first surviving occurrence.
5. Do NOT remove cross-source/day overlap here. That operation is protocol-
   dependent and belongs in Step 03 when P3 train/OOD/test blocks are built.
6. NaN/+/-Inf in Flow Byts/s and Flow Pkts/s are retained here. They are
   handled later by train-only preprocessing.

The script works in chunks and uses SQLite for external-memory conflict and
deduplication state. All predictive features are canonicalized to float64
before hashing, and cleaned CSVs use %.17g for exact float64 round-trips.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sqlite3
import textwrap
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = "CSE-CIC-IDS2018"
LABEL_COL = "Label"
TIMESTAMP_COL = "Timestamp"
DEFAULT_CHUNK_SIZE = 100_000

INVALID_NEGATIVE_FEATURES = [
    "Flow Duration",
    "Flow Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Tot",
    "Fwd IAT Mean",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Tot",
    "Bwd IAT Mean",
    "Bwd IAT Max",
    "Bwd IAT Min",
]

DATE_RE = re.compile(r"(\d{2}-\d{2}-\d{4})")


def root_dir() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Could not locate OpenIDSBench root.")


def source_date(path: Path) -> datetime:
    m = DATE_RE.search(path.name)
    return datetime.strptime(m.group(1), "%d-%m-%Y") if m else datetime.max


def normalize_columns(cols):
    return [str(c).strip() for c in cols]


def binary_label(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NA, index=series.index, dtype="Int8")
    valid = s.notna()
    out.loc[valid] = (s.loc[valid].str.casefold() != "benign").astype("int8")
    return out


def numeric_features(chunk: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Canonical float64 representation used for all fingerprints and outputs."""
    x = chunk[features].copy()
    for col in features:
        x[col] = pd.to_numeric(x[col], errors="coerce").astype("float64")
    return x


def dual_fp(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h1 = pd.util.hash_pandas_object(
        x, index=False, categorize=True
    ).to_numpy(dtype=np.uint64, copy=False)

    h2 = pd.util.hash_pandas_object(
        x[x.columns[::-1]], index=False, categorize=True
    ).to_numpy(dtype=np.uint64, copy=False)

    return h1.view(np.int64), h2.view(np.int64)


def verify_source_hashes(raw_dir: Path, hash_file: Path):
    if not hash_file.exists():
        raise RuntimeError(f"Missing source hash manifest: {hash_file}")

    expected = {}
    for line in hash_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        expected[name] = digest

    for path in sorted(raw_dir.glob("*.csv"), key=source_date):
        if path.name not in expected:
            raise RuntimeError(f"No expected hash for {path.name}")

        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                b = fh.read(8 * 1024 * 1024)
                if not b:
                    break
                h.update(b)

        actual = h.hexdigest()
        if actual != expected[path.name]:
            raise RuntimeError(
                f"SHA256 mismatch for {path.name}\n"
                f"expected={expected[path.name]}\nactual={actual}"
            )


def init_db(db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.execute("PRAGMA cache_size=-262144")

    con.execute(
        """
        CREATE TABLE label_state (
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            has_benign INTEGER NOT NULL DEFAULT 0,
            has_attack INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (h1, h2)
        ) WITHOUT ROWID
        """
    )

    con.execute(
        """
        CREATE TABLE conflict_fp (
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            PRIMARY KEY (h1, h2)
        ) WITHOUT ROWID
        """
    )

    con.execute(
        """
        CREATE TABLE seen_local (
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            y INTEGER NOT NULL,
            PRIMARY KEY (h1, h2, y)
        ) WITHOUT ROWID
        """
    )

    return con


UPSERT_LABEL_STATE = """
INSERT INTO label_state(h1,h2,has_benign,has_attack)
VALUES(?,?,?,?)
ON CONFLICT(h1,h2) DO UPDATE SET
    has_benign = MAX(has_benign, excluded.has_benign),
    has_attack = MAX(has_attack, excluded.has_attack)
"""


def structural_filter(chunk: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    labels = chunk[LABEL_COL].astype("string").str.strip()
    mask = labels.str.casefold().eq("label").fillna(False)
    n = int(mask.sum())
    if n:
        chunk = chunk.loc[~mask].copy()
    return chunk, n


def invalid_negative_mask(x: pd.DataFrame) -> np.ndarray:
    mask = np.zeros(len(x), dtype=bool)
    for col in INVALID_NEGATIVE_FEATURES:
        mask |= (x[col].to_numpy(dtype=np.float64, copy=False) < 0)
    return mask


def build_conflict_set(
    con: sqlite3.Connection,
    sources: list[Path],
    common_features: list[str],
    chunk_size: int,
):
    print("[PASS 1] Building global conflict set", flush=True)

    for path in sources:
        print(f"  {path.name}", flush=True)

        usecols = common_features + [LABEL_COL]

        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=chunk_size,
            low_memory=False,
        ):
            chunk.columns = normalize_columns(chunk.columns)
            chunk, _ = structural_filter(chunk)

            y = binary_label(chunk[LABEL_COL])
            valid_label = y.notna()

            if not valid_label.all():
                chunk = chunk.loc[valid_label].copy()
                y = y.loc[valid_label]

            x = numeric_features(chunk, common_features)

            # Clean-only invalid-negative policy is applied before conflict
            # discovery so conflicts are defined over the clean candidate corpus.
            invalid = invalid_negative_mask(x)
            if invalid.any():
                keep = ~invalid
                x = x.loc[keep]
                y = y.loc[keep]

            if x.empty:
                continue

            h1, h2 = dual_fp(x)
            yy = y.to_numpy(dtype=np.int8)

            tmp = pd.DataFrame({"h1": h1, "h2": h2, "y": yy})
            g = (
                tmp.groupby(["h1", "h2"], sort=False)["y"]
                .agg(["min", "max"])
                .reset_index()
            )

            rows = [
                (
                    int(r.h1),
                    int(r.h2),
                    int(r.min == 0),
                    int(r.max == 1),
                )
                for r in g.itertuples(index=False)
            ]
            con.executemany(UPSERT_LABEL_STATE, rows)
            con.commit()

    con.execute(
        """
        INSERT INTO conflict_fp(h1,h2)
        SELECT h1,h2
        FROM label_state
        WHERE has_benign=1 AND has_attack=1
        """
    )
    con.commit()

    n = con.execute("SELECT COUNT(*) FROM conflict_fp").fetchone()[0]
    print(f"  conflict fingerprints={n:,}", flush=True)
    return int(n)


def conflict_membership(
    con: sqlite3.Connection,
    h1: np.ndarray,
    h2: np.ndarray,
) -> np.ndarray:
    # Chunk-local temp lookup table is much faster than N SQLite SELECT calls.
    con.execute("DROP TABLE IF EXISTS chunk_fp")
    con.execute(
        """
        CREATE TEMP TABLE chunk_fp(
            idx INTEGER PRIMARY KEY,
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL
        )
        """
    )
    con.executemany(
        "INSERT INTO chunk_fp(idx,h1,h2) VALUES(?,?,?)",
        [(i, int(a), int(b)) for i, (a, b) in enumerate(zip(h1, h2))]
    )

    bad = np.zeros(len(h1), dtype=bool)
    for idx, in con.execute(
        """
        SELECT c.idx
        FROM chunk_fp c
        INNER JOIN conflict_fp f
          ON c.h1=f.h1 AND c.h2=f.h2
        """
    ):
        bad[int(idx)] = True

    con.execute("DROP TABLE chunk_fp")
    return bad


def local_dedup_keep(
    con: sqlite3.Connection,
    h1: np.ndarray,
    h2: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    keep = np.ones(len(h1), dtype=bool)

    cur = con.cursor()
    for i, (a, b, yy) in enumerate(zip(h1, h2, y)):
        try:
            cur.execute(
                "INSERT INTO seen_local(h1,h2,y) VALUES(?,?,?)",
                (int(a), int(b), int(yy)),
            )
        except sqlite3.IntegrityError:
            keep[i] = False

    con.commit()
    return keep


def write_table(path: Path, df: pd.DataFrame):
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Deterministic cleaning of CSE-CIC-IDS2018 by source day.}",
        r"\label{tab:csecic2018-cleaning}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Date & Valid input & Neg. invalid & Conflict & Duplicate & Output \\",
        r"\midrule",
    ]

    for _, r in df.iterrows():
        lines.append(
            f"{r['source_date']} & "
            f"{int(r['valid_input_rows']):,} & "
            f"{int(r['invalid_negative_removed']):,} & "
            f"{int(r['conflict_rows_removed']):,} & "
            f"{int(r['within_source_duplicates_removed']):,} & "
            f"{int(r['output_rows']):,} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_figure(path: Path, csv_name: str):
    tex = rf"""
\begin{{figure*}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    width=0.97\textwidth,
    height=7.5cm,
    ylabel={{Rows removed}},
    xlabel={{Source date}},
    symbolic x coords={{
        2018-02-14,2018-02-15,2018-02-16,2018-02-20,2018-02-21,
        2018-02-22,2018-02-23,2018-02-28,2018-03-01,2018-03-02
    }},
    xtick=data,
    x tick label style={{rotate=45,anchor=east}},
    ymajorgrids=true,
    legend style={{at={{(0.5,1.15)}},anchor=south,legend columns=3}},
]
\addplot table[x=source_date,y=invalid_negative_removed,col sep=comma]
{{paper/figure_data/{csv_name}}};
\addplot table[x=source_date,y=conflict_rows_removed,col sep=comma]
{{paper/figure_data/{csv_name}}};
\addplot table[x=source_date,y=within_source_duplicates_removed,col sep=comma]
{{paper/figure_data/{csv_name}}};
\legend{{Invalid negative,Conflict,Duplicate}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{Rows removed during deterministic cleaning of CSE-CIC-IDS2018.}}
\label{{fig:csecic2018-cleaning-reduction}}
\end{{figure*}}
"""
    path.write_text(textwrap.dedent(tex).strip() + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = ap.parse_args()

    t0 = time.perf_counter()

    root = root_dir()
    raw_dir = root / "datasets" / DATASET / "raw" / "ProcessedTraffic"
    audit_dir = root / "datasets" / DATASET / "audit"
    out_dir = root / "datasets" / DATASET / "interim" / "cleaned_by_source"
    table_dir = root / "paper" / "latex" / "tables"
    fig_dir = root / "paper" / "latex" / "figures"
    fig_data_dir = root / "paper" / "figure_data"

    for d in [audit_dir, out_dir, table_dir, fig_dir, fig_data_dir]:
        d.mkdir(parents=True, exist_ok=True)

    sources = sorted(raw_dir.glob("*.csv"), key=source_date)
    if len(sources) != 10:
        raise RuntimeError(f"Expected 10 CSVs, found {len(sources)}")

    print("Step 02 - CSE-CIC-IDS2018 deterministic cleaning")
    print("Verifying raw source hashes...", flush=True)
    verify_source_hashes(raw_dir, audit_dir / "source_hashes.sha256")
    print("Raw source hashes: OK", flush=True)

    schema = pd.read_csv(audit_dir / "schema_common_features.csv")
    common_features = schema["feature"].astype(str).tolist()

    if len(common_features) != 78:
        raise RuntimeError(
            f"Expected 78 audited common model features, found {len(common_features)}"
        )

    for col in INVALID_NEGATIVE_FEATURES:
        if col not in common_features:
            raise RuntimeError(f"Missing audited feature: {col}")

    db_path = audit_dir / "_cleaning_state.sqlite"
    con = init_db(db_path)

    conflict_fp_count = build_conflict_set(
        con, sources, common_features, args.chunk_size
    )

    # Remove prior outputs only after source integrity and conflict pass succeed.
    for p in out_dir.glob("*.csv"):
        p.unlink()

    rows_summary = []

    print("[PASS 2] Filtering + per-source deduplication", flush=True)

    for path in sources:
        print(f"  {path.name}", flush=True)

        con.execute("DELETE FROM seen_local")
        con.commit()

        outfile = out_dir / path.name
        first_write = True

        raw_rows = 0
        repeated_headers = 0
        valid_input_rows = 0
        invalid_negative_removed = 0
        conflict_rows_removed = 0
        duplicates_removed = 0
        output_rows = 0
        benign_out = 0
        attack_out = 0

        # Retain common 80-column schema = 78 model features + Timestamp + Label.
        usecols = common_features + [TIMESTAMP_COL, LABEL_COL]

        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=args.chunk_size,
            low_memory=False,
        ):
            chunk.columns = normalize_columns(chunk.columns)
            raw_rows += len(chunk)

            chunk, n_headers = structural_filter(chunk)
            repeated_headers += n_headers
            valid_input_rows += len(chunk)

            y = binary_label(chunk[LABEL_COL])
            valid_y = y.notna()
            if not valid_y.all():
                # Defensive: unlabeled rows are not valid benchmark observations.
                chunk = chunk.loc[valid_y].copy()
                y = y.loc[valid_y]

            x = numeric_features(chunk, common_features)

            invalid = invalid_negative_mask(x)
            invalid_negative_removed += int(invalid.sum())
            if invalid.any():
                keep = ~invalid
                chunk = chunk.loc[keep].copy()
                x = x.loc[keep]
                y = y.loc[keep]

            if chunk.empty:
                continue

            h1, h2 = dual_fp(x)

            is_conflict = conflict_membership(con, h1, h2)
            conflict_rows_removed += int(is_conflict.sum())

            if is_conflict.any():
                keep = ~is_conflict
                chunk = chunk.loc[keep].copy()
                x = x.loc[keep]
                y = y.loc[keep]
                h1 = h1[keep]
                h2 = h2[keep]

            if chunk.empty:
                continue

            yy = y.to_numpy(dtype=np.int8)
            keep_unique = local_dedup_keep(con, h1, h2, yy)
            duplicates_removed += int((~keep_unique).sum())

            if not keep_unique.all():
                chunk = chunk.loc[keep_unique].copy()
                x = x.loc[keep_unique].copy()
                y = y.loc[keep_unique]

            if chunk.empty:
                continue

            # Write the same canonical float64 feature representation that was
            # used for conflict/dedup fingerprints.  %.17g guarantees round-trip
            # fidelity for IEEE-754 float64 values.
            out_chunk = x.copy()
            out_chunk[TIMESTAMP_COL] = chunk[TIMESTAMP_COL].astype("string")
            out_chunk[LABEL_COL] = chunk[LABEL_COL].astype("string")
            out_chunk = out_chunk[common_features + [TIMESTAMP_COL, LABEL_COL]]

            out_chunk.to_csv(
                outfile,
                index=False,
                mode="w" if first_write else "a",
                header=first_write,
                float_format="%.17g",
            )
            first_write = False

            output_rows += len(out_chunk)
            y_out = binary_label(out_chunk[LABEL_COL])
            benign_out += int((y_out == 0).sum())
            attack_out += int((y_out == 1).sum())

        rows_summary.append({
            "source": path.name,
            "source_date": source_date(path).strftime("%Y-%m-%d"),
            "raw_rows": raw_rows,
            "repeated_headers_removed": repeated_headers,
            "valid_input_rows": valid_input_rows,
            "invalid_negative_removed": invalid_negative_removed,
            "conflict_rows_removed": conflict_rows_removed,
            "within_source_duplicates_removed": duplicates_removed,
            "output_rows": output_rows,
            "benign_output": benign_out,
            "attack_output": attack_out,
            "reduction_fraction_from_valid": (
                (valid_input_rows - output_rows) / valid_input_rows
                if valid_input_rows else np.nan
            ),
        })

        print(
            f"    valid={valid_input_rows:,} "
            f"neg={invalid_negative_removed:,} "
            f"conflict={conflict_rows_removed:,} "
            f"dup={duplicates_removed:,} "
            f"output={output_rows:,}",
            flush=True,
        )

    summary = pd.DataFrame(rows_summary)
    summary.to_csv(audit_dir / "cleaning_by_source.csv", index=False)

    # ------------------------------
    # Invariants on cleaned outputs.
    # ------------------------------
    total_valid = int(summary["valid_input_rows"].sum())
    total_neg = int(summary["invalid_negative_removed"].sum())
    total_conflict_removed = int(summary["conflict_rows_removed"].sum())
    total_dup = int(summary["within_source_duplicates_removed"].sum())
    total_out = int(summary["output_rows"].sum())

    arithmetic_ok = (
        total_valid - total_neg - total_conflict_removed - total_dup == total_out
    )

    # Verify no embedded header and no invalid negative remain.
    residual_headers = 0
    residual_invalid_neg = 0

    # Verify no conflict fingerprints remain and no within-source duplicates remain.
    residual_conflict_rows = 0
    residual_local_duplicates = 0

    for path in sorted(out_dir.glob("*.csv"), key=source_date):
        con.execute("DELETE FROM seen_local")
        con.commit()

        usecols = common_features + [LABEL_COL]

        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=args.chunk_size,
            low_memory=False,
        ):
            labels = chunk[LABEL_COL].astype("string").str.strip()
            residual_headers += int(
                labels.str.casefold().eq("label").fillna(False).sum()
            )

            y = binary_label(chunk[LABEL_COL])
            x = numeric_features(chunk, common_features)

            residual_invalid_neg += int(invalid_negative_mask(x).sum())

            h1, h2 = dual_fp(x)
            residual_conflict_rows += int(
                conflict_membership(con, h1, h2).sum()
            )

            yy = y.to_numpy(dtype=np.int8)
            keep = local_dedup_keep(con, h1, h2, yy)
            residual_local_duplicates += int((~keep).sum())

    invariants = {
        "arithmetic_ok": arithmetic_ok,
        "residual_embedded_header_rows": residual_headers,
        "residual_invalid_negative_rows": residual_invalid_neg,
        "residual_conflict_rows": residual_conflict_rows,
        "residual_within_source_duplicate_rows": residual_local_duplicates,
    }

    invariant_ok = (
        arithmetic_ok
        and residual_headers == 0
        and residual_invalid_neg == 0
        and residual_conflict_rows == 0
        and residual_local_duplicates == 0
    )

    invariant_lines = [
        "CSE-CIC-IDS2018 Step 02 Cleaning Invariants",
        "=" * 70,
        f"arithmetic_ok={arithmetic_ok}",
        f"residual_embedded_header_rows={residual_headers}",
        f"residual_invalid_negative_rows={residual_invalid_neg}",
        f"residual_conflict_rows={residual_conflict_rows}",
        f"residual_within_source_duplicate_rows={residual_local_duplicates}",
        f"ALL_INVARIANTS_OK={invariant_ok}",
    ]
    (audit_dir / "cleaning_invariants.txt").write_text(
        "\n".join(invariant_lines) + "\n",
        encoding="utf-8",
    )

    if not invariant_ok:
        raise RuntimeError(
            "Cleaning invariant failure. See audit/cleaning_invariants.txt"
        )

    fig_csv = "fig_csecic2018_cleaning_reduction.csv"
    summary[
        [
            "source_date",
            "invalid_negative_removed",
            "conflict_rows_removed",
            "within_source_duplicates_removed",
            "output_rows",
        ]
    ].to_csv(fig_data_dir / fig_csv, index=False)

    write_table(
        table_dir / "table_csecic2018_cleaning.tex",
        summary,
    )
    write_figure(
        fig_dir / "fig_csecic2018_cleaning_reduction.tex",
        fig_csv,
    )

    wall = time.perf_counter() - t0

    txt = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 02 Cleaning",
        "=" * 78,
        "",
        f"Input valid rows after structural-header exclusion: {total_valid:,}",
        f"Invalid-negative rows removed: {total_neg:,}",
        f"Global conflict fingerprints: {conflict_fp_count:,}",
        f"Rows removed because of conflicting predictor fingerprints: {total_conflict_removed:,}",
        f"Within-source duplicate predictor+label rows removed: {total_dup:,}",
        f"Output rows: {total_out:,}",
        f"Total reduction from valid input: {(total_valid-total_out)/total_valid:.6%}",
        f"Wall time seconds: {wall:.3f}",
        "",
        "IMPORTANT:",
        "- Cross-source/day overlap is intentionally NOT removed in Step 02.",
        "- Protocol-specific train/OOD/test decontamination is performed in Step 03.",
        "- NaN/+/-Inf are retained for train-only preprocessing.",
        "- All predictive features are canonical float64; CSV serialization uses %.17g.",
        "",
        f"ALL_INVARIANTS_OK={invariant_ok}",
    ]

    (audit_dir / "cleaning_summary.txt").write_text(
        "\n".join(txt) + "\n",
        encoding="utf-8",
    )

    con.close()
    try:
        db_path.unlink()
    except FileNotFoundError:
        pass

    print()
    print("Cleaning completed successfully.")
    print(f"Valid input rows: {total_valid:,}")
    print(f"Invalid-negative removed: {total_neg:,}")
    print(f"Conflict rows removed: {total_conflict_removed:,}")
    print(f"Within-source duplicates removed: {total_dup:,}")
    print(f"Output rows: {total_out:,}")
    print(f"ALL_INVARIANTS_OK={invariant_ok}")


if __name__ == "__main__":
    main()
