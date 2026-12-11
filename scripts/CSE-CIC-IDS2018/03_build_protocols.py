#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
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
SEED = 0
DEFAULT_CHUNK_SIZE = 100_000

TRAIN_DATES = {"2018-02-14", "2018-02-15", "2018-02-16", "2018-02-20", "2018-02-21"}
OOD_DATES = {"2018-02-22", "2018-02-23"}
TEST_DATES = {"2018-02-28", "2018-03-01", "2018-03-02"}

DATE_RE = re.compile(r"(\d{2}-\d{2}-\d{4})")


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Could not locate OpenIDSBench root.")


def date_iso(path: Path) -> str:
    m = DATE_RE.search(path.name)
    if not m:
        raise RuntimeError(f"Cannot parse date from {path.name}")
    return datetime.strptime(m.group(1), "%d-%m-%Y").strftime("%Y-%m-%d")


def sort_by_date(paths):
    return sorted(paths, key=date_iso)


def block_for_date(d: str) -> str:
    if d in TRAIN_DATES:
        return "train"
    if d in OOD_DATES:
        return "ood"
    if d in TEST_DATES:
        return "test"
    raise RuntimeError(f"Unassigned source date: {d}")


def binary_label(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NA, index=series.index, dtype="Int8")
    valid = s.notna()
    out.loc[valid] = (s.loc[valid].str.casefold() != "benign").astype("int8")
    return out


def structural_filter(chunk: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    labels = chunk[LABEL_COL].astype("string").str.strip()
    mask = labels.str.casefold().eq("label").fillna(False)
    n = int(mask.sum())
    if n:
        chunk = chunk.loc[~mask].copy()
    return chunk, n


def canonical_features(chunk: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = chunk[features].copy()
    for col in features:
        x[col] = pd.to_numeric(x[col], errors="coerce").astype("float64")
    return x


def canonical_output(chunk: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = canonical_features(chunk, features)
    x[TIMESTAMP_COL] = chunk[TIMESTAMP_COL].astype("string")
    x[LABEL_COL] = chunk[LABEL_COL].astype("string")
    return x[features + [TIMESTAMP_COL, LABEL_COL]]


def dual_fp(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h1 = pd.util.hash_pandas_object(
        x, index=False, categorize=True
    ).to_numpy(dtype=np.uint64, copy=False)
    h2 = pd.util.hash_pandas_object(
        x[x.columns[::-1]], index=False, categorize=True
    ).to_numpy(dtype=np.uint64, copy=False)
    return h1.view(np.int64), h2.view(np.int64)


def verify_source_hashes(raw_dir: Path, manifest: Path):
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        expected[name] = digest

    paths = sort_by_date(raw_dir.glob("*.csv"))
    if len(paths) != 10:
        raise RuntimeError(f"Expected 10 raw CSVs, found {len(paths)}")

    for path in paths:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                b = fh.read(8 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        if expected.get(path.name) != h.hexdigest():
            raise RuntimeError(f"SHA256 mismatch: {path.name}")


def prepare_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def append_csv(df: pd.DataFrame, path: Path, first_write: dict[str, bool]):
    if df.empty:
        return
    key = str(path)
    first = first_write.get(key, True)
    df.to_csv(
        path,
        index=False,
        mode="w" if first else "a",
        header=first,
        float_format="%.17g",
    )
    first_write[key] = False


def count_raw_labels(sources: list[Path], chunk_size: int):
    benign = attack = headers = 0
    for path in sources:
        for chunk in pd.read_csv(
            path,
            usecols=[LABEL_COL],
            chunksize=chunk_size,
            low_memory=False,
        ):
            chunk, n = structural_filter(chunk)
            headers += n
            y = binary_label(chunk[LABEL_COL])
            if y.isna().any():
                raise RuntimeError(f"Missing/unmappable labels in {path.name}")
            benign += int((y == 0).sum())
            attack += int((y == 1).sum())
    return benign, attack, headers


def exact_assignment(n: int, rng: np.random.Generator):
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    n_test = n - n_train - n_val
    a = np.empty(n, dtype=np.int8)
    a[:n_train] = 0
    a[n_train:n_train + n_val] = 1
    a[n_train + n_val:] = 2
    rng.shuffle(a)
    return a, (n_train, n_val, n_test)


def build_p1_p2(
    sources: list[Path],
    features: list[str],
    p1_dir: Path,
    p2_dir: Path,
    chunk_size: int,
):
    print("[P1/P2] Counting labels...", flush=True)
    n0, n1, headers = count_raw_labels(sources, chunk_size)
    print(f"  benign={n0:,} attack={n1:,} embedded_headers={headers:,}", flush=True)

    rng = np.random.default_rng(SEED)
    a0, targets0 = exact_assignment(n0, rng)
    a1, targets1 = exact_assignment(n1, rng)

    pos0 = pos1 = 0
    first_write = {}
    p1_names = {0: "train", 1: "validation", 2: "test"}

    stats = {
        ("P1_random", "train"): [0, 0],
        ("P1_random", "validation"): [0, 0],
        ("P1_random", "test"): [0, 0],
        ("P2_cross_day", "train"): [0, 0],
        ("P2_cross_day", "ood"): [0, 0],
        ("P2_cross_day", "test"): [0, 0],
    }

    usecols = features + [TIMESTAMP_COL, LABEL_COL]

    print("[P1/P2] Streaming raw sources...", flush=True)

    for path in sources:
        d = date_iso(path)
        p2_block = block_for_date(d)
        print(f"  {d} -> P2/{p2_block}", flush=True)

        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=chunk_size,
            low_memory=False,
        ):
            chunk, _ = structural_filter(chunk)
            y = binary_label(chunk[LABEL_COL])
            if y.isna().any():
                raise RuntimeError(f"Unmappable labels in {path.name}")

            out = canonical_output(chunk, features)
            y_np = y.to_numpy(dtype=np.int8)

            membership = np.empty(len(out), dtype=np.int8)
            idx0 = np.flatnonzero(y_np == 0)
            idx1 = np.flatnonzero(y_np == 1)

            m0, m1 = len(idx0), len(idx1)
            membership[idx0] = a0[pos0:pos0 + m0]
            membership[idx1] = a1[pos1:pos1 + m1]
            pos0 += m0
            pos1 += m1

            for code, name in p1_names.items():
                mask = membership == code
                if not mask.any():
                    continue
                part = out.iloc[np.flatnonzero(mask)]
                append_csv(part, p1_dir / f"{name}.csv", first_write)
                yy = y_np[mask]
                stats[("P1_random", name)][0] += int((yy == 0).sum())
                stats[("P1_random", name)][1] += int((yy == 1).sum())

            append_csv(out, p2_dir / f"{p2_block}.csv", first_write)
            stats[("P2_cross_day", p2_block)][0] += int((y_np == 0).sum())
            stats[("P2_cross_day", p2_block)][1] += int((y_np == 1).sum())

    if pos0 != n0 or pos1 != n1:
        raise RuntimeError("P1 assignment counters inconsistent.")

    observed0 = tuple(stats[("P1_random", s)][0] for s in ("train", "validation", "test"))
    observed1 = tuple(stats[("P1_random", s)][1] for s in ("train", "validation", "test"))

    if observed0 != targets0 or observed1 != targets1:
        raise RuntimeError(
            f"P1 exact stratification failed: benign {observed0}!={targets0}; "
            f"attack {observed1}!={targets1}"
        )

    meta = {
        "raw_benign": n0,
        "raw_attack": n1,
        "embedded_headers_excluded": headers,
        "p1_targets_benign": targets0,
        "p1_targets_attack": targets1,
    }
    return stats, meta


def init_p3_db(path: Path):
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.execute("PRAGMA cache_size=-262144")
    con.execute(
        """
        CREATE TABLE owner(
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            block INTEGER NOT NULL,
            PRIMARY KEY(h1,h2)
        ) WITHOUT ROWID
        """
    )
    con.execute(
        """
        CREATE TABLE seen_block(
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            y INTEGER NOT NULL,
            PRIMARY KEY(h1,h2,y)
        ) WITHOUT ROWID
        """
    )
    return con


def lookup_prior(con, h1, h2, y, current_block_code):
    con.execute("DROP TABLE IF EXISTS chunk_lookup")
    con.execute(
        """
        CREATE TEMP TABLE chunk_lookup(
            idx INTEGER PRIMARY KEY,
            h1 INTEGER NOT NULL,
            h2 INTEGER NOT NULL,
            y INTEGER NOT NULL
        )
        """
    )
    con.executemany(
        "INSERT INTO chunk_lookup(idx,h1,h2,y) VALUES(?,?,?,?)",
        [(i, int(a), int(b), int(yy)) for i, (a, b, yy) in enumerate(zip(h1, h2, y))],
    )

    prior_owner = np.zeros(len(h1), dtype=bool)
    for idx, in con.execute(
        """
        SELECT c.idx
        FROM chunk_lookup c
        JOIN owner o ON c.h1=o.h1 AND c.h2=o.h2
        WHERE o.block < ?
        """,
        (int(current_block_code),),
    ):
        prior_owner[int(idx)] = True

    prior_dup = np.zeros(len(h1), dtype=bool)
    for idx, in con.execute(
        """
        SELECT c.idx
        FROM chunk_lookup c
        JOIN seen_block s ON c.h1=s.h1 AND c.h2=s.h2 AND c.y=s.y
        """
    ):
        prior_dup[int(idx)] = True

    con.execute("DROP TABLE chunk_lookup")
    return prior_owner, prior_dup


def insert_retained(con, h1, h2, y, block_code):
    con.executemany(
        "INSERT OR IGNORE INTO seen_block(h1,h2,y) VALUES(?,?,?)",
        [(int(a), int(b), int(yy)) for a, b, yy in zip(h1, h2, y)],
    )
    con.executemany(
        "INSERT OR IGNORE INTO owner(h1,h2,block) VALUES(?,?,?)",
        [(int(a), int(b), int(block_code)) for a, b in zip(h1, h2)],
    )
    con.commit()


def build_p3(
    sources: list[Path],
    features: list[str],
    p3_dir: Path,
    db_path: Path,
    chunk_size: int,
):
    con = init_p3_db(db_path)
    first_write = {}
    block_codes = {"train": 0, "ood": 1, "test": 2}
    stats = {}
    decon_rows = []

    usecols = features + [TIMESTAMP_COL, LABEL_COL]

    print("[P3] Clean cross-day construction...", flush=True)

    for block in ("train", "ood", "test"):
        con.execute("DELETE FROM seen_block")
        con.commit()

        block_sources = [p for p in sources if block_for_date(date_iso(p)) == block]

        input_rows = 0
        dup_removed = 0
        overlap_removed = 0
        output_rows = 0
        benign_out = 0
        attack_out = 0

        print(f"  block={block}", flush=True)

        for path in block_sources:
            print(f"    {date_iso(path)}", flush=True)

            for chunk in pd.read_csv(
                path,
                usecols=usecols,
                chunksize=chunk_size,
                low_memory=False,
            ):
                input_rows += len(chunk)

                x = canonical_features(chunk, features)
                y = binary_label(chunk[LABEL_COL])
                if y.isna().any():
                    raise RuntimeError(f"Unmappable labels in cleaned {path.name}")

                h1, h2 = dual_fp(x)
                yy = y.to_numpy(dtype=np.int8)

                keys = pd.DataFrame({"h1": h1, "h2": h2, "y": yy})
                dup_in_chunk = keys.duplicated(["h1", "h2", "y"], keep="first").to_numpy()
                dup_removed += int(dup_in_chunk.sum())

                keep0 = ~dup_in_chunk
                if not keep0.all():
                    idx = np.flatnonzero(keep0)
                    chunk = chunk.iloc[idx].copy()
                    x = x.iloc[idx].copy()
                    y = y.iloc[idx].copy()
                    h1, h2, yy = h1[keep0], h2[keep0], yy[keep0]

                if len(chunk) == 0:
                    continue

                prior_owner, prior_dup = lookup_prior(
                    con, h1, h2, yy, block_codes[block]
                )

                overlap_removed += int(prior_owner.sum())
                block_dup = prior_dup & ~prior_owner
                dup_removed += int(block_dup.sum())

                keep = ~(prior_owner | block_dup)
                if not keep.any():
                    continue

                idx = np.flatnonzero(keep)
                kept_chunk = chunk.iloc[idx].copy()
                kept_x = x.iloc[idx].copy()
                kept_h1, kept_h2, kept_yy = h1[keep], h2[keep], yy[keep]

                out = kept_x.copy()
                out[TIMESTAMP_COL] = kept_chunk[TIMESTAMP_COL].astype("string")
                out[LABEL_COL] = kept_chunk[LABEL_COL].astype("string")
                out = out[features + [TIMESTAMP_COL, LABEL_COL]]

                append_csv(out, p3_dir / f"{block}.csv", first_write)
                insert_retained(con, kept_h1, kept_h2, kept_yy, block_codes[block])

                output_rows += len(out)
                benign_out += int((kept_yy == 0).sum())
                attack_out += int((kept_yy == 1).sum())

        if input_rows - dup_removed - overlap_removed != output_rows:
            raise RuntimeError(
                f"P3 arithmetic failed for {block}: "
                f"{input_rows}-{dup_removed}-{overlap_removed}!={output_rows}"
            )

        stats[("P3_clean_cross_day", block)] = [benign_out, attack_out]
        decon_rows.append(
            {
                "protocol": "P3_clean_cross_day",
                "split": block,
                "input_rows": input_rows,
                "within_block_duplicates_removed": dup_removed,
                "prior_block_predictor_overlap_removed": overlap_removed,
                "output_rows": output_rows,
                "benign_output": benign_out,
                "attack_output": attack_out,
            }
        )

        print(
            f"    input={input_rows:,} block_dup={dup_removed:,} "
            f"prior_overlap={overlap_removed:,} output={output_rows:,}",
            flush=True,
        )

    owner_rows = con.execute("SELECT COUNT(*) FROM owner").fetchone()[0]
    total_p3 = sum(v[0] + v[1] for v in stats.values())
    owner_invariant = int(owner_rows) == int(total_p3)

    con.close()
    return stats, pd.DataFrame(decon_rows), owner_invariant


def protocol_summary_df(stats: dict) -> pd.DataFrame:
    order = {
        ("P1_random", "train"): 0,
        ("P1_random", "validation"): 1,
        ("P1_random", "test"): 2,
        ("P2_cross_day", "train"): 3,
        ("P2_cross_day", "ood"): 4,
        ("P2_cross_day", "test"): 5,
        ("P3_clean_cross_day", "train"): 6,
        ("P3_clean_cross_day", "ood"): 7,
        ("P3_clean_cross_day", "test"): 8,
    }
    rows = []
    for (protocol, split), (benign, attack) in stats.items():
        n = benign + attack
        rows.append(
            {
                "protocol": protocol,
                "split": split,
                "rows": n,
                "benign": benign,
                "attack": attack,
                "attack_fraction": attack / n if n else np.nan,
                "_order": order[(protocol, split)],
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def write_protocol_table(path: Path, df: pd.DataFrame):
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Frozen CSE-CIC-IDS2018 evaluation protocols.}",
        r"\label{tab:csecic2018-protocols}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Protocol & Split & Rows & Benign & Attack & Attack fraction \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        protocol_tex = str(r["protocol"]).replace("_", r"\_")
        lines.append(
            f"{protocol_tex} & {r['split']} & {int(r['rows']):,} & "
            f"{int(r['benign']):,} & {int(r['attack']):,} & "
            f"{r['attack_fraction']:.6f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_p3_table(path: Path, df: pd.DataFrame):
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{P3 clean cross-day deduplication and cross-block decontamination.}",
        r"\label{tab:csecic2018-p3-decontamination}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Split & Input & Within-block duplicates & Prior-block overlap & Output \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['split']} & {int(r['input_rows']):,} & "
            f"{int(r['within_block_duplicates_removed']):,} & "
            f"{int(r['prior_block_predictor_overlap_removed']):,} & "
            f"{int(r['output_rows']):,} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_figure(path: Path, csv_name: str):
    tex = rf"""
\begin{{figure*}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    width=0.97\textwidth,
    height=8cm,
    ylabel={{Attack fraction}},
    symbolic x coords={{
        P1-train,P1-validation,P1-test,
        P2-train,P2-ood,P2-test,
        P3-train,P3-ood,P3-test
    }},
    xtick=data,
    x tick label style={{rotate=45,anchor=east}},
    ymin=0,
    ymax=0.30,
    grid=major,
]
\addplot table[
    x=plot_label,
    y=attack_fraction,
    col sep=comma
]{{paper/figure_data/{csv_name}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{Attack prevalence across the frozen CSE-CIC-IDS2018 protocol splits.}}
\label{{fig:csecic2018-protocol-attack-fraction}}
\end{{figure*}}
"""
    path.write_text(textwrap.dedent(tex).strip() + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = ap.parse_args()

    t0 = time.perf_counter()

    root = project_root()
    dataset_dir = root / "datasets" / DATASET
    raw_dir = dataset_dir / "raw" / "ProcessedTraffic"
    clean_dir = dataset_dir / "interim" / "cleaned_by_source"
    audit_dir = dataset_dir / "audit"
    splits_dir = dataset_dir / "splits"

    p1_dir = splits_dir / "P1_random"
    p2_dir = splits_dir / "P2_cross_day"
    p3_dir = splits_dir / "P3_clean_cross_day"

    table_dir = root / "paper" / "latex" / "tables"
    fig_dir = root / "paper" / "latex" / "figures"
    fig_data_dir = root / "paper" / "figure_data"

    for d in [splits_dir, table_dir, fig_dir, fig_data_dir]:
        d.mkdir(parents=True, exist_ok=True)
    for d in [p1_dir, p2_dir, p3_dir]:
        prepare_dir(d)

    raw_sources = sort_by_date(raw_dir.glob("*.csv"))
    clean_sources = sort_by_date(clean_dir.glob("*.csv"))

    if len(raw_sources) != 10 or len(clean_sources) != 10:
        raise RuntimeError(
            f"Expected 10 raw and 10 cleaned sources; "
            f"raw={len(raw_sources)} cleaned={len(clean_sources)}"
        )

    source_dates = {date_iso(p) for p in raw_sources}
    frozen_dates = TRAIN_DATES | OOD_DATES | TEST_DATES
    if source_dates != frozen_dates:
        raise RuntimeError("Source dates do not match frozen protocol dates.")

    print("Step 03 - CSE-CIC-IDS2018 protocol construction")
    print("Verifying raw hashes...", flush=True)
    verify_source_hashes(raw_dir, audit_dir / "source_hashes.sha256")
    print("Raw source hashes: OK", flush=True)

    schema = pd.read_csv(audit_dir / "schema_common_features.csv")
    features = schema["feature"].astype(str).tolist()
    if len(features) != 78:
        raise RuntimeError(f"Expected 78 common features, found {len(features)}")

    stats12, p1meta = build_p1_p2(
        raw_sources, features, p1_dir, p2_dir, args.chunk_size
    )

    db_path = splits_dir / "_p3_protocol_state.sqlite"
    stats3, p3_decon, p3_owner_invariant = build_p3(
        clean_sources, features, p3_dir, db_path, args.chunk_size
    )

    all_stats = {**stats12, **stats3}
    summary = protocol_summary_df(all_stats)
    summary.to_csv(splits_dir / "protocol_summary.csv", index=False)
    p3_decon.to_csv(splits_dir / "p3_decontamination_summary.csv", index=False)

    raw_valid_total = int(p1meta["raw_benign"] + p1meta["raw_attack"])
    p1_total = int(summary.loc[summary["protocol"] == "P1_random", "rows"].sum())
    p2_total = int(summary.loc[summary["protocol"] == "P2_cross_day", "rows"].sum())

    p1_total_ok = p1_total == raw_valid_total
    p2_total_ok = p2_total == raw_valid_total
    p3_arithmetic_ok = bool(
        np.all(
            p3_decon["input_rows"]
            - p3_decon["within_block_duplicates_removed"]
            - p3_decon["prior_block_predictor_overlap_removed"]
            == p3_decon["output_rows"]
        )
    )

    all_ok = p1_total_ok and p2_total_ok and p3_arithmetic_ok and p3_owner_invariant

    invariant_lines = [
        "CSE-CIC-IDS2018 Step 03 Protocol Invariants",
        "=" * 72,
        f"raw_structurally_valid_rows={raw_valid_total}",
        f"p1_total_rows={p1_total}",
        f"p1_total_ok={p1_total_ok}",
        f"p2_total_rows={p2_total}",
        f"p2_total_ok={p2_total_ok}",
        f"p3_arithmetic_ok={p3_arithmetic_ok}",
        f"p3_unique_predictor_owner_invariant={p3_owner_invariant}",
        "p3_cross_block_predictor_overlap=0 (owner-first construction)",
        f"ALL_INVARIANTS_OK={all_ok}",
    ]
    (splits_dir / "split_invariants.txt").write_text(
        "\n".join(invariant_lines) + "\n", encoding="utf-8"
    )

    if not all_ok:
        raise RuntimeError(
            "Protocol invariant failure. See datasets/CSE-CIC-IDS2018/splits/split_invariants.txt"
        )

    write_protocol_table(table_dir / "table_csecic2018_protocols.tex", summary)
    write_p3_table(table_dir / "table_csecic2018_p3_decontamination.tex", p3_decon)

    fig_data = summary[["protocol", "split", "attack_fraction", "rows", "attack"]].copy()
    fig_data["plot_label"] = (
        fig_data["protocol"].str.extract(r"^(P\d)")[0] + "-" + fig_data["split"]
    )
    fig_csv = "fig_csecic2018_protocol_attack_fraction.csv"
    fig_data[["plot_label", "attack_fraction", "rows", "attack"]].to_csv(
        fig_data_dir / fig_csv, index=False
    )
    write_figure(fig_dir / "fig_csecic2018_protocol_attack_fraction.tex", fig_csv)

    wall = time.perf_counter() - t0

    text = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 03 Frozen Protocols",
        "=" * 78,
        "",
        "P1_random: pooled structurally-valid raw corpus; exact binary-stratified 70/15/15; seed=0.",
        "P2_cross_day: train=14,15,16,20,21 Feb; OOD=22,23 Feb; test=28 Feb,1,2 Mar.",
        "P3_clean_cross_day: same blocks using Step-02 cleaned sources, within-block exact dedup,",
        "predictor-only train -> OOD -> test decontamination.",
        "",
    ]

    for _, r in summary.iterrows():
        text.append(
            f"{r['protocol']} / {r['split']}: rows={int(r['rows']):,}, "
            f"benign={int(r['benign']):,}, attack={int(r['attack']):,}, "
            f"attack_fraction={r['attack_fraction']:.6f}"
        )

    text += ["", "P3 DECONTAMINATION:"]
    for _, r in p3_decon.iterrows():
        text.append(
            f"{r['split']}: input={int(r['input_rows']):,}, "
            f"within_block_duplicates_removed={int(r['within_block_duplicates_removed']):,}, "
            f"prior_block_overlap_removed={int(r['prior_block_predictor_overlap_removed']):,}, "
            f"output={int(r['output_rows']):,}"
        )

    text += ["", f"Wall time seconds: {wall:.3f}", f"ALL_INVARIANTS_OK={all_ok}"]

    (splits_dir / "protocol_summary.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8"
    )

    try:
        db_path.unlink()
    except FileNotFoundError:
        pass

    print()
    print("Protocol construction completed successfully.")
    print(summary.to_string(index=False))
    print()
    print(p3_decon.to_string(index=False))
    print()
    print(f"ALL_INVARIANTS_OK={all_ok}")


if __name__ == "__main__":
    main()
