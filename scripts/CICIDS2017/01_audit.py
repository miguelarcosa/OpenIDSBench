
#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import logging
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import sklearn

DATASET = "CICIDS2017"
BENIGN_TOKEN = "BENIGN"


class ResourceSampler:
    def __init__(self, interval_s=0.05):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()

    def _cpu(self):
        t = self.process.cpu_times()
        return float(t.user + t.system)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval_s)

    def __enter__(self):
        self.rss_start = self.process.memory_info().rss
        self.peak_rss = self.rss_start
        self.cpu_start = self._cpu()
        self.wall_start = time.perf_counter()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.wall_end = time.perf_counter()
        self.cpu_end = self._cpu()
        self.stop_event.set()
        self.thread.join(timeout=2)
        self.rss_end = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, self.rss_end)

    def metrics(self):
        mb = 1024.0 ** 2
        return {
            "wall_time_s": self.wall_end - self.wall_start,
            "process_cpu_time_s": self.cpu_end - self.cpu_start,
            "rss_start_mb": self.rss_start / mb,
            "rss_end_mb": self.rss_end / mb,
            "peak_rss_mb": self.peak_rss / mb,
            "delta_peak_rss_mb": (self.peak_rss - self.rss_start) / mb,
        }


def project_root():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd
    raise RuntimeError("Could not infer OpenIDSBench project root.")


def setup_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("openidsbench.cicids2017.audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_columns(df):
    cols = [" ".join(str(c).strip().split()) for c in df.columns]
    if len(cols) != len(set(cols)):
        raise RuntimeError("Column normalization produced duplicate names.")
    df.columns = cols
    return df


def label_column(columns):
    matches = [c for c in columns if c.strip().lower() == "label"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one Label column; found {matches}")
    return matches[0]


def to_binary(series):
    s = series.astype("string").str.strip()
    if s.isna().any():
        raise RuntimeError("Missing values found in Label column.")
    return (s.str.upper() != BENIGN_TOKEN).astype(np.int8).to_numpy()


def row_hash(df):
    return pd.util.hash_pandas_object(
        df,
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64, copy=False)


def duplicate_stats(hashes):
    s = pd.Series(hashes, copy=False)
    return {
        "duplicate_rows": int(s.duplicated(keep=False).sum()),
        "removable_rows_keep_first": int(s.duplicated(keep="first").sum()),
        "unique_fingerprints": int(s.nunique(dropna=False)),
    }


def main():
    root = project_root()
    raw_dir = root / "datasets" / DATASET / "raw"
    audit_dir = root / "datasets" / DATASET / "audit"
    log_dir = root / "logs" / DATASET

    audit_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "01_audit.log")

    files = sorted(p for p in raw_dir.rglob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    logger.info("Found %d CSV source files.", len(files))

    source_rows = []
    label_rows = []
    binary_rows = []
    quality_rows = []
    duplicate_rows = []
    candidate_non_model = []

    all_full_hashes = []
    all_pred_label_hashes = []
    all_pred_hashes = []
    all_binary = []
    all_source_ids = []

    reference_schema = None
    label_col = None
    predictors = None
    constant_probe = {}

    total_rows = 0
    total_bytes = 0
    hash_lines = []

    with ResourceSampler() as sampler:
        for file_id, path in enumerate(files):
            rel = path.relative_to(raw_dir).as_posix()
            file_bytes = path.stat().st_size
            total_bytes += file_bytes
            digest = sha256_file(path)

            logger.info("[%d/%d] Loading %s", file_id + 1, len(files), rel)

            t0 = time.perf_counter()
            df = pd.read_csv(path, low_memory=False)
            load_s = time.perf_counter() - t0

            df = normalize_columns(df)
            current_schema = list(df.columns)
            current_label = label_column(current_schema)

            if reference_schema is None:
                reference_schema = current_schema
                label_col = current_label
                predictors = [c for c in reference_schema if c != label_col]
                constant_probe = {c: set() for c in predictors}

                exact_identifier_names = {
                    "flow id": "flow identifier",
                    "source ip": "source address",
                    "destination ip": "destination address",
                    "src ip": "source address",
                    "dst ip": "destination address",
                    "timestamp": "capture timestamp",
                }
                for c in predictors:
                    key = c.strip().lower()
                    if key in exact_identifier_names:
                        candidate_non_model.append({
                            "feature": c,
                            "reason": exact_identifier_names[key],
                            "recommended_action": "review/exclude",
                        })
            else:
                if current_schema != reference_schema:
                    raise RuntimeError(
                        f"Schema mismatch in {rel} after whitespace normalization."
                    )
                if current_label != label_col:
                    raise RuntimeError(f"Label mismatch in {rel}")

            n = len(df)
            total_rows += n

            y = to_binary(df[label_col])
            labels = df[label_col].astype("string").str.strip()

            for value, count in labels.value_counts(dropna=False).items():
                label_rows.append({
                    "source_file": rel,
                    "label": str(value),
                    "count": int(count),
                    "fraction": float(count / n),
                })

            benign = int((y == 0).sum())
            attack = int((y == 1).sum())

            binary_rows += [
                {
                    "source_file": rel,
                    "binary_label": 0,
                    "class_name": "Benign",
                    "count": benign,
                    "fraction": benign / n,
                },
                {
                    "source_file": rel,
                    "binary_label": 1,
                    "class_name": "Attack",
                    "count": attack,
                    "fraction": attack / n,
                },
            ]

            for c in predictors:
                s = df[c]
                missing = int(s.isna().sum())
                pos_inf = neg_inf = 0

                if pd.api.types.is_numeric_dtype(s):
                    arr = s.to_numpy(dtype=np.float64, copy=False)
                    pos_inf = int(np.isposinf(arr).sum())
                    neg_inf = int(np.isneginf(arr).sum())

                if missing or pos_inf or neg_inf:
                    quality_rows.append({
                        "source_file": rel,
                        "feature": c,
                        "dtype": str(s.dtype),
                        "missing_count": missing,
                        "positive_inf_count": pos_inf,
                        "negative_inf_count": neg_inf,
                    })

                if len(constant_probe[c]) < 2:
                    vals = s.dropna().drop_duplicates().head(2).tolist()
                    for v in vals:
                        constant_probe[c].add(str(v))
                        if len(constant_probe[c]) >= 2:
                            break

            X = df[predictors]

            h_full = row_hash(df)
            h_pred = row_hash(X)
            h_pred_y = row_hash(
                pd.concat(
                    [
                        X,
                        pd.Series(y, name="__binary_label__", index=df.index),
                    ],
                    axis=1,
                )
            )

            for kind, hashes in [
                ("full_row", h_full),
                ("predictors_binary_label", h_pred_y),
                ("predictors_only", h_pred),
            ]:
                stats = duplicate_stats(hashes)
                duplicate_rows.append({
                    "scope": rel,
                    "kind": kind,
                    "rows": n,
                    **stats,
                })

            all_full_hashes.append(h_full)
            all_pred_label_hashes.append(h_pred_y)
            all_pred_hashes.append(h_pred)
            all_binary.append(y)
            all_source_ids.append(np.full(n, file_id, dtype=np.int16))

            source_rows.append({
                "file_id": file_id,
                "source_file": rel,
                "rows": n,
                "columns": len(df.columns),
                "predictor_candidates": len(predictors),
                "benign_rows": benign,
                "attack_rows": attack,
                "attack_fraction": attack / n,
                "file_size_mb": file_bytes / (1024.0 ** 2),
                "load_time_s": load_s,
                "sha256": digest,
            })

            hash_lines.append(f"{digest}  {rel}")

            logger.info(
                "%s | rows=%d benign=%d attack=%d attack_fraction=%.6f load=%.3fs",
                rel, n, benign, attack, attack / n, load_s
            )

            del X
            del df

        # Corpus-level duplicate analysis
        full_all = np.concatenate(all_full_hashes)
        pred_y_all = np.concatenate(all_pred_label_hashes)
        pred_all = np.concatenate(all_pred_hashes)
        y_all = np.concatenate(all_binary)
        source_all = np.concatenate(all_source_ids)

        for kind, hashes in [
            ("full_row", full_all),
            ("predictors_binary_label", pred_y_all),
            ("predictors_only", pred_all),
        ]:
            duplicate_rows.append({
                "scope": "__combined_corpus__",
                "kind": kind,
                "rows": total_rows,
                **duplicate_stats(hashes),
            })

        # Binary conflicts: same predictor fingerprint appears with both labels.
        conflict_base = pd.DataFrame({
            "predictor_hash_uint64": pred_all,
            "binary_label": y_all,
            "source_file_id": source_all,
        })

        nlabels = (
            conflict_base
            .groupby("predictor_hash_uint64", sort=False)["binary_label"]
            .nunique()
        )

        conflict_hashes = nlabels[nlabels > 1].index

        if len(conflict_hashes):
            conflicts = (
                conflict_base[
                    conflict_base["predictor_hash_uint64"].isin(conflict_hashes)
                ]
                .groupby("predictor_hash_uint64", sort=False)
                .agg(
                    total_rows=("binary_label", "size"),
                    benign_rows=("binary_label", lambda s: int((s == 0).sum())),
                    attack_rows=("binary_label", lambda s: int((s == 1).sum())),
                    source_file_count=("source_file_id", "nunique"),
                )
                .reset_index()
            )
            conflicts["predictor_hash_hex"] = conflicts[
                "predictor_hash_uint64"
            ].map(lambda x: f"{int(x):016x}")
            conflicts = conflicts[
                [
                    "predictor_hash_hex",
                    "predictor_hash_uint64",
                    "total_rows",
                    "benign_rows",
                    "attack_rows",
                    "source_file_count",
                ]
            ]
        else:
            conflicts = pd.DataFrame(
                columns=[
                    "predictor_hash_hex",
                    "predictor_hash_uint64",
                    "total_rows",
                    "benign_rows",
                    "attack_rows",
                    "source_file_count",
                ]
            )

    source_df = pd.DataFrame(source_rows)
    label_df = pd.DataFrame(label_rows)
    binary_df = pd.DataFrame(binary_rows)
    dup_df = pd.DataFrame(duplicate_rows)

    quality_df = pd.DataFrame(
        quality_rows,
        columns=[
            "source_file",
            "feature",
            "dtype",
            "missing_count",
            "positive_inf_count",
            "negative_inf_count",
        ],
    )

    non_model_df = pd.DataFrame(
        candidate_non_model,
        columns=["feature", "reason", "recommended_action"],
    )

    constant_df = pd.DataFrame(
        [
            {
                "feature": c,
                "observed_distinct_nonmissing_values_at_most": len(vals),
                "observed_value": next(iter(vals)) if len(vals) == 1 else "",
            }
            for c, vals in constant_probe.items()
            if len(vals) <= 1
        ]
    )

    schema_df = pd.DataFrame(
        [
            {
                "position": i,
                "column": c,
                "role": "label" if c == label_col else "predictor_candidate",
            }
            for i, c in enumerate(reference_schema)
        ]
    )

    conflict_summary = pd.DataFrame([{
        "dataset": DATASET,
        "rows": total_rows,
        "predictor_columns_before_exclusion_review": len(predictors),
        "conflicting_binary_predictor_fingerprints": len(conflicts),
        "rows_affected_by_binary_conflicts": int(
            conflicts["total_rows"].sum() if len(conflicts) else 0
        ),
    }])

    op = sampler.metrics()
    operational_df = pd.DataFrame([{
        "dataset": DATASET,
        "step": "01_audit",
        "source_files": len(files),
        "source_size_mb": total_bytes / (1024.0 ** 2),
        "rows_processed": total_rows,
        **op,
        "throughput_rows_s": total_rows / op["wall_time_s"],
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
    }])

    (audit_dir / "source_hashes.sha256").write_text(
        "\n".join(hash_lines) + "\n",
        encoding="utf-8",
    )

    source_df.to_csv(audit_dir / "source_files.csv", index=False)
    schema_df.to_csv(audit_dir / "schema_profile.csv", index=False)
    label_df.to_csv(audit_dir / "label_distribution_by_file.csv", index=False)
    binary_df.to_csv(audit_dir / "binary_distribution_by_file.csv", index=False)
    quality_df.to_csv(audit_dir / "missing_inf_profile.csv", index=False)
    non_model_df.to_csv(audit_dir / "candidate_non_model_features.csv", index=False)
    constant_df.to_csv(audit_dir / "constant_features.csv", index=False)
    dup_df.to_csv(audit_dir / "duplicate_report.csv", index=False)
    conflicts.to_csv(
        audit_dir / "conflicting_binary_predictor_hashes.csv",
        index=False,
    )
    conflict_summary.to_csv(audit_dir / "conflict_summary.csv", index=False)
    operational_df.to_csv(audit_dir / "operational_metrics.csv", index=False)

    global_binary = (
        binary_df.groupby(["binary_label", "class_name"], as_index=False)["count"]
        .sum()
    )

    combined_dup = dup_df[dup_df["scope"] == "__combined_corpus__"]

    summary = [
        f"OpenIDSBench - {DATASET} - Step 01 Audit",
        "=" * 72,
        f"Source files: {len(files)}",
        f"Total rows: {total_rows}",
        f"Columns: {len(reference_schema)}",
        f"Label column: {label_col}",
        f"Predictor candidates before exclusion review: {len(predictors)}",
        "",
        "BINARY DISTRIBUTION",
    ]

    for _, r in global_binary.iterrows():
        summary.append(
            f"{r['class_name']}: {int(r['count'])} "
            f"({r['count']/total_rows:.6%})"
        )

    summary += [
        "",
        "CORPUS DUPLICATES",
    ]

    for _, r in combined_dup.iterrows():
        summary.append(
            f"{r['kind']}: duplicate_rows={int(r['duplicate_rows'])}, "
            f"removable_keep_first={int(r['removable_rows_keep_first'])}, "
            f"unique={int(r['unique_fingerprints'])}"
        )

    summary += [
        "",
        "BINARY CONFLICTS",
        f"Conflicting predictor fingerprints: {len(conflicts)}",
        f"Rows affected: {int(conflicts['total_rows'].sum()) if len(conflicts) else 0}",
        "",
        "DATA QUALITY",
        f"Features with NaN/+inf/-inf events: {quality_df['feature'].nunique() if len(quality_df) else 0}",
        f"Global constant predictor candidates: {len(constant_df)}",
        f"Candidate identifier/non-model columns: {len(non_model_df)}",
        "",
        "OPERATIONAL",
        f"Wall time: {op['wall_time_s']:.3f} s",
        f"Peak RSS: {op['peak_rss_mb']:.3f} MB",
        f"Throughput: {total_rows/op['wall_time_s']:.2f} rows/s",
        "",
        "NOTE",
        "Raw files were not modified.",
        "Protocol construction is deferred until the per-file class distributions are reviewed.",
    ]

    (audit_dir / "audit_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    logger.info("Audit completed successfully.")

    print()
    print("CICIDS2017 - source files")
    print("-------------------------")
    print(
        source_df[
            [
                "source_file",
                "rows",
                "benign_rows",
                "attack_rows",
                "attack_fraction",
            ]
        ].to_string(index=False)
    )

    print()
    print("Combined duplicate report")
    print("-------------------------")
    print(
        combined_dup[
            [
                "kind",
                "rows",
                "duplicate_rows",
                "removable_rows_keep_first",
                "unique_fingerprints",
            ]
        ].to_string(index=False)
    )

    print()
    print("Conflict summary")
    print("----------------")
    print(conflict_summary.to_string(index=False))

    print()
    print("Audit outputs:", audit_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
