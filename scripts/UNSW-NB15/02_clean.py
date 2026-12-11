
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 02: Cleaning and exact decontamination

Purpose
-------
Create cleaned UNSW-NB15 training/testing files from the original read-only
sources, following a predeclared and fully traceable policy:

1. Identify exact predictive-feature vectors associated with BOTH binary labels
   in the combined official train+test corpus.
2. Remove ALL occurrences of those contradictory vectors from both splits.
3. Deduplicate each split internally using predictive features + label
   (keep the first original occurrence).
4. Remove from TEST every remaining row whose exact predictive-feature vector
   occurs in the cleaned TRAIN split, irrespective of label.
5. Preserve the original schema (including id and attack_cat) for traceability,
   while id and attack_cat remain excluded from predictors.

No imputation, encoding, scaling, feature selection, partitioning, or modeling
is performed here.

Run from project root:
    python scripts/UNSW-NB15/02_clean.py

Inputs
------
datasets/UNSW-NB15/raw/
    UNSW_NB15_training-set.csv
    UNSW_NB15_testing-set.csv

datasets/UNSW-NB15/audit/
    source_hashes.sha256

Outputs
-------
datasets/UNSW-NB15/interim/
    UNSW_NB15_training-clean.csv
    UNSW_NB15_testing-clean.csv
    cleaning_report.csv
    cleaning_operational_metrics.csv
    cleaned_hashes.sha256
    cleaning_summary.txt

datasets/UNSW-NB15/diagnostics/contamination/
    conflicting_feature_vectors_removed.csv

logs/UNSW-NB15/
    02_clean.log
"""

from __future__ import annotations

import hashlib
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_NAME = "UNSW-NB15"
TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"

CLEAN_TRAIN_FILE = "UNSW_NB15_training-clean.csv"
CLEAN_TEST_FILE = "UNSW_NB15_testing-clean.csv"

EXCLUDED_FROM_PREDICTORS = {"id", "attack_cat", "label"}


def find_project_root(script_path: Path) -> Path:
    candidate = script_path.resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd

    raise RuntimeError(
        "Could not infer OpenIDSBench project root. "
        "Run from the repository root or keep this file under scripts/UNSW-NB15/."
    )


PROJECT_ROOT = find_project_root(Path(__file__))

COMMON_DIR = PROJECT_ROOT / "scripts" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from benchmarking import ResourceMonitor  # noqa: E402


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("openidsbench.unsw.clean")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_file(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed SHA256 line: {raw_line!r}")
        digest = parts[0]
        filename = parts[-1]
        values[filename] = digest
    return values


def validate_sources(
    train_path: Path,
    test_path: Path,
    source_hash_path: Path,
) -> dict[str, str]:
    if not source_hash_path.exists():
        raise FileNotFoundError(
            f"Missing source hash manifest: {source_hash_path}. "
            "Run 01_audit.py first."
        )

    expected = parse_sha256_file(source_hash_path)
    actual = {
        TRAIN_FILE: sha256_file(train_path),
        TEST_FILE: sha256_file(test_path),
    }

    for filename, digest in actual.items():
        expected_digest = expected.get(filename)
        if expected_digest is None:
            raise ValueError(f"{filename} is missing from {source_hash_path}")
        if digest != expected_digest:
            raise RuntimeError(
                f"Source integrity check failed for {filename}.\n"
                f"Expected: {expected_digest}\n"
                f"Actual:   {digest}"
            )

    return actual


def validate_schema(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    if list(train.columns) != list(test.columns):
        raise ValueError("Training and testing schemas differ.")

    required = {"id", "attack_cat", "label"}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    predictors = [
        c for c in train.columns
        if c not in EXCLUDED_FROM_PREDICTORS
    ]

    if len(predictors) != 42:
        raise ValueError(
            f"Expected 42 predictive features, found {len(predictors)}."
        )

    return predictors


def exact_conflicting_vectors(
    train: pd.DataFrame,
    test: pd.DataFrame,
    predictors: list[str],
) -> pd.DataFrame:
    """
    Return exact predictive vectors that are associated with both label=0
    and label=1 in the combined official corpus.

    Exact pandas equality/grouping is used; hashes are NOT used to decide rows.
    """
    combined = pd.concat(
        [
            train[predictors + ["label"]].assign(_source_split="train"),
            test[predictors + ["label"]].assign(_source_split="test"),
        ],
        ignore_index=True,
    )

    label_cardinality = (
        combined
        .groupby(predictors, dropna=False, sort=False)["label"]
        .nunique()
        .reset_index(name="n_labels")
    )

    conflict_keys = label_cardinality[
        label_cardinality["n_labels"] > 1
    ][predictors].copy()

    return conflict_keys


def remove_exact_keys(
    df: pd.DataFrame,
    keys: pd.DataFrame,
    predictors: list[str],
) -> tuple[pd.DataFrame, int]:
    if keys.empty:
        return df.copy(), 0

    marker = keys.drop_duplicates().assign(_remove_exact_key=1)

    marked = df.merge(
        marker,
        on=predictors,
        how="left",
        sort=False,
    )

    remove_mask = marked["_remove_exact_key"].eq(1)
    removed = int(remove_mask.sum())

    cleaned = (
        marked.loc[~remove_mask, df.columns]
        .copy()
        .reset_index(drop=True)
    )

    return cleaned, removed


def count_exact_overlap_vectors(
    train: pd.DataFrame,
    test: pd.DataFrame,
    predictors: list[str],
) -> int:
    train_keys = train[predictors].drop_duplicates()
    test_keys = test[predictors].drop_duplicates()

    overlap = train_keys.merge(
        test_keys,
        on=predictors,
        how="inner",
    )
    return int(len(overlap))


def count_test_rows_overlapping_train(
    train: pd.DataFrame,
    test: pd.DataFrame,
    predictors: list[str],
) -> int:
    train_keys = (
        train[predictors]
        .drop_duplicates()
        .assign(_seen_in_train=1)
    )

    marked = test.merge(
        train_keys,
        on=predictors,
        how="left",
        sort=False,
    )

    return int(marked["_seen_in_train"].eq(1).sum())


def class_counts(df: pd.DataFrame) -> tuple[int, int]:
    counts = df["label"].value_counts().to_dict()
    return int(counts.get(0, 0)), int(counts.get(1, 0))


def main() -> int:
    root = PROJECT_ROOT

    raw_dir = root / "datasets" / DATASET_NAME / "raw"
    audit_dir = root / "datasets" / DATASET_NAME / "audit"
    interim_dir = root / "datasets" / DATASET_NAME / "interim"
    contamination_dir = (
        root / "datasets" / DATASET_NAME /
        "diagnostics" / "contamination"
    )
    log_dir = root / "logs" / DATASET_NAME

    interim_dir.mkdir(parents=True, exist_ok=True)
    contamination_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "02_clean.log")

    train_path = raw_dir / TRAIN_FILE
    test_path = raw_dir / TEST_FILE
    source_hash_path = audit_dir / "source_hashes.sha256"

    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if not test_path.exists():
        raise FileNotFoundError(test_path)

    logger.info("Project root: %s", root)
    logger.info("Starting UNSW-NB15 cleaning/decontamination.")

    logger.info("Verifying source-file integrity.")
    source_hashes = validate_sources(
        train_path,
        test_path,
        source_hash_path,
    )
    logger.info("Source hashes match the audit manifest.")

    resource_monitor = ResourceMonitor(sample_interval_s=0.05)
    resource_monitor.__enter__()

    load_start = time.perf_counter()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    load_time_s = time.perf_counter() - load_start

    predictors = validate_schema(train, test)

    original_train_n = len(train)
    original_test_n = len(test)
    total_original_n = original_train_n + original_test_n

    logger.info(
        "Loaded train=%s rows and test=%s rows in %.3f s.",
        original_train_n,
        original_test_n,
        load_time_s,
    )
    logger.info("Predictive features: %s", len(predictors))

    # ------------------------------------------------------------------
    # STEP 1: contradictory exact predictive vectors
    # ------------------------------------------------------------------
    logger.info(
        "Step 1/3: identifying exact predictor vectors with conflicting labels."
    )

    conflict_keys = exact_conflicting_vectors(
        train,
        test,
        predictors,
    )

    n_conflicting_vectors = len(conflict_keys)

    train_after_conflicts, removed_train_conflicts = remove_exact_keys(
        train,
        conflict_keys,
        predictors,
    )

    test_after_conflicts, removed_test_conflicts = remove_exact_keys(
        test,
        conflict_keys,
        predictors,
    )

    logger.info(
        "Conflicting vectors=%s | removed train rows=%s | removed test rows=%s",
        n_conflicting_vectors,
        removed_train_conflicts,
        removed_test_conflicts,
    )

    pd.DataFrame([{
        "conflicting_predictor_vectors": n_conflicting_vectors,
        "train_rows_removed": removed_train_conflicts,
        "test_rows_removed": removed_test_conflicts,
    }]).to_csv(
        contamination_dir /
        "conflicting_feature_vectors_removed.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # STEP 2: internal exact deduplication
    # ------------------------------------------------------------------
    logger.info(
        "Step 2/3: deduplicating each split by predictors + label."
    )

    train_before_dedup = len(train_after_conflicts)
    test_before_dedup = len(test_after_conflicts)

    train_clean = (
        train_after_conflicts
        .drop_duplicates(
            subset=predictors + ["label"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    test_dedup = (
        test_after_conflicts
        .drop_duplicates(
            subset=predictors + ["label"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    removed_train_internal_duplicates = (
        train_before_dedup - len(train_clean)
    )
    removed_test_internal_duplicates = (
        test_before_dedup - len(test_dedup)
    )

    logger.info(
        "Removed internal duplicates | train=%s | test=%s",
        removed_train_internal_duplicates,
        removed_test_internal_duplicates,
    )

    # ------------------------------------------------------------------
    # STEP 3: cross-split exact decontamination
    # ------------------------------------------------------------------
    logger.info(
        "Step 3/3: removing TEST rows whose predictors occur in cleaned TRAIN."
    )

    train_keys = (
        train_clean[predictors]
        .drop_duplicates()
        .assign(_seen_in_train=1)
    )

    test_marked = test_dedup.merge(
        train_keys,
        on=predictors,
        how="left",
        sort=False,
    )

    cross_overlap_mask = test_marked["_seen_in_train"].eq(1)
    removed_test_cross_overlap = int(cross_overlap_mask.sum())

    test_clean = (
        test_marked.loc[
            ~cross_overlap_mask,
            test_dedup.columns,
        ]
        .copy()
        .reset_index(drop=True)
    )

    logger.info(
        "Removed TEST rows due to exact train-test predictor overlap=%s",
        removed_test_cross_overlap,
    )

    # ------------------------------------------------------------------
    # FINAL INVARIANTS
    # ------------------------------------------------------------------
    final_overlap_vectors = count_exact_overlap_vectors(
        train_clean,
        test_clean,
        predictors,
    )

    final_overlap_test_rows = count_test_rows_overlapping_train(
        train_clean,
        test_clean,
        predictors,
    )

    remaining_conflicts = len(
        exact_conflicting_vectors(
            train_clean,
            test_clean,
            predictors,
        )
    )

    train_internal_duplicates = int(
        train_clean
        .duplicated(
            subset=predictors + ["label"],
            keep=False,
        )
        .sum()
    )

    test_internal_duplicates = int(
        test_clean
        .duplicated(
            subset=predictors + ["label"],
            keep=False,
        )
        .sum()
    )

    if remaining_conflicts != 0:
        raise RuntimeError(
            f"Cleaning invariant failed: {remaining_conflicts} conflicting "
            "predictor vectors remain."
        )

    if train_internal_duplicates != 0:
        raise RuntimeError(
            f"Cleaning invariant failed: {train_internal_duplicates} "
            "duplicate train rows remain."
        )

    if test_internal_duplicates != 0:
        raise RuntimeError(
            f"Cleaning invariant failed: {test_internal_duplicates} "
            "duplicate test rows remain."
        )

    if final_overlap_vectors != 0 or final_overlap_test_rows != 0:
        raise RuntimeError(
            "Cleaning invariant failed: exact train-test predictor overlap remains."
        )

    if list(train_clean.columns) != list(train.columns):
        raise RuntimeError("Training schema changed during cleaning.")

    if list(test_clean.columns) != list(test.columns):
        raise RuntimeError("Testing schema changed during cleaning.")

    # ------------------------------------------------------------------
    # WRITE CLEANED DATA
    # ------------------------------------------------------------------
    clean_train_path = interim_dir / CLEAN_TRAIN_FILE
    clean_test_path = interim_dir / CLEAN_TEST_FILE

    train_clean.to_csv(clean_train_path, index=False)
    test_clean.to_csv(clean_test_path, index=False)

    clean_hashes = {
        CLEAN_TRAIN_FILE: sha256_file(clean_train_path),
        CLEAN_TEST_FILE: sha256_file(clean_test_path),
    }

    (interim_dir / "cleaned_hashes.sha256").write_text(
        f"{clean_hashes[CLEAN_TRAIN_FILE]}  {CLEAN_TRAIN_FILE}\n"
        f"{clean_hashes[CLEAN_TEST_FILE]}  {CLEAN_TEST_FILE}\n",
        encoding="utf-8",
    )

    final_train_benign, final_train_attack = class_counts(train_clean)
    final_test_benign, final_test_attack = class_counts(test_clean)

    report_rows = [
        {
            "step_order": 0,
            "operation": "original",
            "split": "train",
            "rows_before": original_train_n,
            "rows_removed": 0,
            "rows_after": original_train_n,
        },
        {
            "step_order": 0,
            "operation": "original",
            "split": "test",
            "rows_before": original_test_n,
            "rows_removed": 0,
            "rows_after": original_test_n,
        },
        {
            "step_order": 1,
            "operation": "remove_conflicting_predictor_vectors",
            "split": "train",
            "rows_before": original_train_n,
            "rows_removed": removed_train_conflicts,
            "rows_after": len(train_after_conflicts),
        },
        {
            "step_order": 1,
            "operation": "remove_conflicting_predictor_vectors",
            "split": "test",
            "rows_before": original_test_n,
            "rows_removed": removed_test_conflicts,
            "rows_after": len(test_after_conflicts),
        },
        {
            "step_order": 2,
            "operation": "internal_dedup_predictors_plus_label",
            "split": "train",
            "rows_before": train_before_dedup,
            "rows_removed": removed_train_internal_duplicates,
            "rows_after": len(train_clean),
        },
        {
            "step_order": 2,
            "operation": "internal_dedup_predictors_plus_label",
            "split": "test",
            "rows_before": test_before_dedup,
            "rows_removed": removed_test_internal_duplicates,
            "rows_after": len(test_dedup),
        },
        {
            "step_order": 3,
            "operation": "remove_test_predictor_overlap_with_clean_train",
            "split": "test",
            "rows_before": len(test_dedup),
            "rows_removed": removed_test_cross_overlap,
            "rows_after": len(test_clean),
        },
    ]

    pd.DataFrame(report_rows).to_csv(
        interim_dir / "cleaning_report.csv",
        index=False,
    )

    resource_monitor.__exit__(None, None, None)
    resource_metrics = resource_monitor.metrics.to_dict()
    wall_time_s = resource_metrics["wall_time_s"]

    operational = {
        "dataset": DATASET_NAME,
        "stage": "02_clean",
        "original_train_rows": original_train_n,
        "original_test_rows": original_test_n,
        "original_total_rows": total_original_n,
        "final_train_rows": len(train_clean),
        "final_test_rows": len(test_clean),
        "final_total_rows": len(train_clean) + len(test_clean),
        "csv_load_time_s": load_time_s,
        **resource_metrics,
        "throughput_input_rows_s": total_original_n / wall_time_s,
    }

    pd.DataFrame([operational]).to_csv(
        interim_dir / "cleaning_operational_metrics.csv",
        index=False,
    )

    total_train_removed = original_train_n - len(train_clean)
    total_test_removed = original_test_n - len(test_clean)

    summary_lines = [
        f"OpenIDSBench - {DATASET_NAME} - Cleaning Summary",
        "=" * 68,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        "",
        "POLICY",
        "1. Remove all occurrences of exact predictor vectors with conflicting labels.",
        "2. Deduplicate each split by predictors + label (keep first).",
        "3. Remove TEST rows whose predictor vector appears in cleaned TRAIN.",
        "",
        "SOURCE INTEGRITY",
        f"{TRAIN_FILE}: {source_hashes[TRAIN_FILE]}",
        f"{TEST_FILE}: {source_hashes[TEST_FILE]}",
        "",
        "STEP 1 - CONFLICTING LABELS",
        f"Conflicting exact predictor vectors: {n_conflicting_vectors}",
        f"Train rows removed: {removed_train_conflicts}",
        f"Test rows removed: {removed_test_conflicts}",
        "",
        "STEP 2 - INTERNAL DEDUPLICATION",
        f"Train duplicate rows removed: {removed_train_internal_duplicates}",
        f"Test duplicate rows removed: {removed_test_internal_duplicates}",
        "",
        "STEP 3 - CROSS-SPLIT DECONTAMINATION",
        f"Test rows removed due to predictor overlap with train: {removed_test_cross_overlap}",
        "",
        "FINAL DATA",
        f"Train rows: {len(train_clean)}",
        f"Train benign: {final_train_benign}",
        f"Train attack: {final_train_attack}",
        f"Train attack ratio: {train_clean['label'].mean():.6f}",
        f"Test rows: {len(test_clean)}",
        f"Test benign: {final_test_benign}",
        f"Test attack: {final_test_attack}",
        f"Test attack ratio: {test_clean['label'].mean():.6f}",
        f"Train total rows removed: {total_train_removed}",
        f"Test total rows removed: {total_test_removed}",
        "",
        "FINAL INVARIANTS",
        f"Conflicting predictor vectors remaining: {remaining_conflicts}",
        f"Train internal duplicate rows remaining: {train_internal_duplicates}",
        f"Test internal duplicate rows remaining: {test_internal_duplicates}",
        f"Unique train-test predictor-vector overlap: {final_overlap_vectors}",
        f"Test rows whose predictors appear in train: {final_overlap_test_rows}",
        "",
        "CLEANED FILE HASHES",
        f"{CLEAN_TRAIN_FILE}: {clean_hashes[CLEAN_TRAIN_FILE]}",
        f"{CLEAN_TEST_FILE}: {clean_hashes[CLEAN_TEST_FILE]}",
        "",
        "PROCESSING EFFICIENCY",
        f"CSV load time (s): {load_time_s:.6f}",
        f"Wall time (s): {operational['wall_time_s']:.6f}",
        f"Process CPU time (s): {operational['process_cpu_time_s']:.6f}",
        f"Peak RSS (MB): {operational['peak_rss_mb']:.3f}",
        f"Average CPU cores used: {operational['avg_cpu_cores_used']:.3f}",
        f"Throughput (input rows/s): {operational['throughput_input_rows_s']:.3f}",
        "",
        "NOTE",
        "The original files in raw/ were not modified.",
    ]

    (interim_dir / "cleaning_summary.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    logger.info("Cleaning/decontamination completed successfully.")
    logger.info(
        "Final train=%s rows | final test=%s rows",
        len(train_clean),
        len(test_clean),
    )
    logger.info(
        "Final exact train-test predictor overlap=%s",
        final_overlap_vectors,
    )
    logger.info(
        "Efficiency | wall=%.3f s | cpu=%.3f s | peak_rss=%.2f MB | throughput=%.2f rows/s",
        operational["wall_time_s"],
        operational["process_cpu_time_s"],
        operational["peak_rss_mb"],
        operational["throughput_input_rows_s"],
    )

    print()
    print("Cleaning results")
    print("----------------")
    print(f"Conflicting exact predictor vectors: {n_conflicting_vectors:,}")
    print(f"Removed train rows due to conflicts: {removed_train_conflicts:,}")
    print(f"Removed test rows due to conflicts: {removed_test_conflicts:,}")
    print(
        "Removed train internal duplicates: "
        f"{removed_train_internal_duplicates:,}"
    )
    print(
        "Removed test internal duplicates: "
        f"{removed_test_internal_duplicates:,}"
    )
    print(
        "Removed test rows overlapping cleaned train: "
        f"{removed_test_cross_overlap:,}"
    )
    print()
    print(f"Final train rows: {len(train_clean):,}")
    print(
        f"  Benign: {final_train_benign:,} | "
        f"Attack: {final_train_attack:,} | "
        f"Attack ratio: {train_clean['label'].mean():.6f}"
    )
    print(f"Final test rows: {len(test_clean):,}")
    print(
        f"  Benign: {final_test_benign:,} | "
        f"Attack: {final_test_attack:,} | "
        f"Attack ratio: {test_clean['label'].mean():.6f}"
    )
    print()
    print("Final invariants")
    print("----------------")
    print(f"Remaining conflicting predictor vectors: {remaining_conflicts}")
    print(f"Remaining train duplicate rows: {train_internal_duplicates}")
    print(f"Remaining test duplicate rows: {test_internal_duplicates}")
    print(f"Train-test exact predictor overlap: {final_overlap_vectors}")
    print(f"Overlapping test rows: {final_overlap_test_rows}")
    print()
    print("Processing efficiency")
    print("---------------------")
    print(f"CSV load time: {load_time_s:.3f} s")
    print(f"Total wall time: {operational['wall_time_s']:.3f} s")
    print(f"Process CPU time: {operational['process_cpu_time_s']:.3f} s")
    print(f"Peak RSS: {operational['peak_rss_mb']:.2f} MB")
    print(
        "Average CPU cores used: "
        f"{operational['avg_cpu_cores_used']:.2f}"
    )
    print(
        "Throughput: "
        f"{operational['throughput_input_rows_s']:.2f} input rows/s"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
