#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_NAME = "UNSW-NB15"
TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"
EXCLUDED_FROM_PREDICTORS = {"id", "attack_cat", "label"}
EXPECTED_CATEGORICAL = ["proto", "service", "state"]


# Import common benchmarking utilities from scripts/common/.
_PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[2]
_COMMON_DIR = _PROJECT_ROOT_FOR_IMPORT / "scripts" / "common"
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))

from benchmarking import ResourceMonitor  # noqa: E402


def find_project_root(script_path: Path) -> Path:
    candidate = script_path.resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd
    raise RuntimeError(
        "Could not infer OpenIDSBench project root. Run from the repository root "
        "or keep this script under scripts/UNSW-NB15/."
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("openidsbench.unsw.audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def validate_schema(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    if list(train.columns) != list(test.columns):
        raise ValueError("Training and testing schemas differ.")
    required = {"id", "attack_cat", "label", *EXPECTED_CATEGORICAL}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    predictors = [c for c in train.columns if c not in EXCLUDED_FROM_PREDICTORS]
    if not predictors:
        raise ValueError("No predictive features were found.")
    return predictors


def count_inf(df: pd.DataFrame) -> int:
    numeric = df.select_dtypes(include=[np.number])
    if numeric.empty:
        return 0
    arr = numeric.to_numpy(dtype=float, copy=False)
    return int(np.isinf(arr).sum())


def dataset_profile(split: str, df: pd.DataFrame, predictors: list[str]) -> dict:
    vc = df["label"].value_counts().to_dict()
    return {
        "dataset": DATASET_NAME,
        "split": split,
        "rows": len(df),
        "columns": df.shape[1],
        "predictive_features": len(predictors),
        "benign_rows": int(vc.get(0, 0)),
        "attack_rows": int(vc.get(1, 0)),
        "attack_ratio": float(df["label"].mean()),
        "missing_values_total": int(df.isna().sum().sum()),
        "infinite_values_total": count_inf(df),
        "exact_full_row_duplicates": int(df.duplicated(keep=False).sum()),
        "exact_predictor_label_duplicate_rows": int(
            df.duplicated(subset=predictors + ["label"], keep=False).sum()
        ),
        "exact_predictor_duplicate_rows": int(
            df.duplicated(subset=predictors, keep=False).sum()
        ),
    }


def build_class_distribution(split: str, df: pd.DataFrame) -> pd.DataFrame:
    x = (
        df["label"].value_counts(dropna=False).sort_index()
        .rename_axis("label").reset_index(name="count")
    )
    x["fraction"] = x["count"] / len(df)
    x["class_name"] = x["label"].map({0: "Benign", 1: "Attack"}).fillna("Unknown")
    x.insert(0, "split", split)
    return x[["split", "label", "class_name", "count", "fraction"]]


def build_attack_distribution(split: str, df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["attack_cat"] = x["attack_cat"].astype(str).str.strip()
    counts = x["attack_cat"].value_counts(dropna=False).rename_axis("attack_cat").reset_index(name="count")
    counts["fraction_of_split"] = counts["count"] / len(x)
    attacks = x[x["label"] == 1]
    avc = attacks["attack_cat"].value_counts(dropna=False)
    n_attacks = len(attacks)
    counts["fraction_within_attacks"] = counts["attack_cat"].map(
        lambda c: float(avc.get(c, 0) / n_attacks) if n_attacks else np.nan
    )
    counts.insert(0, "split", split)
    return counts


def build_categorical_profile(split: str, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in EXPECTED_CATEGORICAL:
        vc = df[col].astype(str).value_counts(dropna=False)
        for value, count in vc.items():
            rows.append({
                "split": split,
                "column": col,
                "category": value,
                "count": int(count),
                "fraction": float(count / len(df)),
            })
    return pd.DataFrame(rows)


def build_constant_features(train: pd.DataFrame, test: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    rows = []
    combined = pd.concat([train, test], ignore_index=True)
    for split_name, df in [("train", train), ("test", test), ("combined", combined)]:
        for col in predictors:
            nunique = int(df[col].nunique(dropna=False))
            if nunique <= 1:
                rows.append({
                    "split": split_name,
                    "feature": col,
                    "unique_values": nunique,
                    "constant_value": str(df[col].iloc[0]) if len(df) else "",
                })
    return pd.DataFrame(rows, columns=["split", "feature", "unique_values", "constant_value"])


def build_duplicate_report(train: pd.DataFrame, test: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    rows = []
    for split_name, df in [("train", train), ("test", test)]:
        definitions = [
            ("full_row", None),
            ("predictors_plus_label", predictors + ["label"]),
            ("predictors_only", predictors),
        ]
        for name, subset in definitions:
            rows.append({
                "scope": split_name,
                "definition": name,
                "duplicate_rows_keep_false": int(df.duplicated(subset=subset, keep=False).sum()),
                "duplicate_rows_removable_keep_first": int(df.duplicated(subset=subset, keep="first").sum()),
            })
    return pd.DataFrame(rows)


def build_conflicting_vectors(train: pd.DataFrame, test: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    combined = pd.concat([
        train.assign(_source_split="train"),
        test.assign(_source_split="test"),
    ], ignore_index=True)

    label_counts = (
        combined.groupby(predictors, dropna=False, sort=False)["label"]
        .nunique().reset_index(name="n_labels")
    )
    conflict_keys = label_counts[label_counts["n_labels"] > 1][predictors]

    if conflict_keys.empty:
        return pd.DataFrame(columns=[
            "conflict_id", "occurrences_total", "occurrences_train", "occurrences_test",
            "benign_occurrences", "attack_occurrences"
        ])

    matched = combined.merge(conflict_keys.assign(_conflict=1), on=predictors, how="inner")
    grouped = matched.groupby(predictors, dropna=False, sort=False)

    rows = []
    for conflict_id, (_, g) in enumerate(grouped, start=1):
        rows.append({
            "conflict_id": conflict_id,
            "occurrences_total": len(g),
            "occurrences_train": int((g["_source_split"] == "train").sum()),
            "occurrences_test": int((g["_source_split"] == "test").sum()),
            "benign_occurrences": int((g["label"] == 0).sum()),
            "attack_occurrences": int((g["label"] == 1).sum()),
        })
    return pd.DataFrame(rows)


def build_train_test_overlap(train: pd.DataFrame, test: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    train_features = train[predictors].drop_duplicates()
    test_features = test[predictors].drop_duplicates()
    feature_overlap = train_features.merge(test_features, on=predictors, how="inner")

    train_fl = train[predictors + ["label"]].drop_duplicates()
    test_fl = test[predictors + ["label"]].drop_duplicates()
    feature_label_overlap = train_fl.merge(test_fl, on=predictors + ["label"], how="inner")

    train_feature_keys = train_features.assign(_seen_train=1)
    marked = test.merge(train_feature_keys, on=predictors, how="left", sort=False)
    test_rows_feature_overlap = int(marked["_seen_train"].eq(1).sum())

    train_fl_keys = train_fl.assign(_seen_train=1)
    marked_fl = test.merge(train_fl_keys, on=predictors + ["label"], how="left", sort=False)
    test_rows_fl_overlap = int(marked_fl["_seen_train"].eq(1).sum())

    return pd.DataFrame([
        {"comparison": "train_vs_test", "definition": "unique_predictor_vectors", "overlap_count": int(len(feature_overlap))},
        {"comparison": "train_vs_test", "definition": "unique_predictor_plus_label_vectors", "overlap_count": int(len(feature_label_overlap))},
        {"comparison": "train_vs_test", "definition": "test_rows_whose_predictors_appear_in_train", "overlap_count": test_rows_feature_overlap},
        {"comparison": "train_vs_test", "definition": "test_rows_whose_predictors_and_label_appear_in_train", "overlap_count": test_rows_fl_overlap},
    ])


def write_summary(path: Path, train: pd.DataFrame, test: pd.DataFrame, predictors: list[str],
                  source_hashes: dict[str, str], constants: pd.DataFrame,
                  conflicts: pd.DataFrame, overlap: pd.DataFrame) -> None:
    train_counts = train["label"].value_counts().to_dict()
    test_counts = test["label"].value_counts().to_dict()
    overlap_map = dict(zip(overlap["definition"], overlap["overlap_count"]))

    lines = [
        f"OpenIDSBench - {DATASET_NAME} - Audit Summary",
        "=" * 60,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"Python: {platform.python_version()}",
        f"Pandas: {pd.__version__}",
        f"NumPy: {np.__version__}",
        "",
        "SOURCE FILES",
        f"{TRAIN_FILE}: {source_hashes[TRAIN_FILE]}",
        f"{TEST_FILE}: {source_hashes[TEST_FILE]}",
        "",
        "SCHEMA",
        f"Columns: {train.shape[1]}",
        f"Predictive features: {len(predictors)}",
        f"Excluded from predictors: {sorted(EXCLUDED_FROM_PREDICTORS)}",
        f"Categorical predictors: {EXPECTED_CATEGORICAL}",
        "",
        "TRAIN",
        f"Rows: {len(train)}",
        f"Benign: {int(train_counts.get(0, 0))}",
        f"Attack: {int(train_counts.get(1, 0))}",
        f"Attack ratio: {float(train['label'].mean()):.6f}",
        f"Missing values: {int(train.isna().sum().sum())}",
        f"Infinite values: {count_inf(train)}",
        "",
        "TEST",
        f"Rows: {len(test)}",
        f"Benign: {int(test_counts.get(0, 0))}",
        f"Attack: {int(test_counts.get(1, 0))}",
        f"Attack ratio: {float(test['label'].mean()):.6f}",
        f"Missing values: {int(test.isna().sum().sum())}",
        f"Infinite values: {count_inf(test)}",
        "",
        "QUALITY / CONTAMINATION INDICATORS",
        f"Constant predictive features found: {len(constants)}",
        f"Conflicting exact predictive vectors: {len(conflicts)}",
        f"Unique train-test predictor-vector overlap: {int(overlap_map.get('unique_predictor_vectors', 0))}",
        f"Unique train-test predictor+label overlap: {int(overlap_map.get('unique_predictor_plus_label_vectors', 0))}",
        f"Test rows whose predictors appear in train: {int(overlap_map.get('test_rows_whose_predictors_appear_in_train', 0))}",
        f"Test rows whose predictors+label appear in train: {int(overlap_map.get('test_rows_whose_predictors_and_label_appear_in_train', 0))}",
        "",
        "NOTE",
        "This is an audit only. No rows or features were modified.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    root = find_project_root(Path(__file__))
    raw_dir = root / "datasets" / DATASET_NAME / "raw"
    audit_dir = root / "datasets" / DATASET_NAME / "audit"
    log_dir = root / "logs" / DATASET_NAME
    audit_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "01_audit.log")
    train_path = raw_dir / TRAIN_FILE
    test_path = raw_dir / TEST_FILE

    logger.info("Project root: %s", root)
    logger.info("Train file: %s", train_path)
    logger.info("Test file: %s", test_path)

    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if not test_path.exists():
        raise FileNotFoundError(test_path)

    # Empirical resource monitoring starts before hashing and CSV loading.
    resource_monitor = ResourceMonitor(sample_interval_s=0.05)
    resource_monitor.start()

    source_hashes = {
        TRAIN_FILE: sha256_file(train_path),
        TEST_FILE: sha256_file(test_path),
    }
    logger.info("SHA256 train: %s", source_hashes[TRAIN_FILE])
    logger.info("SHA256 test : %s", source_hashes[TEST_FILE])

    source_hash_path = audit_dir / "source_hashes.sha256"
    if not source_hash_path.exists():
        source_hash_path.write_text(
            f"{source_hashes[TRAIN_FILE]}  {TRAIN_FILE}\n"
            f"{source_hashes[TEST_FILE]}  {TEST_FILE}\n",
            encoding="utf-8",
        )
    else:
        logger.info("Preserving existing %s", source_hash_path)

    logger.info("Loading CSV files...")
    load_start = time.perf_counter()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    load_time_s = time.perf_counter() - load_start
    logger.info(
        "Loaded train=%s rows, test=%s rows in %.3f s",
        len(train), len(test), load_time_s
    )

    predictors = validate_schema(train, test)
    logger.info("Schema validated: %s columns, %s predictors", train.shape[1], len(predictors))

    pd.DataFrame([
        dataset_profile("train", train, predictors),
        dataset_profile("test", test, predictors),
    ]).to_csv(audit_dir / "dataset_profile.csv", index=False)

    pd.concat([
        build_class_distribution("train", train),
        build_class_distribution("test", test),
    ], ignore_index=True).to_csv(audit_dir / "class_distribution.csv", index=False)

    pd.concat([
        build_attack_distribution("train", train),
        build_attack_distribution("test", test),
    ], ignore_index=True).to_csv(audit_dir / "attack_category_distribution.csv", index=False)

    pd.concat([
        build_categorical_profile("train", train),
        build_categorical_profile("test", test),
    ], ignore_index=True).to_csv(audit_dir / "categorical_profile.csv", index=False)

    logger.info("Computing constant features...")
    constants = build_constant_features(train, test, predictors)
    constants.to_csv(audit_dir / "constant_features.csv", index=False)

    logger.info("Computing duplicate report...")
    duplicates = build_duplicate_report(train, test, predictors)
    duplicates.to_csv(audit_dir / "duplicate_report.csv", index=False)

    logger.info("Computing conflicting exact feature vectors...")
    conflicts = build_conflicting_vectors(train, test, predictors)
    conflicts.to_csv(audit_dir / "conflicting_feature_vectors.csv", index=False)

    logger.info("Computing exact train-test overlap...")
    overlap = build_train_test_overlap(train, test, predictors)
    overlap.to_csv(audit_dir / "train_test_overlap.csv", index=False)

    write_summary(
        audit_dir / "audit_summary.txt",
        train, test, predictors, source_hashes, constants, conflicts, overlap,
    )

    # Stop empirical resource monitoring and persist efficiency metrics.
    resource_metrics = resource_monitor.stop().to_dict()
    total_rows = len(train) + len(test)
    wall_time_s = resource_metrics["wall_time_s"]

    operational = {
        "dataset": DATASET_NAME,
        "stage": "01_audit",
        "train_rows": len(train),
        "test_rows": len(test),
        "total_rows": total_rows,
        "source_size_mb": (
            train_path.stat().st_size + test_path.stat().st_size
        ) / (1024**2),
        "csv_load_time_s": load_time_s,
        **resource_metrics,
        "throughput_rows_s": total_rows / wall_time_s,
    }

    pd.DataFrame([operational]).to_csv(
        audit_dir / "operational_metrics.csv",
        index=False,
    )

    logger.info("Audit completed successfully.")
    logger.info("Outputs written to: %s", audit_dir)
    logger.info("Log written to: %s", log_dir / "01_audit.log")
    logger.info(
        "Efficiency | wall=%.3f s | cpu=%.3f s | peak_rss=%.2f MB | throughput=%.2f rows/s",
        operational["wall_time_s"],
        operational["process_cpu_time_s"],
        operational["peak_rss_mb"],
        operational["throughput_rows_s"],
    )

    print("\nKey audit results")
    print("-----------------")
    print(f"Train rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Predictive features: {len(predictors)}")
    print(f"Constant predictive features: {len(constants)}")
    print(f"Conflicting exact feature vectors: {len(conflicts)}")
    for _, r in overlap.iterrows():
        print(f"{r['definition']}: {int(r['overlap_count']):,}")

    print("\nProcessing efficiency")
    print("---------------------")
    print(f"CSV load time: {operational['csv_load_time_s']:.3f} s")
    print(f"Total wall time: {operational['wall_time_s']:.3f} s")
    print(f"Process CPU time: {operational['process_cpu_time_s']:.3f} s")
    print(f"Peak RSS: {operational['peak_rss_mb']:.2f} MB")
    print(f"Average CPU cores used: {operational['avg_cpu_cores_used']:.2f}")
    print(f"Throughput: {operational['throughput_rows_s']:.2f} rows/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
