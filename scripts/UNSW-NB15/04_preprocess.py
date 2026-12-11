
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 04: Preprocessing

Purpose
-------
Fit reproducible preprocessing pipelines for each evaluation protocol using
TRAIN ONLY, then transform validation and test without learning from them.

Variants
--------
scaled
    Numeric:
        median imputation -> StandardScaler
    Categorical:
        constant imputation ("Missing") -> OneHotEncoder(handle_unknown="ignore")
    Intended for:
        Logistic Regression, MLP

unscaled
    Numeric:
        median imputation -> passthrough
    Categorical:
        constant imputation ("Missing") -> OneHotEncoder(handle_unknown="ignore")
    Intended for:
        Decision Tree, Random Forest, XGBoost

Predictors
----------
Excluded from predictors:
    id
    attack_cat
    label

Expected categorical predictors:
    proto
    service
    state

Run from project root:
    python scripts/UNSW-NB15/04_preprocess.py

Outputs
-------
datasets/UNSW-NB15/preprocessed/
    predictor_schema.csv
    unknown_categories.csv
    preprocessing_manifest.csv
    preprocessing_operational_metrics.csv
    preprocessing_hashes.sha256
    preprocessing_summary.txt

    P1_random/
        y_train.npy
        y_validation.npy
        y_test.npy
        scaled/
            preprocessor.joblib
            feature_names.csv
            X_train.npz
            X_validation.npz
            X_test.npz
        unscaled/
            ...
    P2_official/
        ...
    P3_clean_official/
        ...

logs/UNSW-NB15/
    04_preprocess.log

Important
---------
- Fit is performed ONLY on each protocol's train partition.
- Validation and test never influence imputation, scaling, or category vocabularies.
- Unknown categories are recorded and safely ignored by OneHotEncoder.
- Matrices are stored as CSR float32.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_NAME = "UNSW-NB15"

PROTOCOLS = [
    "P1_random",
    "P2_official",
    "P3_clean_official",
]

PARTITIONS = [
    "train",
    "validation",
    "test",
]

VARIANTS = [
    "scaled",
    "unscaled",
]

EXCLUDED_FROM_PREDICTORS = {"id", "attack_cat", "label"}
EXPECTED_CATEGORICAL = ["proto", "service", "state"]


def find_project_root(script_path: Path) -> Path:
    candidate = script_path.resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd

    raise RuntimeError(
        "Could not infer OpenIDSBench project root. "
        "Run from repository root or keep this file under scripts/UNSW-NB15/."
    )


PROJECT_ROOT = find_project_root(Path(__file__))

COMMON_DIR = PROJECT_ROOT / "scripts" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from benchmarking import ResourceMonitor  # noqa: E402


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("openidsbench.unsw.preprocess")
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
            raise ValueError(f"Malformed SHA256 line in {path}: {raw_line!r}")

        values[parts[-1]] = parts[0]

    return values


def verify_split_integrity(
    splits_dir: Path,
) -> None:
    manifest_path = splits_dir / "split_hashes.sha256"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing split hash manifest: {manifest_path}. "
            "Run 03_build_splits.py first."
        )

    expected = parse_sha256_file(manifest_path)

    for protocol in PROTOCOLS:
        for partition in PARTITIONS:
            relative = f"{protocol}/{partition}.csv"
            path = splits_dir / protocol / f"{partition}.csv"

            if not path.exists():
                raise FileNotFoundError(path)

            expected_hash = expected.get(relative)
            if expected_hash is None:
                raise ValueError(
                    f"{relative} is missing from {manifest_path}"
                )

            actual_hash = sha256_file(path)

            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"Split integrity check failed for {relative}.\n"
                    f"Expected: {expected_hash}\n"
                    f"Actual:   {actual_hash}"
                )


def validate_schema(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    columns = list(train.columns)

    if list(validation.columns) != columns:
        raise ValueError("Validation schema differs from train.")

    if list(test.columns) != columns:
        raise ValueError("Test schema differs from train.")

    required = {"id", "attack_cat", "label", *EXPECTED_CATEGORICAL}
    missing = required - set(columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    predictors = [
        c for c in columns
        if c not in EXCLUDED_FROM_PREDICTORS
    ]

    if len(predictors) != 42:
        raise ValueError(
            f"Expected 42 predictive features, found {len(predictors)}."
        )

    categorical = [
        c for c in predictors
        if c in EXPECTED_CATEGORICAL
    ]

    numeric = [
        c for c in predictors
        if c not in categorical
    ]

    if categorical != EXPECTED_CATEGORICAL:
        raise ValueError(
            f"Unexpected categorical predictors: {categorical}. "
            f"Expected: {EXPECTED_CATEGORICAL}"
        )

    non_numeric = [
        c for c in numeric
        if not pd.api.types.is_numeric_dtype(train[c])
    ]

    if non_numeric:
        raise ValueError(
            f"Unexpected non-numeric predictors: {non_numeric}"
        )

    return predictors, numeric, categorical


def make_one_hot_encoder() -> OneHotEncoder:
    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
        dtype=np.float32,
    )


def build_preprocessor(
    numeric: list[str],
    categorical: list[str],
    scaled: bool,
) -> ColumnTransformer:
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scaled:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        numeric_steps
    )

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing",
            ),
        ),
        (
            "onehot",
            make_one_hot_encoder(),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                numeric,
            ),
            (
                "cat",
                categorical_pipeline,
                categorical,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def ensure_csr_float32(matrix) -> sp.csr_matrix:
    if sp.issparse(matrix):
        return matrix.astype(np.float32).tocsr()

    return sp.csr_matrix(
        np.asarray(matrix, dtype=np.float32)
    )


def matrix_density(matrix: sp.csr_matrix) -> float:
    denominator = matrix.shape[0] * matrix.shape[1]

    if denominator == 0:
        return 0.0

    return float(matrix.nnz / denominator)


def unknown_category_rows(
    protocol: str,
    train: pd.DataFrame,
    other: pd.DataFrame,
    partition: str,
    categorical: list[str],
) -> list[dict]:
    rows = []

    for column in categorical:
        train_values = set(
            train[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        other_as_str = (
            other[column]
            .astype(str)
        )

        other_values = set(
            other[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        unknown_values = sorted(
            other_values - train_values
        )

        unknown_mask = other_as_str.isin(
            unknown_values
        )

        rows.append({
            "protocol": protocol,
            "partition": partition,
            "column": column,
            "train_unique_categories": len(train_values),
            "partition_unique_categories": len(other_values),
            "unknown_category_count": len(unknown_values),
            "unknown_categories": "|".join(unknown_values),
            "rows_with_unknown_category": int(unknown_mask.sum()),
            "fraction_rows_with_unknown_category": (
                float(unknown_mask.mean())
                if len(other) else 0.0
            ),
        })

    return rows


def monitor_operation(
    func,
    rows: int,
) -> tuple[object, dict]:
    monitor = ResourceMonitor(
        sample_interval_s=0.05
    )

    monitor.__enter__()

    try:
        result = func()
    except Exception:
        monitor.__exit__(
            *sys.exc_info()
        )
        raise

    monitor.__exit__(
        None,
        None,
        None,
    )

    metrics = monitor.metrics.to_dict()

    metrics["rows_processed"] = int(rows)
    metrics["throughput_rows_s"] = (
        float(rows / metrics["wall_time_s"])
        if metrics["wall_time_s"] > 0
        else np.nan
    )

    return result, metrics


def main() -> int:
    root = PROJECT_ROOT

    splits_dir = (
        root /
        "datasets" /
        DATASET_NAME /
        "splits"
    )

    output_dir = (
        root /
        "datasets" /
        DATASET_NAME /
        "preprocessed"
    )

    log_dir = (
        root /
        "logs" /
        DATASET_NAME
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = setup_logger(
        log_dir /
        "04_preprocess.log"
    )

    logger.info(
        "Project root: %s",
        root,
    )

    logger.info(
        "Starting UNSW-NB15 preprocessing."
    )

    logger.info(
        "Verifying split integrity."
    )

    verify_split_integrity(
        splits_dir
    )

    logger.info(
        "All split hashes match the Step 03 manifest."
    )

    manifest_rows = []
    operational_rows = []
    unknown_rows = []
    hash_lines = []

    predictor_schema_written = False

    global_start = time.perf_counter()

    for protocol in PROTOCOLS:
        logger.info(
            "Loading protocol: %s",
            protocol,
        )

        protocol_split_dir = (
            splits_dir /
            protocol
        )

        load_start = time.perf_counter()

        train = pd.read_csv(
            protocol_split_dir /
            "train.csv"
        )

        validation = pd.read_csv(
            protocol_split_dir /
            "validation.csv"
        )

        test = pd.read_csv(
            protocol_split_dir /
            "test.csv"
        )

        load_time_s = (
            time.perf_counter() -
            load_start
        )

        predictors, numeric, categorical = validate_schema(
            train,
            validation,
            test,
        )

        logger.info(
            "%s | train=%s validation=%s test=%s | raw predictors=%s numeric=%s categorical=%s",
            protocol,
            len(train),
            len(validation),
            len(test),
            len(predictors),
            len(numeric),
            len(categorical),
        )

        if not predictor_schema_written:
            schema_rows = []

            for feature in predictors:
                schema_rows.append({
                    "feature": feature,
                    "feature_type": (
                        "categorical"
                        if feature in categorical
                        else "numeric"
                    ),
                    "used_as_predictor": True,
                })

            for feature in [
                "id",
                "attack_cat",
                "label",
            ]:
                schema_rows.append({
                    "feature": feature,
                    "feature_type": "excluded",
                    "used_as_predictor": False,
                })

            pd.DataFrame(
                schema_rows
            ).to_csv(
                output_dir /
                "predictor_schema.csv",
                index=False,
            )

            predictor_schema_written = True

        unknown_rows.extend(
            unknown_category_rows(
                protocol,
                train,
                validation,
                "validation",
                categorical,
            )
        )

        unknown_rows.extend(
            unknown_category_rows(
                protocol,
                train,
                test,
                "test",
                categorical,
            )
        )

        protocol_output_dir = (
            output_dir /
            protocol
        )

        protocol_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        y_train = (
            train["label"]
            .astype(np.int8)
            .to_numpy()
        )

        y_validation = (
            validation["label"]
            .astype(np.int8)
            .to_numpy()
        )

        y_test = (
            test["label"]
            .astype(np.int8)
            .to_numpy()
        )

        label_paths = {
            "train": protocol_output_dir / "y_train.npy",
            "validation": protocol_output_dir / "y_validation.npy",
            "test": protocol_output_dir / "y_test.npy",
        }

        np.save(
            label_paths["train"],
            y_train,
        )

        np.save(
            label_paths["validation"],
            y_validation,
        )

        np.save(
            label_paths["test"],
            y_test,
        )

        for partition, label_path in label_paths.items():
            relative = (
                label_path
                .relative_to(output_dir)
                .as_posix()
            )

            hash_lines.append(
                f"{sha256_file(label_path)}  {relative}"
            )

        X_train_raw = train[
            predictors
        ]

        X_validation_raw = validation[
            predictors
        ]

        X_test_raw = test[
            predictors
        ]

        for variant in VARIANTS:
            scaled = (
                variant == "scaled"
            )

            logger.info(
                "%s / %s | fitting preprocessor on TRAIN only.",
                protocol,
                variant,
            )

            preprocessor = build_preprocessor(
                numeric,
                categorical,
                scaled=scaled,
            )

            X_train, fit_metrics = monitor_operation(
                lambda: preprocessor.fit_transform(
                    X_train_raw
                ),
                rows=len(train),
            )

            X_train = ensure_csr_float32(
                X_train
            )

            X_validation, validation_metrics = monitor_operation(
                lambda: preprocessor.transform(
                    X_validation_raw
                ),
                rows=len(validation),
            )

            X_validation = ensure_csr_float32(
                X_validation
            )

            X_test, test_metrics = monitor_operation(
                lambda: preprocessor.transform(
                    X_test_raw
                ),
                rows=len(test),
            )

            X_test = ensure_csr_float32(
                X_test
            )

            if not (
                X_train.shape[1] ==
                X_validation.shape[1] ==
                X_test.shape[1]
            ):
                raise RuntimeError(
                    f"Transformed feature dimension mismatch "
                    f"for {protocol}/{variant}."
                )

            feature_names = list(
                preprocessor
                .get_feature_names_out()
            )

            if len(feature_names) != X_train.shape[1]:
                raise RuntimeError(
                    f"Feature-name count does not match transformed "
                    f"matrix dimension for {protocol}/{variant}."
                )

            variant_dir = (
                protocol_output_dir /
                variant
            )

            variant_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            preprocessor_path = (
                variant_dir /
                "preprocessor.joblib"
            )

            feature_names_path = (
                variant_dir /
                "feature_names.csv"
            )

            X_train_path = (
                variant_dir /
                "X_train.npz"
            )

            X_validation_path = (
                variant_dir /
                "X_validation.npz"
            )

            X_test_path = (
                variant_dir /
                "X_test.npz"
            )

            serialize_start = time.perf_counter()

            joblib.dump(
                preprocessor,
                preprocessor_path,
                compress=3,
            )

            pd.DataFrame({
                "feature_index": np.arange(
                    len(feature_names)
                ),
                "transformed_feature": feature_names,
            }).to_csv(
                feature_names_path,
                index=False,
            )

            save_npz(
                X_train_path,
                X_train,
                compressed=True,
            )

            save_npz(
                X_validation_path,
                X_validation,
                compressed=True,
            )

            save_npz(
                X_test_path,
                X_test,
                compressed=True,
            )

            serialization_time_s = (
                time.perf_counter() -
                serialize_start
            )

            generated_paths = [
                preprocessor_path,
                feature_names_path,
                X_train_path,
                X_validation_path,
                X_test_path,
            ]

            for generated_path in generated_paths:
                relative = (
                    generated_path
                    .relative_to(output_dir)
                    .as_posix()
                )

                hash_lines.append(
                    f"{sha256_file(generated_path)}  {relative}"
                )

            total_transform_time_s = (
                fit_metrics["wall_time_s"] +
                validation_metrics["wall_time_s"] +
                test_metrics["wall_time_s"]
            )

            matrix_total_size_mb = (
                X_train_path.stat().st_size +
                X_validation_path.stat().st_size +
                X_test_path.stat().st_size
            ) / (1024**2)

            manifest_rows.append({
                "protocol": protocol,
                "variant": variant,
                "raw_predictive_features": len(predictors),
                "numeric_features": len(numeric),
                "categorical_features": len(categorical),
                "transformed_features": X_train.shape[1],
                "train_rows": X_train.shape[0],
                "validation_rows": X_validation.shape[0],
                "test_rows": X_test.shape[0],
                "train_density": matrix_density(X_train),
                "validation_density": matrix_density(X_validation),
                "test_density": matrix_density(X_test),
                "matrix_dtype": str(X_train.dtype),
                "train_matrix_size_mb": (
                    X_train_path.stat().st_size /
                    (1024**2)
                ),
                "validation_matrix_size_mb": (
                    X_validation_path.stat().st_size /
                    (1024**2)
                ),
                "test_matrix_size_mb": (
                    X_test_path.stat().st_size /
                    (1024**2)
                ),
                "matrix_total_size_mb": matrix_total_size_mb,
                "preprocessor_size_mb": (
                    preprocessor_path.stat().st_size /
                    (1024**2)
                ),
                "protocol_csv_load_time_s": load_time_s,
                "fit_transform_train_time_s": fit_metrics["wall_time_s"],
                "transform_validation_time_s": validation_metrics["wall_time_s"],
                "transform_test_time_s": test_metrics["wall_time_s"],
                "total_transform_time_s": total_transform_time_s,
                "serialization_time_s": serialization_time_s,
            })

            for stage, metrics in [
                (
                    "fit_transform_train",
                    fit_metrics,
                ),
                (
                    "transform_validation",
                    validation_metrics,
                ),
                (
                    "transform_test",
                    test_metrics,
                ),
            ]:
                operational_rows.append({
                    "dataset": DATASET_NAME,
                    "stage": "04_preprocess",
                    "protocol": protocol,
                    "variant": variant,
                    "operation": stage,
                    **metrics,
                })

            logger.info(
                "%s / %s | transformed features=%s | "
                "fit=%.3fs | validation=%.3fs | test=%.3fs | "
                "matrix size=%.2f MB",
                protocol,
                variant,
                X_train.shape[1],
                fit_metrics["wall_time_s"],
                validation_metrics["wall_time_s"],
                test_metrics["wall_time_s"],
                matrix_total_size_mb,
            )

    manifest = pd.DataFrame(
        manifest_rows
    )

    operational = pd.DataFrame(
        operational_rows
    )

    unknown = pd.DataFrame(
        unknown_rows
    )

    manifest.to_csv(
        output_dir /
        "preprocessing_manifest.csv",
        index=False,
    )

    operational.to_csv(
        output_dir /
        "preprocessing_operational_metrics.csv",
        index=False,
    )

    unknown.to_csv(
        output_dir /
        "unknown_categories.csv",
        index=False,
    )

    # Include top-level metadata files in the output hash manifest.
    metadata_paths = [
        output_dir / "predictor_schema.csv",
        output_dir / "preprocessing_manifest.csv",
        output_dir / "preprocessing_operational_metrics.csv",
        output_dir / "unknown_categories.csv",
    ]

    for metadata_path in metadata_paths:
        relative = (
            metadata_path
            .relative_to(output_dir)
            .as_posix()
        )

        hash_lines.append(
            f"{sha256_file(metadata_path)}  {relative}"
        )

    (output_dir / "preprocessing_hashes.sha256").write_text(
        "\n".join(hash_lines) + "\n",
        encoding="utf-8",
    )

    total_wall_time_s = (
        time.perf_counter() -
        global_start
    )

    lines = [
        f"OpenIDSBench - {DATASET_NAME} - Preprocessing Summary",
        "=" * 72,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"scikit-learn: {sklearn.__version__}",
        f"SciPy: {scipy.__version__}",
        f"NumPy: {np.__version__}",
        "",
        "RULES",
        "All preprocessing parameters are fitted on TRAIN only.",
        "Excluded predictors: id, attack_cat, label.",
        "Categorical predictors: proto, service, state.",
        "Numeric missing values: median learned from TRAIN.",
        'Categorical missing values: constant "Missing".',
        'Unknown categories: OneHotEncoder(handle_unknown="ignore").',
        "scaled: numeric StandardScaler.",
        "unscaled: numeric values not standardized.",
        "All transformed matrices: CSR float32.",
        "",
        "TRANSFORMED DIMENSIONS",
    ]

    for _, row in manifest.iterrows():
        lines.append(
            f"{row['protocol']} / {row['variant']}: "
            f"{int(row['raw_predictive_features'])} raw -> "
            f"{int(row['transformed_features'])} transformed features | "
            f"matrix total={float(row['matrix_total_size_mb']):.3f} MB"
        )

    lines.extend([
        "",
        "UNKNOWN CATEGORIES",
    ])

    unknown_nonzero = unknown[
        unknown["unknown_category_count"] > 0
    ]

    if unknown_nonzero.empty:
        lines.append(
            "No categories unseen in TRAIN were found."
        )
    else:
        for _, row in unknown_nonzero.iterrows():
            lines.append(
                f"{row['protocol']} / {row['partition']} / "
                f"{row['column']}: "
                f"{row['unknown_categories']} | "
                f"rows={int(row['rows_with_unknown_category'])}"
            )

    lines.extend([
        "",
        "TOTAL SCRIPT WALL TIME",
        f"{total_wall_time_s:.6f} s",
        "",
        "NOTE",
        "No classifier was trained in this step.",
    ])

    (output_dir / "preprocessing_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    # Add summary itself to hashes after writing it.
    summary_path = (
        output_dir /
        "preprocessing_summary.txt"
    )

    with (
        output_dir /
        "preprocessing_hashes.sha256"
    ).open(
        "a",
        encoding="utf-8",
    ) as f:
        f.write(
            f"{sha256_file(summary_path)}  "
            "preprocessing_summary.txt\n"
        )

    logger.info(
        "Preprocessing completed successfully."
    )

    logger.info(
        "Total script wall time: %.3f s",
        total_wall_time_s,
    )

    print()
    print("Preprocessing summary")
    print("---------------------")

    for _, row in manifest.iterrows():
        print(
            f"{row['protocol']} / {row['variant']}: "
            f"{int(row['raw_predictive_features'])} raw -> "
            f"{int(row['transformed_features'])} transformed features | "
            f"train={int(row['train_rows']):,} | "
            f"validation={int(row['validation_rows']):,} | "
            f"test={int(row['test_rows']):,} | "
            f"matrices={float(row['matrix_total_size_mb']):.2f} MB"
        )

    print()
    print("Unknown categories")
    print("------------------")

    if unknown_nonzero.empty:
        print("None")
    else:
        for _, row in unknown_nonzero.iterrows():
            print(
                f"{row['protocol']} / {row['partition']} / "
                f"{row['column']}: "
                f"{row['unknown_categories']} | "
                f"rows={int(row['rows_with_unknown_category']):,}"
            )

    print()
    print(
        f"Total preprocessing script wall time: "
        f"{total_wall_time_s:.3f} s"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
