
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 07: Random Forest

Definitive predictive benchmark for Random Forest.

Input
-----
Uses UNSCALED matrices from Step 04.

Hyperparameter search
---------------------
The HPO stage uses a single fixed seed (0) and VALIDATION only.

Fixed:
    n_estimators = 300

Grid:
    max_depth = {20, 40, None}
    max_features = {"sqrt", 0.5}
    min_samples_leaf = {1, 5}
    class_weight = {None, "balanced_subsample"}

Total:
    24 configurations per protocol.

Selection:
    1. Maximum validation MCC.
    2. Lower validation FNR.
    3. Lower total forest node count.
    4. Lower maximum depth.

Final stochastic evaluation
---------------------------
After hyperparameters are frozen, the model is refit on TRAIN+VALIDATION
for five independent seeds:

    0, 42, 1337, 2026, 9999

Each frozen model is evaluated on TEST. No test result is used for model
selection. Final reporting includes mean, standard deviation and 95% CI
(t-distribution) across the five seeds.

Operational benchmarking
------------------------
Not performed here. Random Forest efficiency will be measured later in the
isolated-process operational benchmark under controlled hardware/thread rules.

Outputs
-------
datasets/UNSW-NB15/results/RF/
    validation_search_results.csv
    selected_hyperparameters.csv
    seed_results.csv
    aggregate_results.csv
    complexity_metrics.csv
    complexity_summary.csv
    feature_importance.csv
    test_predictions.csv.gz
    environment.json
    RF_<protocol>_seed0.joblib
    rf_hashes.sha256
    rf_summary.txt

logs/UNSW-NB15/
    07_train_rf.log
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import load_npz, vstack
from scipy.stats import t as student_t
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATASET_NAME = "UNSW-NB15"
MODEL_NAME = "RandomForest"
DECISION_THRESHOLD = 0.5

PROTOCOLS = [
    "P1_random",
    "P2_official",
    "P3_clean_official",
]

HPO_SEED = 0
FINAL_SEEDS = [
    0,
    42,
    1337,
    2026,
    9999,
]

N_ESTIMATORS = 300

MAX_DEPTHS = [
    20,
    40,
    None,
]

MAX_FEATURES = [
    "sqrt",
    0.5,
]

MIN_SAMPLES_LEAFS = [
    1,
    5,
]

CLASS_WEIGHTS = [
    None,
    "balanced_subsample",
]

# Predictive HPO is intentionally parallelized because runtime is not used
# as a comparative operational metric in this stage.
N_JOBS = -1


def find_project_root(script_path: Path) -> Path:
    candidate = script_path.resolve().parents[2]

    if (
        (candidate / "datasets").exists()
        and (candidate / "scripts").exists()
    ):
        return candidate

    cwd = Path.cwd().resolve()

    if (
        (cwd / "datasets").exists()
        and (cwd / "scripts").exists()
    ):
        return cwd

    raise RuntimeError(
        "Could not infer OpenIDSBench project root. "
        "Run from repository root or keep this file under scripts/UNSW-NB15/."
    )


PROJECT_ROOT = find_project_root(
    Path(__file__)
)


def setup_logger(
    log_path: Path,
) -> logging.Logger:
    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = logging.getLogger(
        "openidsbench.unsw.rf"
    )

    logger.setLevel(
        logging.INFO
    )

    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(
        log_path,
        mode="w",
        encoding="utf-8",
    )
    fh.setFormatter(
        formatter
    )

    ch = logging.StreamHandler(
        sys.stdout
    )
    ch.setFormatter(
        formatter
    )

    logger.addHandler(
        fh
    )
    logger.addHandler(
        ch
    )

    return logger


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(chunk_size),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def parse_sha256_file(
    path: Path,
) -> dict[str, str]:
    values = {}

    for raw_line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        line = raw_line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) < 2:
            raise ValueError(
                f"Malformed SHA256 line in {path}: {raw_line!r}"
            )

        values[
            parts[-1]
        ] = parts[0]

    return values


def verify_preprocessed_integrity(
    preprocessed_dir: Path,
) -> None:
    manifest_path = (
        preprocessed_dir
        / "preprocessing_hashes.sha256"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing preprocessing hash manifest: {manifest_path}. "
            "Run 04_preprocess.py first."
        )

    expected = parse_sha256_file(
        manifest_path
    )

    required = []

    for protocol in PROTOCOLS:
        required.extend([
            f"{protocol}/y_train.npy",
            f"{protocol}/y_validation.npy",
            f"{protocol}/y_test.npy",
            f"{protocol}/unscaled/X_train.npz",
            f"{protocol}/unscaled/X_validation.npz",
            f"{protocol}/unscaled/X_test.npz",
            f"{protocol}/unscaled/feature_names.csv",
        ])

    for relative in required:
        path = (
            preprocessed_dir
            / relative
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        expected_hash = expected.get(
            relative
        )

        if expected_hash is None:
            raise ValueError(
                f"{relative} is missing from {manifest_path}"
            )

        actual_hash = sha256_file(
            path
        )

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Integrity check failed for {relative}.\n"
                f"Expected: {expected_hash}\n"
                f"Actual:   {actual_hash}"
            )


def load_protocol(
    preprocessed_dir: Path,
    protocol: str,
):
    base = (
        preprocessed_dir
        / protocol
    )

    unscaled = (
        base
        / "unscaled"
    )

    X_train = load_npz(
        unscaled
        / "X_train.npz"
    ).tocsr()

    X_validation = load_npz(
        unscaled
        / "X_validation.npz"
    ).tocsr()

    X_test = load_npz(
        unscaled
        / "X_test.npz"
    ).tocsr()

    y_train = np.load(
        base
        / "y_train.npy"
    )

    y_validation = np.load(
        base
        / "y_validation.npy"
    )

    y_test = np.load(
        base
        / "y_test.npy"
    )

    feature_names = pd.read_csv(
        unscaled
        / "feature_names.csv"
    )[
        "transformed_feature"
    ].tolist()

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        feature_names,
    )


def build_model(
    max_depth,
    max_features,
    min_samples_leaf: int,
    class_weight,
    seed: int,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        criterion="gini",
        max_depth=max_depth,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=N_JOBS,
        bootstrap=True,
    )


def predictive_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> dict:
    y_pred = (
        probabilities >= threshold
    ).astype(
        np.int8
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else np.nan
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn)
        else np.nan
    )

    fnr = (
        fn / (fn + tp)
        if (fn + tp)
        else np.nan
    )

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "specificity": float(
            specificity
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y_true,
                y_pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "fpr": float(
            fpr
        ),
        "fnr": float(
            fnr
        ),
        "threshold": float(
            threshold
        ),
    }


def forest_complexity(
    model: RandomForestClassifier,
) -> dict:
    depths = np.array(
        [
            estimator.get_depth()
            for estimator in model.estimators_
        ],
        dtype=float,
    )

    leaves = np.array(
        [
            estimator.get_n_leaves()
            for estimator in model.estimators_
        ],
        dtype=float,
    )

    nodes = np.array(
        [
            estimator.tree_.node_count
            for estimator in model.estimators_
        ],
        dtype=float,
    )

    return {
        "n_estimators": int(
            len(model.estimators_)
        ),
        "mean_tree_depth": float(
            depths.mean()
        ),
        "std_tree_depth": float(
            depths.std(
                ddof=1
            )
        ),
        "max_tree_depth_observed": int(
            depths.max()
        ),
        "mean_leaves_per_tree": float(
            leaves.mean()
        ),
        "total_leaves": int(
            leaves.sum()
        ),
        "mean_nodes_per_tree": float(
            nodes.mean()
        ),
        "total_nodes": int(
            nodes.sum()
        ),
    }


def normalized_max_depth(
    value,
):
    if pd.isna(value):
        return None

    if str(value) == "None":
        return None

    return int(value)


def ci95(
    values: np.ndarray,
) -> tuple[float, float, float, float]:
    values = np.asarray(
        values,
        dtype=float,
    )

    n = len(values)
    mean = float(
        np.mean(
            values
        )
    )

    if n < 2:
        return (
            mean,
            0.0,
            mean,
            mean,
        )

    std = float(
        np.std(
            values,
            ddof=1,
        )
    )

    critical = float(
        student_t.ppf(
            0.975,
            df=n - 1,
        )
    )

    half_width = (
        critical
        * std
        / np.sqrt(n)
    )

    return (
        mean,
        std,
        mean - half_width,
        mean + half_width,
    )


def aggregate_seed_results(
    seed_df: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "mcc",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "fpr",
        "fnr",
    ]

    rows = []

    for protocol in PROTOCOLS:
        sub = seed_df[
            seed_df["protocol"]
            == protocol
        ]

        row = {
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "n_seeds": len(sub),
        }

        for metric in metrics:
            (
                mean,
                std,
                low,
                high,
            ) = ci95(
                sub[
                    metric
                ].to_numpy()
            )

            row[
                f"{metric}_mean"
            ] = mean

            row[
                f"{metric}_std"
            ] = std

            row[
                f"{metric}_ci95_low"
            ] = low

            row[
                f"{metric}_ci95_high"
            ] = high

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def aggregate_complexity(
    complexity_df: pd.DataFrame,
) -> pd.DataFrame:
    fields = [
        "mean_tree_depth",
        "max_tree_depth_observed",
        "mean_leaves_per_tree",
        "total_leaves",
        "mean_nodes_per_tree",
        "total_nodes",
    ]

    rows = []

    for protocol in PROTOCOLS:
        sub = complexity_df[
            complexity_df["protocol"]
            == protocol
        ]

        row = {
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "n_seeds": len(sub),
            "n_estimators": int(
                sub[
                    "n_estimators"
                ].iloc[0]
            ),
            "n_input_features": int(
                sub[
                    "n_input_features"
                ].iloc[0]
            ),
        }

        for field in fields:
            values = sub[
                field
            ].astype(
                float
            )

            row[
                f"{field}_mean"
            ] = float(
                values.mean()
            )

            row[
                f"{field}_std"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def main() -> int:
    root = PROJECT_ROOT

    preprocessed_dir = (
        root
        / "datasets"
        / DATASET_NAME
        / "preprocessed"
    )

    results_dir = (
        root
        / "datasets"
        / DATASET_NAME
        / "results"
        / "RF"
    )

    log_dir = (
        root
        / "logs"
        / DATASET_NAME
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = setup_logger(
        log_dir
        / "07_train_rf.log"
    )

    logger.info(
        "Project root: %s",
        root,
    )

    logger.info(
        "Starting definitive Random Forest experiment."
    )

    logger.info(
        "HPO seed: %s | Final seeds: %s",
        HPO_SEED,
        FINAL_SEEDS,
    )

    logger.info(
        "n_estimators=%s | n_jobs=%s",
        N_ESTIMATORS,
        N_JOBS,
    )

    logger.info(
        "Verifying Step 04 artifacts."
    )

    verify_preprocessed_integrity(
        preprocessed_dir
    )

    logger.info(
        "All required preprocessing hashes match."
    )

    search_rows = []
    selected_rows = []
    seed_rows = []
    complexity_rows = []
    prediction_frames = []
    importance_accumulator = {}
    hash_lines = []

    experiment_start = time.perf_counter()

    for protocol in PROTOCOLS:
        logger.info(
            "Protocol: %s",
            protocol,
        )

        (
            X_train,
            y_train,
            X_validation,
            y_validation,
            X_test,
            y_test,
            feature_names,
        ) = load_protocol(
            preprocessed_dir,
            protocol,
        )

        logger.info(
            "%s | train=%s validation=%s test=%s features=%s",
            protocol,
            X_train.shape[0],
            X_validation.shape[0],
            X_test.shape[0],
            X_train.shape[1],
        )

        protocol_search_rows = []

        # ============================================================
        # HPO - TRAIN -> VALIDATION ONLY, fixed HPO seed
        # ============================================================
        configuration = 0

        for max_depth in MAX_DEPTHS:
            for max_features in MAX_FEATURES:
                for min_samples_leaf in MIN_SAMPLES_LEAFS:
                    for class_weight in CLASS_WEIGHTS:
                        configuration += 1

                        logger.info(
                            "%s | HPO %02d/24 | depth=%s max_features=%s "
                            "leaf=%s class_weight=%s",
                            protocol,
                            configuration,
                            max_depth,
                            max_features,
                            min_samples_leaf,
                            class_weight,
                        )

                        model = build_model(
                            max_depth=max_depth,
                            max_features=max_features,
                            min_samples_leaf=min_samples_leaf,
                            class_weight=class_weight,
                            seed=HPO_SEED,
                        )

                        fit_start = (
                            time.perf_counter()
                        )

                        model.fit(
                            X_train,
                            y_train,
                        )

                        fit_time_s = (
                            time.perf_counter()
                            - fit_start
                        )

                        validation_probabilities = (
                            model.predict_proba(
                                X_validation
                            )[:, 1]
                        )

                        metrics = predictive_metrics(
                            y_validation,
                            validation_probabilities,
                        )

                        complexity = forest_complexity(
                            model
                        )

                        row = {
                            "dataset": DATASET_NAME,
                            "model": MODEL_NAME,
                            "protocol": protocol,
                            "hpo_seed": HPO_SEED,
                            "n_estimators": N_ESTIMATORS,
                            "max_depth": (
                                "None"
                                if max_depth is None
                                else int(max_depth)
                            ),
                            "max_features": str(
                                max_features
                            ),
                            "min_samples_leaf": int(
                                min_samples_leaf
                            ),
                            "class_weight": (
                                "None"
                                if class_weight is None
                                else str(class_weight)
                            ),
                            "training_time_s": fit_time_s,
                            **complexity,
                            **metrics,
                        }

                        search_rows.append(
                            row
                        )

                        protocol_search_rows.append(
                            row
                        )

                        logger.info(
                            "%s | val MCC=%.6f F1=%.6f FPR=%.6f "
                            "FNR=%.6f nodes=%s",
                            protocol,
                            row["mcc"],
                            row["f1"],
                            row["fpr"],
                            row["fnr"],
                            row["total_nodes"],
                        )

        ranking = pd.DataFrame(
            protocol_search_rows
        )

        ranking["_depth_sort"] = ranking[
            "max_depth"
        ].apply(
            lambda x:
            10**9
            if str(x) == "None"
            else int(x)
        )

        ranking = ranking.sort_values(
            by=[
                "mcc",
                "fnr",
                "total_nodes",
                "_depth_sort",
            ],
            ascending=[
                False,
                True,
                True,
                True,
            ],
            kind="mergesort",
        )

        best = ranking.iloc[0]

        selected_max_depth = normalized_max_depth(
            best["max_depth"]
        )

        selected_max_features = (
            "sqrt"
            if str(
                best["max_features"]
            ) == "sqrt"
            else float(
                best["max_features"]
            )
        )

        selected_class_weight = (
            None
            if best[
                "class_weight"
            ] == "None"
            else str(
                best[
                    "class_weight"
                ]
            )
        )

        selected_rows.append({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "hpo_seed": HPO_SEED,
            "n_estimators": N_ESTIMATORS,
            "max_depth": (
                "None"
                if selected_max_depth is None
                else selected_max_depth
            ),
            "max_features": (
                selected_max_features
            ),
            "min_samples_leaf": int(
                best[
                    "min_samples_leaf"
                ]
            ),
            "class_weight": (
                "None"
                if selected_class_weight is None
                else selected_class_weight
            ),
            "validation_mcc": float(
                best["mcc"]
            ),
            "validation_f1": float(
                best["f1"]
            ),
            "validation_precision": float(
                best["precision"]
            ),
            "validation_recall": float(
                best["recall"]
            ),
            "validation_fpr": float(
                best["fpr"]
            ),
            "validation_fnr": float(
                best["fnr"]
            ),
            "validation_pr_auc": float(
                best["pr_auc"]
            ),
            "validation_total_nodes": int(
                best[
                    "total_nodes"
                ]
            ),
            "decision_threshold": (
                DECISION_THRESHOLD
            ),
        })

        logger.info(
            "%s | SELECTED | depth=%s max_features=%s leaf=%s "
            "class_weight=%s | validation MCC=%.6f",
            protocol,
            (
                "None"
                if selected_max_depth is None
                else selected_max_depth
            ),
            selected_max_features,
            int(
                best[
                    "min_samples_leaf"
                ]
            ),
            (
                "None"
                if selected_class_weight is None
                else selected_class_weight
            ),
            best[
                "mcc"
            ],
        )

        # ============================================================
        # FINAL 5-SEED EVALUATION - TRAIN + VALIDATION -> TEST
        # ============================================================
        X_final_fit = vstack(
            [
                X_train,
                X_validation,
            ],
            format="csr",
        )

        y_final_fit = np.concatenate(
            [
                y_train,
                y_validation,
            ]
        )

        importance_accumulator[
            protocol
        ] = []

        for seed in FINAL_SEEDS:
            logger.info(
                "%s | final seed=%s",
                protocol,
                seed,
            )

            final_model = build_model(
                max_depth=selected_max_depth,
                max_features=selected_max_features,
                min_samples_leaf=int(
                    best[
                        "min_samples_leaf"
                    ]
                ),
                class_weight=selected_class_weight,
                seed=seed,
            )

            fit_start = (
                time.perf_counter()
            )

            final_model.fit(
                X_final_fit,
                y_final_fit,
            )

            fit_time_s = (
                time.perf_counter()
                - fit_start
            )

            test_probabilities = (
                final_model.predict_proba(
                    X_test
                )[:, 1]
            )

            metrics = predictive_metrics(
                y_test,
                test_probabilities,
            )

            complexity = forest_complexity(
                final_model
            )

            seed_rows.append({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "seed": seed,
                "n_estimators": N_ESTIMATORS,
                "max_depth": (
                    "None"
                    if selected_max_depth is None
                    else selected_max_depth
                ),
                "max_features": (
                    selected_max_features
                ),
                "min_samples_leaf": int(
                    best[
                        "min_samples_leaf"
                    ]
                ),
                "class_weight": (
                    "None"
                    if selected_class_weight is None
                    else selected_class_weight
                ),
                "n_final_fit": X_final_fit.shape[0],
                "n_test": X_test.shape[0],
                "n_features": X_final_fit.shape[1],
                "training_time_s_trace": fit_time_s,
                **metrics,
            })

            complexity_rows.append({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "seed": seed,
                "n_input_features": X_final_fit.shape[1],
                **complexity,
            })

            importance_accumulator[
                protocol
            ].append(
                np.asarray(
                    final_model.feature_importances_,
                    dtype=float,
                )
            )

            prediction_frames.append(
                pd.DataFrame({
                    "dataset": DATASET_NAME,
                    "model": MODEL_NAME,
                    "protocol": protocol,
                    "seed": seed,
                    "row_index": np.arange(
                        len(y_test)
                    ),
                    "y_true": y_test.astype(
                        int
                    ),
                    "y_pred": (
                        test_probabilities
                        >= DECISION_THRESHOLD
                    ).astype(
                        int
                    ),
                    "p_attack": test_probabilities,
                })
            )

            # Save only the seed-0 reference model to avoid unnecessary
            # storage inflation. All five seeds remain fully reproducible.
            if seed == 0:
                model_path = (
                    results_dir
                    / f"RF_{protocol}_seed0.joblib"
                )

                joblib.dump(
                    final_model,
                    model_path,
                    compress=3,
                )

                hash_lines.append(
                    f"{sha256_file(model_path)}  "
                    f"{model_path.name}"
                )

            logger.info(
                "%s | seed=%s | TEST MCC=%.6f F1=%.6f "
                "FPR=%.6f FNR=%.6f",
                protocol,
                seed,
                metrics[
                    "mcc"
                ],
                metrics[
                    "f1"
                ],
                metrics[
                    "fpr"
                ],
                metrics[
                    "fnr"
                ],
            )

    # ================================================================
    # CONSOLIDATION
    # ================================================================
    search_df = pd.DataFrame(
        search_rows
    )

    selected_df = pd.DataFrame(
        selected_rows
    )

    seed_df = pd.DataFrame(
        seed_rows
    )

    aggregate_df = aggregate_seed_results(
        seed_df
    )

    complexity_df = pd.DataFrame(
        complexity_rows
    )

    complexity_summary_df = aggregate_complexity(
        complexity_df
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    importance_rows = []

    for protocol in PROTOCOLS:
        matrix = np.vstack(
            importance_accumulator[
                protocol
            ]
        )

        mean_importance = matrix.mean(
            axis=0
        )

        std_importance = matrix.std(
            axis=0,
            ddof=1,
        )

        feature_names = pd.read_csv(
            preprocessed_dir
            / protocol
            / "unscaled"
            / "feature_names.csv"
        )[
            "transformed_feature"
        ].tolist()

        for feature, mean_value, std_value in zip(
            feature_names,
            mean_importance,
            std_importance,
        ):
            importance_rows.append({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "feature": feature,
                "importance_mean": float(
                    mean_value
                ),
                "importance_std": float(
                    std_value
                ),
            })

    importance_df = pd.DataFrame(
        importance_rows
    ).sort_values(
        [
            "protocol",
            "importance_mean",
        ],
        ascending=[
            True,
            False,
        ],
        kind="mergesort",
    )

    output_csvs = {
        "validation_search_results.csv": search_df,
        "selected_hyperparameters.csv": selected_df,
        "seed_results.csv": seed_df,
        "aggregate_results.csv": aggregate_df,
        "complexity_metrics.csv": complexity_df,
        "complexity_summary.csv": complexity_summary_df,
        "feature_importance.csv": importance_df,
    }

    for filename, dataframe in output_csvs.items():
        dataframe.to_csv(
            results_dir
            / filename,
            index=False,
        )

    predictions_path = (
        results_dir
        / "test_predictions.csv.gz"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
        compression="gzip",
    )

    environment = {
        "utc_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "decision_threshold": DECISION_THRESHOLD,
        "hpo_seed": HPO_SEED,
        "final_seeds": FINAL_SEEDS,
        "n_estimators": N_ESTIMATORS,
        "max_depths": [
            "None"
            if x is None
            else x
            for x in MAX_DEPTHS
        ],
        "max_features": MAX_FEATURES,
        "min_samples_leafs": MIN_SAMPLES_LEAFS,
        "class_weights": [
            "None"
            if x is None
            else x
            for x in CLASS_WEIGHTS
        ],
        "n_jobs_predictive_stage": N_JOBS,
        "operational_benchmark_deferred": True,
    }

    environment_path = (
        results_dir
        / "environment.json"
    )

    with environment_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            environment,
            f,
            indent=2,
            default=str,
        )

    for filename in [
        *output_csvs.keys(),
        "test_predictions.csv.gz",
        "environment.json",
    ]:
        path = (
            results_dir
            / filename
        )

        hash_lines.append(
            f"{sha256_file(path)}  {filename}"
        )

    total_experiment_wall_time_s = (
        time.perf_counter()
        - experiment_start
    )

    summary_lines = [
        f"OpenIDSBench - {DATASET_NAME} - Random Forest Summary",
        "=" * 76,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"HPO seed: {HPO_SEED}",
        f"Final seeds: {FINAL_SEEDS}",
        f"n_estimators: {N_ESTIMATORS}",
        "",
        "SELECTION RULE",
        "Maximum validation MCC; ties resolved by lower FNR, lower total node count, then lower max depth.",
        "",
        "FINAL TEST RESULTS (mean over 5 seeds)",
    ]

    for _, row in aggregate_df.iterrows():
        selected = selected_df[
            selected_df[
                "protocol"
            ] == row[
                "protocol"
            ]
        ].iloc[0]

        summary_lines.extend([
            f"{row['protocol']}:",
            f"  max_depth={selected['max_depth']}",
            f"  max_features={selected['max_features']}",
            f"  min_samples_leaf={selected['min_samples_leaf']}",
            f"  class_weight={selected['class_weight']}",
            f"  validation MCC={selected['validation_mcc']:.6f}",
            f"  test MCC={row['mcc_mean']:.6f} "
            f"[95% CI {row['mcc_ci95_low']:.6f}, {row['mcc_ci95_high']:.6f}]",
            f"  test F1={row['f1_mean']:.6f}",
            f"  test precision={row['precision_mean']:.6f}",
            f"  test recall={row['recall_mean']:.6f}",
            f"  test FPR={row['fpr_mean']:.6f}",
            f"  test FNR={row['fnr_mean']:.6f}",
            "",
        ])

    summary_lines.extend([
        "TOTAL EXPERIMENT WALL TIME",
        f"{total_experiment_wall_time_s:.6f} s",
        "",
        "NOTE",
        "The HPO stage uses validation only. Five final seeds are evaluated after hyperparameters are frozen.",
        "Operational benchmarking is deferred to the isolated-process benchmark stage.",
    ])

    summary_path = (
        results_dir
        / "rf_summary.txt"
    )

    summary_path.write_text(
        "\n".join(
            summary_lines
        ) + "\n",
        encoding="utf-8",
    )

    hash_lines.append(
        f"{sha256_file(summary_path)}  rf_summary.txt"
    )

    hash_path = (
        results_dir
        / "rf_hashes.sha256"
    )

    hash_path.write_text(
        "\n".join(
            hash_lines
        ) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Random Forest experiment completed successfully."
    )

    logger.info(
        "Total experiment wall time: %.3f s",
        total_experiment_wall_time_s,
    )

    print()
    print("Random Forest - selected hyperparameters")
    print("----------------------------------------")

    print(
        selected_df[
            [
                "protocol",
                "n_estimators",
                "max_depth",
                "max_features",
                "min_samples_leaf",
                "class_weight",
                "validation_mcc",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("Random Forest - final 5-seed aggregate results")
    print("----------------------------------------------")

    print(
        aggregate_df[
            [
                "protocol",
                "mcc_mean",
                "mcc_std",
                "mcc_ci95_low",
                "mcc_ci95_high",
                "f1_mean",
                "precision_mean",
                "recall_mean",
                "roc_auc_mean",
                "pr_auc_mean",
                "fpr_mean",
                "fnr_mean",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("Random Forest - complexity summary")
    print("----------------------------------")

    print(
        complexity_summary_df.to_string(
            index=False
        )
    )

    print()
    print(
        f"Total experiment wall time: "
        f"{total_experiment_wall_time_s:.3f} s"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
