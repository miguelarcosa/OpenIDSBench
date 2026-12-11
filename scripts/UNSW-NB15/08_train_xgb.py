
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 08: XGBoost

Definitive predictive benchmark for XGBoost.

Input
-----
Uses UNSCALED matrices from Step 04.

HPO protocol
------------
A single fixed HPO seed (0) is used for TRAIN -> VALIDATION selection.

Fixed:
    n_estimators = 400
    subsample = 0.8
    colsample_bytree = 0.8
    reg_alpha = 0.0
    reg_lambda = 1.0
    tree_method = "hist"
    objective = "binary:logistic"

Grid:
    learning_rate = {0.05, 0.10}
    max_depth = {4, 8}
    min_child_weight = {1, 5}
    scale_pos_weight = {1.0, train_negatives/train_positives}

Total:
    16 configurations per protocol.

Selection:
    1. Maximum validation MCC at threshold 0.5.
    2. Lower validation FNR.
    3. Lower max_depth.
    4. Higher min_child_weight.

Final stochastic evaluation
---------------------------
After hyperparameters are frozen, refit TRAIN + VALIDATION using:
    seeds = [0, 42, 1337, 2026, 9999]

Report mean, standard deviation and t-based 95% CI on TEST.

Operational benchmarking
------------------------
Deferred to the later isolated-process operational stage. Training times stored
here are trace information only and must not be used for cross-model efficiency
claims.

Outputs
-------
datasets/UNSW-NB15/results/XGB/
    validation_search_results.csv
    selected_hyperparameters.csv
    seed_results.csv
    aggregate_results.csv
    complexity_metrics.csv
    complexity_summary.csv
    feature_importance.csv
    test_predictions.csv.gz
    environment.json
    XGB_<protocol>_seed0.json
    xgb_hashes.sha256
    xgb_summary.txt

logs/UNSW-NB15/
    08_train_xgb.log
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

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
from scipy.sparse import load_npz, vstack
from scipy.stats import t as student_t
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
from xgboost import XGBClassifier


DATASET_NAME = "UNSW-NB15"
MODEL_NAME = "XGBoost"
DECISION_THRESHOLD = 0.5

PROTOCOLS = [
    "P1_random",
    "P2_official",
    "P3_clean_official",
]

HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]

N_ESTIMATORS = 400
LEARNING_RATES = [0.05, 0.10]
MAX_DEPTHS = [4, 8]
MIN_CHILD_WEIGHTS = [1, 5]

SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
REG_ALPHA = 0.0
REG_LAMBDA = 1.0
TREE_METHOD = "hist"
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


PROJECT_ROOT = find_project_root(Path(__file__))


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("openidsbench.unsw.xgb")
    logger.setLevel(logging.INFO)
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
    fh.setFormatter(formatter)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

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


def parse_sha256_file(path: Path) -> dict[str, str]:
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

        values[parts[-1]] = parts[0]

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

    expected = parse_sha256_file(manifest_path)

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
        path = preprocessed_dir / relative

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
                f"Integrity check failed for {relative}.\n"
                f"Expected: {expected_hash}\n"
                f"Actual:   {actual_hash}"
            )


def load_protocol(
    preprocessed_dir: Path,
    protocol: str,
):
    base = preprocessed_dir / protocol
    unscaled = base / "unscaled"

    X_train = load_npz(
        unscaled / "X_train.npz"
    ).tocsr()

    X_validation = load_npz(
        unscaled / "X_validation.npz"
    ).tocsr()

    X_test = load_npz(
        unscaled / "X_test.npz"
    ).tocsr()

    y_train = np.load(
        base / "y_train.npy"
    )

    y_validation = np.load(
        base / "y_validation.npy"
    )

    y_test = np.load(
        base / "y_test.npy"
    )

    feature_names = pd.read_csv(
        unscaled / "feature_names.csv"
    )["transformed_feature"].tolist()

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
    learning_rate: float,
    max_depth: int,
    min_child_weight: float,
    scale_pos_weight: float,
    seed: int,
) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=N_ESTIMATORS,
        learning_rate=float(learning_rate),
        max_depth=int(max_depth),
        min_child_weight=float(min_child_weight),
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        scale_pos_weight=float(scale_pos_weight),
        tree_method=TREE_METHOD,
        random_state=int(seed),
        n_jobs=N_JOBS,
        verbosity=0,
    )


def predictive_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = DECISION_THRESHOLD,
) -> dict:
    y_pred = (
        probabilities >= threshold
    ).astype(np.int8)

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
            accuracy_score(y_true, y_pred)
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
        "specificity": float(specificity),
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
        "fpr": float(fpr),
        "fnr": float(fnr),
        "threshold": float(threshold),
    }


def training_balance_ratio(
    y: np.ndarray,
) -> float:
    positives = int(
        np.sum(y == 1)
    )

    negatives = int(
        np.sum(y == 0)
    )

    if positives == 0:
        raise ValueError(
            "Training partition contains no positive samples."
        )

    return float(
        negatives / positives
    )


def booster_complexity(
    model: XGBClassifier,
) -> dict:
    booster = model.get_booster()

    trees_df = booster.trees_to_dataframe()

    total_nodes = int(
        len(trees_df)
    )

    total_leaves = int(
        (
            trees_df["Feature"]
            == "Leaf"
        ).sum()
    )

    internal_nodes = int(
        total_nodes
        - total_leaves
    )

    tree_count = int(
        trees_df["Tree"].nunique()
    )

    nodes_by_tree = (
        trees_df.groupby(
            "Tree"
        ).size()
    )

    leaves_by_tree = (
        trees_df[
            trees_df["Feature"]
            == "Leaf"
        ]
        .groupby("Tree")
        .size()
        .reindex(
            range(tree_count),
            fill_value=0,
        )
    )

    return {
        "n_boosted_trees": tree_count,
        "total_nodes": total_nodes,
        "internal_nodes": internal_nodes,
        "total_leaves": total_leaves,
        "mean_nodes_per_tree": float(
            nodes_by_tree.mean()
        ),
        "mean_leaves_per_tree": float(
            leaves_by_tree.mean()
        ),
    }


def gain_importance(
    model: XGBClassifier,
    feature_names: list[str],
) -> pd.DataFrame:
    raw = model.get_booster().get_score(
        importance_type="gain"
    )

    values = np.zeros(
        len(feature_names),
        dtype=float,
    )

    for key, value in raw.items():
        if key.startswith("f"):
            try:
                index = int(
                    key[1:]
                )
            except ValueError:
                continue

            if 0 <= index < len(values):
                values[index] = float(
                    value
                )

    total = float(
        values.sum()
    )

    if total > 0:
        normalized = (
            values / total
        )
    else:
        normalized = values

    return pd.DataFrame({
        "feature": feature_names,
        "gain_importance_normalized": normalized,
    })


def ci95(
    values: np.ndarray,
) -> tuple[float, float, float, float]:
    values = np.asarray(
        values,
        dtype=float,
    )

    n = len(values)

    mean = float(
        np.mean(values)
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
            mean, std, low, high = ci95(
                sub[metric].to_numpy()
            )

            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high

        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_complexity(
    complexity_df: pd.DataFrame,
) -> pd.DataFrame:
    fields = [
        "n_boosted_trees",
        "total_nodes",
        "internal_nodes",
        "total_leaves",
        "mean_nodes_per_tree",
        "mean_leaves_per_tree",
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
            "n_input_features": int(
                sub["n_input_features"].iloc[0]
            ),
        }

        for field in fields:
            values = sub[
                field
            ].astype(float)

            row[f"{field}_mean"] = float(
                values.mean()
            )

            row[f"{field}_std"] = float(
                values.std(ddof=1)
            )

        rows.append(row)

    return pd.DataFrame(rows)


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
        / "XGB"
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
        / "08_train_xgb.log"
    )

    logger.info(
        "Project root: %s",
        root,
    )

    logger.info(
        "Starting definitive XGBoost experiment."
    )

    logger.info(
        "xgboost=%s | HPO seed=%s | Final seeds=%s",
        xgb.__version__,
        HPO_SEED,
        FINAL_SEEDS,
    )

    logger.info(
        "n_estimators=%s | tree_method=%s | n_jobs=%s",
        N_ESTIMATORS,
        TREE_METHOD,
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

        balanced_ratio = (
            training_balance_ratio(
                y_train
            )
        )

        scale_pos_weights = [
            1.0,
            balanced_ratio,
        ]

        logger.info(
            "%s | train neg/pos ratio=%.6f",
            protocol,
            balanced_ratio,
        )

        protocol_search_rows = []

        configuration = 0
        total_configurations = (
            len(LEARNING_RATES)
            * len(MAX_DEPTHS)
            * len(MIN_CHILD_WEIGHTS)
            * len(scale_pos_weights)
        )

        # ============================================================
        # HPO: TRAIN -> VALIDATION ONLY
        # ============================================================
        for learning_rate in LEARNING_RATES:
            for max_depth in MAX_DEPTHS:
                for min_child_weight in MIN_CHILD_WEIGHTS:
                    for scale_pos_weight in scale_pos_weights:
                        configuration += 1

                        logger.info(
                            "%s | HPO %02d/%02d | lr=%s depth=%s "
                            "min_child=%s scale_pos_weight=%.6f",
                            protocol,
                            configuration,
                            total_configurations,
                            learning_rate,
                            max_depth,
                            min_child_weight,
                            scale_pos_weight,
                        )

                        model = build_model(
                            learning_rate=learning_rate,
                            max_depth=max_depth,
                            min_child_weight=min_child_weight,
                            scale_pos_weight=scale_pos_weight,
                            seed=HPO_SEED,
                        )

                        fit_start = time.perf_counter()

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

                        row = {
                            "dataset": DATASET_NAME,
                            "model": MODEL_NAME,
                            "protocol": protocol,
                            "hpo_seed": HPO_SEED,
                            "n_estimators": N_ESTIMATORS,
                            "learning_rate": float(
                                learning_rate
                            ),
                            "max_depth": int(
                                max_depth
                            ),
                            "min_child_weight": float(
                                min_child_weight
                            ),
                            "subsample": SUBSAMPLE,
                            "colsample_bytree": COLSAMPLE_BYTREE,
                            "scale_pos_weight": float(
                                scale_pos_weight
                            ),
                            "scale_pos_weight_source": (
                                "unity"
                                if np.isclose(
                                    scale_pos_weight,
                                    1.0,
                                )
                                else "train_neg_over_pos"
                            ),
                            "training_time_s_trace": fit_time_s,
                            **metrics,
                        }

                        search_rows.append(row)
                        protocol_search_rows.append(row)

                        logger.info(
                            "%s | val MCC=%.6f F1=%.6f "
                            "FPR=%.6f FNR=%.6f",
                            protocol,
                            metrics["mcc"],
                            metrics["f1"],
                            metrics["fpr"],
                            metrics["fnr"],
                        )

        ranking = (
            pd.DataFrame(
                protocol_search_rows
            )
            .sort_values(
                by=[
                    "mcc",
                    "fnr",
                    "max_depth",
                    "min_child_weight",
                ],
                ascending=[
                    False,
                    True,
                    True,
                    False,
                ],
                kind="mergesort",
            )
        )

        best = ranking.iloc[0]

        selected_rows.append({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "hpo_seed": HPO_SEED,
            "n_estimators": N_ESTIMATORS,
            "learning_rate": float(
                best["learning_rate"]
            ),
            "max_depth": int(
                best["max_depth"]
            ),
            "min_child_weight": float(
                best["min_child_weight"]
            ),
            "subsample": SUBSAMPLE,
            "colsample_bytree": COLSAMPLE_BYTREE,
            "scale_pos_weight": float(
                best["scale_pos_weight"]
            ),
            "scale_pos_weight_source": str(
                best[
                    "scale_pos_weight_source"
                ]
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
            "decision_threshold": (
                DECISION_THRESHOLD
            ),
        })

        logger.info(
            "%s | SELECTED | lr=%s depth=%s min_child=%s "
            "scale_pos_weight=%.6f | validation MCC=%.6f",
            protocol,
            best["learning_rate"],
            int(best["max_depth"]),
            best["min_child_weight"],
            best["scale_pos_weight"],
            best["mcc"],
        )

        # ============================================================
        # FINAL FIVE-SEED EVALUATION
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
                learning_rate=float(
                    best["learning_rate"]
                ),
                max_depth=int(
                    best["max_depth"]
                ),
                min_child_weight=float(
                    best["min_child_weight"]
                ),
                scale_pos_weight=float(
                    best["scale_pos_weight"]
                ),
                seed=seed,
            )

            fit_start = time.perf_counter()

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

            complexity = booster_complexity(
                final_model
            )

            seed_rows.append({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "seed": seed,
                "n_estimators": N_ESTIMATORS,
                "learning_rate": float(
                    best["learning_rate"]
                ),
                "max_depth": int(
                    best["max_depth"]
                ),
                "min_child_weight": float(
                    best["min_child_weight"]
                ),
                "subsample": SUBSAMPLE,
                "colsample_bytree": COLSAMPLE_BYTREE,
                "scale_pos_weight": float(
                    best["scale_pos_weight"]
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
                "n_input_features": (
                    X_final_fit.shape[1]
                ),
                **complexity,
            })

            importance_accumulator[
                protocol
            ].append(
                gain_importance(
                    final_model,
                    feature_names,
                )[
                    "gain_importance_normalized"
                ].to_numpy()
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
                    "p_attack": (
                        test_probabilities
                    ),
                })
            )

            if seed == 0:
                model_path = (
                    results_dir
                    / f"XGB_{protocol}_seed0.json"
                )

                final_model.save_model(
                    model_path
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
                metrics["mcc"],
                metrics["f1"],
                metrics["fpr"],
                metrics["fnr"],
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

    complexity_summary_df = (
        aggregate_complexity(
            complexity_df
        )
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

        mean_importance = (
            matrix.mean(
                axis=0
            )
        )

        std_importance = (
            matrix.std(
                axis=0,
                ddof=1,
            )
        )

        feature_names = pd.read_csv(
            preprocessed_dir
            / protocol
            / "unscaled"
            / "feature_names.csv"
        )["transformed_feature"].tolist()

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
                "gain_importance_mean": float(
                    mean_value
                ),
                "gain_importance_std": float(
                    std_value
                ),
            })

    importance_df = pd.DataFrame(
        importance_rows
    ).sort_values(
        [
            "protocol",
            "gain_importance_mean",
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
        "xgboost_version": xgb.__version__,
        "decision_threshold": DECISION_THRESHOLD,
        "hpo_seed": HPO_SEED,
        "final_seeds": FINAL_SEEDS,
        "n_estimators": N_ESTIMATORS,
        "learning_rates": LEARNING_RATES,
        "max_depths": MAX_DEPTHS,
        "min_child_weights": MIN_CHILD_WEIGHTS,
        "subsample": SUBSAMPLE,
        "colsample_bytree": COLSAMPLE_BYTREE,
        "reg_alpha": REG_ALPHA,
        "reg_lambda": REG_LAMBDA,
        "tree_method": TREE_METHOD,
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
        f"OpenIDSBench - {DATASET_NAME} - XGBoost Summary",
        "=" * 72,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"XGBoost version: {xgb.__version__}",
        f"HPO seed: {HPO_SEED}",
        f"Final seeds: {FINAL_SEEDS}",
        f"n_estimators: {N_ESTIMATORS}",
        "",
        "SELECTION RULE",
        "Maximum validation MCC; ties resolved by lower FNR, lower max depth, then higher min_child_weight.",
        "",
        "FINAL TEST RESULTS (mean over 5 seeds)",
    ]

    for _, row in aggregate_df.iterrows():
        selected = selected_df[
            selected_df["protocol"]
            == row["protocol"]
        ].iloc[0]

        summary_lines.extend([
            f"{row['protocol']}:",
            f"  learning_rate={selected['learning_rate']}",
            f"  max_depth={selected['max_depth']}",
            f"  min_child_weight={selected['min_child_weight']}",
            f"  scale_pos_weight={selected['scale_pos_weight']:.6f}",
            f"  validation MCC={selected['validation_mcc']:.6f}",
            f"  test MCC={row['mcc_mean']:.6f} "
            f"[95% CI {row['mcc_ci95_low']:.6f}, "
            f"{row['mcc_ci95_high']:.6f}]",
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
        "TEST is not used in hyperparameter selection.",
        "Operational benchmarking is deferred to the isolated-process benchmark stage.",
    ])

    summary_path = (
        results_dir
        / "xgb_summary.txt"
    )

    summary_path.write_text(
        "\n".join(
            summary_lines
        ) + "\n",
        encoding="utf-8",
    )

    hash_lines.append(
        f"{sha256_file(summary_path)}  "
        "xgb_summary.txt"
    )

    hash_path = (
        results_dir
        / "xgb_hashes.sha256"
    )

    hash_path.write_text(
        "\n".join(
            hash_lines
        ) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "XGBoost experiment completed successfully."
    )

    logger.info(
        "Total experiment wall time: %.3f s",
        total_experiment_wall_time_s,
    )

    print()
    print("XGBoost - selected hyperparameters")
    print("----------------------------------")

    print(
        selected_df[
            [
                "protocol",
                "n_estimators",
                "learning_rate",
                "max_depth",
                "min_child_weight",
                "scale_pos_weight",
                "validation_mcc",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("XGBoost - final 5-seed aggregate results")
    print("----------------------------------------")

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
    print("XGBoost - complexity summary")
    print("----------------------------")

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
    raise SystemExit(main())
