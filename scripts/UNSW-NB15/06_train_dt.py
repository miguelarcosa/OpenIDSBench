
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 06: Decision Tree

Definitive predictive benchmark for Decision Tree.

Input
-----
Uses UNSCALED matrices from Step 04.

Hyperparameter grid
-------------------
criterion:
    gini, entropy

max_depth:
    5, 10, 20, 30, None

min_samples_leaf:
    1, 5, 10

class_weight:
    None, balanced

Selection
---------
1. Maximum MCC on VALIDATION at threshold 0.5.
2. Lower FNR.
3. Lower node_count.
4. Lower max_depth when comparable.

Final model
-----------
- Refit selected configuration on TRAIN + VALIDATION.
- Evaluate TEST exactly once.
- TEST is not used for selection.

Outputs
-------
datasets/UNSW-NB15/results/DT/
    validation_search_results.csv
    selected_hyperparameters.csv
    test_results.csv
    complexity_metrics.csv
    feature_importance.csv
    test_predictions.csv
    environment.json
    DT_<protocol>.joblib
    dt_hashes.sha256
    dt_summary.txt

logs/UNSW-NB15/
    06_train_dt.log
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
from sklearn.tree import DecisionTreeClassifier


DATASET_NAME = "UNSW-NB15"
MODEL_NAME = "DecisionTree"
DECISION_THRESHOLD = 0.5
RANDOM_STATE = 0

PROTOCOLS = [
    "P1_random",
    "P2_official",
    "P3_clean_official",
]

CRITERIA = [
    "gini",
    "entropy",
]

MAX_DEPTHS = [
    5,
    10,
    20,
    30,
    None,
]

MIN_SAMPLES_LEAFS = [
    1,
    5,
    10,
]

CLASS_WEIGHTS = [
    None,
    "balanced",
]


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

    logger = logging.getLogger("openidsbench.unsw.dt")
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
    base = (
        preprocessed_dir
        / protocol
    )

    unscaled = (
        base
        / "unscaled"
    )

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
    criterion: str,
    max_depth,
    min_samples_leaf: int,
    class_weight,
) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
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


def sortable_depth(value):
    if pd.isna(value):
        return 10**9

    if value == "None":
        return 10**9

    return int(value)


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
        / "DT"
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
        log_dir / "06_train_dt.log"
    )

    logger.info(
        "Project root: %s",
        root,
    )

    logger.info(
        "Starting definitive Decision Tree experiment."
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
    test_rows = []
    complexity_rows = []
    importance_frames = []
    prediction_frames = []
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

        protocol_rows = []

        for criterion in CRITERIA:
            for max_depth in MAX_DEPTHS:
                for min_samples_leaf in MIN_SAMPLES_LEAFS:
                    for class_weight in CLASS_WEIGHTS:
                        model = build_model(
                            criterion,
                            max_depth,
                            min_samples_leaf,
                            class_weight,
                        )

                        fit_start = time.perf_counter()

                        model.fit(
                            X_train,
                            y_train,
                        )

                        training_time_s = (
                            time.perf_counter()
                            - fit_start
                        )

                        infer_start = time.perf_counter()

                        validation_probabilities = (
                            model.predict_proba(
                                X_validation
                            )[:, 1]
                        )

                        validation_inference_time_s = (
                            time.perf_counter()
                            - infer_start
                        )

                        metrics = predictive_metrics(
                            y_validation,
                            validation_probabilities,
                        )

                        row = {
                            "dataset": DATASET_NAME,
                            "model": MODEL_NAME,
                            "protocol": protocol,
                            "criterion": criterion,
                            "max_depth": (
                                "None"
                                if max_depth is None
                                else int(max_depth)
                            ),
                            "min_samples_leaf": int(
                                min_samples_leaf
                            ),
                            "class_weight": (
                                "None"
                                if class_weight is None
                                else str(class_weight)
                            ),
                            "n_train": X_train.shape[0],
                            "n_validation": X_validation.shape[0],
                            "n_features": X_train.shape[1],
                            "training_time_s": training_time_s,
                            "validation_inference_time_s": (
                                validation_inference_time_s
                            ),
                            "tree_depth": int(
                                model.get_depth()
                            ),
                            "n_leaves": int(
                                model.get_n_leaves()
                            ),
                            "node_count": int(
                                model.tree_.node_count
                            ),
                            **metrics,
                        }

                        search_rows.append(row)
                        protocol_rows.append(row)

        ranking = pd.DataFrame(
            protocol_rows
        )

        ranking["_depth_sort"] = ranking[
            "max_depth"
        ].map(sortable_depth)

        ranking = ranking.sort_values(
            by=[
                "mcc",
                "fnr",
                "node_count",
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

        best_max_depth = (
            None
            if best["max_depth"] == "None"
            else int(best["max_depth"])
        )

        best_class_weight = (
            None
            if best["class_weight"] == "None"
            else str(best["class_weight"])
        )

        selected_rows.append({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "criterion": best["criterion"],
            "max_depth": (
                "None"
                if best_max_depth is None
                else best_max_depth
            ),
            "min_samples_leaf": int(
                best["min_samples_leaf"]
            ),
            "class_weight": (
                "None"
                if best_class_weight is None
                else best_class_weight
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
            "validation_tree_depth": int(
                best["tree_depth"]
            ),
            "validation_n_leaves": int(
                best["n_leaves"]
            ),
            "validation_node_count": int(
                best["node_count"]
            ),
            "decision_threshold": (
                DECISION_THRESHOLD
            ),
        })

        logger.info(
            "%s | selected criterion=%s max_depth=%s "
            "min_samples_leaf=%s class_weight=%s | "
            "validation MCC=%.6f",
            protocol,
            best["criterion"],
            best["max_depth"],
            int(best["min_samples_leaf"]),
            best["class_weight"],
            best["mcc"],
        )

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

        final_model = build_model(
            str(best["criterion"]),
            best_max_depth,
            int(best["min_samples_leaf"]),
            best_class_weight,
        )

        final_fit_start = time.perf_counter()

        final_model.fit(
            X_final_fit,
            y_final_fit,
        )

        final_fit_time_s = (
            time.perf_counter()
            - final_fit_start
        )

        test_start = time.perf_counter()

        test_probabilities = (
            final_model.predict_proba(
                X_test
            )[:, 1]
        )

        test_inference_time_s = (
            time.perf_counter()
            - test_start
        )

        test_metrics = predictive_metrics(
            y_test,
            test_probabilities,
        )

        model_path = (
            results_dir
            / f"DT_{protocol}.joblib"
        )

        joblib.dump(
            final_model,
            model_path,
            compress=3,
        )

        model_size_mb = (
            model_path.stat().st_size
            / (1024**2)
        )

        test_rows.append({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "criterion": best["criterion"],
            "max_depth": (
                "None"
                if best_max_depth is None
                else best_max_depth
            ),
            "min_samples_leaf": int(
                best["min_samples_leaf"]
            ),
            "class_weight": (
                "None"
                if best_class_weight is None
                else best_class_weight
            ),
            "n_final_fit": X_final_fit.shape[0],
            "n_test": X_test.shape[0],
            "n_features": X_final_fit.shape[1],
            "final_fit_time_s": final_fit_time_s,
            "test_inference_time_s": test_inference_time_s,
            "model_size_mb": model_size_mb,
            **test_metrics,
        })

        complexity_rows.append({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "tree_depth": int(
                final_model.get_depth()
            ),
            "n_leaves": int(
                final_model.get_n_leaves()
            ),
            "node_count": int(
                final_model.tree_.node_count
            ),
            "n_input_features": X_final_fit.shape[1],
        })

        importance = pd.DataFrame({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "feature": feature_names,
            "importance": final_model.feature_importances_,
        })

        importance = importance.sort_values(
            "importance",
            ascending=False,
            kind="mergesort",
        )

        importance_frames.append(
            importance
        )

        prediction_frames.append(
            pd.DataFrame({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "row_index": np.arange(
                    len(y_test)
                ),
                "y_true": y_test.astype(int),
                "y_pred": (
                    test_probabilities
                    >= DECISION_THRESHOLD
                ).astype(int),
                "p_attack": test_probabilities,
            })
        )

        hash_lines.append(
            f"{sha256_file(model_path)}  "
            f"{model_path.name}"
        )

        logger.info(
            "%s | TEST MCC=%.6f F1=%.6f Precision=%.6f "
            "Recall=%.6f FPR=%.6f FNR=%.6f",
            protocol,
            test_metrics["mcc"],
            test_metrics["f1"],
            test_metrics["precision"],
            test_metrics["recall"],
            test_metrics["fpr"],
            test_metrics["fnr"],
        )

    search_df = pd.DataFrame(
        search_rows
    )

    selected_df = pd.DataFrame(
        selected_rows
    )

    test_df = pd.DataFrame(
        test_rows
    )

    complexity_df = pd.DataFrame(
        complexity_rows
    )

    importance_df = pd.concat(
        importance_frames,
        ignore_index=True,
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    output_files = {
        "validation_search_results.csv": search_df,
        "selected_hyperparameters.csv": selected_df,
        "test_results.csv": test_df,
        "complexity_metrics.csv": complexity_df,
        "feature_importance.csv": importance_df,
        "test_predictions.csv": predictions_df,
    }

    for filename, dataframe in output_files.items():
        dataframe.to_csv(
            results_dir / filename,
            index=False,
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
        "random_state": RANDOM_STATE,
        "decision_threshold": DECISION_THRESHOLD,
        "criteria": CRITERIA,
        "max_depths": [
            "None" if x is None else x
            for x in MAX_DEPTHS
        ],
        "min_samples_leafs": MIN_SAMPLES_LEAFS,
        "class_weights": [
            "None" if x is None else x
            for x in CLASS_WEIGHTS
        ],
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
        *output_files.keys(),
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
        f"OpenIDSBench - {DATASET_NAME} - Decision Tree Summary",
        "=" * 72,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"Random state: {RANDOM_STATE}",
        f"Decision threshold: {DECISION_THRESHOLD}",
        "",
        "SELECTION RULE",
        "Maximum validation MCC; ties resolved by lower FNR, lower node count, then lower depth.",
        "",
        "FINAL TEST RESULTS",
    ]

    for _, row in test_df.iterrows():
        selected = selected_df[
            selected_df["protocol"]
            == row["protocol"]
        ].iloc[0]

        complexity = complexity_df[
            complexity_df["protocol"]
            == row["protocol"]
        ].iloc[0]

        summary_lines.extend([
            f"{row['protocol']}:",
            f"  criterion={selected['criterion']}",
            f"  max_depth={selected['max_depth']}",
            f"  min_samples_leaf={selected['min_samples_leaf']}",
            f"  class_weight={selected['class_weight']}",
            f"  validation MCC={selected['validation_mcc']:.6f}",
            f"  test MCC={row['mcc']:.6f}",
            f"  test F1={row['f1']:.6f}",
            f"  test precision={row['precision']:.6f}",
            f"  test recall={row['recall']:.6f}",
            f"  test FPR={row['fpr']:.6f}",
            f"  test FNR={row['fnr']:.6f}",
            f"  tree depth={int(complexity['tree_depth'])}",
            f"  leaves={int(complexity['n_leaves'])}",
            f"  nodes={int(complexity['node_count'])}",
            "",
        ])

    summary_lines.extend([
        "TOTAL EXPERIMENT WALL TIME",
        f"{total_experiment_wall_time_s:.6f} s",
        "",
        "NOTE",
        "Operational benchmarking is intentionally deferred to the isolated-process benchmark stage.",
    ])

    summary_path = (
        results_dir
        / "dt_summary.txt"
    )

    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    hash_path = (
        results_dir
        / "dt_hashes.sha256"
    )

    hash_path.write_text(
        "\n".join(hash_lines)
        + "\n"
        + f"{sha256_file(summary_path)}  dt_summary.txt\n",
        encoding="utf-8",
    )

    logger.info(
        "Decision Tree experiment completed successfully."
    )

    logger.info(
        "Total experiment wall time: %.3f s",
        total_experiment_wall_time_s,
    )

    print()
    print("Decision Tree - final results")
    print("-----------------------------")

    print(
        test_df[
            [
                "protocol",
                "mcc",
                "f1",
                "precision",
                "recall",
                "balanced_accuracy",
                "roc_auc",
                "pr_auc",
                "fpr",
                "fnr",
            ]
        ].to_string(index=False)
    )

    print()
    print("Selected hyperparameters")
    print("------------------------")

    print(
        selected_df[
            [
                "protocol",
                "criterion",
                "max_depth",
                "min_samples_leaf",
                "class_weight",
                "validation_mcc",
            ]
        ].to_string(index=False)
    )

    print()
    print("Complexity")
    print("----------")

    print(
        complexity_df.to_string(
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
