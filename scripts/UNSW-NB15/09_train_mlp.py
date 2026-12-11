
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 09: MLP

Definitive predictive benchmark for a feed-forward Multilayer Perceptron.

Input
-----
Uses SCALED matrices from Step 04.

HPO protocol
------------
Fixed HPO seed:
    0

Fixed:
    solver = "adam"
    activation = "relu"
    batch_size = 512
    max_iter = 200
    early_stopping = True
    validation_fraction = 0.10
    n_iter_no_change = 15
    tol = 1e-4

Grid:
    hidden_layer_sizes = {(128,), (128, 64), (256, 128)}
    alpha = {1e-4, 1e-3}
    learning_rate_init = {1e-3, 5e-4}
    sample_weight_mode = {"none", "balanced"}

Total:
    24 configurations per protocol.

Selection:
    1. Maximum MCC on external VALIDATION at threshold 0.5.
    2. Lower FNR.
    3. Fewer trainable parameters.
    4. Higher alpha.

Final stochastic evaluation
---------------------------
After hyperparameters are frozen, refit TRAIN+VALIDATION for five seeds:
    [0, 42, 1337, 2026, 9999]

The MLP still uses early_stopping=True, so a 10% internal validation fraction is
drawn from the final fit set for convergence control. TEST is never used for
selection or early stopping.

Balanced sample weighting
-------------------------
For configurations with sample_weight_mode="balanced", class-balanced
sample weights are computed from the partition used for fitting:
    w_c = n / (2 * n_c)

Operational benchmarking
------------------------
Deferred to the isolated-process operational stage. Any fit times stored here
are trace information only.

Outputs
-------
datasets/UNSW-NB15/results/MLP/
    validation_search_results.csv
    selected_hyperparameters.csv
    seed_results.csv
    aggregate_results.csv
    complexity_metrics.csv
    complexity_summary.csv
    convergence_metrics.csv
    test_predictions.csv.gz
    environment.json
    MLP_<protocol>_seed0.joblib
    mlp_hashes.sha256
    mlp_summary.txt

logs/UNSW-NB15/
    09_train_mlp.log
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import load_npz, vstack
from scipy.stats import t as student_t
from sklearn.exceptions import ConvergenceWarning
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
from sklearn.neural_network import MLPClassifier


DATASET_NAME = "UNSW-NB15"
MODEL_NAME = "MLP"
DECISION_THRESHOLD = 0.5

PROTOCOLS = [
    "P1_random",
    "P2_official",
    "P3_clean_official",
]

HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]

HIDDEN_LAYER_SIZES = [
    (128,),
    (128, 64),
    (256, 128),
]

ALPHAS = [
    1e-4,
    1e-3,
]

LEARNING_RATES = [
    1e-3,
    5e-4,
]

SAMPLE_WEIGHT_MODES = [
    "none",
    "balanced",
]

SOLVER = "adam"
ACTIVATION = "relu"
BATCH_SIZE = 512
MAX_ITER = 200
EARLY_STOPPING = True
VALIDATION_FRACTION = 0.10
N_ITER_NO_CHANGE = 15
TOL = 1e-4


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

    logger = logging.getLogger("openidsbench.unsw.mlp")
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
            f"{protocol}/scaled/X_train.npz",
            f"{protocol}/scaled/X_validation.npz",
            f"{protocol}/scaled/X_test.npz",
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
    scaled = base / "scaled"

    X_train = load_npz(
        scaled / "X_train.npz"
    ).tocsr()

    X_validation = load_npz(
        scaled / "X_validation.npz"
    ).tocsr()

    X_test = load_npz(
        scaled / "X_test.npz"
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

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    )


def balanced_sample_weights(
    y: np.ndarray,
) -> np.ndarray:
    y = np.asarray(y)

    n = len(y)
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))

    if n0 == 0 or n1 == 0:
        raise ValueError(
            "Both classes are required to compute balanced weights."
        )

    w0 = n / (2.0 * n0)
    w1 = n / (2.0 * n1)

    return np.where(
        y == 0,
        w0,
        w1,
    ).astype(np.float64)


def fit_sample_weight(
    y: np.ndarray,
    mode: str,
):
    if mode == "none":
        return None

    if mode == "balanced":
        return balanced_sample_weights(y)

    raise ValueError(
        f"Unknown sample_weight_mode: {mode}"
    )


def build_model(
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    seed: int,
) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        activation=ACTIVATION,
        solver=SOLVER,
        alpha=float(alpha),
        batch_size=BATCH_SIZE,
        learning_rate="constant",
        learning_rate_init=float(learning_rate_init),
        max_iter=MAX_ITER,
        shuffle=True,
        random_state=int(seed),
        tol=TOL,
        early_stopping=EARLY_STOPPING,
        validation_fraction=VALIDATION_FRACTION,
        n_iter_no_change=N_ITER_NO_CHANGE,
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


def architecture_string(
    hidden_layer_sizes: tuple[int, ...],
) -> str:
    return "-".join(
        str(x)
        for x in hidden_layer_sizes
    )


def parse_architecture(
    value: str,
) -> tuple[int, ...]:
    return tuple(
        int(x)
        for x in str(value).split("-")
    )


def parameter_count_from_architecture(
    n_input_features: int,
    hidden_layer_sizes: tuple[int, ...],
) -> int:
    layer_sizes = (
        [int(n_input_features)]
        + list(hidden_layer_sizes)
        + [1]
    )

    total = 0

    for n_in, n_out in zip(
        layer_sizes[:-1],
        layer_sizes[1:],
    ):
        total += (
            n_in * n_out
            + n_out
        )

    return int(total)


def model_complexity(
    model: MLPClassifier,
) -> dict:
    weight_parameters = int(
        sum(
            np.asarray(w).size
            for w in model.coefs_
        )
    )

    bias_parameters = int(
        sum(
            np.asarray(b).size
            for b in model.intercepts_
        )
    )

    hidden_neurons = int(
        sum(
            model.hidden_layer_sizes
            if isinstance(
                model.hidden_layer_sizes,
                tuple,
            )
            else (
                model.hidden_layer_sizes,
            )
        )
    )

    return {
        "n_layers": int(
            model.n_layers_
        ),
        "n_hidden_layers": int(
            len(
                model.hidden_layer_sizes
                if isinstance(
                    model.hidden_layer_sizes,
                    tuple,
                )
                else (
                    model.hidden_layer_sizes,
                )
            )
        ),
        "hidden_neurons_total": hidden_neurons,
        "weight_parameters": weight_parameters,
        "bias_parameters": bias_parameters,
        "trainable_parameters": int(
            weight_parameters
            + bias_parameters
        ),
        "n_iter": int(
            model.n_iter_
        ),
        "final_loss": float(
            model.loss_
        ),
        "converged_before_max_iter": bool(
            model.n_iter_
            < MAX_ITER
        ),
    }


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
        return mean, 0.0, mean, mean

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
        "n_layers",
        "n_hidden_layers",
        "hidden_neurons_total",
        "weight_parameters",
        "bias_parameters",
        "trainable_parameters",
        "n_iter",
        "final_loss",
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
            "architecture": str(
                sub["architecture"].iloc[0]
            ),
        }

        for field in fields:
            values = sub[field].astype(float)

            row[f"{field}_mean"] = float(
                values.mean()
            )

            row[f"{field}_std"] = float(
                values.std(ddof=1)
            )

        row[
            "converged_before_max_iter_all"
        ] = bool(
            sub[
                "converged_before_max_iter"
            ].all()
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
        / "MLP"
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
        / "09_train_mlp.log"
    )

    logger.info(
        "Project root: %s",
        root,
    )

    logger.info(
        "Starting definitive MLP experiment."
    )

    logger.info(
        "HPO seed=%s | Final seeds=%s",
        HPO_SEED,
        FINAL_SEEDS,
    )

    logger.info(
        "solver=%s activation=%s batch_size=%s max_iter=%s early_stopping=%s",
        SOLVER,
        ACTIVATION,
        BATCH_SIZE,
        MAX_ITER,
        EARLY_STOPPING,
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
    convergence_rows = []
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

        configuration = 0

        total_configurations = (
            len(HIDDEN_LAYER_SIZES)
            * len(ALPHAS)
            * len(LEARNING_RATES)
            * len(SAMPLE_WEIGHT_MODES)
        )

        # ============================================================
        # HPO: TRAIN -> external VALIDATION only
        # ============================================================
        for hidden_layer_sizes in HIDDEN_LAYER_SIZES:
            for alpha in ALPHAS:
                for learning_rate_init in LEARNING_RATES:
                    for weight_mode in SAMPLE_WEIGHT_MODES:
                        configuration += 1

                        architecture = architecture_string(
                            hidden_layer_sizes
                        )

                        logger.info(
                            "%s | HPO %02d/%02d | arch=%s alpha=%s "
                            "lr=%s weights=%s",
                            protocol,
                            configuration,
                            total_configurations,
                            architecture,
                            alpha,
                            learning_rate_init,
                            weight_mode,
                        )

                        model = build_model(
                            hidden_layer_sizes=hidden_layer_sizes,
                            alpha=alpha,
                            learning_rate_init=learning_rate_init,
                            seed=HPO_SEED,
                        )

                        sample_weight = fit_sample_weight(
                            y_train,
                            weight_mode,
                        )

                        fit_start = time.perf_counter()

                        with warnings.catch_warnings():
                            warnings.simplefilter(
                                "ignore",
                                ConvergenceWarning,
                            )

                            model.fit(
                                X_train,
                                y_train,
                                sample_weight=sample_weight,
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

                        complexity = model_complexity(
                            model
                        )

                        expected_params = (
                            parameter_count_from_architecture(
                                X_train.shape[1],
                                hidden_layer_sizes,
                            )
                        )

                        if (
                            complexity[
                                "trainable_parameters"
                            ]
                            != expected_params
                        ):
                            raise RuntimeError(
                                "MLP parameter-count invariant failed."
                            )

                        row = {
                            "dataset": DATASET_NAME,
                            "model": MODEL_NAME,
                            "protocol": protocol,
                            "hpo_seed": HPO_SEED,
                            "architecture": architecture,
                            "alpha": float(alpha),
                            "learning_rate_init": float(
                                learning_rate_init
                            ),
                            "sample_weight_mode": weight_mode,
                            "batch_size": BATCH_SIZE,
                            "training_time_s_trace": fit_time_s,
                            **complexity,
                            **metrics,
                        }

                        search_rows.append(row)
                        protocol_search_rows.append(row)

                        logger.info(
                            "%s | val MCC=%.6f F1=%.6f FPR=%.6f "
                            "FNR=%.6f iter=%s params=%s",
                            protocol,
                            metrics["mcc"],
                            metrics["f1"],
                            metrics["fpr"],
                            metrics["fnr"],
                            complexity["n_iter"],
                            complexity[
                                "trainable_parameters"
                            ],
                        )

        ranking = (
            pd.DataFrame(
                protocol_search_rows
            )
            .sort_values(
                by=[
                    "mcc",
                    "fnr",
                    "trainable_parameters",
                    "alpha",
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

        selected_architecture = (
            parse_architecture(
                best["architecture"]
            )
        )

        selected_rows.append({
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
            "protocol": protocol,
            "hpo_seed": HPO_SEED,
            "architecture": str(
                best["architecture"]
            ),
            "alpha": float(
                best["alpha"]
            ),
            "learning_rate_init": float(
                best[
                    "learning_rate_init"
                ]
            ),
            "sample_weight_mode": str(
                best[
                    "sample_weight_mode"
                ]
            ),
            "batch_size": BATCH_SIZE,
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
            "validation_n_iter": int(
                best["n_iter"]
            ),
            "validation_trainable_parameters": int(
                best[
                    "trainable_parameters"
                ]
            ),
            "decision_threshold": (
                DECISION_THRESHOLD
            ),
        })

        logger.info(
            "%s | SELECTED | arch=%s alpha=%s lr=%s weights=%s "
            "| validation MCC=%.6f",
            protocol,
            best["architecture"],
            best["alpha"],
            best["learning_rate_init"],
            best["sample_weight_mode"],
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

        final_weight_mode = str(
            best[
                "sample_weight_mode"
            ]
        )

        final_sample_weight = (
            fit_sample_weight(
                y_final_fit,
                final_weight_mode,
            )
        )

        for seed in FINAL_SEEDS:
            logger.info(
                "%s | final seed=%s",
                protocol,
                seed,
            )

            final_model = build_model(
                hidden_layer_sizes=selected_architecture,
                alpha=float(
                    best["alpha"]
                ),
                learning_rate_init=float(
                    best[
                        "learning_rate_init"
                    ]
                ),
                seed=seed,
            )

            fit_start = time.perf_counter()

            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore",
                    ConvergenceWarning,
                )

                final_model.fit(
                    X_final_fit,
                    y_final_fit,
                    sample_weight=final_sample_weight,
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

            complexity = model_complexity(
                final_model
            )

            seed_rows.append({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "seed": seed,
                "architecture": architecture_string(
                    selected_architecture
                ),
                "alpha": float(
                    best["alpha"]
                ),
                "learning_rate_init": float(
                    best[
                        "learning_rate_init"
                    ]
                ),
                "sample_weight_mode": final_weight_mode,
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
                "architecture": architecture_string(
                    selected_architecture
                ),
                **complexity,
            })

            validation_scores = getattr(
                final_model,
                "validation_scores_",
                None,
            )

            convergence_rows.append({
                "dataset": DATASET_NAME,
                "model": MODEL_NAME,
                "protocol": protocol,
                "seed": seed,
                "n_iter": int(
                    final_model.n_iter_
                ),
                "final_loss": float(
                    final_model.loss_
                ),
                "best_validation_score_internal": (
                    float(
                        final_model.best_validation_score_
                    )
                    if getattr(
                        final_model,
                        "best_validation_score_",
                        None,
                    ) is not None
                    else np.nan
                ),
                "validation_curve_length": (
                    len(validation_scores)
                    if validation_scores
                    is not None
                    else 0
                ),
                "converged_before_max_iter": bool(
                    final_model.n_iter_
                    < MAX_ITER
                ),
            })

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
                    / f"MLP_{protocol}_seed0.joblib"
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
                "FPR=%.6f FNR=%.6f iter=%s",
                protocol,
                seed,
                metrics["mcc"],
                metrics["f1"],
                metrics["fpr"],
                metrics["fnr"],
                complexity["n_iter"],
            )

    # ================================================================
    # CONSOLIDATION
    # ================================================================
    search_df = pd.DataFrame(search_rows)
    selected_df = pd.DataFrame(selected_rows)
    seed_df = pd.DataFrame(seed_rows)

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

    convergence_df = pd.DataFrame(
        convergence_rows
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    output_csvs = {
        "validation_search_results.csv": search_df,
        "selected_hyperparameters.csv": selected_df,
        "seed_results.csv": seed_df,
        "aggregate_results.csv": aggregate_df,
        "complexity_metrics.csv": complexity_df,
        "complexity_summary.csv": complexity_summary_df,
        "convergence_metrics.csv": convergence_df,
    }

    for filename, dataframe in output_csvs.items():
        dataframe.to_csv(
            results_dir / filename,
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
        "hidden_layer_sizes": [
            list(x)
            for x in HIDDEN_LAYER_SIZES
        ],
        "alphas": ALPHAS,
        "learning_rates": LEARNING_RATES,
        "sample_weight_modes": SAMPLE_WEIGHT_MODES,
        "solver": SOLVER,
        "activation": ACTIVATION,
        "batch_size": BATCH_SIZE,
        "max_iter": MAX_ITER,
        "early_stopping": EARLY_STOPPING,
        "validation_fraction": VALIDATION_FRACTION,
        "n_iter_no_change": N_ITER_NO_CHANGE,
        "tol": TOL,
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
        f"OpenIDSBench - {DATASET_NAME} - MLP Summary",
        "=" * 72,
        f"UTC timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"HPO seed: {HPO_SEED}",
        f"Final seeds: {FINAL_SEEDS}",
        f"Early stopping: {EARLY_STOPPING}",
        f"Internal validation fraction: {VALIDATION_FRACTION}",
        "",
        "SELECTION RULE",
        "Maximum external-validation MCC; ties resolved by lower FNR, fewer parameters, then higher alpha.",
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
            f"  architecture={selected['architecture']}",
            f"  alpha={selected['alpha']}",
            f"  learning_rate_init={selected['learning_rate_init']}",
            f"  sample_weight_mode={selected['sample_weight_mode']}",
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
        "External TEST is not used for HPO or early stopping.",
        "Operational benchmarking is deferred to the isolated-process benchmark stage.",
    ])

    summary_path = (
        results_dir
        / "mlp_summary.txt"
    )

    summary_path.write_text(
        "\n".join(
            summary_lines
        ) + "\n",
        encoding="utf-8",
    )

    hash_lines.append(
        f"{sha256_file(summary_path)}  mlp_summary.txt"
    )

    hash_path = (
        results_dir
        / "mlp_hashes.sha256"
    )

    hash_path.write_text(
        "\n".join(
            hash_lines
        ) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "MLP experiment completed successfully."
    )

    logger.info(
        "Total experiment wall time: %.3f s",
        total_experiment_wall_time_s,
    )

    print()
    print("MLP - selected hyperparameters")
    print("------------------------------")

    print(
        selected_df[
            [
                "protocol",
                "architecture",
                "alpha",
                "learning_rate_init",
                "sample_weight_mode",
                "validation_mcc",
                "validation_n_iter",
                "validation_trainable_parameters",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("MLP - final 5-seed aggregate results")
    print("------------------------------------")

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
    print("MLP - complexity summary")
    print("------------------------")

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
