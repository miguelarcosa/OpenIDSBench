
#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 09: MLP predictive benchmark.

This reuses the UNSW-NB15 MLP configuration without changing the search space.

Input
-----
Step 04 SCALED median-imputed float32 matrices.

Selection policy
----------------
P1_random:
    HPO on frozen validation.
    Final refit on train + validation.
    Test on frozen test.

P2_cross_day / P3_clean_cross_day:
    HPO on an internal stratified 85/15 split of Monday-Wednesday (seed=0).
    Final refit on ALL Monday-Wednesday.
    Thursday is OOD diagnostic only.
    Friday is untouched final test.

MLP fixed configuration
-----------------------
activation="relu"
solver="adam"
batch_size=512
early_stopping=True
validation_fraction=0.10
n_iter_no_change=10
max_iter=200
threshold=0.5

HPO grid: 24 configurations
---------------------------
hidden_layer_sizes = {(128,), (128,64), (256,128)}
alpha              = {1e-4, 1e-3}
learning_rate_init = {1e-3, 5e-4}
sample_weight_mode = {"none", "balanced"}

HPO seed: 0
Primary HPO metric: MCC

Final predictive evaluation
----------------------------
Freeze selected hyperparameters and refit/evaluate:
    seeds = [0, 42, 1337, 2026, 9999]

Report mean, sample std and t-based 95% CI across seeds.

Operational note
----------------
These are predictive experiments. Final operational benchmarking is performed
later in isolated processes.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import t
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
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight


DATASET = "CICIDS2017"

PROTOCOLS = [
    "P1_random",
    "P2_cross_day",
    "P3_clean_cross_day",
]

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

BATCH_SIZE = 512
MAX_ITER = 200
VALIDATION_FRACTION = 0.10
N_ITER_NO_CHANGE = 10
TOL = 1e-4

HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]


def root_dir():
    candidate = Path(__file__).resolve().parents[2]

    if (candidate / "datasets").exists():
        return candidate

    return Path.cwd().resolve()


def setup_logger(path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = logging.getLogger(
        "openidsbench.cicids2017.mlp"
    )

    logger.setLevel(
        logging.INFO
    )

    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(
        path,
        mode="w",
        encoding="utf-8",
    )

    sh = logging.StreamHandler(
        sys.stdout
    )

    fh.setFormatter(fmt)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)

    return logger


def load_protocol(
    pre_root,
    protocol,
):
    p = pre_root / protocol

    return {
        "X_train": np.load(
            p / "scaled" / "X_train.npy",
            mmap_mode="r",
        ),
        "y_train": np.load(
            p / "y_train.npy",
            mmap_mode="r",
        ),
        "X_validation": np.load(
            p / "scaled" / "X_validation.npy",
            mmap_mode="r",
        ),
        "y_validation": np.load(
            p / "y_validation.npy",
            mmap_mode="r",
        ),
        "X_test": np.load(
            p / "scaled" / "X_test.npy",
            mmap_mode="r",
        ),
        "y_test": np.load(
            p / "y_test.npy",
            mmap_mode="r",
        ),
    }


def internal_selection_indices(y):
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=0.85,
        random_state=HPO_SEED,
    )

    return next(
        splitter.split(
            np.zeros(len(y)),
            y,
        )
    )


def metrics(
    y_true,
    y_pred,
    y_score,
):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "mcc": matthews_corrcoef(
            y_true,
            y_pred,
        ),
        "roc_auc": roc_auc_score(
            y_true,
            y_score,
        ),
        "pr_auc": average_precision_score(
            y_true,
            y_score,
        ),
        "fpr": (
            fp / (fp + tn)
            if (fp + tn)
            else np.nan
        ),
        "fnr": (
            fn / (fn + tp)
            if (fn + tp)
            else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_model(
    seed,
    hidden_layer_sizes,
    alpha,
    learning_rate_init,
):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=BATCH_SIZE,
        learning_rate="constant",
        learning_rate_init=learning_rate_init,
        max_iter=MAX_ITER,
        shuffle=True,
        random_state=seed,
        tol=TOL,
        early_stopping=True,
        validation_fraction=VALIDATION_FRACTION,
        n_iter_no_change=N_ITER_NO_CHANGE,
    )


def fit_model(
    model,
    X,
    y,
    sample_weight_mode,
):
    if sample_weight_mode == "balanced":
        sample_weight = compute_sample_weight(
            class_weight="balanced",
            y=np.asarray(y),
        ).astype(
            np.float32,
            copy=False,
        )
    else:
        sample_weight = None

    with warnings.catch_warnings(
        record=True
    ) as caught:
        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        t0 = time.perf_counter()

        model.fit(
            X,
            y,
            sample_weight=sample_weight,
        )

        fit_time = (
            time.perf_counter()
            - t0
        )

    convergence_warnings = [
        w
        for w in caught
        if issubclass(
            w.category,
            ConvergenceWarning,
        )
    ]

    warning_text = " | ".join(
        str(w.message)
        for w in convergence_warnings
    )

    return (
        fit_time,
        len(convergence_warnings) == 0,
        warning_text,
    )


def evaluate(
    model,
    X,
    y,
):
    t0 = time.perf_counter()

    score = model.predict_proba(
        X
    )[:, 1]

    pred = (
        score >= 0.5
    ).astype(
        np.int8
    )

    elapsed = (
        time.perf_counter()
        - t0
    )

    return (
        metrics(
            y,
            pred,
            score,
        ),
        pred,
        score,
        elapsed,
    )


def parameter_count(model):
    weights = sum(
        int(np.prod(w.shape))
        for w in model.coefs_
    )

    biases = sum(
        int(np.prod(b.shape))
        for b in model.intercepts_
    )

    return {
        "weight_parameters": weights,
        "bias_parameters": biases,
        "total_parameters": weights + biases,
        "n_layers": int(model.n_layers_),
    }


def aggregate_seed_metrics(
    seed_df,
):
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "roc_auc",
        "pr_auc",
        "fpr",
        "fnr",
    ]

    n = len(seed_df)

    tcrit = t.ppf(
        0.975,
        n - 1,
    )

    rows = []

    for metric in metric_cols:
        values = (
            seed_df[metric]
            .astype(float)
            .to_numpy()
        )

        mean = float(
            np.mean(values)
        )

        std = float(
            np.std(
                values,
                ddof=1,
            )
        )

        half = (
            tcrit
            * std
            / math.sqrt(n)
        )

        rows.append({
            "metric": metric,
            "n_seeds": n,
            "mean": mean,
            "std": std,
            "ci95_low": mean - half,
            "ci95_high": mean + half,
        })

    return pd.DataFrame(
        rows
    )


def aggregate_complexity(
    seed_df,
):
    rows = []

    for metric in [
        "total_parameters",
        "n_iter",
        "loss",
        "best_validation_score",
        "model_size_mb",
        "fit_time_s",
        "test_inference_time_s",
    ]:
        values = (
            seed_df[metric]
            .astype(float)
            .to_numpy()
        )

        rows.append({
            "metric": metric,
            "n_seeds": len(values),
            "mean": float(
                np.mean(values)
            ),
            "std": float(
                np.std(
                    values,
                    ddof=1,
                )
            ),
            "min": float(
                np.min(values)
            ),
            "max": float(
                np.max(values)
            ),
        })

    return pd.DataFrame(
        rows
    )


def architecture_name(
    hidden_layer_sizes,
):
    return "-".join(
        str(v)
        for v in hidden_layer_sizes
    )


def main():
    root = root_dir()

    pre_root = (
        root
        / "datasets"
        / DATASET
        / "preprocessed"
    )

    res_root = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "MLP"
    )

    model_root = (
        root
        / "datasets"
        / DATASET
        / "artifacts"
        / "models"
        / "MLP"
    )

    log = setup_logger(
        root
        / "logs"
        / DATASET
        / "09_train_mlp.log"
    )

    res_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol_summary_rows = []
    gap_rows = []

    total_configs = (
        len(HIDDEN_LAYER_SIZES)
        * len(ALPHAS)
        * len(LEARNING_RATES)
        * len(SAMPLE_WEIGHT_MODES)
    )

    for protocol in PROTOCOLS:
        a = load_protocol(
            pre_root,
            protocol,
        )

        Xtr = a["X_train"]
        ytr = a["y_train"]

        Xood = a["X_validation"]
        yood = a["y_validation"]

        Xte = a["X_test"]
        yte = a["y_test"]

        protocol_res = (
            res_root
            / protocol
        )

        protocol_model = (
            model_root
            / protocol
        )

        protocol_res.mkdir(
            parents=True,
            exist_ok=True,
        )

        protocol_model.mkdir(
            parents=True,
            exist_ok=True,
        )

        if protocol == "P1_random":
            Xfit = Xtr
            yfit = ytr

            Xsel = Xood
            ysel = yood

            selection_source = (
                "frozen_validation"
            )

        else:
            fit_idx, sel_idx = internal_selection_indices(
                np.asarray(
                    ytr
                )
            )

            Xfit = Xtr[
                fit_idx
            ]

            yfit = ytr[
                fit_idx
            ]

            Xsel = Xtr[
                sel_idx
            ]

            ysel = ytr[
                sel_idx
            ]

            selection_source = (
                "internal_stratified_15pct_of_mon_wed"
            )

        log.info(
            "%s | selection=%s | fit=%s | selection_shape=%s",
            protocol,
            selection_source,
            Xfit.shape,
            Xsel.shape,
        )

        # --------------------------------------------------------------
        # HPO, seed 0
        # --------------------------------------------------------------
        hpo_rows = []
        config_id = 0

        for hidden in HIDDEN_LAYER_SIZES:
            for alpha in ALPHAS:
                for lr in LEARNING_RATES:
                    for weight_mode in SAMPLE_WEIGHT_MODES:
                        config_id += 1

                        model = make_model(
                            seed=HPO_SEED,
                            hidden_layer_sizes=hidden,
                            alpha=alpha,
                            learning_rate_init=lr,
                        )

                        (
                            fit_time,
                            converged,
                            warning_text,
                        ) = fit_model(
                            model,
                            Xfit,
                            yfit,
                            sample_weight_mode=weight_mode,
                        )

                        (
                            selection_metrics,
                            _,
                            _,
                            selection_inference_time,
                        ) = evaluate(
                            model,
                            Xsel,
                            ysel,
                        )

                        complexity = parameter_count(
                            model
                        )

                        hpo_rows.append({
                            "config_id": config_id,
                            "seed": HPO_SEED,
                            "architecture": architecture_name(
                                hidden
                            ),
                            "hidden_layer_sizes": str(
                                hidden
                            ),
                            "alpha": alpha,
                            "learning_rate_init": lr,
                            "sample_weight_mode": weight_mode,
                            "batch_size": BATCH_SIZE,
                            "max_iter": MAX_ITER,
                            "early_stopping": True,
                            "validation_fraction_internal": VALIDATION_FRACTION,
                            "n_iter_no_change": N_ITER_NO_CHANGE,
                            "selection_source": selection_source,
                            "selection_rows": len(
                                ysel
                            ),
                            "fit_time_s": fit_time,
                            "selection_inference_time_s": selection_inference_time,
                            "converged_before_max_iter": converged,
                            "convergence_warning": warning_text,
                            "n_iter": int(
                                model.n_iter_
                            ),
                            "loss": float(
                                model.loss_
                            ),
                            "best_validation_score": float(
                                model.best_validation_score_
                            ),
                            **complexity,
                            **{
                                f"selection_{k}": v
                                for k, v in selection_metrics.items()
                            },
                        })

                        log.info(
                            "%s | HPO %02d/%02d | arch=%s alpha=%g lr=%g weight=%s | "
                            "MCC=%.6f n_iter=%d",
                            protocol,
                            config_id,
                            total_configs,
                            architecture_name(
                                hidden
                            ),
                            alpha,
                            lr,
                            weight_mode,
                            selection_metrics["mcc"],
                            model.n_iter_,
                        )

                        del model

        hpo_df = pd.DataFrame(
            hpo_rows
        )

        # Deterministic tie-breaking:
        # MCC -> PR-AUC -> lower FNR -> fewer parameters -> less regularization
        # complexity preferences, then no weighting.
        ranked = hpo_df.copy()

        ranked["_weight_order"] = (
            ranked[
                "sample_weight_mode"
            ].map({
                "none": 0,
                "balanced": 1,
            })
        )

        ranked = ranked.sort_values(
            [
                "selection_mcc",
                "selection_pr_auc",
                "selection_fnr",
                "total_parameters",
                "alpha",
                "learning_rate_init",
                "_weight_order",
            ],
            ascending=[
                False,
                False,
                True,
                True,
                True,
                False,
                True,
            ],
        )

        best = ranked.iloc[
            0
        ]

        best_arch = tuple(
            int(v)
            for v in str(
                best["architecture"]
            ).split("-")
        )

        best_alpha = float(
            best["alpha"]
        )

        best_lr = float(
            best["learning_rate_init"]
        )

        best_weight_mode = str(
            best["sample_weight_mode"]
        )

        selection_metrics = {
            k.replace(
                "selection_",
                "",
                1,
            ): best[k]
            for k in best.index
            if k.startswith(
                "selection_"
            )
        }

        hpo_df.to_csv(
            protocol_res
            / "hpo_results.csv",
            index=False,
        )

        pd.DataFrame([
            selection_metrics
        ]).to_csv(
            protocol_res
            / "selection_validation_metrics.csv",
            index=False,
        )

        selected = {
            "dataset": DATASET,
            "model": "MLPClassifier",
            "protocol": protocol,
            "hidden_layer_sizes": list(
                best_arch
            ),
            "activation": "relu",
            "solver": "adam",
            "alpha": best_alpha,
            "batch_size": BATCH_SIZE,
            "learning_rate": "constant",
            "learning_rate_init": best_lr,
            "sample_weight_mode": best_weight_mode,
            "early_stopping": True,
            "validation_fraction": VALIDATION_FRACTION,
            "n_iter_no_change": N_ITER_NO_CHANGE,
            "max_iter": MAX_ITER,
            "tol": TOL,
            "threshold": 0.5,
            "hpo_seed": HPO_SEED,
            "final_seeds": FINAL_SEEDS,
            "selection_metric": "MCC",
            "selection_source": selection_source,
        }

        (
            protocol_res
            / "selected_hyperparameters.json"
        ).write_text(
            json.dumps(
                selected,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        log.info(
            "%s | selected arch=%s alpha=%g lr=%g weight=%s | selection MCC=%.6f",
            protocol,
            architecture_name(
                best_arch
            ),
            best_alpha,
            best_lr,
            best_weight_mode,
            selection_metrics["mcc"],
        )

        # --------------------------------------------------------------
        # Final five-seed evaluation
        # --------------------------------------------------------------
        if protocol == "P1_random":
            Xrefit = np.concatenate(
                [
                    np.asarray(
                        Xtr,
                        dtype=np.float32,
                    ),
                    np.asarray(
                        Xood,
                        dtype=np.float32,
                    ),
                ],
                axis=0,
            )

            yrefit = np.concatenate(
                [
                    np.asarray(
                        ytr,
                        dtype=np.int8,
                    ),
                    np.asarray(
                        yood,
                        dtype=np.int8,
                    ),
                ],
                axis=0,
            )

            refit_source = (
                "train_plus_frozen_validation"
            )

        else:
            Xrefit = Xtr
            yrefit = ytr

            refit_source = (
                "all_mon_wed_train"
            )

        seed_rows = []
        ood_rows = []

        for seed in FINAL_SEEDS:
            log.info(
                "%s | final seed=%d",
                protocol,
                seed,
            )

            model = make_model(
                seed=seed,
                hidden_layer_sizes=best_arch,
                alpha=best_alpha,
                learning_rate_init=best_lr,
            )

            (
                fit_time,
                converged,
                warning_text,
            ) = fit_model(
                model,
                Xrefit,
                yrefit,
                sample_weight_mode=best_weight_mode,
            )

            (
                ood_metrics,
                _,
                _,
                ood_time,
            ) = evaluate(
                model,
                Xood,
                yood,
            )

            (
                test_metrics,
                test_pred,
                test_score,
                test_time,
            ) = evaluate(
                model,
                Xte,
                yte,
            )

            model_path = (
                protocol_model
                / f"model_seed{seed}.joblib"
            )

            joblib.dump(
                model,
                model_path,
                compress=3,
            )

            complexity = parameter_count(
                model
            )

            seed_rows.append({
                "seed": seed,
                **test_metrics,
                "fit_time_s": fit_time,
                "test_inference_time_s": test_time,
                "test_throughput_rows_s": (
                    len(yte)
                    / test_time
                ),
                "converged_before_max_iter": converged,
                "convergence_warning": warning_text,
                "n_iter": int(
                    model.n_iter_
                ),
                "loss": float(
                    model.loss_
                ),
                "best_validation_score": float(
                    model.best_validation_score_
                ),
                **complexity,
                "model_size_mb": (
                    model_path.stat().st_size
                    / (1024.0 ** 2)
                ),
            })

            ood_rows.append({
                "seed": seed,
                **ood_metrics,
                "ood_inference_time_s": ood_time,
            })

            if seed == HPO_SEED:
                np.savez_compressed(
                    protocol_res
                    / "test_predictions_seed0.npz",
                    y_true=np.asarray(
                        yte,
                        dtype=np.int8,
                    ),
                    y_pred=test_pred,
                    y_score=np.asarray(
                        test_score,
                        dtype=np.float32,
                    ),
                )

                pd.DataFrame([{
                    "dataset": DATASET,
                    "model": "MLP",
                    "protocol": protocol,
                    "seed": seed,
                    **test_metrics,
                }]).to_csv(
                    protocol_res
                    / "test_metrics_seed0.csv",
                    index=False,
                )

            del model
            del test_pred
            del test_score

        seed_df = pd.DataFrame(
            seed_rows
        )

        ood_df = pd.DataFrame(
            ood_rows
        )

        seed_df.to_csv(
            protocol_res
            / "test_metrics_by_seed.csv",
            index=False,
        )

        ood_df.to_csv(
            protocol_res
            / "ood_validation_metrics_by_seed.csv",
            index=False,
        )

        aggregate_df = aggregate_seed_metrics(
            seed_df
        )

        aggregate_df.to_csv(
            protocol_res
            / "test_metrics_aggregate.csv",
            index=False,
        )

        aggregate_complexity(
            seed_df
        ).to_csv(
            protocol_res
            / "complexity_aggregate.csv",
            index=False,
        )

        lookup = {
            row["metric"]: row
            for _, row in aggregate_df.iterrows()
        }

        mcc_row = lookup[
            "mcc"
        ]

        ood_mcc_mean = float(
            ood_df[
                "mcc"
            ].mean()
        )

        ood_mcc_std = float(
            ood_df[
                "mcc"
            ].std(
                ddof=1
            )
        )

        protocol_summary_rows.append({
            "protocol": protocol,
            "selection_source": selection_source,
            "architecture": architecture_name(
                best_arch
            ),
            "alpha": best_alpha,
            "learning_rate_init": best_lr,
            "sample_weight_mode": best_weight_mode,
            "batch_size": BATCH_SIZE,
            "selection_mcc_seed0": float(
                selection_metrics["mcc"]
            ),
            "ood_validation_mcc_mean": ood_mcc_mean,
            "ood_validation_mcc_std": ood_mcc_std,
            "test_mcc_mean": float(
                mcc_row["mean"]
            ),
            "test_mcc_std": float(
                mcc_row["std"]
            ),
            "test_mcc_ci95_low": float(
                mcc_row["ci95_low"]
            ),
            "test_mcc_ci95_high": float(
                mcc_row["ci95_high"]
            ),
            "test_f1_mean": float(
                lookup["f1"]["mean"]
            ),
            "test_precision_mean": float(
                lookup["precision"]["mean"]
            ),
            "test_recall_mean": float(
                lookup["recall"]["mean"]
            ),
            "test_roc_auc_mean": float(
                lookup["roc_auc"]["mean"]
            ),
            "test_pr_auc_mean": float(
                lookup["pr_auc"]["mean"]
            ),
            "test_fpr_mean": float(
                lookup["fpr"]["mean"]
            ),
            "test_fnr_mean": float(
                lookup["fnr"]["mean"]
            ),
            "total_parameters": float(
                seed_df[
                    "total_parameters"
                ].mean()
            ),
            "n_iter_mean": float(
                seed_df[
                    "n_iter"
                ].mean()
            ),
            "model_size_mb_mean": float(
                seed_df[
                    "model_size_mb"
                ].mean()
            ),
            "final_refit_source": refit_source,
        })

        gap_rows.append({
            "protocol": protocol,
            "selection_mcc_seed0": float(
                selection_metrics["mcc"]
            ),
            "ood_validation_mcc_mean": ood_mcc_mean,
            "test_mcc_mean": float(
                mcc_row["mean"]
            ),
            "selection_minus_test_mcc": float(
                selection_metrics["mcc"]
                - mcc_row["mean"]
            ),
            "ood_validation_minus_test_mcc": float(
                ood_mcc_mean
                - mcc_row["mean"]
            ),
        })

        log.info(
            "%s | FINAL mean TEST MCC=%.6f std=%.6f CI95=[%.6f, %.6f] | "
            "OOD mean MCC=%.6f",
            protocol,
            mcc_row["mean"],
            mcc_row["std"],
            mcc_row["ci95_low"],
            mcc_row["ci95_high"],
            ood_mcc_mean,
        )

        if protocol == "P1_random":
            del Xrefit
            del yrefit
        else:
            del Xfit
            del yfit
            del Xsel
            del ysel

    summary_df = pd.DataFrame(
        protocol_summary_rows
    )

    gap_df = pd.DataFrame(
        gap_rows
    )

    summary_df.to_csv(
        res_root
        / "mlp_protocol_summary.csv",
        index=False,
    )

    gap_df.to_csv(
        res_root
        / "mlp_generalization_gap.csv",
        index=False,
    )

    lines = [
        f"OpenIDSBench - {DATASET} - Step 09 MLP",
        "=" * 78,
        "Configuration reused from UNSW-NB15.",
        f"HPO seed={HPO_SEED}",
        f"Final seeds={FINAL_SEEDS}",
        f"batch_size={BATCH_SIZE}",
        f"max_iter={MAX_ITER}",
        f"early_stopping=True, validation_fraction={VALIDATION_FRACTION}",
        "P1: HPO on frozen random validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of Monday-Wednesday; refit on all Monday-Wednesday.",
        "Thursday: OOD diagnostic only for P2/P3. Friday: final test.",
        "",
    ]

    for _, r in summary_df.iterrows():
        lines.append(
            f"{r['protocol']}: "
            f"arch={r['architecture']}, "
            f"alpha={r['alpha']}, "
            f"lr={r['learning_rate_init']}, "
            f"weight={r['sample_weight_mode']}, "
            f"selection_MCC(seed0)={r['selection_mcc_seed0']:.6f}, "
            f"OOD_MCC(mean)={r['ood_validation_mcc_mean']:.6f}, "
            f"test_MCC(mean)={r['test_mcc_mean']:.6f}, "
            f"CI95=[{r['test_mcc_ci95_low']:.6f}, {r['test_mcc_ci95_high']:.6f}], "
            f"Recall={r['test_recall_mean']:.6f}, "
            f"FPR={r['test_fpr_mean']:.6f}, "
            f"FNR={r['test_fnr_mean']:.6f}"
        )

    (
        res_root
        / "mlp_summary.txt"
    ).write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    pd.DataFrame([{
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }]).to_csv(
        res_root
        / "software_versions.csv",
        index=False,
    )

    print()
    print(
        "CICIDS2017 - MLP protocol summary"
    )
    print(
        "---------------------------------"
    )
    print(
        summary_df.to_string(
            index=False
        )
    )

    print()
    print(
        "CICIDS2017 - MLP generalization gap"
    )
    print(
        "-----------------------------------"
    )
    print(
        gap_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
