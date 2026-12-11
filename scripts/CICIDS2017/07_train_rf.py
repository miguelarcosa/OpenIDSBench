#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 07: Random Forest predictive benchmark.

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

Input
-----
Step 04 UNSCALED median-imputed float32 matrices.

Random Forest configuration
---------------------------
n_estimators = 300
HPO seed = 0

Grid (24 configurations):
    max_depth        = {20, 40, None}
    max_features     = {"sqrt", 0.5}
    min_samples_leaf = {1, 5}
    class_weight     = {None, "balanced_subsample"}

Primary HPO metric: MCC.

Final predictive evaluation
----------------------------
Freeze the selected hyperparameters, then refit/evaluate five seeds:
    [0, 42, 1337, 2026, 9999]

Report mean, sample std, and t-based 95% CI across seeds.

Operational note
----------------
Predictive training uses n_jobs=-1. Final operational benchmarking will be
performed later in isolated processes with controlled n_jobs=1.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import t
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
from sklearn.model_selection import StratifiedShuffleSplit


DATASET = "CICIDS2017"
PROTOCOLS = [
    "P1_random",
    "P2_cross_day",
    "P3_clean_cross_day",
]

N_ESTIMATORS = 300
MAX_DEPTHS = [20, 40, None]
MAX_FEATURES = ["sqrt", 0.5]
MIN_SAMPLES_LEAF = [1, 5]
CLASS_WEIGHTS = [None, "balanced_subsample"]

HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]
N_JOBS = -1


def root_dir():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    return Path.cwd().resolve()


def setup_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("openidsbench.cicids2017.rf")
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


def load_protocol(pre_root, protocol):
    p = pre_root / protocol
    return {
        "X_train": np.load(p / "unscaled" / "X_train.npy", mmap_mode="r"),
        "y_train": np.load(p / "y_train.npy", mmap_mode="r"),
        "X_validation": np.load(p / "unscaled" / "X_validation.npy", mmap_mode="r"),
        "y_validation": np.load(p / "y_validation.npy", mmap_mode="r"),
        "X_test": np.load(p / "unscaled" / "X_test.npy", mmap_mode="r"),
        "y_test": np.load(p / "y_test.npy", mmap_mode="r"),
    }


def internal_selection_indices(y):
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=0.85,
        random_state=HPO_SEED,
    )
    fit_idx, sel_idx = next(
        splitter.split(np.zeros(len(y)), y)
    )
    return fit_idx, sel_idx


def metrics(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
        "fnr": fn / (fn + tp) if (fn + tp) else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_model(seed, max_depth, max_features, min_samples_leaf, class_weight):
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        bootstrap=True,
        random_state=seed,
        n_jobs=N_JOBS,
    )


def evaluate(model, X, y):
    t0 = time.perf_counter()
    score = model.predict_proba(X)[:, 1]
    pred = model.predict(X).astype(np.int8)
    elapsed = time.perf_counter() - t0
    return metrics(y, pred, score), pred, score, elapsed


def aggregate_seed_metrics(seed_df):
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
    rows = []
    n = len(seed_df)
    dfree = n - 1
    tcrit = t.ppf(0.975, dfree) if n > 1 else np.nan
    for metric in metric_cols:
        values = seed_df[metric].astype(float).to_numpy()
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if n > 1 else 0.0
        sem = std / math.sqrt(n) if n > 1 else 0.0
        half = tcrit * sem if n > 1 else 0.0
        rows.append({
            "metric": metric,
            "n_seeds": n,
            "mean": mean,
            "std": std,
            "ci95_low": mean - half,
            "ci95_high": mean + half,
        })
    return pd.DataFrame(rows)


def aggregate_complexity(seed_df):
    rows = []
    for metric in [
        "total_nodes",
        "total_leaves",
        "mean_tree_depth",
        "max_tree_depth",
        "model_size_mb",
        "fit_time_s",
        "test_inference_time_s",
    ]:
        values = seed_df[metric].astype(float).to_numpy()
        rows.append({
            "metric": metric,
            "n_seeds": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        })
    return pd.DataFrame(rows)


def main():
    root = root_dir()
    pre_root = root / "datasets" / DATASET / "preprocessed"
    res_root = root / "datasets" / DATASET / "results" / "RF"
    model_root = root / "datasets" / DATASET / "artifacts" / "models" / "RF"
    log = setup_logger(root / "logs" / DATASET / "07_train_rf.log")

    res_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    protocol_summary_rows = []
    gap_rows = []
    total_configs = (
        len(MAX_DEPTHS)
        * len(MAX_FEATURES)
        * len(MIN_SAMPLES_LEAF)
        * len(CLASS_WEIGHTS)
    )

    for protocol in PROTOCOLS:
        a = load_protocol(pre_root, protocol)
        Xtr, ytr = a["X_train"], a["y_train"]
        Xood, yood = a["X_validation"], a["y_validation"]
        Xte, yte = a["X_test"], a["y_test"]

        protocol_res = res_root / protocol
        protocol_model = model_root / protocol
        protocol_res.mkdir(parents=True, exist_ok=True)
        protocol_model.mkdir(parents=True, exist_ok=True)

        if protocol == "P1_random":
            Xfit, yfit = Xtr, ytr
            Xsel, ysel = Xood, yood
            selection_source = "frozen_validation"
        else:
            fit_idx, sel_idx = internal_selection_indices(np.asarray(ytr))
            Xfit, yfit = Xtr[fit_idx], ytr[fit_idx]
            Xsel, ysel = Xtr[sel_idx], ytr[sel_idx]
            selection_source = "internal_stratified_15pct_of_mon_wed"

        log.info(
            "%s | selection=%s | fit=%s | selection_shape=%s",
            protocol,
            selection_source,
            Xfit.shape,
            Xsel.shape,
        )

        # HPO with seed 0 only.
        hpo_rows = []
        config_id = 0

        for max_depth in MAX_DEPTHS:
            for max_features in MAX_FEATURES:
                for min_leaf in MIN_SAMPLES_LEAF:
                    for class_weight in CLASS_WEIGHTS:
                        config_id += 1
                        model = make_model(
                            seed=HPO_SEED,
                            max_depth=max_depth,
                            max_features=max_features,
                            min_samples_leaf=min_leaf,
                            class_weight=class_weight,
                        )
                        t0 = time.perf_counter()
                        model.fit(Xfit, yfit)
                        fit_s = time.perf_counter() - t0

                        selection_metrics, _, _, _ = evaluate(model, Xsel, ysel)
                        total_nodes = int(sum(est.tree_.node_count for est in model.estimators_))
                        total_leaves = int(sum(est.get_n_leaves() for est in model.estimators_))

                        hpo_rows.append({
                            "config_id": config_id,
                            "seed": HPO_SEED,
                            "n_estimators": N_ESTIMATORS,
                            "max_depth": "None" if max_depth is None else int(max_depth),
                            "max_features": str(max_features),
                            "min_samples_leaf": min_leaf,
                            "class_weight": "None" if class_weight is None else class_weight,
                            "selection_source": selection_source,
                            "selection_rows": len(ysel),
                            "fit_time_s": fit_s,
                            "total_nodes": total_nodes,
                            "total_leaves": total_leaves,
                            **{f"selection_{k}": v for k, v in selection_metrics.items()},
                        })

                        log.info(
                            "%s | HPO %02d/%02d | depth=%s features=%s leaf=%d cw=%s | MCC=%.6f",
                            protocol,
                            config_id,
                            total_configs,
                            max_depth,
                            max_features,
                            min_leaf,
                            class_weight,
                            selection_metrics["mcc"],
                        )
                        del model

        hpo_df = pd.DataFrame(hpo_rows)
        ranked = hpo_df.copy()
        ranked["_depth_order"] = ranked["max_depth"].map({
            "20": 20, "40": 40, "None": 10**9, 20: 20, 40: 40
        })
        ranked["_mf_order"] = ranked["max_features"].map({"sqrt": 0, "0.5": 1})
        ranked["_cw_order"] = ranked["class_weight"].map({
            "None": 0,
            "balanced_subsample": 1,
        })
        ranked = ranked.sort_values(
            [
                "selection_mcc",
                "selection_pr_auc",
                "selection_fnr",
                "total_nodes",
                "_depth_order",
                "min_samples_leaf",
                "_mf_order",
                "_cw_order",
            ],
            ascending=[False, False, True, True, True, True, True, True],
        )

        best = ranked.iloc[0]
        best_depth = None if str(best["max_depth"]) == "None" else int(best["max_depth"])
        best_features = "sqrt" if str(best["max_features"]) == "sqrt" else float(best["max_features"])
        best_leaf = int(best["min_samples_leaf"])
        best_cw = None if best["class_weight"] == "None" else str(best["class_weight"])
        selection_metrics = {
            k.replace("selection_", "", 1): best[k]
            for k in best.index
            if k.startswith("selection_")
        }

        hpo_df.to_csv(protocol_res / "hpo_results.csv", index=False)
        pd.DataFrame([selection_metrics]).to_csv(
            protocol_res / "selection_validation_metrics.csv",
            index=False,
        )

        selected = {
            "dataset": DATASET,
            "model": "RandomForestClassifier",
            "protocol": protocol,
            "n_estimators": N_ESTIMATORS,
            "criterion": "gini",
            "max_depth": best_depth,
            "max_features": best_features,
            "min_samples_leaf": best_leaf,
            "class_weight": best_cw,
            "bootstrap": True,
            "hpo_seed": HPO_SEED,
            "final_seeds": FINAL_SEEDS,
            "selection_metric": "MCC",
            "selection_source": selection_source,
            "n_jobs_predictive": N_JOBS,
        }
        (protocol_res / "selected_hyperparameters.json").write_text(
            json.dumps(selected, indent=2) + "\n",
            encoding="utf-8",
        )

        log.info(
            "%s | selected depth=%s features=%s leaf=%d cw=%s | selection MCC=%.6f",
            protocol,
            best_depth,
            best_features,
            best_leaf,
            best_cw,
            selection_metrics["mcc"],
        )

        # Final five-seed evaluation.
        if protocol == "P1_random":
            Xrefit = np.concatenate(
                [np.asarray(Xtr, dtype=np.float32), np.asarray(Xood, dtype=np.float32)],
                axis=0,
            )
            yrefit = np.concatenate(
                [np.asarray(ytr, dtype=np.int8), np.asarray(yood, dtype=np.int8)],
                axis=0,
            )
            refit_source = "train_plus_frozen_validation"
        else:
            Xrefit, yrefit = Xtr, ytr
            refit_source = "all_mon_wed_train"

        seed_rows = []
        ood_rows = []

        for seed in FINAL_SEEDS:
            log.info("%s | final seed=%d", protocol, seed)
            model = make_model(
                seed=seed,
                max_depth=best_depth,
                max_features=best_features,
                min_samples_leaf=best_leaf,
                class_weight=best_cw,
            )

            t0 = time.perf_counter()
            model.fit(Xrefit, yrefit)
            fit_s = time.perf_counter() - t0

            ood_metrics, _, _, ood_time = evaluate(model, Xood, yood)
            test_metrics, test_pred, test_score, test_time = evaluate(model, Xte, yte)

            model_path = protocol_model / f"model_seed{seed}.joblib"
            joblib.dump(model, model_path, compress=3)

            total_nodes = int(sum(est.tree_.node_count for est in model.estimators_))
            total_leaves = int(sum(est.get_n_leaves() for est in model.estimators_))
            depths = np.asarray([est.get_depth() for est in model.estimators_], dtype=float)

            seed_rows.append({
                "seed": seed,
                **test_metrics,
                "fit_time_s": fit_s,
                "test_inference_time_s": test_time,
                "test_throughput_rows_s": len(yte) / test_time,
                "total_nodes": total_nodes,
                "total_leaves": total_leaves,
                "mean_tree_depth": float(np.mean(depths)),
                "max_tree_depth": int(np.max(depths)),
                "model_size_mb": model_path.stat().st_size / (1024.0 ** 2),
            })

            ood_rows.append({
                "seed": seed,
                **ood_metrics,
                "ood_inference_time_s": ood_time,
            })

            if seed == HPO_SEED:
                np.savez_compressed(
                    protocol_res / "test_predictions_seed0.npz",
                    y_true=np.asarray(yte, dtype=np.int8),
                    y_pred=test_pred,
                    y_score=np.asarray(test_score, dtype=np.float32),
                )
                pd.DataFrame([{
                    "dataset": DATASET,
                    "model": "RF",
                    "protocol": protocol,
                    "seed": seed,
                    **test_metrics,
                }]).to_csv(
                    protocol_res / "test_metrics_seed0.csv",
                    index=False,
                )

            del model, test_pred, test_score

        seed_df = pd.DataFrame(seed_rows)
        ood_df = pd.DataFrame(ood_rows)
        seed_df.to_csv(protocol_res / "test_metrics_by_seed.csv", index=False)
        ood_df.to_csv(protocol_res / "ood_validation_metrics_by_seed.csv", index=False)

        aggregate_df = aggregate_seed_metrics(seed_df)
        aggregate_df.to_csv(protocol_res / "test_metrics_aggregate.csv", index=False)

        complexity_df = aggregate_complexity(seed_df)
        complexity_df.to_csv(protocol_res / "complexity_aggregate.csv", index=False)

        ood_mcc_mean = float(ood_df["mcc"].mean())
        ood_mcc_std = float(ood_df["mcc"].std(ddof=1))
        agg_lookup = {row["metric"]: row for _, row in aggregate_df.iterrows()}
        mcc_row = agg_lookup["mcc"]

        protocol_summary_rows.append({
            "protocol": protocol,
            "selection_source": selection_source,
            "n_estimators": N_ESTIMATORS,
            "max_depth": "None" if best_depth is None else best_depth,
            "max_features": best_features,
            "min_samples_leaf": best_leaf,
            "class_weight": "None" if best_cw is None else best_cw,
            "selection_mcc_seed0": float(selection_metrics["mcc"]),
            "ood_validation_mcc_mean": ood_mcc_mean,
            "ood_validation_mcc_std": ood_mcc_std,
            "test_mcc_mean": float(mcc_row["mean"]),
            "test_mcc_std": float(mcc_row["std"]),
            "test_mcc_ci95_low": float(mcc_row["ci95_low"]),
            "test_mcc_ci95_high": float(mcc_row["ci95_high"]),
            "test_f1_mean": float(agg_lookup["f1"]["mean"]),
            "test_precision_mean": float(agg_lookup["precision"]["mean"]),
            "test_recall_mean": float(agg_lookup["recall"]["mean"]),
            "test_roc_auc_mean": float(agg_lookup["roc_auc"]["mean"]),
            "test_pr_auc_mean": float(agg_lookup["pr_auc"]["mean"]),
            "test_fpr_mean": float(agg_lookup["fpr"]["mean"]),
            "test_fnr_mean": float(agg_lookup["fnr"]["mean"]),
            "total_nodes_mean": float(seed_df["total_nodes"].mean()),
            "total_leaves_mean": float(seed_df["total_leaves"].mean()),
            "mean_tree_depth_mean": float(seed_df["mean_tree_depth"].mean()),
            "final_refit_source": refit_source,
        })

        gap_rows.append({
            "protocol": protocol,
            "selection_mcc_seed0": float(selection_metrics["mcc"]),
            "ood_validation_mcc_mean": ood_mcc_mean,
            "test_mcc_mean": float(mcc_row["mean"]),
            "selection_minus_test_mcc": float(selection_metrics["mcc"] - mcc_row["mean"]),
            "ood_validation_minus_test_mcc": float(ood_mcc_mean - mcc_row["mean"]),
        })

        log.info(
            "%s | FINAL mean TEST MCC=%.6f std=%.6f CI95=[%.6f, %.6f] | OOD mean MCC=%.6f",
            protocol,
            mcc_row["mean"],
            mcc_row["std"],
            mcc_row["ci95_low"],
            mcc_row["ci95_high"],
            ood_mcc_mean,
        )

        if protocol == "P1_random":
            del Xrefit, yrefit
        else:
            del Xfit, yfit, Xsel, ysel

    summary_df = pd.DataFrame(protocol_summary_rows)
    gap_df = pd.DataFrame(gap_rows)

    summary_df.to_csv(res_root / "rf_protocol_summary.csv", index=False)
    gap_df.to_csv(res_root / "rf_generalization_gap.csv", index=False)

    lines = [
        f"OpenIDSBench - {DATASET} - Step 07 Random Forest",
        "=" * 78,
        f"n_estimators={N_ESTIMATORS}",
        f"HPO seed={HPO_SEED}",
        f"Final seeds={FINAL_SEEDS}",
        "P1: HPO on frozen random validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of Monday-Wednesday; refit on all Monday-Wednesday.",
        "Thursday: OOD diagnostic only for P2/P3. Friday: final test.",
        "",
    ]

    for _, r in summary_df.iterrows():
        lines.append(
            f"{r['protocol']}: depth={r['max_depth']}, features={r['max_features']}, "
            f"leaf={r['min_samples_leaf']}, cw={r['class_weight']}, "
            f"selection_MCC(seed0)={r['selection_mcc_seed0']:.6f}, "
            f"OOD_MCC(mean)={r['ood_validation_mcc_mean']:.6f}, "
            f"test_MCC(mean)={r['test_mcc_mean']:.6f}, "
            f"CI95=[{r['test_mcc_ci95_low']:.6f}, {r['test_mcc_ci95_high']:.6f}], "
            f"Recall={r['test_recall_mean']:.6f}, FPR={r['test_fpr_mean']:.6f}, "
            f"FNR={r['test_fnr_mean']:.6f}"
        )

    (res_root / "rf_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("CICIDS2017 - RF protocol summary")
    print("--------------------------------")
    print(summary_df.to_string(index=False))
    print()
    print("CICIDS2017 - RF generalization gap")
    print("----------------------------------")
    print(gap_df.to_string(index=False))


if __name__ == "__main__":
    main()
