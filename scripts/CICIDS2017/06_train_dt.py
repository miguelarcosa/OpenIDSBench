
#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 06: Decision Tree predictive benchmark.

Selection policy
----------------
P1_random:
    HPO on the frozen validation split.
    Final refit on train + validation.
    Test on frozen test split.

P2_cross_day / P3_clean_cross_day:
    HPO on an internal stratified 85/15 split of the frozen
    Monday-Wednesday training block (seed=0).
    Final refit on ALL Monday-Wednesday rows.
    Thursday is evaluated as OOD diagnostic only.
    Friday is the untouched final test set.

Input representation
--------------------
Uses Step 04 UNSCALED median-imputed float32 matrices.

Grid
----
criterion        = {gini, entropy}
max_depth        = {10, 20, None}
min_samples_leaf = {1, 5, 10}
class_weight     = {None, balanced}

36 configurations per protocol.
Primary HPO metric: MCC.
Threshold: native tree class prediction (equivalent 0.5 posterior threshold).

Decision Tree is deterministic; no multi-seed final repetition.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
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
from sklearn.tree import DecisionTreeClassifier


DATASET = "CICIDS2017"
PROTOCOLS = [
    "P1_random",
    "P2_cross_day",
    "P3_clean_cross_day",
]

CRITERIA = ["gini", "entropy"]
MAX_DEPTHS = [10, 20, None]
MIN_SAMPLES_LEAF = [1, 5, 10]
CLASS_WEIGHTS = [None, "balanced"]

SEED = 0


def root_dir():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    return Path.cwd().resolve()


def setup_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("openidsbench.cicids2017.dt")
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


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def load_protocol(pre_root, protocol):
    p = pre_root / protocol

    arrays = {
        "X_train": np.load(
            p / "unscaled" / "X_train.npy",
            mmap_mode="r",
        ),
        "y_train": np.load(
            p / "y_train.npy",
            mmap_mode="r",
        ),
        "X_validation": np.load(
            p / "unscaled" / "X_validation.npy",
            mmap_mode="r",
        ),
        "y_validation": np.load(
            p / "y_validation.npy",
            mmap_mode="r",
        ),
        "X_test": np.load(
            p / "unscaled" / "X_test.npy",
            mmap_mode="r",
        ),
        "y_test": np.load(
            p / "y_test.npy",
            mmap_mode="r",
        ),
    }

    return arrays


def internal_selection_indices(y):
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=0.85,
        random_state=SEED,
    )

    fit_idx, sel_idx = next(
        splitter.split(
            np.zeros(len(y)),
            y,
        )
    )

    return fit_idx, sel_idx


def metrics(y_true, y_pred, y_score):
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
    criterion,
    max_depth,
    min_samples_leaf,
    class_weight,
):
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=SEED,
    )


def evaluate(model, X, y):
    t0 = time.perf_counter()

    score = model.predict_proba(
        X
    )[:, 1]

    pred = model.predict(
        X
    ).astype(np.int8)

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
        / "DT"
    )

    model_root = (
        root
        / "datasets"
        / DATASET
        / "artifacts"
        / "models"
        / "DT"
    )

    log = setup_logger(
        root
        / "logs"
        / DATASET
        / "06_train_dt.log"
    )

    res_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol_rows = []
    gap_rows = []

    total_configs = (
        len(CRITERIA)
        * len(MAX_DEPTHS)
        * len(MIN_SAMPLES_LEAF)
        * len(CLASS_WEIGHTS)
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
            selection_source = "frozen_validation"
        else:
            fit_idx, sel_idx = internal_selection_indices(
                np.asarray(ytr)
            )

            Xfit = Xtr[fit_idx]
            yfit = ytr[fit_idx]

            Xsel = Xtr[sel_idx]
            ysel = ytr[sel_idx]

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

        hpo_rows = []
        config_id = 0

        for criterion in CRITERIA:
            for max_depth in MAX_DEPTHS:
                for min_leaf in MIN_SAMPLES_LEAF:
                    for class_weight in CLASS_WEIGHTS:
                        config_id += 1

                        model = make_model(
                            criterion=criterion,
                            max_depth=max_depth,
                            min_samples_leaf=min_leaf,
                            class_weight=class_weight,
                        )

                        t0 = time.perf_counter()

                        model.fit(
                            Xfit,
                            yfit,
                        )

                        fit_s = (
                            time.perf_counter()
                            - t0
                        )

                        selection_metrics, _, _, _ = evaluate(
                            model,
                            Xsel,
                            ysel,
                        )

                        hpo_rows.append({
                            "config_id": config_id,
                            "criterion": criterion,
                            "max_depth": (
                                "None"
                                if max_depth is None
                                else int(max_depth)
                            ),
                            "min_samples_leaf": min_leaf,
                            "class_weight": (
                                "None"
                                if class_weight is None
                                else class_weight
                            ),
                            "selection_source": selection_source,
                            "selection_rows": len(ysel),
                            "fit_time_s": fit_s,
                            "tree_depth": model.get_depth(),
                            "tree_leaves": model.get_n_leaves(),
                            "tree_nodes": model.tree_.node_count,
                            **{
                                f"selection_{k}": v
                                for k, v in selection_metrics.items()
                            },
                        })

                        log.info(
                            "%s | HPO %d/%d | criterion=%s depth=%s leaf=%d cw=%s | MCC=%.6f",
                            protocol,
                            config_id,
                            total_configs,
                            criterion,
                            max_depth,
                            min_leaf,
                            class_weight,
                            selection_metrics["mcc"],
                        )

                        del model

        hpo_df = pd.DataFrame(
            hpo_rows
        )

        ranked = hpo_df.copy()

        ranked["_depth_order"] = ranked[
            "max_depth"
        ].map({
            "10": 10,
            "20": 20,
            "None": 10**9,
            10: 10,
            20: 20,
        })

        ranked["_criterion_order"] = ranked[
            "criterion"
        ].map({
            "gini": 0,
            "entropy": 1,
        })

        ranked["_cw_order"] = ranked[
            "class_weight"
        ].map({
            "None": 0,
            "balanced": 1,
        })

        ranked = ranked.sort_values(
            [
                "selection_mcc",
                "selection_pr_auc",
                "selection_fnr",
                "tree_nodes",
                "_depth_order",
                "min_samples_leaf",
                "_criterion_order",
                "_cw_order",
            ],
            ascending=[
                False,
                False,
                True,
                True,
                True,
                True,
                True,
                True,
            ],
        )

        best = ranked.iloc[0]

        best_depth = (
            None
            if str(best["max_depth"]) == "None"
            else int(best["max_depth"])
        )

        best_cw = (
            None
            if best["class_weight"] == "None"
            else str(best["class_weight"])
        )

        best_criterion = str(
            best["criterion"]
        )

        best_leaf = int(
            best["min_samples_leaf"]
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
            "model": "DecisionTreeClassifier",
            "protocol": protocol,
            "criterion": best_criterion,
            "max_depth": best_depth,
            "min_samples_leaf": best_leaf,
            "class_weight": best_cw,
            "selection_metric": "MCC",
            "selection_source": selection_source,
            "selection_seed": SEED,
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

        # Final refit policy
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
            refit_source = "all_mon_wed_train"

        final_model = make_model(
            criterion=best_criterion,
            max_depth=best_depth,
            min_samples_leaf=best_leaf,
            class_weight=best_cw,
        )

        t0 = time.perf_counter()

        final_model.fit(
            Xrefit,
            yrefit,
        )

        final_fit_s = (
            time.perf_counter()
            - t0
        )

        ood_metrics, ood_pred, ood_score, ood_time = evaluate(
            final_model,
            Xood,
            yood,
        )

        test_metrics, test_pred, test_score, test_time = evaluate(
            final_model,
            Xte,
            yte,
        )

        pd.DataFrame([{
            "dataset": DATASET,
            "model": "DT",
            "protocol": protocol,
            "role": (
                "frozen_random_validation"
                if protocol == "P1_random"
                else "OOD_validation_Thursday"
            ),
            **ood_metrics,
        }]).to_csv(
            protocol_res
            / "ood_validation_metrics.csv",
            index=False,
        )

        pd.DataFrame([{
            "dataset": DATASET,
            "model": "DT",
            "protocol": protocol,
            "criterion": best_criterion,
            "max_depth": (
                "None"
                if best_depth is None
                else best_depth
            ),
            "min_samples_leaf": best_leaf,
            "class_weight": (
                "None"
                if best_cw is None
                else best_cw
            ),
            **test_metrics,
        }]).to_csv(
            protocol_res
            / "test_metrics.csv",
            index=False,
        )

        np.savez_compressed(
            protocol_res
            / "test_predictions.npz",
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

        cm = pd.DataFrame([
            {
                "actual": "Benign",
                "predicted_benign": test_metrics["tn"],
                "predicted_attack": test_metrics["fp"],
            },
            {
                "actual": "Attack",
                "predicted_benign": test_metrics["fn"],
                "predicted_attack": test_metrics["tp"],
            },
        ])

        cm.to_csv(
            protocol_res
            / "confusion_matrix_test.csv",
            index=False,
        )

        model_path = (
            protocol_model
            / "model.joblib"
        )

        joblib.dump(
            final_model,
            model_path,
            compress=3,
        )

        complexity = {
            "protocol": protocol,
            "tree_depth": final_model.get_depth(),
            "tree_leaves": final_model.get_n_leaves(),
            "tree_nodes": final_model.tree_.node_count,
        }

        pd.DataFrame([
            complexity
        ]).to_csv(
            protocol_res
            / "complexity.csv",
            index=False,
        )

        pd.DataFrame([{
            "dataset": DATASET,
            "model": "DT",
            "protocol": protocol,
            "selection_source": selection_source,
            "final_refit_source": refit_source,
            "final_fit_time_s": final_fit_s,
            "ood_inference_time_s": ood_time,
            "test_inference_time_s": test_time,
            "test_throughput_rows_s": (
                len(yte) / test_time
            ),
            "tree_depth": final_model.get_depth(),
            "tree_leaves": final_model.get_n_leaves(),
            "tree_nodes": final_model.tree_.node_count,
            "model_size_mb": (
                model_path.stat().st_size
                / (1024.0 ** 2)
            ),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        }]).to_csv(
            protocol_res
            / "predictive_trace.csv",
            index=False,
        )

        protocol_rows.append({
            "protocol": protocol,
            "selection_source": selection_source,
            "criterion": best_criterion,
            "max_depth": (
                "None"
                if best_depth is None
                else best_depth
            ),
            "min_samples_leaf": best_leaf,
            "class_weight": (
                "None"
                if best_cw is None
                else best_cw
            ),
            "selection_mcc": float(
                selection_metrics["mcc"]
            ),
            "ood_validation_mcc": float(
                ood_metrics["mcc"]
            ),
            "test_mcc": float(
                test_metrics["mcc"]
            ),
            "test_f1": float(
                test_metrics["f1"]
            ),
            "test_precision": float(
                test_metrics["precision"]
            ),
            "test_recall": float(
                test_metrics["recall"]
            ),
            "test_roc_auc": float(
                test_metrics["roc_auc"]
            ),
            "test_pr_auc": float(
                test_metrics["pr_auc"]
            ),
            "test_fpr": float(
                test_metrics["fpr"]
            ),
            "test_fnr": float(
                test_metrics["fnr"]
            ),
            "tree_depth": final_model.get_depth(),
            "tree_leaves": final_model.get_n_leaves(),
            "tree_nodes": final_model.tree_.node_count,
        })

        gap_rows.append({
            "protocol": protocol,
            "selection_mcc": float(
                selection_metrics["mcc"]
            ),
            "ood_validation_mcc": float(
                ood_metrics["mcc"]
            ),
            "test_mcc": float(
                test_metrics["mcc"]
            ),
            "selection_minus_test_mcc": float(
                selection_metrics["mcc"]
                - test_metrics["mcc"]
            ),
            "ood_validation_minus_test_mcc": float(
                ood_metrics["mcc"]
                - test_metrics["mcc"]
            ),
        })

        log.info(
            "%s | selected criterion=%s depth=%s leaf=%d cw=%s | "
            "selection MCC=%.6f | OOD-val MCC=%.6f | TEST MCC=%.6f",
            protocol,
            best_criterion,
            best_depth,
            best_leaf,
            best_cw,
            selection_metrics["mcc"],
            ood_metrics["mcc"],
            test_metrics["mcc"],
        )

        del final_model
        del test_pred
        del test_score
        del ood_pred
        del ood_score

        if protocol == "P1_random":
            del Xrefit
            del yrefit
        else:
            del Xfit
            del yfit
            del Xsel
            del ysel

    summary_df = pd.DataFrame(
        protocol_rows
    )

    gap_df = pd.DataFrame(
        gap_rows
    )

    summary_df.to_csv(
        res_root
        / "dt_protocol_summary.csv",
        index=False,
    )

    gap_df.to_csv(
        res_root
        / "dt_generalization_gap.csv",
        index=False,
    )

    lines = [
        f"OpenIDSBench - {DATASET} - Step 06 Decision Tree",
        "=" * 76,
        "P1: HPO on frozen random validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of Monday-Wednesday; refit on all Monday-Wednesday.",
        "Thursday: OOD diagnostic only for P2/P3. Friday: final test.",
        "",
    ]

    for _, r in summary_df.iterrows():
        lines.append(
            f"{r['protocol']}: "
            f"criterion={r['criterion']}, depth={r['max_depth']}, "
            f"leaf={r['min_samples_leaf']}, cw={r['class_weight']}, "
            f"selection_MCC={r['selection_mcc']:.6f}, "
            f"OOD_val_MCC={r['ood_validation_mcc']:.6f}, "
            f"test_MCC={r['test_mcc']:.6f}, "
            f"F1={r['test_f1']:.6f}, "
            f"Recall={r['test_recall']:.6f}, "
            f"FPR={r['test_fpr']:.6f}, "
            f"FNR={r['test_fnr']:.6f}, "
            f"nodes={int(r['tree_nodes'])}"
        )

    (
        res_root
        / "dt_summary.txt"
    ).write_text(
        "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )

    print()
    print("CICIDS2017 - DT protocol summary")
    print("--------------------------------")
    print(summary_df.to_string(index=False))

    print()
    print("CICIDS2017 - DT generalization gap")
    print("----------------------------------")
    print(gap_df.to_string(index=False))


if __name__ == "__main__":
    main()
