#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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

DATASET = "CSE-CIC-IDS2018"
MODEL = "DecisionTree"
SEED = 0
THRESHOLD = 0.5
DEFAULT_CHUNK_SIZE = 250_000

CRITERIA = ["gini", "entropy"]
MAX_DEPTHS = [10, 20, None]
MIN_SAMPLES_LEAF = [1, 5, 10]
CLASS_WEIGHTS = [None, "balanced"]

PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Could not locate OpenIDSBench root.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def setup_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cse_dt")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def load_xy(phase_dir: Path, split: str):
    X = np.load(phase_dir / f"X_{split}.npy", mmap_mode="r")
    y = np.load(phase_dir / f"y_{split}.npy", mmap_mode="r")

    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise RuntimeError(f"Invalid array shapes for {phase_dir}/{split}")

    vals = np.unique(y)
    if not np.array_equal(vals, np.array([0, 1], dtype=vals.dtype)):
        raise RuntimeError(f"Expected binary labels in {phase_dir}/{split}")

    if not np.isfinite(X[: min(len(X), 10000)]).all():
        raise RuntimeError(f"Non-finite values detected in {phase_dir}/{split}")

    return X, y


def build_model(criterion, max_depth, min_samples_leaf, class_weight):
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        class_weight=class_weight,
        random_state=SEED,
    )


def predict_scores_chunked(model, X, chunk_size: int):
    scores = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], chunk_size):
        end = min(start + chunk_size, X.shape[0])
        scores[start:end] = model.predict_proba(X[start:end])[:, 1]
    return scores


def compute_metrics(y_true, scores):
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= THRESHOLD).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    fpr = fp / (tn + fp) if (tn + fp) else np.nan
    fnr = fn / (fn + tp) if (fn + tp) else np.nan

    try:
        roc_auc = roc_auc_score(y_true, scores)
    except ValueError:
        roc_auc = np.nan

    try:
        ap = average_precision_score(y_true, scores)
    except ValueError:
        ap = np.nan

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "roc_auc": roc_auc,
        "pr_auc": ap,
        "average_precision": ap,
        "fpr": fpr,
        "fnr": fnr,
        "threshold": THRESHOLD,
    }


def cw_label(v):
    return "None" if v is None else str(v)


def depth_label(v):
    return "None" if v is None else str(v)


def selection_phase(protocol, pre_dir, logger, chunk_size):
    phase_dir = pre_dir / protocol / "selection"
    Xtr, ytr = load_xy(phase_dir, "train")
    Xv, yv = load_xy(phase_dir, "validation")

    logger.info(
        "%s | selection train=%s validation=%s",
        protocol, Xtr.shape, Xv.shape
    )

    rows = []
    best = None
    hpo_id = 0
    total = (
        len(CRITERIA)
        * len(MAX_DEPTHS)
        * len(MIN_SAMPLES_LEAF)
        * len(CLASS_WEIGHTS)
    )

    for criterion in CRITERIA:
        for max_depth in MAX_DEPTHS:
            for leaf in MIN_SAMPLES_LEAF:
                for cw in CLASS_WEIGHTS:
                    hpo_id += 1

                    logger.info(
                        "%s | HPO %d/%d | criterion=%s depth=%s leaf=%d cw=%s",
                        protocol, hpo_id, total, criterion,
                        depth_label(max_depth), leaf, cw_label(cw)
                    )

                    model = build_model(
                        criterion, max_depth, leaf, cw
                    )

                    t0 = time.perf_counter()
                    model.fit(Xtr, ytr)
                    fit_s = time.perf_counter() - t0

                    scores = predict_scores_chunked(
                        model, Xv, chunk_size
                    )
                    m = compute_metrics(yv, scores)

                    rows.append({
                        "dataset": DATASET,
                        "model": MODEL,
                        "protocol": protocol,
                        "criterion": criterion,
                        "max_depth": depth_label(max_depth),
                        "min_samples_leaf": leaf,
                        "class_weight": cw_label(cw),
                        "random_state": SEED,
                        "n_train": int(Xtr.shape[0]),
                        "n_validation": int(Xv.shape[0]),
                        "n_features": int(Xtr.shape[1]),
                        "fit_time_s_trace": fit_s,
                        "tree_depth": int(model.get_depth()),
                        "n_leaves": int(model.get_n_leaves()),
                        "n_nodes": int(model.tree_.node_count),
                        **m,
                    })

                    logger.info(
                        "%s | HPO %d | MCC=%.6f F1=%.6f "
                        "FPR=%.6f FNR=%.6f nodes=%d",
                        protocol, hpo_id, m["mcc"], m["f1"],
                        m["fpr"], m["fnr"], model.tree_.node_count
                    )

                    # Deterministic tie-break:
                    # 1) MCC
                    # 2) F1
                    # 3) lower FNR
                    # 4) smaller tree
                    # 5) shallower actual tree
                    key = (
                        m["mcc"],
                        m["f1"],
                        -m["fnr"],
                        -int(model.tree_.node_count),
                        -int(model.get_depth()),
                    )

                    if best is None or key > best["key"]:
                        best = {
                            "key": key,
                            "criterion": criterion,
                            "max_depth": max_depth,
                            "min_samples_leaf": leaf,
                            "class_weight": cw,
                            "metrics": m,
                            "fit_time_s_trace": fit_s,
                            "tree_depth": int(model.get_depth()),
                            "n_leaves": int(model.get_n_leaves()),
                            "n_nodes": int(model.tree_.node_count),
                        }

    logger.info(
        "%s | selected criterion=%s depth=%s leaf=%d cw=%s | "
        "validation MCC=%.6f",
        protocol,
        best["criterion"],
        depth_label(best["max_depth"]),
        best["min_samples_leaf"],
        cw_label(best["class_weight"]),
        best["metrics"]["mcc"],
    )

    del Xtr, ytr, Xv, yv
    return pd.DataFrame(rows), best


def evaluate_split(model, phase_dir, split, pred_path, chunk_size):
    X, y = load_xy(phase_dir, split)
    scores = predict_scores_chunked(model, X, chunk_size)
    m = compute_metrics(y, scores)

    pred = (scores >= THRESHOLD).astype(np.int8)
    np.savez_compressed(
        pred_path,
        y_true=np.asarray(y, dtype=np.int8),
        y_pred=pred,
        y_score=scores.astype(np.float32),
    )

    n = int(X.shape[0])
    del X, y
    return m, n


def final_phase(
    protocol,
    pre_dir,
    pred_dir,
    model_dir,
    result_dir,
    best,
    logger,
    chunk_size,
):
    phase_dir = pre_dir / protocol / "final"
    Xtr, ytr = load_xy(phase_dir, "train")

    model = build_model(
        best["criterion"],
        best["max_depth"],
        best["min_samples_leaf"],
        best["class_weight"],
    )

    logger.info(
        "%s | final refit n=%d features=%d criterion=%s depth=%s "
        "leaf=%d cw=%s",
        protocol,
        Xtr.shape[0],
        Xtr.shape[1],
        best["criterion"],
        depth_label(best["max_depth"]),
        best["min_samples_leaf"],
        cw_label(best["class_weight"]),
    )

    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0

    n_final_fit = int(Xtr.shape[0])
    n_features = int(Xtr.shape[1])

    model_path = model_dir / f"DT_{protocol}.joblib"
    joblib.dump(model, model_path)

    cfg_dir = result_dir / protocol
    cfg_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "dataset": DATASET,
        "model": MODEL,
        "protocol": protocol,
        "criterion": best["criterion"],
        "max_depth": best["max_depth"],
        "min_samples_leaf": int(best["min_samples_leaf"]),
        "class_weight": best["class_weight"],
        "random_state": SEED,
        "threshold": THRESHOLD,
        "selection_metric": "MCC",
    }
    (cfg_dir / "selected_hyperparameters.json").write_text(
        json.dumps(cfg, indent=2),
        encoding="utf-8",
    )

    del Xtr, ytr

    rows = []

    if protocol != "P1_random":
        m, n = evaluate_split(
            model,
            phase_dir,
            "ood",
            pred_dir / f"{protocol}_ood_predictions.npz",
            chunk_size,
        )
        rows.append({
            "dataset": DATASET,
            "model": MODEL,
            "protocol": protocol,
            "evaluation_split": "ood_diagnostic",
            "criterion": best["criterion"],
            "max_depth": depth_label(best["max_depth"]),
            "min_samples_leaf": best["min_samples_leaf"],
            "class_weight": cw_label(best["class_weight"]),
            "random_state": SEED,
            "n_final_fit": n_final_fit,
            "n_eval": n,
            "n_features": n_features,
            "final_fit_time_s_trace": fit_s,
            "tree_depth": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
            "n_nodes": int(model.tree_.node_count),
            **m,
        })

        logger.info(
            "%s | OOD MCC=%.6f F1=%.6f recall=%.6f "
            "FPR=%.6f FNR=%.6f",
            protocol, m["mcc"], m["f1"], m["recall"],
            m["fpr"], m["fnr"]
        )

    m, n = evaluate_split(
        model,
        phase_dir,
        "test",
        pred_dir / f"{protocol}_test_predictions.npz",
        chunk_size,
    )

    rows.append({
        "dataset": DATASET,
        "model": MODEL,
        "protocol": protocol,
        "evaluation_split": "test",
        "criterion": best["criterion"],
        "max_depth": depth_label(best["max_depth"]),
        "min_samples_leaf": best["min_samples_leaf"],
        "class_weight": cw_label(best["class_weight"]),
        "random_state": SEED,
        "n_final_fit": n_final_fit,
        "n_eval": n,
        "n_features": n_features,
        "final_fit_time_s_trace": fit_s,
        "tree_depth": int(model.get_depth()),
        "n_leaves": int(model.get_n_leaves()),
        "n_nodes": int(model.tree_.node_count),
        **m,
    })

    logger.info(
        "%s | TEST MCC=%.6f F1=%.6f precision=%.6f recall=%.6f "
        "ROC-AUC=%.6f AP=%.6f FPR=%.6f FNR=%.6f nodes=%d",
        protocol,
        m["mcc"],
        m["f1"],
        m["precision"],
        m["recall"],
        m["roc_auc"],
        m["average_precision"],
        m["fpr"],
        m["fnr"],
        model.tree_.node_count,
    )

    manifest = {
        "dataset": DATASET,
        "model": MODEL,
        "protocol": protocol,
        **cfg,
        "n_final_fit": n_final_fit,
        "n_features": n_features,
        "final_tree_depth": int(model.get_depth()),
        "final_n_leaves": int(model.get_n_leaves()),
        "final_n_nodes": int(model.tree_.node_count),
        "final_fit_time_s_trace": fit_s,
        "model_file": str(model_path),
        "model_sha256": sha256(model_path),
    }

    (model_dir / f"DT_{protocol}_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return pd.DataFrame(rows), manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )
    args = ap.parse_args()

    root = project_root()
    dataset_dir = root / "datasets" / DATASET
    pre_dir = dataset_dir / "preprocessed"
    result_dir = dataset_dir / "results" / "DT"
    pred_dir = result_dir / "predictions"
    model_dir = dataset_dir / "artifacts" / "models"
    log_path = root / "logs" / DATASET / "06_train_dt.log"

    result_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    step04 = pre_dir / "preprocessing_summary.txt"
    if "STEP04_OK=True" not in step04.read_text(encoding="utf-8"):
        raise RuntimeError("Step 04 is not closed.")

    logger = setup_logging(log_path)
    logger.info("Starting CSE-CIC-IDS2018 Decision Tree benchmark")

    wall0 = time.perf_counter()

    searches = []
    selected_rows = []
    test_parts = []
    ood_parts = []
    manifests = []

    for protocol in PROTOCOLS:
        logger.info("Starting DT benchmark: %s", protocol)

        search_df, best = selection_phase(
            protocol,
            pre_dir,
            logger,
            args.chunk_size,
        )
        searches.append(search_df)

        bm = best["metrics"]
        selected_rows.append({
            "dataset": DATASET,
            "model": MODEL,
            "protocol": protocol,
            "criterion": best["criterion"],
            "max_depth": depth_label(best["max_depth"]),
            "min_samples_leaf": best["min_samples_leaf"],
            "class_weight": cw_label(best["class_weight"]),
            "random_state": SEED,
            "validation_mcc": bm["mcc"],
            "validation_f1": bm["f1"],
            "validation_precision": bm["precision"],
            "validation_recall": bm["recall"],
            "validation_fpr": bm["fpr"],
            "validation_fnr": bm["fnr"],
            "validation_roc_auc": bm["roc_auc"],
            "validation_pr_auc": bm["pr_auc"],
            "validation_average_precision": bm["average_precision"],
            "validation_tree_depth": best["tree_depth"],
            "validation_n_leaves": best["n_leaves"],
            "validation_n_nodes": best["n_nodes"],
            "decision_threshold": THRESHOLD,
            "selection_fit_time_s_trace": best["fit_time_s_trace"],
        })

        eval_df, manifest = final_phase(
            protocol,
            pre_dir,
            pred_dir,
            model_dir,
            result_dir,
            best,
            logger,
            args.chunk_size,
        )
        manifests.append(manifest)

        test_parts.append(
            eval_df.loc[
                eval_df["evaluation_split"] == "test"
            ].copy()
        )

        q = eval_df.loc[
            eval_df["evaluation_split"] == "ood_diagnostic"
        ].copy()
        if not q.empty:
            ood_parts.append(q)

    search_all = pd.concat(searches, ignore_index=True)
    selected_df = pd.DataFrame(selected_rows)
    test_df = pd.concat(test_parts, ignore_index=True)
    ood_df = (
        pd.concat(ood_parts, ignore_index=True)
        if ood_parts
        else pd.DataFrame()
    )

    search_all.to_csv(
        result_dir / "validation_search_results.csv",
        index=False,
    )
    selected_df.to_csv(
        result_dir / "selected_hyperparameters.csv",
        index=False,
    )
    test_df.to_csv(
        result_dir / "test_results.csv",
        index=False,
    )
    ood_df.to_csv(
        result_dir / "ood_results.csv",
        index=False,
    )

    complexity = test_df[
        [
            "dataset",
            "model",
            "protocol",
            "n_features",
            "tree_depth",
            "n_leaves",
            "n_nodes",
        ]
    ].copy()
    complexity.to_csv(
        result_dir / "complexity_summary.csv",
        index=False,
    )

    drop_rows = []
    for _, s in selected_df.iterrows():
        t = test_df.loc[
            test_df["protocol"] == s["protocol"]
        ].iloc[0]

        drop_rows.append({
            "protocol": s["protocol"],
            "validation_mcc": s["validation_mcc"],
            "test_mcc": t["mcc"],
            "validation_minus_test_mcc":
                s["validation_mcc"] - t["mcc"],
            "interpretation": (
                "IID validation-to-test gap"
                if s["protocol"] == "P1_random"
                else
                "selection-to-test difference under source/day/family shift"
            ),
        })

    pd.DataFrame(drop_rows).to_csv(
        result_dir / "selection_to_test_drop.csv",
        index=False,
    )

    total_wall = time.perf_counter() - wall0

    run_manifest = {
        "dataset": DATASET,
        "step": "06_train_dt",
        "model": MODEL,
        "random_state": SEED,
        "criterion_grid": CRITERIA,
        "max_depth_grid": MAX_DEPTHS,
        "min_samples_leaf_grid": MIN_SAMPLES_LEAF,
        "class_weight_grid": ["None", "balanced"],
        "selection_metric": "MCC",
        "decision_threshold": THRESHOLD,
        "threshold_tuned": False,
        "pr_auc_note": (
            "Column pr_auc is retained for backward compatibility "
            "and equals sklearn.average_precision_score."
        ),
        "operational_note": (
            "Fit times are trace-only; controlled operational "
            "benchmarking is performed separately."
        ),
        "total_wall_time_s": total_wall,
        "models": manifests,
    }

    (result_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2),
        encoding="utf-8",
    )

    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 06 Decision Tree",
        "=" * 78,
        "",
        "MODEL SELECTION",
        "Primary selection metric: validation MCC",
        "criterion: gini, entropy",
        "max_depth: 10, 20, None",
        "min_samples_leaf: 1, 5, 10",
        "class_weight: None, balanced",
        "random_state: 0",
        "Decision threshold: 0.5 (not tuned)",
        "",
        "FINAL TEST RESULTS",
    ]

    for _, r in test_df.iterrows():
        lines.append(
            f"{r['protocol']}: criterion={r['criterion']}, "
            f"depth={r['max_depth']}, leaf={int(r['min_samples_leaf'])}, "
            f"class_weight={r['class_weight']}, "
            f"MCC={r['mcc']:.6f}, F1={r['f1']:.6f}, "
            f"Precision={r['precision']:.6f}, Recall={r['recall']:.6f}, "
            f"ROC-AUC={r['roc_auc']:.6f}, AP={r['average_precision']:.6f}, "
            f"FPR={r['fpr']:.6f}, FNR={r['fnr']:.6f}, "
            f"nodes={int(r['n_nodes'])}"
        )

    if not ood_df.empty:
        lines += [
            "",
            "OOD DIAGNOSTIC RESULTS (NOT USED FOR HPO)",
        ]
        for _, r in ood_df.iterrows():
            lines.append(
                f"{r['protocol']}: MCC={r['mcc']:.6f}, "
                f"F1={r['f1']:.6f}, Recall={r['recall']:.6f}, "
                f"FPR={r['fpr']:.6f}, FNR={r['fnr']:.6f}, "
                f"AP={r['average_precision']:.6f}"
            )

    lines += [
        "",
        "NOTE:",
        "- P1 validation-to-test difference is an IID comparison.",
        "- P2/P3 validation-to-test values are selection-to-test differences",
        "  under source/day/attack-family shift, not pure IID gaps.",
        "- pr_auc is sklearn average_precision_score.",
        "- Fit times are trace-only, not the final operational benchmark.",
        "",
        f"Total wall time seconds: {total_wall:.3f}",
        "STEP06_DT_OK=True",
    ]

    (result_dir / "dt_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Decision Tree experiment completed successfully."
    )
    logger.info(
        "Total experiment wall time: %.3f s",
        total_wall,
    )

    print()
    print("Decision Tree - final test results")
    print(
        test_df[
            [
                "protocol",
                "criterion",
                "max_depth",
                "min_samples_leaf",
                "class_weight",
                "mcc",
                "f1",
                "precision",
                "recall",
                "roc_auc",
                "average_precision",
                "fpr",
                "fnr",
                "n_nodes",
            ]
        ].to_string(index=False)
    )

    if not ood_df.empty:
        print()
        print("OOD diagnostic")
        print(
            ood_df[
                [
                    "protocol",
                    "mcc",
                    "f1",
                    "precision",
                    "recall",
                    "roc_auc",
                    "average_precision",
                    "fpr",
                    "fnr",
                ]
            ].to_string(index=False)
        )

    print()
    print("STEP06_DT_OK=True")


if __name__ == "__main__":
    main()
