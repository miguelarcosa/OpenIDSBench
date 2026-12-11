#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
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

DATASET = "CSE-CIC-IDS2018"
MODEL = "LogisticRegression"
SOLVER = "newton-cg"
PENALTY = "l2"
THRESHOLD = 0.5
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
CLASS_WEIGHTS = [None, "balanced"]
DEFAULT_CHUNK_SIZE = 250_000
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
    logger = logging.getLogger("cse_lr")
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


def load_phase(pre_dir: Path, protocol: str, phase: str):
    d = pre_dir / protocol / phase
    prep = np.load(d / "preprocessor.npz")
    manifest = json.loads(
        (d / "preprocessor_manifest.json").read_text(encoding="utf-8")
    )
    mean = prep["scaler_mean"].astype(np.float64)
    scale = prep["scaler_scale"].astype(np.float64)
    if np.any(~np.isfinite(mean)) or np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise RuntimeError(f"Invalid scaler parameters: {protocol}/{phase}")
    return d, manifest, mean, scale


def scale_memmap(src_path: Path, dst_path: Path, mean, scale, chunk_size: int):
    src = np.load(src_path, mmap_mode="r")
    if src.shape[1] != len(mean):
        raise RuntimeError(f"Feature mismatch in {src_path}")
    dst = open_memmap(dst_path, mode="w+", dtype=np.float32, shape=src.shape)
    for start in range(0, src.shape[0], chunk_size):
        end = min(start + chunk_size, src.shape[0])
        a = np.asarray(src[start:end], dtype=np.float64)
        z = (a - mean) / scale
        if not np.isfinite(z).all():
            raise RuntimeError(f"Non-finite scaled values in {src_path}")
        dst[start:end] = z.astype(np.float32, copy=False)
    dst.flush()
    del dst, src


def load_y(path: Path):
    y = np.load(path, mmap_mode="r")
    vals = np.unique(y)
    if not np.array_equal(vals, np.array([0, 1], dtype=vals.dtype)):
        raise RuntimeError(f"Expected binary labels in {path}; got {vals}")
    return y


def build_model(C, class_weight):
    return LogisticRegression(
        C=float(C),
        class_weight=class_weight,
        solver=SOLVER,
        penalty=PENALTY,
    )


def predict_scores_chunked(model, X, chunk_size: int):
    out = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], chunk_size):
        end = min(start + chunk_size, X.shape[0])
        out[start:end] = model.predict_proba(X[start:end])[:, 1]
    return out


def metrics(y_true, scores):
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= THRESHOLD).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    fpr = fp / (tn + fp) if (tn + fp) else np.nan
    fnr = fn / (fn + tp) if (fn + tp) else np.nan
    roc_auc = roc_auc_score(y_true, scores)
    ap = average_precision_score(y_true, scores)
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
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


def selection_phase(protocol, pre_dir, work_dir, logger, chunk_size):
    d, manifest, mean, scale = load_phase(pre_dir, protocol, "selection")
    work = work_dir / protocol / "selection"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    xt = work / "X_train_scaled.npy"
    xv = work / "X_validation_scaled.npy"
    logger.info("%s | scaling selection matrices", protocol)
    scale_memmap(d / "X_train.npy", xt, mean, scale, chunk_size)
    scale_memmap(d / "X_validation.npy", xv, mean, scale, chunk_size)

    Xtr = np.load(xt, mmap_mode="r")
    Xv = np.load(xv, mmap_mode="r")
    ytr = load_y(d / "y_train.npy")
    yv = load_y(d / "y_validation.npy")

    rows = []
    best = None
    k = 0

    for C in C_GRID:
        for cw in CLASS_WEIGHTS:
            k += 1
            logger.info(
                "%s | HPO %d/10 | C=%s class_weight=%s",
                protocol, k, C, cw_label(cw)
            )
            model = build_model(C, cw)
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            conv = any(issubclass(w.category, ConvergenceWarning) for w in caught)

            scores = predict_scores_chunked(model, Xv, chunk_size)
            m = metrics(yv, scores)

            rows.append({
                "dataset": DATASET,
                "model": MODEL,
                "protocol": protocol,
                "solver": SOLVER,
                "penalty": PENALTY,
                "C": C,
                "class_weight": cw_label(cw),
                "n_train": int(Xtr.shape[0]),
                "n_validation": int(Xv.shape[0]),
                "n_features": int(Xtr.shape[1]),
                "fit_time_s_trace": fit_s,
                "convergence_warning": conv,
                **m,
            })

            logger.info(
                "%s | HPO %d | val MCC=%.6f F1=%.6f recall=%.6f FPR=%.6f",
                protocol, k, m["mcc"], m["f1"], m["recall"], m["fpr"]
            )

            key = (
                m["mcc"],
                m["f1"],
                -m["fnr"],
                -float(C),
                1 if cw is None else 0,
            )
            if best is None or key > best["key"]:
                best = {
                    "key": key,
                    "C": C,
                    "class_weight": cw,
                    "metrics": m,
                    "fit_time_s_trace": fit_s,
                    "convergence_warning": conv,
                }

    del Xtr, Xv, ytr, yv
    shutil.rmtree(work)

    logger.info(
        "%s | selected C=%s class_weight=%s | validation MCC=%.6f",
        protocol, best["C"], cw_label(best["class_weight"]),
        best["metrics"]["mcc"]
    )
    return pd.DataFrame(rows), best, manifest


def eval_split(model, d, split, mean, scale, work, pred_path, chunk_size):
    xscaled = work / f"X_{split}_scaled.npy"
    scale_memmap(d / f"X_{split}.npy", xscaled, mean, scale, chunk_size)
    X = np.load(xscaled, mmap_mode="r")
    y = load_y(d / f"y_{split}.npy")
    scores = predict_scores_chunked(model, X, chunk_size)
    m = metrics(y, scores)
    pred = (scores >= THRESHOLD).astype(np.int8)
    np.savez_compressed(
        pred_path,
        y_true=np.asarray(y, dtype=np.int8),
        y_pred=pred,
        y_score=scores.astype(np.float32),
    )
    n = int(X.shape[0])
    del X, y
    xscaled.unlink()
    return m, n


def final_phase(
    protocol, pre_dir, work_dir, pred_dir, model_dir,
    selected, logger, chunk_size
):
    d, manifest, mean, scale = load_phase(pre_dir, protocol, "final")
    work = work_dir / protocol / "final"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    xtrain = work / "X_train_scaled.npy"
    logger.info("%s | scaling final train", protocol)
    scale_memmap(d / "X_train.npy", xtrain, mean, scale, chunk_size)
    Xtr = np.load(xtrain, mmap_mode="r")
    ytr = load_y(d / "y_train.npy")

    model = build_model(selected["C"], selected["class_weight"])
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    conv = any(issubclass(w.category, ConvergenceWarning) for w in caught)

    nfit = int(Xtr.shape[0])
    nfeat = int(Xtr.shape[1])

    model_path = model_dir / f"LR_{protocol}.joblib"
    joblib.dump(model, model_path)

    del Xtr, ytr
    xtrain.unlink()

    rows = []

    if protocol != "P1_random":
        m, n = eval_split(
            model, d, "ood", mean, scale, work,
            pred_dir / f"{protocol}_ood_predictions.npz",
            chunk_size
        )
        rows.append({
            "dataset": DATASET, "model": MODEL, "protocol": protocol,
            "evaluation_split": "ood_diagnostic",
            "solver": SOLVER, "penalty": PENALTY,
            "C": selected["C"],
            "class_weight": cw_label(selected["class_weight"]),
            "n_final_fit": nfit, "n_eval": n, "n_features": nfeat,
            "final_fit_time_s_trace": fit_s,
            "convergence_warning": conv,
            **m,
        })
        logger.info(
            "%s | OOD MCC=%.6f F1=%.6f recall=%.6f FPR=%.6f",
            protocol, m["mcc"], m["f1"], m["recall"], m["fpr"]
        )

    m, n = eval_split(
        model, d, "test", mean, scale, work,
        pred_dir / f"{protocol}_test_predictions.npz",
        chunk_size
    )
    rows.append({
        "dataset": DATASET, "model": MODEL, "protocol": protocol,
        "evaluation_split": "test",
        "solver": SOLVER, "penalty": PENALTY,
        "C": selected["C"],
        "class_weight": cw_label(selected["class_weight"]),
        "n_final_fit": nfit, "n_eval": n, "n_features": nfeat,
        "final_fit_time_s_trace": fit_s,
        "convergence_warning": conv,
        **m,
    })

    logger.info(
        "%s | TEST MCC=%.6f F1=%.6f precision=%.6f recall=%.6f "
        "ROC-AUC=%.6f AP=%.6f FPR=%.6f FNR=%.6f",
        protocol, m["mcc"], m["f1"], m["precision"], m["recall"],
        m["roc_auc"], m["average_precision"], m["fpr"], m["fnr"]
    )

    model_manifest = {
        "dataset": DATASET,
        "model": MODEL,
        "protocol": protocol,
        "solver": SOLVER,
        "penalty": PENALTY,
        "C": float(selected["C"]),
        "class_weight": cw_label(selected["class_weight"]),
        "threshold": THRESHOLD,
        "n_final_fit": nfit,
        "n_features": nfeat,
        "model_sha256": sha256(model_path),
        "step04_preprocessor_sha256": sha256(d / "preprocessor.npz"),
        "final_fit_time_s_trace": fit_s,
        "convergence_warning": conv,
    }
    (model_dir / f"LR_{protocol}_manifest.json").write_text(
        json.dumps(model_manifest, indent=2), encoding="utf-8"
    )

    shutil.rmtree(work)
    return pd.DataFrame(rows), model_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = ap.parse_args()

    root = project_root()
    dataset_dir = root / "datasets" / DATASET
    pre_dir = dataset_dir / "preprocessed"
    results_dir = dataset_dir / "results" / "LR"
    pred_dir = results_dir / "predictions"
    work_dir = results_dir / "_work"
    model_dir = dataset_dir / "artifacts" / "models"
    log_path = root / "logs" / DATASET / "05_train_lr.log"

    results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    summary = pre_dir / "preprocessing_summary.txt"
    if "STEP04_OK=True" not in summary.read_text(encoding="utf-8"):
        raise RuntimeError("Step 04 is not closed.")

    logger = setup_logging(log_path)
    logger.info("Starting CSE-CIC-IDS2018 LR benchmark")

    wall0 = time.perf_counter()
    searches = []
    selected_rows = []
    test_parts = []
    ood_parts = []
    manifests = []

    for protocol in PROTOCOLS:
        logger.info("Starting LR benchmark: %s", protocol)

        search_df, best, _ = selection_phase(
            protocol, pre_dir, work_dir, logger, args.chunk_size
        )
        searches.append(search_df)

        bm = best["metrics"]
        selected_rows.append({
            "dataset": DATASET,
            "model": MODEL,
            "protocol": protocol,
            "solver": SOLVER,
            "penalty": PENALTY,
            "selected_C": best["C"],
            "selected_class_weight": cw_label(best["class_weight"]),
            "validation_mcc": bm["mcc"],
            "validation_f1": bm["f1"],
            "validation_precision": bm["precision"],
            "validation_recall": bm["recall"],
            "validation_fpr": bm["fpr"],
            "validation_fnr": bm["fnr"],
            "validation_roc_auc": bm["roc_auc"],
            "validation_pr_auc": bm["pr_auc"],
            "validation_average_precision": bm["average_precision"],
            "decision_threshold": THRESHOLD,
            "selection_fit_time_s_trace": best["fit_time_s_trace"],
            "selection_convergence_warning": best["convergence_warning"],
        })

        eval_df, manifest = final_phase(
            protocol, pre_dir, work_dir, pred_dir, model_dir,
            best, logger, args.chunk_size
        )
        manifests.append(manifest)

        test_parts.append(
            eval_df.loc[eval_df["evaluation_split"] == "test"].copy()
        )
        q = eval_df.loc[eval_df["evaluation_split"] == "ood_diagnostic"].copy()
        if not q.empty:
            ood_parts.append(q)

    search_all = pd.concat(searches, ignore_index=True)
    selected_df = pd.DataFrame(selected_rows)
    test_df = pd.concat(test_parts, ignore_index=True)
    ood_df = pd.concat(ood_parts, ignore_index=True) if ood_parts else pd.DataFrame()

    search_all.to_csv(results_dir / "validation_search_results.csv", index=False)
    selected_df.to_csv(results_dir / "selected_hyperparameters.csv", index=False)
    test_df.to_csv(results_dir / "test_results.csv", index=False)
    ood_df.to_csv(results_dir / "ood_results.csv", index=False)

    drop_rows = []
    for _, s in selected_df.iterrows():
        t = test_df.loc[test_df["protocol"] == s["protocol"]].iloc[0]
        drop_rows.append({
            "protocol": s["protocol"],
            "validation_mcc": s["validation_mcc"],
            "test_mcc": t["mcc"],
            "validation_minus_test_mcc": s["validation_mcc"] - t["mcc"],
            "interpretation": (
                "IID validation-to-test gap"
                if s["protocol"] == "P1_random"
                else "selection-to-test difference under source/day/family shift"
            ),
        })
    pd.DataFrame(drop_rows).to_csv(
        results_dir / "selection_to_test_drop.csv", index=False
    )

    total_wall = time.perf_counter() - wall0

    run_manifest = {
        "dataset": DATASET,
        "step": "05_train_lr",
        "model": MODEL,
        "solver": SOLVER,
        "penalty": PENALTY,
        "C_grid": C_GRID,
        "class_weight_grid": ["None", "balanced"],
        "selection_metric": "MCC",
        "decision_threshold": THRESHOLD,
        "threshold_tuned": False,
        "pr_auc_note": (
            "Column pr_auc is retained for backward compatibility and is "
            "computed using sklearn.average_precision_score."
        ),
        "operational_note": (
            "Fit times are trace-only; controlled operational benchmarking "
            "is performed later in isolated processes."
        ),
        "total_wall_time_s": total_wall,
        "models": manifests,
    }
    (results_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8"
    )

    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 05 Logistic Regression",
        "=" * 78,
        "",
        "MODEL SELECTION",
        "Primary selection metric: validation MCC",
        "C grid: 0.01, 0.1, 1, 10, 100",
        "class_weight: None, balanced",
        "solver: newton-cg",
        "penalty: l2",
        "Decision threshold: 0.5 (not tuned)",
        "",
        "FINAL TEST RESULTS",
    ]
    for _, r in test_df.iterrows():
        lines.append(
            f"{r['protocol']}: C={r['C']}, class_weight={r['class_weight']}, "
            f"MCC={r['mcc']:.6f}, F1={r['f1']:.6f}, "
            f"Precision={r['precision']:.6f}, Recall={r['recall']:.6f}, "
            f"ROC-AUC={r['roc_auc']:.6f}, AP={r['average_precision']:.6f}, "
            f"FPR={r['fpr']:.6f}, FNR={r['fnr']:.6f}"
        )

    if not ood_df.empty:
        lines += ["", "OOD DIAGNOSTIC RESULTS (NOT USED FOR HPO)"]
        for _, r in ood_df.iterrows():
            lines.append(
                f"{r['protocol']}: MCC={r['mcc']:.6f}, F1={r['f1']:.6f}, "
                f"Recall={r['recall']:.6f}, FPR={r['fpr']:.6f}, "
                f"FNR={r['fnr']:.6f}, AP={r['average_precision']:.6f}"
            )

    lines += [
        "",
        "NOTE:",
        "- P1 validation-to-test difference is an IID generalization comparison.",
        "- P2/P3 validation-to-test values are selection-to-test differences under",
        "  source/day/attack-family shift, not pure IID generalization gaps.",
        "- pr_auc is computed using sklearn average_precision_score.",
        "- Fit times are trace-only, not the final operational benchmark.",
        "",
        f"Total wall time seconds: {total_wall:.3f}",
        "STEP05_LR_OK=True",
    ]
    (results_dir / "lr_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    shutil.rmtree(work_dir)

    logger.info("Logistic Regression experiment completed successfully.")
    logger.info("Total experiment wall time: %.3f s", total_wall)

    print()
    print("Logistic Regression - final test results")
    print(test_df[
        ["protocol", "C", "class_weight", "mcc", "f1", "precision",
         "recall", "roc_auc", "average_precision", "fpr", "fnr"]
    ].to_string(index=False))

    if not ood_df.empty:
        print()
        print("OOD diagnostic")
        print(ood_df[
            ["protocol", "mcc", "f1", "precision", "recall",
             "roc_auc", "average_precision", "fpr", "fnr"]
        ].to_string(index=False))

    print()
    print("STEP05_LR_OK=True")


if __name__ == "__main__":
    main()
