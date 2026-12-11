#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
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

DATASET = "CSE-CIC-IDS2018"
MODEL = "RandomForest"
N_ESTIMATORS = 300
HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]
MAX_DEPTHS = [20, 40, None]
MAX_FEATURES = ["sqrt", 0.5]
MIN_SAMPLES_LEAF = [1, 5]
CLASS_WEIGHTS = [None, "balanced_subsample"]
THRESHOLD = 0.5
N_JOBS = -1
DEFAULT_CHUNK_SIZE = 250_000
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]


def project_root() -> Path:
    p = Path(__file__).resolve().parents[2]
    if (p / "datasets").exists():
        return p
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Could not locate OpenIDSBench root.")


def setup_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cse_rf")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def frozen_config() -> dict:
    return {
        "dataset": DATASET,
        "step": "07_train_rf",
        "model": MODEL,
        "n_estimators": N_ESTIMATORS,
        "hpo_seed": HPO_SEED,
        "final_seeds": FINAL_SEEDS,
        "max_depth_grid": ["20", "40", "None"],
        "max_features_grid": ["sqrt", "0.5"],
        "min_samples_leaf_grid": MIN_SAMPLES_LEAF,
        "class_weight_grid": ["None", "balanced_subsample"],
        "threshold": THRESHOLD,
        "selection_metric": "MCC",
        "n_jobs_predictive": N_JOBS,
        "bootstrap": True,
    }


def verify_or_write_config(path: Path):
    cfg = frozen_config()
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != cfg:
            raise RuntimeError(
                f"Existing checkpoint configuration differs from current script: {path}"
            )
    else:
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_xy(phase_dir: Path, split: str):
    X = np.load(phase_dir / f"X_{split}.npy", mmap_mode="r")
    y = np.load(phase_dir / f"y_{split}.npy", mmap_mode="r")
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise RuntimeError(f"Invalid shapes for {phase_dir}/{split}")
    vals = np.unique(y)
    if not np.array_equal(vals, np.array([0, 1], dtype=vals.dtype)):
        raise RuntimeError(f"Expected binary labels in {phase_dir}/{split}; got {vals}")
    ncheck = min(10000, X.shape[0])
    if not np.isfinite(X[:ncheck]).all():
        raise RuntimeError(f"Non-finite values in {phase_dir}/{split}")
    return X, y


def depth_label(v) -> str:
    return "None" if v is None else str(int(v))


def max_features_label(v) -> str:
    return str(v)


def cw_label(v) -> str:
    return "None" if v is None else str(v)


def build_model(seed, max_depth, max_features, leaf, class_weight):
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=int(leaf),
        max_features=max_features,
        class_weight=class_weight,
        bootstrap=True,
        random_state=int(seed),
        n_jobs=N_JOBS,
    )


def predict_scores_chunked(model, X, chunk_size):
    scores = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], chunk_size):
        end = min(start + chunk_size, X.shape[0])
        scores[start:end] = model.predict_proba(X[start:end])[:, 1]
    return scores


def compute_metrics(y_true, scores):
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= THRESHOLD).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    fpr = fp / (tn + fp) if (tn + fp) else np.nan
    fnr = fn / (fn + tp) if (fn + tp) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    try:
        roc_auc = roc_auc_score(y_true, scores)
    except ValueError:
        roc_auc = np.nan
    try:
        ap = average_precision_score(y_true, scores)
    except ValueError:
        ap = np.nan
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


def complexity(model):
    depths = np.array([e.tree_.max_depth for e in model.estimators_], dtype=float)
    leaves = np.array([e.tree_.n_leaves for e in model.estimators_], dtype=float)
    nodes = np.array([e.tree_.node_count for e in model.estimators_], dtype=float)
    return {
        "mean_tree_depth": float(depths.mean()),
        "max_tree_depth_observed": int(depths.max()),
        "mean_leaves_per_tree": float(leaves.mean()),
        "total_leaves": int(leaves.sum()),
        "mean_nodes_per_tree": float(nodes.mean()),
        "total_nodes": int(nodes.sum()),
    }


def append_checkpoint(path: Path, row: dict):
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        df = pd.concat([old, new], ignore_index=True)
    else:
        df = new
    df.to_csv(path, index=False)


def hpo_key_from_row(r):
    return (str(r["max_depth"]), str(r["max_features"]), int(r["min_samples_leaf"]), str(r["class_weight"]))


def hpo_key(max_depth, max_features, leaf, class_weight):
    return (depth_label(max_depth), max_features_label(max_features), int(leaf), cw_label(class_weight))


def selection_phase(protocol, pre_dir, protocol_dir, logger, chunk_size):
    phase_dir = pre_dir / protocol / "selection"
    Xtr, ytr = load_xy(phase_dir, "train")
    Xv, yv = load_xy(phase_dir, "validation")
    checkpoint = protocol_dir / "hpo_checkpoint.csv"

    if checkpoint.exists():
        done_df = pd.read_csv(checkpoint, keep_default_na=False)
        completed = {hpo_key_from_row(r) for _, r in done_df.iterrows()}
        logger.info("%s | resuming HPO: %d/24 already completed", protocol, len(completed))
    else:
        completed = set()

    logger.info("%s | HPO selection train=%s validation=%s", protocol, Xtr.shape, Xv.shape)

    hpo_id = 0
    for max_depth in MAX_DEPTHS:
        for max_features in MAX_FEATURES:
            for leaf in MIN_SAMPLES_LEAF:
                for cw in CLASS_WEIGHTS:
                    hpo_id += 1
                    key = hpo_key(max_depth, max_features, leaf, cw)
                    if key in completed:
                        logger.info("%s | HPO %02d/24 | SKIP completed | depth=%s features=%s leaf=%d cw=%s", protocol, hpo_id, key[0], key[1], leaf, key[3])
                        continue

                    logger.info("%s | HPO %02d/24 | depth=%s features=%s leaf=%d cw=%s", protocol, hpo_id, key[0], key[1], leaf, key[3])
                    model = build_model(HPO_SEED, max_depth, max_features, leaf, cw)
                    t0 = time.perf_counter()
                    model.fit(Xtr, ytr)
                    fit_s = time.perf_counter() - t0
                    scores = predict_scores_chunked(model, Xv, chunk_size)
                    m = compute_metrics(yv, scores)
                    comp = complexity(model)
                    row = {
                        "dataset": DATASET, "model": MODEL, "protocol": protocol,
                        "hpo_seed": HPO_SEED, "n_estimators": N_ESTIMATORS,
                        "max_depth": key[0], "max_features": key[1],
                        "min_samples_leaf": int(leaf), "class_weight": key[3],
                        "n_train": int(Xtr.shape[0]), "n_validation": int(Xv.shape[0]),
                        "n_features": int(Xtr.shape[1]), "fit_time_s_trace": fit_s,
                        **comp, **m,
                    }
                    append_checkpoint(checkpoint, row)
                    completed.add(key)
                    logger.info("%s | HPO %02d | MCC=%.6f F1=%.6f recall=%.6f FPR=%.6f FNR=%.6f nodes=%d | checkpoint saved", protocol, hpo_id, m["mcc"], m["f1"], m["recall"], m["fpr"], m["fnr"], comp["total_nodes"])
                    del model, scores
                    gc.collect()

    del Xtr, ytr, Xv, yv
    gc.collect()

    hpo_df = pd.read_csv(checkpoint, keep_default_na=False)
    if len(hpo_df) != 24:
        raise RuntimeError(f"{protocol}: expected 24 completed HPO rows, found {len(hpo_df)}")

    tmp = hpo_df.copy()
    tmp["_mcc"] = pd.to_numeric(tmp["mcc"])
    tmp["_f1"] = pd.to_numeric(tmp["f1"])
    tmp["_fnr"] = pd.to_numeric(tmp["fnr"])
    tmp["_nodes"] = pd.to_numeric(tmp["total_nodes"])
    tmp = tmp.sort_values(["_mcc", "_f1", "_fnr", "_nodes"], ascending=[False, False, True, True], kind="stable")
    best = tmp.iloc[0].to_dict()

    logger.info("%s | SELECTED | depth=%s features=%s leaf=%s cw=%s | validation MCC=%.6f", protocol, best["max_depth"], best["max_features"], int(best["min_samples_leaf"]), best["class_weight"], float(best["mcc"]))

    selected_json = {
        "dataset": DATASET, "model": MODEL, "protocol": protocol,
        "hpo_seed": HPO_SEED, "n_estimators": N_ESTIMATORS,
        "criterion": "gini",
        "max_depth": None if best["max_depth"] == "None" else int(best["max_depth"]),
        "max_features": "sqrt" if best["max_features"] == "sqrt" else float(best["max_features"]),
        "min_samples_leaf": int(best["min_samples_leaf"]),
        "class_weight": None if best["class_weight"] == "None" else best["class_weight"],
        "bootstrap": True, "random_state": HPO_SEED,
        "n_jobs_predictive": N_JOBS, "selection_metric": "MCC",
        "validation_mcc": float(best["mcc"]), "decision_threshold": THRESHOLD,
    }
    (protocol_dir / "selected_hyperparameters.json").write_text(json.dumps(selected_json, indent=2), encoding="utf-8")
    return hpo_df, best


def parse_selected(best):
    max_depth = None if str(best["max_depth"]) == "None" else int(best["max_depth"])
    max_features = "sqrt" if str(best["max_features"]) == "sqrt" else float(best["max_features"])
    cw = None if str(best["class_weight"]) == "None" else str(best["class_weight"])
    return max_depth, max_features, int(best["min_samples_leaf"]), cw


def evaluate_split(model, phase_dir, split, pred_path, chunk_size):
    X, y = load_xy(phase_dir, split)
    scores = predict_scores_chunked(model, X, chunk_size)
    m = compute_metrics(y, scores)
    pred = (scores >= THRESHOLD).astype(np.int8)
    np.savez_compressed(pred_path, y_true=np.asarray(y, dtype=np.int8), y_pred=pred, y_score=scores.astype(np.float32))
    n = int(X.shape[0])
    del X, y, scores, pred
    gc.collect()
    return m, n


def final_seed_complete(checkpoint: Path, seed: int) -> bool:
    if not checkpoint.exists():
        return False
    df = pd.read_csv(checkpoint, keep_default_na=False)
    return int(seed) in set(pd.to_numeric(df["seed"]).astype(int).tolist())


def final_seeds_phase(protocol, pre_dir, protocol_dir, pred_dir, best, logger, chunk_size):
    phase_dir = pre_dir / protocol / "final"
    checkpoint = protocol_dir / "final_seed_checkpoint.csv"
    max_depth, max_features, leaf, cw = parse_selected(best)

    for seed in FINAL_SEEDS:
        if final_seed_complete(checkpoint, seed):
            logger.info("%s | final seed=%d | SKIP completed checkpoint", protocol, seed)
            continue

        Xtr, ytr = load_xy(phase_dir, "train")
        model = build_model(seed, max_depth, max_features, leaf, cw)
        logger.info("%s | final seed=%d | refit n=%d features=%d", protocol, seed, Xtr.shape[0], Xtr.shape[1])
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        nfit, nfeat = int(Xtr.shape[0]), int(Xtr.shape[1])
        comp = complexity(model)
        del Xtr, ytr
        gc.collect()

        row = {
            "dataset": DATASET, "model": MODEL, "protocol": protocol,
            "seed": int(seed), "n_estimators": N_ESTIMATORS,
            "max_depth": depth_label(max_depth), "max_features": max_features_label(max_features),
            "min_samples_leaf": leaf, "class_weight": cw_label(cw),
            "n_final_fit": nfit, "n_features": nfeat, "fit_time_s_trace": fit_s,
            **comp,
        }

        if protocol != "P1_random":
            om, on = evaluate_split(model, phase_dir, "ood", pred_dir / f"{protocol}_seed{seed}_ood_predictions.npz", chunk_size)
            row.update({"ood_n": on, **{f"ood_{k}": v for k, v in om.items()}})
            logger.info("%s | seed=%d | OOD MCC=%.6f recall=%.6f FPR=%.6f", protocol, seed, om["mcc"], om["recall"], om["fpr"])

        tm, tn = evaluate_split(model, phase_dir, "test", pred_dir / f"{protocol}_seed{seed}_test_predictions.npz", chunk_size)
        row.update({"test_n": tn, **{f"test_{k}": v for k, v in tm.items()}})
        append_checkpoint(checkpoint, row)
        logger.info("%s | seed=%d | TEST MCC=%.6f F1=%.6f recall=%.6f FPR=%.6f FNR=%.6f | checkpoint saved", protocol, seed, tm["mcc"], tm["f1"], tm["recall"], tm["fpr"], tm["fnr"])
        del model
        gc.collect()

    df = pd.read_csv(checkpoint, keep_default_na=False)
    seeds_found = sorted(pd.to_numeric(df["seed"]).astype(int).unique().tolist())
    if seeds_found != sorted(FINAL_SEEDS):
        raise RuntimeError(f"{protocol}: final seed checkpoint incomplete: {seeds_found}")
    return df


METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "mcc", "balanced_accuracy", "roc_auc", "pr_auc", "average_precision", "fpr", "fnr"]


def mean_ci95(values):
    x = np.asarray(values, dtype=float)
    mean = float(np.mean(x))
    if len(x) <= 1:
        return mean, 0.0, mean, mean
    std = float(np.std(x, ddof=1))
    half = float(student_t.ppf(0.975, df=len(x)-1) * std / math.sqrt(len(x)))
    return mean, std, mean-half, mean+half


def aggregate_seed_results(protocol, seed_df, prefix):
    row = {"dataset": DATASET, "model": MODEL, "protocol": protocol, "n_seeds": len(seed_df)}
    for metric in METRICS:
        mean, std, lo, hi = mean_ci95(pd.to_numeric(seed_df[f"{prefix}_{metric}"]))
        row[f"{metric}_mean"] = mean
        row[f"{metric}_std"] = std
        row[f"{metric}_ci95_low"] = lo
        row[f"{metric}_ci95_high"] = hi
    return row


def complexity_aggregate(protocol, seed_df):
    row = {"dataset": DATASET, "model": MODEL, "protocol": protocol, "n_seeds": len(seed_df), "n_estimators": N_ESTIMATORS, "n_input_features": int(seed_df["n_features"].iloc[0])}
    for col in ["mean_tree_depth", "max_tree_depth_observed", "mean_leaves_per_tree", "total_leaves", "mean_nodes_per_tree", "total_nodes"]:
        vals = pd.to_numeric(seed_df[col])
        row[f"{col}_mean"] = float(vals.mean())
        row[f"{col}_std"] = float(vals.std(ddof=1))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = ap.parse_args()

    root = project_root()
    dataset_dir = root / "datasets" / DATASET
    pre_dir = dataset_dir / "preprocessed"
    results_dir = dataset_dir / "results" / "RF"
    pred_dir = results_dir / "predictions"
    log_path = root / "logs" / DATASET / "07_train_rf.log"
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    if "STEP04_OK=True" not in (pre_dir / "preprocessing_summary.txt").read_text(encoding="utf-8"):
        raise RuntimeError("Step 04 is not closed.")

    verify_or_write_config(results_dir / "frozen_run_config.json")
    logger = setup_logging(log_path)
    logger.info("=" * 78)
    logger.info("Starting/resuming CSE-CIC-IDS2018 Random Forest benchmark")
    logger.info("n_estimators=%d | HPO seed=%d | final seeds=%s | n_jobs=%d", N_ESTIMATORS, HPO_SEED, FINAL_SEEDS, N_JOBS)
    wall0 = time.perf_counter()

    all_hpo, selected_rows, all_seed = [], [], []
    test_aggs, ood_aggs, complexity_rows, gap_rows = [], [], [], []

    for protocol in PROTOCOLS:
        protocol_dir = results_dir / protocol
        protocol_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Protocol: %s", protocol)

        hpo_df, best = selection_phase(protocol, pre_dir, protocol_dir, logger, args.chunk_size)
        all_hpo.append(hpo_df)
        selected_rows.append({
            "dataset": DATASET, "model": MODEL, "protocol": protocol,
            "hpo_seed": HPO_SEED, "n_estimators": N_ESTIMATORS,
            "max_depth": best["max_depth"], "max_features": best["max_features"],
            "min_samples_leaf": int(best["min_samples_leaf"]), "class_weight": best["class_weight"],
            "validation_mcc": float(best["mcc"]), "validation_f1": float(best["f1"]),
            "validation_precision": float(best["precision"]), "validation_recall": float(best["recall"]),
            "validation_fpr": float(best["fpr"]), "validation_fnr": float(best["fnr"]),
            "validation_pr_auc": float(best["pr_auc"]), "validation_total_nodes": int(best["total_nodes"]),
            "decision_threshold": THRESHOLD,
        })

        seed_df = final_seeds_phase(protocol, pre_dir, protocol_dir, pred_dir, best, logger, args.chunk_size)
        all_seed.append(seed_df)
        test_agg = aggregate_seed_results(protocol, seed_df, "test")
        test_aggs.append(test_agg)
        if protocol != "P1_random":
            ood_agg = aggregate_seed_results(protocol, seed_df, "ood")
            ood_aggs.append(ood_agg)
            ood_mcc = ood_agg["mcc_mean"]
        else:
            ood_mcc = np.nan
        complexity_rows.append(complexity_aggregate(protocol, seed_df))
        gap_rows.append({
            "protocol": protocol,
            "selection_mcc_seed0": float(best["mcc"]),
            "ood_validation_mcc_mean": ood_mcc,
            "test_mcc_mean": test_agg["mcc_mean"],
            "selection_minus_test_mcc": float(best["mcc"]) - test_agg["mcc_mean"],
            "ood_validation_minus_test_mcc": (ood_mcc - test_agg["mcc_mean"] if protocol != "P1_random" else np.nan),
        })

    hpo_all = pd.concat(all_hpo, ignore_index=True)
    selected_df = pd.DataFrame(selected_rows)
    seed_all = pd.concat(all_seed, ignore_index=True)
    test_agg_df = pd.DataFrame(test_aggs)
    ood_agg_df = pd.DataFrame(ood_aggs)
    complexity_df = pd.DataFrame(complexity_rows)
    gap_df = pd.DataFrame(gap_rows)

    hpo_all.to_csv(results_dir / "validation_search_results.csv", index=False)
    selected_df.to_csv(results_dir / "selected_hyperparameters.csv", index=False)
    seed_all.to_csv(results_dir / "seed_results.csv", index=False)
    test_agg_df.to_csv(results_dir / "aggregate_results.csv", index=False)
    ood_agg_df.to_csv(results_dir / "ood_aggregate_results.csv", index=False)
    complexity_df.to_csv(results_dir / "complexity_summary.csv", index=False)
    gap_df.to_csv(results_dir / "selection_to_test_drop.csv", index=False)

    total_wall = time.perf_counter() - wall0
    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 07 Random Forest",
        "=" * 78,
        f"n_estimators={N_ESTIMATORS}",
        f"HPO seed={HPO_SEED}",
        f"Final seeds={FINAL_SEEDS}",
        "HPO checkpoints: enabled after every configuration",
        "Final-seed checkpoints: enabled after every seed",
        "P1: HPO on frozen random validation; refit train+validation.",
        "P2/P3: HPO on internal stratified 15% of training block; refit on all training block.",
        "OOD: diagnostic only for P2/P3; never used for HPO.",
        "",
    ]
    for _, s in selected_df.iterrows():
        a = test_agg_df.loc[test_agg_df["protocol"] == s["protocol"]].iloc[0]
        lines.append(
            f"{s['protocol']}: depth={s['max_depth']}, features={s['max_features']}, leaf={int(s['min_samples_leaf'])}, cw={s['class_weight']}, "
            f"selection_MCC(seed0)={s['validation_mcc']:.6f}, test_MCC(mean)={a['mcc_mean']:.6f}, "
            f"CI95=[{a['mcc_ci95_low']:.6f}, {a['mcc_ci95_high']:.6f}], Recall={a['recall_mean']:.6f}, "
            f"FPR={a['fpr_mean']:.6f}, FNR={a['fnr_mean']:.6f}"
        )
    if not ood_agg_df.empty:
        lines += ["", "OOD DIAGNOSTIC (mean over final seeds)"]
        for _, r in ood_agg_df.iterrows():
            lines.append(f"{r['protocol']}: MCC={r['mcc_mean']:.6f}, Recall={r['recall_mean']:.6f}, FPR={r['fpr_mean']:.6f}, FNR={r['fnr_mean']:.6f}")
    lines += [
        "", "NOTE:",
        "- pr_auc is computed with sklearn.average_precision_score.",
        "- Predictive training uses n_jobs=-1.",
        "- Final controlled operational benchmarking is separate.",
        "- P2/P3 selection-to-test differences reflect source/day/attack-family shift, not pure IID gaps.",
        "", f"Current invocation wall time seconds: {total_wall:.3f}",
        "STEP07_RF_OK=True",
    ]
    (results_dir / "rf_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info("Random Forest experiment completed successfully.")
    logger.info("Current invocation wall time: %.3f s", total_wall)

    print("\nRandom Forest - selected hyperparameters")
    print(selected_df.to_string(index=False))
    print("\nRandom Forest - final 5-seed aggregate test results")
    print(test_agg_df[["protocol", "mcc_mean", "mcc_std", "mcc_ci95_low", "mcc_ci95_high", "f1_mean", "precision_mean", "recall_mean", "roc_auc_mean", "average_precision_mean", "fpr_mean", "fnr_mean"]].to_string(index=False))
    print("\nSTEP07_RF_OK=True")


if __name__ == "__main__":
    main()
