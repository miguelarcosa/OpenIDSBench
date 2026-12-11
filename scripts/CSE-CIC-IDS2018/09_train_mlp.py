#!/usr/bin/env python3
"""
OpenIDSBench - CSE-CIC-IDS2018 - Step 09: MLP

Definitive predictive experiment with resumable checkpoints.

Frozen MLP design reused from previous OpenIDSBench datasets:
- architectures: (128,), (128,64), (256,128)
- alpha: 1e-4, 1e-3
- learning_rate_init: 1e-3, 5e-4
- sample_weight_mode: none, balanced
- solver: adam
- activation: relu
- batch_size: 512
- max_iter: 200
- early_stopping: True
- validation_fraction: 0.10
- n_iter_no_change: 10
- tol: 1e-4
- HPO seed: 0
- final seeds: [0, 42, 1337, 2026, 9999]
- primary selection metric: MCC
- threshold: 0.5 (not tuned)

Scaling:
- Reuse Step-04 scaled matrices if present.
- Otherwise reconstruct StandardScaler strictly from the TRAIN matrix of each
  protocol/phase and cache transformed float32 matrices under results/MLP.
- OOD/test are never used to fit scaling parameters.

Checkpoints:
- after every completed HPO configuration;
- after every completed final seed;
- rerunning resumes from completed checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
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
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

DATASET = "CSE-CIC-IDS2018"
MODEL = "MLP"

ARCHITECTURES = [(128,), (128, 64), (256, 128)]
ALPHAS = [1e-4, 1e-3]
LEARNING_RATES = [1e-3, 5e-4]
WEIGHT_MODES = ["none", "balanced"]

SOLVER = "adam"
ACTIVATION = "relu"
BATCH_SIZE = 512
MAX_ITER = 200
EARLY_STOPPING = True
VALIDATION_FRACTION = 0.10
N_ITER_NO_CHANGE = 10
TOL = 1e-4

HPO_SEED = 0
FINAL_SEEDS = [0, 42, 1337, 2026, 9999]
THRESHOLD = 0.5
DEFAULT_CHUNK_SIZE = 250_000
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]


def project_root() -> Path:
    p = Path(__file__).resolve().parents[2]
    if (p / "datasets").exists():
        return p
    c = Path.cwd().resolve()
    if (c / "datasets").exists():
        return c
    raise RuntimeError("Could not locate OpenIDSBench project root.")


def setup_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cse_mlp")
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
        "step": "09_train_mlp",
        "model": MODEL,
        "sklearn_version": sklearn.__version__,
        "architectures": [list(a) for a in ARCHITECTURES],
        "alpha_grid": ALPHAS,
        "learning_rate_init_grid": LEARNING_RATES,
        "sample_weight_mode_grid": WEIGHT_MODES,
        "solver": SOLVER,
        "activation": ACTIVATION,
        "batch_size": BATCH_SIZE,
        "max_iter": MAX_ITER,
        "early_stopping": EARLY_STOPPING,
        "validation_fraction": VALIDATION_FRACTION,
        "n_iter_no_change": N_ITER_NO_CHANGE,
        "tol": TOL,
        "hpo_seed": HPO_SEED,
        "final_seeds": FINAL_SEEDS,
        "threshold": THRESHOLD,
        "selection_metric": "MCC",
    }


def verify_or_write_config(path: Path):
    cfg = frozen_config()
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != cfg:
            raise RuntimeError(
                f"Existing frozen configuration differs from this script: {path}"
            )
    else:
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_xy_unscaled(phase_dir: Path, split: str):
    X = np.load(phase_dir / f"X_{split}.npy", mmap_mode="r")
    y = np.load(phase_dir / f"y_{split}.npy", mmap_mode="r")
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise RuntimeError(f"Invalid shapes for {phase_dir}/{split}")
    return X, y


def existing_scaled_path(phase_dir: Path, split: str) -> Path | None:
    candidates = [
        phase_dir / "scaled" / f"X_{split}.npy",
        phase_dir / f"X_{split}_scaled.npy",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def source_signature(path: Path) -> dict:
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def create_scaled_cache(
    phase_dir: Path,
    cache_dir: Path,
    splits: list[str],
    chunk_size: int,
    logger: logging.Logger,
    protocol: str,
    phase_name: str,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "scaling_manifest.json"

    train_path = phase_dir / "X_train.npy"
    train = np.load(train_path, mmap_mode="r")

    expected_meta = {
        "protocol": protocol,
        "phase": phase_name,
        "fit_split": "train",
        "train_source": source_signature(train_path),
        "train_shape": list(train.shape),
        "dtype_output": "float32",
        "standard_scaler": {
            "with_mean": True,
            "with_std": True,
        },
        "splits": splits,
    }

    ready = meta_path.exists()
    if ready:
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            ready = old == expected_meta
        except Exception:
            ready = False

    if ready:
        ready = all((cache_dir / f"X_{s}.npy").exists() for s in splits)

    if ready:
        logger.info(
            "%s | %s | reusing deterministic scaled cache",
            protocol, phase_name
        )
        return

    logger.info(
        "%s | %s | building scaled cache from TRAIN only",
        protocol, phase_name
    )

    scaler = StandardScaler(copy=False)
    for a in range(0, train.shape[0], chunk_size):
        b = min(a + chunk_size, train.shape[0])
        scaler.partial_fit(np.asarray(train[a:b], dtype=np.float32))

    np.save(cache_dir / "scaler_mean.npy", scaler.mean_)
    np.save(cache_dir / "scaler_scale.npy", scaler.scale_)
    np.save(cache_dir / "scaler_var.npy", scaler.var_)

    mean = scaler.mean_.astype(np.float64, copy=False)
    scale = scaler.scale_.astype(np.float64, copy=False)

    for split in splits:
        src = np.load(phase_dir / f"X_{split}.npy", mmap_mode="r")
        dst_path = cache_dir / f"X_{split}.npy"
        dst = np.lib.format.open_memmap(
            dst_path,
            mode="w+",
            dtype=np.float32,
            shape=src.shape,
        )

        for a in range(0, src.shape[0], chunk_size):
            b = min(a + chunk_size, src.shape[0])
            block = np.asarray(src[a:b], dtype=np.float64)
            block = (block - mean) / scale
            dst[a:b] = block.astype(np.float32, copy=False)

        dst.flush()
        del dst, src
        gc.collect()

    meta_path.write_text(
        json.dumps(expected_meta, indent=2),
        encoding="utf-8",
    )
    del train
    gc.collect()


def resolve_scaled_arrays(
    phase_dir: Path,
    cache_dir: Path,
    splits: list[str],
    chunk_size: int,
    logger: logging.Logger,
    protocol: str,
    phase_name: str,
):
    existing = {s: existing_scaled_path(phase_dir, s) for s in splits}

    if all(existing[s] is not None for s in splits):
        logger.info(
            "%s | %s | using Step-04 scaled matrices",
            protocol, phase_name
        )
        return {s: existing[s] for s in splits}

    create_scaled_cache(
        phase_dir=phase_dir,
        cache_dir=cache_dir,
        splits=splits,
        chunk_size=chunk_size,
        logger=logger,
        protocol=protocol,
        phase_name=phase_name,
    )
    return {s: cache_dir / f"X_{s}.npy" for s in splits}


def load_scaled_xy(x_path: Path, y_path: Path):
    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise RuntimeError(f"Invalid X/y pair: {x_path}, {y_path}")
    n = min(10000, X.shape[0])
    if not np.isfinite(X[:n]).all():
        raise RuntimeError(f"Non-finite values in scaled array: {x_path}")
    return X, y


def arch_label(arch) -> str:
    return "-".join(str(v) for v in arch)


def arch_from_label(label: str) -> tuple[int, ...]:
    return tuple(int(v) for v in str(label).split("-"))


def build_model(seed, arch, alpha, learning_rate_init):
    return MLPClassifier(
        hidden_layer_sizes=tuple(arch),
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


def fit_model(model, X, y, weight_mode):
    if weight_mode == "balanced":
        weights = compute_sample_weight(
            class_weight="balanced",
            y=np.asarray(y),
        ).astype(np.float32, copy=False)
        model.fit(X, y, sample_weight=weights)
        del weights
    else:
        model.fit(X, y)


def predict_scores_chunked(model, X, chunk_size):
    scores = np.empty(X.shape[0], dtype=np.float64)
    for a in range(0, X.shape[0], chunk_size):
        b = min(a + chunk_size, X.shape[0])
        scores[a:b] = model.predict_proba(X[a:b])[:, 1]
    return scores


def compute_metrics(y_true, scores):
    y = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= THRESHOLD).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr = fp / (tn + fp) if (tn + fp) else np.nan
    fnr = fn / (fn + tp) if (fn + tp) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    try:
        roc = roc_auc_score(y, scores)
    except ValueError:
        roc = np.nan
    try:
        ap = average_precision_score(y, scores)
    except ValueError:
        ap = np.nan

    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "roc_auc": roc,
        "pr_auc": ap,
        "average_precision": ap,
        "fpr": fpr,
        "fnr": fnr,
        "threshold": THRESHOLD,
    }


def complexity(model):
    weight_params = sum(int(w.size) for w in model.coefs_)
    bias_params = sum(int(b.size) for b in model.intercepts_)
    return {
        "n_layers": int(model.n_layers_),
        "n_hidden_layers": int(len(model.hidden_layer_sizes)),
        "hidden_neurons_total": int(sum(model.hidden_layer_sizes)),
        "weight_parameters": weight_params,
        "bias_parameters": bias_params,
        "trainable_parameters": weight_params + bias_params,
        "n_iter": int(model.n_iter_),
        "final_loss": float(model.loss_),
        "converged_before_max_iter": bool(model.n_iter_ < MAX_ITER),
    }


def append_checkpoint(path: Path, row: dict):
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def hpo_key_from_row(r):
    return (
        str(r["architecture"]),
        float(r["alpha"]),
        float(r["learning_rate_init"]),
        str(r["sample_weight_mode"]),
    )


def selection_phase(
    protocol, pre_dir, results_dir, protocol_dir, logger, chunk_size
):
    phase_dir = pre_dir / protocol / "selection"
    cache_dir = results_dir / "scaled_cache" / protocol / "selection"

    scaled = resolve_scaled_arrays(
        phase_dir,
        cache_dir,
        ["train", "validation"],
        chunk_size,
        logger,
        protocol,
        "selection",
    )

    Xtr, ytr = load_scaled_xy(
        scaled["train"], phase_dir / "y_train.npy"
    )
    Xv, yv = load_scaled_xy(
        scaled["validation"], phase_dir / "y_validation.npy"
    )

    logger.info(
        "%s | selection train=%s validation=%s",
        protocol, Xtr.shape, Xv.shape
    )

    checkpoint = protocol_dir / "hpo_checkpoint.csv"
    completed = set()
    if checkpoint.exists():
        done = pd.read_csv(checkpoint, keep_default_na=False)
        completed = {hpo_key_from_row(r) for _, r in done.iterrows()}
        logger.info(
            "%s | resuming HPO: %d/24 completed",
            protocol, len(completed)
        )

    hpo_id = 0
    for arch in ARCHITECTURES:
        for alpha in ALPHAS:
            for lr in LEARNING_RATES:
                for weight_mode in WEIGHT_MODES:
                    hpo_id += 1
                    key = (arch_label(arch), float(alpha), float(lr), weight_mode)

                    if key in completed:
                        logger.info(
                            "%s | HPO %02d/24 | SKIP completed",
                            protocol, hpo_id
                        )
                        continue

                    logger.info(
                        "%s | HPO %02d/24 | arch=%s alpha=%g lr=%g weights=%s",
                        protocol, hpo_id, arch_label(arch),
                        alpha, lr, weight_mode
                    )

                    model = build_model(
                        HPO_SEED, arch, alpha, lr
                    )

                    caught_convergence = False
                    t0 = time.perf_counter()
                    with warnings.catch_warnings(record=True) as wrn:
                        warnings.simplefilter("always", ConvergenceWarning)
                        fit_model(model, Xtr, ytr, weight_mode)
                        caught_convergence = any(
                            issubclass(w.category, ConvergenceWarning)
                            for w in wrn
                        )
                    fit_s = time.perf_counter() - t0

                    scores = predict_scores_chunked(
                        model, Xv, chunk_size
                    )
                    m = compute_metrics(yv, scores)
                    comp = complexity(model)

                    row = {
                        "dataset": DATASET,
                        "model": MODEL,
                        "protocol": protocol,
                        "hpo_seed": HPO_SEED,
                        "architecture": arch_label(arch),
                        "alpha": alpha,
                        "learning_rate_init": lr,
                        "sample_weight_mode": weight_mode,
                        "batch_size": BATCH_SIZE,
                        "n_train": Xtr.shape[0],
                        "n_validation": Xv.shape[0],
                        "n_features": Xtr.shape[1],
                        "fit_time_s_trace": fit_s,
                        "convergence_warning": caught_convergence,
                        **comp,
                        **m,
                    }
                    append_checkpoint(checkpoint, row)
                    completed.add(key)

                    logger.info(
                        "%s | HPO %02d | MCC=%.6f F1=%.6f "
                        "recall=%.6f FPR=%.6f FNR=%.6f "
                        "iter=%d params=%d | checkpoint saved",
                        protocol, hpo_id,
                        m["mcc"], m["f1"], m["recall"],
                        m["fpr"], m["fnr"],
                        comp["n_iter"], comp["trainable_parameters"],
                    )

                    del model, scores
                    gc.collect()

    del Xtr, ytr, Xv, yv
    gc.collect()

    hpo = pd.read_csv(checkpoint, keep_default_na=False)
    if len(hpo) != 24:
        raise RuntimeError(
            f"{protocol}: expected 24 HPO rows, found {len(hpo)}"
        )

    tmp = hpo.copy()
    for c in ["mcc", "f1", "fnr", "fpr", "trainable_parameters"]:
        tmp[c] = pd.to_numeric(tmp[c])

    tmp = tmp.sort_values(
        ["mcc", "f1", "fnr", "fpr", "trainable_parameters"],
        ascending=[False, False, True, True, True],
        kind="stable",
    )
    best = tmp.iloc[0].to_dict()

    logger.info(
        "%s | SELECTED | arch=%s alpha=%s lr=%s weights=%s "
        "| validation MCC=%.6f",
        protocol, best["architecture"], best["alpha"],
        best["learning_rate_init"], best["sample_weight_mode"],
        float(best["mcc"])
    )

    (protocol_dir / "selected_hyperparameters.json").write_text(
        json.dumps({
            "dataset": DATASET,
            "model": MODEL,
            "protocol": protocol,
            "architecture": str(best["architecture"]),
            "hidden_layer_sizes": list(
                arch_from_label(best["architecture"])
            ),
            "alpha": float(best["alpha"]),
            "learning_rate_init":
                float(best["learning_rate_init"]),
            "sample_weight_mode":
                str(best["sample_weight_mode"]),
            "solver": SOLVER,
            "activation": ACTIVATION,
            "batch_size": BATCH_SIZE,
            "max_iter": MAX_ITER,
            "early_stopping": EARLY_STOPPING,
            "validation_fraction": VALIDATION_FRACTION,
            "n_iter_no_change": N_ITER_NO_CHANGE,
            "tol": TOL,
            "validation_mcc": float(best["mcc"]),
            "decision_threshold": THRESHOLD,
        }, indent=2),
        encoding="utf-8",
    )

    return hpo, best


def evaluate_split(
    model, x_path, y_path, pred_path, chunk_size
):
    X, y = load_scaled_xy(x_path, y_path)
    scores = predict_scores_chunked(model, X, chunk_size)
    m = compute_metrics(y, scores)
    pred = (scores >= THRESHOLD).astype(np.int8)

    np.savez_compressed(
        pred_path,
        y_true=np.asarray(y, dtype=np.int8),
        y_pred=pred,
        y_score=scores.astype(np.float32),
    )

    n = X.shape[0]
    del X, y, scores, pred
    gc.collect()
    return m, n


def seed_complete(path, seed):
    if not path.exists():
        return False
    df = pd.read_csv(path, keep_default_na=False)
    return int(seed) in set(
        pd.to_numeric(df["seed"]).astype(int).tolist()
    )


def final_seeds_phase(
    protocol, pre_dir, results_dir, protocol_dir,
    pred_dir, model_dir, best, logger, chunk_size
):
    phase_dir = pre_dir / protocol / "final"
    splits = ["train", "test"]
    if protocol != "P1_random":
        splits.insert(1, "ood")

    cache_dir = results_dir / "scaled_cache" / protocol / "final"
    scaled = resolve_scaled_arrays(
        phase_dir,
        cache_dir,
        splits,
        chunk_size,
        logger,
        protocol,
        "final",
    )

    checkpoint = protocol_dir / "final_seed_checkpoint.csv"

    arch = arch_from_label(best["architecture"])
    alpha = float(best["alpha"])
    lr = float(best["learning_rate_init"])
    weight_mode = str(best["sample_weight_mode"])

    for seed in FINAL_SEEDS:
        if seed_complete(checkpoint, seed):
            logger.info(
                "%s | final seed=%d | SKIP completed",
                protocol, seed
            )
            continue

        Xtr, ytr = load_scaled_xy(
            scaled["train"], phase_dir / "y_train.npy"
        )
        model = build_model(seed, arch, alpha, lr)

        logger.info(
            "%s | final seed=%d | refit n=%d features=%d",
            protocol, seed, Xtr.shape[0], Xtr.shape[1]
        )

        caught_convergence = False
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as wrn:
            warnings.simplefilter("always", ConvergenceWarning)
            fit_model(model, Xtr, ytr, weight_mode)
            caught_convergence = any(
                issubclass(w.category, ConvergenceWarning)
                for w in wrn
            )
        fit_s = time.perf_counter() - t0

        comp = complexity(model)
        n_final_fit = Xtr.shape[0]
        n_features = Xtr.shape[1]
        del Xtr, ytr
        gc.collect()

        model_path = model_dir / f"{protocol}_seed{seed}.joblib"
        joblib.dump(model, model_path, compress=3)

        row = {
            "dataset": DATASET,
            "model": MODEL,
            "protocol": protocol,
            "seed": seed,
            "architecture": arch_label(arch),
            "alpha": alpha,
            "learning_rate_init": lr,
            "sample_weight_mode": weight_mode,
            "batch_size": BATCH_SIZE,
            "n_final_fit": n_final_fit,
            "n_features": n_features,
            "fit_time_s_trace": fit_s,
            "convergence_warning": caught_convergence,
            "model_size_mb":
                model_path.stat().st_size / (1024.0 ** 2),
            **comp,
        }

        if protocol != "P1_random":
            om, on = evaluate_split(
                model,
                scaled["ood"],
                phase_dir / "y_ood.npy",
                pred_dir / f"{protocol}_seed{seed}_ood_predictions.npz",
                chunk_size,
            )
            row.update({
                "ood_n": on,
                **{f"ood_{k}": v for k, v in om.items()},
            })
            logger.info(
                "%s | seed=%d | OOD MCC=%.6f recall=%.6f "
                "FPR=%.6f FNR=%.6f",
                protocol, seed,
                om["mcc"], om["recall"], om["fpr"], om["fnr"]
            )

        tm, tn = evaluate_split(
            model,
            scaled["test"],
            phase_dir / "y_test.npy",
            pred_dir / f"{protocol}_seed{seed}_test_predictions.npz",
            chunk_size,
        )
        row.update({
            "test_n": tn,
            **{f"test_{k}": v for k, v in tm.items()},
        })

        append_checkpoint(checkpoint, row)

        logger.info(
            "%s | seed=%d | TEST MCC=%.6f F1=%.6f "
            "recall=%.6f FPR=%.6f FNR=%.6f "
            "iter=%d | checkpoint saved",
            protocol, seed,
            tm["mcc"], tm["f1"], tm["recall"],
            tm["fpr"], tm["fnr"], comp["n_iter"]
        )

        del model
        gc.collect()

    df = pd.read_csv(checkpoint, keep_default_na=False)
    seeds_found = sorted(
        pd.to_numeric(df["seed"]).astype(int).unique().tolist()
    )
    if seeds_found != sorted(FINAL_SEEDS):
        raise RuntimeError(
            f"{protocol}: incomplete final seeds {seeds_found}"
        )
    return df


METRICS = [
    "accuracy", "precision", "recall", "specificity",
    "f1", "mcc", "balanced_accuracy", "roc_auc",
    "pr_auc", "average_precision", "fpr", "fnr",
]


def mean_ci95(vals):
    x = np.asarray(vals, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    if n <= 1:
        return mean, 0.0, mean, mean
    std = float(np.std(x, ddof=1))
    half = float(
        student_t.ppf(0.975, df=n - 1)
        * std / math.sqrt(n)
    )
    return mean, std, mean - half, mean + half


def aggregate(protocol, df, prefix):
    row = {
        "dataset": DATASET,
        "model": MODEL,
        "protocol": protocol,
        "n_seeds": len(df),
    }
    for m in METRICS:
        mean, std, lo, hi = mean_ci95(
            pd.to_numeric(df[f"{prefix}_{m}"])
        )
        row[f"{m}_mean"] = mean
        row[f"{m}_std"] = std
        row[f"{m}_ci95_low"] = lo
        row[f"{m}_ci95_high"] = hi
    return row


def complexity_aggregate(protocol, df):
    row = {
        "dataset": DATASET,
        "model": MODEL,
        "protocol": protocol,
        "n_seeds": len(df),
        "n_input_features": int(df["n_features"].iloc[0]),
        "architecture": str(df["architecture"].iloc[0]),
    }
    cols = [
        "n_layers", "n_hidden_layers",
        "hidden_neurons_total", "weight_parameters",
        "bias_parameters", "trainable_parameters",
        "n_iter", "final_loss", "model_size_mb",
    ]
    for c in cols:
        v = pd.to_numeric(df[c])
        row[f"{c}_mean"] = float(v.mean())
        row[f"{c}_std"] = float(v.std(ddof=1))

    row["converged_before_max_iter_all"] = bool(
        pd.Series(df["converged_before_max_iter"])
        .astype(str).str.lower().eq("true").all()
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )
    args = ap.parse_args()

    root = project_root()
    ds = root / "datasets" / DATASET
    pre = ds / "preprocessed"
    res = ds / "results" / "MLP"
    pred = res / "predictions"
    model_dir = res / "models"
    log = root / "logs" / DATASET / "09_train_mlp.log"

    res.mkdir(parents=True, exist_ok=True)
    pred.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    step04 = pre / "preprocessing_summary.txt"
    if "STEP04_OK=True" not in step04.read_text(encoding="utf-8"):
        raise RuntimeError("Step 04 is not closed.")

    verify_or_write_config(res / "frozen_run_config.json")
    logger = setup_logging(log)

    logger.info("=" * 78)
    logger.info(
        "Starting/resuming CSE-CIC-IDS2018 MLP benchmark"
    )
    logger.info(
        "sklearn=%s | HPO seed=%d | final seeds=%s",
        sklearn.__version__, HPO_SEED, FINAL_SEEDS
    )
    logger.info(
        "solver=%s activation=%s batch_size=%d max_iter=%d "
        "early_stopping=%s",
        SOLVER, ACTIVATION, BATCH_SIZE, MAX_ITER, EARLY_STOPPING
    )

    wall0 = time.perf_counter()

    all_hpo = []
    selected_rows = []
    all_seed = []
    test_rows = []
    ood_rows = []
    complexity_rows = []
    drop_rows = []

    for protocol in PROTOCOLS:
        protocol_dir = res / protocol
        protocol_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Protocol: %s", protocol)

        hpo, best = selection_phase(
            protocol, pre, res, protocol_dir,
            logger, args.chunk_size
        )
        all_hpo.append(hpo)

        selected_rows.append({
            "dataset": DATASET,
            "model": MODEL,
            "protocol": protocol,
            "hpo_seed": HPO_SEED,
            "architecture": str(best["architecture"]),
            "alpha": float(best["alpha"]),
            "learning_rate_init":
                float(best["learning_rate_init"]),
            "sample_weight_mode":
                str(best["sample_weight_mode"]),
            "batch_size": BATCH_SIZE,
            "validation_mcc": float(best["mcc"]),
            "validation_f1": float(best["f1"]),
            "validation_precision": float(best["precision"]),
            "validation_recall": float(best["recall"]),
            "validation_fpr": float(best["fpr"]),
            "validation_fnr": float(best["fnr"]),
            "validation_roc_auc": float(best["roc_auc"]),
            "validation_pr_auc": float(best["pr_auc"]),
            "validation_n_iter": int(best["n_iter"]),
            "validation_trainable_parameters":
                int(best["trainable_parameters"]),
            "decision_threshold": THRESHOLD,
        })

        sdf = final_seeds_phase(
            protocol, pre, res, protocol_dir,
            pred, model_dir, best, logger,
            args.chunk_size
        )
        all_seed.append(sdf)

        ta = aggregate(protocol, sdf, "test")
        test_rows.append(ta)
        complexity_rows.append(
            complexity_aggregate(protocol, sdf)
        )

        if protocol != "P1_random":
            oa = aggregate(protocol, sdf, "ood")
            ood_rows.append(oa)
            ood_mcc = oa["mcc_mean"]
        else:
            ood_mcc = np.nan

        drop_rows.append({
            "protocol": protocol,
            "selection_mcc_seed0": float(best["mcc"]),
            "ood_validation_mcc_mean": ood_mcc,
            "test_mcc_mean": ta["mcc_mean"],
            "selection_minus_test_mcc":
                float(best["mcc"]) - ta["mcc_mean"],
            "ood_validation_minus_test_mcc":
                (
                    ood_mcc - ta["mcc_mean"]
                    if protocol != "P1_random"
                    else np.nan
                ),
        })

    hpo_all = pd.concat(all_hpo, ignore_index=True)
    selected = pd.DataFrame(selected_rows)
    seeds = pd.concat(all_seed, ignore_index=True)
    test = pd.DataFrame(test_rows)
    ood = pd.DataFrame(ood_rows)
    comp = pd.DataFrame(complexity_rows)
    drop = pd.DataFrame(drop_rows)

    hpo_all.to_csv(
        res / "validation_search_results.csv", index=False
    )
    selected.to_csv(
        res / "selected_hyperparameters.csv", index=False
    )
    seeds.to_csv(
        res / "seed_results.csv", index=False
    )
    test.to_csv(
        res / "aggregate_results.csv", index=False
    )
    ood.to_csv(
        res / "ood_aggregate_results.csv", index=False
    )
    comp.to_csv(
        res / "complexity_summary.csv", index=False
    )
    drop.to_csv(
        res / "selection_to_test_drop.csv", index=False
    )

    elapsed = time.perf_counter() - wall0

    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 09 MLP",
        "=" * 78,
        f"sklearn_version={sklearn.__version__}",
        f"HPO seed={HPO_SEED}",
        f"Final seeds={FINAL_SEEDS}",
        f"solver={SOLVER}",
        f"activation={ACTIVATION}",
        f"batch_size={BATCH_SIZE}",
        f"max_iter={MAX_ITER}",
        f"early_stopping={EARLY_STOPPING}",
        f"validation_fraction={VALIDATION_FRACTION}",
        "HPO checkpoints: enabled after every configuration",
        "Final-seed checkpoints: enabled after every seed",
        "Scaling: Step-04 scaled matrices reused when available; "
        "otherwise reconstructed from TRAIN only and cached.",
        "OOD: diagnostic only for P2/P3; never used for HPO or scaling.",
        "",
    ]

    for _, s in selected.iterrows():
        a = test.loc[test.protocol == s.protocol].iloc[0]
        lines.append(
            f"{s.protocol}: arch={s.architecture}, "
            f"alpha={s.alpha}, lr={s.learning_rate_init}, "
            f"weights={s.sample_weight_mode}, "
            f"selection_MCC(seed0)={s.validation_mcc:.6f}, "
            f"test_MCC(mean)={a.mcc_mean:.6f}, "
            f"CI95=[{a.mcc_ci95_low:.6f}, {a.mcc_ci95_high:.6f}], "
            f"Recall={a.recall_mean:.6f}, "
            f"FPR={a.fpr_mean:.6f}, FNR={a.fnr_mean:.6f}"
        )

    lines += ["", "OOD DIAGNOSTIC (mean over final seeds)"]
    for _, r in ood.iterrows():
        lines.append(
            f"{r.protocol}: MCC={r.mcc_mean:.6f}, "
            f"Recall={r.recall_mean:.6f}, "
            f"FPR={r.fpr_mean:.6f}, "
            f"FNR={r.fnr_mean:.6f}"
        )

    lines += [
        "",
        "NOTE:",
        "- pr_auc is computed with sklearn.average_precision_score.",
        "- Threshold is fixed at 0.5 and is not tuned.",
        "- Predictive trace timings are not the final operational benchmark.",
        "- P2/P3 selection-to-test differences reflect source/day/"
        "attack-family shift, not pure IID generalization gaps.",
        "",
        f"Current invocation wall time seconds: {elapsed:.3f}",
        "STEP09_MLP_OK=True",
    ]

    (res / "mlp_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    logger.info("MLP experiment completed successfully.")
    logger.info(
        "Current invocation wall time: %.3f s", elapsed
    )

    print("MLP - selected hyperparameters")
    print(selected.to_string(index=False))
    print()
    print("MLP - final 5-seed aggregate test results")
    print(
        test[[
            "protocol", "mcc_mean", "mcc_std",
            "mcc_ci95_low", "mcc_ci95_high",
            "f1_mean", "precision_mean", "recall_mean",
            "roc_auc_mean", "average_precision_mean",
            "fpr_mean", "fnr_mean",
        ]].to_string(index=False)
    )
    print()
    print("STEP09_MLP_OK=True")


if __name__ == "__main__":
    main()
