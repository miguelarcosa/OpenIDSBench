#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 11: Definitive operational benchmark.

Design
------
- Fresh OS process per model x protocol x phase (training / inference).
- Thread counts forced to 1 for comparability.
- Preprocessing is excluded from training time.
- Training uses the frozen selected hyperparameters and seed 0.
- P1 final training source: train + frozen validation.
- P2/P3 final training source: all Monday-Wednesday train.
- Inference uses the already frozen predictive seed-0 artifact and model.predict().
- Predictive consistency is verified against the frozen test MCC before inference metrics are accepted.
- Single-record latency is measured separately from batch throughput.
- Batch throughput is measured for batch sizes 32, 256, 1024, and full test.
- Warm-up precedes timing.
- RSS is process memory footprint; delta from baseline is also recorded.

Outputs
-------
datasets/CICIDS2017/results/operational/
    raw/*.json
    operational_training.csv
    operational_inference_batches.csv
    operational_summary.csv
    predictive_consistency.csv
    pareto_input.csv
    operational_summary.txt

Paper artifacts
---------------
paper/latex/tables/
    table_cicids_operational_definitive.tex
paper/latex/figures/
    fig_cicids_operational_latency.tex
    fig_cicids_operational_training.tex
paper/figure_data/
    fig_cicids_operational_definitive.csv
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


DATASET = "CICIDS2017"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
SEED = 0

SINGLE_RECORD_REPEATS = 300
BATCH_REPEATS = {
    32: 30,
    256: 20,
    1024: 10,
}
FULL_REPEATS = 5

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd

    raise RuntimeError("Could not locate OpenIDSBench project root.")


class RSSMonitor:
    def __init__(self, interval_s: float = 0.01):
        import psutil

        self.psutil = psutil
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.start_rss = 0
        self.peak_rss = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        while not self._stop.is_set():
            try:
                rss = self.process.memory_info().rss
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self.start_rss = self.process.memory_info().rss
        self.peak_rss = self.start_rss
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._sample,
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)

        end_rss = self.process.memory_info().rss

        return {
            "rss_start_mb": self.start_rss / (1024.0 ** 2),
            "rss_end_mb": end_rss / (1024.0 ** 2),
            "peak_rss_mb": self.peak_rss / (1024.0 ** 2),
            "delta_peak_rss_mb": (
                self.peak_rss - self.start_rss
            ) / (1024.0 ** 2),
        }


def set_single_thread_env():
    for key, value in THREAD_ENV.items():
        os.environ[key] = value


def heavy_imports():
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    import xgboost
    from sklearn.metrics import matthews_corrcoef, confusion_matrix
    from sklearn.utils.class_weight import compute_sample_weight
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier

    return {
        "joblib": joblib,
        "np": np,
        "pd": pd,
        "sklearn": sklearn,
        "xgboost": xgboost,
        "matthews_corrcoef": matthews_corrcoef,
        "confusion_matrix": confusion_matrix,
        "compute_sample_weight": compute_sample_weight,
        "LogisticRegression": LogisticRegression,
        "DecisionTreeClassifier": DecisionTreeClassifier,
        "RandomForestClassifier": RandomForestClassifier,
        "MLPClassifier": MLPClassifier,
        "XGBClassifier": XGBClassifier,
    }


def representation_for(model: str) -> str:
    if model in {"LR", "MLP"}:
        return "scaled"
    return "unscaled"


def load_arrays(root: Path, model: str, protocol: str, phase: str, h):
    np = h["np"]

    p = root / "datasets" / DATASET / "preprocessed" / protocol
    rep = representation_for(model)

    arrays = {}

    if phase == "training":
        arrays["X_train"] = np.load(
            p / rep / "X_train.npy",
            mmap_mode="r",
        )
        arrays["y_train"] = np.load(
            p / "y_train.npy",
            mmap_mode="r",
        )

        if protocol == "P1_random":
            arrays["X_validation"] = np.load(
                p / rep / "X_validation.npy",
                mmap_mode="r",
            )
            arrays["y_validation"] = np.load(
                p / "y_validation.npy",
                mmap_mode="r",
            )

    elif phase == "inference":
        arrays["X_test"] = np.load(
            p / rep / "X_test.npy",
            mmap_mode="r",
        )
        arrays["y_test"] = np.load(
            p / "y_test.npy",
            mmap_mode="r",
        )

    else:
        raise ValueError(phase)

    return arrays


def selected_config_path(root: Path, model: str, protocol: str) -> Path:
    return (
        root
        / "datasets"
        / DATASET
        / "results"
        / model
        / protocol
        / "selected_hyperparameters.json"
    )


def load_selected_config(root: Path, model: str, protocol: str) -> dict:
    path = selected_config_path(root, model, protocol)

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(path.read_text(encoding="utf-8"))


def build_fresh_model(model: str, cfg: dict, h):
    if model == "LR":
        return h["LogisticRegression"](
            C=float(cfg["C"]),
            class_weight=cfg.get("class_weight"),
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            tol=1e-4,
            random_state=SEED,
        )

    if model == "DT":
        return h["DecisionTreeClassifier"](
            criterion=cfg["criterion"],
            max_depth=cfg.get("max_depth"),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            class_weight=cfg.get("class_weight"),
            random_state=SEED,
        )

    if model == "RF":
        return h["RandomForestClassifier"](
            n_estimators=int(cfg["n_estimators"]),
            criterion=cfg.get("criterion", "gini"),
            max_depth=cfg.get("max_depth"),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features=cfg["max_features"],
            class_weight=cfg.get("class_weight"),
            bootstrap=bool(cfg.get("bootstrap", True)),
            random_state=SEED,
            n_jobs=1,
        )

    if model == "XGB":
        return h["XGBClassifier"](
            n_estimators=int(cfg["n_estimators"]),
            learning_rate=float(cfg["learning_rate"]),
            max_depth=int(cfg["max_depth"]),
            min_child_weight=float(cfg["min_child_weight"]),
            subsample=float(cfg["subsample"]),
            colsample_bytree=float(cfg["colsample_bytree"]),
            scale_pos_weight=float(cfg["scale_pos_weight"]),
            objective=cfg.get("objective", "binary:logistic"),
            eval_metric=cfg.get("eval_metric", "logloss"),
            tree_method=cfg.get("tree_method", "hist"),
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        )

    if model == "MLP":
        hidden = tuple(
            int(v)
            for v in cfg["hidden_layer_sizes"]
        )

        return h["MLPClassifier"](
            hidden_layer_sizes=hidden,
            activation=cfg.get("activation", "relu"),
            solver=cfg.get("solver", "adam"),
            alpha=float(cfg["alpha"]),
            batch_size=int(cfg["batch_size"]),
            learning_rate=cfg.get("learning_rate", "constant"),
            learning_rate_init=float(cfg["learning_rate_init"]),
            max_iter=int(cfg["max_iter"]),
            shuffle=True,
            random_state=SEED,
            tol=float(cfg.get("tol", 1e-4)),
            early_stopping=bool(cfg.get("early_stopping", True)),
            validation_fraction=float(
                cfg.get("validation_fraction", 0.10)
            ),
            n_iter_no_change=int(
                cfg.get("n_iter_no_change", 10)
            ),
        )

    raise ValueError(model)


def training_data(arrays: dict, protocol: str, h):
    np = h["np"]

    if protocol == "P1_random":
        X = np.concatenate(
            [
                np.asarray(arrays["X_train"], dtype=np.float32),
                np.asarray(arrays["X_validation"], dtype=np.float32),
            ],
            axis=0,
        )
        y = np.concatenate(
            [
                np.asarray(arrays["y_train"], dtype=np.int8),
                np.asarray(arrays["y_validation"], dtype=np.int8),
            ],
            axis=0,
        )
        source = "train_plus_frozen_validation"
    else:
        X = arrays["X_train"]
        y = arrays["y_train"]
        source = "all_mon_wed_train"

    return X, y, source


def fit_with_optional_weights(
    model_name: str,
    model,
    X,
    y,
    cfg: dict,
    h,
):
    if (
        model_name == "MLP"
        and cfg.get("sample_weight_mode") == "balanced"
    ):
        weights = h["compute_sample_weight"](
            class_weight="balanced",
            y=h["np"].asarray(y),
        ).astype(h["np"].float32, copy=False)

        model.fit(
            X,
            y,
            sample_weight=weights,
        )
    else:
        model.fit(X, y)


def frozen_model_path(root: Path, model: str, protocol: str) -> Path:
    base = (
        root
        / "datasets"
        / DATASET
        / "artifacts"
        / "models"
        / model
        / protocol
    )

    if model in {"LR", "DT"}:
        path = base / "model.joblib"
    elif model in {"RF", "MLP"}:
        path = base / "model_seed0.joblib"
    elif model == "XGB":
        path = base / "model_seed0.json"
    else:
        raise ValueError(model)

    if not path.exists():
        raise FileNotFoundError(path)

    return path


def load_frozen_model(root: Path, model: str, protocol: str, h):
    path = frozen_model_path(root, model, protocol)

    if model in {"LR", "DT", "RF", "MLP"}:
        fitted = h["joblib"].load(path)

        if model == "RF":
            fitted.set_params(n_jobs=1)

    elif model == "XGB":
        fitted = h["XGBClassifier"]()
        fitted.load_model(path)
        try:
            fitted.set_params(n_jobs=1)
        except Exception:
            fitted.n_jobs = 1

    else:
        raise ValueError(model)

    return fitted, path


def reference_mcc(root: Path, model: str, protocol: str, h) -> float:
    pd = h["pd"]

    result_dir = (
        root
        / "datasets"
        / DATASET
        / "results"
        / model
        / protocol
    )

    if model in {"LR", "DT"}:
        path = result_dir / "test_metrics.csv"
    else:
        path = result_dir / "test_metrics_seed0.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    for col in ["mcc", "test_mcc"]:
        if col in df.columns:
            return float(df.iloc[0][col])

    raise KeyError(f"No MCC column in {path}")


def predict_labels(model, X):
    return model.predict(X)


def warmup(model, X, n=32):
    n = min(n, len(X))
    _ = predict_labels(model, X[:n])


def timed_predict(model, X):
    t0 = time.perf_counter()
    pred = predict_labels(model, X)
    elapsed = time.perf_counter() - t0
    return pred, elapsed


def classification_margin(model, X, np):
    """Return signed binary-class margin when available.

    A value of 0 denotes an observation exactly on the numerical decision
    boundary in the current execution environment.
    """
    if hasattr(model, "decision_function"):
        margin = np.asarray(model.decision_function(X), dtype=float)
        if margin.ndim == 1:
            return margin

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1] - 0.5

    return None


def validate_predictive_consistency(model, X, y, pred, expected_mcc, h):
    """Validate frozen predictive equivalence under single-thread execution.

    Exact MCC equality is preferred. If it fails, a result is accepted only
    when flipping ONE observation that is numerically exactly on the current
    binary decision boundary reproduces the frozen reference MCC. This is
    recorded as boundary_equivalent, never silently treated as exact.
    """
    np = h["np"]
    measured_mcc = float(h["matthews_corrcoef"](y, pred))
    abs_mcc_diff = abs(measured_mcc - expected_mcc)

    tn, fp, fn, tp = h["confusion_matrix"](y, pred, labels=[0, 1]).ravel()

    result = {
        "measured_mcc": measured_mcc,
        "abs_mcc_diff": abs_mcc_diff,
        "predictive_consistent": False,
        "consistency_status": "failed",
        "boundary_epsilon": 1e-12,
        "boundary_count": 0,
        "boundary_flip_index": None,
        "boundary_flip_label_from": None,
        "boundary_flip_label_to": None,
        "boundary_flip_mcc": None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if abs_mcc_diff <= 1e-12:
        result["predictive_consistent"] = True
        result["consistency_status"] = "exact_match"
        return result

    margin = classification_margin(model, X, np)
    if margin is None:
        return result

    boundary_idx = np.flatnonzero(np.abs(margin) <= result["boundary_epsilon"])
    result["boundary_count"] = int(len(boundary_idx))

    # Keep the rule deliberately strict: only a single-label flip on a point
    # exactly at the numerical boundary may explain the discrepancy.
    for idx in boundary_idx:
        alt_pred = np.asarray(pred, dtype=np.int8).copy()
        old_label = int(alt_pred[idx])
        new_label = 1 - old_label
        alt_pred[idx] = new_label
        alt_mcc = float(h["matthews_corrcoef"](y, alt_pred))

        if abs(alt_mcc - expected_mcc) <= 1e-12:
            result["predictive_consistent"] = True
            result["consistency_status"] = "boundary_equivalent"
            result["boundary_flip_index"] = int(idx)
            result["boundary_flip_label_from"] = old_label
            result["boundary_flip_label_to"] = new_label
            result["boundary_flip_mcc"] = alt_mcc
            return result

    return result


def worker_training(args):
    set_single_thread_env()
    h = heavy_imports()
    np = h["np"]

    root = project_root()
    cfg = load_selected_config(
        root,
        args.model,
        args.protocol,
    )

    arrays = load_arrays(
        root,
        args.model,
        args.protocol,
        "training",
        h,
    )

    X, y, source = training_data(
        arrays,
        args.protocol,
        h,
    )

    model = build_fresh_model(
        args.model,
        cfg,
        h,
    )

    gc.collect()

    monitor = RSSMonitor().start()
    cpu0 = time.process_time()
    wall0 = time.perf_counter()

    fit_with_optional_weights(
        args.model,
        model,
        X,
        y,
        cfg,
        h,
    )

    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    memory = monitor.stop()

    result = {
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "training",
        "seed": SEED,
        "threads": 1,
        "training_source": source,
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "training_wall_s": float(wall),
        "training_cpu_s": float(cpu),
        **memory,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scikit_learn_version": h["sklearn"].__version__,
        "xgboost_version": h["xgboost"].__version__,
    }

    Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )


def batch_timing(model, X, batch_size: int, repeats: int, np):
    n = len(X)

    if batch_size >= n:
        Xb = X
        effective = n
    else:
        Xb = X[:batch_size]
        effective = batch_size

    warmup(model, Xb)

    times = []

    for _ in range(repeats):
        _, elapsed = timed_predict(
            model,
            Xb,
        )
        times.append(elapsed)

    arr = np.asarray(
        times,
        dtype=float,
    )

    median_s = float(np.median(arr))

    return {
        "batch_size": (
            "full"
            if effective == n
            else str(effective)
        ),
        "effective_rows": int(effective),
        "repeats": int(repeats),
        "median_time_s": median_s,
        "mean_time_s": float(np.mean(arr)),
        "p95_time_s": float(np.percentile(arr, 95)),
        "throughput_rows_s": (
            float(effective / median_s)
            if median_s > 0
            else float("nan")
        ),
    }


def single_record_latency(model, X, repeats: int, np):
    if len(X) == 0:
        raise RuntimeError("Empty test set.")

    warmup(model, X[:1])

    times = []

    # Cycle deterministically through the first up-to-256 records
    pool = min(256, len(X))

    for i in range(repeats):
        idx = i % pool
        t0 = time.perf_counter()
        _ = predict_labels(
            model,
            X[idx:idx + 1],
        )
        times.append(
            time.perf_counter() - t0
        )

    arr = np.asarray(
        times,
        dtype=float,
    ) * 1e6

    return {
        "single_record_repeats": int(repeats),
        "single_record_latency_mean_us": float(np.mean(arr)),
        "single_record_latency_median_us": float(np.median(arr)),
        "single_record_latency_p95_us": float(np.percentile(arr, 95)),
    }


def worker_inference(args):
    set_single_thread_env()
    h = heavy_imports()
    np = h["np"]

    root = project_root()

    arrays = load_arrays(
        root,
        args.model,
        args.protocol,
        "inference",
        h,
    )

    X = arrays["X_test"]
    y = np.asarray(
        arrays["y_test"],
        dtype=np.int8,
    )

    model, model_path = load_frozen_model(
        root,
        args.model,
        args.protocol,
        h,
    )

    gc.collect()

    monitor = RSSMonitor().start()

    # First, predictive consistency on the full test set.
    pred, consistency_elapsed = timed_predict(
        model,
        X,
    )
    pred = np.asarray(pred, dtype=np.int8)

    expected_mcc = reference_mcc(
        root,
        args.model,
        args.protocol,
        h,
    )

    consistency = validate_predictive_consistency(
        model=model,
        X=X,
        y=y,
        pred=pred,
        expected_mcc=expected_mcc,
        h=h,
    )

    measured_mcc = consistency["measured_mcc"]
    abs_mcc_diff = consistency["abs_mcc_diff"]
    consistent = consistency["predictive_consistent"]

    if not consistent:
        monitor.stop()
        raise RuntimeError(
            f"Predictive consistency failed for {args.model}/{args.protocol}: "
            f"expected MCC={expected_mcc:.15f}, measured={measured_mcc:.15f}, "
            f"abs diff={abs_mcc_diff:.3e}, "
            f"boundary_count={consistency['boundary_count']}"
        )

    latency = single_record_latency(
        model,
        X,
        SINGLE_RECORD_REPEATS,
        np,
    )

    batch_rows = []

    for batch_size, repeats in BATCH_REPEATS.items():
        batch_rows.append(
            batch_timing(
                model,
                X,
                batch_size,
                repeats,
                np,
            )
        )

    batch_rows.append(
        batch_timing(
            model,
            X,
            len(X),
            FULL_REPEATS,
            np,
        )
    )

    memory = monitor.stop()

    result = {
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "inference",
        "seed": SEED,
        "threads": 1,
        "test_rows": int(len(y)),
        "features": int(X.shape[1]),
        "model_artifact": str(
            model_path.relative_to(root)
        ),
        "model_size_mb": (
            model_path.stat().st_size
            / (1024.0 ** 2)
        ),
        "expected_mcc": expected_mcc,
        "measured_mcc": measured_mcc,
        "abs_mcc_diff": abs_mcc_diff,
        "predictive_consistent": consistent,
        "consistency_status": consistency["consistency_status"],
        "boundary_epsilon": consistency["boundary_epsilon"],
        "boundary_count": consistency["boundary_count"],
        "boundary_flip_index": consistency["boundary_flip_index"],
        "boundary_flip_label_from": consistency["boundary_flip_label_from"],
        "boundary_flip_label_to": consistency["boundary_flip_label_to"],
        "boundary_flip_mcc": consistency["boundary_flip_mcc"],
        "tn": consistency["tn"],
        "fp": consistency["fp"],
        "fn": consistency["fn"],
        "tp": consistency["tp"],
        "consistency_full_test_s": consistency_elapsed,
        **latency,
        **memory,
        "batches": batch_rows,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scikit_learn_version": h["sklearn"].__version__,
        "xgboost_version": h["xgboost"].__version__,
    }

    Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )


def run_worker(
    script: Path,
    model: str,
    protocol: str,
    phase: str,
    output: Path,
):
    env = os.environ.copy()
    env.update(THREAD_ENV)

    cmd = [
        sys.executable,
        str(script),
        "--worker",
        phase,
        "--model",
        model,
        "--protocol",
        protocol,
        "--output",
        str(output),
    ]

    print(
        f"[{phase.upper():9s}] {model:3s} | {protocol}",
        flush=True,
    )

    subprocess.run(
        cmd,
        check=True,
        env=env,
    )


def consolidate(root: Path, raw_dir: Path):
    import numpy as np
    import pandas as pd

    training_rows = []
    inference_rows = []
    batch_rows = []
    consistency_rows = []

    for model in MODELS:
        for protocol in PROTOCOLS:
            train_path = raw_dir / f"{model}_{protocol}_training.json"
            infer_path = raw_dir / f"{model}_{protocol}_inference.json"

            train = json.loads(
                train_path.read_text(
                    encoding="utf-8"
                )
            )
            infer = json.loads(
                infer_path.read_text(
                    encoding="utf-8"
                )
            )

            training_rows.append(train)

            infer_flat = {
                k: v
                for k, v in infer.items()
                if k != "batches"
            }
            inference_rows.append(infer_flat)

            consistency_rows.append({
                "model": model,
                "protocol": protocol,
                "expected_mcc": infer["expected_mcc"],
                "measured_mcc": infer["measured_mcc"],
                "abs_mcc_diff": infer["abs_mcc_diff"],
                "predictive_consistent": infer["predictive_consistent"],
                "consistency_status": infer.get("consistency_status", "unknown"),
                "boundary_count": infer.get("boundary_count", 0),
                "boundary_flip_index": infer.get("boundary_flip_index"),
                "tn": infer.get("tn"),
                "fp": infer.get("fp"),
                "fn": infer.get("fn"),
                "tp": infer.get("tp"),
            })

            for b in infer["batches"]:
                batch_rows.append({
                    "model": model,
                    "protocol": protocol,
                    **b,
                })

    train_df = pd.DataFrame(training_rows)
    infer_df = pd.DataFrame(inference_rows)
    batches_df = pd.DataFrame(batch_rows)
    consistency_df = pd.DataFrame(consistency_rows)

    out_dir = root / "datasets" / DATASET / "results" / "operational"

    train_df.to_csv(
        out_dir / "operational_training.csv",
        index=False,
    )
    infer_df.to_csv(
        out_dir / "operational_inference.csv",
        index=False,
    )
    batches_df.to_csv(
        out_dir / "operational_inference_batches.csv",
        index=False,
    )
    consistency_df.to_csv(
        out_dir / "predictive_consistency.csv",
        index=False,
    )

    full_batch = (
        batches_df[
            batches_df["batch_size"].astype(str) == "full"
        ][
            [
                "model",
                "protocol",
                "throughput_rows_s",
                "median_time_s",
                "p95_time_s",
            ]
        ]
        .rename(columns={
            "throughput_rows_s": "full_batch_throughput_rows_s",
            "median_time_s": "full_batch_median_time_s",
            "p95_time_s": "full_batch_p95_time_s",
        })
    )

    summary = (
        train_df[
            [
                "model",
                "protocol",
                "training_wall_s",
                "peak_rss_mb",
                "delta_peak_rss_mb",
            ]
        ]
        .rename(columns={
            "peak_rss_mb": "training_peak_rss_mb",
            "delta_peak_rss_mb": "training_delta_peak_rss_mb",
        })
        .merge(
            infer_df[
                [
                    "model",
                    "protocol",
                    "single_record_latency_median_us",
                    "single_record_latency_p95_us",
                    "peak_rss_mb",
                    "delta_peak_rss_mb",
                    "model_size_mb",
                    "expected_mcc",
                    "measured_mcc",
                ]
            ].rename(columns={
                "peak_rss_mb": "inference_peak_rss_mb",
                "delta_peak_rss_mb": "inference_delta_peak_rss_mb",
            }),
            on=["model", "protocol"],
            how="inner",
        )
        .merge(
            full_batch,
            on=["model", "protocol"],
            how="inner",
        )
    )

    summary.to_csv(
        out_dir / "operational_summary.csv",
        index=False,
    )

    # Merge predictive mean MCC/FNR for Pareto input.
    predictive_path = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "consolidated"
        / "predictive_summary.csv"
    )

    predictive = pd.read_csv(
        predictive_path
    )

    pareto = (
        predictive[
            [
                "model",
                "protocol",
                "test_mcc",
                "fnr",
            ]
        ]
        .merge(
            summary[
                [
                    "model",
                    "protocol",
                    "training_wall_s",
                    "training_peak_rss_mb",
                    "single_record_latency_median_us",
                    "single_record_latency_p95_us",
                    "inference_peak_rss_mb",
                    "full_batch_throughput_rows_s",
                    "model_size_mb",
                ]
            ],
            on=["model", "protocol"],
            how="inner",
        )
    )

    pareto.to_csv(
        out_dir / "pareto_input.csv",
        index=False,
    )

    # Paper CSV
    figure_data_dir = root / "paper" / "figure_data"
    figure_data_dir.mkdir(parents=True, exist_ok=True)

    paper_csv = (
        pareto[
            [
                "model",
                "protocol",
                "test_mcc",
                "fnr",
                "training_wall_s",
                "training_peak_rss_mb",
                "single_record_latency_median_us",
                "single_record_latency_p95_us",
                "inference_peak_rss_mb",
                "full_batch_throughput_rows_s",
                "model_size_mb",
            ]
        ]
        .copy()
    )

    paper_csv.to_csv(
        figure_data_dir / "fig_cicids_operational_definitive.csv",
        index=False,
    )

    write_paper_artifacts(
        root,
        paper_csv,
    )

    # Text summary
    lines = [
        "OpenIDSBench - CICIDS2017 - Definitive operational benchmark",
        "=" * 76,
        "",
        "All predictive consistency checks:",
        str(bool(consistency_df["predictive_consistent"].all())),
        "",
        "Consistency status counts:",
        consistency_df["consistency_status"].value_counts().to_string(),
        "",
    ]

    for protocol in PROTOCOLS:
        lines.append(protocol)

        part = paper_csv[
            paper_csv["protocol"] == protocol
        ].sort_values("test_mcc", ascending=False)

        for _, r in part.iterrows():
            lines.append(
                f"  {r['model']}: MCC={r['test_mcc']:.6f}, "
                f"train={r['training_wall_s']:.6f}s, "
                f"latency={r['single_record_latency_median_us']:.3f}us, "
                f"throughput={r['full_batch_throughput_rows_s']:.1f} rows/s, "
                f"infer_peak_RSS={r['inference_peak_rss_mb']:.3f} MB"
            )

        lines.append("")

    (
        out_dir / "operational_summary.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("Operational benchmark consolidated.")
    print()
    print(summary.to_string(index=False))
    print()
    print("Predictive consistency:")
    print(consistency_df.to_string(index=False))


def write_paper_artifacts(root: Path, data):
    tables_dir = root / "paper" / "latex" / "tables"
    figures_dir = root / "paper" / "latex" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Table
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Definitive CICIDS2017 operational benchmark. Training and inference were measured in isolated single-threaded processes. Latency is median single-record latency; throughput is full-test vectorized batch throughput.}",
        r"\label{tab:cicids-operational-definitive}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Protocol & Model & MCC & Train (s) & Latency ($\mu$s) & Throughput (rows/s) & Inference RSS (MB) \\",
        r"\midrule",
    ]

    for protocol in PROTOCOLS:
        part = data[
            data["protocol"] == protocol
        ].sort_values("test_mcc", ascending=False)

        escaped_protocol = protocol.replace('_', r'\_')

        for _, r in part.iterrows():
            lines.append(
                f"{escaped_protocol} & "
                f"{r['model']} & "
                f"{r['test_mcc']:.4f} & "
                f"{r['training_wall_s']:.3f} & "
                f"{r['single_record_latency_median_us']:.2f} & "
                f"{r['full_batch_throughput_rows_s']:.1f} & "
                f"{r['inference_peak_rss_mb']:.1f} \\\\"
            )

        if protocol != PROTOCOLS[-1]:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]

    (
        tables_dir
        / "table_cicids_operational_definitive.tex"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # Wide CSVs for robust PGFPlots.
    fig_data_dir = root / "paper" / "figure_data"

    latency_wide = data.pivot(
        index="protocol",
        columns="model",
        values="single_record_latency_median_us",
    ).reset_index()

    training_wide = data.pivot(
        index="protocol",
        columns="model",
        values="training_wall_s",
    ).reset_index()

    latency_wide.to_csv(
        fig_data_dir / "fig_cicids_operational_latency.csv",
        index=False,
    )
    training_wide.to_csv(
        fig_data_dir / "fig_cicids_operational_training.csv",
        index=False,
    )

    latency_tex = r"""
\begin{figure*}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    ymode=log,
    bar width=7pt,
    width=0.95\textwidth,
    height=8cm,
    ylabel={Median single-record latency ($\mu$s, log scale)},
    symbolic x coords={P1_random,P2_cross_day,P3_clean_cross_day},
    xtick=data,
    xticklabels={P1 random,P2 cross-day,P3 clean cross-day},
    grid=major,
    legend style={at={(0.5,1.03)},anchor=south,legend columns=5},
]
\addplot table[x=protocol,y=LR,col sep=comma]{paper/figure_data/fig_cicids_operational_latency.csv};
\addplot table[x=protocol,y=DT,col sep=comma]{paper/figure_data/fig_cicids_operational_latency.csv};
\addplot table[x=protocol,y=RF,col sep=comma]{paper/figure_data/fig_cicids_operational_latency.csv};
\addplot table[x=protocol,y=XGB,col sep=comma]{paper/figure_data/fig_cicids_operational_latency.csv};
\addplot table[x=protocol,y=MLP,col sep=comma]{paper/figure_data/fig_cicids_operational_latency.csv};
\legend{LR,DT,RF,XGB,MLP}
\end{axis}
\end{tikzpicture}
\caption{CICIDS2017 single-record inference latency under controlled single-thread execution.}
\label{fig:cicids-operational-latency}
\end{figure*}
"""

    training_tex = r"""
\begin{figure*}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    ymode=log,
    bar width=7pt,
    width=0.95\textwidth,
    height=8cm,
    ylabel={Training time (s, log scale)},
    symbolic x coords={P1_random,P2_cross_day,P3_clean_cross_day},
    xtick=data,
    xticklabels={P1 random,P2 cross-day,P3 clean cross-day},
    grid=major,
    legend style={at={(0.5,1.03)},anchor=south,legend columns=5},
]
\addplot table[x=protocol,y=LR,col sep=comma]{paper/figure_data/fig_cicids_operational_training.csv};
\addplot table[x=protocol,y=DT,col sep=comma]{paper/figure_data/fig_cicids_operational_training.csv};
\addplot table[x=protocol,y=RF,col sep=comma]{paper/figure_data/fig_cicids_operational_training.csv};
\addplot table[x=protocol,y=XGB,col sep=comma]{paper/figure_data/fig_cicids_operational_training.csv};
\addplot table[x=protocol,y=MLP,col sep=comma]{paper/figure_data/fig_cicids_operational_training.csv};
\legend{LR,DT,RF,XGB,MLP}
\end{axis}
\end{tikzpicture}
\caption{CICIDS2017 training time under controlled single-thread execution.}
\label{fig:cicids-operational-training}
\end{figure*}
"""

    (
        figures_dir
        / "fig_cicids_operational_latency.tex"
    ).write_text(
        latency_tex.strip() + "\n",
        encoding="utf-8",
    )

    (
        figures_dir
        / "fig_cicids_operational_training.tex"
    ).write_text(
        training_tex.strip() + "\n",
        encoding="utf-8",
    )


def driver():
    root = project_root()
    script = Path(__file__).resolve()

    out_dir = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "operational"
    )
    raw_dir = out_dir / "raw"

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: training. Reuse already completed training measurements from
    # this same operational protocol; inference is always rerun because v3
    # times the classifier decision path via model.predict().
    for model in MODELS:
        for protocol in PROTOCOLS:
            output = (
                raw_dir
                / f"{model}_{protocol}_training.json"
            )
            if output.exists():
                print(
                    f"[TRAINING ] {model:3s} | {protocol} | reuse existing",
                    flush=True,
                )
                continue
            run_worker(
                script,
                model,
                protocol,
                "training",
                output,
            )

    # Phase 2: inference. Always rerun in a fresh process per model/protocol.
    for model in MODELS:
        for protocol in PROTOCOLS:
            output = (
                raw_dir
                / f"{model}_{protocol}_inference.json"
            )
            run_worker(
                script,
                model,
                protocol,
                "inference",
                output,
            )

    consolidate(
        root,
        raw_dir,
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        choices=["training", "inference"],
        default=None,
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
    )
    parser.add_argument(
        "--protocol",
        choices=PROTOCOLS,
    )
    parser.add_argument(
        "--output",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.worker:
        if not (
            args.model
            and args.protocol
            and args.output
        ):
            raise SystemExit(
                "--worker requires --model, --protocol, and --output"
            )

        if args.worker == "training":
            worker_training(args)
        else:
            worker_inference(args)
    else:
        driver()


if __name__ == "__main__":
    main()
