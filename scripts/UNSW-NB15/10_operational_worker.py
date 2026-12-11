
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 10 worker

Runs exactly ONE isolated operational measurement:
    phase=train  -> fit one frozen model configuration
    phase=infer  -> load one saved model and benchmark inference

This script is intentionally launched as a fresh subprocess by
10_run_operational_benchmark.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path

# Thread environment is normally injected by the orchestrator BEFORE this
# interpreter starts. These defaults are a second line of defense.
for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import joblib
import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
import xgboost as xgb
from scipy.sparse import load_npz, vstack
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
)
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier


DATASET = "UNSW-NB15"
SEED = 0
THRESHOLD = 0.5

INFERENCE_SAMPLE_SEED = 2026
SINGLE_RECORD_SAMPLES = 1000
SINGLE_WARMUPS = 50
BATCH_WARMUPS = 5
BATCH_REPETITIONS = 30
BATCH_SIZES = (32, 256, 1024, "full")


class ResourceSampler:
    def __init__(self, interval_s: float = 0.01):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.thread = None
        self.peak_rss = 0
        self.rss_start = 0
        self.rss_end = 0
        self.cpu_start = 0.0
        self.cpu_end = 0.0
        self.wall_start = 0.0
        self.wall_end = 0.0

    def _cpu_time(self) -> float:
        t = self.process.cpu_times()
        return float(t.user + t.system)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                rss = self.process.memory_info().rss
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval_s)

    def __enter__(self):
        gc.collect()
        self.rss_start = self.process.memory_info().rss
        self.peak_rss = self.rss_start
        self.cpu_start = self._cpu_time()
        self.wall_start = time.perf_counter()
        self.thread = threading.Thread(
            target=self._sample,
            daemon=True,
        )
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.wall_end = time.perf_counter()
        self.cpu_end = self._cpu_time()
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        try:
            self.rss_end = self.process.memory_info().rss
            self.peak_rss = max(self.peak_rss, self.rss_end)
        except psutil.Error:
            self.rss_end = self.peak_rss

    def metrics(self) -> dict:
        mb = 1024.0 ** 2
        return {
            "wall_time_s": self.wall_end - self.wall_start,
            "process_cpu_time_s": self.cpu_end - self.cpu_start,
            "rss_start_mb": self.rss_start / mb,
            "rss_end_mb": self.rss_end / mb,
            "peak_rss_mb": self.peak_rss / mb,
            "delta_peak_rss_mb": (self.peak_rss - self.rss_start) / mb,
        }


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd
    raise RuntimeError("Could not infer OpenIDSBench project root.")


def parse_none(value):
    if pd.isna(value):
        return None
    text = str(value)
    if text.lower() == "none":
        return None
    return value


def architecture_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(value).split("-"))


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    n = len(y)
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))
    if n0 == 0 or n1 == 0:
        raise ValueError("Both classes are required.")
    w0 = n / (2.0 * n0)
    w1 = n / (2.0 * n1)
    return np.where(y == 0, w0, w1).astype(np.float64)


def selected_row(root: Path, model: str, protocol: str) -> pd.Series:
    directory = {
        "LR": "LR",
        "DT": "DT",
        "RF": "RF",
        "XGB": "XGB",
        "MLP": "MLP",
    }[model]
    path = (
        root / "datasets" / DATASET / "results" / directory /
        "selected_hyperparameters.csv"
    )
    df = pd.read_csv(path)
    sub = df[df["protocol"] == protocol]
    if len(sub) != 1:
        raise RuntimeError(
            f"Expected one selected-hyperparameter row for {model}/{protocol}; "
            f"found {len(sub)}."
        )
    return sub.iloc[0]


def preprocessing_variant(model: str) -> str:
    return "scaled" if model in {"LR", "MLP"} else "unscaled"


def load_training_data(root: Path, model: str, protocol: str):
    base = root / "datasets" / DATASET / "preprocessed" / protocol
    variant = base / preprocessing_variant(model)

    X_train = load_npz(variant / "X_train.npz").tocsr()
    X_val = load_npz(variant / "X_validation.npz").tocsr()
    y_train = np.load(base / "y_train.npy")
    y_val = np.load(base / "y_validation.npy")

    X_fit = vstack([X_train, X_val], format="csr")
    y_fit = np.concatenate([y_train, y_val])

    return X_fit, y_fit


def load_test_data(root: Path, model: str, protocol: str):
    base = root / "datasets" / DATASET / "preprocessed" / protocol
    variant = base / preprocessing_variant(model)
    X_test = load_npz(variant / "X_test.npz").tocsr()
    y_test = np.load(base / "y_test.npy")
    return X_test, y_test


def build_model(model: str, row: pd.Series):
    if model == "LR":
        class_weight = parse_none(row["selected_class_weight"])
        return LogisticRegression(
            C=float(row["selected_C"]),
            solver=str(row["solver"]),
            class_weight=class_weight,
            fit_intercept=True,
            max_iter=1000,
            tol=1e-4,
        )

    if model == "DT":
        max_depth = parse_none(row["max_depth"])
        if max_depth is not None:
            max_depth = int(float(max_depth))
        class_weight = parse_none(row["class_weight"])
        return DecisionTreeClassifier(
            criterion=str(row["criterion"]),
            max_depth=max_depth,
            min_samples_leaf=int(row["min_samples_leaf"]),
            class_weight=class_weight,
            random_state=SEED,
        )

    if model == "RF":
        max_depth = parse_none(row["max_depth"])
        if max_depth is not None:
            max_depth = int(float(max_depth))

        mf_raw = row["max_features"]
        if str(mf_raw) == "sqrt":
            max_features = "sqrt"
        else:
            max_features = float(mf_raw)

        class_weight = parse_none(row["class_weight"])

        return RandomForestClassifier(
            n_estimators=int(row["n_estimators"]),
            criterion="gini",
            max_depth=max_depth,
            max_features=max_features,
            min_samples_leaf=int(row["min_samples_leaf"]),
            class_weight=class_weight,
            random_state=SEED,
            n_jobs=1,
            bootstrap=True,
        )

    if model == "XGB":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=int(row["n_estimators"]),
            learning_rate=float(row["learning_rate"]),
            max_depth=int(row["max_depth"]),
            min_child_weight=float(row["min_child_weight"]),
            subsample=float(row["subsample"]),
            colsample_bytree=float(row["colsample_bytree"]),
            reg_alpha=0.0,
            reg_lambda=1.0,
            scale_pos_weight=float(row["scale_pos_weight"]),
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        )

    if model == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=architecture_tuple(row["architecture"]),
            activation="relu",
            solver="adam",
            alpha=float(row["alpha"]),
            batch_size=int(row["batch_size"]),
            learning_rate="constant",
            learning_rate_init=float(row["learning_rate_init"]),
            max_iter=200,
            shuffle=True,
            random_state=SEED,
            tol=1e-4,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=15,
        )

    raise ValueError(model)


def sample_weight_for_model(model: str, row: pd.Series, y_fit: np.ndarray):
    if model != "MLP":
        return None
    mode = str(row["sample_weight_mode"])
    if mode == "none":
        return None
    if mode == "balanced":
        return balanced_sample_weights(y_fit)
    raise ValueError(f"Unknown MLP sample_weight_mode={mode}")


def predict_probabilities(model, X):
    return model.predict_proba(X)[:, 1]


def simple_predictive_check(y_true, probs):
    y_pred = (probs >= THRESHOLD).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return {
        "mcc_check": float(matthews_corrcoef(y_true, y_pred)),
        "f1_check": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision_check": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall_check": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "fpr_check": float(fp / (fp + tn)) if fp + tn else math.nan,
        "fnr_check": float(fn / (fn + tp)) if fn + tp else math.nan,
    }


def model_file_path(root: Path, model: str, protocol: str) -> Path:
    d = (
        root / "datasets" / DATASET / "results" /
        "operational" / "models"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{model}_{protocol}_seed0.joblib"


def run_train(args):
    root = project_root()
    row = selected_row(root, args.model, args.protocol)

    X_fit, y_fit = load_training_data(
        root, args.model, args.protocol
    )
    sample_weight = sample_weight_for_model(
        args.model, row, y_fit
    )
    model = build_model(args.model, row)

    gc.collect()

    with threadpool_limits(limits=1):
        with ResourceSampler(interval_s=0.01) as sampler:
            if sample_weight is None:
                model.fit(X_fit, y_fit)
            else:
                model.fit(
                    X_fit,
                    y_fit,
                    sample_weight=sample_weight,
                )

    result = {
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "train",
        "repetition": args.repetition,
        "seed": SEED,
        "n_fit": int(X_fit.shape[0]),
        "n_features": int(X_fit.shape[1]),
        **sampler.metrics(),
    }

    if args.save_model:
        path = model_file_path(
            root, args.model, args.protocol
        )
        joblib.dump(model, path, compress=3)
        result["model_path"] = str(path)
        result["model_size_mb"] = (
            path.stat().st_size / (1024.0 ** 2)
        )
    else:
        result["model_path"] = ""
        # Size is measured on a temporary serialization so all repetitions
        # use the same definition, then the temporary file is deleted.
        tmp = (
            root / "datasets" / DATASET / "results" /
            "operational" /
            f".tmp_{args.model}_{args.protocol}_{args.repetition}.joblib"
        )
        tmp.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, tmp, compress=3)
        result["model_size_mb"] = (
            tmp.stat().st_size / (1024.0 ** 2)
        )
        tmp.unlink(missing_ok=True)

    result.update({
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__,
        "controlled_threads": 1,
    })

    Path(args.output_json).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )


def deterministic_indices(n_rows: int, count: int, seed: int):
    rng = np.random.default_rng(seed)
    count = min(count, n_rows)
    return rng.choice(
        n_rows,
        size=count,
        replace=False,
    )


def measure_single_record_latency(model, X_test):
    indices = deterministic_indices(
        X_test.shape[0],
        SINGLE_RECORD_SAMPLES,
        INFERENCE_SAMPLE_SEED,
    )

    rows = [
        X_test.getrow(int(i))
        for i in indices
    ]

    for row in rows[:SINGLE_WARMUPS]:
        predict_probabilities(model, row)

    times_us = np.empty(
        len(rows),
        dtype=np.float64,
    )

    for j, row in enumerate(rows):
        t0 = time.perf_counter_ns()
        predict_probabilities(model, row)
        t1 = time.perf_counter_ns()
        times_us[j] = (t1 - t0) / 1000.0

    return {
        "single_record_samples": int(len(times_us)),
        "single_latency_median_us": float(np.median(times_us)),
        "single_latency_mean_us": float(np.mean(times_us)),
        "single_latency_std_us": float(np.std(times_us, ddof=1)),
        "single_latency_p95_us": float(np.percentile(times_us, 95)),
        "single_latency_p99_us": float(np.percentile(times_us, 99)),
    }


def batch_matrix(X_test, batch):
    if batch == "full":
        return X_test

    count = min(int(batch), X_test.shape[0])
    indices = deterministic_indices(
        X_test.shape[0],
        count,
        INFERENCE_SAMPLE_SEED + count,
    )
    return X_test[indices]


def measure_batch_throughput(model, X_test):
    rows = []

    for batch in BATCH_SIZES:
        X_batch = batch_matrix(
            X_test,
            batch,
        )
        n = X_batch.shape[0]

        for _ in range(BATCH_WARMUPS):
            predict_probabilities(
                model,
                X_batch,
            )

        times_s = []

        for _ in range(BATCH_REPETITIONS):
            t0 = time.perf_counter_ns()
            predict_probabilities(
                model,
                X_batch,
            )
            t1 = time.perf_counter_ns()
            times_s.append(
                (t1 - t0) / 1e9
            )

        a = np.asarray(
            times_s,
            dtype=np.float64,
        )

        median_s = float(
            np.median(a)
        )

        rows.append({
            "batch_label": str(batch),
            "batch_size": int(n),
            "repetitions": BATCH_REPETITIONS,
            "batch_time_median_s": median_s,
            "batch_time_mean_s": float(np.mean(a)),
            "batch_time_std_s": float(np.std(a, ddof=1)),
            "batch_time_p95_s": float(np.percentile(a, 95)),
            "throughput_median_rows_s": float(n / median_s),
            "amortized_latency_median_us_per_record": float(
                median_s / n * 1e6
            ),
        })

    return rows


def run_infer(args):
    root = project_root()
    model_path = model_file_path(
        root, args.model, args.protocol
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Operational model not found: {model_path}"
        )

    X_test, y_test = load_test_data(
        root, args.model, args.protocol
    )
    model = joblib.load(model_path)

    gc.collect()

    process = psutil.Process(os.getpid())
    baseline_rss_mb = (
        process.memory_info().rss /
        (1024.0 ** 2)
    )

    with threadpool_limits(limits=1):
        with ResourceSampler(interval_s=0.005) as sampler:
            single = measure_single_record_latency(
                model,
                X_test,
            )
            batch_rows = measure_batch_throughput(
                model,
                X_test,
            )
            full_probs = predict_probabilities(
                model,
                X_test,
            )

    predictive = simple_predictive_check(
        y_test,
        full_probs,
    )

    result = {
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "infer",
        "repetition": args.repetition,
        "seed": SEED,
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_test.shape[1]),
        "model_size_mb": float(
            model_path.stat().st_size /
            (1024.0 ** 2)
        ),
        "inference_baseline_rss_mb": float(
            baseline_rss_mb
        ),
        **sampler.metrics(),
        **single,
        **predictive,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__,
        "controlled_threads": 1,
        "batch_measurements": batch_rows,
    }

    Path(args.output_json).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["train", "infer"],
        required=True,
    )
    parser.add_argument(
        "--model",
        choices=["LR", "DT", "RF", "XGB", "MLP"],
        required=True,
    )
    parser.add_argument(
        "--protocol",
        choices=[
            "P1_random",
            "P2_official",
            "P3_clean_official",
        ],
        required=True,
    )
    parser.add_argument(
        "--repetition",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--output-json",
        required=True,
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
    )

    args = parser.parse_args()

    if args.phase == "train":
        run_train(args)
    else:
        run_infer(args)


if __name__ == "__main__":
    main()
