
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 10d worker

Re-benchmarks inference ONLY for frozen RF and XGBoost models while explicitly
forcing estimator-level n_jobs=1 after loading the original predictive artifact.

This preserves the exact fitted model while correcting the parallelism setting.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import threading
import time
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"

import joblib
import numpy as np
import psutil
import sklearn
import xgboost as xgb
from scipy.sparse import load_npz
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
THRESHOLD = 0.5
INFERENCE_SAMPLE_SEED = 2026
SINGLE_RECORD_SAMPLES = 1000
SINGLE_WARMUPS = 50
BATCH_WARMUPS = 5
BATCH_REPETITIONS = 30
BATCH_SIZES = (32, 256, 1024, "full")


class ResourceSampler:
    def __init__(self, interval_s=0.005):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.thread = None

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                self.peak_rss = max(
                    self.peak_rss,
                    self.process.memory_info().rss,
                )
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval_s)

    def __enter__(self):
        gc.collect()
        self.rss_start = self.process.memory_info().rss
        self.peak_rss = self.rss_start
        t = self.process.cpu_times()
        self.cpu_start = t.user + t.system
        self.wall_start = time.perf_counter()
        self.thread = threading.Thread(
            target=self._sample,
            daemon=True,
        )
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.wall_end = time.perf_counter()
        t = self.process.cpu_times()
        self.cpu_end = t.user + t.system
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2.0)
        self.rss_end = self.process.memory_info().rss
        self.peak_rss = max(
            self.peak_rss,
            self.rss_end,
        )

    def metrics(self):
        mb = 1024.0 ** 2
        return {
            "wall_time_s": self.wall_end - self.wall_start,
            "process_cpu_time_s": self.cpu_end - self.cpu_start,
            "rss_start_mb": self.rss_start / mb,
            "rss_end_mb": self.rss_end / mb,
            "peak_rss_mb": self.peak_rss / mb,
            "delta_peak_rss_mb": (
                self.peak_rss - self.rss_start
            ) / mb,
        }


def root():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd

    raise RuntimeError(
        "Cannot infer OpenIDSBench root."
    )


def load_test(project, model, protocol):
    base = (
        project
        / "datasets"
        / DATASET
        / "preprocessed"
        / protocol
    )

    X = load_npz(
        base
        / "unscaled"
        / "X_test.npz"
    ).tocsr()

    y = np.load(
        base
        / "y_test.npy"
    )

    return X, y


def frozen_model_path(project, model, protocol):
    result_root = (
        project
        / "datasets"
        / DATASET
        / "results"
    )

    if model == "RF":
        return (
            result_root
            / "RF"
            / f"RF_{protocol}_seed0.joblib"
        )

    if model == "XGB":
        return (
            result_root
            / "XGB"
            / f"XGB_{protocol}_seed0.json"
        )

    raise ValueError(model)


def load_frozen_model(path, model):
    if not path.exists():
        raise FileNotFoundError(path)

    if model == "RF":
        estimator = joblib.load(path)

        # Critical correction: the original predictive artifact persists
        # n_jobs=-1. Changing n_jobs does not alter fitted trees/predictions.
        estimator.set_params(
            n_jobs=1
        )

        return estimator

    if model == "XGB":
        estimator = XGBClassifier(
            n_jobs=1
        )

        estimator.load_model(
            path
        )

        # Re-assert after loading in case model metadata restored another value.
        estimator.set_params(
            n_jobs=1
        )

        return estimator

    raise ValueError(model)


def probabilities(model, X):
    return model.predict_proba(X)[:, 1]


def deterministic_indices(
    n_rows,
    count,
    seed,
):
    rng = np.random.default_rng(seed)

    return rng.choice(
        n_rows,
        size=min(count, n_rows),
        replace=False,
    )


def single_latency(model, X):
    idx = deterministic_indices(
        X.shape[0],
        SINGLE_RECORD_SAMPLES,
        INFERENCE_SAMPLE_SEED,
    )

    rows = [
        X.getrow(int(i))
        for i in idx
    ]

    for row in rows[:SINGLE_WARMUPS]:
        probabilities(
            model,
            row,
        )

    values = []

    for row in rows:
        t0 = time.perf_counter_ns()

        probabilities(
            model,
            row,
        )

        values.append(
            (
                time.perf_counter_ns()
                - t0
            ) / 1000.0
        )

    a = np.asarray(
        values,
        dtype=float,
    )

    return {
        "single_record_samples": len(a),
        "single_latency_median_us": float(
            np.median(a)
        ),
        "single_latency_mean_us": float(
            np.mean(a)
        ),
        "single_latency_std_us": float(
            np.std(a, ddof=1)
        ),
        "single_latency_p95_us": float(
            np.percentile(a, 95)
        ),
        "single_latency_p99_us": float(
            np.percentile(a, 99)
        ),
    }


def batch_matrix(X, batch):
    if batch == "full":
        return X

    count = min(
        int(batch),
        X.shape[0],
    )

    idx = deterministic_indices(
        X.shape[0],
        count,
        INFERENCE_SAMPLE_SEED + count,
    )

    return X[idx]


def batch_metrics(model, X):
    output = []

    for batch in BATCH_SIZES:
        Xb = batch_matrix(
            X,
            batch,
        )

        n = Xb.shape[0]

        for _ in range(BATCH_WARMUPS):
            probabilities(
                model,
                Xb,
            )

        values = []

        for _ in range(BATCH_REPETITIONS):
            t0 = time.perf_counter_ns()

            probabilities(
                model,
                Xb,
            )

            values.append(
                (
                    time.perf_counter_ns()
                    - t0
                ) / 1e9
            )

        a = np.asarray(
            values,
            dtype=float,
        )

        med = float(
            np.median(a)
        )

        output.append({
            "batch_label": str(batch),
            "batch_size": int(n),
            "repetitions": BATCH_REPETITIONS,
            "batch_time_median_s": med,
            "batch_time_mean_s": float(
                np.mean(a)
            ),
            "batch_time_std_s": float(
                np.std(a, ddof=1)
            ),
            "batch_time_p95_s": float(
                np.percentile(a, 95)
            ),
            "throughput_median_rows_s": float(
                n / med
            ),
            "amortized_latency_median_us_per_record": float(
                med / n * 1e6
            ),
        })

    return output


def predictive_check(y, p):
    pred = (
        p >= THRESHOLD
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "mcc_check": float(
            matthews_corrcoef(
                y,
                pred,
            )
        ),
        "f1_check": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "precision_check": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "recall_check": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "fpr_check": float(
            fp / (fp + tn)
        ),
        "fnr_check": float(
            fn / (fn + tp)
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["RF", "XGB"],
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

    args = parser.parse_args()

    project = root()

    path = frozen_model_path(
        project,
        args.model,
        args.protocol,
    )

    X, y = load_test(
        project,
        args.model,
        args.protocol,
    )

    model = load_frozen_model(
        path,
        args.model,
    )

    gc.collect()

    process = psutil.Process(
        os.getpid()
    )

    baseline = (
        process.memory_info().rss
        / (1024.0 ** 2)
    )

    with threadpool_limits(limits=1):
        with ResourceSampler() as sampler:
            single = single_latency(
                model,
                X,
            )

            batches = batch_metrics(
                model,
                X,
            )

            full_probabilities = probabilities(
                model,
                X,
            )

    result = {
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "infer_frozen_controlled",
        "repetition": args.repetition,
        "n_test": int(
            X.shape[0]
        ),
        "n_features": int(
            X.shape[1]
        ),
        "frozen_model_path": str(
            path
        ),
        "frozen_model_size_mb": (
            path.stat().st_size
            / (1024.0 ** 2)
        ),
        "inference_baseline_rss_mb": float(
            baseline
        ),
        **sampler.metrics(),
        **single,
        **predictive_check(
            y,
            full_probabilities,
        ),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__,
        "controlled_threads": 1,
        "estimator_n_jobs_forced": 1,
        "batch_measurements": batches,
    }

    Path(
        args.output_json
    ).write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
