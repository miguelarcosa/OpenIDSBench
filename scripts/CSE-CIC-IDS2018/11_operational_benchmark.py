
#!/usr/bin/env python3
"""
OpenIDSBench - CSE-CIC-IDS2018 - Step 11
Definitive operational benchmark.

Design
------
- Fresh OS process per model x protocol x phase (training / inference).
- Thread counts forced to 1 for comparability.
- Preprocessing/scaling excluded from timed training.
- Training uses frozen selected hyperparameters and seed 0.
- Operational seed-0 models are saved after isolated retraining.
- Inference runs in a separate fresh process; MLP loads its original predictive seed-0 artifact, while LR/DT/RF/XGB load the controlled operational seed-0 artifact.
- Predictive consistency against the original predictive seed-0 MCC is mandatory; the tolerance is not relaxed.
- Single-record latency is measured separately from batch throughput.
- Batch throughput: 32, 256, 1024, full test.
- Warm-up precedes timing.
- Inference RAM is measured with fixed batch size 1024.
- Training RAM and inference RAM are process RSS measurements.
- Driver is resumable: completed JSON outputs are reused unless --force is used.

Pareto variables
----------------
- maximize MCC
- minimize FNR
- maximize batch-1024 throughput
- minimize batch-1024 inference peak RSS
No subjective weights.

Outputs
-------
datasets/CSE-CIC-IDS2018/results/operational/
  raw/*.json
  frozen_models/*
  lr_exact_scaled_cache/*
  operational_training.csv
  operational_inference_batches.csv
  operational_summary.csv
  predictive_consistency.csv
  pareto_input.csv
  operational_summary.txt
  paper_artifacts_manifest.csv

Paper artifacts are generated in the standard OpenIDSBench paper directories.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

DATASET = "CSE-CIC-IDS2018"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
SEED = 0
THRESHOLD = 0.5

SINGLE_RECORD_REPEATS = 300
BATCH_REPEATS = {
    32: 30,
    256: 20,
    1024: 10,
}
FULL_REPEATS = 5
INFERENCE_RAM_BATCH = 1024
CONSISTENCY_ATOL = 1e-5
SCALING_CHUNK = 250_000
BENCHMARK_REVISION = "11v2.2-frozen-predictive-artifacts"
TRAINING_COMPATIBLE_REVISIONS = {
    "11v2-exact-preprocessing",
    BENCHMARK_REVISION,
}

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def project_root() -> Path:
    p = Path(__file__).resolve().parents[2]
    if (p / "datasets").exists():
        return p
    c = Path.cwd().resolve()
    if (c / "datasets").exists():
        return c
    raise RuntimeError("Could not locate OpenIDSBench project root.")


def set_single_thread_env():
    for k, v in THREAD_ENV.items():
        os.environ[k] = v


def heavy_imports():
    import joblib
    import numpy as np
    import pandas as pd
    import psutil
    import sklearn
    import xgboost
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import matthews_corrcoef
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier

    return {
        "joblib": joblib,
        "np": np,
        "pd": pd,
        "psutil": psutil,
        "sklearn": sklearn,
        "xgboost": xgboost,
        "RandomForestClassifier": RandomForestClassifier,
        "LogisticRegression": LogisticRegression,
        "matthews_corrcoef": matthews_corrcoef,
        "MLPClassifier": MLPClassifier,
        "StandardScaler": StandardScaler,
        "DecisionTreeClassifier": DecisionTreeClassifier,
        "compute_sample_weight": compute_sample_weight,
        "XGBClassifier": XGBClassifier,
    }


class RSSMonitor:
    def __init__(self, psutil, interval_s=0.01):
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
                self.peak_rss = max(self.peak_rss, rss)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self.start_rss = self.process.memory_info().rss
        self.peak_rss = self.start_rss
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
        end = self.process.memory_info().rss
        mb = 1024.0 ** 2
        return {
            "rss_start_mb": self.start_rss / mb,
            "rss_end_mb": end / mb,
            "peak_rss_mb": self.peak_rss / mb,
            "delta_peak_rss_mb": (self.peak_rss - self.start_rss) / mb,
        }


def parse_none(v):
    if v is None:
        return None
    s = str(v).strip()
    if s in {"", "None", "none", "nan", "NaN"}:
        return None
    return v


def parse_float_or_string(v):
    s = str(v)
    try:
        return float(s)
    except Exception:
        return s


def model_result_dir(root, model):
    return root / "datasets" / DATASET / "results" / model


def load_selected_config(root: Path, model: str, protocol: str, h) -> dict:
    pd = h["pd"]
    rdir = model_result_dir(root, model)

    json_path = rdir / protocol / "selected_hyperparameters.json"
    if json_path.exists():
        cfg = json.loads(json_path.read_text(encoding="utf-8"))
        return cfg

    csv_path = rdir / "selected_hyperparameters.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No selected hyperparameters found for {model}: {csv_path}"
        )

    df = pd.read_csv(csv_path, keep_default_na=False)
    row = df[df["protocol"].astype(str) == protocol]
    if len(row) != 1:
        raise RuntimeError(
            f"{model}/{protocol}: expected one selected-hyperparameter row; found {len(row)}"
        )
    r = row.iloc[0]

    if model == "LR":
        C_col = "C" if "C" in r.index else "selected_C"
        cw_col = (
            "class_weight"
            if "class_weight" in r.index
            else "selected_class_weight"
        )
        solver = (
            str(r["solver"])
            if "solver" in r.index and str(r["solver"])
            else "newton-cg"
        )
        return {
            "C": float(r[C_col]),
            "class_weight": parse_none(r[cw_col]),
            "solver": solver,
            "max_iter": 1000,
            "tol": 1e-4,
        }

    if model == "DT":
        depth = parse_none(r["max_depth"])
        if depth is not None:
            depth = int(float(depth))
        return {
            "criterion": str(r["criterion"]),
            "max_depth": depth,
            "min_samples_leaf": int(r["min_samples_leaf"]),
            "class_weight": parse_none(r["class_weight"]),
        }

    raise RuntimeError(
        f"{model}/{protocol}: expected per-protocol JSON configuration."
    )


def build_model(model: str, cfg: dict, h):
    if model == "LR":
        return h["LogisticRegression"](
            C=float(cfg["C"]),
            class_weight=parse_none(cfg.get("class_weight")),
            solver=cfg.get("solver", "newton-cg"),
            max_iter=int(cfg.get("max_iter", 1000)),
            tol=float(cfg.get("tol", 1e-4)),
            random_state=SEED,
        )

    if model == "DT":
        depth = parse_none(cfg.get("max_depth"))
        if depth is not None:
            depth = int(depth)
        return h["DecisionTreeClassifier"](
            criterion=cfg["criterion"],
            max_depth=depth,
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            class_weight=parse_none(cfg.get("class_weight")),
            random_state=SEED,
        )

    if model == "RF":
        depth = parse_none(cfg.get("max_depth"))
        if depth is not None:
            depth = int(depth)
        return h["RandomForestClassifier"](
            n_estimators=int(cfg["n_estimators"]),
            criterion=cfg.get("criterion", "gini"),
            max_depth=depth,
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features=parse_float_or_string(cfg["max_features"]),
            class_weight=parse_none(cfg.get("class_weight")),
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
            scale_pos_weight=float(cfg["scale_pos_weight"]),
            subsample=float(cfg["subsample"]),
            colsample_bytree=float(cfg["colsample_bytree"]),
            objective=cfg.get("objective", "binary:logistic"),
            eval_metric=cfg.get("eval_metric", "logloss"),
            tree_method=cfg.get("tree_method", "hist"),
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        )

    if model == "MLP":
        hidden = tuple(int(v) for v in cfg["hidden_layer_sizes"])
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
            validation_fraction=float(cfg.get("validation_fraction", 0.10)),
            n_iter_no_change=int(cfg.get("n_iter_no_change", 10)),
        )

    raise ValueError(model)


def fit_model(model_name, model, X, y, cfg, h):
    if model_name == "MLP" and cfg.get("sample_weight_mode") == "balanced":
        w = h["compute_sample_weight"](
            class_weight="balanced",
            y=h["np"].asarray(y),
        ).astype(h["np"].float32, copy=False)
        model.fit(X, y, sample_weight=w)
        del w
    else:
        model.fit(X, y)


def final_phase_dir(root: Path, protocol: str) -> Path:
    return (
        root
        / "datasets"
        / DATASET
        / "preprocessed"
        / protocol
        / "final"
    )


def operational_dir(root: Path) -> Path:
    return root / "datasets" / DATASET / "results" / "operational"


def lr_scaled_cache_dir(root: Path, protocol: str) -> Path:
    return operational_dir(root) / "lr_exact_scaled_cache" / protocol


def mlp_predictive_cache_dir(root: Path, protocol: str) -> Path:
    return (
        root
        / "datasets"
        / DATASET
        / "results"
        / "MLP"
        / "scaled_cache"
        / protocol
        / "final"
    )


def _find_scaler_key(npz, preferred, token, n_features, np):
    for k in preferred:
        if k in npz.files:
            arr = np.asarray(npz[k])
            if arr.ndim == 1 and arr.shape[0] == n_features:
                return k
    candidates = []
    for k in npz.files:
        arr = np.asarray(npz[k])
        lk = k.lower()
        if token in lk and arr.ndim == 1 and arr.shape[0] == n_features:
            candidates.append(k)
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        f"Could not identify unique scaler {token!r} array in preprocessor.npz. "
        f"Available keys={npz.files}; candidates={candidates}"
    )


def load_step04_scaler(root: Path, protocol: str, np):
    phase = final_phase_dir(root, protocol)
    pp = phase / "preprocessor.npz"
    if not pp.exists():
        raise FileNotFoundError(pp)

    Xtr = np.load(phase / "X_train.npy", mmap_mode="r")
    n_features = int(Xtr.shape[1])
    del Xtr

    z = np.load(pp, allow_pickle=False)

    mean_key = _find_scaler_key(
        z,
        [
            "scaler_mean",
            "scaler_mean_",
            "mean",
            "mean_",
            "standard_scaler_mean",
        ],
        "mean",
        n_features,
        np,
    )
    scale_key = _find_scaler_key(
        z,
        [
            "scaler_scale",
            "scaler_scale_",
            "scale",
            "scale_",
            "standard_scaler_scale",
        ],
        "scale",
        n_features,
        np,
    )

    mean = np.asarray(z[mean_key], dtype=np.float64)
    scale = np.asarray(z[scale_key], dtype=np.float64)

    if mean.shape != (n_features,) or scale.shape != (n_features,):
        raise RuntimeError(
            f"{protocol}: scaler shape mismatch: "
            f"mean={mean.shape}, scale={scale.shape}, features={n_features}"
        )
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise RuntimeError(f"{protocol}: non-finite Step-04 scaler parameters")
    if np.any(scale == 0):
        raise RuntimeError(f"{protocol}: zero values found in Step-04 scaler scale")

    return mean, scale, pp, mean_key, scale_key


def ensure_lr_exact_scaled_cache(root: Path, protocol: str, force=False):
    """
    Build LR train/test matrices using the EXACT scaler parameters frozen by Step 04.
    This replaces the v1 behavior that re-estimated StandardScaler via partial_fit.
    Preprocessing remains outside the timed training/inference workers.
    """
    set_single_thread_env()
    h = heavy_imports()
    np = h["np"]

    src_dir = final_phase_dir(root, protocol)
    cache = lr_scaled_cache_dir(root, protocol)
    cache.mkdir(parents=True, exist_ok=True)

    mean, scale, pp, mean_key, scale_key = load_step04_scaler(
        root, protocol, np
    )

    manifest_path = cache / "manifest.json"
    train_path = src_dir / "X_train.npy"
    test_path = src_dir / "X_test.npy"

    signature = {
        "benchmark_revision": BENCHMARK_REVISION,
        "protocol": protocol,
        "source_preprocessor": str(pp.resolve()),
        "preprocessor_size": int(pp.stat().st_size),
        "preprocessor_mtime_ns": int(pp.stat().st_mtime_ns),
        "mean_key": mean_key,
        "scale_key": scale_key,
        "train_size": int(train_path.stat().st_size),
        "train_mtime_ns": int(train_path.stat().st_mtime_ns),
        "test_size": int(test_path.stat().st_size),
        "test_mtime_ns": int(test_path.stat().st_mtime_ns),
        "dtype": "float32",
        "formula": "(X - step04_mean) / step04_scale",
    }

    ready = (
        not force
        and manifest_path.exists()
        and (cache / "X_train.npy").exists()
        and (cache / "X_test.npy").exists()
    )
    if ready:
        try:
            ready = json.loads(
                manifest_path.read_text(encoding="utf-8")
            ) == signature
        except Exception:
            ready = False

    if ready:
        print(
            f"[LR EXACT SCALE] {protocol}: reuse Step-04 scaler cache",
            flush=True,
        )
        return

    print(
        f"[LR EXACT SCALE] {protocol}: building from preprocessor.npz "
        f"({mean_key}, {scale_key})",
        flush=True,
    )

    for split in ["train", "test"]:
        src_arr = np.load(
            src_dir / f"X_{split}.npy",
            mmap_mode="r",
        )
        dst = np.lib.format.open_memmap(
            cache / f"X_{split}.npy",
            mode="w+",
            dtype=np.float32,
            shape=src_arr.shape,
        )
        for a in range(0, len(src_arr), SCALING_CHUNK):
            b = min(a + SCALING_CHUNK, len(src_arr))
            block = np.asarray(src_arr[a:b], dtype=np.float64)
            dst[a:b] = ((block - mean) / scale).astype(
                np.float32,
                copy=False,
            )
        dst.flush()
        del src_arr, dst
        gc.collect()

    np.save(cache / "scaler_mean.npy", mean)
    np.save(cache / "scaler_scale.npy", scale)
    manifest_path.write_text(
        json.dumps(signature, indent=2) + "\n",
        encoding="utf-8",
    )


def verify_mlp_predictive_cache(root: Path, protocol: str):
    cache = mlp_predictive_cache_dir(root, protocol)
    required = [
        cache / "X_train.npy",
        cache / "X_test.npy",
        cache / "scaling_manifest.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing MLP predictive scaling cache: " + ", ".join(missing)
        )
    print(
        f"[MLP PREDICTIVE CACHE] {protocol}: verified",
        flush=True,
    )


def input_representation_name(model: str) -> str:
    if model == "LR":
        return "step04_preprocessor_exact_scaled"
    if model == "MLP":
        return "step09_predictive_scaled_cache"
    return "step04_unscaled_imputed"


def representation_paths(root: Path, model: str, protocol: str):
    phase = final_phase_dir(root, protocol)

    if model == "LR":
        cache = lr_scaled_cache_dir(root, protocol)
        return (
            cache / "X_train.npy",
            cache / "X_test.npy",
            phase / "y_train.npy",
            phase / "y_test.npy",
        )

    if model == "MLP":
        cache = mlp_predictive_cache_dir(root, protocol)
        return (
            cache / "X_train.npy",
            cache / "X_test.npy",
            phase / "y_train.npy",
            phase / "y_test.npy",
        )

    return (
        phase / "X_train.npy",
        phase / "X_test.npy",
        phase / "y_train.npy",
        phase / "y_test.npy",
    )


def frozen_model_path(root: Path, model: str, protocol: str) -> Path:
    base = operational_dir(root) / "frozen_models" / model / protocol
    base.mkdir(parents=True, exist_ok=True)
    if model == "XGB":
        return base / "model_seed0.json"
    return base / "model_seed0.joblib"


def save_model(root, model_name, protocol, model, h):
    path = frozen_model_path(root, model_name, protocol)
    if model_name == "XGB":
        model.save_model(path)
    else:
        h["joblib"].dump(model, path, compress=3)
    return path


def load_frozen_model(root, model_name, protocol, h):
    path = frozen_model_path(root, model_name, protocol)
    if not path.exists():
        raise FileNotFoundError(path)

    if model_name == "XGB":
        model = h["XGBClassifier"]()
        model.load_model(path)
        try:
            model.set_params(n_jobs=1)
        except Exception:
            model.n_jobs = 1
    else:
        model = h["joblib"].load(path)
        if model_name == "RF":
            model.set_params(n_jobs=1)

    return model, path


def predictive_lr_dt_model_path(root: Path, model_name: str, protocol: str) -> Path:
    if model_name not in {"LR", "DT"}:
        raise ValueError(model_name)
    return (
        root
        / "datasets"
        / DATASET
        / "artifacts"
        / "models"
        / f"{model_name}_{protocol}.joblib"
    )


def predictive_mlp_model_path(root: Path, protocol: str) -> Path:
    return (
        root
        / "datasets"
        / DATASET
        / "results"
        / "MLP"
        / "models"
        / f"{protocol}_seed0.joblib"
    )


def load_inference_model(root, model_name, protocol, h):
    """
    Use the original frozen predictive artifact whenever it was persisted:
    LR and DT from Step 05/06 artifacts, MLP from Step 09 seed-0 models.
    RF/XGB predictive estimators were not persisted in the frozen predictive
    results, so their isolated operational seed-0 retrains are accepted only
    if the mandatory full-test MCC consistency check passes.
    """
    if model_name in {"LR", "DT"}:
        path = predictive_lr_dt_model_path(root, model_name, protocol)
        if not path.exists():
            raise FileNotFoundError(path)
        model = h["joblib"].load(path)
        return model, path, "original_predictive_artifact"

    if model_name == "MLP":
        path = predictive_mlp_model_path(root, protocol)
        if not path.exists():
            raise FileNotFoundError(path)
        model = h["joblib"].load(path)
        return model, path, "original_predictive_seed0_artifact"

    model, path = load_frozen_model(root, model_name, protocol, h)
    return model, path, "operational_retrained_seed0_consistency_required"


def reference_seed0_mcc(root: Path, model: str, protocol: str, h) -> float:
    pd = h["pd"]
    rdir = model_result_dir(root, model)

    if model in {"LR", "DT"}:
        path = rdir / "test_results.csv"
        df = pd.read_csv(path, keep_default_na=False)
        if "evaluation_split" in df.columns:
            df = df[df["evaluation_split"].astype(str) == "test"]
        r = df[df["protocol"].astype(str) == protocol]
        if len(r) != 1:
            raise RuntimeError(f"{model}/{protocol}: reference row not unique")
        return float(r.iloc[0]["mcc"])

    path = rdir / "seed_results.csv"
    df = pd.read_csv(path, keep_default_na=False)
    r = df[
        (df["protocol"].astype(str) == protocol)
        & (pd.to_numeric(df["seed"]).astype(int) == SEED)
    ]
    if len(r) != 1:
        raise RuntimeError(
            f"{model}/{protocol}: seed-0 reference row not unique"
        )
    return float(r.iloc[0]["test_mcc"])


def predict_scores(model, X):
    return model.predict_proba(X)[:, 1]


def predict_labels(model, X):
    return (predict_scores(model, X) >= THRESHOLD).astype("int8")


def warmup(model, X, n=32):
    n = min(n, len(X))
    _ = predict_scores(model, X[:n])


def worker_training(args):
    set_single_thread_env()
    h = heavy_imports()
    np = h["np"]

    root = project_root()
    cfg = load_selected_config(root, args.model, args.protocol, h)

    Xtr_path, _, ytr_path, _ = representation_paths(
        root, args.model, args.protocol
    )
    X = np.load(Xtr_path, mmap_mode="r")
    y = np.load(ytr_path, mmap_mode="r")

    model = build_model(args.model, cfg, h)
    gc.collect()

    monitor = RSSMonitor(h["psutil"]).start()
    cpu0 = time.process_time()
    wall0 = time.perf_counter()

    fit_model(args.model, model, X, y, cfg, h)

    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    memory = monitor.stop()

    model_path = save_model(
        root, args.model, args.protocol, model, h
    )

    result = {
        "status": "OK",
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "training",
        "benchmark_revision": BENCHMARK_REVISION,
        "input_representation": input_representation_name(args.model),
        "seed": SEED,
        "threads": 1,
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "training_wall_s": float(wall),
        "training_cpu_s": float(cpu),
        **memory,
        "model_size_mb": model_path.stat().st_size / (1024.0 ** 2),
        "model_path": str(model_path),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scikit_learn_version": h["sklearn"].__version__,
        "xgboost_version": h["xgboost"].__version__,
    }

    Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )


def single_record_latency(model, X, repeats, np):
    if len(X) == 0:
        raise RuntimeError("Empty test set")

    warmup(model, X[:1])
    pool = min(256, len(X))
    times = []

    for i in range(repeats):
        idx = i % pool
        t0 = time.perf_counter()
        _ = predict_scores(model, X[idx:idx + 1])
        times.append(time.perf_counter() - t0)

    arr = np.asarray(times, dtype=float)
    return {
        "single_record_repeats": int(repeats),
        "single_record_latency_median_us":
            float(np.median(arr) * 1e6),
        "single_record_latency_mean_us":
            float(np.mean(arr) * 1e6),
        "single_record_latency_p95_us":
            float(np.percentile(arr, 95) * 1e6),
    }


def batch_timing(model, X, batch_size, repeats, np):
    n = len(X)
    if batch_size == "full":
        Xb = X
        effective = n
        label = "full"
    else:
        effective = min(int(batch_size), n)
        Xb = X[:effective]
        label = str(effective)

    warmup(model, Xb)
    times = []

    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_scores(model, Xb)
        times.append(time.perf_counter() - t0)

    arr = np.asarray(times, dtype=float)
    med = float(np.median(arr))
    return {
        "batch_size": label,
        "effective_rows": int(effective),
        "repeats": int(repeats),
        "median_time_s": med,
        "mean_time_s": float(np.mean(arr)),
        "p95_time_s": float(np.percentile(arr, 95)),
        "throughput_rows_s":
            float(effective / med) if med > 0 else float("nan"),
    }


def measure_inference_ram(model, X, h):
    n = min(INFERENCE_RAM_BATCH, len(X))
    Xb = X[:n]
    warmup(model, Xb)

    gc.collect()
    monitor = RSSMonitor(h["psutil"]).start()

    # Repeat enough times to allow RSS sampler to observe the working set.
    for _ in range(10):
        _ = predict_scores(model, Xb)

    memory = monitor.stop()
    return {
        "inference_ram_batch_size": int(n),
        "inference_rss_start_mb": memory["rss_start_mb"],
        "inference_rss_end_mb": memory["rss_end_mb"],
        "inference_peak_rss_mb": memory["peak_rss_mb"],
        "inference_delta_peak_rss_mb": memory["delta_peak_rss_mb"],
    }


def worker_inference(args):
    set_single_thread_env()
    h = heavy_imports()
    np = h["np"]

    root = project_root()
    _, Xtest_path, _, ytest_path = representation_paths(
        root, args.model, args.protocol
    )
    X = np.load(Xtest_path, mmap_mode="r")
    y = np.load(ytest_path, mmap_mode="r")

    model, model_path, model_source = load_inference_model(
        root, args.model, args.protocol, h
    )

    # Mandatory predictive consistency check on full test.
    warmup(model, X[:32])
    scores = predict_scores(model, X)
    pred = (scores >= THRESHOLD).astype(np.int8)
    measured_mcc = float(h["matthews_corrcoef"](y, pred))
    reference_mcc = reference_seed0_mcc(
        root, args.model, args.protocol, h
    )
    abs_diff = abs(measured_mcc - reference_mcc)
    consistent = bool(abs_diff <= CONSISTENCY_ATOL)

    if not consistent:
        raise RuntimeError(
            f"Predictive consistency failed for {args.model}/{args.protocol}: "
            f"reference={reference_mcc:.15f}, measured={measured_mcc:.15f}, "
            f"abs_diff={abs_diff:.3e}, atol={CONSISTENCY_ATOL:.1e}"
        )

    del scores, pred
    gc.collect()

    latency = single_record_latency(
        model, X, SINGLE_RECORD_REPEATS, np
    )

    batches = []
    for b, repeats in BATCH_REPEATS.items():
        batches.append(batch_timing(model, X, b, repeats, np))
    batches.append(
        batch_timing(model, X, "full", FULL_REPEATS, np)
    )

    ram = measure_inference_ram(model, X, h)

    result = {
        "status": "OK",
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "phase": "inference",
        "benchmark_revision": BENCHMARK_REVISION,
        "input_representation": input_representation_name(args.model),
        "inference_model_source": model_source,
        "seed": SEED,
        "threads": 1,
        "test_rows": int(len(y)),
        "features": int(X.shape[1]),
        "threshold": THRESHOLD,
        "reference_mcc": reference_mcc,
        "measured_mcc": measured_mcc,
        "mcc_abs_diff": abs_diff,
        "consistency_atol": CONSISTENCY_ATOL,
        "predictive_consistent": consistent,
        **latency,
        **ram,
        "batches": batches,
        "model_size_mb": model_path.stat().st_size / (1024.0 ** 2),
        "model_path": str(model_path),
    }

    Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )


def valid_json(
    path: Path,
    phase: str,
    model: str,
    model_path: Path | None = None,
):
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("status") != "OK" or d.get("phase") != phase:
            return False

        if phase == "training":
            if model_path is not None and not model_path.exists():
                return False

            # v1 LR used a re-estimated scaler and must be repeated.
            if model == "LR":
                return (
                    d.get("benchmark_revision") in TRAINING_COMPATIBLE_REVISIONS
                    and d.get("input_representation")
                    == "step04_preprocessor_exact_scaled"
                )

            # Existing DT/RF/XGB/MLP training measurements remain valid.
            return True

        # Inference must always come from the corrected benchmark revision.
        return d.get("benchmark_revision") == BENCHMARK_REVISION

    except Exception:
        return False


def run_worker(script, model, protocol, phase, output, force=False):
    root = project_root()
    mpath = frozen_model_path(root, model, protocol)

    if not force and valid_json(
        output,
        phase,
        model,
        mpath if phase == "training" else None,
    ):
        print(
            f"[SKIP] {phase} | {model} | {protocol}",
            flush=True,
        )
        return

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
        f"[RUN] {phase} | {model} | {protocol}",
        flush=True,
    )
    subprocess.run(cmd, check=True, env=env)


def predictive_metrics(root, h):
    pd = h["pd"]
    path = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "predictive_consolidated"
        / "predictive_consolidated.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    d = pd.read_csv(path)
    return d[
        ["model", "protocol", "mcc_mean", "fnr_mean", "fpr_mean"]
    ].rename(
        columns={
            "mcc_mean": "test_mcc",
            "fnr_mean": "fnr",
            "fpr_mean": "fpr",
        }
    )


def consolidate(root: Path, raw_dir: Path):
    set_single_thread_env()
    h = heavy_imports()
    pd = h["pd"]
    np = h["np"]

    train_rows = []
    infer_summary = []
    batch_rows = []
    consistency_rows = []

    for model in MODELS:
        for protocol in PROTOCOLS:
            tp = raw_dir / f"{model}_{protocol}_training.json"
            ip = raw_dir / f"{model}_{protocol}_inference.json"

            tr = json.loads(tp.read_text(encoding="utf-8"))
            inf = json.loads(ip.read_text(encoding="utf-8"))

            train_rows.append({
                k: v for k, v in tr.items()
                if k not in {"status"}
            })

            consistency_rows.append({
                "model": model,
                "protocol": protocol,
                "reference_mcc": inf["reference_mcc"],
                "measured_mcc": inf["measured_mcc"],
                "mcc_abs_diff": inf["mcc_abs_diff"],
                "consistency_atol": inf["consistency_atol"],
                "predictive_consistent": inf["predictive_consistent"],
            })

            infer_summary.append({
                "model": model,
                "protocol": protocol,
                "test_rows": inf["test_rows"],
                "features": inf["features"],
                "single_record_latency_median_us":
                    inf["single_record_latency_median_us"],
                "single_record_latency_mean_us":
                    inf["single_record_latency_mean_us"],
                "single_record_latency_p95_us":
                    inf["single_record_latency_p95_us"],
                "inference_ram_batch_size":
                    inf["inference_ram_batch_size"],
                "inference_rss_start_mb":
                    inf["inference_rss_start_mb"],
                "inference_peak_rss_mb":
                    inf["inference_peak_rss_mb"],
                "inference_delta_peak_rss_mb":
                    inf["inference_delta_peak_rss_mb"],
                "model_size_mb": inf["model_size_mb"],
            })

            for b in inf["batches"]:
                batch_rows.append({
                    "model": model,
                    "protocol": protocol,
                    **b,
                })

    training = pd.DataFrame(train_rows)
    inference = pd.DataFrame(infer_summary)
    batches = pd.DataFrame(batch_rows)
    consistency = pd.DataFrame(consistency_rows)

    if not consistency["predictive_consistent"].all():
        raise RuntimeError("At least one predictive consistency check failed.")

    op = training[
        [
            "model", "protocol", "rows", "features",
            "training_wall_s", "training_cpu_s",
            "peak_rss_mb", "delta_peak_rss_mb",
            "model_size_mb",
        ]
    ].rename(
        columns={
            "rows": "training_rows",
            "features": "training_features",
            "peak_rss_mb": "training_peak_rss_mb",
            "delta_peak_rss_mb": "training_delta_peak_rss_mb",
        }
    ).merge(
        inference,
        on=["model", "protocol"],
        how="inner",
    )

    def batch_metric(size, column):
        d = batches[batches["batch_size"].astype(str) == str(size)]
        return d[["model", "protocol", column]].rename(
            columns={column: f"batch_{size}_{column}"}
        )

    for size in ["32", "256", "1024", "full"]:
        op = op.merge(
            batch_metric(size, "throughput_rows_s"),
            on=["model", "protocol"],
            how="left",
        )
        op = op.merge(
            batch_metric(size, "median_time_s"),
            on=["model", "protocol"],
            how="left",
        )

    pred = predictive_metrics(root, h)
    summary = pred.merge(op, on=["model", "protocol"], how="inner")

    out = operational_dir(root)
    training.to_csv(out / "operational_training.csv", index=False)
    batches.to_csv(out / "operational_inference_batches.csv", index=False)
    summary.to_csv(out / "operational_summary.csv", index=False)
    consistency.to_csv(out / "predictive_consistency.csv", index=False)

    pareto = summary[
        [
            "model",
            "protocol",
            "test_mcc",
            "fnr",
            "batch_1024_throughput_rows_s",
            "inference_peak_rss_mb",
            "single_record_latency_median_us",
            "training_wall_s",
            "model_size_mb_x",
        ]
    ].rename(
        columns={
            "batch_1024_throughput_rows_s":
                "throughput_1024_rows_s",
            "inference_peak_rss_mb":
                "inference_peak_rss_mb_batch1024",
            "model_size_mb_x": "model_size_mb",
        }
    )
    pareto.to_csv(out / "pareto_input.csv", index=False)

    write_paper_artifacts(root, summary, pareto)

    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 11 Definitive Operational Benchmark",
        "=" * 78,
        "",
        f"Predictive consistency tolerance: abs MCC diff <= {CONSISTENCY_ATOL:.1e}",
        f"All predictive consistency checks: {bool(consistency['predictive_consistent'].all())}",
        "",
    ]

    for protocol in PROTOCOLS:
        lines.append(protocol)
        part = summary[summary["protocol"] == protocol].sort_values(
            "test_mcc", ascending=False
        )
        for _, r in part.iterrows():
            lines.append(
                f"  {r['model']}: MCC={r['test_mcc']:.6f}, "
                f"FNR={r['fnr']:.6f}, "
                f"train={r['training_wall_s']:.3f}s, "
                f"latency={r['single_record_latency_median_us']:.3f}us, "
                f"throughput1024={r['batch_1024_throughput_rows_s']:.1f} rows/s, "
                f"infer_peak_RSS={r['inference_peak_rss_mb']:.3f}MB"
            )
        lines.append("")

    lines += [
        f"Benchmark revision: {BENCHMARK_REVISION}",
        "Operational policy:",
        "- fresh OS process per model x protocol x phase",
        "- one computational thread",
        "- preprocessing/scaling excluded from training time",
        "- single-record latency reported separately from batch throughput",
        "- inference RAM measured with batch=1024",
        "- Pareto input: maximize MCC and throughput; minimize FNR and inference RAM",
        "",
        "STEP11_OPERATIONAL_OK=True",
        "STEP11_PAPER_ARTIFACTS_OK=True",
    ]

    (out / "operational_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))


def write_paper_artifacts(root: Path, summary, pareto):
    table_dir = root / "paper" / "latex" / "tables"
    latex_fig_dir = root / "paper" / "latex" / "figures"
    data_dir = root / "paper" / "figure_data"
    pdf_dir = root / "paper" / "figures" / "pdf"
    png_dir = root / "paper" / "figures" / "png"

    for d in [table_dir, latex_fig_dir, data_dir, pdf_dir, png_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Main operational table.
    rows = []
    for protocol in PROTOCOLS:
        d = summary[summary["protocol"] == protocol].sort_values(
            "test_mcc", ascending=False
        )
        for _, r in d.iterrows():
            rows.append(
                " & ".join([
                    str(protocol).replace("_", r"\_"),
                    str(r["model"]),
                    f"{r['test_mcc']:.4f}",
                    f"{r['fnr']:.4f}",
                    f"{r['training_wall_s']:.2f}",
                    f"{r['single_record_latency_median_us']:.2f}",
                    f"{r['batch_1024_throughput_rows_s']:.1f}",
                    f"{r['inference_peak_rss_mb']:.1f}",
                    f"{r['model_size_mb_x']:.3f}",
                ]) + r" \\"
            )

    tex = r"""\begin{table*}[t]
\centering
\caption{Definitive CSE-CIC-IDS2018 operational benchmark. Training and inference were measured in isolated single-threaded processes. Inference RAM is measured using a fixed batch size of 1024.}
\label{tab:csecic2018_operational_definitive}
\small
\begin{tabular}{llrrrrrrr}
\toprule
Protocol & Model & MCC & FNR & Train (s) & Latency ($\mu$s) & Throughput$_{1024}$ & RSS (MB) & Size (MB) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (table_dir / "table_csecic2018_operational_definitive.tex").write_text(
        tex, encoding="utf-8"
    )

    pareto.to_csv(
        data_dir / "fig_csecic2018_operational_pareto_input.csv",
        index=False,
    )

    # Wide figure data.
    latency = summary.pivot(
        index="protocol",
        columns="model",
        values="single_record_latency_median_us",
    ).reset_index()
    training = summary.pivot(
        index="protocol",
        columns="model",
        values="training_wall_s",
    ).reset_index()
    throughput = summary.pivot(
        index="protocol",
        columns="model",
        values="batch_1024_throughput_rows_s",
    ).reset_index()
    ram = summary.pivot(
        index="protocol",
        columns="model",
        values="inference_peak_rss_mb",
    ).reset_index()

    latency.to_csv(
        data_dir / "fig_csecic2018_operational_latency.csv",
        index=False,
    )
    training.to_csv(
        data_dir / "fig_csecic2018_operational_training.csv",
        index=False,
    )
    throughput.to_csv(
        data_dir / "fig_csecic2018_operational_throughput1024.csv",
        index=False,
    )
    ram.to_csv(
        data_dir / "fig_csecic2018_operational_ram1024.csv",
        index=False,
    )

    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["P1 random", "P2 cross-day", "P3 clean cross-day"]
    x = np.arange(len(PROTOCOLS))
    width = 0.15

    def grouped_plot(wide, ylabel, basename, logy=False):
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        for i, model in enumerate(MODELS):
            vals = (
                wide.set_index("protocol")
                .reindex(PROTOCOLS)[model]
                .astype(float)
                .to_numpy()
            )
            ax.bar(
                x + (i - 2) * width,
                vals,
                width,
                label=model,
            )
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        if logy:
            ax.set_yscale("log")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            pdf_dir / f"{basename}.pdf",
            bbox_inches="tight",
        )
        fig.savefig(
            png_dir / f"{basename}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    grouped_plot(
        latency,
        "Median single-record latency (µs)",
        "fig_csecic2018_operational_latency",
        logy=True,
    )
    grouped_plot(
        training,
        "Training time (s)",
        "fig_csecic2018_operational_training",
        logy=True,
    )
    grouped_plot(
        throughput,
        "Batch-1024 throughput (rows/s)",
        "fig_csecic2018_operational_throughput1024",
        logy=True,
    )
    grouped_plot(
        ram,
        "Inference peak RSS at batch 1024 (MB)",
        "fig_csecic2018_operational_ram1024",
        logy=False,
    )

    wrappers = {
        "fig_csecic2018_operational_latency":
            "Single-record inference latency under controlled single-thread execution.",
        "fig_csecic2018_operational_training":
            "Training time under controlled single-thread execution.",
        "fig_csecic2018_operational_throughput1024":
            "Inference throughput for a fixed batch size of 1024 under controlled single-thread execution.",
        "fig_csecic2018_operational_ram1024":
            "Inference peak RSS for a fixed batch size of 1024 under controlled single-thread execution.",
    }

    for base, caption in wrappers.items():
        (latex_fig_dir / f"{base}.tex").write_text(
            "\\begin{figure*}[t]\n"
            "\\centering\n"
            f"\\includegraphics[width=0.92\\linewidth]{{figures/pdf/{base}.pdf}}\n"
            f"\\caption{{CSE-CIC-IDS2018 {caption}}}\n"
            f"\\label{{fig:{base.replace('_','-')}}}\n"
            "\\end{figure*}\n",
            encoding="utf-8",
        )

    artifacts = [
        ("table", "paper/latex/tables/table_csecic2018_operational_definitive.tex"),
        ("figure_data", "paper/figure_data/fig_csecic2018_operational_pareto_input.csv"),
        ("figure_data", "paper/figure_data/fig_csecic2018_operational_latency.csv"),
        ("figure_data", "paper/figure_data/fig_csecic2018_operational_training.csv"),
        ("figure_data", "paper/figure_data/fig_csecic2018_operational_throughput1024.csv"),
        ("figure_data", "paper/figure_data/fig_csecic2018_operational_ram1024.csv"),
    ]

    for base in wrappers:
        artifacts += [
            ("figure_pdf", f"paper/figures/pdf/{base}.pdf"),
            ("figure_png", f"paper/figures/png/{base}.png"),
            ("figure_tex", f"paper/latex/figures/{base}.tex"),
        ]

    import pandas as pd
    pd.DataFrame(
        artifacts,
        columns=["artifact_type", "relative_path"],
    ).to_csv(
        operational_dir(root) / "paper_artifacts_manifest.csv",
        index=False,
    )


def driver(force=False):
    root = project_root()
    script = Path(__file__).resolve()
    out = operational_dir(root)
    raw = out / "raw"

    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    # Precompute/verify exact predictive representations outside timed workers.
    # LR: rebuild from scaler parameters frozen in Step 04 preprocessor.npz.
    # MLP: reuse the exact scaled cache used in Step 09.
    for protocol in PROTOCOLS:
        ensure_lr_exact_scaled_cache(root, protocol, force=False)
        verify_mlp_predictive_cache(root, protocol)

    # Phase 1: isolated training + model serialization.
    # Existing DT/RF/XGB/MLP training JSONs remain valid.
    # LR training JSONs produced by 11v2 exact preprocessing also remain valid.
    # Inference JSONs must belong to the current benchmark revision.
    for model in MODELS:
        for protocol in PROTOCOLS:
            output = raw / f"{model}_{protocol}_training.json"
            run_worker(
                script,
                model,
                protocol,
                "training",
                output,
                force=force,
            )

    # Phase 2: isolated inference + consistency + timings.
    for model in MODELS:
        for protocol in PROTOCOLS:
            output = raw / f"{model}_{protocol}_inference.json"
            run_worker(
                script,
                model,
                protocol,
                "inference",
                output,
                force=force,
            )

    consolidate(root, raw)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--worker",
        choices=["training", "inference"],
        default=None,
    )
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--protocol", choices=PROTOCOLS)
    p.add_argument("--output")
    p.add_argument(
        "--force",
        action="store_true",
        help="Repeat completed worker outputs.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.worker:
        if not (args.model and args.protocol and args.output):
            raise SystemExit(
                "--worker requires --model, --protocol and --output"
            )
        if args.worker == "training":
            worker_training(args)
        else:
            worker_inference(args)
    else:
        driver(force=args.force)


if __name__ == "__main__":
    main()
