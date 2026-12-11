#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

DATASET = "CICIDS2017"
BENIGN_TOKEN = "BENIGN"
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]


class ResourceSampler:
    def __init__(self, interval_s=0.05):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()

    def _cpu(self):
        t = self.process.cpu_times()
        return float(t.user + t.system)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval_s)

    def __enter__(self):
        self.rss_start = self.process.memory_info().rss
        self.peak_rss = self.rss_start
        self.cpu_start = self._cpu()
        self.wall_start = time.perf_counter()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.wall_end = time.perf_counter()
        self.cpu_end = self._cpu()
        self.stop_event.set()
        self.thread.join(timeout=2.0)
        self.rss_end = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, self.rss_end)

    def metrics(self):
        mb = 1024.0 ** 2
        return {
            "wall_time_s": self.wall_end - self.wall_start,
            "process_cpu_time_s": self.cpu_end - self.cpu_start,
            "rss_start_mb": self.rss_start / mb,
            "rss_end_mb": self.rss_end / mb,
            "peak_rss_mb": self.peak_rss / mb,
            "delta_peak_rss_mb": (self.peak_rss - self.rss_start) / mb,
        }


def project_root():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd
    raise RuntimeError("Could not infer OpenIDSBench project root.")


def setup_logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("openidsbench.cicids2017.preprocess")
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


def normalize_columns(df):
    df.columns = [" ".join(str(c).strip().split()) for c in df.columns]
    if len(df.columns) != len(set(df.columns)):
        raise RuntimeError("Column normalization produced duplicate names.")
    return df


def find_label(columns):
    matches = [c for c in columns if str(c).strip().lower() == "label"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one Label column; found {matches}")
    return matches[0]


def binary_label(series):
    s = series.astype("string").str.strip()
    if s.isna().any():
        raise RuntimeError("Missing target label detected.")
    return (s.str.upper() != BENIGN_TOKEN).astype(np.int8).to_numpy()


def read_split(path, expected_columns=None):
    df = normalize_columns(pd.read_csv(path, low_memory=False))
    if expected_columns is not None and list(df.columns) != list(expected_columns):
        raise RuntimeError(f"Schema mismatch in {path}")
    return df


def numeric_frame(df, predictors):
    bad = [c for c in predictors if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise RuntimeError(f"Non-numeric predictors found: {bad}")
    X = df[predictors].astype(np.float32, copy=True)
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    return X


def detect_train_only_drops(X_train):
    rows = []
    for c in X_train.columns:
        s = X_train[c].dropna()
        if len(s) == 0:
            rows.append({
                "feature": c,
                "reason": "all_missing_in_train",
                "train_nonmissing_unique_count": 0,
            })
        else:
            n = int(s.drop_duplicates().head(2).shape[0])
            if n <= 1:
                rows.append({
                    "feature": c,
                    "reason": "constant_in_train",
                    "train_nonmissing_unique_count": n,
                })
    return pd.DataFrame(
        rows,
        columns=["feature", "reason", "train_nonmissing_unique_count"],
    )


def save_npy(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return sha256_file(path)


def main():
    root = project_root()
    split_root = root / "datasets" / DATASET / "splits"
    out_root = root / "datasets" / DATASET / "preprocessed"
    artifacts_root = root / "datasets" / DATASET / "artifacts" / "preprocessors"
    log_dir = root / "logs" / DATASET

    out_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_dir / "04_preprocess.log")

    # Verify all frozen split hashes.
    expected = {}
    for line in (split_root / "split_hashes.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest

    for rel, digest in expected.items():
        current = sha256_file(split_root / rel)
        if current != digest:
            raise RuntimeError(f"Step 03 split hash mismatch: {rel}")
    logger.info("All Step 03 split hashes match.")

    protocol_rows = []
    split_rows = []
    dropped_rows = []
    hash_lines = []

    with ResourceSampler() as sampler:
        for protocol in PROTOCOLS:
            logger.info("Preprocessing %s", protocol)
            src = split_root / protocol
            dst = out_root / protocol
            art = artifacts_root / protocol
            dst.mkdir(parents=True, exist_ok=True)
            art.mkdir(parents=True, exist_ok=True)

            train_df = read_split(src / "train.csv")
            schema = list(train_df.columns)
            label_col = find_label(schema)
            predictors = [c for c in schema if c != label_col]

            X_train_all = numeric_frame(train_df, predictors)
            dropped_df = detect_train_only_drops(X_train_all)
            dropped = set(dropped_df["feature"].tolist()) if len(dropped_df) else set()
            kept = [c for c in predictors if c not in dropped]

            if not kept:
                raise RuntimeError(f"No predictors remain for {protocol}")

            for _, r in dropped_df.iterrows():
                dropped_rows.append({"protocol": protocol, **r.to_dict()})

            logger.info(
                "%s | input=%d dropped=%d kept=%d",
                protocol, len(predictors), len(dropped_df), len(kept)
            )

            X_train_fit = X_train_all[kept]
            train_nonfinite_to_nan = int(X_train_fit.isna().sum().sum())

            t0 = time.perf_counter()
            imputer = SimpleImputer(strategy="median")
            X_train_unscaled = imputer.fit_transform(X_train_fit)
            imputer_fit_s = time.perf_counter() - t0
            X_train_unscaled = np.asarray(X_train_unscaled, dtype=np.float32, order="C")

            if X_train_unscaled.shape[1] != len(kept):
                raise RuntimeError(f"Feature count changed unexpectedly in {protocol}")
            if not np.isfinite(X_train_unscaled).all():
                raise RuntimeError(f"Non-finite train values remain after imputation in {protocol}")

            t1 = time.perf_counter()
            scaler = StandardScaler(copy=True)
            scaler.fit(X_train_unscaled)
            scaler_fit_s = time.perf_counter() - t1

            X_train_scaled = scaler.transform(X_train_unscaled)
            X_train_scaled = np.asarray(X_train_scaled, dtype=np.float32, order="C")
            if not np.isfinite(X_train_scaled).all():
                raise RuntimeError(f"Non-finite train values remain after scaling in {protocol}")

            y_train = binary_label(train_df[label_col])

            # Save fitted artifacts.
            joblib.dump(imputer, art / "median_imputer.joblib", compress=3)
            joblib.dump(scaler, art / "standard_scaler.joblib", compress=3)
            pd.DataFrame({
                "feature_index": np.arange(len(kept), dtype=int),
                "feature": kept,
            }).to_csv(art / "feature_names.csv", index=False)
            dropped_df.to_csv(art / "dropped_train_only_features.csv", index=False)

            metadata = {
                "dataset": DATASET,
                "protocol": protocol,
                "label_column": label_col,
                "binary_mapping": {"BENIGN": 0, "ALL_OTHER_LABELS": 1},
                "input_predictor_count": len(predictors),
                "output_predictor_count": len(kept),
                "infinity_policy": "replace +/-inf with NaN before imputation",
                "imputation": "median fitted on train only",
                "scaled_variant": "StandardScaler fitted on train only",
                "unscaled_variant": "median-imputed numeric features without scaling",
                "constant_feature_policy": "drop constant/all-missing predictors detected on train only",
                "dtype": "float32",
            }
            (art / "preprocessing_metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )

            train_hashes = {
                "unscaled/X_train.npy": save_npy(dst / "unscaled" / "X_train.npy", X_train_unscaled),
                "scaled/X_train.npy": save_npy(dst / "scaled" / "X_train.npy", X_train_scaled),
                "y_train.npy": save_npy(dst / "y_train.npy", y_train.astype(np.int8, copy=False)),
            }
            for rel, digest in train_hashes.items():
                hash_lines.append(f"{digest}  {protocol}/{rel}")

            split_rows.append({
                "protocol": protocol,
                "split": "train",
                "rows": len(train_df),
                "features": len(kept),
                "benign_rows": int((y_train == 0).sum()),
                "attack_rows": int((y_train == 1).sum()),
                "attack_fraction": float((y_train == 1).mean()),
                "nonfinite_normalized_to_nan": train_nonfinite_to_nan,
                "unscaled_size_mb": X_train_unscaled.nbytes / (1024.0 ** 2),
                "scaled_size_mb": X_train_scaled.nbytes / (1024.0 ** 2),
            })

            del X_train_all, X_train_fit, X_train_unscaled, X_train_scaled, y_train, train_df

            # Validation and test: transform only, never refit.
            for split_name in ["validation", "test"]:
                df = read_split(src / f"{split_name}.csv", expected_columns=schema)
                y = binary_label(df[label_col])
                X = numeric_frame(df, kept)
                nonfinite_to_nan = int(X.isna().sum().sum())

                X_unscaled = imputer.transform(X)
                X_unscaled = np.asarray(X_unscaled, dtype=np.float32, order="C")
                if not np.isfinite(X_unscaled).all():
                    raise RuntimeError(f"Non-finite values remain after imputation in {protocol}/{split_name}")

                X_scaled = scaler.transform(X_unscaled)
                X_scaled = np.asarray(X_scaled, dtype=np.float32, order="C")
                if not np.isfinite(X_scaled).all():
                    raise RuntimeError(f"Non-finite values remain after scaling in {protocol}/{split_name}")

                h1 = save_npy(dst / "unscaled" / f"X_{split_name}.npy", X_unscaled)
                h2 = save_npy(dst / "scaled" / f"X_{split_name}.npy", X_scaled)
                h3 = save_npy(dst / f"y_{split_name}.npy", y.astype(np.int8, copy=False))
                hash_lines += [
                    f"{h1}  {protocol}/unscaled/X_{split_name}.npy",
                    f"{h2}  {protocol}/scaled/X_{split_name}.npy",
                    f"{h3}  {protocol}/y_{split_name}.npy",
                ]

                split_rows.append({
                    "protocol": protocol,
                    "split": split_name,
                    "rows": len(df),
                    "features": len(kept),
                    "benign_rows": int((y == 0).sum()),
                    "attack_rows": int((y == 1).sum()),
                    "attack_fraction": float((y == 1).mean()),
                    "nonfinite_normalized_to_nan": nonfinite_to_nan,
                    "unscaled_size_mb": X_unscaled.nbytes / (1024.0 ** 2),
                    "scaled_size_mb": X_scaled.nbytes / (1024.0 ** 2),
                })

                del X, X_unscaled, X_scaled, y, df

            for artifact_name in [
                "median_imputer.joblib",
                "standard_scaler.joblib",
                "feature_names.csv",
                "dropped_train_only_features.csv",
                "preprocessing_metadata.json",
            ]:
                p = art / artifact_name
                hash_lines.append(
                    f"{sha256_file(p)}  ../artifacts/preprocessors/{protocol}/{artifact_name}"
                )

            protocol_rows.append({
                "protocol": protocol,
                "input_predictors": len(predictors),
                "dropped_train_only_features": len(dropped_df),
                "output_predictors": len(kept),
                "imputer_fit_time_s": imputer_fit_s,
                "scaler_fit_time_s": scaler_fit_s,
            })
            logger.info("%s completed", protocol)

    protocol_df = pd.DataFrame(protocol_rows)
    split_df = pd.DataFrame(split_rows)
    dropped_all = pd.DataFrame(
        dropped_rows,
        columns=["protocol", "feature", "reason", "train_nonmissing_unique_count"],
    )

    protocol_df.to_csv(out_root / "preprocessing_protocol_summary.csv", index=False)
    split_df.to_csv(out_root / "preprocessing_split_summary.csv", index=False)
    dropped_all.to_csv(out_root / "dropped_features_by_protocol.csv", index=False)
    (out_root / "preprocessed_hashes.sha256").write_text(
        "\n".join(hash_lines) + "\n", encoding="utf-8"
    )

    op = sampler.metrics()
    pd.DataFrame([{
        "dataset": DATASET,
        "step": "04_preprocess",
        **op,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
    }]).to_csv(out_root / "preprocessing_operational_metrics.csv", index=False)

    lines = [
        f"OpenIDSBench - {DATASET} - Step 04 Preprocessing",
        "=" * 76,
        "",
        "POLICY",
        "- Label excluded from predictors.",
        "- BENIGN=0; every other label=1.",
        "- +/-inf converted to NaN.",
        "- Constant/all-missing predictors detected from TRAIN ONLY.",
        "- Median imputation fitted on TRAIN ONLY.",
        "- StandardScaler fitted on TRAIN ONLY.",
        "- Validation/test transformed only; never refitted.",
        "- Dense float32 arrays saved for scaled and unscaled variants.",
        "",
        "PROTOCOL SUMMARY",
    ]
    for _, r in protocol_df.iterrows():
        lines.append(
            f"{r['protocol']}: input={int(r['input_predictors'])}, "
            f"dropped={int(r['dropped_train_only_features'])}, "
            f"output={int(r['output_predictors'])}"
        )
    lines += ["", "SPLIT SUMMARY"]
    for _, r in split_df.iterrows():
        lines.append(
            f"{r['protocol']} | {r['split']}: rows={int(r['rows'])}, "
            f"features={int(r['features'])}, attack_fraction={r['attack_fraction']:.6f}, "
            f"nonfinite_to_nan={int(r['nonfinite_normalized_to_nan'])}"
        )
    lines += [
        "",
        "OPERATIONAL",
        f"Wall time: {op['wall_time_s']:.3f} s",
        f"Peak RSS: {op['peak_rss_mb']:.3f} MB",
    ]
    (out_root / "preprocessing_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info("Preprocessing completed successfully.")
    print()
    print("CICIDS2017 - preprocessing protocol summary")
    print("------------------------------------------")
    print(protocol_df.to_string(index=False))
    print()
    print("CICIDS2017 - preprocessing split summary")
    print("---------------------------------------")
    print(split_df[[
        "protocol", "split", "rows", "features", "attack_fraction", "nonfinite_normalized_to_nan"
    ]].to_string(index=False))
    print()
    print("CICIDS2017 - dropped features")
    print("----------------------------")
    print(dropped_all.to_string(index=False) if len(dropped_all) else "None")
    print()
    print("Outputs:", out_root)


if __name__ == "__main__":
    main()
