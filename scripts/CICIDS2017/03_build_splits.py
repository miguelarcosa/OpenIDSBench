
#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 03: build evaluation protocols.

Protocols
---------
P1_random
    Raw pooled CICIDS2017; stratified 70/15/15 split, seed=0.

P2_cross_day
    Raw files grouped by day:
      train      = Monday + Tuesday + Wednesday
      validation = Thursday
      test       = Friday
    No cleaning or decontamination. This is the raw cross-day baseline.

P3_clean_cross_day
    Cleaned files from Step 02 with the same day assignment.
    Additional controls:
      1. Global deduplication within each split on predictors + binary label.
      2. Remove from validation every exact predictor vector seen in train.
      3. Remove from test every exact predictor vector seen in train OR the
         retained validation set.
    Exact overlap candidates are first found by deterministic 64-bit row
    fingerprints and then verified by exact predictor-value equality.

Notes
-----
* No imputation, scaling, feature selection, constant-feature removal or
  modeling is performed here.
* Original multiclass Label is preserved in split CSVs.
* The binary target is derived later as BENIGN=0, all other labels=1.
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.model_selection import StratifiedShuffleSplit


DATASET = "CICIDS2017"
SEED = 0
BENIGN_TOKEN = "BENIGN"

PROTOCOLS = {
    "P1_random": {
        "description": "Raw pooled corpus; stratified random 70/15/15 split.",
        "source": "raw",
    },
    "P2_cross_day": {
        "description": (
            "Raw cross-day split: Monday-Wednesday train, "
            "Thursday validation, Friday test."
        ),
        "source": "raw",
    },
    "P3_clean_cross_day": {
        "description": (
            "Clean cross-day split with within-split deduplication and "
            "verified zero exact predictor overlap across train/validation/test."
        ),
        "source": "cleaned",
    },
}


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
    logger = logging.getLogger("openidsbench.cicids2017.splits")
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
    cols = [" ".join(str(c).strip().split()) for c in df.columns]
    if len(cols) != len(set(cols)):
        raise RuntimeError("Column normalization produced duplicate names.")
    df.columns = cols
    return df


def find_label(columns):
    matches = [c for c in columns if c.strip().lower() == "label"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one Label column; found {matches}")
    return matches[0]


def binary_label(series):
    s = series.astype("string").str.strip()
    if s.isna().any():
        raise RuntimeError("Missing Label detected.")
    return (s.str.upper() != BENIGN_TOKEN).astype(np.int8).to_numpy()


def row_hash(df):
    return pd.util.hash_pandas_object(
        df,
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64, copy=False)


def canonical_value(v):
    if pd.isna(v):
        return ("__NA__",)
    if isinstance(v, np.generic):
        v = v.item()
    return v


def exact_key_from_row(row, predictors):
    return tuple(canonical_value(v) for v in row[predictors].tolist())


def day_from_name(name):
    low = Path(name).name.lower()
    if low.startswith("monday"):
        return "Monday"
    if low.startswith("tuesday"):
        return "Tuesday"
    if low.startswith("wednesday"):
        return "Wednesday"
    if low.startswith("thursday"):
        return "Thursday"
    if low.startswith("friday"):
        return "Friday"
    raise ValueError(f"Could not infer weekday from filename: {name}")


def day_rank(day):
    order = {
        "Monday": 1,
        "Tuesday": 2,
        "Wednesday": 3,
        "Thursday": 4,
        "Friday": 5,
    }
    return order[day]


def period_rank(name):
    low = Path(name).name.lower()
    if "morning" in low:
        return 1
    if "afternoon" in low:
        return 2
    return 0


def ordered_manifest_rows(df, path_col):
    tmp = df.copy()
    tmp["day"] = tmp[path_col].map(day_from_name)
    tmp["day_rank"] = tmp["day"].map(day_rank)
    tmp["period_rank"] = tmp[path_col].map(period_rank)
    tmp["basename"] = tmp[path_col].map(lambda x: Path(x).name.lower())
    return tmp.sort_values(
        ["day_rank", "period_rank", "basename"]
    ).reset_index(drop=True)


def read_frames(base_dir, paths, logger, label):
    frames = []
    schema = None

    for i, rel in enumerate(paths):
        path = base_dir / rel
        logger.info(
            "%s [%d/%d] loading %s",
            label,
            i + 1,
            len(paths),
            rel,
        )
        df = normalize_columns(pd.read_csv(path, low_memory=False))

        if schema is None:
            schema = list(df.columns)
        elif list(df.columns) != schema:
            raise RuntimeError(f"Schema mismatch in {rel}")

        frames.append(df)

    if not frames:
        raise RuntimeError(f"No frames supplied for {label}")

    return pd.concat(frames, ignore_index=True)


def write_split(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return sha256_file(path)


def split_stats(protocol, split, df, label_col):
    y = binary_label(df[label_col])
    benign = int((y == 0).sum())
    attack = int((y == 1).sum())
    n = len(df)

    return {
        "dataset": DATASET,
        "protocol": protocol,
        "split": split,
        "rows": n,
        "benign_rows": benign,
        "attack_rows": attack,
        "attack_fraction": attack / n if n else np.nan,
    }


def fingerprint_overlap(left, right, predictors):
    left_h = row_hash(left[predictors])
    right_h = row_hash(right[predictors])

    left_unique = np.unique(left_h)
    shared_hashes = np.intersect1d(
        left_unique,
        np.unique(right_h),
        assume_unique=True,
    )

    if not len(shared_hashes):
        return {
            "shared_fingerprints": 0,
            "right_rows_affected_fingerprint": 0,
        }

    right_affected = int(np.isin(right_h, shared_hashes).sum())

    return {
        "shared_fingerprints": int(len(shared_hashes)),
        "right_rows_affected_fingerprint": right_affected,
    }


def exact_overlap_keys(left, right, predictors):
    """
    Find exact predictor vectors present in both dataframes.
    Fingerprints identify candidates; exact tuples verify equality.
    Returns the exact keys that occur in both.
    """
    left_h = row_hash(left[predictors])
    right_h = row_hash(right[predictors])

    shared_hashes = np.intersect1d(
        np.unique(left_h),
        np.unique(right_h),
        assume_unique=True,
    )

    if not len(shared_hashes):
        return set(), 0

    shared_set = set(int(x) for x in shared_hashes.tolist())

    left_positions = np.flatnonzero(
        np.fromiter(
            (int(h) in shared_set for h in left_h),
            dtype=bool,
            count=len(left_h),
        )
    )

    right_positions = np.flatnonzero(
        np.fromiter(
            (int(h) in shared_set for h in right_h),
            dtype=bool,
            count=len(right_h),
        )
    )

    left_keys_by_hash = {}

    for pos in left_positions:
        h = int(left_h[pos])
        key = exact_key_from_row(left.iloc[pos], predictors)
        left_keys_by_hash.setdefault(h, set()).add(key)

    exact_keys = set()
    affected_right = 0

    for pos in right_positions:
        h = int(right_h[pos])
        key = exact_key_from_row(right.iloc[pos], predictors)

        if key in left_keys_by_hash.get(h, set()):
            exact_keys.add((h, key))
            affected_right += 1

    return exact_keys, affected_right


def remove_exact_overlap(reference, target, predictors):
    exact_keys, affected = exact_overlap_keys(
        reference,
        target,
        predictors,
    )

    if not exact_keys:
        return target.copy(), 0

    target_h = row_hash(target[predictors])

    mask = np.zeros(len(target), dtype=bool)

    candidate_hashes = set(h for h, _ in exact_keys)

    for pos, h in enumerate(target_h):
        ih = int(h)
        if ih not in candidate_hashes:
            continue

        key = exact_key_from_row(target.iloc[pos], predictors)

        if (ih, key) in exact_keys:
            mask[pos] = True

    cleaned = target.loc[~mask].reset_index(drop=True)

    if int(mask.sum()) != affected:
        raise RuntimeError(
            "Exact overlap verification/removal count mismatch."
        )

    return cleaned, int(mask.sum())


def exact_deduplicate_predictors_label(df, predictors, label_col):
    """
    Remove exact cross-file duplicates within a combined split.
    Uses fingerprint candidate grouping then exact predictor + binary-label keys.
    """
    y = binary_label(df[label_col])
    pred_h = row_hash(df[predictors])

    seen_by_hash = {}
    keep = np.ones(len(df), dtype=bool)
    removed = 0

    for pos, h in enumerate(pred_h):
        ih = int(h)
        key = (
            exact_key_from_row(df.iloc[pos], predictors),
            int(y[pos]),
        )

        bucket = seen_by_hash.setdefault(ih, set())

        if key in bucket:
            keep[pos] = False
            removed += 1
        else:
            bucket.add(key)

    return df.loc[keep].reset_index(drop=True), removed


def save_protocol(protocol_dir, train, val, test):
    digests = {}

    for split, frame in (
        ("train", train),
        ("validation", val),
        ("test", test),
    ):
        path = protocol_dir / f"{split}.csv"
        digests[split] = write_split(frame, path)

    return digests


def main():
    root = project_root()

    raw_dir = root / "datasets" / DATASET / "raw"
    interim_dir = root / "datasets" / DATASET / "interim"
    audit_dir = root / "datasets" / DATASET / "audit"
    split_dir = root / "datasets" / DATASET / "splits"
    log_dir = root / "logs" / DATASET

    split_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "03_build_splits.log")

    source_manifest = ordered_manifest_rows(
        pd.read_csv(audit_dir / "source_files.csv"),
        "source_file",
    )

    clean_manifest = ordered_manifest_rows(
        pd.read_csv(interim_dir / "cleaning_report.csv"),
        "cleaned_file",
    )

    # Verify cleaned hashes.
    cleaned_hash_map = {}
    for line in (interim_dir / "cleaned_hashes.sha256").read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            cleaned_hash_map[rel] = digest

    for rel in clean_manifest["cleaned_file"]:
        path = interim_dir / rel
        if sha256_file(path) != cleaned_hash_map.get(rel):
            raise RuntimeError(f"Cleaned file hash mismatch: {rel}")

    logger.info("All Step 02 cleaned hashes match.")

    protocol_rows = []
    manifest_rows = []
    overlap_rows = []
    hash_lines = []
    p3_control_rows = []

    with ResourceSampler() as sampler:
        # ------------------------------------------------------------------
        # P1: raw pooled random 70/15/15
        # ------------------------------------------------------------------
        logger.info("Building P1_random.")

        raw_all = read_frames(
            raw_dir,
            source_manifest["source_file"].tolist(),
            logger,
            "P1 raw pool",
        )

        label_col = find_label(raw_all.columns)
        predictors = [c for c in raw_all.columns if c != label_col]
        y_all = binary_label(raw_all[label_col])

        splitter1 = StratifiedShuffleSplit(
            n_splits=1,
            train_size=0.70,
            random_state=SEED,
        )

        train_idx, temp_idx = next(
            splitter1.split(np.zeros(len(y_all)), y_all)
        )

        y_temp = y_all[temp_idx]

        splitter2 = StratifiedShuffleSplit(
            n_splits=1,
            train_size=0.50,
            random_state=SEED,
        )

        val_local, test_local = next(
            splitter2.split(np.zeros(len(y_temp)), y_temp)
        )

        val_idx = temp_idx[val_local]
        test_idx = temp_idx[test_local]

        p1_train = raw_all.iloc[train_idx].reset_index(drop=True)
        p1_val = raw_all.iloc[val_idx].reset_index(drop=True)
        p1_test = raw_all.iloc[test_idx].reset_index(drop=True)

        p1_dir = split_dir / "P1_random"
        p1_hashes = save_protocol(
            p1_dir,
            p1_train,
            p1_val,
            p1_test,
        )

        for split, frame in (
            ("train", p1_train),
            ("validation", p1_val),
            ("test", p1_test),
        ):
            manifest_rows.append(split_stats(
                "P1_random",
                split,
                frame,
                label_col,
            ))
            hash_lines.append(
                f"{p1_hashes[split]}  P1_random/{split}.csv"
            )

        for left_name, left, right_name, right in (
            ("train", p1_train, "validation", p1_val),
            ("train", p1_train, "test", p1_test),
            ("validation", p1_val, "test", p1_test),
        ):
            stats = fingerprint_overlap(left, right, predictors)
            overlap_rows.append({
                "protocol": "P1_random",
                "left_split": left_name,
                "right_split": right_name,
                **stats,
                "exact_overlap_verified": False,
                "exact_shared_predictor_vectors": np.nan,
                "right_rows_removed_for_overlap": 0,
            })

        del raw_all, y_all, p1_train, p1_val, p1_test

        # ------------------------------------------------------------------
        # P2: raw cross-day
        # ------------------------------------------------------------------
        logger.info("Building P2_cross_day.")

        train_paths = source_manifest[
            source_manifest["day"].isin(["Monday", "Tuesday", "Wednesday"])
        ]["source_file"].tolist()

        val_paths = source_manifest[
            source_manifest["day"] == "Thursday"
        ]["source_file"].tolist()

        test_paths = source_manifest[
            source_manifest["day"] == "Friday"
        ]["source_file"].tolist()

        p2_train = read_frames(raw_dir, train_paths, logger, "P2 train")
        p2_val = read_frames(raw_dir, val_paths, logger, "P2 validation")
        p2_test = read_frames(raw_dir, test_paths, logger, "P2 test")

        if list(p2_train.columns) != list(p2_val.columns) or \
           list(p2_train.columns) != list(p2_test.columns):
            raise RuntimeError("P2 schema mismatch.")

        label_col = find_label(p2_train.columns)
        predictors = [c for c in p2_train.columns if c != label_col]

        p2_dir = split_dir / "P2_cross_day"
        p2_hashes = save_protocol(
            p2_dir,
            p2_train,
            p2_val,
            p2_test,
        )

        for split, frame in (
            ("train", p2_train),
            ("validation", p2_val),
            ("test", p2_test),
        ):
            manifest_rows.append(split_stats(
                "P2_cross_day",
                split,
                frame,
                label_col,
            ))
            hash_lines.append(
                f"{p2_hashes[split]}  P2_cross_day/{split}.csv"
            )

        for left_name, left, right_name, right in (
            ("train", p2_train, "validation", p2_val),
            ("train", p2_train, "test", p2_test),
            ("validation", p2_val, "test", p2_test),
        ):
            stats = fingerprint_overlap(left, right, predictors)
            overlap_rows.append({
                "protocol": "P2_cross_day",
                "left_split": left_name,
                "right_split": right_name,
                **stats,
                "exact_overlap_verified": False,
                "exact_shared_predictor_vectors": np.nan,
                "right_rows_removed_for_overlap": 0,
            })

        del p2_train, p2_val, p2_test

        # ------------------------------------------------------------------
        # P3: cleaned cross-day + global within-split dedup + exact no-overlap
        # ------------------------------------------------------------------
        logger.info("Building P3_clean_cross_day.")

        train_clean_paths = clean_manifest[
            clean_manifest["day"].isin(["Monday", "Tuesday", "Wednesday"])
        ]["cleaned_file"].tolist()

        val_clean_paths = clean_manifest[
            clean_manifest["day"] == "Thursday"
        ]["cleaned_file"].tolist()

        test_clean_paths = clean_manifest[
            clean_manifest["day"] == "Friday"
        ]["cleaned_file"].tolist()

        p3_train = read_frames(
            interim_dir,
            train_clean_paths,
            logger,
            "P3 train cleaned",
        )

        p3_val = read_frames(
            interim_dir,
            val_clean_paths,
            logger,
            "P3 validation cleaned",
        )

        p3_test = read_frames(
            interim_dir,
            test_clean_paths,
            logger,
            "P3 test cleaned",
        )

        if list(p3_train.columns) != list(p3_val.columns) or \
           list(p3_train.columns) != list(p3_test.columns):
            raise RuntimeError("P3 schema mismatch.")

        label_col = find_label(p3_train.columns)
        predictors = [c for c in p3_train.columns if c != label_col]

        # Cross-file duplicates within each combined split.
        p3_train_before = len(p3_train)
        p3_train, train_dup_removed = exact_deduplicate_predictors_label(
            p3_train,
            predictors,
            label_col,
        )

        p3_val_before = len(p3_val)
        p3_val, val_dup_removed = exact_deduplicate_predictors_label(
            p3_val,
            predictors,
            label_col,
        )

        p3_test_before = len(p3_test)
        p3_test, test_dup_removed = exact_deduplicate_predictors_label(
            p3_test,
            predictors,
            label_col,
        )

        p3_control_rows += [
            {
                "stage": "within_split_dedup",
                "split": "train",
                "rows_before": p3_train_before,
                "rows_removed": train_dup_removed,
                "rows_after": len(p3_train),
            },
            {
                "stage": "within_split_dedup",
                "split": "validation",
                "rows_before": p3_val_before,
                "rows_removed": val_dup_removed,
                "rows_after": len(p3_val),
            },
            {
                "stage": "within_split_dedup",
                "split": "test",
                "rows_before": p3_test_before,
                "rows_removed": test_dup_removed,
                "rows_after": len(p3_test),
            },
        ]

        # Remove validation vectors seen in train.
        val_before_overlap = len(p3_val)

        exact_keys_tv, exact_tv_affected = exact_overlap_keys(
            p3_train,
            p3_val,
            predictors,
        )

        p3_val, val_overlap_removed = remove_exact_overlap(
            p3_train,
            p3_val,
            predictors,
        )

        if val_overlap_removed != exact_tv_affected:
            raise RuntimeError("Train-validation removal mismatch.")

        p3_control_rows.append({
            "stage": "cross_split_overlap_removal",
            "split": "validation",
            "rows_before": val_before_overlap,
            "rows_removed": val_overlap_removed,
            "rows_after": len(p3_val),
        })

        # Test cannot overlap with either train or retained validation.
        test_before_train_overlap = len(p3_test)

        p3_test, test_train_removed = remove_exact_overlap(
            p3_train,
            p3_test,
            predictors,
        )

        p3_control_rows.append({
            "stage": "cross_split_overlap_removal_vs_train",
            "split": "test",
            "rows_before": test_before_train_overlap,
            "rows_removed": test_train_removed,
            "rows_after": len(p3_test),
        })

        test_before_val_overlap = len(p3_test)

        p3_test, test_val_removed = remove_exact_overlap(
            p3_val,
            p3_test,
            predictors,
        )

        p3_control_rows.append({
            "stage": "cross_split_overlap_removal_vs_validation",
            "split": "test",
            "rows_before": test_before_val_overlap,
            "rows_removed": test_val_removed,
            "rows_after": len(p3_test),
        })

        # Definitive exact-overlap invariants.
        exact_tv, affected_tv = exact_overlap_keys(
            p3_train,
            p3_val,
            predictors,
        )
        exact_tt, affected_tt = exact_overlap_keys(
            p3_train,
            p3_test,
            predictors,
        )
        exact_vt, affected_vt = exact_overlap_keys(
            p3_val,
            p3_test,
            predictors,
        )

        invariants = [
            ("train", "validation", exact_tv, affected_tv),
            ("train", "test", exact_tt, affected_tt),
            ("validation", "test", exact_vt, affected_vt),
        ]

        for left_name, right_name, exact_keys, affected in invariants:
            overlap_rows.append({
                "protocol": "P3_clean_cross_day",
                "left_split": left_name,
                "right_split": right_name,
                "shared_fingerprints": len(exact_keys),
                "right_rows_affected_fingerprint": affected,
                "exact_overlap_verified": True,
                "exact_shared_predictor_vectors": len(exact_keys),
                "right_rows_removed_for_overlap": 0,
            })

            if len(exact_keys) != 0 or affected != 0:
                raise RuntimeError(
                    f"P3 exact-overlap invariant failed for "
                    f"{left_name}-{right_name}: "
                    f"vectors={len(exact_keys)}, affected={affected}"
                )

        p3_dir = split_dir / "P3_clean_cross_day"
        p3_hashes = save_protocol(
            p3_dir,
            p3_train,
            p3_val,
            p3_test,
        )

        for split, frame in (
            ("train", p3_train),
            ("validation", p3_val),
            ("test", p3_test),
        ):
            manifest_rows.append(split_stats(
                "P3_clean_cross_day",
                split,
                frame,
                label_col,
            ))
            hash_lines.append(
                f"{p3_hashes[split]}  P3_clean_cross_day/{split}.csv"
            )

    # ----------------------------------------------------------------------
    # Metadata outputs
    # ----------------------------------------------------------------------
    for name, config in PROTOCOLS.items():
        protocol_rows.append({
            "protocol": name,
            "description": config["description"],
            "source": config["source"],
            "split_seed": SEED if name == "P1_random" else "",
            "train_definition": (
                "70% stratified pooled corpus"
                if name == "P1_random"
                else "Monday + Tuesday + Wednesday"
            ),
            "validation_definition": (
                "15% stratified pooled corpus"
                if name == "P1_random"
                else "Thursday"
            ),
            "test_definition": (
                "15% stratified pooled corpus"
                if name == "P1_random"
                else "Friday"
            ),
        })

    protocol_df = pd.DataFrame(protocol_rows)
    manifest_df = pd.DataFrame(manifest_rows)
    overlap_df = pd.DataFrame(overlap_rows)
    p3_control_df = pd.DataFrame(p3_control_rows)

    protocol_df.to_csv(
        split_dir / "protocol_definitions.csv",
        index=False,
    )

    manifest_df.to_csv(
        split_dir / "split_manifest.csv",
        index=False,
    )

    overlap_df.to_csv(
        split_dir / "split_overlap.csv",
        index=False,
    )

    p3_control_df.to_csv(
        split_dir / "p3_cleaning_controls.csv",
        index=False,
    )

    (split_dir / "split_hashes.sha256").write_text(
        "\n".join(hash_lines) + "\n",
        encoding="utf-8",
    )

    op = sampler.metrics()

    operational_df = pd.DataFrame([{
        "dataset": DATASET,
        "step": "03_build_splits",
        **op,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
    }])

    operational_df.to_csv(
        split_dir / "split_operational_metrics.csv",
        index=False,
    )

    summary = [
        f"OpenIDSBench - {DATASET} - Step 03 Protocol Splits",
        "=" * 76,
        "",
        "PROTOCOL DEFINITIONS",
        "P1_random: raw pooled corpus, stratified 70/15/15, seed=0.",
        "P2_cross_day: raw Monday-Wednesday train, Thursday validation, Friday test.",
        "P3_clean_cross_day: cleaned cross-day split with within-split deduplication "
        "and exact predictor-overlap removal.",
        "",
        "SPLIT MANIFEST",
    ]

    for _, r in manifest_df.iterrows():
        summary.append(
            f"{r['protocol']} | {r['split']}: rows={int(r['rows'])}, "
            f"benign={int(r['benign_rows'])}, attack={int(r['attack_rows'])}, "
            f"attack_fraction={r['attack_fraction']:.6f}"
        )

    summary += [
        "",
        "P3 CONTROLS",
    ]

    for _, r in p3_control_df.iterrows():
        summary.append(
            f"{r['stage']} | {r['split']}: "
            f"before={int(r['rows_before'])}, "
            f"removed={int(r['rows_removed'])}, "
            f"after={int(r['rows_after'])}"
        )

    summary += [
        "",
        "P3 FINAL EXACT-OVERLAP INVARIANTS",
    ]

    p3_overlap = overlap_df[
        overlap_df["protocol"] == "P3_clean_cross_day"
    ]

    for _, r in p3_overlap.iterrows():
        summary.append(
            f"{r['left_split']} vs {r['right_split']}: "
            f"exact_shared_predictor_vectors={int(r['exact_shared_predictor_vectors'])}, "
            f"right_rows_affected={int(r['right_rows_affected_fingerprint'])}"
        )

    summary += [
        "",
        "METHODOLOGICAL NOTE",
        "P2/P3 represent cross-day evaluation with substantial attack-prevalence "
        "and attack-family shift; they should not be described as a simple IID "
        "chronological holdout.",
        "",
        "OPERATIONAL",
        f"Wall time: {op['wall_time_s']:.3f} s",
        f"Peak RSS: {op['peak_rss_mb']:.3f} MB",
    ]

    (split_dir / "split_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    logger.info("Protocol construction completed successfully.")

    print()
    print("CICIDS2017 - split manifest")
    print("--------------------------")
    print(manifest_df.to_string(index=False))

    print()
    print("CICIDS2017 - split overlap")
    print("-------------------------")
    print(overlap_df.to_string(index=False))

    print()
    print("CICIDS2017 - P3 controls")
    print("-----------------------")
    print(p3_control_df.to_string(index=False))

    print()
    print("Outputs:", split_dir)


if __name__ == "__main__":
    main()
