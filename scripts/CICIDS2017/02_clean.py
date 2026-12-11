
#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 02: exact conflict removal + within-source deduplication.

Policy
------
1. Read raw MachineLearningCVE CSVs without modifying them.
2. Normalize column-name whitespace in memory.
3. Verify the 64-bit conflict candidates from Step 01 using exact predictor-value
   equality before deleting anything.
4. Remove ALL occurrences of exact predictor vectors associated with both binary
   labels anywhere in the corpus.
5. Within each source CSV, deduplicate exact (predictors + binary label) rows,
   keeping the first original occurrence.
6. Preserve NaN/+inf values unchanged. They are handled later by train-fitted
   preprocessing.
7. Preserve the original multiclass Label column for traceability.

Important
---------
Cross-file / cross-split overlap is NOT removed here. That belongs to Step 03,
because removal must respect the train -> validation -> test chronology.

Outputs
-------
datasets/CICIDS2017/interim/
  <original_stem>-clean.csv  (one per raw source CSV)
  cleaning_report.csv
  exact_conflict_verification.csv
  cleaning_operational_metrics.csv
  cleaned_hashes.sha256
  cleaning_summary.txt

logs/CICIDS2017/02_clean.log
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


DATASET = "CICIDS2017"
BENIGN_TOKEN = "BENIGN"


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
    logger = logging.getLogger("openidsbench.cicids2017.clean")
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


def values_equal(a, b):
    """Exact element-wise equality with NaN treated as equal-to-NaN."""
    av = a.to_numpy(dtype=object, copy=False)
    bv = b.to_numpy(dtype=object, copy=False)

    for x, y in zip(av, bv):
        x_missing = pd.isna(x)
        y_missing = pd.isna(y)

        if x_missing and y_missing:
            continue
        if x_missing != y_missing:
            return False
        if x != y:
            return False

    return True


def verify_hash_group(group, predictors):
    """
    Split a candidate 64-bit hash group into exact predictor-equivalence classes.
    Returns list of dicts with row indices and binary-label set.
    Candidate groups are small (~7k rows total), so a direct exact comparison is
    deliberately used here to eliminate hash-collision ambiguity.
    """
    representatives = []
    classes = []

    for idx, row in group.iterrows():
        matched = None

        for j, rep_idx in enumerate(representatives):
            if values_equal(row[predictors], group.loc[rep_idx, predictors]):
                matched = j
                break

        if matched is None:
            representatives.append(idx)
            classes.append({
                "representative_index": idx,
                "row_indices": [idx],
                "labels": {int(row["__binary_label__"])},
            })
        else:
            classes[matched]["row_indices"].append(idx)
            classes[matched]["labels"].add(int(row["__binary_label__"]))

    return classes


def main():
    root = project_root()

    raw_dir = root / "datasets" / DATASET / "raw"
    audit_dir = root / "datasets" / DATASET / "audit"
    interim_dir = root / "datasets" / DATASET / "interim"
    log_dir = root / "logs" / DATASET

    interim_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "02_clean.log")

    source_manifest = pd.read_csv(audit_dir / "source_files.csv")
    conflict_candidates = pd.read_csv(
        audit_dir / "conflicting_binary_predictor_hashes.csv"
    )

    raw_files = []
    for rel in source_manifest["source_file"]:
        p = raw_dir / rel
        if not p.exists():
            raise FileNotFoundError(p)
        raw_files.append((rel, p))

    # Verify raw hashes before cleaning.
    audit_hashes = {}
    for line in (audit_dir / "source_hashes.sha256").read_text(
        encoding="utf-8"
    ).splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        audit_hashes[rel] = digest

    for rel, path in raw_files:
        current = sha256_file(path)
        expected = audit_hashes.get(rel)
        if expected != current:
            raise RuntimeError(
                f"Raw source hash mismatch for {rel}: "
                f"expected={expected}, current={current}"
            )

    logger.info("All Step 01 source hashes match.")

    candidate_hashes = set(
        conflict_candidates["predictor_hash_uint64"]
        .astype("uint64")
        .tolist()
    )

    # PASS 1: load only candidate-hash rows, then verify exact equality.
    candidate_frames = []
    reference_schema = None
    label_col = None
    predictors = None

    with ResourceSampler() as sampler:
        for file_id, (rel, path) in enumerate(raw_files):
            logger.info(
                "Conflict verification pass [%d/%d] %s",
                file_id + 1,
                len(raw_files),
                rel,
            )

            df = normalize_columns(pd.read_csv(path, low_memory=False))

            if reference_schema is None:
                reference_schema = list(df.columns)
                label_col = find_label(reference_schema)
                predictors = [c for c in reference_schema if c != label_col]
            elif list(df.columns) != reference_schema:
                raise RuntimeError(f"Schema mismatch in {rel}")

            y = binary_label(df[label_col])
            pred_hash = row_hash(df[predictors])

            mask = np.fromiter(
                (int(h) in candidate_hashes for h in pred_hash),
                dtype=bool,
                count=len(pred_hash),
            )

            if mask.any():
                sub = df.loc[mask, predictors].copy()
                sub["__binary_label__"] = y[mask]
                sub["__source_file__"] = rel
                sub["__source_row__"] = np.flatnonzero(mask)
                sub["__predictor_hash_uint64__"] = pred_hash[mask]
                candidate_frames.append(sub)

            del df

        if candidate_frames:
            candidates = pd.concat(candidate_frames, ignore_index=True)
        else:
            candidates = pd.DataFrame()

        logger.info(
            "Candidate rows loaded for exact verification: %d",
            len(candidates),
        )

        exact_conflict_keys = set()
        verification_rows = []

        if len(candidates):
            # The saved uint64 can be represented as Python int safely here.
            for h, group in candidates.groupby(
                "__predictor_hash_uint64__",
                sort=False,
            ):
                classes = verify_hash_group(group, predictors)

                conflicting_classes = 0
                conflicting_rows = 0

                for cls_id, cls in enumerate(classes):
                    is_conflict = len(cls["labels"]) > 1

                    if is_conflict:
                        conflicting_classes += 1
                        conflicting_rows += len(cls["row_indices"])

                        # Exact class key = candidate-hash + representative values.
                        rep = group.loc[
                            cls["representative_index"],
                            predictors,
                        ]

                        exact_conflict_keys.add(
                            (
                                int(h),
                                tuple(
                                    (
                                        "__NA__"
                                        if pd.isna(v)
                                        else v
                                    )
                                    for v in rep.tolist()
                                ),
                            )
                        )

                    verification_rows.append({
                        "predictor_hash_uint64": int(h),
                        "exact_class_id_within_hash": cls_id,
                        "rows_in_exact_class": len(cls["row_indices"]),
                        "binary_labels_present": ",".join(
                            str(v) for v in sorted(cls["labels"])
                        ),
                        "is_exact_binary_conflict": is_conflict,
                    })

        verification_df = pd.DataFrame(
            verification_rows,
            columns=[
                "predictor_hash_uint64",
                "exact_class_id_within_hash",
                "rows_in_exact_class",
                "binary_labels_present",
                "is_exact_binary_conflict",
            ],
        )

        exact_conflict_hashes = set(
            verification_df.loc[
                verification_df["is_exact_binary_conflict"],
                "predictor_hash_uint64",
            ].astype("uint64").tolist()
        )

        logger.info(
            "64-bit candidate hashes=%d | exact conflicting hashes/classes found=%d",
            len(candidate_hashes),
            len(exact_conflict_hashes),
        )

        # PASS 2: clean and write each source file.
        report_rows = []
        cleaned_hash_lines = []

        total_before = 0
        total_conflict_removed = 0
        total_duplicate_removed = 0
        total_after = 0

        for file_id, (rel, path) in enumerate(raw_files):
            logger.info(
                "Cleaning pass [%d/%d] %s",
                file_id + 1,
                len(raw_files),
                rel,
            )

            df = normalize_columns(pd.read_csv(path, low_memory=False))
            y = binary_label(df[label_col])
            pred_hash = row_hash(df[predictors])

            n_before = len(df)
            total_before += n_before

            # Exact conflict removal. Candidate hashes are first filtered, then
            # actual predictor values are matched to verified exact conflict keys.
            conflict_mask = np.zeros(n_before, dtype=bool)

            candidate_positions = np.flatnonzero(
                np.fromiter(
                    (int(h) in exact_conflict_hashes for h in pred_hash),
                    dtype=bool,
                    count=n_before,
                )
            )

            if len(candidate_positions):
                for pos in candidate_positions:
                    row_tuple = tuple(
                        "__NA__" if pd.isna(v) else v
                        for v in df.loc[pos, predictors].tolist()
                    )
                    if (int(pred_hash[pos]), row_tuple) in exact_conflict_keys:
                        conflict_mask[pos] = True

            conflict_removed = int(conflict_mask.sum())

            df1 = df.loc[~conflict_mask].copy()
            y1 = y[~conflict_mask]

            # Within-source exact dedup on predictors + binary label.
            dedup_basis = df1[predictors].copy()
            dedup_basis["__binary_label__"] = y1

            duplicate_mask = dedup_basis.duplicated(
                keep="first"
            ).to_numpy()

            duplicate_removed = int(duplicate_mask.sum())

            cleaned = df1.loc[~duplicate_mask].copy()

            n_after = len(cleaned)

            total_conflict_removed += conflict_removed
            total_duplicate_removed += duplicate_removed
            total_after += n_after

            # Invariant: no within-source duplicates remain.
            cleaned_y = binary_label(cleaned[label_col])
            basis_check = cleaned[predictors].copy()
            basis_check["__binary_label__"] = cleaned_y

            remaining_dups = int(
                basis_check.duplicated(keep=False).sum()
            )

            if remaining_dups != 0:
                raise RuntimeError(
                    f"Within-source duplicates remain in {rel}: {remaining_dups}"
                )

            # Preserve source-relative directory structure below interim.
            rel_path = Path(rel)
            output_rel = (
                rel_path.parent
                / f"{rel_path.stem}-clean.csv"
            )
            output_path = interim_dir / output_rel
            output_path.parent.mkdir(parents=True, exist_ok=True)

            cleaned.to_csv(output_path, index=False)

            digest = sha256_file(output_path)
            cleaned_hash_lines.append(
                f"{digest}  {output_rel.as_posix()}"
            )

            before_benign = int((y == 0).sum())
            before_attack = int((y == 1).sum())
            after_benign = int((cleaned_y == 0).sum())
            after_attack = int((cleaned_y == 1).sum())

            report_rows.append({
                "source_file": rel,
                "rows_before": n_before,
                "benign_before": before_benign,
                "attack_before": before_attack,
                "exact_conflict_rows_removed": conflict_removed,
                "within_source_duplicate_rows_removed": duplicate_removed,
                "rows_after": n_after,
                "benign_after": after_benign,
                "attack_after": after_attack,
                "attack_fraction_after": (
                    after_attack / n_after if n_after else np.nan
                ),
                "remaining_within_source_duplicates": remaining_dups,
                "cleaned_file": output_rel.as_posix(),
                "cleaned_sha256": digest,
            })

            logger.info(
                "%s | before=%d conflict_removed=%d duplicate_removed=%d after=%d",
                rel,
                n_before,
                conflict_removed,
                duplicate_removed,
                n_after,
            )

    report_df = pd.DataFrame(report_rows)

    verification_df.to_csv(
        interim_dir / "exact_conflict_verification.csv",
        index=False,
    )

    report_df.to_csv(
        interim_dir / "cleaning_report.csv",
        index=False,
    )

    (interim_dir / "cleaned_hashes.sha256").write_text(
        "\n".join(cleaned_hash_lines) + "\n",
        encoding="utf-8",
    )

    op = sampler.metrics()

    operational_df = pd.DataFrame([{
        "dataset": DATASET,
        "step": "02_clean",
        "rows_input": total_before,
        "exact_conflict_rows_removed": total_conflict_removed,
        "within_source_duplicate_rows_removed": total_duplicate_removed,
        "rows_output": total_after,
        "reduction_fraction": (
            (total_before - total_after) / total_before
            if total_before else np.nan
        ),
        **op,
        "throughput_input_rows_s": total_before / op["wall_time_s"],
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
    }])

    operational_df.to_csv(
        interim_dir / "cleaning_operational_metrics.csv",
        index=False,
    )

    exact_conflict_classes = int(
        verification_df["is_exact_binary_conflict"].sum()
        if len(verification_df)
        else 0
    )

    summary = [
        f"OpenIDSBench - {DATASET} - Step 02 Cleaning",
        "=" * 72,
        f"Input rows: {total_before}",
        f"Step-01 candidate conflict hashes: {len(candidate_hashes)}",
        f"Verified exact conflicting equivalence classes: {exact_conflict_classes}",
        f"Rows removed because of exact binary-label conflict: {total_conflict_removed}",
        f"Rows removed as within-source exact duplicates: {total_duplicate_removed}",
        f"Output rows: {total_after}",
        f"Total reduction: {total_before - total_after} "
        f"({(total_before-total_after)/total_before:.6%})",
        "",
        "POLICY NOTES",
        "- NaN/+inf values were preserved unchanged.",
        "- Global constant features were preserved unchanged.",
        "- No cross-file overlap was removed in this step.",
        "- Cross-split overlap removal is deferred to Step 03.",
        "- Original multiclass Label values were preserved.",
        "",
        "OPERATIONAL",
        f"Wall time: {op['wall_time_s']:.3f} s",
        f"Peak RSS: {op['peak_rss_mb']:.3f} MB",
        f"Input throughput: {total_before/op['wall_time_s']:.2f} rows/s",
    ]

    (interim_dir / "cleaning_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    logger.info("Cleaning completed successfully.")

    print()
    print("CICIDS2017 - cleaning report")
    print("----------------------------")
    print(
        report_df[
            [
                "source_file",
                "rows_before",
                "exact_conflict_rows_removed",
                "within_source_duplicate_rows_removed",
                "rows_after",
                "attack_fraction_after",
            ]
        ].to_string(index=False)
    )

    print()
    print("CICIDS2017 - cleaning totals")
    print("----------------------------")
    print(
        operational_df[
            [
                "rows_input",
                "exact_conflict_rows_removed",
                "within_source_duplicate_rows_removed",
                "rows_output",
                "reduction_fraction",
            ]
        ].to_string(index=False)
    )

    print()
    print("Outputs:", interim_dir)


if __name__ == "__main__":
    main()
