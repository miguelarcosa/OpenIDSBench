
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 10b orchestrator

Refreshes ONLY inference using the exact frozen predictive model artifacts.
Reuses Step-10 training_summary.csv, so expensive training is NOT repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = "UNSW-NB15"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_official", "P3_clean_official"]

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def root():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Cannot infer OpenIDSBench root.")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def med(values):
    return float(np.median(np.asarray(values, dtype=float)))


def run_worker(worker, model, protocol, repetition, output):
    env = os.environ.copy()
    env.update(THREAD_ENV)

    cmd = [
        sys.executable,
        str(worker),
        "--model", model,
        "--protocol", protocol,
        "--repetition", str(repetition),
        "--output-json", str(output),
    ]

    print(
        f"[FROZEN INFER] {model} | {protocol} | repetition {repetition}",
        flush=True,
    )

    subprocess.run(
        cmd,
        check=True,
        env=env,
    )


def reference_metrics(project):
    rows = []

    for model, directory in (("LR", "LR"), ("DT", "DT")):
        df = pd.read_csv(
            project / "datasets" / DATASET / "results" /
            directory / "test_results.csv"
        )
        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "reference_mcc": r["mcc"],
                "reference_fnr": r["fnr"],
            })

    for model, directory in (
        ("RF", "RF"),
        ("XGB", "XGB"),
        ("MLP", "MLP"),
    ):
        df = pd.read_csv(
            project / "datasets" / DATASET / "results" /
            directory / "seed_results.csv"
        )
        df = df[df["seed"] == 0]
        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "reference_mcc": r["mcc"],
                "reference_fnr": r["fnr"],
            })

    return pd.DataFrame(rows)


def paper_predictive(project):
    rows = []

    for model, directory in (("LR", "LR"), ("DT", "DT")):
        df = pd.read_csv(
            project / "datasets" / DATASET / "results" /
            directory / "test_results.csv"
        )
        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "mcc": r["mcc"],
                "fnr": r["fnr"],
                "fpr": r["fpr"],
            })

    for model, directory in (
        ("RF", "RF"),
        ("XGB", "XGB"),
        ("MLP", "MLP"),
    ):
        df = pd.read_csv(
            project / "datasets" / DATASET / "results" /
            directory / "aggregate_results.csv"
        )
        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "mcc": r["mcc_mean"],
                "fnr": r["fnr_mean"],
                "fpr": r["fpr_mean"],
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()

    project = root()
    worker = (
        project / "scripts" / DATASET /
        "10b_frozen_inference_worker.py"
    )

    results = (
        project / "datasets" / DATASET /
        "results" / "operational"
    )
    raw = results / "raw_runs_frozen"
    raw.mkdir(parents=True, exist_ok=True)

    training_summary_path = results / "training_summary.csv"
    if not training_summary_path.exists():
        raise FileNotFoundError(
            "Step 10 training_summary.csv is required. "
            "Do not rerun training."
        )

    infer_records = []
    batch_records = []

    for model in MODELS:
        for protocol in PROTOCOLS:
            for rep in range(1, args.repetitions + 1):
                output = (
                    raw /
                    f"infer_frozen_{model}_{protocol}_rep{rep}.json"
                )

                run_worker(
                    worker,
                    model,
                    protocol,
                    rep,
                    output,
                )

                record = json.loads(
                    output.read_text(encoding="utf-8")
                )
                batches = record.pop("batch_measurements")
                infer_records.append(record)

                for row in batches:
                    batch_records.append({
                        "dataset": DATASET,
                        "model": model,
                        "protocol": protocol,
                        "process_repetition": rep,
                        **row,
                    })

    infer_df = pd.DataFrame(infer_records)
    batch_df = pd.DataFrame(batch_records)

    infer_df.to_csv(
        results / "inference_runs_frozen.csv",
        index=False,
    )
    batch_df.to_csv(
        results / "batch_inference_runs_frozen.csv",
        index=False,
    )

    infer_summary_rows = []

    for (model, protocol), sub in infer_df.groupby(
        ["model", "protocol"],
        sort=False,
    ):
        infer_summary_rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "n_repetitions": len(sub),
            "single_latency_median_us": med(
                sub["single_latency_median_us"]
            ),
            "single_latency_p95_median_us": med(
                sub["single_latency_p95_us"]
            ),
            "single_latency_p99_median_us": med(
                sub["single_latency_p99_us"]
            ),
            "inference_peak_rss_median_mb": med(
                sub["peak_rss_mb"]
            ),
            "inference_baseline_rss_median_mb": med(
                sub["inference_baseline_rss_mb"]
            ),
            "inference_delta_peak_rss_median_mb": med(
                sub["delta_peak_rss_mb"]
            ),
            "model_size_median_mb": med(
                sub["frozen_model_size_mb"]
            ),
            "mcc_check_median": med(
                sub["mcc_check"]
            ),
            "fnr_check_median": med(
                sub["fnr_check"]
            ),
        })

    inference_summary = pd.DataFrame(
        infer_summary_rows
    )

    batch_summary_rows = []

    for (model, protocol, batch_label), sub in batch_df.groupby(
        ["model", "protocol", "batch_label"],
        sort=False,
    ):
        batch_summary_rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "batch_label": batch_label,
            "batch_size": int(sub["batch_size"].iloc[0]),
            "n_process_repetitions": len(sub),
            "batch_time_median_s": med(
                sub["batch_time_median_s"]
            ),
            "throughput_median_rows_s": med(
                sub["throughput_median_rows_s"]
            ),
            "amortized_latency_median_us_per_record": med(
                sub[
                    "amortized_latency_median_us_per_record"
                ]
            ),
        })

    batch_summary = pd.DataFrame(
        batch_summary_rows
    )

    inference_summary.to_csv(
        results / "inference_summary_frozen.csv",
        index=False,
    )
    batch_summary.to_csv(
        results / "batch_inference_summary_frozen.csv",
        index=False,
    )

    reference = reference_metrics(project)

    consistency = inference_summary.merge(
        reference,
        on=["model", "protocol"],
        how="left",
    )

    consistency["abs_mcc_difference"] = np.abs(
        consistency["mcc_check_median"]
        - consistency["reference_mcc"]
    )

    consistency["abs_fnr_difference"] = np.abs(
        consistency["fnr_check_median"]
        - consistency["reference_fnr"]
    )

    consistency["mcc_consistent_1e-10"] = (
        consistency["abs_mcc_difference"]
        <= 1e-10
    )

    consistency.to_csv(
        results / "predictive_consistency_frozen.csv",
        index=False,
    )

    training = pd.read_csv(
        training_summary_path
    )

    full = batch_summary[
        batch_summary["batch_label"] == "full"
    ][
        [
            "model",
            "protocol",
            "throughput_median_rows_s",
            "batch_time_median_s",
            "amortized_latency_median_us_per_record",
        ]
    ]

    operational = (
        training
        .merge(
            inference_summary,
            on=["dataset", "model", "protocol"],
            suffixes=("_train", "_infer"),
        )
        .merge(
            full,
            on=["model", "protocol"],
            how="left",
        )
    )

    operational.to_csv(
        results / "operational_summary_frozen.csv",
        index=False,
    )

    predictive = paper_predictive(project)

    pareto = predictive.merge(
        operational[
            [
                "model",
                "protocol",
                "training_wall_time_median_s",
                "training_peak_rss_median_mb",
                "inference_peak_rss_median_mb",
                "model_size_median_mb_infer",
                "single_latency_median_us",
                "single_latency_p95_median_us",
                "throughput_median_rows_s",
            ]
        ],
        on=["model", "protocol"],
        how="left",
    )

    pareto = pareto.rename(
        columns={
            "model_size_median_mb_infer": "model_size_median_mb"
        }
    )

    pareto.to_csv(
        results / "pareto_input_frozen.csv",
        index=False,
    )

    for filename in (
        "inference_runs_frozen.csv",
        "batch_inference_runs_frozen.csv",
        "inference_summary_frozen.csv",
        "batch_inference_summary_frozen.csv",
        "predictive_consistency_frozen.csv",
        "operational_summary_frozen.csv",
        "pareto_input_frozen.csv",
    ):
        path = results / filename
        print(
            f"{sha256_file(path)}  {filename}"
        )

    print()
    print("Frozen-model predictive consistency:")
    print(
        consistency[
            [
                "model",
                "protocol",
                "reference_mcc",
                "mcc_check_median",
                "abs_mcc_difference",
                "mcc_consistent_1e-10",
            ]
        ].to_string(index=False)
    )

    print()
    print("Definitive frozen-model operational summary:")
    print(
        operational[
            [
                "model",
                "protocol",
                "training_wall_time_median_s",
                "training_peak_rss_median_mb",
                "inference_peak_rss_median_mb",
                "model_size_median_mb_infer",
                "single_latency_median_us",
                "single_latency_p95_median_us",
                "throughput_median_rows_s",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
