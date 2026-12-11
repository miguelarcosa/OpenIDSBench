
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 10 operational benchmark orchestrator

Launches every measurement in a FRESH Python process.

For each model x protocol:
  1. Train repetition 1 in a clean process and save the seed-0 model.
  2. Train repetitions 2 and 3 in separate clean processes.
  3. Run three independent inference processes loading the saved model.
  4. Aggregate operational metrics.
  5. Join frozen predictive metrics for Pareto analysis.

Run from project root:
    python scripts/UNSW-NB15/10_run_operational_benchmark.py

Optional:
    python scripts/UNSW-NB15/10_run_operational_benchmark.py --repetitions 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = "UNSW-NB15"

MODELS = [
    "LR",
    "DT",
    "RF",
    "XGB",
    "MLP",
]

PROTOCOLS = [
    "P1_random",
    "P2_official",
    "P3_clean_official",
]

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "scripts").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "scripts").exists():
        return cwd
    raise RuntimeError("Could not infer OpenIDSBench project root.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def median(series):
    return float(np.median(np.asarray(series, dtype=float)))


def mean(series):
    return float(np.mean(np.asarray(series, dtype=float)))


def std(series):
    a = np.asarray(series, dtype=float)
    if len(a) < 2:
        return 0.0
    return float(np.std(a, ddof=1))


def q25(series):
    return float(np.percentile(np.asarray(series, dtype=float), 25))


def q75(series):
    return float(np.percentile(np.asarray(series, dtype=float), 75))


def run_worker(
    worker: Path,
    phase: str,
    model: str,
    protocol: str,
    repetition: int,
    output_json: Path,
    save_model: bool,
):
    env = os.environ.copy()
    env.update(THREAD_ENV)

    cmd = [
        sys.executable,
        str(worker),
        "--phase", phase,
        "--model", model,
        "--protocol", protocol,
        "--repetition", str(repetition),
        "--output-json", str(output_json),
    ]

    if save_model:
        cmd.append("--save-model")

    print(
        f"[{phase.upper()}] {model} | {protocol} | repetition {repetition}",
        flush=True,
    )

    subprocess.run(
        cmd,
        check=True,
        env=env,
    )


def reference_predictive_metrics(
    root: Path,
) -> pd.DataFrame:
    rows = []

    # LR: one deterministic final result per protocol.
    lr = pd.read_csv(
        root / "datasets" / DATASET / "results" /
        "LR" / "test_results.csv"
    )
    for _, r in lr.iterrows():
        rows.append({
            "model": "LR",
            "protocol": r["protocol"],
            "reference_mcc": r["mcc"],
            "reference_fnr": r["fnr"],
        })

    # DT: one deterministic final result per protocol.
    dt = pd.read_csv(
        root / "datasets" / DATASET / "results" /
        "DT" / "test_results.csv"
    )
    for _, r in dt.iterrows():
        rows.append({
            "model": "DT",
            "protocol": r["protocol"],
            "reference_mcc": r["mcc"],
            "reference_fnr": r["fnr"],
        })

    # Stochastic models: compare operational seed-0 model with seed-0
    # predictive result, not the five-seed mean.
    for model, directory in (
        ("RF", "RF"),
        ("XGB", "XGB"),
        ("MLP", "MLP"),
    ):
        df = pd.read_csv(
            root / "datasets" / DATASET / "results" /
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


def paper_predictive_metrics(
    root: Path,
) -> pd.DataFrame:
    """Metrics to use for Pareto input: deterministic result for LR/DT,
    five-seed mean for RF/XGB/MLP.
    """
    rows = []

    for model, directory in (
        ("LR", "LR"),
        ("DT", "DT"),
    ):
        df = pd.read_csv(
            root / "datasets" / DATASET / "results" /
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
            root / "datasets" / DATASET / "results" /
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


def aggregate_training(train_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (model, protocol), sub in train_df.groupby(
        ["model", "protocol"],
        sort=False,
    ):
        rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "n_repetitions": len(sub),
            "training_wall_time_median_s": median(sub["wall_time_s"]),
            "training_wall_time_mean_s": mean(sub["wall_time_s"]),
            "training_wall_time_std_s": std(sub["wall_time_s"]),
            "training_wall_time_q25_s": q25(sub["wall_time_s"]),
            "training_wall_time_q75_s": q75(sub["wall_time_s"]),
            "training_peak_rss_median_mb": median(sub["peak_rss_mb"]),
            "training_delta_peak_rss_median_mb": median(
                sub["delta_peak_rss_mb"]
            ),
            "model_size_median_mb": median(sub["model_size_mb"]),
        })

    return pd.DataFrame(rows)


def aggregate_inference(infer_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (model, protocol), sub in infer_df.groupby(
        ["model", "protocol"],
        sort=False,
    ):
        rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "n_repetitions": len(sub),
            "single_latency_median_us": median(
                sub["single_latency_median_us"]
            ),
            "single_latency_p95_median_us": median(
                sub["single_latency_p95_us"]
            ),
            "single_latency_p99_median_us": median(
                sub["single_latency_p99_us"]
            ),
            "inference_peak_rss_median_mb": median(
                sub["peak_rss_mb"]
            ),
            "inference_baseline_rss_median_mb": median(
                sub["inference_baseline_rss_mb"]
            ),
            "inference_delta_peak_rss_median_mb": median(
                sub["delta_peak_rss_mb"]
            ),
            "model_size_median_mb": median(
                sub["model_size_mb"]
            ),
            "mcc_check_median": median(sub["mcc_check"]),
            "fnr_check_median": median(sub["fnr_check"]),
        })

    return pd.DataFrame(rows)


def aggregate_batches(batch_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (model, protocol, batch_label), sub in batch_df.groupby(
        ["model", "protocol", "batch_label"],
        sort=False,
    ):
        rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "batch_label": batch_label,
            "batch_size": int(sub["batch_size"].iloc[0]),
            "n_process_repetitions": len(sub),
            "batch_time_median_s": median(
                sub["batch_time_median_s"]
            ),
            "throughput_median_rows_s": median(
                sub["throughput_median_rows_s"]
            ),
            "amortized_latency_median_us_per_record": median(
                sub["amortized_latency_median_us_per_record"]
            ),
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )
    args = parser.parse_args()

    if args.repetitions < 1:
        raise ValueError("--repetitions must be >= 1")

    root = project_root()

    worker = (
        root / "scripts" / DATASET /
        "10_operational_worker.py"
    )

    if not worker.exists():
        raise FileNotFoundError(
            f"Missing worker script: {worker}"
        )

    results_dir = (
        root / "datasets" / DATASET /
        "results" / "operational"
    )
    raw_dir = results_dir / "raw_runs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_records = []
    infer_records = []
    batch_records = []

    for model in MODELS:
        for protocol in PROTOCOLS:
            # Training repetitions. First repetition saves the model that
            # all inference processes will load.
            for rep in range(1, args.repetitions + 1):
                output_json = (
                    raw_dir /
                    f"train_{model}_{protocol}_rep{rep}.json"
                )

                run_worker(
                    worker=worker,
                    phase="train",
                    model=model,
                    protocol=protocol,
                    repetition=rep,
                    output_json=output_json,
                    save_model=(rep == 1),
                )

                train_records.append(
                    json.loads(
                        output_json.read_text(
                            encoding="utf-8"
                        )
                    )
                )

            # Inference repetitions are fresh processes and load only the
            # saved model plus the protocol test matrix.
            for rep in range(1, args.repetitions + 1):
                output_json = (
                    raw_dir /
                    f"infer_{model}_{protocol}_rep{rep}.json"
                )

                run_worker(
                    worker=worker,
                    phase="infer",
                    model=model,
                    protocol=protocol,
                    repetition=rep,
                    output_json=output_json,
                    save_model=False,
                )

                record = json.loads(
                    output_json.read_text(
                        encoding="utf-8"
                    )
                )

                batch_measurements = record.pop(
                    "batch_measurements"
                )

                infer_records.append(record)

                for batch_row in batch_measurements:
                    batch_records.append({
                        "dataset": DATASET,
                        "model": model,
                        "protocol": protocol,
                        "process_repetition": rep,
                        **batch_row,
                    })

    train_df = pd.DataFrame(train_records)
    infer_df = pd.DataFrame(infer_records)
    batch_df = pd.DataFrame(batch_records)

    train_df.to_csv(
        results_dir / "training_runs.csv",
        index=False,
    )
    infer_df.to_csv(
        results_dir / "inference_runs.csv",
        index=False,
    )
    batch_df.to_csv(
        results_dir / "batch_inference_runs.csv",
        index=False,
    )

    training_summary = aggregate_training(
        train_df
    )
    inference_summary = aggregate_inference(
        infer_df
    )
    batch_summary = aggregate_batches(
        batch_df
    )

    training_summary.to_csv(
        results_dir / "training_summary.csv",
        index=False,
    )
    inference_summary.to_csv(
        results_dir / "inference_summary.csv",
        index=False,
    )
    batch_summary.to_csv(
        results_dir / "batch_inference_summary.csv",
        index=False,
    )

    # Predictive consistency check: operational model versus the frozen
    # predictive seed-0 reference.
    reference = reference_predictive_metrics(
        root
    )

    consistency = inference_summary.merge(
        reference,
        on=["model", "protocol"],
        how="left",
    )

    consistency[
        "abs_mcc_difference"
    ] = np.abs(
        consistency["mcc_check_median"]
        - consistency["reference_mcc"]
    )

    consistency[
        "abs_fnr_difference"
    ] = np.abs(
        consistency["fnr_check_median"]
        - consistency["reference_fnr"]
    )

    consistency[
        "mcc_consistent_1e-4"
    ] = (
        consistency["abs_mcc_difference"]
        <= 1e-4
    )

    consistency.to_csv(
        results_dir / "predictive_consistency.csv",
        index=False,
    )

    # Main deployment-oriented summary.
    full_batch = batch_summary[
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

    operational_summary = (
        training_summary
        .merge(
            inference_summary,
            on=["dataset", "model", "protocol"],
            suffixes=("_train", "_infer"),
        )
        .merge(
            full_batch,
            on=["model", "protocol"],
            how="left",
        )
    )

    operational_summary.to_csv(
        results_dir / "operational_summary.csv",
        index=False,
    )

    predictive = paper_predictive_metrics(
        root
    )

    pareto = (
        predictive
        .merge(
            operational_summary[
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
    )

    pareto.to_csv(
        results_dir / "pareto_input.csv",
        index=False,
    )

    manifest = {
        "dataset": DATASET,
        "models": MODELS,
        "protocols": PROTOCOLS,
        "repetitions": args.repetitions,
        "operational_seed": 0,
        "controlled_threads": 1,
        "single_record_samples_per_process": 1000,
        "batch_sizes": [32, 256, 1024, "full"],
        "batch_warmups": 5,
        "batch_measured_repetitions": 30,
        "thread_environment": THREAD_ENV,
        "training_and_inference_measured_in_separate_clean_processes": True,
    }

    manifest_path = (
        results_dir / "operational_manifest.json"
    )
    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    files_to_hash = [
        "training_runs.csv",
        "inference_runs.csv",
        "batch_inference_runs.csv",
        "training_summary.csv",
        "inference_summary.csv",
        "batch_inference_summary.csv",
        "predictive_consistency.csv",
        "operational_summary.csv",
        "pareto_input.csv",
        "operational_manifest.json",
    ]

    hash_lines = []

    for filename in files_to_hash:
        path = results_dir / filename
        hash_lines.append(
            f"{sha256_file(path)}  {filename}"
        )

    (results_dir / "operational_hashes.sha256").write_text(
        "\n".join(hash_lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("Operational benchmark completed.")
    print()
    print("Core operational summary:")
    print(
        operational_summary[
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

    print()
    print("Predictive consistency:")
    print(
        consistency[
            [
                "model",
                "protocol",
                "reference_mcc",
                "mcc_check_median",
                "abs_mcc_difference",
                "mcc_consistent_1e-4",
            ]
        ].to_string(index=False)
    )

    print()
    print(
        f"Results: {results_dir}"
    )


if __name__ == "__main__":
    main()
