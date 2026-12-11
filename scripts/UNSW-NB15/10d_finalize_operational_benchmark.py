
#!/usr/bin/env python3
"""
OpenIDSBench - UNSW-NB15 - Step 10d orchestrator

Re-runs ONLY RF and XGBoost frozen-model inference with estimator n_jobs=1,
then merges them with the already-valid LR, DT and MLP frozen results.

No model is retrained.

Creates definitive operational and Pareto files.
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

TARGET_MODELS = [
    "RF",
    "XGB",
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


def root():
    candidate = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    if (
        candidate
        / "datasets"
    ).exists():
        return candidate

    cwd = Path.cwd().resolve()

    if (
        cwd
        / "datasets"
    ).exists():
        return cwd

    raise RuntimeError(
        "Cannot infer OpenIDSBench root."
    )


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open(
        "rb"
    ) as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def med(values):
    return float(
        np.median(
            np.asarray(
                values,
                dtype=float,
            )
        )
    )


def run_worker(
    worker,
    model,
    protocol,
    repetition,
    output,
):
    env = os.environ.copy()
    env.update(
        THREAD_ENV
    )

    cmd = [
        sys.executable,
        str(worker),
        "--model",
        model,
        "--protocol",
        protocol,
        "--repetition",
        str(repetition),
        "--output-json",
        str(output),
    ]

    print(
        f"[CONTROLLED FROZEN INFER] "
        f"{model} | {protocol} | "
        f"repetition {repetition}",
        flush=True,
    )

    subprocess.run(
        cmd,
        check=True,
        env=env,
    )


def paper_predictive(project):
    rows = []

    for model, directory in (
        ("LR", "LR"),
        ("DT", "DT"),
    ):
        df = pd.read_csv(
            project
            / "datasets"
            / DATASET
            / "results"
            / directory
            / "test_results.csv"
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
            project
            / "datasets"
            / DATASET
            / "results"
            / directory
            / "aggregate_results.csv"
        )

        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "mcc": r["mcc_mean"],
                "fnr": r["fnr_mean"],
                "fpr": r["fpr_mean"],
            })

    return pd.DataFrame(
        rows
    )


def seed0_reference(project):
    rows = []

    for model, directory in (
        ("LR", "LR"),
        ("DT", "DT"),
    ):
        df = pd.read_csv(
            project
            / "datasets"
            / DATASET
            / "results"
            / directory
            / "test_results.csv"
        )

        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "reference_mcc": r["mcc"],
            })

    for model, directory in (
        ("RF", "RF"),
        ("XGB", "XGB"),
        ("MLP", "MLP"),
    ):
        df = pd.read_csv(
            project
            / "datasets"
            / DATASET
            / "results"
            / directory
            / "seed_results.csv"
        )

        df = df[
            df["seed"] == 0
        ]

        for _, r in df.iterrows():
            rows.append({
                "model": model,
                "protocol": r["protocol"],
                "reference_mcc": r["mcc"],
            })

    return pd.DataFrame(
        rows
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    project = root()

    worker = (
        project
        / "scripts"
        / DATASET
        / "10d_controlled_tree_inference_worker.py"
    )

    results = (
        project
        / "datasets"
        / DATASET
        / "results"
        / "operational"
    )

    raw = (
        results
        / "raw_runs_controlled"
    )

    raw.mkdir(
        parents=True,
        exist_ok=True,
    )

    frozen_summary_path = (
        results
        / "inference_summary_frozen.csv"
    )

    frozen_batch_path = (
        results
        / "batch_inference_summary_frozen.csv"
    )

    training_summary_path = (
        results
        / "training_summary.csv"
    )

    for path in (
        frozen_summary_path,
        frozen_batch_path,
        training_summary_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    new_records = []
    new_batch_records = []

    for model in TARGET_MODELS:
        for protocol in PROTOCOLS:
            for rep in range(
                1,
                args.repetitions + 1,
            ):
                output = (
                    raw
                    / (
                        f"infer_controlled_"
                        f"{model}_{protocol}_"
                        f"rep{rep}.json"
                    )
                )

                run_worker(
                    worker,
                    model,
                    protocol,
                    rep,
                    output,
                )

                record = json.loads(
                    output.read_text(
                        encoding="utf-8"
                    )
                )

                batches = record.pop(
                    "batch_measurements"
                )

                new_records.append(
                    record
                )

                for row in batches:
                    new_batch_records.append({
                        "dataset": DATASET,
                        "model": model,
                        "protocol": protocol,
                        "process_repetition": rep,
                        **row,
                    })

    new_df = pd.DataFrame(
        new_records
    )

    new_batch_df = pd.DataFrame(
        new_batch_records
    )

    new_df.to_csv(
        results
        / "inference_runs_controlled_rf_xgb.csv",
        index=False,
    )

    new_batch_df.to_csv(
        results
        / "batch_inference_runs_controlled_rf_xgb.csv",
        index=False,
    )

    replacement_rows = []

    for (
        model,
        protocol,
    ), sub in new_df.groupby(
        [
            "model",
            "protocol",
        ],
        sort=False,
    ):
        replacement_rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "n_repetitions": len(sub),
            "single_latency_median_us": med(
                sub[
                    "single_latency_median_us"
                ]
            ),
            "single_latency_p95_median_us": med(
                sub[
                    "single_latency_p95_us"
                ]
            ),
            "single_latency_p99_median_us": med(
                sub[
                    "single_latency_p99_us"
                ]
            ),
            "inference_peak_rss_median_mb": med(
                sub[
                    "peak_rss_mb"
                ]
            ),
            "inference_baseline_rss_median_mb": med(
                sub[
                    "inference_baseline_rss_mb"
                ]
            ),
            "inference_delta_peak_rss_median_mb": med(
                sub[
                    "delta_peak_rss_mb"
                ]
            ),
            "model_size_median_mb": med(
                sub[
                    "frozen_model_size_mb"
                ]
            ),
            "mcc_check_median": med(
                sub[
                    "mcc_check"
                ]
            ),
            "fnr_check_median": med(
                sub[
                    "fnr_check"
                ]
            ),
        })

    replacement_summary = pd.DataFrame(
        replacement_rows
    )

    replacement_batch_rows = []

    for (
        model,
        protocol,
        batch_label,
    ), sub in new_batch_df.groupby(
        [
            "model",
            "protocol",
            "batch_label",
        ],
        sort=False,
    ):
        replacement_batch_rows.append({
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "batch_label": batch_label,
            "batch_size": int(
                sub[
                    "batch_size"
                ].iloc[0]
            ),
            "n_process_repetitions": len(sub),
            "batch_time_median_s": med(
                sub[
                    "batch_time_median_s"
                ]
            ),
            "throughput_median_rows_s": med(
                sub[
                    "throughput_median_rows_s"
                ]
            ),
            "amortized_latency_median_us_per_record": med(
                sub[
                    "amortized_latency_median_us_per_record"
                ]
            ),
        })

    replacement_batch_summary = pd.DataFrame(
        replacement_batch_rows
    )

    old_summary = pd.read_csv(
        frozen_summary_path
    )

    old_batch = pd.read_csv(
        frozen_batch_path
    )

    keep_summary = old_summary[
        ~old_summary[
            "model"
        ].isin(
            TARGET_MODELS
        )
    ]

    keep_batch = old_batch[
        ~old_batch[
            "model"
        ].isin(
            TARGET_MODELS
        )
    ]

    definitive_inference = pd.concat(
        [
            keep_summary,
            replacement_summary,
        ],
        ignore_index=True,
    )

    definitive_batch = pd.concat(
        [
            keep_batch,
            replacement_batch_summary,
        ],
        ignore_index=True,
    )

    model_order = {
        "LR": 0,
        "DT": 1,
        "RF": 2,
        "XGB": 3,
        "MLP": 4,
    }

    protocol_order = {
        "P1_random": 0,
        "P2_official": 1,
        "P3_clean_official": 2,
    }

    definitive_inference[
        "_model_order"
    ] = definitive_inference[
        "model"
    ].map(
        model_order
    )

    definitive_inference[
        "_protocol_order"
    ] = definitive_inference[
        "protocol"
    ].map(
        protocol_order
    )

    definitive_inference = (
        definitive_inference
        .sort_values(
            [
                "_model_order",
                "_protocol_order",
            ]
        )
        .drop(
            columns=[
                "_model_order",
                "_protocol_order",
            ]
        )
    )

    definitive_batch[
        "_model_order"
    ] = definitive_batch[
        "model"
    ].map(
        model_order
    )

    definitive_batch[
        "_protocol_order"
    ] = definitive_batch[
        "protocol"
    ].map(
        protocol_order
    )

    definitive_batch = (
        definitive_batch
        .sort_values(
            [
                "_model_order",
                "_protocol_order",
                "batch_size",
            ]
        )
        .drop(
            columns=[
                "_model_order",
                "_protocol_order",
            ]
        )
    )

    definitive_inference.to_csv(
        results
        / "inference_summary_definitive.csv",
        index=False,
    )

    definitive_batch.to_csv(
        results
        / "batch_inference_summary_definitive.csv",
        index=False,
    )

    reference = seed0_reference(
        project
    )

    consistency = definitive_inference.merge(
        reference,
        on=[
            "model",
            "protocol",
        ],
        how="left",
    )

    consistency[
        "abs_mcc_difference"
    ] = np.abs(
        consistency[
            "mcc_check_median"
        ]
        - consistency[
            "reference_mcc"
        ]
    )

    consistency[
        "mcc_consistent_1e-10"
    ] = (
        consistency[
            "abs_mcc_difference"
        ]
        <= 1e-10
    )

    consistency.to_csv(
        results
        / "predictive_consistency_definitive.csv",
        index=False,
    )

    training = pd.read_csv(
        training_summary_path
    )

    full = definitive_batch[
        definitive_batch[
            "batch_label"
        ] == "full"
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
            definitive_inference,
            on=[
                "dataset",
                "model",
                "protocol",
            ],
            suffixes=(
                "_train",
                "_infer",
            ),
        )
        .merge(
            full,
            on=[
                "model",
                "protocol",
            ],
            how="left",
        )
    )

    operational.to_csv(
        results
        / "operational_summary_definitive.csv",
        index=False,
    )

    predictive = paper_predictive(
        project
    )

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
        on=[
            "model",
            "protocol",
        ],
        how="left",
    )

    pareto = pareto.rename(
        columns={
            "model_size_median_mb_infer":
                "model_size_median_mb"
        }
    )

    pareto.to_csv(
        results
        / "pareto_input_definitive.csv",
        index=False,
    )

    output_files = [
        "inference_runs_controlled_rf_xgb.csv",
        "batch_inference_runs_controlled_rf_xgb.csv",
        "inference_summary_definitive.csv",
        "batch_inference_summary_definitive.csv",
        "predictive_consistency_definitive.csv",
        "operational_summary_definitive.csv",
        "pareto_input_definitive.csv",
    ]

    hash_lines = []

    for filename in output_files:
        path = (
            results
            / filename
        )

        hash_lines.append(
            f"{sha256_file(path)}  {filename}"
        )

    (
        results
        / "operational_definitive_hashes.sha256"
    ).write_text(
        "\n".join(
            hash_lines
        ) + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "Definitive predictive consistency:"
    )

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
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Definitive operational summary:"
    )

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
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "Created:"
    )

    print(
        results
        / "pareto_input_definitive.csv"
    )


if __name__ == "__main__":
    main()
