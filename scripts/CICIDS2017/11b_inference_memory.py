#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 11b
Controlled inference-memory benchmark.

Purpose
-------
The Step-11 inference RSS included full-test vectorized prediction, so peak RSS
was affected by test-set size. This script measures inference memory under fixed
deployment batch sizes in a fresh OS process for every model x protocol x batch.

Batch sizes:
    1, 32, 256, 1024

For Pareto analysis, batch=1024 is used as the standardized deployment-memory
reference.

Outputs
-------
datasets/CICIDS2017/results/operational/
    memory_raw/*.json
    inference_memory_by_batch.csv
    inference_memory_batch1024.csv
    pareto_input_fixed_memory.csv
    memory_summary.txt

paper/figure_data/
    fig_cicids_inference_memory_batch1024.csv

paper/latex/tables/
    table_cicids_inference_memory_batch1024.tex

paper/latex/figures/
    fig_cicids_inference_memory_batch1024.tex
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


DATASET = "CICIDS2017"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
BATCH_SIZES = [1, 32, 256, 1024]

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

    raise RuntimeError("Could not locate OpenIDSBench root.")


def set_single_thread_env():
    for key, value in THREAD_ENV.items():
        os.environ[key] = value


class RSSMonitor:
    def __init__(self, interval_s: float = 0.001):
        import psutil

        self.process = psutil.Process(os.getpid())
        self.interval_s = interval_s
        self.peak_rss = 0
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                rss = self.process.memory_info().rss
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self.peak_rss = self.process.memory_info().rss
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

        try:
            end_rss = self.process.memory_info().rss
            self.peak_rss = max(self.peak_rss, end_rss)
        except Exception:
            pass

        return self.peak_rss / (1024.0 ** 2)


def heavy_imports():
    import joblib
    import numpy as np
    import pandas as pd
    import psutil
    from xgboost import XGBClassifier

    return {
        "joblib": joblib,
        "np": np,
        "pd": pd,
        "psutil": psutil,
        "XGBClassifier": XGBClassifier,
    }


def representation_for(model: str) -> str:
    return "scaled" if model in {"LR", "MLP"} else "unscaled"


def model_path(root: Path, model: str, protocol: str) -> Path:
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


def load_model(root: Path, model: str, protocol: str, h):
    path = model_path(root, model, protocol)

    if model in {"LR", "DT", "RF", "MLP"}:
        fitted = h["joblib"].load(path)
        if model == "RF":
            fitted.set_params(n_jobs=1)
    else:
        fitted = h["XGBClassifier"]()
        fitted.load_model(path)
        try:
            fitted.set_params(n_jobs=1)
        except Exception:
            fitted.n_jobs = 1

    return fitted, path


def load_test_x(root: Path, model: str, protocol: str, h):
    np = h["np"]
    rep = representation_for(model)

    path = (
        root
        / "datasets"
        / DATASET
        / "preprocessed"
        / protocol
        / rep
        / "X_test.npy"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return np.load(path, mmap_mode="r")


def worker(args):
    set_single_thread_env()
    h = heavy_imports()

    root = project_root()
    proc = h["psutil"].Process(os.getpid())

    # Establish a comparable process baseline after imports but before loading
    # the model or touching test data pages.
    gc.collect()
    baseline_rss_mb = proc.memory_info().rss / (1024.0 ** 2)

    X = load_test_x(
        root,
        args.model,
        args.protocol,
        h,
    )

    effective_batch = min(args.batch_size, len(X))

    # Touch only the requested fixed-size batch.
    Xb = X[:effective_batch]

    monitor = RSSMonitor().start()

    fitted, artifact = load_model(
        root,
        args.model,
        args.protocol,
        h,
    )

    # Warm-up.
    _ = fitted.predict(Xb)

    # Repeat enough times for allocations to stabilize.
    repeats = 50 if effective_batch <= 32 else 20

    times = []

    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = fitted.predict(Xb)
        times.append(time.perf_counter() - t0)

    peak_rss_mb = monitor.stop()
    end_rss_mb = proc.memory_info().rss / (1024.0 ** 2)

    arr = h["np"].asarray(times, dtype=float)

    result = {
        "dataset": DATASET,
        "model": args.model,
        "protocol": args.protocol,
        "batch_size": int(effective_batch),
        "threads": 1,
        "baseline_rss_mb": float(baseline_rss_mb),
        "peak_rss_mb": float(peak_rss_mb),
        "delta_peak_rss_mb": float(
            peak_rss_mb - baseline_rss_mb
        ),
        "end_rss_mb": float(end_rss_mb),
        "model_size_mb": float(
            artifact.stat().st_size / (1024.0 ** 2)
        ),
        "latency_median_s": float(h["np"].median(arr)),
        "latency_p95_s": float(h["np"].percentile(arr, 95)),
        "throughput_rows_s": float(
            effective_batch / h["np"].median(arr)
        ),
        "repeats": int(repeats),
    }

    Path(args.output).write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )


def run_worker(script: Path, model: str, protocol: str, batch_size: int, output: Path):
    env = os.environ.copy()
    env.update(THREAD_ENV)

    cmd = [
        sys.executable,
        str(script),
        "--worker",
        "--model",
        model,
        "--protocol",
        protocol,
        "--batch-size",
        str(batch_size),
        "--output",
        str(output),
    ]

    print(
        f"[MEMORY] {model:3s} | {protocol:20s} | batch={batch_size}",
        flush=True,
    )

    subprocess.run(
        cmd,
        check=True,
        env=env,
    )


def write_table(root: Path, batch1024):
    tables_dir = root / "paper" / "latex" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{CICIDS2017 controlled inference memory at batch size 1024. Each measurement was obtained in a fresh single-threaded OS process.}",
        r"\label{tab:cicids-inference-memory-1024}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Protocol & Model & Peak RSS (MB) & Incremental RSS (MB) & Model size (MB) \\",
        r"\midrule",
    ]

    for protocol in PROTOCOLS:
        part = (
            batch1024[batch1024["protocol"] == protocol]
            .sort_values("peak_rss_mb")
        )

        for _, r in part.iterrows():
            escaped = protocol.replace("_", r"\_")
            lines.append(
                f"{escaped} & {r['model']} & "
                f"{r['peak_rss_mb']:.1f} & "
                f"{r['delta_peak_rss_mb']:.1f} & "
                f"{r['model_size_mb']:.3f} \\\\"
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
        / "table_cicids_inference_memory_batch1024.tex"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_figure(root: Path, batch1024):
    figure_data_dir = root / "paper" / "figure_data"
    figures_dir = root / "paper" / "latex" / "figures"

    figure_data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    wide = (
        batch1024.pivot(
            index="protocol",
            columns="model",
            values="peak_rss_mb",
        )
        .reset_index()
    )

    wide = wide[["protocol"] + MODELS]

    wide.to_csv(
        figure_data_dir
        / "fig_cicids_inference_memory_batch1024.csv",
        index=False,
    )

    tex = r"""
\begin{figure*}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[
    ybar,
    bar width=7pt,
    width=0.95\textwidth,
    height=8cm,
    ylabel={Peak RSS (MB)},
    symbolic x coords={P1_random,P2_cross_day,P3_clean_cross_day},
    xtick=data,
    xticklabels={P1 random,P2 cross-day,P3 clean cross-day},
    grid=major,
    legend style={at={(0.5,1.03)},anchor=south,legend columns=5},
]
\addplot table[x=protocol,y=LR,col sep=comma]{paper/figure_data/fig_cicids_inference_memory_batch1024.csv};
\addplot table[x=protocol,y=DT,col sep=comma]{paper/figure_data/fig_cicids_inference_memory_batch1024.csv};
\addplot table[x=protocol,y=RF,col sep=comma]{paper/figure_data/fig_cicids_inference_memory_batch1024.csv};
\addplot table[x=protocol,y=XGB,col sep=comma]{paper/figure_data/fig_cicids_inference_memory_batch1024.csv};
\addplot table[x=protocol,y=MLP,col sep=comma]{paper/figure_data/fig_cicids_inference_memory_batch1024.csv};
\legend{LR,DT,RF,XGB,MLP}
\end{axis}
\end{tikzpicture}
\caption{CICIDS2017 controlled inference-memory footprint at batch size 1024.}
\label{fig:cicids-inference-memory-1024}
\end{figure*}
"""

    (
        figures_dir
        / "fig_cicids_inference_memory_batch1024.tex"
    ).write_text(
        tex.strip() + "\n",
        encoding="utf-8",
    )


def consolidate(root: Path, raw_dir: Path):
    import pandas as pd

    rows = []

    for model in MODELS:
        for protocol in PROTOCOLS:
            for batch_size in BATCH_SIZES:
                path = (
                    raw_dir
                    / f"{model}_{protocol}_b{batch_size}.json"
                )

                rows.append(
                    json.loads(
                        path.read_text(
                            encoding="utf-8"
                        )
                    )
                )

    df = pd.DataFrame(rows)

    out_dir = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "operational"
    )

    df.to_csv(
        out_dir / "inference_memory_by_batch.csv",
        index=False,
    )

    b1024 = (
        df[df["batch_size"] == 1024]
        .copy()
        .sort_values(["protocol", "model"])
    )

    b1024.to_csv(
        out_dir / "inference_memory_batch1024.csv",
        index=False,
    )

    # Replace the Step-11 full-test memory field in Pareto input with the
    # standardized batch-1024 measurement.
    pareto_path = out_dir / "pareto_input.csv"

    if not pareto_path.exists():
        raise FileNotFoundError(pareto_path)

    pareto = pd.read_csv(pareto_path)

    mem = b1024[
        [
            "model",
            "protocol",
            "peak_rss_mb",
            "delta_peak_rss_mb",
        ]
    ].rename(columns={
        "peak_rss_mb": "inference_peak_rss_batch1024_mb",
        "delta_peak_rss_mb": "inference_delta_peak_rss_batch1024_mb",
    })

    fixed = pareto.merge(
        mem,
        on=["model", "protocol"],
        how="inner",
        validate="one_to_one",
    )

    fixed.to_csv(
        out_dir / "pareto_input_fixed_memory.csv",
        index=False,
    )

    write_table(root, b1024)
    write_figure(root, b1024)

    lines = [
        "OpenIDSBench - CICIDS2017 - Controlled inference memory",
        "=" * 72,
        "",
        "Standard Pareto memory reference: batch_size=1024",
        "",
    ]

    for protocol in PROTOCOLS:
        lines.append(protocol)

        part = (
            b1024[b1024["protocol"] == protocol]
            .sort_values("peak_rss_mb")
        )

        for _, r in part.iterrows():
            lines.append(
                f"  {r['model']}: "
                f"peak={r['peak_rss_mb']:.3f} MB, "
                f"delta={r['delta_peak_rss_mb']:.3f} MB, "
                f"model={r['model_size_mb']:.3f} MB"
            )

        lines.append("")

    (
        out_dir / "memory_summary.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("Controlled inference-memory benchmark completed.")
    print()
    print(
        b1024[
            [
                "model",
                "protocol",
                "peak_rss_mb",
                "delta_peak_rss_mb",
                "model_size_mb",
            ]
        ].to_string(index=False)
    )


def driver():
    root = project_root()
    script = Path(__file__).resolve()

    raw_dir = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "operational"
        / "memory_raw"
    )

    raw_dir.mkdir(parents=True, exist_ok=True)

    for model in MODELS:
        for protocol in PROTOCOLS:
            for batch_size in BATCH_SIZES:
                output = (
                    raw_dir
                    / f"{model}_{protocol}_b{batch_size}.json"
                )

                run_worker(
                    script,
                    model,
                    protocol,
                    batch_size,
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
        action="store_true",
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
        "--batch-size",
        type=int,
        choices=BATCH_SIZES,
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
            and args.batch_size
            and args.output
        ):
            raise SystemExit(
                "--worker requires model, protocol, batch-size and output"
            )

        worker(args)
    else:
        driver()


if __name__ == "__main__":
    main()
