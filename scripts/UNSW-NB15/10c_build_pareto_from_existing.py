
#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

DATASET = "UNSW-NB15"

def root():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Cannot infer OpenIDSBench root.")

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
    project = root()
    results = (
        project / "datasets" / DATASET /
        "results" / "operational"
    )

    operational_path = results / "operational_summary_frozen.csv"
    if not operational_path.exists():
        raise FileNotFoundError(
            f"Missing {operational_path}. "
            "The frozen inference stage must complete first."
        )

    operational = pd.read_csv(operational_path)
    predictive = paper_predictive(project)

    size_col = None
    for candidate in (
        "model_size_median_mb_infer",
        "model_size_median_mb",
    ):
        if candidate in operational.columns:
            size_col = candidate
            break

    if size_col is None:
        raise KeyError(
            "No model-size column found in operational_summary_frozen.csv"
        )

    pareto = predictive.merge(
        operational[
            [
                "model",
                "protocol",
                "training_wall_time_median_s",
                "training_peak_rss_median_mb",
                "inference_peak_rss_median_mb",
                size_col,
                "single_latency_median_us",
                "single_latency_p95_median_us",
                "throughput_median_rows_s",
            ]
        ],
        on=["model", "protocol"],
        how="left",
    )

    if size_col != "model_size_median_mb":
        pareto = pareto.rename(
            columns={
                size_col: "model_size_median_mb"
            }
        )

    output = results / "pareto_input_frozen.csv"
    pareto.to_csv(output, index=False)

    print(f"Created: {output}")
    print()
    print(pareto.to_string(index=False))

if __name__ == "__main__":
    main()
