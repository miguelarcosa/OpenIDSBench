#!/usr/bin/env python3
"""
OpenIDSBench - Step 12: Cross-dataset consolidation.

Datasets
--------
- UNSW-NB15
- CICIDS2017
- CSE-CIC-IDS2018

Purpose
-------
Consolidate already-closed predictive and operational results without retraining.

Methodological rules
--------------------
1. UNSW-NB15 uses ONLY the definitive frozen-inference operational outputs.
2. Predictive consistency must already be satisfied for all 15 model/protocol
   combinations in every dataset.
3. Protocol semantics are preserved; P2/P3 are NOT assumed semantically
   equivalent across datasets.
4. Batch throughput is harmonized to batch=1024 for cross-dataset comparisons.
5. Cross-dataset Pareto (harmonized) uses:
      maximize MCC
      minimize FNR
      maximize throughput@1024
   Inference RAM is excluded from the harmonized Pareto because historical
   RAM measurement scopes are not strictly identical across all datasets.
6. A second LOCAL Pareto is computed within each dataset/protocol block using:
      maximize MCC
      minimize FNR
      maximize throughput@1024
      minimize reported inference peak RSS
   This is valid only within the original benchmark's local measurement scope.
7. Rank-based synthesis uses 9 complete blocks (3 datasets x 3 protocols):
   average ranks, Friedman, Nemenyi, and pairwise Kendall tau-b by protocol stage.

Outputs
-------
results/cross_dataset/
    input_provenance.csv
    normalized_cross_dataset.csv
    predictive_rankings.csv
    average_model_ranks.csv
    friedman_test.csv
    nemenyi_posthoc.csv
    kendall_cross_dataset.csv
    protocol_shift_mcc_drop.csv
    pareto_by_block.csv
    pareto_frequency.csv
    cross_dataset_summary.txt
    paper_artifacts_manifest.csv

Paper artifacts
---------------
paper/latex/tables/
paper/latex/figures/
paper/figure_data/
paper/figures/pdf/
paper/figures/png/
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, kendalltau, studentized_range


DATASETS = ["UNSW-NB15", "CICIDS2017", "CSE-CIC-IDS2018"]
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
STAGES = ["P1", "P2", "P3"]

PROTOCOL_SEMANTICS = {
    ("UNSW-NB15", "P1_random"): "random pooled IID",
    ("UNSW-NB15", "P2_official"): "official train-test split",
    ("UNSW-NB15", "P3_clean_official"): "clean official train-test split",
    ("CICIDS2017", "P1_random"): "random pooled IID",
    ("CICIDS2017", "P2_cross_day"): "raw cross-day/source/attack-family shift",
    ("CICIDS2017", "P3_clean_cross_day"): "clean/decontaminated cross-day/source/attack-family shift",
    ("CSE-CIC-IDS2018", "P1_random"): "random pooled IID",
    ("CSE-CIC-IDS2018", "P2_cross_day"): "raw cross-day/source/attack-family shift",
    ("CSE-CIC-IDS2018", "P3_clean_cross_day"): "clean/decontaminated cross-day/source/attack-family shift",
}


def root_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent,  # installed as scripts/12_*.py
        here.parent,
        Path.cwd().resolve(),
    ]
    for c in candidates:
        if (c / "datasets").exists() and (c / "paper").exists():
            return c
    raise RuntimeError("Could not locate OpenIDSBench project root.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_of(protocol: str) -> str:
    for s in STAGES:
        if str(protocol).startswith(s + "_"):
            return s
    raise ValueError(f"Unknown protocol stage: {protocol}")


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("None of the required candidate files exists:\n" +
                            "\n".join(str(p) for p in paths))


def require_consistency(root: Path, dataset: str) -> Path:
    base = root / "datasets" / dataset / "results" / "operational"
    if dataset == "UNSW-NB15":
        path = base / "predictive_consistency_definitive.csv"
    else:
        path = base / "predictive_consistency.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    bool_cols = [
        c for c in df.columns
        if c.startswith("mcc_consistent") or c == "predictive_consistent"
    ]
    if not bool_cols:
        raise RuntimeError(f"No predictive consistency flag found in {path}")

    ok = True
    for c in bool_cols:
        vals = df[c]
        if vals.dtype != bool:
            vals = vals.astype(str).str.lower().map({"true": True, "false": False})
        ok = ok and bool(vals.fillna(False).all())

    if not ok:
        raise RuntimeError(f"Predictive consistency is not fully satisfied: {path}")

    expected = 15
    if len(df) != expected:
        raise RuntimeError(
            f"Expected {expected} consistency rows for {dataset}, found {len(df)}"
        )
    return path


def load_unsw(root: Path):
    base = root / "datasets" / "UNSW-NB15" / "results" / "operational"
    pareto = first_existing([
        base / "pareto_input_definitive.csv",
        base / "pareto_input_frozen.csv",
    ])
    df = pd.read_csv(pareto)

    needed = {
        "model", "protocol", "mcc", "fnr",
        "training_wall_time_median_s",
        "inference_peak_rss_median_mb",
        "model_size_median_mb",
        "single_latency_median_us",
    }
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"UNSW definitive Pareto missing columns: {sorted(missing)}")

    out = pd.DataFrame({
        "dataset": "UNSW-NB15",
        "model": df["model"],
        "protocol": df["protocol"],
        "mcc": df["mcc"].astype(float),
        "fnr": df["fnr"].astype(float),
        "training_wall_s": df["training_wall_time_median_s"].astype(float),
        "inference_peak_rss_mb_reported": df["inference_peak_rss_median_mb"].astype(float),
        "model_size_mb": df["model_size_median_mb"].astype(float),
        "single_latency_median_us": df["single_latency_median_us"].astype(float),
    })

    batch_path = base / "batch_inference_summary_definitive.csv"
    if not batch_path.exists():
        raise FileNotFoundError(batch_path)
    b = pd.read_csv(batch_path)

    mask = pd.Series(False, index=b.index)
    if "batch_size" in b.columns:
        mask = mask | (pd.to_numeric(b["batch_size"], errors="coerce") == 1024)
    if "batch_label" in b.columns:
        mask = mask | (b["batch_label"].astype(str) == "1024")
    b = b[mask].copy()

    if "throughput_median_rows_s" not in b.columns:
        raise RuntimeError(f"Missing throughput_median_rows_s in {batch_path}")

    thr = (
        b.groupby(["model", "protocol"], as_index=False)["throughput_median_rows_s"]
        .median()
        .rename(columns={"throughput_median_rows_s": "throughput_1024_rows_s"})
    )
    out = out.merge(thr, on=["model", "protocol"], how="left")
    return out, [pareto, batch_path]


def load_cicids(root: Path):
    base = root / "datasets" / "CICIDS2017" / "results" / "operational"
    pareto = base / "pareto_input.csv"
    if not pareto.exists():
        raise FileNotFoundError(pareto)
    df = pd.read_csv(pareto)

    needed = {
        "model", "protocol", "test_mcc", "fnr", "training_wall_s",
        "inference_peak_rss_mb", "model_size_mb",
        "single_record_latency_median_us",
    }
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"CICIDS2017 Pareto missing columns: {sorted(missing)}")

    out = pd.DataFrame({
        "dataset": "CICIDS2017",
        "model": df["model"],
        "protocol": df["protocol"],
        "mcc": df["test_mcc"].astype(float),
        "fnr": df["fnr"].astype(float),
        "training_wall_s": df["training_wall_s"].astype(float),
        "inference_peak_rss_mb_reported": df["inference_peak_rss_mb"].astype(float),
        "model_size_mb": df["model_size_mb"].astype(float),
        "single_latency_median_us": df["single_record_latency_median_us"].astype(float),
    })

    batch_path = base / "operational_inference_batches.csv"
    if not batch_path.exists():
        raise FileNotFoundError(batch_path)
    b = pd.read_csv(batch_path)
    mask = b["batch_size"].astype(str) == "1024"
    b = b[mask].copy()

    if "throughput_rows_s" not in b.columns:
        raise RuntimeError(f"Missing throughput_rows_s in {batch_path}")

    thr = (
        b.groupby(["model", "protocol"], as_index=False)["throughput_rows_s"]
        .median()
        .rename(columns={"throughput_rows_s": "throughput_1024_rows_s"})
    )
    out = out.merge(thr, on=["model", "protocol"], how="left")
    return out, [pareto, batch_path]


def load_cse(root: Path):
    base = root / "datasets" / "CSE-CIC-IDS2018" / "results" / "operational"
    pareto = base / "pareto_input.csv"
    if not pareto.exists():
        raise FileNotFoundError(pareto)
    df = pd.read_csv(pareto)

    needed = {
        "model", "protocol", "test_mcc", "fnr", "training_wall_s",
        "inference_peak_rss_mb_batch1024", "model_size_mb",
        "single_record_latency_median_us", "throughput_1024_rows_s",
    }
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f"CSE-CIC-IDS2018 Pareto missing columns: {sorted(missing)}")

    out = pd.DataFrame({
        "dataset": "CSE-CIC-IDS2018",
        "model": df["model"],
        "protocol": df["protocol"],
        "mcc": df["test_mcc"].astype(float),
        "fnr": df["fnr"].astype(float),
        "training_wall_s": df["training_wall_s"].astype(float),
        "inference_peak_rss_mb_reported":
            df["inference_peak_rss_mb_batch1024"].astype(float),
        "model_size_mb": df["model_size_mb"].astype(float),
        "single_latency_median_us": df["single_record_latency_median_us"].astype(float),
        "throughput_1024_rows_s": df["throughput_1024_rows_s"].astype(float),
    })

    return out, [pareto]


def validate_normalized(df: pd.DataFrame):
    if len(df) != 45:
        raise RuntimeError(f"Expected 45 normalized rows, found {len(df)}")

    if df.duplicated(["dataset", "model", "protocol"]).any():
        dup = df[df.duplicated(["dataset", "model", "protocol"], keep=False)]
        raise RuntimeError(f"Duplicate normalized rows:\n{dup}")

    for dataset in DATASETS:
        part = df[df["dataset"] == dataset]
        if len(part) != 15:
            raise RuntimeError(f"{dataset}: expected 15 rows, found {len(part)}")
        if set(part["model"]) != set(MODELS):
            raise RuntimeError(f"{dataset}: model set mismatch")

    required_numeric = [
        "mcc", "fnr", "training_wall_s", "inference_peak_rss_mb_reported",
        "model_size_mb", "single_latency_median_us", "throughput_1024_rows_s",
    ]
    for c in required_numeric:
        if df[c].isna().any():
            raise RuntimeError(f"Missing values in normalized metric: {c}")


def rank_tables(df):
    r = df.copy()
    r["mcc_rank"] = (
        r.groupby(["dataset", "protocol"])["mcc"]
        .rank(method="average", ascending=False)
    )
    r["block"] = r["dataset"] + " | " + r["protocol"]

    avg = (
        r.groupby("model", as_index=False)
        .agg(
            average_rank=("mcc_rank", "mean"),
            median_rank=("mcc_rank", "median"),
            mean_mcc=("mcc", "mean"),
            median_mcc=("mcc", "median"),
            wins=("mcc_rank", lambda x: int((x == 1).sum())),
            top2=("mcc_rank", lambda x: int((x <= 2).sum())),
        )
        .sort_values(["average_rank", "mean_mcc"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return r, avg


def friedman_nemenyi(rank_df):
    matrix = (
        rank_df.pivot(index="block", columns="model", values="mcc")
        .reindex(columns=MODELS)
    )
    if matrix.shape != (9, 5) or matrix.isna().any().any():
        raise RuntimeError(
            f"Friedman requires a complete 9x5 matrix; got {matrix.shape}"
        )

    stat, p = friedmanchisquare(*(matrix[m].values for m in MODELS))
    fried = pd.DataFrame([{
        "n_blocks": int(matrix.shape[0]),
        "n_models": int(matrix.shape[1]),
        "friedman_chi_square": float(stat),
        "p_value": float(p),
        "alpha": 0.05,
        "significant": bool(p < 0.05),
    }])

    ranks = matrix.rank(axis=1, method="average", ascending=False)
    avg = ranks.mean(axis=0)

    k = len(MODELS)
    n = len(matrix)
    se = math.sqrt(k * (k + 1) / (6.0 * n))
    qcrit = float(studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0))
    cd = qcrit * se

    rows = []
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            diff = abs(float(avg[a] - avg[b]))
            qstat = diff / se
            pval = float(studentized_range.sf(qstat * math.sqrt(2.0), k, np.inf))
            rows.append({
                "model_a": a,
                "model_b": b,
                "average_rank_a": float(avg[a]),
                "average_rank_b": float(avg[b]),
                "absolute_rank_difference": diff,
                "nemenyi_standard_error": se,
                "critical_difference_alpha_0_05": cd,
                "p_value_approx": pval,
                "significant_alpha_0_05": bool(diff > cd),
            })

    return fried, pd.DataFrame(rows), matrix, ranks


def kendall_cross_dataset(rank_df):
    rows = []
    for stage in STAGES:
        stage_df = rank_df[rank_df["protocol_stage"] == stage]
        datasets = DATASETS
        for i, a in enumerate(datasets):
            for b in datasets[i + 1:]:
                ra = (
                    stage_df[stage_df["dataset"] == a]
                    .set_index("model")["mcc_rank"]
                    .reindex(MODELS)
                )
                rb = (
                    stage_df[stage_df["dataset"] == b]
                    .set_index("model")["mcc_rank"]
                    .reindex(MODELS)
                )
                tau, p = kendalltau(ra.values, rb.values, variant="b")
                rows.append({
                    "protocol_stage": stage,
                    "dataset_a": a,
                    "dataset_b": b,
                    "kendall_tau_b": float(tau),
                    "p_value": float(p),
                    "n_models": len(MODELS),
                    "semantic_comparability":
                        "high" if stage == "P1" else "limited; protocol semantics differ by dataset",
                })
    return pd.DataFrame(rows)


def protocol_shift(df):
    p = (
        df.pivot_table(
            index=["dataset", "model"],
            columns="protocol_stage",
            values="mcc",
            aggfunc="first",
        )
        .reset_index()
    )
    for s in STAGES:
        if s not in p.columns:
            raise RuntimeError(f"Missing stage {s} in protocol sensitivity table")

    p["mcc_drop_P1_to_P2"] = p["P1"] - p["P2"]
    p["mcc_drop_P1_to_P3"] = p["P1"] - p["P3"]
    p["mcc_change_P2_to_P3"] = p["P3"] - p["P2"]
    return p


def is_pareto(values: np.ndarray, maximize: list[bool]) -> np.ndarray:
    n = len(values)
    efficient = np.ones(n, dtype=bool)
    for i in range(n):
        if not efficient[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            better_or_equal = True
            strictly_better = False
            for k, mx in enumerate(maximize):
                vi = values[i, k]
                vj = values[j, k]
                if mx:
                    if vj < vi:
                        better_or_equal = False
                        break
                    if vj > vi:
                        strictly_better = True
                else:
                    if vj > vi:
                        better_or_equal = False
                        break
                    if vj < vi:
                        strictly_better = True
            if better_or_equal and strictly_better:
                efficient[i] = False
                break
    return efficient


def pareto_tables(df):
    rows = []
    for (dataset, protocol), part in df.groupby(["dataset", "protocol"], sort=False):
        part = part.copy().reset_index(drop=True)

        harm_cols = ["mcc", "fnr", "throughput_1024_rows_s"]
        harm = is_pareto(part[harm_cols].to_numpy(float), [True, False, True])

        local_cols = [
            "mcc", "fnr", "throughput_1024_rows_s",
            "inference_peak_rss_mb_reported",
        ]
        local = is_pareto(
            part[local_cols].to_numpy(float),
            [True, False, True, False],
        )

        for i, r in part.iterrows():
            rows.append({
                "dataset": dataset,
                "protocol": protocol,
                "protocol_stage": r["protocol_stage"],
                "model": r["model"],
                "mcc": r["mcc"],
                "fnr": r["fnr"],
                "throughput_1024_rows_s": r["throughput_1024_rows_s"],
                "inference_peak_rss_mb_reported":
                    r["inference_peak_rss_mb_reported"],
                "pareto_harmonized_3obj": bool(harm[i]),
                "pareto_local_4obj_with_reported_ram": bool(local[i]),
            })

    pb = pd.DataFrame(rows)
    freq = (
        pb.groupby("model", as_index=False)
        .agg(
            harmonized_pareto_blocks=("pareto_harmonized_3obj", "sum"),
            local4_pareto_blocks=("pareto_local_4obj_with_reported_ram", "sum"),
        )
    )
    freq["total_blocks"] = 9
    freq["harmonized_pareto_fraction"] = (
        freq["harmonized_pareto_blocks"] / freq["total_blocks"]
    )
    freq["local4_pareto_fraction"] = (
        freq["local4_pareto_blocks"] / freq["total_blocks"]
    )
    return pb, freq


def latex_escape(s):
    return str(s).replace("_", r"\_")


def write_tables(root, avg, fried, nemenyi, shifts, pareto_freq, rank_df):
    td = root / "paper" / "latex" / "tables"
    td.mkdir(parents=True, exist_ok=True)
    outputs = []

    # Average ranks
    p = td / "table_openidsbench_cross_dataset_ranks.tex"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Cross-dataset MCC ranking across the nine dataset--protocol blocks. Lower average rank is better.}",
        r"\label{tab:openidsbench-cross-dataset-ranks}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Avg. rank & Median rank & Wins & Top-2 & Mean MCC \\",
        r"\midrule",
    ]
    for _, r in avg.iterrows():
        lines.append(
            f"{r['model']} & {r['average_rank']:.3f} & "
            f"{r['median_rank']:.2f} & {int(r['wins'])} & "
            f"{int(r['top2'])} & {r['mean_mcc']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    p.write_text("\n".join(lines), encoding="utf-8")
    outputs.append(("table", p))

    # Friedman/Nemenyi
    p = td / "table_openidsbench_friedman_nemenyi.tex"
    f = fried.iloc[0]
    sigpairs = nemenyi[nemenyi["significant_alpha_0_05"]]
    pairtxt = (
        ", ".join(
            f"{a}--{b}"
            for a, b in zip(sigpairs["model_a"], sigpairs["model_b"])
        )
        if len(sigpairs) else "None"
    )
    cd = nemenyi["critical_difference_alpha_0_05"].iloc[0]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Friedman omnibus test and Nemenyi post-hoc summary over nine complete blocks.}",
        r"\label{tab:openidsbench-friedman-nemenyi}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Statistic & Value \\",
        r"\midrule",
        f"Blocks & {int(f['n_blocks'])} \\\\",
        f"Models & {int(f['n_models'])} \\\\",
        f"Friedman $\\chi^2$ & {f['friedman_chi_square']:.4f} \\\\",
        f"$p$-value & {f['p_value']:.6g} \\\\",
        f"Nemenyi CD ($\\alpha=0.05$) & {cd:.4f} \\\\",
        f"Significant pairs & {latex_escape(pairtxt)} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    outputs.append(("table", p))

    # Protocol sensitivity
    p = td / "table_openidsbench_protocol_sensitivity.tex"
    agg = (
        shifts.groupby("model", as_index=False)
        .agg(
            mean_drop_P1_P2=("mcc_drop_P1_to_P2", "mean"),
            mean_drop_P1_P3=("mcc_drop_P1_to_P3", "mean"),
            median_drop_P1_P2=("mcc_drop_P1_to_P2", "median"),
            median_drop_P1_P3=("mcc_drop_P1_to_P3", "median"),
        )
        .sort_values("mean_drop_P1_P3")
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{MCC sensitivity to protocol changes. Values are P1 MCC minus P2/P3 MCC; larger positive values indicate larger degradation. Protocol semantics remain dataset-specific.}",
        r"\label{tab:openidsbench-protocol-sensitivity}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Mean P1--P2 & Median P1--P2 & Mean P1--P3 & Median P1--P3 \\",
        r"\midrule",
    ]
    for _, r in agg.iterrows():
        lines.append(
            f"{r['model']} & {r['mean_drop_P1_P2']:.4f} & "
            f"{r['median_drop_P1_P2']:.4f} & "
            f"{r['mean_drop_P1_P3']:.4f} & "
            f"{r['median_drop_P1_P3']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    p.write_text("\n".join(lines), encoding="utf-8")
    outputs.append(("table", p))

    # Pareto frequency
    p = td / "table_openidsbench_pareto_frequency.tex"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Frequency of Pareto-optimal membership across the nine dataset--protocol blocks. The harmonized Pareto uses MCC, FNR, and throughput@1024; the local four-objective Pareto additionally uses the reported inference peak RSS within each dataset.}",
        r"\label{tab:openidsbench-pareto-frequency}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Harmonized blocks & Harmonized fraction & Local-4 blocks & Local-4 fraction \\",
        r"\midrule",
    ]
    for _, r in pareto_freq.sort_values(
        ["harmonized_pareto_blocks", "local4_pareto_blocks"],
        ascending=False,
    ).iterrows():
        lines.append(
            f"{r['model']} & {int(r['harmonized_pareto_blocks'])} & "
            f"{r['harmonized_pareto_fraction']:.3f} & "
            f"{int(r['local4_pareto_blocks'])} & "
            f"{r['local4_pareto_fraction']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    p.write_text("\n".join(lines), encoding="utf-8")
    outputs.append(("table", p))

    return outputs


def save_figures(root, avg, shifts, pareto_freq, rank_df):
    fd = root / "paper" / "figure_data"
    pdfd = root / "paper" / "figures" / "pdf"
    pngd = root / "paper" / "figures" / "png"
    texd = root / "paper" / "latex" / "figures"
    for d in [fd, pdfd, pngd, texd]:
        d.mkdir(parents=True, exist_ok=True)

    outputs = []

    # Average ranks
    data = avg[["model", "average_rank", "wins", "top2"]].copy()
    csvp = fd / "fig_openidsbench_average_rank.csv"
    data.to_csv(csvp, index=False)
    outputs.append(("figure_data", csvp))

    plotd = data.sort_values("average_rank", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.barh(plotd["model"], plotd["average_rank"])
    ax.set_xlabel("Average MCC rank across 9 blocks (lower is better)")
    ax.set_ylabel("Model")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    pdfp = pdfd / "fig_openidsbench_average_rank.pdf"
    pngp = pngd / "fig_openidsbench_average_rank.png"
    fig.savefig(pdfp, bbox_inches="tight")
    fig.savefig(pngp, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs += [("figure_pdf", pdfp), ("figure_png", pngp)]

    # Protocol shift
    agg = (
        shifts.groupby("model", as_index=False)
        .agg(
            mean_drop_P1_P2=("mcc_drop_P1_to_P2", "mean"),
            mean_drop_P1_P3=("mcc_drop_P1_to_P3", "mean"),
        )
    )
    csvp2 = fd / "fig_openidsbench_protocol_shift.csv"
    agg.to_csv(csvp2, index=False)
    outputs.append(("figure_data", csvp2))

    x = np.arange(len(agg))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.bar(x - w / 2, agg["mean_drop_P1_P2"], width=w, label="P1→P2")
    ax.bar(x + w / 2, agg["mean_drop_P1_P3"], width=w, label="P1→P3")
    ax.set_xticks(x, agg["model"])
    ax.set_ylabel("Mean MCC degradation")
    ax.set_xlabel("Model")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    pdfp2 = pdfd / "fig_openidsbench_protocol_shift.pdf"
    pngp2 = pngd / "fig_openidsbench_protocol_shift.png"
    fig.savefig(pdfp2, bbox_inches="tight")
    fig.savefig(pngp2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs += [("figure_pdf", pdfp2), ("figure_png", pngp2)]

    # Pareto frequency
    pf = pareto_freq[
        ["model", "harmonized_pareto_blocks", "local4_pareto_blocks"]
    ].copy()
    csvp3 = fd / "fig_openidsbench_pareto_frequency.csv"
    pf.to_csv(csvp3, index=False)
    outputs.append(("figure_data", csvp3))

    x = np.arange(len(pf))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.bar(x - w / 2, pf["harmonized_pareto_blocks"], width=w, label="Harmonized 3-objective")
    ax.bar(x + w / 2, pf["local4_pareto_blocks"], width=w, label="Local 4-objective")
    ax.set_xticks(x, pf["model"])
    ax.set_ylabel("Pareto-optimal blocks (out of 9)")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 9.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    pdfp3 = pdfd / "fig_openidsbench_pareto_frequency.pdf"
    pngp3 = pngd / "fig_openidsbench_pareto_frequency.png"
    fig.savefig(pdfp3, bbox_inches="tight")
    fig.savefig(pngp3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs += [("figure_pdf", pdfp3), ("figure_png", pngp3)]

    # MCC matrix
    m = (
        rank_df.assign(
            block_label=rank_df["dataset"] + " | " + rank_df["protocol"]
        )
        .pivot(index="block_label", columns="model", values="mcc")
        .reindex(columns=MODELS)
    )
    csvp4 = fd / "fig_openidsbench_mcc_matrix.csv"
    m.reset_index().to_csv(csvp4, index=False)
    outputs.append(("figure_data", csvp4))

    fig, ax = plt.subplots(figsize=(8.2, 5.7))
    im = ax.imshow(m.to_numpy(float), aspect="auto")
    ax.set_xticks(np.arange(len(MODELS)), MODELS)
    ax.set_yticks(np.arange(len(m.index)), m.index)
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset | protocol")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m.iloc[i, j]:.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="MCC")
    fig.tight_layout()
    pdfp4 = pdfd / "fig_openidsbench_mcc_matrix.pdf"
    pngp4 = pngd / "fig_openidsbench_mcc_matrix.png"
    fig.savefig(pdfp4, bbox_inches="tight")
    fig.savefig(pngp4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    outputs += [("figure_pdf", pdfp4), ("figure_png", pngp4)]

    # LaTeX wrappers
    wrappers = [
        (
            "fig_openidsbench_average_rank.tex",
            "fig_openidsbench_average_rank.pdf",
            "Average MCC rank across the nine OpenIDSBench dataset--protocol blocks. Lower ranks indicate better relative predictive performance.",
            "fig:openidsbench-average-rank",
        ),
        (
            "fig_openidsbench_protocol_shift.tex",
            "fig_openidsbench_protocol_shift.pdf",
            "Mean within-dataset MCC degradation from P1 to P2 and P3. Protocol semantics are dataset-specific and the bars quantify sensitivity rather than a common causal effect.",
            "fig:openidsbench-protocol-shift",
        ),
        (
            "fig_openidsbench_pareto_frequency.tex",
            "fig_openidsbench_pareto_frequency.pdf",
            "Frequency of Pareto-optimal membership across nine blocks for the harmonized three-objective analysis and the local four-objective analysis.",
            "fig:openidsbench-pareto-frequency",
        ),
        (
            "fig_openidsbench_mcc_matrix.tex",
            "fig_openidsbench_mcc_matrix.pdf",
            "Cross-dataset matrix of MCC values for all model and protocol combinations.",
            "fig:openidsbench-mcc-matrix",
        ),
    ]
    for filename, pdfname, caption, label in wrappers:
        p = texd / filename
        txt = (
            "\\begin{figure*}[htbp]\n"
            "\\centering\n"
            f"\\includegraphics[width=0.96\\textwidth]{{paper/figures/pdf/{pdfname}}}\n"
            f"\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n"
            "\\end{figure*}\n"
        )
        p.write_text(txt, encoding="utf-8")
        outputs.append(("figure_tex", p))

    return outputs


def write_summary(out_dir, normalized, avg, fried, nemenyi, kendall_df, shifts, pareto_freq, inputs):
    f = fried.iloc[0]
    lines = [
        "OpenIDSBench - Step 12 Cross-dataset consolidation",
        "=" * 78,
        "",
        "Scope:",
        "- 3 datasets",
        "- 5 models",
        "- 3 protocol stages per dataset",
        "- 45 model-dataset-protocol observations",
        "- 9 complete ranking blocks",
        "",
        "Methodological safeguards:",
        "- UNSW-NB15 uses definitive frozen-inference outputs.",
        "- Predictive consistency was required to be fully true for each dataset.",
        "- P2/P3 protocol semantics remain dataset-specific.",
        "- Cross-dataset throughput is harmonized to batch=1024.",
        "- Harmonized Pareto excludes RAM because historical RAM measurement scopes are not strictly identical.",
        "- Local four-objective Pareto includes the reported RAM only within each dataset/protocol block.",
        "",
        "Average MCC ranks (lower is better):",
    ]
    for _, r in avg.iterrows():
        lines.append(
            f"  {r['model']}: avg_rank={r['average_rank']:.4f}, "
            f"wins={int(r['wins'])}, top2={int(r['top2'])}, "
            f"mean_MCC={r['mean_mcc']:.6f}"
        )

    lines += [
        "",
        f"Friedman: chi2={f['friedman_chi_square']:.6f}, "
        f"p={f['p_value']:.6g}, significant={bool(f['significant'])}",
        "",
        "Nemenyi significant pairs (alpha=0.05):",
    ]
    sig = nemenyi[nemenyi["significant_alpha_0_05"]]
    if len(sig):
        for _, r in sig.iterrows():
            lines.append(
                f"  {r['model_a']} vs {r['model_b']}: "
                f"rank_diff={r['absolute_rank_difference']:.4f}, "
                f"p≈{r['p_value_approx']:.6g}"
            )
    else:
        lines.append("  none")

    lines += ["", "Pareto frequency (out of 9 blocks):"]
    for _, r in pareto_freq.sort_values(
        "harmonized_pareto_blocks", ascending=False
    ).iterrows():
        lines.append(
            f"  {r['model']}: harmonized={int(r['harmonized_pareto_blocks'])}, "
            f"local4={int(r['local4_pareto_blocks'])}"
        )

    lines += ["", "Input files:"]
    for p in inputs:
        lines.append(f"  {p.relative_to(root_dir())}")

    lines += [
        "",
        "INTERPRETATION NOTE:",
        "P1 is the most directly comparable stage across datasets. P2/P3 comparisons",
        "across datasets are rank/sensitivity summaries only; they must not be described",
        "as identical experimental interventions or causal leakage effects.",
        "",
        "STEP12_CROSS_DATASET_OK=True",
        "STEP12_PAPER_ARTIFACTS_OK=True",
    ]
    (out_dir / "cross_dataset_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    root = root_dir()
    out = root / "results" / "cross_dataset"
    out.mkdir(parents=True, exist_ok=True)

    consistency_paths = [
        require_consistency(root, d)
        for d in DATASETS
    ]

    unsw, uinputs = load_unsw(root)
    cic, cinputs = load_cicids(root)
    cse, csinputs = load_cse(root)

    df = pd.concat([unsw, cic, cse], ignore_index=True)
    df["protocol_stage"] = df["protocol"].map(stage_of)
    df["protocol_semantics"] = [
        PROTOCOL_SEMANTICS.get((d, p), "unspecified")
        for d, p in zip(df["dataset"], df["protocol"])
    ]

    validate_normalized(df)

    # Stable ordering
    dataset_order = {d: i for i, d in enumerate(DATASETS)}
    model_order = {m: i for i, m in enumerate(MODELS)}
    stage_order = {s: i for i, s in enumerate(STAGES)}
    df["_d"] = df["dataset"].map(dataset_order)
    df["_m"] = df["model"].map(model_order)
    df["_s"] = df["protocol_stage"].map(stage_order)
    df = (
        df.sort_values(["_d", "_s", "_m"])
        .drop(columns=["_d", "_m", "_s"])
        .reset_index(drop=True)
    )

    normalized_path = out / "normalized_cross_dataset.csv"
    df.to_csv(normalized_path, index=False)

    rank_df, avg = rank_tables(df)
    rank_path = out / "predictive_rankings.csv"
    avg_path = out / "average_model_ranks.csv"
    rank_df.to_csv(rank_path, index=False)
    avg.to_csv(avg_path, index=False)

    fried, nemenyi, matrix, rank_matrix = friedman_nemenyi(rank_df)
    fried_path = out / "friedman_test.csv"
    nemenyi_path = out / "nemenyi_posthoc.csv"
    fried.to_csv(fried_path, index=False)
    nemenyi.to_csv(nemenyi_path, index=False)

    kendall_df = kendall_cross_dataset(rank_df)
    kendall_path = out / "kendall_cross_dataset.csv"
    kendall_df.to_csv(kendall_path, index=False)

    shifts = protocol_shift(df)
    shift_path = out / "protocol_shift_mcc_drop.csv"
    shifts.to_csv(shift_path, index=False)

    pareto_by_block, pareto_freq = pareto_tables(df)
    pareto_block_path = out / "pareto_by_block.csv"
    pareto_freq_path = out / "pareto_frequency.csv"
    pareto_by_block.to_csv(pareto_block_path, index=False)
    pareto_freq.to_csv(pareto_freq_path, index=False)

    all_inputs = consistency_paths + uinputs + cinputs + csinputs
    prov_rows = []
    for p in all_inputs:
        prov_rows.append({
            "relative_path": str(p.relative_to(root)),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        })
    prov = pd.DataFrame(prov_rows).drop_duplicates("relative_path")
    prov_path = out / "input_provenance.csv"
    prov.to_csv(prov_path, index=False)

    table_artifacts = write_tables(
        root, avg, fried, nemenyi, shifts, pareto_freq, rank_df
    )
    fig_artifacts = save_figures(
        root, avg, shifts, pareto_freq, rank_df
    )

    write_summary(
        out, df, avg, fried, nemenyi, kendall_df,
        shifts, pareto_freq, all_inputs
    )

    # Source CSVs for the paper beyond figure-specific data
    paper_data = root / "paper" / "figure_data"
    paper_data.mkdir(parents=True, exist_ok=True)

    extra_sources = []
    mappings = [
        (avg, "table_openidsbench_cross_dataset_ranks_source.csv"),
        (nemenyi, "table_openidsbench_friedman_nemenyi_source.csv"),
        (shifts, "table_openidsbench_protocol_sensitivity_source.csv"),
        (pareto_freq, "table_openidsbench_pareto_frequency_source.csv"),
        (kendall_df, "table_openidsbench_kendall_source.csv"),
    ]
    for frame, name in mappings:
        p = paper_data / name
        frame.to_csv(p, index=False)
        extra_sources.append(("table_source", p))

    result_artifacts = [
        ("result_csv", normalized_path),
        ("result_csv", rank_path),
        ("result_csv", avg_path),
        ("result_csv", fried_path),
        ("result_csv", nemenyi_path),
        ("result_csv", kendall_path),
        ("result_csv", shift_path),
        ("result_csv", pareto_block_path),
        ("result_csv", pareto_freq_path),
        ("provenance", prov_path),
        ("result_text", out / "cross_dataset_summary.txt"),
    ]

    manifest_rows = []
    for kind, p in result_artifacts + table_artifacts + fig_artifacts + extra_sources:
        manifest_rows.append({
            "artifact_type": kind,
            "relative_path": str(p.relative_to(root)),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = out / "paper_artifacts_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print("OpenIDSBench - Step 12 Cross-dataset consolidation")
    print("=" * 72)
    print()
    print("Input consistency: all datasets verified.")
    print("Normalized rows:", len(df))
    print("Complete blocks:", rank_df["block"].nunique())
    print()
    print("Average MCC ranks:")
    print(
        avg[["model", "average_rank", "wins", "top2", "mean_mcc"]]
        .to_string(index=False)
    )
    print()
    print("Friedman:")
    print(fried.to_string(index=False))
    print()
    print("Pareto frequency:")
    print(pareto_freq.to_string(index=False))
    print()
    print(f"Results: {out}")
    print()
    print("STEP12_CROSS_DATASET_OK=True")
    print("STEP12_PAPER_ARTIFACTS_OK=True")


if __name__ == "__main__":
    main()
