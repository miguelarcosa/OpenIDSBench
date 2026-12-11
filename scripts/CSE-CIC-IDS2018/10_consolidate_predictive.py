
#!/usr/bin/env python3
"""
OpenIDSBench - CSE-CIC-IDS2018 - Step 10
Predictive consolidation across LR, DT, RF, XGB and MLP.

Outputs:
- normalized predictive results
- protocol-specific MCC rankings
- Kendall tau-b rank stability
- paper tables
- paper figure data
- PDF/PNG figures
- LaTeX figure wrappers
- artifact manifest

Important:
Ranking is relative. A rank-1 model in P2/P3 can still have near-zero
absolute predictive performance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

DATASET = "CSE-CIC-IDS2018"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]

MODEL_LABELS = {
    "LR": "LR",
    "DT": "DT",
    "RF": "RF",
    "XGB": "XGB",
    "MLP": "MLP",
}

METRICS = [
    "mcc",
    "f1",
    "precision",
    "recall",
    "roc_auc",
    "average_precision",
    "fpr",
    "fnr",
]


def project_root() -> Path:
    p = Path(__file__).resolve().parents[2]
    if (p / "datasets").exists():
        return p
    c = Path.cwd().resolve()
    if (c / "datasets").exists():
        return c
    raise RuntimeError("Could not locate OpenIDSBench project root.")


def esc(s) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def fmt(x, d=4) -> str:
    if x is None or pd.isna(x):
        return "--"
    return f"{float(x):.{d}f}"


def require_marker(path: Path, marker: str):
    if not path.exists():
        raise FileNotFoundError(path)
    txt = path.read_text(encoding="utf-8")
    if marker not in txt:
        raise RuntimeError(f"Required marker {marker!r} not found in {path}")


def normalize_deterministic(model: str, result_dir: Path) -> pd.DataFrame:
    """
    LR/DT: expected deterministic test results.
    Primary path: test_results.csv.
    Fallback: aggregate_results.csv if a compatible file exists.
    """
    candidates = [
        result_dir / "test_results.csv",
        result_dir / "aggregate_results.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"{model}: neither test_results.csv nor aggregate_results.csv found in {result_dir}"
        )

    df = pd.read_csv(path, keep_default_na=False)

    if "evaluation_split" in df.columns:
        df = df[df["evaluation_split"].astype(str) == "test"].copy()

    if set(PROTOCOLS) - set(df["protocol"].astype(str)):
        raise RuntimeError(
            f"{model}: missing protocols in {path}: "
            f"{set(PROTOCOLS) - set(df['protocol'].astype(str))}"
        )

    rows = []
    for protocol in PROTOCOLS:
        r = df.loc[df["protocol"].astype(str) == protocol].iloc[0]
        row = {
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "n_seeds": 1,
            "deterministic": True,
        }

        for m in METRICS:
            if m in r.index:
                val = float(r[m])
            elif f"{m}_mean" in r.index:
                val = float(r[f"{m}_mean"])
            elif m == "average_precision" and "pr_auc" in r.index:
                val = float(r["pr_auc"])
            elif m == "average_precision" and "pr_auc_mean" in r.index:
                val = float(r["pr_auc_mean"])
            else:
                val = np.nan

            row[f"{m}_mean"] = val
            row[f"{m}_std"] = 0.0
            row[f"{m}_ci95_low"] = val
            row[f"{m}_ci95_high"] = val

        rows.append(row)

    return pd.DataFrame(rows)


def normalize_stochastic(model: str, result_dir: Path) -> pd.DataFrame:
    path = result_dir / "aggregate_results.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, keep_default_na=False)

    if set(PROTOCOLS) - set(df["protocol"].astype(str)):
        raise RuntimeError(
            f"{model}: missing protocols in {path}: "
            f"{set(PROTOCOLS) - set(df['protocol'].astype(str))}"
        )

    rows = []
    for protocol in PROTOCOLS:
        r = df.loc[df["protocol"].astype(str) == protocol].iloc[0]
        row = {
            "dataset": DATASET,
            "model": model,
            "protocol": protocol,
            "n_seeds": int(r["n_seeds"]),
            "deterministic": False,
        }

        for m in METRICS:
            source = m
            if m == "average_precision" and "average_precision_mean" not in r.index:
                source = "pr_auc"

            for suffix in ["mean", "std", "ci95_low", "ci95_high"]:
                col = f"{source}_{suffix}"
                if col in r.index:
                    row[f"{m}_{suffix}"] = float(r[col])
                else:
                    row[f"{m}_{suffix}"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def load_all_results(root: Path) -> pd.DataFrame:
    base = root / "datasets" / DATASET / "results"

    require_marker(base / "LR" / "lr_summary.txt", "STEP05_LR_OK=True")
    require_marker(base / "DT" / "dt_summary.txt", "STEP06_DT_OK=True")
    require_marker(base / "RF" / "rf_summary.txt", "STEP07_RF_OK=True")
    require_marker(base / "XGB" / "xgb_summary.txt", "STEP08_XGB_OK=True")
    require_marker(base / "MLP" / "mlp_summary.txt", "STEP09_MLP_OK=True")

    frames = [
        normalize_deterministic("LR", base / "LR"),
        normalize_deterministic("DT", base / "DT"),
        normalize_stochastic("RF", base / "RF"),
        normalize_stochastic("XGB", base / "XGB"),
        normalize_stochastic("MLP", base / "MLP"),
    ]

    out = pd.concat(frames, ignore_index=True)

    expected_rows = len(MODELS) * len(PROTOCOLS)
    if len(out) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} consolidated rows, found {len(out)}"
        )

    if out[["model", "protocol"]].duplicated().any():
        raise RuntimeError("Duplicate model/protocol rows found.")

    return out


def build_rankings(consolidated: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for protocol in PROTOCOLS:
        d = (
            consolidated.loc[consolidated["protocol"] == protocol]
            .copy()
            .sort_values(
                ["mcc_mean", "recall_mean", "fpr_mean", "model"],
                ascending=[False, False, True, True],
                kind="stable",
            )
            .reset_index(drop=True)
        )

        d["rank"] = np.arange(1, len(d) + 1)

        for _, r in d.iterrows():
            rows.append({
                "protocol": protocol,
                "rank": int(r["rank"]),
                "model": r["model"],
                "mcc_mean": float(r["mcc_mean"]),
                "mcc_ci95_low": float(r["mcc_ci95_low"]),
                "mcc_ci95_high": float(r["mcc_ci95_high"]),
                "recall_mean": float(r["recall_mean"]),
                "fpr_mean": float(r["fpr_mean"]),
                "fnr_mean": float(r["fnr_mean"]),
            })

    return pd.DataFrame(rows)


def rank_stability(rankings: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("P1_random", "P2_cross_day"),
        ("P1_random", "P3_clean_cross_day"),
        ("P2_cross_day", "P3_clean_cross_day"),
    ]

    rows = []
    for p1, p2 in pairs:
        a = rankings[rankings["protocol"] == p1].set_index("model")["rank"]
        b = rankings[rankings["protocol"] == p2].set_index("model")["rank"]

        x = [int(a[m]) for m in MODELS]
        y = [int(b[m]) for m in MODELS]

        tau, pvalue = kendalltau(x, y, variant="b")

        rows.append({
            "protocol_a": p1,
            "protocol_b": p2,
            "n_models": len(MODELS),
            "kendall_tau_b": float(tau),
            "p_value": float(pvalue),
        })

    return pd.DataFrame(rows)


def make_wide_ranking(rankings: pd.DataFrame) -> pd.DataFrame:
    wide = rankings.pivot(index="model", columns="protocol", values="rank")
    wide = wide.reindex(MODELS)
    wide = wide.reset_index()
    return wide


def write_performance_table(consolidated: pd.DataFrame, path: Path):
    rows = []
    for protocol in PROTOCOLS:
        for model in MODELS:
            r = consolidated[
                (consolidated["protocol"] == protocol)
                & (consolidated["model"] == model)
            ].iloc[0]

            if bool(r["deterministic"]):
                mcc = fmt(r["mcc_mean"])
            else:
                mcc = (
                    f"{fmt(r['mcc_mean'])} "
                    f"[{fmt(r['mcc_ci95_low'])}, {fmt(r['mcc_ci95_high'])}]"
                )

            rows.append(
                " & ".join([
                    esc(protocol),
                    esc(model),
                    mcc,
                    fmt(r["f1_mean"]),
                    fmt(r["precision_mean"]),
                    fmt(r["recall_mean"], 6),
                    fmt(r["roc_auc_mean"]),
                    fmt(r["average_precision_mean"]),
                    fmt(r["fpr_mean"], 6),
                    fmt(r["fnr_mean"], 6),
                ]) + r" \\"
            )

    tex = r"""\begin{table*}[t]
\centering
\caption{Consolidated predictive performance on CSE-CIC-IDS2018. For RF, XGB, and MLP, MCC is reported as mean with 95\% confidence interval over five seeds; LR and DT are deterministic single-run models. AP denotes average precision.}
\label{tab:csecic2018_predictive_consolidated}
\small
\begin{tabular}{llrrrrrrrr}
\toprule
Protocol & Model & MCC [95\% CI] & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    path.write_text(tex, encoding="utf-8")


def write_rankings_table(rankings: pd.DataFrame, path: Path):
    rows = []
    for protocol in PROTOCOLS:
        d = rankings[rankings["protocol"] == protocol].sort_values("rank")
        for _, r in d.iterrows():
            rows.append(
                " & ".join([
                    esc(protocol),
                    str(int(r["rank"])),
                    esc(r["model"]),
                    fmt(r["mcc_mean"], 6),
                    fmt(r["recall_mean"], 6),
                    fmt(r["fnr_mean"], 6),
                ]) + r" \\"
            )

    tex = r"""\begin{table}[t]
\centering
\caption{Model ranking by final-test MCC on CSE-CIC-IDS2018. Rankings are relative within each protocol and must not be interpreted as evidence of acceptable absolute performance when MCC is near zero.}
\label{tab:csecic2018_predictive_rankings}
\small
\begin{tabular}{lrrlrr}
\toprule
Protocol & Rank & Model & MCC & Recall & FNR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(tex, encoding="utf-8")


def write_kendall_table(stability: pd.DataFrame, path: Path):
    rows = []
    for _, r in stability.iterrows():
        rows.append(
            " & ".join([
                esc(r["protocol_a"]),
                esc(r["protocol_b"]),
                str(int(r["n_models"])),
                fmt(r["kendall_tau_b"], 3),
                fmt(r["p_value"], 4),
            ]) + r" \\"
        )

    tex = r"""\begin{table}[t]
\centering
\caption{Kendall tau-b rank stability across CSE-CIC-IDS2018 evaluation protocols. The comparison uses the five benchmark models and their final-test MCC ranking.}
\label{tab:csecic2018_kendall_rank_stability}
\small
\begin{tabular}{llrrr}
\toprule
Protocol A & Protocol B & Models & $\tau_b$ & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    path.write_text(tex, encoding="utf-8")


def figure_mcc(consolidated, csv_path, pdf_path, png_path, tex_path):
    d = consolidated[
        ["model", "protocol", "mcc_mean", "mcc_ci95_low", "mcc_ci95_high"]
    ].copy()
    d.to_csv(csv_path, index=False)

    x = np.arange(len(MODELS))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    for i, protocol in enumerate(PROTOCOLS):
        q = d[d["protocol"] == protocol].set_index("model").reindex(MODELS)
        vals = q["mcc_mean"].to_numpy(dtype=float)
        low = q["mcc_ci95_low"].to_numpy(dtype=float)
        high = q["mcc_ci95_high"].to_numpy(dtype=float)
        yerr = np.vstack([vals - low, high - vals])

        ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            yerr=yerr,
            capsize=3,
            label=protocol,
        )

    ax.axhline(0.0, linewidth=0.8)
    ax.set_ylabel("Final-test MCC")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylim(-0.08, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    tex = r"""\begin{figure*}[t]
\centering
\includegraphics[width=0.92\linewidth]{figures/pdf/fig_csecic2018_predictive_mcc_by_protocol.pdf}
\caption{Final-test MCC of the five benchmark models across the three CSE-CIC-IDS2018 protocols. Error bars denote 95\% confidence intervals for RF, XGB, and MLP; LR and DT are deterministic. The near-zero P2/P3 values show that relative rank should not be confused with acceptable absolute performance.}
\label{fig:csecic2018_predictive_mcc_by_protocol}
\end{figure*}
"""
    tex_path.write_text(tex, encoding="utf-8")


def figure_rank_shift(rankings, csv_path, pdf_path, png_path, tex_path):
    wide = make_wide_ranking(rankings)
    wide.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    xs = np.arange(len(PROTOCOLS))

    for model in MODELS:
        r = wide[wide["model"] == model].iloc[0]
        ys = [r[p] for p in PROTOCOLS]
        ax.plot(xs, ys, marker="o", label=model)

    ax.set_xticks(xs)
    ax.set_xticklabels(["P1 random", "P2 cross-day", "P3 clean cross-day"])
    ax.set_ylabel("MCC rank (1 = best)")
    ax.set_yticks(range(1, len(MODELS) + 1))
    ax.set_ylim(len(MODELS) + 0.3, 0.7)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=len(MODELS), loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    tex = r"""\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/pdf/fig_csecic2018_predictive_rank_shift.pdf}
\caption{Shift in model ranking by final-test MCC across the three CSE-CIC-IDS2018 protocols. Rank changes quantify relative ordering only; they do not imply that a highly ranked model has adequate absolute performance under P2 or P3.}
\label{fig:csecic2018_predictive_rank_shift}
\end{figure}
"""
    tex_path.write_text(tex, encoding="utf-8")


def main():
    root = project_root()

    results_dir = root / "datasets" / DATASET / "results" / "predictive_consolidated"
    results_dir.mkdir(parents=True, exist_ok=True)

    table_dir = root / "paper" / "latex" / "tables"
    latex_fig_dir = root / "paper" / "latex" / "figures"
    figure_data_dir = root / "paper" / "figure_data"
    pdf_dir = root / "paper" / "figures" / "pdf"
    png_dir = root / "paper" / "figures" / "png"

    for d in [table_dir, latex_fig_dir, figure_data_dir, pdf_dir, png_dir]:
        d.mkdir(parents=True, exist_ok=True)

    consolidated = load_all_results(root)
    rankings = build_rankings(consolidated)
    stability = rank_stability(rankings)
    rank_wide = make_wide_ranking(rankings)

    consolidated.to_csv(
        results_dir / "predictive_consolidated.csv",
        index=False,
    )
    rankings.to_csv(
        results_dir / "protocol_rankings.csv",
        index=False,
    )
    stability.to_csv(
        results_dir / "rank_stability_kendall.csv",
        index=False,
    )
    rank_wide.to_csv(
        results_dir / "rank_matrix.csv",
        index=False,
    )

    write_performance_table(
        consolidated,
        table_dir / "table_csecic2018_predictive_consolidated.tex",
    )
    write_rankings_table(
        rankings,
        table_dir / "table_csecic2018_predictive_rankings.tex",
    )
    write_kendall_table(
        stability,
        table_dir / "table_csecic2018_kendall_rank_stability.tex",
    )

    figure_mcc(
        consolidated,
        figure_data_dir / "fig_csecic2018_predictive_mcc_by_protocol.csv",
        pdf_dir / "fig_csecic2018_predictive_mcc_by_protocol.pdf",
        png_dir / "fig_csecic2018_predictive_mcc_by_protocol.png",
        latex_fig_dir / "fig_csecic2018_predictive_mcc_by_protocol.tex",
    )

    figure_rank_shift(
        rankings,
        figure_data_dir / "fig_csecic2018_predictive_rank_shift.csv",
        pdf_dir / "fig_csecic2018_predictive_rank_shift.pdf",
        png_dir / "fig_csecic2018_predictive_rank_shift.png",
        latex_fig_dir / "fig_csecic2018_predictive_rank_shift.tex",
    )

    artifacts = [
        ("table", "paper/latex/tables/table_csecic2018_predictive_consolidated.tex"),
        ("table", "paper/latex/tables/table_csecic2018_predictive_rankings.tex"),
        ("table", "paper/latex/tables/table_csecic2018_kendall_rank_stability.tex"),
        ("figure_data", "paper/figure_data/fig_csecic2018_predictive_mcc_by_protocol.csv"),
        ("figure_pdf", "paper/figures/pdf/fig_csecic2018_predictive_mcc_by_protocol.pdf"),
        ("figure_png", "paper/figures/png/fig_csecic2018_predictive_mcc_by_protocol.png"),
        ("figure_tex", "paper/latex/figures/fig_csecic2018_predictive_mcc_by_protocol.tex"),
        ("figure_data", "paper/figure_data/fig_csecic2018_predictive_rank_shift.csv"),
        ("figure_pdf", "paper/figures/pdf/fig_csecic2018_predictive_rank_shift.pdf"),
        ("figure_png", "paper/figures/png/fig_csecic2018_predictive_rank_shift.png"),
        ("figure_tex", "paper/latex/figures/fig_csecic2018_predictive_rank_shift.tex"),
    ]

    pd.DataFrame(
        artifacts,
        columns=["artifact_type", "relative_path"],
    ).to_csv(
        results_dir / "paper_artifacts_manifest.csv",
        index=False,
    )

    lines = [
        "OpenIDSBench - CSE-CIC-IDS2018 - Step 10 Predictive Consolidation",
        "=" * 78,
        "",
        "MCC RANKINGS",
    ]

    for protocol in PROTOCOLS:
        d = rankings[rankings["protocol"] == protocol].sort_values("rank")
        ranking_str = " > ".join(d["model"].tolist())
        lines.append(f"{protocol}: {ranking_str}")

    lines += ["", "KENDALL TAU-B RANK STABILITY"]
    for _, r in stability.iterrows():
        lines.append(
            f"{r.protocol_a} vs {r.protocol_b}: "
            f"tau-b={r.kendall_tau_b:.6f}, "
            f"p={r.p_value:.6f}, n_models={int(r.n_models)}"
        )

    lines += [
        "",
        "INTERPRETATION NOTE",
        "- Rankings are relative within each protocol.",
        "- A first-place rank under P2/P3 does not imply acceptable predictive performance.",
        "- P2/P3 represent source/day/attack-family shift, not simple chronological IID testing.",
        "- P2-to-P3 differences reflect cleaning/decontamination sensitivity and changed class composition; they are not causal leakage effects.",
        "",
        "STEP10_PREDICTIVE_CONSOLIDATION_OK=True",
        "STEP10_PAPER_ARTIFACTS_OK=True",
    ]

    (results_dir / "predictive_consolidation_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))
    print()
    print("Protocol rankings:")
    print(rankings.to_string(index=False))
    print()
    print("Kendall tau-b:")
    print(stability.to_string(index=False))


if __name__ == "__main__":
    main()
