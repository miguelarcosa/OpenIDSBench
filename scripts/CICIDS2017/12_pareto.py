#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 12: Pareto analysis.

Primary 4D enterprise Pareto objectives:
    maximize test MCC
    minimize FNR
    maximize full-batch throughput
    minimize standardized inference peak RSS (batch=1024)

No subjective weights are used.

Also computes descriptive 2D projections:
    MCC vs throughput
    MCC vs memory
    FNR vs throughput

Inputs
------
datasets/CICIDS2017/results/operational/pareto_input_fixed_memory.csv

Outputs
-------
datasets/CICIDS2017/results/pareto/
    pareto_4d.csv
    pareto_2d_membership.csv
    pareto_summary.txt

paper/latex/tables/
    table_cicids_pareto_4d.tex
    table_cicids_pareto_2d.tex

paper/latex/figures/
    fig_cicids_pareto_mcc_throughput.tex
    fig_cicids_pareto_mcc_memory.tex

paper/figure_data/
    fig_cicids_pareto_mcc_throughput.csv
    fig_cicids_pareto_mcc_memory.csv
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = "CICIDS2017"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]

PRIMARY_OBJECTIVES = {
    "test_mcc": "max",
    "fnr": "min",
    "full_batch_throughput_rows_s": "max",
    "inference_peak_rss_batch1024_mb": "min",
}

PROJECTIONS = {
    "mcc_throughput": {
        "test_mcc": "max",
        "full_batch_throughput_rows_s": "max",
    },
    "mcc_memory": {
        "test_mcc": "max",
        "inference_peak_rss_batch1024_mb": "min",
    },
    "fnr_throughput": {
        "fnr": "min",
        "full_batch_throughput_rows_s": "max",
    },
}


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd

    raise RuntimeError("Could not locate OpenIDSBench project root.")


def dominates(a: pd.Series, b: pd.Series, objectives: dict[str, str]) -> bool:
    no_worse = True
    strictly_better = False

    for col, direction in objectives.items():
        av = float(a[col])
        bv = float(b[col])

        if direction == "max":
            if av < bv:
                no_worse = False
                break
            if av > bv:
                strictly_better = True
        else:
            if av > bv:
                no_worse = False
                break
            if av < bv:
                strictly_better = True

    return no_worse and strictly_better


def mark_pareto(df: pd.DataFrame, objectives: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    out["pareto"] = True
    out["dominated_by"] = ""

    for i in out.index:
        dominators = []

        for j in out.index:
            if i == j:
                continue

            if dominates(out.loc[j], out.loc[i], objectives):
                dominators.append(str(out.loc[j, "model"]))

        if dominators:
            out.loc[i, "pareto"] = False
            out.loc[i, "dominated_by"] = ";".join(dominators)

    return out


def protocol_label(protocol: str) -> str:
    return {
        "P1_random": "P1 random",
        "P2_cross_day": "P2 cross-day",
        "P3_clean_cross_day": "P3 clean cross-day",
    }.get(protocol, protocol)


def latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def write_4d_table(path: Path, df: pd.DataFrame):
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{CICIDS2017 four-objective Pareto analysis. Objectives are to maximize MCC and throughput while minimizing FNR and standardized inference peak RSS at batch size 1024.}",
        r"\label{tab:cicids-pareto-4d}",
        r"\begin{tabular}{llrrrrl}",
        r"\toprule",
        r"Protocol & Model & MCC & FNR & Throughput & RSS (MB) & Pareto \\",
        r"\midrule",
    ]

    for protocol in PROTOCOLS:
        part = (
            df[df["protocol"] == protocol]
            .sort_values(
                ["pareto", "test_mcc"],
                ascending=[False, False],
            )
        )

        for _, r in part.iterrows():
            status = "Yes" if bool(r["pareto"]) else "No"
            lines.append(
                f"{latex_escape(protocol_label(protocol))} & "
                f"{r['model']} & "
                f"{r['test_mcc']:.4f} & "
                f"{r['fnr']:.4f} & "
                f"{r['full_batch_throughput_rows_s']:.0f} & "
                f"{r['inference_peak_rss_batch1024_mb']:.1f} & "
                f"{status} \\\\"
            )

        if protocol != PROTOCOLS[-1]:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def write_2d_table(path: Path, membership: pd.DataFrame):
    pivot = (
        membership
        .pivot_table(
            index=["protocol", "model"],
            columns="projection",
            values="pareto",
            aggfunc="first",
        )
        .reset_index()
    )

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{CICIDS2017 Pareto membership under descriptive two-objective projections.}",
        r"\label{tab:cicids-pareto-2d}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Protocol & Model & MCC--Throughput & MCC--Memory & FNR--Throughput \\",
        r"\midrule",
    ]

    for protocol in PROTOCOLS:
        part = pivot[pivot["protocol"] == protocol].copy()

        for _, r in part.iterrows():
            def yn(v):
                return "Yes" if bool(v) else "No"

            lines.append(
                f"{latex_escape(protocol_label(protocol))} & "
                f"{r['model']} & "
                f"{yn(r['mcc_throughput'])} & "
                f"{yn(r['mcc_memory'])} & "
                f"{yn(r['fnr_throughput'])} \\\\"
            )

        if protocol != PROTOCOLS[-1]:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def write_scatter_figure(
    path: Path,
    csv_name: str,
    xcol: str,
    ycol: str,
    xlabel: str,
    ylabel: str,
    caption: str,
    label: str,
    xmode_log: bool,
):
    xmode = "xmode=log," if xmode_log else ""

    tex = rf"""
\begin{{figure*}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    width=0.95\textwidth,
    height=8cm,
    {xmode}
    xlabel={{{xlabel}}},
    ylabel={{{ylabel}}},
    grid=major,
    legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=5}},
]
\addplot+[only marks,mark=*] table[x={xcol},y={ycol},col sep=comma,
    row predicate/.code={{\edef\temp{{\thisrow{{model}}}}\edef\target{{LR}}\ifx\temp\target\else\def\pgfplotstableuserow{{}}\fi}}]
{{paper/figure_data/{csv_name}}};
\addplot+[only marks,mark=square*] table[x={xcol},y={ycol},col sep=comma,
    row predicate/.code={{\edef\temp{{\thisrow{{model}}}}\edef\target{{DT}}\ifx\temp\target\else\def\pgfplotstableuserow{{}}\fi}}]
{{paper/figure_data/{csv_name}}};
\addplot+[only marks,mark=triangle*] table[x={xcol},y={ycol},col sep=comma,
    row predicate/.code={{\edef\temp{{\thisrow{{model}}}}\edef\target{{RF}}\ifx\temp\target\else\def\pgfplotstableuserow{{}}\fi}}]
{{paper/figure_data/{csv_name}}};
\addplot+[only marks,mark=diamond*] table[x={xcol},y={ycol},col sep=comma,
    row predicate/.code={{\edef\temp{{\thisrow{{model}}}}\edef\target{{XGB}}\ifx\temp\target\else\def\pgfplotstableuserow{{}}\fi}}]
{{paper/figure_data/{csv_name}}};
\addplot+[only marks,mark=pentagon*] table[x={xcol},y={ycol},col sep=comma,
    row predicate/.code={{\edef\temp{{\thisrow{{model}}}}\edef\target{{MLP}}\ifx\temp\target\else\def\pgfplotstableuserow{{}}\fi}}]
{{paper/figure_data/{csv_name}}};
\legend{{LR,DT,RF,XGB,MLP}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{{caption}}}
\label{{{label}}}
\end{{figure*}}
"""

    path.write_text(
        textwrap.dedent(tex).strip() + "\n",
        encoding="utf-8",
    )


def main():
    root = project_root()

    input_path = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "operational"
        / "pareto_input_fixed_memory.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    df = pd.read_csv(input_path)

    required = {
        "model",
        "protocol",
        *PRIMARY_OBJECTIVES.keys(),
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Missing required columns: {sorted(missing)}"
        )

    result_dir = (
        root
        / "datasets"
        / DATASET
        / "results"
        / "pareto"
    )
    tables_dir = root / "paper" / "latex" / "tables"
    figures_dir = root / "paper" / "latex" / "figures"
    figure_data_dir = root / "paper" / "figure_data"

    for d in [result_dir, tables_dir, figures_dir, figure_data_dir]:
        d.mkdir(parents=True, exist_ok=True)

    pareto_frames = []

    for protocol in PROTOCOLS:
        part = df[df["protocol"] == protocol].copy()

        if set(part["model"]) != set(MODELS):
            raise RuntimeError(
                f"{protocol}: expected models {MODELS}, found {sorted(part['model'].tolist())}"
            )

        marked = mark_pareto(
            part,
            PRIMARY_OBJECTIVES,
        )

        pareto_frames.append(marked)

    pareto4 = pd.concat(
        pareto_frames,
        ignore_index=True,
    )

    pareto4.to_csv(
        result_dir / "pareto_4d.csv",
        index=False,
    )

    projection_rows = []

    for projection, objectives in PROJECTIONS.items():
        for protocol in PROTOCOLS:
            part = df[df["protocol"] == protocol].copy()
            marked = mark_pareto(part, objectives)

            for _, r in marked.iterrows():
                projection_rows.append({
                    "projection": projection,
                    "protocol": protocol,
                    "model": r["model"],
                    "pareto": bool(r["pareto"]),
                    "dominated_by": r["dominated_by"],
                })

    membership = pd.DataFrame(projection_rows)

    membership.to_csv(
        result_dir / "pareto_2d_membership.csv",
        index=False,
    )

    # Figure data: one point per model/protocol.
    fig_cols = [
        "protocol",
        "model",
        "test_mcc",
        "fnr",
        "full_batch_throughput_rows_s",
        "inference_peak_rss_batch1024_mb",
    ]

    df[fig_cols].to_csv(
        figure_data_dir / "fig_cicids_pareto_mcc_throughput.csv",
        index=False,
    )

    df[fig_cols].to_csv(
        figure_data_dir / "fig_cicids_pareto_mcc_memory.csv",
        index=False,
    )

    write_4d_table(
        tables_dir / "table_cicids_pareto_4d.tex",
        pareto4,
    )

    write_2d_table(
        tables_dir / "table_cicids_pareto_2d.tex",
        membership,
    )

    write_scatter_figure(
        figures_dir / "fig_cicids_pareto_mcc_throughput.tex",
        "fig_cicids_pareto_mcc_throughput.csv",
        "full_batch_throughput_rows_s",
        "test_mcc",
        "Full-batch throughput (records/s, log scale)",
        "Test MCC",
        "CICIDS2017 predictive performance versus vectorized inference throughput.",
        "fig:cicids-pareto-mcc-throughput",
        True,
    )

    write_scatter_figure(
        figures_dir / "fig_cicids_pareto_mcc_memory.tex",
        "fig_cicids_pareto_mcc_memory.csv",
        "inference_peak_rss_batch1024_mb",
        "test_mcc",
        "Inference peak RSS at batch 1024 (MB)",
        "Test MCC",
        "CICIDS2017 predictive performance versus standardized inference-memory footprint.",
        "fig:cicids-pareto-mcc-memory",
        False,
    )

    lines = [
        "OpenIDSBench - CICIDS2017 - Pareto analysis",
        "=" * 72,
        "",
        "Primary 4D objectives:",
        "  maximize MCC",
        "  minimize FNR",
        "  maximize full-batch throughput",
        "  minimize inference peak RSS at batch=1024",
        "",
        "4D PARETO FRONTS",
    ]

    for protocol in PROTOCOLS:
        front = (
            pareto4[
                (pareto4["protocol"] == protocol)
                & (pareto4["pareto"])
            ]
            .sort_values("test_mcc", ascending=False)
        )

        lines.append(
            f"{protocol}: "
            + ", ".join(front["model"].tolist())
        )

        dominated = pareto4[
            (pareto4["protocol"] == protocol)
            & (~pareto4["pareto"])
        ]

        for _, r in dominated.iterrows():
            lines.append(
                f"  dominated: {r['model']} <- {r['dominated_by']}"
            )

    lines += [
        "",
        "2D PROJECTIONS",
    ]

    for projection in PROJECTIONS:
        lines.append(projection)

        for protocol in PROTOCOLS:
            front = membership[
                (membership["projection"] == projection)
                & (membership["protocol"] == protocol)
                & (membership["pareto"])
            ]

            lines.append(
                f"  {protocol}: "
                + ", ".join(front["model"].tolist())
            )

    (
        result_dir / "pareto_summary.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("CICIDS2017 Pareto analysis completed.")
    print()

    for protocol in PROTOCOLS:
        front = pareto4[
            (pareto4["protocol"] == protocol)
            & (pareto4["pareto"])
        ]

        print(
            f"{protocol}: "
            + " | ".join(front["model"].tolist())
        )

    print()
    print("Generated:")
    for p in [
        result_dir / "pareto_4d.csv",
        result_dir / "pareto_2d_membership.csv",
        result_dir / "pareto_summary.txt",
        tables_dir / "table_cicids_pareto_4d.tex",
        tables_dir / "table_cicids_pareto_2d.tex",
        figures_dir / "fig_cicids_pareto_mcc_throughput.tex",
        figures_dir / "fig_cicids_pareto_mcc_memory.tex",
        figure_data_dir / "fig_cicids_pareto_mcc_throughput.csv",
        figure_data_dir / "fig_cicids_pareto_mcc_memory.csv",
    ]:
        print("  ->", p.relative_to(root))


if __name__ == "__main__":
    main()
