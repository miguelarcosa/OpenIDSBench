#!/usr/bin/env python3
"""
OpenIDSBench - CICIDS2017 - Step 10: Predictive consolidation.

Reads the final LR, DT, RF, XGB and MLP protocol summaries and produces:

Results:
    datasets/CICIDS2017/results/consolidated/
        predictive_summary.csv
        rankings.csv
        kendall_tau_b.csv
        selection_test_drop.csv
        consolidation_summary.txt

Paper tables:
    paper/latex/tables/
        table_cicids_predictive_consolidated.tex
        table_cicids_rankings.tex
        table_cicids_kendall_tau.tex
        table_cicids_selection_test_drop.tex

Paper figures:
    paper/latex/figures/
        fig_cicids_all_models_mcc.tex
        fig_cicids_rank_stability.tex
        fig_cicids_selection_test_drop.tex

Figure data:
    paper/figure_data/
        fig_cicids_all_models_mcc.csv
        fig_cicids_rank_stability.csv
        fig_cicids_selection_test_drop.csv

Important terminology:
- The quantity "selection MCC - test MCC" is called selection-to-test drop,
  NOT a pure generalization gap, because the final model is refit after model
  selection.
- For P2/P3, Thursday is a genuine OOD diagnostic holdout for the final model.
- For P1, the frozen validation split participates in the final refit, so its
  post-refit score must not be interpreted as held-out OOD performance.
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


DATASET = "CICIDS2017"
MODELS = ["LR", "DT", "RF", "XGB", "MLP"]
PROTOCOLS = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]

SUMMARY_FILES = {
    "LR": "lr_protocol_summary.csv",
    "DT": "dt_protocol_summary.csv",
    "RF": "rf_protocol_summary.csv",
    "XGB": "xgb_protocol_summary.csv",
    "MLP": "mlp_protocol_summary.csv",
}

DETERMINISTIC = {
    "LR": True,
    "DT": True,
    "RF": False,
    "XGB": False,
    "MLP": False,
}


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "datasets").exists() and (candidate / "paper").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists() and (cwd / "paper").exists():
        return cwd

    raise RuntimeError("No se pudo localizar la raíz de OpenIDSBench.")


def protocol_label(protocol: str) -> str:
    return {
        "P1_random": "P1 random",
        "P2_cross_day": "P2 cross-day",
        "P3_clean_cross_day": "P3 clean cross-day",
    }.get(protocol, protocol)


def latex_escape(value) -> str:
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def first_existing(df: pd.DataFrame, *names: str) -> str:
    for name in names:
        if name in df.columns:
            return name
    raise KeyError(f"Missing expected columns: {names}")


def normalize_model_summary(model: str, raw: pd.DataFrame) -> pd.DataFrame:
    protocol_col = first_existing(raw, "protocol")

    if DETERMINISTIC[model]:
        selection_col = first_existing(raw, "selection_mcc")
        ood_col = first_existing(raw, "ood_validation_mcc")
        mcc_col = first_existing(raw, "test_mcc")
        f1_col = first_existing(raw, "test_f1")
        precision_col = first_existing(raw, "test_precision")
        recall_col = first_existing(raw, "test_recall")
        roc_col = first_existing(raw, "test_roc_auc")
        pr_col = first_existing(raw, "test_pr_auc")
        fpr_col = first_existing(raw, "test_fpr")
        fnr_col = first_existing(raw, "test_fnr")

        out = pd.DataFrame({
            "model": model,
            "protocol": raw[protocol_col],
            "selection_mcc": raw[selection_col].astype(float),
            "ood_validation_mcc": raw[ood_col].astype(float),
            "test_mcc": raw[mcc_col].astype(float),
            "test_mcc_std": 0.0,
            "test_mcc_ci95_low": np.nan,
            "test_mcc_ci95_high": np.nan,
            "f1": raw[f1_col].astype(float),
            "precision": raw[precision_col].astype(float),
            "recall": raw[recall_col].astype(float),
            "roc_auc": raw[roc_col].astype(float),
            "pr_auc": raw[pr_col].astype(float),
            "fpr": raw[fpr_col].astype(float),
            "fnr": raw[fnr_col].astype(float),
            "stochastic": False,
        })
    else:
        selection_col = first_existing(raw, "selection_mcc_seed0")
        ood_col = first_existing(raw, "ood_validation_mcc_mean")
        mcc_col = first_existing(raw, "test_mcc_mean")
        std_col = first_existing(raw, "test_mcc_std")
        low_col = first_existing(raw, "test_mcc_ci95_low")
        high_col = first_existing(raw, "test_mcc_ci95_high")
        f1_col = first_existing(raw, "test_f1_mean")
        precision_col = first_existing(raw, "test_precision_mean")
        recall_col = first_existing(raw, "test_recall_mean")
        roc_col = first_existing(raw, "test_roc_auc_mean")
        pr_col = first_existing(raw, "test_pr_auc_mean")
        fpr_col = first_existing(raw, "test_fpr_mean")
        fnr_col = first_existing(raw, "test_fnr_mean")

        out = pd.DataFrame({
            "model": model,
            "protocol": raw[protocol_col],
            "selection_mcc": raw[selection_col].astype(float),
            "ood_validation_mcc": raw[ood_col].astype(float),
            "test_mcc": raw[mcc_col].astype(float),
            "test_mcc_std": raw[std_col].astype(float),
            "test_mcc_ci95_low": raw[low_col].astype(float),
            "test_mcc_ci95_high": raw[high_col].astype(float),
            "f1": raw[f1_col].astype(float),
            "precision": raw[precision_col].astype(float),
            "recall": raw[recall_col].astype(float),
            "roc_auc": raw[roc_col].astype(float),
            "pr_auc": raw[pr_col].astype(float),
            "fpr": raw[fpr_col].astype(float),
            "fnr": raw[fnr_col].astype(float),
            "stochastic": True,
        })

    missing = set(PROTOCOLS) - set(out["protocol"])
    if missing:
        raise RuntimeError(f"{model}: missing protocols {sorted(missing)}")

    return out


def build_rankings(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for protocol in PROTOCOLS:
        part = (
            summary[summary["protocol"] == protocol]
            .copy()
            .sort_values(["test_mcc", "model"], ascending=[False, True])
        )

        # average rank handles ties correctly
        part["rank"] = part["test_mcc"].rank(
            method="average",
            ascending=False,
        )

        for _, r in part.iterrows():
            rows.append({
                "protocol": protocol,
                "model": r["model"],
                "test_mcc": float(r["test_mcc"]),
                "rank": float(r["rank"]),
            })

    return pd.DataFrame(rows)


def build_kendall(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    pairs = [
        ("P1_random", "P2_cross_day"),
        ("P1_random", "P3_clean_cross_day"),
        ("P2_cross_day", "P3_clean_cross_day"),
    ]

    for p_a, p_b in pairs:
        a = (
            summary[summary["protocol"] == p_a]
            .set_index("model")
            .loc[MODELS, "test_mcc"]
            .astype(float)
            .to_numpy()
        )

        b = (
            summary[summary["protocol"] == p_b]
            .set_index("model")
            .loc[MODELS, "test_mcc"]
            .astype(float)
            .to_numpy()
        )

        result = kendalltau(
            a,
            b,
            variant="b",
        )

        rows.append({
            "protocol_a": p_a,
            "protocol_b": p_b,
            "kendall_tau_b": float(result.statistic),
            "p_value": float(result.pvalue),
            "n_models": len(MODELS),
        })

    return pd.DataFrame(rows)


def build_selection_drop(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary[
        [
            "model",
            "protocol",
            "selection_mcc",
            "ood_validation_mcc",
            "test_mcc",
        ]
    ].copy()

    out["selection_to_test_drop"] = (
        out["selection_mcc"]
        - out["test_mcc"]
    )

    out["ood_to_test_difference"] = (
        out["ood_validation_mcc"]
        - out["test_mcc"]
    )

    return out


def make_mcc_figure_data(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary[
        [
            "model",
            "protocol",
            "test_mcc",
            "test_mcc_ci95_low",
            "test_mcc_ci95_high",
            "stochastic",
        ]
    ].copy()

    out["ci95_halfwidth"] = np.where(
        out["stochastic"],
        (
            out["test_mcc_ci95_high"]
            - out["test_mcc_ci95_low"]
        ) / 2.0,
        0.0,
    )

    return out


def write_predictive_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Consolidated CICIDS2017 test performance. RF, XGB, and MLP are five-seed means; LR and DT are deterministic.}",
        r"\label{tab:cicids-predictive-consolidated}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Protocol & Model & MCC & F1 & Precision & Recall & FPR & FNR \\",
        r"\midrule",
    ]

    for protocol in PROTOCOLS:
        part = (
            summary[summary["protocol"] == protocol]
            .sort_values("test_mcc", ascending=False)
        )

        for _, r in part.iterrows():
            lines.append(
                f"{latex_escape(protocol_label(protocol))} & "
                f"{r['model']} & "
                f"{r['test_mcc']:.4f} & "
                f"{r['f1']:.4f} & "
                f"{r['precision']:.4f} & "
                f"{r['recall']:.4f} & "
                f"{r['fpr']:.4f} & "
                f"{r['fnr']:.4f} \\\\"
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


def write_rankings_table(rankings: pd.DataFrame, path: Path) -> None:
    pivot = rankings.pivot(
        index="model",
        columns="protocol",
        values="rank",
    ).loc[MODELS]

    mcc_pivot = rankings.pivot(
        index="model",
        columns="protocol",
        values="test_mcc",
    ).loc[MODELS]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{CICIDS2017 model ranking by test MCC. Rank 1 is best.}",
        r"\label{tab:cicids-rankings}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Model & P1 random & P2 cross-day & P3 clean cross-day \\",
        r"\midrule",
    ]

    for model in MODELS:
        cells = []
        for protocol in PROTOCOLS:
            cells.append(
                f"{pivot.loc[model, protocol]:.0f} "
                f"({mcc_pivot.loc[model, protocol]:.4f})"
            )

        lines.append(
            f"{model} & "
            + " & ".join(cells)
            + r" \\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def write_kendall_table(kendall: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Kendall $\tau_b$ rank stability across CICIDS2017 protocols. With only five models, $p$-values are descriptive and should not be over-interpreted.}",
        r"\label{tab:cicids-kendall}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Protocol pair & Kendall $\tau_b$ & $p$-value \\",
        r"\midrule",
    ]

    for _, r in kendall.iterrows():
        pair = (
            f"{protocol_label(r['protocol_a'])} vs. "
            f"{protocol_label(r['protocol_b'])}"
        )

        lines.append(
            f"{latex_escape(pair)} & "
            f"{r['kendall_tau_b']:.3f} & "
            f"{r['p_value']:.3f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def write_drop_table(drop: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{CICIDS2017 selection-to-test performance drop. This is not interpreted as a pure generalization gap because final models are refit after model selection.}",
        r"\label{tab:cicids-selection-test-drop}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Protocol & Model & Selection MCC & OOD/diagnostic MCC & Test MCC & Selection--test drop \\",
        r"\midrule",
    ]

    for protocol in PROTOCOLS:
        part = (
            drop[drop["protocol"] == protocol]
            .sort_values("selection_to_test_drop", ascending=False)
        )

        for _, r in part.iterrows():
            lines.append(
                f"{latex_escape(protocol_label(protocol))} & "
                f"{r['model']} & "
                f"{r['selection_mcc']:.4f} & "
                f"{r['ood_validation_mcc']:.4f} & "
                f"{r['test_mcc']:.4f} & "
                f"{r['selection_to_test_drop']:.4f} \\\\"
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


def write_mcc_figure(path: Path, csv_name: str) -> None:
    text = rf"""
\begin{{figure*}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    bar width=7pt,
    width=0.95\textwidth,
    height=8cm,
    ylabel={{Test MCC}},
    symbolic x coords={{P1_random,P2_cross_day,P3_clean_cross_day}},
    xtick=data,
    xticklabels={{P1 random,P2 cross-day,P3 clean cross-day}},
    ymin=0,
    ymax=1.05,
    grid=major,
    legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=5}},
]
\addplot table[x=protocol,y=LR,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=DT,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=RF,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=XGB,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=MLP,col sep=comma]{{paper/figure_data/{csv_name}}};
\legend{{LR,DT,RF,XGB,MLP}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{CICIDS2017 test MCC across evaluation protocols.}}
\label{{fig:cicids-all-models-mcc}}
\end{{figure*}}
"""
    path.write_text(textwrap.dedent(text).strip() + "\\n", encoding="utf-8")

def write_rank_figure(path: Path, csv_name: str) -> None:
    text = rf"""
\begin{{figure}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    width=\linewidth,
    height=7cm,
    ylabel={{Rank (1 = best)}},
    symbolic x coords={{P1_random,P2_cross_day,P3_clean_cross_day}},
    xtick=data,
    xticklabels={{P1 random,P2 cross-day,P3 clean cross-day}},
    y dir=reverse,
    ymin=1,
    ymax=5,
    ytick={{1,2,3,4,5}},
    grid=major,
    legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=5}},
]
\addplot+[mark=*] table[x=protocol,y=LR,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot+[mark=*] table[x=protocol,y=DT,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot+[mark=*] table[x=protocol,y=RF,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot+[mark=*] table[x=protocol,y=XGB,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot+[mark=*] table[x=protocol,y=MLP,col sep=comma]{{paper/figure_data/{csv_name}}};
\legend{{LR,DT,RF,XGB,MLP}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{CICIDS2017 model-rank instability across evaluation protocols.}}
\label{{fig:cicids-rank-stability}}
\end{{figure}}
"""
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def write_drop_figure(path: Path, csv_name: str) -> None:
    text = rf"""
\begin{{figure*}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    bar width=7pt,
    width=0.95\textwidth,
    height=8cm,
    ylabel={{Selection MCC $-$ test MCC}},
    symbolic x coords={{P1_random,P2_cross_day,P3_clean_cross_day}},
    xtick=data,
    xticklabels={{P1 random,P2 cross-day,P3 clean cross-day}},
    ymin=0,
    ymax=0.8,
    grid=major,
    legend style={{at={{(0.5,1.03)}},anchor=south,legend columns=5}},
]
\addplot table[x=protocol,y=LR,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=DT,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=RF,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=XGB,col sep=comma]{{paper/figure_data/{csv_name}}};
\addplot table[x=protocol,y=MLP,col sep=comma]{{paper/figure_data/{csv_name}}};
\legend{{LR,DT,RF,XGB,MLP}}
\end{{axis}}
\end{{tikzpicture}}
\caption{{CICIDS2017 selection-to-test performance drop.}}
\label{{fig:cicids-selection-test-drop}}
\end{{figure*}}
"""
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def main() -> None:
    root = project_root()

    result_root = root / "datasets" / DATASET / "results"
    consolidated_dir = result_root / "consolidated"
    tables_dir = root / "paper" / "latex" / "tables"
    figures_dir = root / "paper" / "latex" / "figures"
    figure_data_dir = root / "paper" / "figure_data"

    for d in [consolidated_dir, tables_dir, figures_dir, figure_data_dir]:
        d.mkdir(parents=True, exist_ok=True)

    frames = []

    for model in MODELS:
        source = result_root / model / SUMMARY_FILES[model]
        if not source.exists():
            raise FileNotFoundError(f"Missing required model summary: {source}")

        raw = pd.read_csv(source)
        frames.append(normalize_model_summary(model, raw))

    summary = pd.concat(frames, ignore_index=True)
    summary["protocol"] = pd.Categorical(
        summary["protocol"],
        categories=PROTOCOLS,
        ordered=True,
    )
    summary["model"] = pd.Categorical(
        summary["model"],
        categories=MODELS,
        ordered=True,
    )
    summary = summary.sort_values(["protocol", "model"]).reset_index(drop=True)

    rankings = build_rankings(summary)
    kendall = build_kendall(summary)
    drop = build_selection_drop(summary)

    summary.to_csv(consolidated_dir / "predictive_summary.csv", index=False)
    rankings.to_csv(consolidated_dir / "rankings.csv", index=False)
    kendall.to_csv(consolidated_dir / "kendall_tau_b.csv", index=False)
    drop.to_csv(consolidated_dir / "selection_test_drop.csv", index=False)

    # Figure data: wide form keeps PGFPlots simple and robust.
    mcc_wide = summary.pivot(
        index="protocol",
        columns="model",
        values="test_mcc",
    ).reset_index()
    mcc_wide = mcc_wide[["protocol"] + MODELS]
    mcc_wide.to_csv(
        figure_data_dir / "fig_cicids_all_models_mcc.csv",
        index=False,
    )

    rank_wide = rankings.pivot(
        index="protocol",
        columns="model",
        values="rank",
    ).reset_index()
    rank_wide = rank_wide[["protocol"] + MODELS]
    rank_wide.to_csv(
        figure_data_dir / "fig_cicids_rank_stability.csv",
        index=False,
    )

    drop_wide = drop.pivot(
        index="protocol",
        columns="model",
        values="selection_to_test_drop",
    ).reset_index()
    drop_wide = drop_wide[["protocol"] + MODELS]
    drop_wide.to_csv(
        figure_data_dir / "fig_cicids_selection_test_drop.csv",
        index=False,
    )

    # Tables
    write_predictive_table(
        summary,
        tables_dir / "table_cicids_predictive_consolidated.tex",
    )
    write_rankings_table(
        rankings,
        tables_dir / "table_cicids_rankings.tex",
    )
    write_kendall_table(
        kendall,
        tables_dir / "table_cicids_kendall_tau.tex",
    )
    write_drop_table(
        drop,
        tables_dir / "table_cicids_selection_test_drop.tex",
    )

    # Figures
    write_mcc_figure(
        figures_dir / "fig_cicids_all_models_mcc.tex",
        "fig_cicids_all_models_mcc.csv",
    )
    write_rank_figure(
        figures_dir / "fig_cicids_rank_stability.tex",
        "fig_cicids_rank_stability.csv",
    )
    write_drop_figure(
        figures_dir / "fig_cicids_selection_test_drop.tex",
        "fig_cicids_selection_test_drop.csv",
    )

    # Human-readable summary
    lines = [
        "OpenIDSBench - CICIDS2017 - Predictive consolidation",
        "=" * 72,
        "",
        "TEST MCC RANKINGS",
    ]

    for protocol in PROTOCOLS:
        part = (
            rankings[rankings["protocol"] == protocol]
            .sort_values("rank")
        )

        ordered = ", ".join(
            f"{int(r['rank'])}. {r['model']} ({r['test_mcc']:.6f})"
            for _, r in part.iterrows()
        )

        lines.append(f"{protocol}: {ordered}")

    lines += [
        "",
        "KENDALL TAU-B",
    ]

    for _, r in kendall.iterrows():
        lines.append(
            f"{r['protocol_a']} vs {r['protocol_b']}: "
            f"tau_b={r['kendall_tau_b']:.3f}, "
            f"p={r['p_value']:.3f}"
        )

    lines += [
        "",
        "INTERPRETATION NOTE",
        "The selection-to-test difference is descriptive and is not treated as a pure",
        "generalization gap because the final model is refit after model selection.",
        "For P2/P3, Thursday remains a genuine OOD diagnostic evaluation of the final",
        "Monday-Wednesday-trained model; Friday is the final held-out test.",
    ]

    (consolidated_dir / "consolidation_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("CICIDS2017 predictive consolidation completed.")
    print()
    print("Rankings:")
    for protocol in PROTOCOLS:
        part = rankings[rankings["protocol"] == protocol].sort_values("rank")
        print(
            protocol,
            " | ",
            " > ".join(part["model"].astype(str).tolist()),
        )

    print()
    print("Kendall tau-b:")
    print(kendall.to_string(index=False))

    print()
    print("Generated paper artifacts:")
    for p in [
        tables_dir / "table_cicids_predictive_consolidated.tex",
        tables_dir / "table_cicids_rankings.tex",
        tables_dir / "table_cicids_kendall_tau.tex",
        tables_dir / "table_cicids_selection_test_drop.tex",
        figures_dir / "fig_cicids_all_models_mcc.tex",
        figures_dir / "fig_cicids_rank_stability.tex",
        figures_dir / "fig_cicids_selection_test_drop.tex",
        figure_data_dir / "fig_cicids_all_models_mcc.csv",
        figure_data_dir / "fig_cicids_rank_stability.csv",
        figure_data_dir / "fig_cicids_selection_test_drop.csv",
    ]:
        print("  ->", p.relative_to(root))


if __name__ == "__main__":
    main()
