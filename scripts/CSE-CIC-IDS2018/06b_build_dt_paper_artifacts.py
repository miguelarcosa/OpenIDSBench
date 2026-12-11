#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATASET = "CSE-CIC-IDS2018"


def project_root() -> Path:
    p = Path(__file__).resolve().parents[2]
    if (p / "datasets").exists():
        return p
    cwd = Path.cwd().resolve()
    if (cwd / "datasets").exists():
        return cwd
    raise RuntimeError("Could not locate OpenIDSBench project root.")


def tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def fmt(x, digits=4):
    if pd.isna(x):
        return "--"
    return f"{float(x):.{digits}f}"


def main():
    root = project_root()
    results_dir = root / "datasets" / DATASET / "results" / "DT"

    selected_path = results_dir / "selected_hyperparameters.csv"
    test_path = results_dir / "test_results.csv"
    ood_path = results_dir / "ood_results.csv"
    summary_path = results_dir / "dt_summary.txt"

    for p in [selected_path, test_path, ood_path, summary_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    if "STEP06_DT_OK=True" not in summary_path.read_text(encoding="utf-8"):
        raise RuntimeError("Step 06 is not closed.")

    selected = pd.read_csv(selected_path, keep_default_na=False)
    test = pd.read_csv(test_path, keep_default_na=False)
    ood = pd.read_csv(ood_path, keep_default_na=False)

    expected = {"P1_random", "P2_cross_day", "P3_clean_cross_day"}
    if set(test["protocol"]) != expected:
        raise RuntimeError(f"Unexpected test protocols: {set(test['protocol'])}")

    tables_dir = root / "paper" / "latex" / "tables"
    latex_fig_dir = root / "paper" / "latex" / "figures"
    figure_data_dir = root / "paper" / "figure_data"
    pdf_dir = root / "paper" / "figures" / "pdf"
    png_dir = root / "paper" / "figures" / "png"

    for d in [tables_dir, latex_fig_dir, figure_data_dir, pdf_dir, png_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Table: selected hyperparameters
    rows = []
    for _, r in selected.iterrows():
        rows.append(
            " & ".join(
                [
                    tex_escape(r["protocol"]),
                    tex_escape(r["criterion"]),
                    tex_escape(r["max_depth"]),
                    str(int(r["min_samples_leaf"])),
                    tex_escape(r["class_weight"]),
                    fmt(r["validation_mcc"]),
                    fmt(r["validation_recall"]),
                    fmt(r["validation_fpr"]),
                    str(int(r["validation_n_nodes"])),
                ]
            ) + r" \\"
        )

    table_selection = r"""\begin{table}[t]
\centering
\caption{Decision Tree hyperparameters selected by validation MCC on CSE-CIC-IDS2018. For P2 and P3, selection uses only the internal stratified validation subset of the training block; the OOD split is not used for model selection.}
\label{tab:csecic2018_dt_selection}
\small
\begin{tabular}{llrrlrrrr}
\toprule
Protocol & Criterion & Depth & Leaf & Class weight & MCC & Recall & FPR & Nodes \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (tables_dir / "table_csecic2018_dt_selection.tex").write_text(
        table_selection, encoding="utf-8"
    )

    # Table: final test
    rows = []
    for _, r in test.iterrows():
        rows.append(
            " & ".join(
                [
                    tex_escape(r["protocol"]),
                    fmt(r["mcc"]),
                    fmt(r["f1"]),
                    fmt(r["precision"]),
                    fmt(r["recall"]),
                    fmt(r["roc_auc"]),
                    fmt(r["average_precision"]),
                    fmt(r["fpr"]),
                    fmt(r["fnr"]),
                ]
            ) + r" \\"
        )

    table_test = r"""\begin{table}[t]
\centering
\caption{Final Decision Tree test performance on CSE-CIC-IDS2018. P1 is an IID random split, whereas P2 and P3 evaluate transfer across source/day/attack-family shift. AP denotes average precision.}
\label{tab:csecic2018_dt_test}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & MCC & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (tables_dir / "table_csecic2018_dt_test.tex").write_text(
        table_test, encoding="utf-8"
    )

    # Table: OOD diagnostic
    rows = []
    for _, r in ood.iterrows():
        rows.append(
            " & ".join(
                [
                    tex_escape(r["protocol"]),
                    fmt(r["mcc"]),
                    fmt(r["f1"]),
                    fmt(r["precision"]),
                    fmt(r["recall"]),
                    fmt(r["roc_auc"]),
                    fmt(r["average_precision"]),
                    fmt(r["fpr"], 6),
                    fmt(r["fnr"]),
                ]
            ) + r" \\"
        )

    table_ood = r"""\begin{table}[t]
\centering
\caption{Decision Tree OOD diagnostic performance on CSE-CIC-IDS2018. The OOD partition is never used for hyperparameter selection.}
\label{tab:csecic2018_dt_ood}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & MCC & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (tables_dir / "table_csecic2018_dt_ood.tex").write_text(
        table_ood, encoding="utf-8"
    )

    # Figure data
    fig_data = (
        selected[["protocol", "validation_mcc"]]
        .rename(columns={"validation_mcc": "selection_mcc"})
        .merge(
            ood[["protocol", "mcc"]].rename(columns={"mcc": "ood_mcc"}),
            on="protocol",
            how="left",
        )
        .merge(
            test[["protocol", "mcc"]].rename(columns={"mcc": "test_mcc"}),
            on="protocol",
            how="left",
        )
    )

    order = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
    fig_data["protocol"] = pd.Categorical(
        fig_data["protocol"], categories=order, ordered=True
    )
    fig_data = fig_data.sort_values("protocol").reset_index(drop=True)
    fig_data.to_csv(
        figure_data_dir / "fig_csecic2018_dt_selection_ood_test_mcc.csv",
        index=False,
    )

    # Figure
    labels = ["P1 random", "P2 cross-day", "P3 clean cross-day"]
    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.bar(x - width, fig_data["selection_mcc"], width, label="Selection MCC")

    ood_vals = pd.to_numeric(fig_data["ood_mcc"], errors="coerce")
    ax.bar(x, ood_vals.fillna(0.0), width, label="OOD MCC")
    ax.bar(x + width, fig_data["test_mcc"], width, label="Test MCC")

    ax.text(x[0], 0.035, "N/A", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.0, linewidth=0.8)
    ax.set_ylabel("Matthews correlation coefficient (MCC)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.08, 1.07)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    pdf_path = pdf_dir / "fig_csecic2018_dt_selection_ood_test_mcc.pdf"
    png_path = png_dir / "fig_csecic2018_dt_selection_ood_test_mcc.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig_tex = r"""\begin{figure}[t]
\centering
\includegraphics[width=0.92\linewidth]{figures/pdf/fig_csecic2018_dt_selection_ood_test_mcc.pdf}
\caption{Decision Tree MCC across model selection, OOD diagnostic, and final test evaluation on CSE-CIC-IDS2018. P2 and P3 exhibit near-perfect internal selection performance but collapse under source/day/attack-family shift. The OOD split is diagnostic only and is not used for hyperparameter selection.}
\label{fig:csecic2018_dt_selection_ood_test_mcc}
\end{figure}
"""
    (latex_fig_dir / "fig_csecic2018_dt_selection_ood_test_mcc.tex").write_text(
        fig_tex, encoding="utf-8"
    )

    manifest = pd.DataFrame(
        [
            ["table", "paper/latex/tables/table_csecic2018_dt_selection.tex"],
            ["table", "paper/latex/tables/table_csecic2018_dt_test.tex"],
            ["table", "paper/latex/tables/table_csecic2018_dt_ood.tex"],
            ["figure_data", "paper/figure_data/fig_csecic2018_dt_selection_ood_test_mcc.csv"],
            ["figure_pdf", "paper/figures/pdf/fig_csecic2018_dt_selection_ood_test_mcc.pdf"],
            ["figure_png", "paper/figures/png/fig_csecic2018_dt_selection_ood_test_mcc.png"],
            ["figure_tex", "paper/latex/figures/fig_csecic2018_dt_selection_ood_test_mcc.tex"],
        ],
        columns=["artifact_type", "relative_path"],
    )
    manifest.to_csv(results_dir / "paper_artifacts_manifest.csv", index=False)

    print("CSE-CIC-IDS2018 Step 06 paper artifacts created successfully.")
    print()
    for p in manifest["relative_path"]:
        print(p)
    print()
    print("STEP06_PAPER_ARTIFACTS_OK=True")


if __name__ == "__main__":
    main()
