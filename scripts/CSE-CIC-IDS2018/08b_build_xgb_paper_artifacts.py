
#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATASET = "CSE-CIC-IDS2018"

def project_root():
    p = Path(__file__).resolve().parents[2]
    if (p / "datasets").exists():
        return p
    c = Path.cwd().resolve()
    if (c / "datasets").exists():
        return c
    raise RuntimeError("Could not locate OpenIDSBench project root.")

def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

def fmt(x, d=4):
    return "--" if pd.isna(x) else f"{float(x):.{d}f}"

def main():
    root = project_root()
    rr = root / "datasets" / DATASET / "results" / "XGB"

    summary = rr / "xgb_summary.txt"
    selected_path = rr / "selected_hyperparameters.csv"
    test_path = rr / "aggregate_results.csv"
    ood_path = rr / "ood_aggregate_results.csv"

    for p in [summary, selected_path, test_path, ood_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    if "STEP08_XGB_OK=True" not in summary.read_text(encoding="utf-8"):
        raise RuntimeError("Step 08 is not closed.")

    sel = pd.read_csv(selected_path, keep_default_na=False)
    test = pd.read_csv(test_path, keep_default_na=False)
    ood = pd.read_csv(ood_path, keep_default_na=False)

    td = root / "paper" / "latex" / "tables"
    ld = root / "paper" / "latex" / "figures"
    fd = root / "paper" / "figure_data"
    pdff = root / "paper" / "figures" / "pdf"
    pngf = root / "paper" / "figures" / "png"
    for d in [td, ld, fd, pdff, pngf]:
        d.mkdir(parents=True, exist_ok=True)

    # Selected hyperparameters table
    rows = []
    for _, r in sel.iterrows():
        rows.append(" & ".join([
            esc(r["protocol"]), str(int(r["n_estimators"])),
            fmt(r["learning_rate"], 2), str(int(r["max_depth"])),
            fmt(r["min_child_weight"], 1), esc(r["scale_pos_weight_mode"]),
            fmt(r["scale_pos_weight"], 3), fmt(r["validation_mcc"]),
            fmt(r["validation_recall"]), fmt(r["validation_fpr"], 6)
        ]) + r" \\")
    tex = r"""\begin{table*}[t]
\centering
\caption{XGBoost hyperparameters selected by validation MCC on CSE-CIC-IDS2018. For P2 and P3, the OOD split is diagnostic only and is not used for hyperparameter tuning.}
\label{tab:csecic2018_xgb_selection}
\small
\begin{tabular}{lrrrrlrrrr}
\toprule
Protocol & Trees & LR & Depth & Child & SPW mode & SPW & MCC & Recall & FPR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td / "table_csecic2018_xgb_selection.tex").write_text(tex, encoding="utf-8")

    # Final test table
    rows = []
    for _, r in test.iterrows():
        mcc_ci = f"{fmt(r['mcc_mean'])} [{fmt(r['mcc_ci95_low'])}, {fmt(r['mcc_ci95_high'])}]"
        rows.append(" & ".join([
            esc(r["protocol"]), mcc_ci, fmt(r["f1_mean"]),
            fmt(r["precision_mean"]), fmt(r["recall_mean"], 6),
            fmt(r["roc_auc_mean"]), fmt(r["average_precision_mean"]),
            fmt(r["fpr_mean"], 6), fmt(r["fnr_mean"], 6)
        ]) + r" \\")
    tex = r"""\begin{table*}[t]
\centering
\caption{Final XGBoost test performance on CSE-CIC-IDS2018 over five seeds. MCC is reported as mean with 95\% confidence interval. AP denotes average precision.}
\label{tab:csecic2018_xgb_test}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & MCC [95\% CI] & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td / "table_csecic2018_xgb_test.tex").write_text(tex, encoding="utf-8")

    # OOD table
    rows = []
    for _, r in ood.iterrows():
        mcc_ci = f"{fmt(r['mcc_mean'])} [{fmt(r['mcc_ci95_low'])}, {fmt(r['mcc_ci95_high'])}]"
        rows.append(" & ".join([
            esc(r["protocol"]), mcc_ci, fmt(r["f1_mean"]),
            fmt(r["precision_mean"]), fmt(r["recall_mean"], 6),
            fmt(r["roc_auc_mean"]), fmt(r["average_precision_mean"]),
            fmt(r["fpr_mean"], 6), fmt(r["fnr_mean"], 6)
        ]) + r" \\")
    tex = r"""\begin{table*}[t]
\centering
\caption{XGBoost OOD diagnostic performance on CSE-CIC-IDS2018 over five seeds. The OOD partition is never used for hyperparameter selection.}
\label{tab:csecic2018_xgb_ood}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & MCC [95\% CI] & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td / "table_csecic2018_xgb_ood.tex").write_text(tex, encoding="utf-8")

    order = ["P1_random", "P2_cross_day", "P3_clean_cross_day"]
    labels = ["P1 random", "P2 cross-day", "P3 clean cross-day"]
    x = np.arange(3)
    w = 0.24

    # Figure 1: MCC transfer
    d = (
        sel[["protocol", "validation_mcc"]].rename(columns={"validation_mcc": "selection_mcc"})
        .merge(
            ood[["protocol", "mcc_mean", "mcc_ci95_low", "mcc_ci95_high"]]
            .rename(columns={"mcc_mean": "ood_mcc", "mcc_ci95_low": "ood_low", "mcc_ci95_high": "ood_high"}),
            on="protocol", how="left"
        )
        .merge(
            test[["protocol", "mcc_mean", "mcc_ci95_low", "mcc_ci95_high"]]
            .rename(columns={"mcc_mean": "test_mcc", "mcc_ci95_low": "test_low", "mcc_ci95_high": "test_high"}),
            on="protocol", how="left"
        )
    )
    d["protocol"] = pd.Categorical(d["protocol"], categories=order, ordered=True)
    d = d.sort_values("protocol").reset_index(drop=True)
    d.to_csv(fd / "fig_csecic2018_xgb_selection_ood_test_mcc.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    ax.bar(x - w, d["selection_mcc"].astype(float), w, label="Selection MCC")

    ov = pd.to_numeric(d["ood_mcc"], errors="coerce")
    ol = pd.to_numeric(d["ood_low"], errors="coerce")
    oh = pd.to_numeric(d["ood_high"], errors="coerce")
    oe = np.vstack([(ov - ol).fillna(0).to_numpy(), (oh - ov).fillna(0).to_numpy()])
    ax.bar(x, ov.fillna(0), w, yerr=oe, capsize=3, label="OOD MCC")

    tv = d["test_mcc"].astype(float)
    tl = d["test_low"].astype(float)
    th = d["test_high"].astype(float)
    te = np.vstack([(tv - tl).to_numpy(), (th - tv).to_numpy()])
    ax.bar(x + w, tv, w, yerr=te, capsize=3, label="Test MCC")

    ax.text(x[0], 0.035, "N/A", ha="center", va="bottom", fontsize=9)
    ax.axhline(0, linewidth=0.8)
    ax.set_ylabel("Matthews correlation coefficient (MCC)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.08, 1.07)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(pdff / "fig_csecic2018_xgb_selection_ood_test_mcc.pdf", bbox_inches="tight")
    fig.savefig(pngf / "fig_csecic2018_xgb_selection_ood_test_mcc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    (ld / "fig_csecic2018_xgb_selection_ood_test_mcc.tex").write_text(
        r"""\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/pdf/fig_csecic2018_xgb_selection_ood_test_mcc.pdf}
\caption{XGBoost MCC across model selection, OOD diagnostic, and final test evaluation on CSE-CIC-IDS2018. Error bars denote 95\% confidence intervals across five seeds for OOD and test results.}
\label{fig:csecic2018_xgb_selection_ood_test_mcc}
\end{figure}
""",
        encoding="utf-8"
    )

    # Figure 2: Recall vs FNR
    d2 = test[[
        "protocol", "recall_mean", "recall_ci95_low", "recall_ci95_high",
        "fnr_mean", "fnr_ci95_low", "fnr_ci95_high"
    ]].copy()
    d2["protocol"] = pd.Categorical(d2["protocol"], categories=order, ordered=True)
    d2 = d2.sort_values("protocol").reset_index(drop=True)
    d2.to_csv(fd / "fig_csecic2018_xgb_test_recall_fnr.csv", index=False)

    rec = d2["recall_mean"].astype(float)
    fnr = d2["fnr_mean"].astype(float)
    re = np.vstack([
        (rec - d2["recall_ci95_low"].astype(float)).to_numpy(),
        (d2["recall_ci95_high"].astype(float) - rec).to_numpy()
    ])
    fe = np.vstack([
        (fnr - d2["fnr_ci95_low"].astype(float)).to_numpy(),
        (d2["fnr_ci95_high"].astype(float) - fnr).to_numpy()
    ])

    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    ax.bar(x - w/2, rec, w, yerr=re, capsize=3, label="Recall")
    ax.bar(x + w/2, fnr, w, yerr=fe, capsize=3, label="FNR")
    ax.set_ylabel("Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(pdff / "fig_csecic2018_xgb_test_recall_fnr.pdf", bbox_inches="tight")
    fig.savefig(pngf / "fig_csecic2018_xgb_test_recall_fnr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    (ld / "fig_csecic2018_xgb_test_recall_fnr.tex").write_text(
        r"""\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/pdf/fig_csecic2018_xgb_test_recall_fnr.pdf}
\caption{XGBoost attack recall and false-negative rate (FNR) on the final CSE-CIC-IDS2018 test splits. Error bars denote 95\% confidence intervals across five seeds.}
\label{fig:csecic2018_xgb_test_recall_fnr}
\end{figure}
""",
        encoding="utf-8"
    )

    artifacts = [
        ("table", "paper/latex/tables/table_csecic2018_xgb_selection.tex"),
        ("table", "paper/latex/tables/table_csecic2018_xgb_test.tex"),
        ("table", "paper/latex/tables/table_csecic2018_xgb_ood.tex"),
        ("figure_data", "paper/figure_data/fig_csecic2018_xgb_selection_ood_test_mcc.csv"),
        ("figure_pdf", "paper/figures/pdf/fig_csecic2018_xgb_selection_ood_test_mcc.pdf"),
        ("figure_png", "paper/figures/png/fig_csecic2018_xgb_selection_ood_test_mcc.png"),
        ("figure_tex", "paper/latex/figures/fig_csecic2018_xgb_selection_ood_test_mcc.tex"),
        ("figure_data", "paper/figure_data/fig_csecic2018_xgb_test_recall_fnr.csv"),
        ("figure_pdf", "paper/figures/pdf/fig_csecic2018_xgb_test_recall_fnr.pdf"),
        ("figure_png", "paper/figures/png/fig_csecic2018_xgb_test_recall_fnr.png"),
        ("figure_tex", "paper/latex/figures/fig_csecic2018_xgb_test_recall_fnr.tex"),
    ]
    pd.DataFrame(artifacts, columns=["artifact_type", "relative_path"]).to_csv(
        rr / "paper_artifacts_manifest.csv", index=False
    )

    print("STEP08_PAPER_ARTIFACTS_OK=True")
    for _, p in artifacts:
        print(p)

if __name__ == "__main__":
    main()
