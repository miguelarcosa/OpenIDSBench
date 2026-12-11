
#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATASET="CSE-CIC-IDS2018"

def root():
    r=Path(__file__).resolve().parents[2]
    return r if (r/"datasets").exists() else Path.cwd().resolve()

def esc(s):
    return str(s).replace("_",r"\_").replace("%",r"\%").replace("&",r"\&")

def f(x,d=4):
    return "--" if pd.isna(x) else f"{float(x):.{d}f}"

def main():
    R=root()
    rr=R/"datasets"/DATASET/"results"/"RF"
    if "STEP07_RF_OK=True" not in (rr/"rf_summary.txt").read_text():
        raise RuntimeError("Step 07 is not closed.")

    sel=pd.read_csv(rr/"selected_hyperparameters.csv", keep_default_na=False)
    tst=pd.read_csv(rr/"aggregate_results.csv", keep_default_na=False)
    ood=pd.read_csv(rr/"ood_aggregate_results.csv", keep_default_na=False)
    comp=pd.read_csv(rr/"complexity_summary.csv", keep_default_na=False)

    td=R/"paper"/"latex"/"tables"
    ld=R/"paper"/"latex"/"figures"
    fd=R/"paper"/"figure_data"
    pdff=R/"paper"/"figures"/"pdf"
    pngf=R/"paper"/"figures"/"png"
    for d in [td,ld,fd,pdff,pngf]: d.mkdir(parents=True,exist_ok=True)

    # Table 1
    rows=[]
    for _,r in sel.iterrows():
        rows.append(" & ".join([
            esc(r.protocol), str(int(r.n_estimators)), esc(r.max_depth),
            esc(r.max_features), str(int(r.min_samples_leaf)),
            esc(r.class_weight), f(r.validation_mcc),
            f(r.validation_recall), f(r.validation_fpr,6),
            str(int(r.validation_total_nodes))
        ])+r" \\")
    tex=r"""\begin{table*}[t]
\centering
\caption{Random Forest hyperparameters selected by validation MCC on CSE-CIC-IDS2018. For P2 and P3, the OOD split is diagnostic only and is not used for model selection.}
\label{tab:csecic2018_rf_selection}
\small
\begin{tabular}{lrrrrlrrrr}
\toprule
Protocol & Trees & Depth & Features & Leaf & Class weight & MCC & Recall & FPR & Nodes\\
\midrule
"""+ "\n".join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td/"table_csecic2018_rf_selection.tex").write_text(tex)

    # Table 2
    rows=[]
    for _,r in tst.iterrows():
        m=f"{f(r.mcc_mean)} [{f(r.mcc_ci95_low)}, {f(r.mcc_ci95_high)}]"
        rows.append(" & ".join([
            esc(r.protocol),m,f(r.f1_mean),f(r.precision_mean),
            f(r.recall_mean,6),f(r.roc_auc_mean),f(r.average_precision_mean),
            f(r.fpr_mean,6),f(r.fnr_mean,6)
        ])+r" \\")
    tex=r"""\begin{table*}[t]
\centering
\caption{Final Random Forest test performance on CSE-CIC-IDS2018 over five seeds. MCC is reported as mean with 95\% confidence interval. AP denotes average precision.}
\label{tab:csecic2018_rf_test}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & MCC [95\% CI] & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR\\
\midrule
"""+ "\n".join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td/"table_csecic2018_rf_test.tex").write_text(tex)

    # Table 3
    rows=[]
    for _,r in ood.iterrows():
        m=f"{f(r.mcc_mean)} [{f(r.mcc_ci95_low)}, {f(r.mcc_ci95_high)}]"
        rows.append(" & ".join([
            esc(r.protocol),m,f(r.f1_mean),f(r.precision_mean),
            f(r.recall_mean,6),f(r.roc_auc_mean),f(r.average_precision_mean),
            f(r.fpr_mean,6),f(r.fnr_mean,6)
        ])+r" \\")
    tex=r"""\begin{table*}[t]
\centering
\caption{Random Forest OOD diagnostic performance on CSE-CIC-IDS2018 over five seeds. The OOD partition is never used for hyperparameter selection.}
\label{tab:csecic2018_rf_ood}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & MCC [95\% CI] & F1 & Precision & Recall & ROC-AUC & AP & FPR & FNR\\
\midrule
"""+ "\n".join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td/"table_csecic2018_rf_ood.tex").write_text(tex)

    # Table 4
    rows=[]
    for _,r in comp.iterrows():
        rows.append(" & ".join([
            esc(r.protocol),str(int(r.n_estimators)),str(int(r.n_input_features)),
            f(r.mean_tree_depth_mean,2),f(r.max_tree_depth_observed_mean,2),
            f(r.mean_leaves_per_tree_mean,1),
            str(int(round(r.total_leaves_mean))),
            f(r.mean_nodes_per_tree_mean,1),
            str(int(round(r.total_nodes_mean)))
        ])+r" \\")
    tex=r"""\begin{table*}[t]
\centering
\caption{Random Forest structural complexity on CSE-CIC-IDS2018, averaged over five final seeds.}
\label{tab:csecic2018_rf_complexity}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Protocol & Trees & Features & Mean depth & Max depth & Leaves/tree & Total leaves & Nodes/tree & Total nodes\\
\midrule
"""+ "\n".join(rows)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (td/"table_csecic2018_rf_complexity.tex").write_text(tex)

    order=["P1_random","P2_cross_day","P3_clean_cross_day"]
    labels=["P1 random","P2 cross-day","P3 clean cross-day"]

    # Figure 1: MCC transfer
    d=(sel[["protocol","validation_mcc"]].rename(columns={"validation_mcc":"selection_mcc"})
       .merge(ood[["protocol","mcc_mean","mcc_ci95_low","mcc_ci95_high"]]
              .rename(columns={"mcc_mean":"ood_mcc","mcc_ci95_low":"ood_low","mcc_ci95_high":"ood_high"}),
              on="protocol",how="left")
       .merge(tst[["protocol","mcc_mean","mcc_ci95_low","mcc_ci95_high"]]
              .rename(columns={"mcc_mean":"test_mcc","mcc_ci95_low":"test_low","mcc_ci95_high":"test_high"}),
              on="protocol",how="left"))
    d["protocol"]=pd.Categorical(d.protocol,categories=order,ordered=True)
    d=d.sort_values("protocol").reset_index(drop=True)
    d.to_csv(fd/"fig_csecic2018_rf_selection_ood_test_mcc.csv",index=False)

    x=np.arange(3); w=.24
    fig,ax=plt.subplots(figsize=(8.2,4.9))
    ax.bar(x-w,d.selection_mcc.astype(float),w,label="Selection MCC")
    ov=pd.to_numeric(d.ood_mcc,errors="coerce")
    lo=pd.to_numeric(d.ood_low,errors="coerce"); hi=pd.to_numeric(d.ood_high,errors="coerce")
    oe=np.vstack([(ov-lo).fillna(0).to_numpy(),(hi-ov).fillna(0).to_numpy()])
    ax.bar(x,ov.fillna(0),w,yerr=oe,capsize=3,label="OOD MCC")
    tv=d.test_mcc.astype(float); tl=d.test_low.astype(float); th=d.test_high.astype(float)
    te=np.vstack([(tv-tl).to_numpy(),(th-tv).to_numpy()])
    ax.bar(x+w,tv,w,yerr=te,capsize=3,label="Test MCC")
    ax.text(x[0],.035,"N/A",ha="center",va="bottom",fontsize=9)
    ax.axhline(0,linewidth=.8)
    ax.set_ylabel("Matthews correlation coefficient (MCC)")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(-.08,1.07)
    ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout()
    fig.savefig(pdff/"fig_csecic2018_rf_selection_ood_test_mcc.pdf",bbox_inches="tight")
    fig.savefig(pngf/"fig_csecic2018_rf_selection_ood_test_mcc.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

    tex=r"""\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/pdf/fig_csecic2018_rf_selection_ood_test_mcc.pdf}
\caption{Random Forest MCC across model selection, OOD diagnostic, and final test evaluation on CSE-CIC-IDS2018. Error bars denote 95\% confidence intervals across five seeds for OOD and test results.}
\label{fig:csecic2018_rf_selection_ood_test_mcc}
\end{figure}
"""
    (ld/"fig_csecic2018_rf_selection_ood_test_mcc.tex").write_text(tex)

    # Figure 2: Recall vs FNR
    d2=tst[["protocol","recall_mean","recall_ci95_low","recall_ci95_high",
            "fnr_mean","fnr_ci95_low","fnr_ci95_high"]].copy()
    d2["protocol"]=pd.Categorical(d2.protocol,categories=order,ordered=True)
    d2=d2.sort_values("protocol").reset_index(drop=True)
    d2.to_csv(fd/"fig_csecic2018_rf_test_recall_fnr.csv",index=False)

    rec=d2.recall_mean.astype(float); fnr=d2.fnr_mean.astype(float)
    re=np.vstack([(rec-d2.recall_ci95_low.astype(float)).to_numpy(),
                  (d2.recall_ci95_high.astype(float)-rec).to_numpy()])
    fe=np.vstack([(fnr-d2.fnr_ci95_low.astype(float)).to_numpy(),
                  (d2.fnr_ci95_high.astype(float)-fnr).to_numpy()])
    fig,ax=plt.subplots(figsize=(8.2,4.9))
    ax.bar(x-w/2,rec,w,yerr=re,capsize=3,label="Recall")
    ax.bar(x+w/2,fnr,w,yerr=fe,capsize=3,label="FNR")
    ax.set_ylabel("Rate"); ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,1.05)
    ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout()
    fig.savefig(pdff/"fig_csecic2018_rf_test_recall_fnr.pdf",bbox_inches="tight")
    fig.savefig(pngf/"fig_csecic2018_rf_test_recall_fnr.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

    tex=r"""\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/pdf/fig_csecic2018_rf_test_recall_fnr.pdf}
\caption{Random Forest attack recall and false-negative rate (FNR) on the final CSE-CIC-IDS2018 test splits. Error bars denote 95\% confidence intervals across five seeds.}
\label{fig:csecic2018_rf_test_recall_fnr}
\end{figure}
"""
    (ld/"fig_csecic2018_rf_test_recall_fnr.tex").write_text(tex)

    arts=[
      ("table","paper/latex/tables/table_csecic2018_rf_selection.tex"),
      ("table","paper/latex/tables/table_csecic2018_rf_test.tex"),
      ("table","paper/latex/tables/table_csecic2018_rf_ood.tex"),
      ("table","paper/latex/tables/table_csecic2018_rf_complexity.tex"),
      ("figure_data","paper/figure_data/fig_csecic2018_rf_selection_ood_test_mcc.csv"),
      ("figure_pdf","paper/figures/pdf/fig_csecic2018_rf_selection_ood_test_mcc.pdf"),
      ("figure_png","paper/figures/png/fig_csecic2018_rf_selection_ood_test_mcc.png"),
      ("figure_tex","paper/latex/figures/fig_csecic2018_rf_selection_ood_test_mcc.tex"),
      ("figure_data","paper/figure_data/fig_csecic2018_rf_test_recall_fnr.csv"),
      ("figure_pdf","paper/figures/pdf/fig_csecic2018_rf_test_recall_fnr.pdf"),
      ("figure_png","paper/figures/png/fig_csecic2018_rf_test_recall_fnr.png"),
      ("figure_tex","paper/latex/figures/fig_csecic2018_rf_test_recall_fnr.tex"),
    ]
    pd.DataFrame(arts,columns=["artifact_type","relative_path"]).to_csv(
        rr/"paper_artifacts_manifest.csv",index=False
    )
    print("STEP07_PAPER_ARTIFACTS_OK=True")
    for _,q in arts: print(q)

if __name__=="__main__":
    main()
