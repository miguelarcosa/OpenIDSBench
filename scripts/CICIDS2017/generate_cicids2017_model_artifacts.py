#!/usr/bin/env python3
"""
Genera artefactos de paper por técnica para CICIDS2017.

Uso:
    python generate_cicids2017_model_artifacts.py LR
    python generate_cicids2017_model_artifacts.py DT
    python generate_cicids2017_model_artifacts.py RF
    python generate_cicids2017_model_artifacts.py XGB
    python generate_cicids2017_model_artifacts.py MLP

También:
    python generate_cicids2017_model_artifacts.py ALL

Destinos:
    paper/latex/tables/
    paper/latex/figures/
    paper/figure_data/

Para cada modelo genera:
    table_cicids_<model>_results.tex
    table_cicids_<model>_generalization_gap.tex
    fig_cicids_<model>_mcc.tex
    fig_cicids_<model>_generalization_gap.tex
    fig_cicids_<model>_mcc.csv
    fig_cicids_<model>_generalization_gap.csv
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd


VALID_MODELS = ["LR", "DT", "RF", "XGB", "MLP"]

MODEL_CONFIG = {
    "LR": {
        "summary": "lr_protocol_summary.csv",
        "gap": "lr_generalization_gap.csv",
        "deterministic": True,
    },
    "DT": {
        "summary": "dt_protocol_summary.csv",
        "gap": "dt_generalization_gap.csv",
        "deterministic": True,
    },
    "RF": {
        "summary": "rf_protocol_summary.csv",
        "gap": "rf_generalization_gap.csv",
        "deterministic": False,
    },
    "XGB": {
        "summary": "xgb_protocol_summary.csv",
        "gap": "xgb_generalization_gap.csv",
        "deterministic": False,
    },
    "MLP": {
        "summary": "mlp_protocol_summary.csv",
        "gap": "mlp_generalization_gap.csv",
        "deterministic": False,
    },
}


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]

    if (
        (candidate / "datasets").exists()
        and (candidate / "paper").exists()
    ):
        return candidate

    cwd = Path.cwd().resolve()

    if (
        (cwd / "datasets").exists()
        and (cwd / "paper").exists()
    ):
        return cwd

    raise RuntimeError(
        "No se pudo localizar la raíz de OpenIDSBench."
    )


def esc(value) -> str:
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def get_col(df: pd.DataFrame, *names):
    for name in names:
        if name in df.columns:
            return name
    raise KeyError(
        f"No se encontró ninguna de las columnas esperadas: {names}"
    )


def normalize_summary(model: str, df: pd.DataFrame) -> pd.DataFrame:
    protocol_col = get_col(df, "protocol")

    if model in {"LR", "DT"}:
        mcc_col = get_col(df, "test_mcc")
        f1_col = get_col(df, "test_f1")
        precision_col = get_col(df, "test_precision")
        recall_col = get_col(df, "test_recall")
        roc_col = get_col(df, "test_roc_auc")
        pr_col = get_col(df, "test_pr_auc")
        fpr_col = get_col(df, "test_fpr")
        fnr_col = get_col(df, "test_fnr")

        out = pd.DataFrame({
            "protocol": df[protocol_col],
            "test_mcc": df[mcc_col].astype(float),
            "test_mcc_std": np.nan,
            "f1": df[f1_col].astype(float),
            "precision": df[precision_col].astype(float),
            "recall": df[recall_col].astype(float),
            "roc_auc": df[roc_col].astype(float),
            "pr_auc": df[pr_col].astype(float),
            "fpr": df[fpr_col].astype(float),
            "fnr": df[fnr_col].astype(float),
        })

    else:
        mcc_col = get_col(df, "test_mcc_mean")
        mcc_std_col = get_col(df, "test_mcc_std")
        f1_col = get_col(df, "test_f1_mean")
        precision_col = get_col(df, "test_precision_mean")
        recall_col = get_col(df, "test_recall_mean")
        roc_col = get_col(df, "test_roc_auc_mean")
        pr_col = get_col(df, "test_pr_auc_mean")
        fpr_col = get_col(df, "test_fpr_mean")
        fnr_col = get_col(df, "test_fnr_mean")

        out = pd.DataFrame({
            "protocol": df[protocol_col],
            "test_mcc": df[mcc_col].astype(float),
            "test_mcc_std": df[mcc_std_col].astype(float),
            "f1": df[f1_col].astype(float),
            "precision": df[precision_col].astype(float),
            "recall": df[recall_col].astype(float),
            "roc_auc": df[roc_col].astype(float),
            "pr_auc": df[pr_col].astype(float),
            "fpr": df[fpr_col].astype(float),
            "fnr": df[fnr_col].astype(float),
        })

    return out


def normalize_gap(model: str, df: pd.DataFrame) -> pd.DataFrame:
    protocol_col = get_col(df, "protocol")

    selection_col = get_col(
        df,
        "selection_mcc",
        "selection_mcc_seed0",
    )

    ood_col = get_col(
        df,
        "ood_validation_mcc",
        "ood_validation_mcc_mean",
    )

    test_col = get_col(
        df,
        "test_mcc",
        "test_mcc_mean",
    )

    if "selection_minus_test_mcc" in df.columns:
        gap_col = "selection_minus_test_mcc"
    elif "validation_minus_test_mcc" in df.columns:
        gap_col = "validation_minus_test_mcc"
    else:
        gap_col = None

    out = pd.DataFrame({
        "protocol": df[protocol_col],
        "selection_mcc": df[selection_col].astype(float),
        "ood_validation_mcc": df[ood_col].astype(float),
        "test_mcc": df[test_col].astype(float),
    })

    if gap_col:
        out["selection_minus_test_mcc"] = df[gap_col].astype(float)
    else:
        out["selection_minus_test_mcc"] = (
            out["selection_mcc"] - out["test_mcc"]
        )

    out["ood_minus_test_mcc"] = (
        out["ood_validation_mcc"]
        - out["test_mcc"]
    )

    return out


def protocol_label(protocol: str) -> str:
    mapping = {
        "P1_random": "P1 random",
        "P2_cross_day": "P2 cross-day",
        "P3_clean_cross_day": "P3 clean cross-day",
    }

    return mapping.get(
        protocol,
        protocol,
    )


def write_results_table(
    model: str,
    data: pd.DataFrame,
    path: Path,
    deterministic: bool,
):
    caption_tail = (
        "Deterministic result."
        if deterministic
        else "Five-seed mean values."
    )

    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        rf"\caption{{CICIDS2017 {model} predictive results. {caption_tail}}}",
        rf"\label{{tab:cicids-{model.lower()}-results}}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Protocol & MCC & F1 & Precision & Recall & ROC-AUC & PR-AUC & FPR & FNR \\",
        r"\midrule",
    ]

    for _, r in data.iterrows():
        lines.append(
            f"{esc(protocol_label(r['protocol']))} & "
            f"{r['test_mcc']:.4f} & "
            f"{r['f1']:.4f} & "
            f"{r['precision']:.4f} & "
            f"{r['recall']:.4f} & "
            f"{r['roc_auc']:.4f} & "
            f"{r['pr_auc']:.4f} & "
            f"{r['fpr']:.4f} & "
            f"{r['fnr']:.4f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_gap_table(
    model: str,
    data: pd.DataFrame,
    path: Path,
):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{CICIDS2017 {model} generalization-gap analysis.}}",
        rf"\label{{tab:cicids-{model.lower()}-gap}}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Protocol & Selection MCC & OOD MCC & Test MCC & Selection--Test gap \\",
        r"\midrule",
    ]

    for _, r in data.iterrows():
        lines.append(
            f"{esc(protocol_label(r['protocol']))} & "
            f"{r['selection_mcc']:.4f} & "
            f"{r['ood_validation_mcc']:.4f} & "
            f"{r['test_mcc']:.4f} & "
            f"{r['selection_minus_test_mcc']:.4f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def write_mcc_figure(
    model: str,
    csv_name: str,
    path: Path,
):
    text = rf"""
\begin{{figure}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    width=\linewidth,
    height=6.5cm,
    ylabel={{Test MCC}},
    symbolic x coords={{P1_random,P2_cross_day,P3_clean_cross_day}},
    xtick=data,
    xticklabels={{P1 random,P2 cross-day,P3 clean cross-day}},
    ymin=0,
    ymax=1.05,
    grid=major,
    nodes near coords,
    nodes near coords align={{vertical}},
]
\addplot table[
    x=protocol,
    y=test_mcc,
    col sep=comma
]{{paper/figure_data/{csv_name}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{CICIDS2017 {model} test MCC across evaluation protocols.}}
\label{{fig:cicids-{model.lower()}-mcc}}
\end{{figure}}
"""

    path.write_text(
        textwrap.dedent(text).strip() + "\n",
        encoding="utf-8",
    )


def write_gap_figure(
    model: str,
    csv_name: str,
    path: Path,
):
    text = rf"""
\begin{{figure}}[htbp]
\centering
\begin{{tikzpicture}}
\begin{{axis}}[
    ybar,
    width=\linewidth,
    height=6.5cm,
    ylabel={{Selection MCC $-$ test MCC}},
    symbolic x coords={{P1_random,P2_cross_day,P3_clean_cross_day}},
    xtick=data,
    xticklabels={{P1 random,P2 cross-day,P3 clean cross-day}},
    ymin=0,
    ymax=0.8,
    grid=major,
    nodes near coords,
    nodes near coords align={{vertical}},
]
\addplot table[
    x=protocol,
    y=selection_minus_test_mcc,
    col sep=comma
]{{paper/figure_data/{csv_name}}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{CICIDS2017 {model} generalization gap across evaluation protocols.}}
\label{{fig:cicids-{model.lower()}-gap}}
\end{{figure}}
"""

    path.write_text(
        textwrap.dedent(text).strip() + "\n",
        encoding="utf-8",
    )


def generate_for_model(
    root: Path,
    model: str,
):
    cfg = MODEL_CONFIG[model]

    result_dir = (
        root
        / "datasets"
        / "CICIDS2017"
        / "results"
        / model
    )

    summary_path = (
        result_dir
        / cfg["summary"]
    )

    gap_path = (
        result_dir
        / cfg["gap"]
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"No existe: {summary_path}"
        )

    if not gap_path.exists():
        raise FileNotFoundError(
            f"No existe: {gap_path}"
        )

    summary_raw = pd.read_csv(
        summary_path
    )

    gap_raw = pd.read_csv(
        gap_path
    )

    summary = normalize_summary(
        model,
        summary_raw,
    )

    gap = normalize_gap(
        model,
        gap_raw,
    )

    tables_dir = (
        root
        / "paper"
        / "latex"
        / "tables"
    )

    figures_dir = (
        root
        / "paper"
        / "latex"
        / "figures"
    )

    data_dir = (
        root
        / "paper"
        / "figure_data"
    )

    tables_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    slug = model.lower()

    mcc_csv = (
        f"fig_cicids_{slug}_mcc.csv"
    )

    gap_csv = (
        f"fig_cicids_{slug}_generalization_gap.csv"
    )

    summary[
        [
            "protocol",
            "test_mcc",
            "test_mcc_std",
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "pr_auc",
            "fpr",
            "fnr",
        ]
    ].to_csv(
        data_dir
        / mcc_csv,
        index=False,
    )

    gap.to_csv(
        data_dir
        / gap_csv,
        index=False,
    )

    write_results_table(
        model=model,
        data=summary,
        path=(
            tables_dir
            / f"table_cicids_{slug}_results.tex"
        ),
        deterministic=cfg["deterministic"],
    )

    write_gap_table(
        model=model,
        data=gap,
        path=(
            tables_dir
            / f"table_cicids_{slug}_generalization_gap.tex"
        ),
    )

    write_mcc_figure(
        model=model,
        csv_name=mcc_csv,
        path=(
            figures_dir
            / f"fig_cicids_{slug}_mcc.tex"
        ),
    )

    write_gap_figure(
        model=model,
        csv_name=gap_csv,
        path=(
            figures_dir
            / f"fig_cicids_{slug}_generalization_gap.tex"
        ),
    )

    generated = [
        tables_dir
        / f"table_cicids_{slug}_results.tex",

        tables_dir
        / f"table_cicids_{slug}_generalization_gap.tex",

        figures_dir
        / f"fig_cicids_{slug}_mcc.tex",

        figures_dir
        / f"fig_cicids_{slug}_generalization_gap.tex",

        data_dir
        / mcc_csv,

        data_dir
        / gap_csv,
    ]

    print()
    print(
        f"{model}: {len(generated)} artefactos generados"
    )

    for p in generated:
        print(
            f"  -> {p.relative_to(root)}"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        choices=VALID_MODELS + ["ALL"],
        help="Modelo para el que se generan los artefactos.",
    )

    args = parser.parse_args()

    root = project_root()

    if args.model == "ALL":
        models = VALID_MODELS
    else:
        models = [
            args.model
        ]

    for model in models:
        try:
            generate_for_model(
                root,
                model,
            )
        except FileNotFoundError as exc:
            if args.model == "ALL":
                print(
                    f"\n{model}: omitido ({exc})"
                )
            else:
                raise


if __name__ == "__main__":
    main()
