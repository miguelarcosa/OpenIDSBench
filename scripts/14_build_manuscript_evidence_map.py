#!/usr/bin/env python3
from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd

TITLE = (
    "OpenIDSBench: A Reproducible Multi-Dataset Benchmark for "
    "AI-Based Intrusion Detection under Enterprise Operational Constraints"
)

DATASETS = ["UNSW-NB15", "CICIDS2017", "CSE-CIC-IDS2018"]


def root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent.parent, here.parent, Path.cwd().resolve()]:
        if (p / "datasets").exists() and (p / "paper").exists():
            return p
    raise RuntimeError("Cannot locate OpenIDSBench root")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path, project: Path) -> str:
    return str(path.relative_to(project))


def require(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main():
    project = root()
    cross = project / "results" / "cross_dataset"
    freeze = project / "results" / "final_freeze"
    out = project / "results" / "manuscript"
    paper = project / "paper" / "manuscript"
    out.mkdir(parents=True, exist_ok=True)
    paper.mkdir(parents=True, exist_ok=True)

    required = [
        require(cross / "normalized_cross_dataset.csv"),
        require(cross / "average_model_ranks.csv"),
        require(cross / "friedman_test.csv"),
        require(cross / "nemenyi_posthoc.csv"),
        require(cross / "kendall_cross_dataset.csv"),
        require(cross / "protocol_shift_mcc_drop.csv"),
        require(cross / "pareto_frequency.csv"),
        require(cross / "pareto_by_block.csv"),
        require(freeze / "openidsbench_freeze_manifest.json"),
        require(freeze / "freeze_file_inventory.csv"),
        require(freeze / "dataset_closure_status.csv"),
    ]

    norm = pd.read_csv(cross / "normalized_cross_dataset.csv")
    ranks = pd.read_csv(cross / "average_model_ranks.csv")
    fried = pd.read_csv(cross / "friedman_test.csv").iloc[0]
    nemenyi = pd.read_csv(cross / "nemenyi_posthoc.csv")
    kendall = pd.read_csv(cross / "kendall_cross_dataset.csv")
    shifts = pd.read_csv(cross / "protocol_shift_mcc_drop.csv")
    pareto = pd.read_csv(cross / "pareto_frequency.csv")
    closure = pd.read_csv(freeze / "dataset_closure_status.csv")

    # Key facts
    best_rank = ranks.sort_values("average_rank").iloc[0]
    dt_pareto = pareto[pareto["model"] == "DT"].iloc[0]
    lr_pareto = pareto[pareto["model"] == "LR"].iloc[0]

    p1 = kendall[kendall["protocol_stage"] == "P1"].copy()
    p23 = kendall[kendall["protocol_stage"].isin(["P2", "P3"])].copy()

    cse_shift = shifts[shifts["dataset"] == "CSE-CIC-IDS2018"]
    cic_shift = shifts[shifts["dataset"] == "CICIDS2017"]
    unsw_shift = shifts[shifts["dataset"] == "UNSW-NB15"]

    findings = [
        {
            "id": "F01",
            "claim": (
                f"{best_rank['model']} achieved the best mean MCC rank "
                f"({best_rank['average_rank']:.4f}) across the nine complete blocks."
            ),
            "interpretation": (
                "This is a descriptive ranking result, not evidence of statistically "
                "significant global superiority."
            ),
            "evidence": "results/cross_dataset/average_model_ranks.csv",
        },
        {
            "id": "F02",
            "claim": (
                f"The Friedman test was not significant at alpha=0.05 "
                f"(chi-square={fried['friedman_chi_square']:.4f}, "
                f"p={fried['p_value']:.6f})."
            ),
            "interpretation": (
                "The benchmark does not provide sufficient evidence to claim a global "
                "difference among the five models across all nine blocks."
            ),
            "evidence": "results/cross_dataset/friedman_test.csv",
        },
        {
            "id": "F03",
            "claim": "Nemenyi post-hoc testing found no significant model pair at alpha=0.05.",
            "interpretation": (
                "Pairwise superiority claims should therefore be avoided in the global synthesis."
            ),
            "evidence": "results/cross_dataset/nemenyi_posthoc.csv",
        },
        {
            "id": "F04",
            "claim": (
                f"P1 ranking concordance across datasets was high: "
                + "; ".join(
                    f"{r.dataset_a} vs {r.dataset_b}: tau-b={r.kendall_tau_b:.2f}"
                    for r in p1.itertuples()
                )
                + "."
            ),
            "interpretation": (
                "Random/IID evaluation produces relatively stable model ordering across datasets."
            ),
            "evidence": "results/cross_dataset/kendall_cross_dataset.csv",
        },
        {
            "id": "F05",
            "claim": (
                "P2/P3 cross-dataset rank concordance was weak or negative in most comparisons."
            ),
            "interpretation": (
                "Model ordering under distribution shift is not reliably transferable across datasets. "
                "P2/P3 semantics remain dataset-specific."
            ),
            "evidence": "results/cross_dataset/kendall_cross_dataset.csv",
        },
        {
            "id": "F06",
            "claim": (
                f"DT was Pareto-optimal in all "
                f"{int(dt_pareto['harmonized_pareto_blocks'])}/9 harmonized blocks."
            ),
            "interpretation": (
                "DT provides the most consistently non-dominated predictive-operational trade-off."
            ),
            "evidence": "results/cross_dataset/pareto_frequency.csv",
        },
        {
            "id": "F07",
            "claim": (
                f"LR was Pareto-optimal in "
                f"{int(lr_pareto['harmonized_pareto_blocks'])}/9 harmonized blocks "
                "despite its lower predictive rank."
            ),
            "interpretation": (
                "Operational efficiency can preserve Pareto relevance even when predictive ranking is weak."
            ),
            "evidence": "results/cross_dataset/pareto_frequency.csv",
        },
        {
            "id": "F08",
            "claim": (
                "CSE-CIC-IDS2018 exhibited the largest P1-to-P2/P3 MCC degradation "
                "across the model set."
            ),
            "interpretation": (
                "The CSE protocol shift is the most severe of the three benchmarked datasets."
            ),
            "evidence": "results/cross_dataset/protocol_shift_mcc_drop.csv",
        },
        {
            "id": "F09",
            "claim": (
                "All three dataset-level operational benchmarks passed their final predictive "
                "consistency checks before the cross-dataset synthesis."
            ),
            "interpretation": (
                "Operational measurements are tied to frozen predictive behavior rather than "
                "unverified retraining variants."
            ),
            "evidence": "results/final_freeze/dataset_closure_status.csv",
        },
    ]

    findings_df = pd.DataFrame(findings)
    findings_df.to_csv(out / "key_findings.csv", index=False)

    # Evidence map
    rows = [
        ["Abstract", "A01", "Benchmark scope: 3 datasets, 5 models, 3 protocol stages, 45 observations.",
         "results/cross_dataset/cross_dataset_summary.txt", "result_text"],
        ["Abstract", "A02", "Best descriptive average MCC rank.",
         "results/cross_dataset/average_model_ranks.csv", "result_csv"],
        ["Abstract", "A03", "Friedman non-significance.",
         "results/cross_dataset/friedman_test.csv", "result_csv"],
        ["Abstract", "A04", "DT Pareto frequency.",
         "results/cross_dataset/pareto_frequency.csv", "result_csv"],
        ["Methods", "M01", "Final frozen benchmark provenance.",
         "results/final_freeze/openidsbench_freeze_manifest.json", "freeze_manifest"],
        ["Methods", "M02", "Dataset-level predictive consistency closure.",
         "results/final_freeze/dataset_closure_status.csv", "freeze_result"],
        ["Methods", "M03", "Cross-dataset normalized analysis table.",
         "results/cross_dataset/normalized_cross_dataset.csv", "result_csv"],
        ["Methods", "M04", "Harmonized throughput and Pareto analysis.",
         "results/cross_dataset/pareto_by_block.csv", "result_csv"],
        ["Results", "R01", "Average model ranks.",
         "results/cross_dataset/average_model_ranks.csv", "result_csv"],
        ["Results", "R02", "Friedman omnibus test.",
         "results/cross_dataset/friedman_test.csv", "result_csv"],
        ["Results", "R03", "Nemenyi post-hoc comparisons.",
         "results/cross_dataset/nemenyi_posthoc.csv", "result_csv"],
        ["Results", "R04", "Cross-dataset Kendall rank stability.",
         "results/cross_dataset/kendall_cross_dataset.csv", "result_csv"],
        ["Results", "R05", "Protocol-shift MCC sensitivity.",
         "results/cross_dataset/protocol_shift_mcc_drop.csv", "result_csv"],
        ["Results", "R06", "Pareto frequency.",
         "results/cross_dataset/pareto_frequency.csv", "result_csv"],
        ["Discussion", "D01", "IID rank stability versus shift instability.",
         "results/cross_dataset/kendall_cross_dataset.csv", "result_csv"],
        ["Discussion", "D02", "Predictive/operational trade-off and DT consistency.",
         "results/cross_dataset/pareto_frequency.csv", "result_csv"],
        ["Discussion", "D03", "Dataset-specific severity of protocol shift.",
         "results/cross_dataset/protocol_shift_mcc_drop.csv", "result_csv"],
        ["Reproducibility", "P01", "Complete frozen-file inventory.",
         "results/final_freeze/freeze_file_inventory.csv", "freeze_inventory"],
        ["Reproducibility", "P02", "Canonical SHA256 list.",
         "results/final_freeze/SHA256SUMS.txt", "hash_list"],
        ["Reproducibility", "P03", "Environment snapshot.",
         "results/final_freeze/environment_snapshot.json", "environment"],
    ]

    evidence = pd.DataFrame(
        rows,
        columns=["section", "claim_id", "purpose", "evidence_file", "artifact_class"]
    )
    evidence["exists"] = evidence["evidence_file"].map(
        lambda x: (project / x).exists()
    )
    if not evidence["exists"].all():
        missing = evidence[~evidence["exists"]]
        raise RuntimeError(f"Missing manuscript evidence:\n{missing}")

    evidence.to_csv(out / "manuscript_evidence_map.csv", index=False)

    # Figures/tables plan
    plan = pd.DataFrame([
        ["Table 1", "Dataset and protocol design", "Methods",
         "dataset-specific manifests/scripts", "essential"],
        ["Table 2", "Cross-dataset MCC ranks", "Results",
         "paper/latex/tables/table_openidsbench_cross_dataset_ranks.tex", "essential"],
        ["Table 3", "Friedman/Nemenyi summary", "Results",
         "paper/latex/tables/table_openidsbench_friedman_nemenyi.tex", "essential"],
        ["Table 4", "Protocol sensitivity", "Results",
         "paper/latex/tables/table_openidsbench_protocol_sensitivity.tex", "essential"],
        ["Table 5", "Pareto frequency", "Results",
         "paper/latex/tables/table_openidsbench_pareto_frequency.tex", "essential"],
        ["Figure 1", "OpenIDSBench workflow", "Methods",
         "to_be_created_from_protocol_design", "essential"],
        ["Figure 2", "MCC matrix", "Results",
         "paper/latex/figures/fig_openidsbench_mcc_matrix.tex", "essential"],
        ["Figure 3", "Average MCC ranks", "Results",
         "paper/latex/figures/fig_openidsbench_average_rank.tex", "essential"],
        ["Figure 4", "Protocol-shift degradation", "Results",
         "paper/latex/figures/fig_openidsbench_protocol_shift.tex", "essential"],
        ["Figure 5", "Pareto frequency", "Results",
         "paper/latex/figures/fig_openidsbench_pareto_frequency.tex", "essential"],
    ], columns=["item", "content", "section", "source", "priority"])
    plan.to_csv(out / "tables_figures_plan.csv", index=False)

    # Manuscript outline
    outline = f"""# {TITLE}

## 1. Introduction
- Problem: IDS model comparisons are commonly dominated by predictive metrics under convenient evaluation protocols.
- Gap: model rankings may change under dataset shift, while deployment cost is often ignored.
- Contribution: OpenIDSBench provides a reproducible, multi-dataset comparison combining predictive robustness and operational constraints.
- Explicit contributions:
  1. Three datasets evaluated under three protocol stages each.
  2. Five representative ML models under frozen model-selection rules.
  3. Predictive and operational metrics under controlled execution.
  4. Cross-dataset rank stability analysis.
  5. Multi-objective Pareto analysis for enterprise deployment.
  6. Fully frozen and hashed experimental artifacts.

## 2. Materials and Methods
### 2.1 Benchmark design
### 2.2 Datasets
- UNSW-NB15
- CICIDS2017
- CSE-CIC-IDS2018
### 2.3 Cleaning and leakage-control policy
### 2.4 Protocol construction
- P1: random/IID baseline.
- P2: dataset-native non-IID or official evaluation.
- P3: cleaned/decontaminated counterpart.
- Important: P2/P3 semantics are dataset-specific and must not be described as identical interventions.
### 2.5 Preprocessing
### 2.6 Models and hyperparameter selection
- LR
- DT
- RF
- XGB
- MLP
### 2.7 Predictive metrics
- Primary: MCC.
- Secondary: F1, precision, recall, ROC-AUC, AP, FPR, FNR.
### 2.8 Operational benchmark
- Isolated processes.
- Single-thread execution.
- Training wall time and peak RSS.
- Single-record latency.
- Throughput@1024 for harmonized cross-dataset comparison.
- Model size.
### 2.9 Statistical analysis
- Within-block model ranks.
- Friedman omnibus test.
- Nemenyi post-hoc.
- Kendall tau-b for rank stability.
### 2.10 Multi-objective analysis
- Harmonized Pareto: MCC↑, FNR↓, throughput@1024↑.
- Local Pareto: additionally reported inference RAM↓.
### 2.11 Reproducibility and experimental freeze

## 3. Results
### 3.1 Dataset-level predictive performance
### 3.2 Ranking stability under P1
### 3.3 Ranking instability under P2/P3
### 3.4 Protocol-shift sensitivity
### 3.5 Operational efficiency
### 3.6 Pareto-optimal deployment trade-offs
### 3.7 Cross-dataset statistical synthesis

## 4. Discussion
### 4.1 Why IID rankings are not sufficient
### 4.2 Why the best predictive model is not necessarily the best deployment choice
### 4.3 DT as a consistently non-dominated operational alternative
### 4.4 Dataset-specific nature of distribution shift
### 4.5 Implications for enterprise IDS benchmarking
### 4.6 Limitations
- Three datasets only.
- Five model families.
- CPU-oriented operational benchmark.
- P2/P3 semantics are intentionally dataset-specific.
- No energy measurement in v1.
- Statistical power is limited by nine complete blocks.

## 5. Data and Code Availability
- Reference the frozen manifests and SHA256 inventory.

## 6. Conclusions
- Avoid a global "winner" claim.
- Emphasize protocol sensitivity, ranking instability under shift, and predictive-operational trade-offs.
"""
    (paper / "manuscript_outline.md").write_text(outline, encoding="utf-8")

    key_md = ["# Key findings for manuscript drafting", ""]
    for r in findings:
        key_md += [
            f"## {r['id']}",
            f"**Claim:** {r['claim']}",
            "",
            f"**Interpretation:** {r['interpretation']}",
            "",
            f"**Evidence:** `{r['evidence']}`",
            "",
        ]
    (paper / "key_findings.md").write_text("\n".join(key_md), encoding="utf-8")

    # Final manifest
    outputs = [
        out / "key_findings.csv",
        out / "manuscript_evidence_map.csv",
        out / "tables_figures_plan.csv",
        paper / "manuscript_outline.md",
        paper / "key_findings.md",
    ]
    manifest = pd.DataFrame([
        {
            "relative_path": rel(p, project),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        }
        for p in outputs
    ])
    manifest.to_csv(out / "manuscript_artifacts_manifest.csv", index=False)

    summary = [
        "OpenIDSBench - Step 14 Manuscript Evidence Map",
        "=" * 72,
        f"Title: {TITLE}",
        f"Evidence entries: {len(evidence)}",
        f"Key findings: {len(findings_df)}",
        f"Tables/figures planned: {len(plan)}",
        f"All evidence files present: {bool(evidence['exists'].all())}",
        "",
        "STEP14_MANUSCRIPT_EVIDENCE_OK=True",
    ]
    (out / "manuscript_evidence_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )

    print("\n".join(summary))
    print()
    print("Primary outputs:")
    for p in outputs:
        print(" ", rel(p, project))


if __name__ == "__main__":
    main()
