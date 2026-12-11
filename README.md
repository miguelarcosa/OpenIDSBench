# OpenIDSBench

**OpenIDSBench** is a reproducible, leakage-aware benchmark for evaluating
machine-learning-based network intrusion detection under distribution shift
and operational constraints.

The repository accompanies the manuscript:

> **OpenIDSBench: A Reproducible Multi-Dataset, Leakage-Aware Benchmark for Intrusion Detection under Distribution Shift and Operational Constraints**

Authors: **Miguel Arcos-Argudo, María Gabriela Guevara, and Rodolfo Bojorque**.

## Motivation

Intrusion-detection models are frequently evaluated under convenient random
train/test partitions. Such settings can produce optimistic conclusions when
duplicates, conflicting observations, overlap between partitions, or
distribution shifts are not explicitly controlled.

OpenIDSBench evaluates whether conclusions about model quality remain stable
when the evaluation moves from IID-oriented conditions toward dataset-specific
official, temporal, source/day, attack-family, and cleaned/decontaminated
protocols.

The benchmark also separates **predictive performance** from **operational
suitability**, including training cost, inference latency, throughput, memory,
and multi-objective Pareto analysis.

## Benchmark scope

### Datasets

OpenIDSBench currently evaluates three public flow-based IDS datasets:

1. **UNSW-NB15**  
   Official source: https://research.unsw.edu.au/projects/unsw-nb15-dataset

2. **CICIDS2017**  
   Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/

3. **CSE-CIC-IDS2018**  
   Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2018.html

Raw datasets are **not redistributed** in this repository. Users must obtain
them from their official sources and comply with the corresponding terms and
citation requirements.

### Models

- Logistic Regression (LR)
- Decision Tree (DT)
- Random Forest (RF)
- XGBoost (XGB)
- Multi-Layer Perceptron (MLP)

### Evaluation stages

- **P1**: most IID-oriented baseline available for each dataset.
- **P2**: dataset-native official, temporal, source/day, or attack-family shift.
- **P3**: cleaned/decontaminated counterpart using the controls supported by the
  corresponding dataset.

P2 and P3 are **not identical interventions across datasets**.

## Predictive evaluation

Primary metric: **Matthews correlation coefficient (MCC)**.

Complementary metrics include precision, recall, F1-score, balanced accuracy,
ROC-AUC, average precision (AP), false-positive rate (FPR/FAR), and
false-negative rate (FNR).

## Operational evaluation

The operational benchmark includes:

- training wall-clock time;
- training peak memory;
- serialized model size;
- single-record inference latency;
- batch throughput;
- inference memory.

The harmonized cross-dataset comparison uses throughput at batch size 1024.

## Multi-objective analysis

The harmonized Pareto analysis jointly:

- maximizes MCC;
- minimizes FNR;
- maximizes throughput at batch size 1024.

A local four-objective analysis additionally minimizes inference peak RSS when
the memory measurement scope is internally comparable.

## Main findings

Across the nine dataset--protocol blocks:

- XGBoost obtained the best **descriptive average MCC rank**, but the Friedman
  test did not establish statistically significant global superiority.
- Model rankings were substantially more stable under P1 than under P2/P3.
- CSE-CIC-IDS2018 showed the strongest performance collapse under
  source/day/attack-family shift.
- Decision Tree remained Pareto-optimal in all **9/9 harmonized blocks**.
- Logistic Regression remained Pareto-optimal in **7/9 harmonized blocks**.

## Repository structure

```text
OpenIDSBench/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── scripts/
├── datasets/
│   ├── UNSW-NB15/
│   ├── CICIDS2017/
│   └── CSE-CIC-IDS2018/
├── results/
│   ├── cross_dataset/
│   ├── final_freeze/
│   └── manuscript/
├── paper/
│   ├── figure_data/
│   ├── figures/
│   ├── latex/
│   └── manuscript/
└── release_metadata/
```

Large datasets, intermediate matrices, prediction arrays, and trained model
binaries are intentionally excluded from the GitHub publication tree.

## Reproducibility and provenance

The experimental project was finalized through a reproducibility freeze.

The frozen benchmark state includes dataset audits, split/protocol metadata,
selected hyperparameters, predictive results, operational results,
predictive-consistency checks, source CSV files for tables and figures,
manuscript-ready LaTeX artifacts, software/environment metadata, and SHA-256
manifests.

The GitHub publication copy additionally contains:

```text
release_metadata/github_release_manifest.csv
release_metadata/github_release_skipped.csv
release_metadata/github_release_summary.txt
```

## Important distinction: repository vs. experimental freeze

This GitHub repository is a **publication-oriented subset** of the complete
experimental workspace. The complete frozen workspace contains large raw,
intermediate, predictive, and model artifacts that are not appropriate for
version control.

## Reproduction workflow

1. Obtain the original dataset from its official source.
2. Run the dataset audit.
3. Construct the P1--P3 protocol splits.
4. Fit preprocessing using training data only.
5. Perform model selection using the frozen validation policy.
6. Run final predictive evaluation.
7. Run the controlled operational benchmark.
8. Verify predictive consistency.
9. Run the cross-dataset consolidation.
10. Run the statistical and Pareto analyses.

## Citation

Until the associated article receives its final bibliographic record, cite the
software as:

> Arcos-Argudo, M.; Guevara, M. G.; Bojorque, R. **OpenIDSBench: A Reproducible
> Multi-Dataset, Leakage-Aware Benchmark for Intrusion Detection under
> Distribution Shift and Operational Constraints.** Version 1.0.0.

## License

The original software code in this repository is released under the
**MIT License**. This license does not supersede the terms of the external
datasets used by the benchmark.

## Status

**Version:** 1.0.0 publication preparation  
**Experimental phase:** closed and frozen  
**Repository release:** preparation for public archival
