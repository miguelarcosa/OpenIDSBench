# OpenIDSBench: A Reproducible Multi-Dataset Benchmark for AI-Based Intrusion Detection under Enterprise Operational Constraints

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
