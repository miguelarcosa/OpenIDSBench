# Key findings for manuscript drafting

## F01
**Claim:** XGB achieved the best mean MCC rank (2.2222) across the nine complete blocks.

**Interpretation:** This is a descriptive ranking result, not evidence of statistically significant global superiority.

**Evidence:** `results/cross_dataset/average_model_ranks.csv`

## F02
**Claim:** The Friedman test was not significant at alpha=0.05 (chi-square=8.4444, p=0.076589).

**Interpretation:** The benchmark does not provide sufficient evidence to claim a global difference among the five models across all nine blocks.

**Evidence:** `results/cross_dataset/friedman_test.csv`

## F03
**Claim:** Nemenyi post-hoc testing found no significant model pair at alpha=0.05.

**Interpretation:** Pairwise superiority claims should therefore be avoided in the global synthesis.

**Evidence:** `results/cross_dataset/nemenyi_posthoc.csv`

## F04
**Claim:** P1 ranking concordance across datasets was high: UNSW-NB15 vs CICIDS2017: tau-b=0.80; UNSW-NB15 vs CSE-CIC-IDS2018: tau-b=0.80; CICIDS2017 vs CSE-CIC-IDS2018: tau-b=1.00.

**Interpretation:** Random/IID evaluation produces relatively stable model ordering across datasets.

**Evidence:** `results/cross_dataset/kendall_cross_dataset.csv`

## F05
**Claim:** P2/P3 cross-dataset rank concordance was weak or negative in most comparisons.

**Interpretation:** Model ordering under distribution shift is not reliably transferable across datasets. P2/P3 semantics remain dataset-specific.

**Evidence:** `results/cross_dataset/kendall_cross_dataset.csv`

## F06
**Claim:** DT was Pareto-optimal in all 9/9 harmonized blocks.

**Interpretation:** DT provides the most consistently non-dominated predictive-operational trade-off.

**Evidence:** `results/cross_dataset/pareto_frequency.csv`

## F07
**Claim:** LR was Pareto-optimal in 7/9 harmonized blocks despite its lower predictive rank.

**Interpretation:** Operational efficiency can preserve Pareto relevance even when predictive ranking is weak.

**Evidence:** `results/cross_dataset/pareto_frequency.csv`

## F08
**Claim:** CSE-CIC-IDS2018 exhibited the largest P1-to-P2/P3 MCC degradation across the model set.

**Interpretation:** The CSE protocol shift is the most severe of the three benchmarked datasets.

**Evidence:** `results/cross_dataset/protocol_shift_mcc_drop.csv`

## F09
**Claim:** All three dataset-level operational benchmarks passed their final predictive consistency checks before the cross-dataset synthesis.

**Interpretation:** Operational measurements are tied to frozen predictive behavior rather than unverified retraining variants.

**Evidence:** `results/final_freeze/dataset_closure_status.csv`
