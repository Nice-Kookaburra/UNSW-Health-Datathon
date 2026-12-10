# Approach A model results

The independently trained Quality model showed the clearest benefit from
target-specific weights. For Overall Rating, the direct model performed
slightly better than a blend of the four subcategory weight vectors. Giving
the temporal models another training quarter reduced error for four targets,
with the largest improvement for Staffing. Overall Rating error was essentially
unchanged.

None of the five targets changed from April to July or from July to October
2026. Carrying forward each facility's previous quarterly rating produced
zero error on the temporal test rows. These results measure how well the
indicators identify existing rating levels and leave downgrade detection open.

## Data and evaluation

- The source file was [final_wide.csv](final_wide.csv), covering 70 facilities.
  The primary F0 experiment used 18 indicators. F1 added the two weight-loss
  indicators.
- Features use the three calendar months before each assumed quarterly snapshot.
  The snapshot months were January, April, July, and October. Publication dates
  still need verification.
- Five independent constrained ordinal models used the same feature definitions
  and splits. Each selected its own regularisation and weight constraints on
  validation expected-star MAE.
- Expected-star MAE measures the absolute error in the probability-weighted Star
  Rating. Single-rating MAE and quadratic weighted kappa use the most probable
  class. AUPRC is reported as average precision. Recall@10 is calculated within
  each quarter and averaged across quarters with at least one poor outcome.
  A poor outcome is a rating of one or two stars.

## Five-target comparison

The original temporal split used 350 training rows through January 2026, 70
validation rows in April 2026, and 140 test rows in July and October 2026,
before excluding missing labels for each target.

| Target | Selected constraints | Target-specific expected MAE | Comparison expected MAE | Quadratic weighted kappa | AUPRC | Recall@10 |
|---|---|---:|---:|---:|---:|---:|
| Overall Rating | C1 | 0.202 | 0.205 | 0.000 | — | — |
| Compliance | C0 | 0.145 | 0.160 | 0.000 | — | — |
| Quality | C2 | 0.806 | 0.830 | 0.220 | 0.530 | 31.6% |
| Resident Experience | C0 | 0.462 | 0.475 | 0.097 | 0.012 | 0.0% |
| Staffing | C0 | 0.774 | 0.774 | 0.000 | 0.426 | 12.5% |

The Overall Rating comparison used an equal blend of the four subcategory
weight vectors. The subcategory comparisons reused the learned Overall
Rating weights. Each comparison fit its scale and thresholds to the receiving
target while holding the indicator weights fixed.

For Quality, independent weights increased AUPRC from 0.496 to 0.530 and
Recall@10 from 26.3% to 31.6%. That amounts to one additional low-rated
facility per quarter in the top ten. Clinical ablation increased Quality
expected MAE from 0.806 to 0.854 and reduced AUPRC to 0.397. The F1 model reduced
Quality expected MAE to 0.790, while its AUPRC fell to 0.511.

Overall Rating had no one- or two-star observations anywhere in the source
data. The selected model predicted four stars for all 138 labelled test rows,
including the 18 three-star rows. Its single-rating MAE was 0.130, matching
both equal-weight baselines. Its expected MAE of 0.202 was slightly lower than
the baselines' 0.209. The exploratory cutoff of three stars or fewer gave
AUPRC of 0.237 at a prevalence of 0.130 and Recall@10 of 27.8%.

The direct Overall Rating weights are the primary candidate for the existing
RBSM. The strongest case for a separate supplementary score is Quality.

[Full comparison](results/F0_temporal_mean/target_weight_comparison.csv) ·
[Weight matrix](results/F0_temporal_mean/target_weight_matrix_pct.csv) ·
[Weight heatmap](results/F0_temporal_mean/target_weight_heatmap.png) ·
[Clinical ablation](results/F0_temporal_mean_without_clinical/summary.csv) ·
[All 20 indicators](results/F1_temporal_mean/summary.csv)

## Weight stability

The stability analysis held each target's selected constraints and
regularisation fixed and refit on four expanding training windows ending
from April 2025 through January 2026.

| Target | Median Spearman rank correlation | Minimum |
|---|---:|---:|
| Overall Rating | 0.802 | 0.656 |
| Compliance | 0.604 | 0.374 |
| Quality | 0.855 | 0.733 |
| Resident Experience | 0.920 | 0.841 |
| Staffing | 0.929 | 0.816 |

In the Overall Rating model, Falls and Pressure Injury hit the 25% indicator
cap in every fit. Net Promoter Score varied from 11.1% to 25.0%, and ACQSC Non
compliance varied from 13.1% to 23.1%. The overlapping windows measure how
sensitive the weights are to adding quarters.

[Indicator weight ranges](results/F0_temporal_mean/indicator_weight_stability.csv) ·
[Ranks by target](results/F0_temporal_mean/indicator_rank_stability.csv)

## Approximate 70/15/15 split

Eight available quarterly snapshots made **75/12.5/12.5** the closest
whole-quarter chronological split. It used 420 training rows through April
2026, 70 validation rows in July, and 70 test rows in October. The table
evaluates the original and larger-training models on the same October rows.

| Target | Original expected MAE | Larger training split expected MAE |
|---|---:|---:|
| Overall Rating | 0.205 | 0.206 |
| Compliance | 0.145 | 0.123 |
| Quality | 0.799 | 0.789 |
| Resident Experience | 0.454 | 0.451 |
| Staffing | 0.773 | 0.730 |

The separate facility split used 49 training facilities, 10 validation
facilities, and 11 test facilities. On the eight holdout facilities shared
with the 60/20/20 reference split, Overall Rating expected MAE went from
0.281 to 0.262. This tests generalisation to unseen facilities across the
same reporting dates.

[Matched split comparison](results/split_70_15_15/split_comparison.csv)

## Overfitting check

| Target | Training expected MAE | Validation expected MAE | Test expected MAE |
|---|---:|---:|---:|
| Overall Rating | 0.216 | 0.200 | 0.206 |
| Compliance | 0.213 | 0.121 | 0.122 |
| Quality | 0.714 | 0.804 | 0.789 |
| Resident Experience | 0.474 | 0.465 | 0.451 |
| Staffing | 0.436 | 0.733 | 0.730 |

These results use the larger temporal split. Overall Rating shows no clear
train-to-test deterioration, but its predictions remain concentrated at four
stars. Quality's holdout gap is consistent with some overfitting. Staffing's
larger gap coincided with a shift in ratings: one- or two-star outcomes rose
from 12% of training rows to 40% of test rows, while the model continued to
predict three stars. A rolling evaluation over earlier quarters with actual
rating changes, using the previous rating as a baseline, would test whether
the indicators improve downgrade detection.

## Binary logistic regression

The logistic models classified 1–2 stars as low and 3–5 stars as high, using
the same 18 indicators and labelled split rows as the ordinal comparison.
Validation AUPRC selected regularisation and class weighting, with Brier
score as a tiebreaker. The ordinal comparator used its combined probability
of one and two stars. Both models used facility ID to break ties for Recall@10.

| Temporal split | Target | Low-star test rows | Logistic AUPRC | Ordinal AUPRC | Logistic Recall@10 | Ordinal Recall@10 |
|---|---|---:|---:|---:|---:|---:|
| Original | Quality | 38 | 0.509 | 0.530 | 31.6% | 31.6% |
| Original | Resident Experience | 2 | 0.049 | 0.012 | 0.0% | 0.0% |
| Original | Staffing | 56 | 0.448 | 0.426 | 14.3% | 12.5% |
| Larger training split | Quality | 19 | 0.548 | 0.583 | 36.8% | 36.8% |
| Larger training split | Resident Experience | 1 | 0.091 | 0.016 | 0.0% | 0.0% |
| Larger training split | Staffing | 28 | 0.465 | 0.405 | 14.3% | 10.7% |

Overall Rating and Compliance contained zero low-star examples in both
training splits, so three of the five targets supported a binary fit. Quality
had higher ordinal AUPRC and equal top-ten recall on both splits. Logistic
regression improved Staffing's ranking on both splits, but did not flag any
Staffing rows at a 0.5 probability threshold. Resident Experience had only
one or two low-star test rows per split, and neither model placed any of
them in the top ten.

```bash
python -m evaluation.binary_logistic --run-dir results/F0_temporal_mean
python -m evaluation.binary_logistic --run-dir results/split_70_15_15/F0_temporal_mean
```

[Original split metrics](results/F0_temporal_mean/binary_logistic/test_metrics.csv) ·
[Larger training split metrics](results/split_70_15_15/F0_temporal_mean/binary_logistic/test_metrics.csv)

## Binary XGBoost

XGBoost used the same 18 indicators, binary labels, and temporal splits as
logistic regression. Validation AUPRC selected tree depth, number of trees,
and low-star class weighting, with Brier score as a tiebreaker. Overall Rating
and Compliance again had only one binary class in training.

| Temporal split | Target | Ordinal AUPRC | Logistic AUPRC | XGBoost AUPRC | Ordinal / logistic / XGBoost Recall@10 |
|---|---|---:|---:|---:|---:|
| Original | Quality | 0.530 | 0.509 | 0.435 | 31.6% / 31.6% / 26.3% |
| Original | Resident Experience | 0.012 | 0.049 | 0.026 | 0.0% / 0.0% / 0.0% |
| Original | Staffing | 0.426 | 0.448 | 0.481 | 12.5% / 14.3% / 21.4% |
| Larger training split | Quality | 0.583 | 0.548 | 0.644 | 36.8% / 36.8% / 31.6% |
| Larger training split | Resident Experience | 0.016 | 0.091 | 0.024 | 0.0% / 0.0% / 0.0% |
| Larger training split | Staffing | 0.405 | 0.465 | 0.561 | 10.7% / 14.3% / 25.0% |

XGBoost had the highest Staffing AUPRC and Recall@10 on both splits. On the
larger split it placed seven of 28 low-star Staffing cases in the top ten,
compared with four for logistic and three for ordinal regression. At the
default 0.5 cutoff it flagged three cases, of which two were low-star cases.
For Quality, XGBoost's AUPRC varied by split and its Recall@10 was lower on
both. These tests held ratings constant across quarters and leave downgrade
detection open.

```bash
python -m pip install -r requirements.txt
python -m evaluation.binary_xgboost --run-dir results/F0_temporal_mean
python -m evaluation.binary_xgboost --run-dir results/split_70_15_15/F0_temporal_mean
```

[Original split comparison](results/F0_temporal_mean/binary_xgboost/model_comparison.csv) ·
[Larger training split comparison](results/split_70_15_15/F0_temporal_mean/binary_xgboost/model_comparison.csv)

## Class imbalance interventions

The ordinal, logistic, and XGBoost models were evaluated with the five variants
below on both saved temporal splits. The experimental cost counted a missed
low-star case as three false alerts. Class weighting balanced the total weight
of low and high cases in the training loss. Cost-sensitive training instead gave
low-star cases three times the weight of high-star cases. Both are ways of
weighting the training loss, with weights derived from different inputs. The
combined variant multiplied the two training weights and tuned the decision
threshold. Adjusted thresholds minimised the experimental cost on validation
data. The other variants used 0.5.

Logistic and XGBoost hyperparameters were selected without class weighting and
held fixed across variants to isolate the interventions. The ordinal model
retained its previously selected constraints and regularisation. The binary
baselines can therefore differ from the earlier comparison, which allowed class
weighting during hyperparameter selection.

### Staffing XGBoost on the larger training split

There were 28 low-star cases in 70 test rows. Cost per 100 is
`100 × (3 × false negatives + false positives) / test rows`.

| Variant | Threshold | Low-star cases caught | False alerts | Cost per 100 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.50 | 2 | 1 | 112.9 | 25.0% |
| Class-weighted loss | 0.50 | 5 | 3 | 102.9 | 21.4% |
| Cost-sensitive loss | 0.50 | 4 | 1 | 104.3 | 17.9% |
| Threshold adjustment | 0.05 | 17 | 20 | 75.7 | 25.0% |
| Combined | 0.05 | 23 | 32 | 67.1 | 21.4% |

The combined Staffing XGBoost variant reduced the assumed cost compared with
threshold adjustment alone on the larger split, while sending 55 of 70 cases
for review. On the original split the same ordering reversed: threshold
adjustment cost 60.0 per 100 by flagging every row, and the combined variant
cost 65.0 while flagging 107 of 140 rows. At a review budget of ten, the
unweighted Staffing XGBoost model kept the higher Recall@10 on the larger split.

For Quality, cost-sensitive ordinal training had the lowest observed cost on
the original split at 41.4 per 100. On the larger split, XGBoost threshold
adjustment had the lowest observed cost at 37.1, compared with 47.1 for combined
XGBoost. It caught 13 of 19 low-star cases and produced eight false alerts.
Threshold adjustment preserves the ranking and therefore leaves AUPRC and
Recall@10 unchanged.

No variant caught a low-star Resident Experience case at its chosen threshold.
Overall Rating and Compliance still had no low-star training cases. These
results use an assumed 3:1 cost and describe alerts for existing low ratings.
They do not establish a deployment threshold or test downgrade detection.

```bash
python -m evaluation.class_imbalance --run-dir results/F0_temporal_mean
python -m evaluation.class_imbalance --run-dir results/split_70_15_15/F0_temporal_mean
```

[Original split metrics](results/F0_temporal_mean/class_imbalance/test_metrics.csv) ·
[Larger training split metrics](results/split_70_15_15/F0_temporal_mean/class_imbalance/test_metrics.csv)
