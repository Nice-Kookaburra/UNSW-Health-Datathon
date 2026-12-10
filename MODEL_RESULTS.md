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
