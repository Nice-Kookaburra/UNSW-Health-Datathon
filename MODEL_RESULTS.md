# Approach A model results

The [competition weighting evaluation](#competition-weighting-evaluation) uses
April 2026 as the holdout and reports the fixed weights and resulting risk
scores. Earlier experiments in this report include results based on ratings
carried forward from April.

The independently trained Quality model showed the clearest benefit from
target-specific weights. For Overall Rating, the direct model performed
slightly better than a blend of the four subcategory weight vectors. Giving
the temporal models another training quarter reduced error for four targets,
with the largest improvement for Staffing. Overall Rating error was essentially
unchanged.

The team reported that the datathon judges said April 2026 ratings were
carried forward for the rest of the year. In `final_wide.csv`, every populated
label for all five targets from May through October matches the facility's
April label. November has no labels for these targets. The July and October
evaluations therefore measure how well the indicators identify April rating
levels. Carrying forward April's ratings gives zero error on those rows.
Use verified rating snapshots through April for any evaluation of changes,
with the previous observed rating as the baseline.

## Data and evaluation

- The source file was [final_wide.csv](data/final_wide.csv), covering 70 facilities.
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

![Expected-star error by target and feature set](experiment_figures/five_target_comparison.png)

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

![Weight rank stability and target weight matrix](experiment_figures/weight_stability.png)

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

![Matched test errors for the original and larger training splits](experiment_figures/split_comparison.png)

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

![Training, validation and test error](experiment_figures/overfitting.png)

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

![Binary logistic average precision](experiment_figures/binary_logistic_auprc.png)

![Binary logistic top-ten recall](experiment_figures/binary_logistic_recall_at_k.png)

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

![Binary XGBoost average precision](experiment_figures/binary_xgboost_auprc.png)

![Binary XGBoost top-ten recall](experiment_figures/binary_xgboost_recall_at_k.png)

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
both. The held-out labels in these tests were carried forward from April.

```bash
python -m pip install -r requirements.txt
python -m evaluation.binary_xgboost --run-dir results/F0_temporal_mean
python -m evaluation.binary_xgboost --run-dir results/split_70_15_15/F0_temporal_mean
```

[Original split comparison](results/F0_temporal_mean/binary_xgboost/model_comparison.csv) ·
[Larger training split comparison](results/split_70_15_15/F0_temporal_mean/binary_xgboost/model_comparison.csv)

## Class imbalance interventions

![18-indicator class imbalance interventions](experiment_figures/class_imbalance_f0.png)

![20-indicator class imbalance interventions](experiment_figures/class_imbalance_f1.png)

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

## Four ordered Star Rating bands

![Balanced accuracy for four rating bands](experiment_figures/star_bands.png)

The ordinal model was refit on four bands: **1–2**, **3**, **4**, and **5**
stars. The comparison used the original ordinal model with its one-star and
two-star probabilities added together. The feature set, quarterly splits,
imputers, and each target's selected constraints and regularisation were
held fixed. Three losses were evaluated: unweighted, inverse square root
of training band frequency, and inverse training band frequency. The weighted
and unweighted candidates were selected on validation balanced accuracy,
with band MAE breaking ties. Balanced accuracy averages recall across the
bands observed in the evaluation set.

### Class counts on the original training split

| Target | 1–2 stars | 3 stars | 4 stars | 5 stars |
|---|---:|---:|---:|---:|
| Overall Rating | 0 | 44 | 298 | 7 |
| Compliance | 0 | 0 | 53 | 297 |
| Quality | 70 | 165 | 60 | 55 |
| Resident Experience | 7 | 109 | 215 | 18 |
| Staffing | 21 | 270 | 34 | 25 |

Pooling the two lowest ratings improves the low band's sample size for
Quality and Staffing. The band remains entirely absent for Overall Rating
and Compliance. Resident Experience has seven low-band training rows and
two test rows on the original split.

### Held-out balanced accuracy

| Target | Original split, original model | Original split, selected refit | Larger training split, original model | Larger training split, selected refit |
|---|---:|---:|---:|---:|
| Overall Rating | 0.500 | 0.562 | 0.500 | 0.531 |
| Compliance | 0.500 | 0.844 | 0.500 | 0.978 |
| Quality | 0.288 | 0.434 | 0.325 | 0.380 |
| Resident Experience | 0.273 | 0.297 | 0.269 | 0.269 |
| Staffing | 0.250 | 0.237 | 0.250 | 0.323 |

- **Quality.** The validation-selected refit used full inverse-frequency
  weighting on both splits. It correctly assigned **29 of 38** and
  **12 of 19** low-star cases to the low band, compared with **5 of 38**
  and **5 of 19** for the original model. Low-band Recall@10 went from
  31.6% to 28.9% on the original split and stayed at 36.8% on the larger
  split. The moderate weighting variant was a useful sensitivity check.
  It improved balanced accuracy over the original model on both splits
  and increased overall band accuracy from 44.3% to 49.3% and from 47.1%
  to 54.3%, respectively. These are descriptive test results.
- **Overall Rating.** Moderate weighting recovered three of 18 three-star
  cases on the original split, compared with zero for the original fit.
  Overall accuracy fell from 87.0% to 85.5%.
- **Staffing.** Full weighting raised low-band Recall@10 from 12.5% to
  16.1% on the original split and from 10.7% to 21.4% on the larger split.
  Overall band accuracy fell from 42.9% to 22.9% and 25.7%, respectively.
- **Compliance and Resident Experience.** Only one or two observations
  supported the rarest evaluated band in each test split. For Compliance,
  this was the four-star band. For Resident Experience, it was the 1–2-star
  band, and no selected fit assigned a test case correctly to it.

Grouping alone reproduced the original model's band accuracy on these
splits. The larger changes came from weighting. The held-out labels were
carried forward from April.

```bash
python -m evaluation.star_bands --run-dir results/F0_temporal_mean
python -m evaluation.star_bands --run-dir results/split_70_15_15/F0_temporal_mean
```

[Original split metrics](results/F0_temporal_mean/star_bands/metrics.csv) ·
[Original split per-band recall](results/F0_temporal_mean/star_bands/per_band_metrics.csv) ·
[Larger training split metrics](results/split_70_15_15/F0_temporal_mean/star_bands/metrics.csv)

## Three ordered Star Rating bands

![Balanced accuracy for three rating bands](experiment_figures/star_bands_1_3.png)

This experiment pooled **1–3 stars** and kept **4** and **5** as separate
bands. It used the same saved temporal splits, features and model selection
procedure as the four-band experiment. The comparison groups probabilities
from the original ordinal model into the same three bands. Low-band ranking
metrics here use the cutoff of three stars. Balanced accuracy averages recall
over the bands observed in the test set.

### Test balanced accuracy

| Target | Original split, grouped predictions | Original split, selected refit | Larger training split, grouped predictions | Larger training split, selected refit |
|---|---:|---:|---:|---:|
| Overall Rating | 0.500 | 0.563 | 0.500 | 0.531 |
| Compliance | 0.500 | 0.844 | 0.500 | 0.978 |
| Quality | 0.377 | 0.453 | 0.353 | 0.393 |
| Resident Experience | 0.362 | 0.392 | 0.358 | 0.394 |
| Staffing | 0.333 | 0.318 | 0.333 | 0.426 |

For Overall Rating, validation selected inverse square-root frequency weighting
on both splits. The refit correctly assigned **3 of 18** low-band rows in
July and October on the original split and **1 of 9** in October on the larger
training split. The original model assigned zero rows to that band on both
tests. Accuracy fell from **87.0%** to **85.5%** and **84.1%**, respectively.
Low-band Recall@10 fell from **27.8% to 22.2%** and from **22.2% to 11.1%**.
All low-band Overall Rating rows were three-star rows. Both tests used
labels carried forward from April, which had zero five-star Overall Ratings.

The refit improved balanced accuracy for most targets, while raw accuracy
fell for all five on both splits. Compliance's improvement rests on two
four-star test rows in the original split and one in the larger training split.

```bash
python -m evaluation.star_bands --run-dir results/F0_temporal_mean --low-band-max 3
python -m evaluation.star_bands --run-dir results/split_70_15_15/F0_temporal_mean --low-band-max 3
```

[Original split metrics](results/F0_temporal_mean/star_bands_1_3/metrics.csv) ·
[Original split per-band recall](results/F0_temporal_mean/star_bands_1_3/per_band_metrics.csv) ·
[Larger training split metrics](results/split_70_15_15/F0_temporal_mean/star_bands_1_3/metrics.csv) ·
[Larger training split per-band recall](results/split_70_15_15/F0_temporal_mean/star_bands_1_3/per_band_metrics.csv)

## April 2026 downgrade forecast

![April downgrade average precision and top-ten hits](experiment_figures/downgrade_forecast.png)

A downgrade is a drop of at least one star from the previous quarterly
snapshot. The test compares January and April 2026 ratings for each facility.
It uses the previous rating and the existing 18 RBSM indicators averaged
over January to March. Ratings and indicator rows after April are excluded.

July 2025, October 2025 and January 2026 served as rolling validation
quarters. Each fold fit the model and median imputer on earlier rows only.
Mean validation average precision selected logistic regularisation, with
Brier score breaking ties. The two models were then refit on all five
development quarters from January 2025 through January 2026. The date
alignment uses the CSV snapshot months. Actual publication dates remain
unverified.

| Target | April downgrades | Average precision, previous rating only | Average precision, with RBSM | Top-ten downgrades, previous rating only | Top-ten downgrades, with RBSM |
|---|---:|---:|---:|---:|---:|
| Overall Rating | 9 / 69 | 0.333 | 0.278 | 2 | 3 |
| Compliance | 0 / 70 | — | — | — | — |
| Quality | 22 / 70 | 0.390 | 0.405 | 4 | 3 |
| Residents’ Experience | 6 / 69 | 0.193 | 0.261 | 2 | 3 |
| Staffing | 32 / 70 | 0.617 | 0.681 | 8 | 8 |

Carrying forward January's rating predicts zero downgrades. The previous-rating
logistic model provides a ranking baseline. Its scores tie across homes with
the same previous rating. The table breaks ties by facility number. Averaging
over random tie breaks gives expected top-ten counts of 2.92 for Overall
Rating, 2.35 for Quality, 2.37 for Residents’ Experience and 7.78 for
Staffing. The indicators improved average precision on three targets, with
the largest increase for Residents’ Experience based on six test events.
These are results for one held-out quarter. Compliance had zero downgrades
in development and in April, so no classifier was fit for that target.

```bash
python -m evaluation.downgrade_forecast
```

[April metrics](results/april_2026_downgrades/april_metrics.csv) ·
[April predictions](results/april_2026_downgrades/april_predictions.csv) ·
[Rolling validation](results/april_2026_downgrades/validation_metrics.csv) ·
[Transition counts](results/april_2026_downgrades/transition_counts.csv)

## Competition weighting evaluation

![April weighting, unseen facility and weight-loss comparisons](experiment_figures/competition_weights.png)

The proposed submission uses **L2-regularised constrained ordinal regression**
with the original 1–5 Star Ratings and the 18 F0 risk indicators. A separate
fit produces weights for each of the five ratings. Use the direct Overall
Rating weights for Uniting's single risk score. The weights are non-negative,
sum to 100%, and are capped at 25% per indicator (C1).

The score is the weighted mean of the 0–5 indicator ratings multiplied by
20. A higher percentage means higher risk. For the April forecasts, the
indicator inputs were averaged over January to March. Missing indicators
were imputed using training medians and are flagged in the score table.
The current equal-weight approach was evaluated on the same 18 inputs.
Star Ratings did not enter the indicator model. January's rating was
evaluated separately as the carry-forward benchmark.

### Does weighting help across time and facilities?

Rolling validation used July 2025, October 2025 and January 2026, with an
expanding training set and earlier-only median imputation. Mean validation
expected-star MAE selected L2 regularisation. The final fits used the five
available snapshots from January 2025 through January 2026. April 2026 was
held out from selection and fitting. The separate facility test reserved
14 homes before tuning and tested them on April ratings. The two tests share
an April snapshot, and some targets have only 13 labelled held-out homes.
Every populated outcome in the quarterly snapshots used for modelling
matched `data/Star_Rating.csv`. The source file has no June 2025 ratings,
a month that supplies indicator inputs only for the July forecast. The CSV
snapshot dates were used for time alignment. Public release dates for
individual facility ratings remain unverified.

| Target | April labels | April equal weights | April C1 | Unseen homes equal weights | Unseen homes C1 |
|---|---:|---:|---:|---:|---:|
| Overall Rating | 69 | 0.209 | 0.202 | 0.189 | 0.164 |
| Compliance | 70 | 0.162 | 0.161 | 0.167 | 0.149 |
| Quality | 70 | 0.789 | 0.788 | 0.828 | 0.811 |
| Residents’ Experience | 69 | 0.495 | 0.475 | 0.479 | 0.434 |
| Staffing | 70 | 0.774 | 0.776 | 0.804 | 0.806 |

The table reports mean absolute error of the probability-weighted star
prediction. For Overall Rating, C1 and equal weights both predicted four
stars for all 69 April homes, correctly classifying 60. Their exact-star MAE
was 0.130, compared with 0.188 for carrying forward January's rating.
C1's expected-star MAE was 0.202 on those same rows, so the comparison
with carry-forward depends on which prediction is used. The uncapped
Overall Rating model achieved an expected-star MAE of 0.196. C1 is the
proposed concentration limit. The training data contains zero one- or two-star
Overall Ratings, and April contains zero five-star Overall Ratings. April
provides one observed forecast test.

### Which indicators matter, and do they differ by rating?

For Overall Rating, Falls and Pressure Injury each received **25%**, and
Net Promoter Score received **23.2%**. Falls and Pressure Injury reached
the 25% cap in all three rolling fits. Net Promoter Score varied from
**13.0% to 24.7%** across those fits. The stable cap hits show that both
indicators repeatedly ranked highly under C1. The fitted weights are
associations with subsequent ratings.

The target-specific fits have different priorities. Quality put the most
weight on Falls (21.9%), followed by SIRS (15.6%) and Pressure Injury (13.5%).
Residents’ Experience put 25% each on serious complaints, Net Promoter
Score and ACQSC non-compliance. Staffing put the most weight on IAD (23.4%),
followed by Net Promoter Score (20.7%). These are descriptive differences
between fitted scores.

### Do Clinical and weight-loss indicators help?

The Clinical ablation compares the same facilities, snapshots, model
family, cap and selection procedure. It removes the five Clinical inputs
from F0 while retaining the other 13 indicators. The weight-loss comparison
fits both models on the same January rows using the same C1 regularisation
selected for F0. The two weight-loss indicators first have data in
November 2025, so January is the only pre-April snapshot with usable inputs
for both. This sensitivity check has a shorter training history.

| Target | C1 with Clinical | C1 without Clinical | January-only F0 | January-only F1 with weight loss |
|---|---:|---:|---:|---:|
| Overall Rating | 0.202 | 0.205 | 0.174 | 0.175 |
| Compliance | 0.161 | 0.161 | 0.056 | 0.056 |
| Quality | 0.788 | 0.828 | 0.751 | 0.750 |
| Residents’ Experience | 0.475 | 0.484 | 0.447 | 0.475 |
| Staffing | 0.776 | 0.770 | 0.865 | 0.844 |

Clinical indicators made their clearest contribution for Quality. Its
average precision for identifying one- and two-star ratings rose from
0.443 to 0.553 when Clinical indicators were included. Weight loss had
mixed results and remains a sensitivity check. The separate
[downgrade forecast](#april-2026-downgrade-forecast) supports the early-warning
discussion using actual January-to-April rating changes.

```bash
python -m evaluation.competition_weights
```

[Fixed weights by rating](results/competition_weights/fixed_weights_pct.csv) ·
[Overall RBSM scores](results/competition_weights/overall_risk_scores.csv) ·
[April comparisons](results/competition_weights/april_metrics.csv) ·
[Predictions](results/competition_weights/april_scores_and_predictions.csv) ·
[Rolling validation](results/competition_weights/rolling_validation.csv) ·
[Rolling weights](results/competition_weights/rolling_weights.csv) ·
[Fitted models and imputers](results/competition_weights/fixed_ordinal_models.joblib)

### Capped and uncapped Overall Rating weights

![Top Overall Rating weights by feature set and cap](backtest_figures/top_indicator_weights.png)

These are the weights from the April temporal evaluation. C0 allows
one indicator to receive up to 100%. C1 caps each indicator at 25%.
The fitted weights sum to 100% before rounding. A dash marks a weight-loss
indicator outside the 18-indicator feature set.
[Full-precision weights for all five targets](backtest_figures/competition_weights_by_target.csv)

| Indicator | F0 C0 uncapped | F0 C1 capped | F1 C0 uncapped | F1 C1 capped |
|---|---:|---:|---:|---:|
| ACQSC Non compliance | 0.00% | 3.72% | 0.34% | 2.86% |
| Absenteeism | 0.00% | 0.00% | 0.00% | 0.00% |
| Annualised Turnover less than 6 months tenure | 0.00% | 0.00% | 0.00% | 0.00% |
| Annualised Turnover overall | 0.00% | 0.00% | 0.00% | 0.00% |
| Care Minutes | 0.00% | 0.00% | 0.00% | 0.00% |
| Complaints - Severity 1 | 0.00% | 0.76% | 0.00% | 0.00% |
| Contribution Margin FYTD | 0.00% | 0.00% | 0.00% | 0.00% |
| Falls | 34.70% | 25.00% | 28.55% | 25.00% |
| IAD | 0.00% | 0.00% | 0.00% | 0.00% |
| Injury Rate as % Workforce | 0.00% | 0.00% | 0.00% | 0.00% |
| Medication Incident | 0.00% | 0.00% | 0.00% | 0.00% |
| Net Promoter Score | 26.66% | 23.18% | 22.43% | 22.05% |
| Occupancy | 0.00% | 2.78% | 0.01% | 2.08% |
| Pressure Injury | 35.77% | 25.00% | 30.57% | 25.00% |
| Quality of Consumer Experience | 2.87% | 11.04% | 9.89% | 10.35% |
| Quality of Life | 0.00% | 7.51% | 6.00% | 6.88% |
| RN Minutes | 0.00% | 0.00% | 0.00% | 0.00% |
| SIRS | 0.00% | 1.00% | 0.00% | 0.39% |
| Unplanned Weight Loss - Consecutive | — | — | 2.21% | 4.59% |
| Unplanned Weight Loss - Significant | — | — | 0.00% | 0.80% |

## 20-indicator rerun

F1 adds Consecutive and Significant Unplanned Weight Loss. Both first appear
in November 2025. January 2026 is the first quarterly snapshot with both
inputs available in the lookback and the only one before April. The
full-history fits retain earlier rows and use training-only imputation
(median by default). The Clinical ablations remove all seven Clinical
indicators, including both weight-loss inputs.

### Observed April 2026 holdout

| Target | F0 capped weights | F1 equal weights | F1 capped weights | F1 capped weights, unseen homes |
|---|---:|---:|---:|---:|
| Overall Rating | 0.202 | 0.209 | 0.204 | 0.167 |
| Compliance | 0.161 | 0.171 | 0.159 | 0.149 |
| Quality | 0.788 | 0.788 | 0.786 | 0.809 |
| Residents’ Experience | 0.475 | 0.495 | 0.495 | 0.489 |
| Staffing | 0.776 | 0.774 | 0.773 | 0.810 |

Values are expected-star MAE. For F1 Overall Rating, C0 reached 0.202.
The capped model’s single-rating MAE was 0.130. The full-feature April
ordinal fits used fixed L2 of 0.01 because each earlier validation fold
lacked weight-loss observations in training. Variants with sufficient
coverage, including the Clinical ablation, still used rolling selection.
The F1 downgrade logistic models with RBSM indicators used fixed C of 1
for the same reason. The April comparisons cover one observed outcome wave.

[Fixed weights](results/f1/competition_weights/fixed_weights_pct.csv) ·
[Overall scores](results/f1/competition_weights/overall_risk_scores.csv) ·
[April metrics](results/f1/competition_weights/april_metrics.csv) ·
[April downgrade metrics](results/f1/april_2026_downgrades/april_metrics.csv) ·
[Fitted models and imputers](results/f1/competition_weights/fixed_ordinal_models.joblib)

### Experiment outputs

![Alternative feature aggregations across saved runs](experiment_figures/aggregation.png)

| Experiments | Outputs |
|---|---|
| E1–E6, A1–A5 and R1–R4 on the observed April holdout | [Metrics](results/f1/model_experiments/metrics.csv) · [Weights](results/f1/model_experiments/weights.csv) · [Outcome definitions](results/f1/model_experiments/outcome_definitions.csv) |
| E1–E6, A1–A5 and R1–R4 including copied labels | [October metrics](results/f1/model_experiments_inclusion/metrics.csv) · [Observed-training arm](results/f1/model_experiments_matched_observed/metrics.csv) · [Copied-training arm](results/f1/model_experiments_matched_copied/metrics.csv) |
| Five-target weighting and Clinical ablation | [Temporal metrics](results/f1/F1_temporal_mean/summary.csv) · [Target-weight comparisons](results/f1/F1_temporal_mean/target_weight_comparison.csv) · [Clinical ablation](results/f1/F1_temporal_mean_without_clinical/summary.csv) |
| Facility split and aggregation variants | [Facility](results/f1/F1_facility_mean/summary.csv) · [Latest](results/f1/F1_temporal_latest/summary.csv) · [Maximum](results/f1/F1_temporal_max/summary.csv) · [Recency-weighted](results/f1/F1_temporal_recency/summary.csv) |
| Approximate 70/15/15 splits, overfitting and expanding weight stability | [Matched split metrics](results/f1/split_diagnostics/matched_splits.csv) · [Overfitting metrics](results/f1/split_diagnostics/overfitting.csv) · [Stability windows](results/f1/split_diagnostics/stability_windows.csv) |
| Binary logistic regression and XGBoost | [Logistic, original](results/f1/F1_temporal_mean/binary_logistic/test_metrics.csv) · [Logistic, larger](results/f1/split_70_15_15/F1_temporal_mean/binary_logistic/test_metrics.csv) · [XGBoost, original](results/f1/F1_temporal_mean/binary_xgboost/model_comparison.csv) · [XGBoost, larger](results/f1/split_70_15_15/F1_temporal_mean/binary_xgboost/model_comparison.csv) |
| Class imbalance interventions | [Original](results/f1/F1_temporal_mean/class_imbalance/test_metrics.csv) · [Larger](results/f1/split_70_15_15/F1_temporal_mean/class_imbalance/test_metrics.csv) |
| Four- and three-band ordinal refits | [Four bands, original](results/f1/F1_temporal_mean/star_bands/metrics.csv) · [Four bands, larger](results/f1/split_70_15_15/F1_temporal_mean/star_bands/metrics.csv) · [Three bands, original](results/f1/F1_temporal_mean/star_bands_1_3/metrics.csv) · [Three bands, larger](results/f1/split_70_15_15/F1_temporal_mean/star_bands_1_3/metrics.csv) |

Three of the original four stability windows end before January and have no
training observations for either weight-loss indicator. The single eligible
window cannot give a pairwise stability estimate. The April month −3-only
variant also has no observed weight-loss values in training because the
January snapshot’s third lag is October 2025. The October suite has enough
history to fit this lag. Overall Rating and Compliance have one binary
class in the historical forecast training splits. July and October test
labels in those splits repeat April, which limits the conclusions to
predicting rating levels.

### Reproduce the F1 runs

```powershell
python -m evaluation.model_experiments --features F1
python -m evaluation.model_experiments --features F1 --include-copied-ratings
python -m evaluation.model_experiments --features F1 --matched-training observed
python -m evaluation.model_experiments --features F1 --matched-training copied
python -m evaluation.competition_weights --features F1
python -m evaluation.downgrade_forecast --features F1

python main.py --features F1 --target all --output-dir results/f1
python main.py --features F1 --target all --output-dir results/f1 --split facility
python main.py --features F1 --target all --output-dir results/f1 --without-clinical
foreach ($aggregation in @('latest', 'max', 'recency')) {
    python main.py --features F1 --target all --output-dir results/f1 --aggregation $aggregation
}
python main.py --features F1 --target all --output-dir results/f1/split_70_15_15 --validation-start 2026-07-01 --test-start 2026-10-01
python main.py --features F1 --target all --output-dir results/f1/split_70_15_15 --split facility --facility-train-fraction 0.70
foreach ($run in @('results/f1/F1_temporal_mean', 'results/f1/split_70_15_15/F1_temporal_mean')) {
    python -m evaluation.binary_logistic --run-dir $run
    python -m evaluation.binary_xgboost --run-dir $run
    python -m evaluation.class_imbalance --run-dir $run
    python -m evaluation.star_bands --run-dir $run
    python -m evaluation.star_bands --run-dir $run --low-band-max 3
}
python -m evaluation.split_diagnostics
```

## Rolling Overall Rating backtest

This backtest asks whether the Overall Rating score brings homes rated
three stars or fewer into the ten-review list. It forecasts July 2025,
October 2025, January 2026 and April 2026. Each fit uses earlier labelled
quarters, a training-only median imputer and indicator values from the
three months before the forecast. Both ordinal weighting methods use fixed
L2 regularisation of 0.01 on every fold. The backtest excludes all months
after April 2026. Earlier quarters were used in model development, so the
rolling results describe historical performance as well as the April
holdout.

The comparison uses the same homes with a rating in the forecast and
previous quarters. The CSV reports both the operational RBSM score and
the probability of three stars or fewer, along with carry-forward and
training-mode baselines. It gives the expected number of hits under
random tie-breaking alongside the actual count when ties use facility ID.
The F1 model can be fitted only for April because earlier training sets do
not contain observed values for both weight-loss indicators.

| Forecast | Homes rated 3 or fewer | Previous rating | F0 equal-weight risk score | F0 learned risk score | F1 equal-weight risk score | F1 learned risk score |
|---|---:|---:|---:|---:|---:|---:|
| July 2025 | 8 | 4 | 1 | 2 | — | — |
| October 2025 | 4 | 3 | 0 | 1 | — | — |
| January 2026 | 6 | 2 | 2 | 2 | — | — |
| April 2026 | 9 | 2 | 3 | 4 | 2 | 4 |

The table counts cases in the top ten per snapshot, with ties broken by
facility ID. F0 learned weights found 9 of 27 cases across the four
snapshots, compared with 6 for equal weights and 11 for the previous
rating. Random tie-breaking for the previous rating gives 11.71 expected
hits across the four. In April, F1 learned weights increased average
precision from 0.224 to 0.386 versus equal weights when ranking by the
RBSM score. Both F1 models still predicted four stars for all 69 homes.

```powershell
python -m evaluation.overall_backtest
```

[Quarterly metrics](results/overall_backtest/quarterly_metrics.csv) ·
[Predictions and risk scores](results/overall_backtest/predictions.csv)

### Backtest figures

![Four-quarter backtest summary](backtest_figures/backtest_summary.png)

The figures extend the observed-quarter comparison to equal-domain weights,
the C0–C3 constraints, a 30% cap (C4), and a review list that uses the C4
score to break ties on the previous rating. The four-quarter figures use
F0 throughout. Whole-star MAE and Quality quadratic weighted kappa use
pooled out-of-time predictions. Quality kappa uses Quality’s own paired
cohort. The previous-rating baseline’s MAE is for Overall. The hybrid is
a review ranking and has no separate star predictions.

The hybrid caught 13 of 27 cases, compared with 11 for previous rating
alone and 9 for C0, C1 or C4 alone. All seven indicator weighting methods
had Overall whole-star MAE of 0.112. The chart values come from this
rerun of the repository backtest.

[Three-panel backtest summary](backtest_figures/backtest_summary.png) ·
[Top-ten hits by quarter](backtest_figures/quarterly_top10_hits.png) ·
[Highest-weighted Overall indicators](backtest_figures/top_indicator_weights.png) ·
[Summary data](backtest_figures/backtest_summary.csv)

```powershell
python -m evaluation.backtest_figures
```

### Regenerate the experiment charts

After running the experiments linked above, regenerate the figures from the saved outputs.

```bash
python -m evaluation.results_figures
```
