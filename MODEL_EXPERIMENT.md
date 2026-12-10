# Datathon model experiments

The [20-indicator rerun](MODEL_RESULTS.md#20-indicator-rerun) repeats these
experiments on the April holdout. January 2026 was the only earlier snapshot
with usable weight-loss inputs. For fits that could not use an earlier
20-indicator validation fold, the rerun fixed L2 at 0.01. Overall Rating
expected-star MAE was 0.209 for equal indicator weights, 0.202 for C0 and
0.204 for C1. The three oldest E3 windows and the month −3-only R1 comparison
lacked weight-loss observations in training, so their 20-indicator estimates
are unavailable. [April F1 metrics](results/f1/model_experiments/metrics.csv)

The experiments support keeping **the 18 indicator means and the
indicator-only C0 ordinal model as the reference Overall Rating score**.
C0 reduced April expected-star MAE from 0.209 to 0.196 versus equal
indicator weights and beat that baseline on this metric in all five facility
splits. Whole-star MAE was unchanged. The exact allocation of weights
varied considerably across training periods and groups of homes, so the
evidence for individual percentages is weaker than the evidence for the
overall score. This report records the comparisons before model freeze.

## Evaluation setup

- Source data came from `data/final_wide.csv`. April 2026 was the observed
  holdout. The run excluded every later row before building features.
- The reference model uses the 18 F0 inputs, a three-month mean for each
  indicator with at least two observed months, and training-median
  imputation. It uses the original ordered 1–5 labels. C0 learns non-negative
  weights that sum to 100%. C1 adds a 25% per-indicator cap.
- For each model and target, rolling validation over July 2025, October 2025
  and January 2026 selected L2 regularisation by mean expected-star MAE.
  Each fold fit its imputer and model on earlier quarters. The main models
  refit on January 2025 through January 2026. E3 reuses the reference L2
  strength across its training windows. E4 shares the strength selected on
  the 56 development homes within each seed, then fits weights separately on
  the two groups of 28. R4 selects regularisation using only the development
  homes for each seed and variant.
- MAE and quadratic weighted kappa (QWK) use the most probable whole-star
  prediction. Expected MAE uses the probability-weighted star prediction.
  AUPRC is average precision. The primary event is a rating below three
  stars. Recall@10 measures how many of those events are among the ten
  highest-risk homes. Ties are ordered by lower expected stars, then facility
  ID. A dash indicates an undefined or unreported metric. AUPRC is undefined
  when the sample has only one event class. Recall is undefined when it has
  zero events.
- Snapshot dates in the CSV align labels and features. Facility-specific
  public release dates remain unverified. The time and facility tests reuse
  a single April outcome wave. Facility seeds change which homes are held
  out, so their ranges describe sensitivity to the split.

## Main experiments

![April weighting comparisons and target-specific indicator weights](experiment_figures/april_weighting.png)

![April stability across time windows and facility groups](experiment_figures/april_stability.png)

### E1, E2 and E6 · Weighting comparisons

Each metric cell reports **MAE / QWK / AUPRC / Recall@10**. Expected-star
MAE is discussed separately because it can change even when the predicted
whole star stays the same.

| Rating | E1 equal indicator | E2 C0 learned | E2 C1 capped | E6 equal domain, equal within | E6 equal domain, learned within |
|---|---|---|---|---|---|
| Overall | .130 / .000 / — / — | .130 / .000 / — / — | .130 / .000 / — / — | .130 / .000 / — / — | .130 / .000 / — / — |
| Compliance | .014 / .000 / — / — | .014 / .000 / — / — | .014 / .000 / — / — | .014 / .000 / — / — | .014 / .000 / — / — |
| Quality | .829 / .036 / .536 / .316 | .800 / .040 / .553 / .368 | .800 / .040 / .553 / .368 | .800 / .040 / .569 / .263 | .800 / .000 / .478 / .263 |
| Residents’ Experience | .377 / .000 / .014 / .000 | .362 / .046 / .015 / .000 | .362 / .052 / .018 / .000 | .377 / .000 / .014 / .000 | .377 / .000 / .016 / .000 |
| Staffing | .657 / .000 / .370 / .107 | .657 / .000 / .418 / .107 | .657 / .000 / .418 / .107 | .657 / .000 / .400 / .179 | .657 / .000 / .400 / .179 |

C0 improved Quality and Residents’ Experience whole-star MAE. The
Residents’ Experience threshold metrics come from just one one- or two-star
home. For Overall, the expected-star MAE was .209 with equal indicators,
.196 with C0 and .202 with C1. Both E6 alternatives allocate exactly 20% to
each domain. Equal weighting within each domain improved Quality AUPRC and
Staffing Recall@10 over E1. Learning within the equal domain totals lowered
Quality AUPRC to .478. Equal domain totals produced mixed benefits.

### E3 and E4 · Stability over time and across homes

E3 refit on four consecutive two-quarter windows from January–April 2025
through October 2025–January 2026. All four fits predicted the same April
holdout. E4 fit two disjoint groups of 28 homes per seed. Both groups
predicted the same 14 unseen homes for that seed. Weight stability is the
median Spearman correlation of indicator ranks and median number of shared
indicators in the top five. E3 uses the six pairwise comparisons among time
windows. E4 uses one comparison per seed.

| Rating | E3 rank correlation / top-five overlap | E3 MAE range | E3 QWK range | E4 rank correlation / top-five overlap | E4 MAE range | E4 QWK range |
|---|---|---|---|---|---|---|
| Overall | .402 / 3 | .130–.130 | .000–.000 | .178 / 3 | .071–.214 | −.105–.000 |
| Compliance | .412 / 2.5 | .014–.014 | .000–.000 | .177 / 1 | .000–.000 | — |
| Quality | .657 / 3.5 | .800–.829 | .040–.112 | .389 / 2 | .571–1.357 | −.018–.339 |
| Residents’ Experience | .513 / 3 | .362–.377 | .000–.102 | .085 / 2 | .000–.538 | −.054–.176 |
| Staffing | .645 / 2.5 | .657–.657 | .000–.000 | .288 / 3 | .571–.786 | .000–.000 |

For Overall Rating, similar whole-star errors concealed changes in which
indicators received weight. The rank correlations ranged from .273 to .807
across time windows and from −.048 to .603 across facility pairs. Quality
had the most consistent ranking in both checks.

### E5 · One fit per rating type

Every experiment covers Overall, Compliance, Quality, Residents’ Experience
and Staffing. Each variant fits a separate ordinal model for each rating
type, with its own indicator weights, scale and rating thresholds. Each
fit uses the original whole-star values observed for its target without
grouping them into bands.

The class counts below describe the main time split. Each cell lists
counts in order from one to five stars. A model can assign probability
only to star levels present in its training data.

| Rating type | Training counts, 1 to 5 stars | April counts, 1 to 5 stars |
|---|---|---|
| Overall | 0 / 0 / 44 / 298 / 7 | 0 / 0 / 9 / 60 / 0 |
| Compliance | 0 / 0 / 0 / 53 / 297 | 0 / 0 / 0 / 1 / 69 |
| Quality | 16 / 54 / 165 / 60 / 55 | 7 / 12 / 31 / 10 / 10 |
| Residents’ Experience | 0 / 7 / 109 / 215 / 18 | 0 / 1 / 20 / 44 / 4 |
| Staffing | 1 / 20 / 270 / 34 / 25 | 1 / 27 / 30 / 7 / 5 |

The E2 C0 column reports all four metrics for these five independent fits.
Their leading weights differed substantially:

| Rating | Largest C0 weights |
|---|---|
| Overall | Pressure Injury 35.8%, Falls 34.7%, Net Promoter Score 26.7% |
| Compliance | Pressure Injury 17.6%, Falls 10.4%, Care Minutes 10.4% |
| Quality | Falls 21.9%, SIRS 15.6%, Pressure Injury 13.5% |
| Residents’ Experience | Net Promoter Score 76.4%, ACQSC non-compliance 23.6% |
| Staffing | IAD 23.4%, Net Promoter Score 20.7%, Quality of Life 20.0% |

Pairwise rank correlations ranged from −.141 to .619 across targets. The
Residents’ Experience concentration warrants particular caution given
its .085 median rank correlation across the facility refits.

## Ablations

![April domain, previous rating and trend ablations](experiment_figures/april_ablations.png)

### A1–A3 · Clinical and other domains

Cells show the change from the full C0 fit in **MAE / QWK / AUPRC /
Recall@10**. Negative MAE changes and positive changes in the other
metrics indicate improvement. Values are rounded to three decimals.

| Variant | Overall | Compliance | Quality | Residents’ Experience | Staffing |
|---|---|---|---|---|---|
| A1 Without Clinical | 0 / 0 / — / — | 0 / 0 / — / — | 0 / −.040 / −.110 / −.158 | 0 / 0 / 0 / 0 | 0 / 0 / +.008 / +.036 |
| A2 Clinical only | 0 / 0 / — / — | 0 / 0 / — / — | −.029 / +.168 / +.008 / −.105 | +.014 / −.046 / −.001 / 0 | 0 / 0 / −.053 / −.036 |
| A3 Without Customer | 0 / 0 / — / — | 0 / 0 / — / — | 0 / 0 / −.059 / −.158 | +.014 / −.046 / +.025 / 0 | 0 / 0 / −.053 / −.036 |
| A3 Without Operational | 0 / 0 / — / — | 0 / 0 / — / — | 0 / 0 / +.029 / +.053 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| A3 Without People | 0 / 0 / — / — | 0 / 0 / — / — | +.029 / +.125 / +.020 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| A3 Without Quality | 0 / 0 / — / — | 0 / 0 / — / — | 0 / 0 / −.008 / 0 | +.014 / −.049 / 0 / 0 | 0 / 0 / 0 / 0 |

Clinical indicators contributed most clearly to Quality. Removing them
reduced Quality AUPRC from .553 to .443 and Recall@10 from .368 to .211.
The Clinical-only model improved Quality QWK to .208, while the full
model captured more low-rated homes in its top ten. Among the other
domains, removing Customer had the strongest adverse effect on the
Quality and Staffing rankings together. Some exclusions improved one
metric and worsened another.

### A4 · Previous-quarter Star Rating

Both fits use the same homes with a known previous-quarter rating of the
target type. The additional input is the previous rating on the reversed
risk scale. The carry-forward benchmark uses the previous whole star
as the current prediction.

| Rating | Indicator-only MAE / QWK | With previous rating MAE / QWK | Carry-forward MAE / QWK | Weight on previous rating |
|---|---|---|---|---:|
| Overall | .130 / .000 | .130 / .000 | .188 / .185 | 58.1% |
| Compliance | .014 / .000 | .000 / 1.000 | .029 / .489 | 64.4% |
| Quality | .800 / .040 | .771 / .118 | .729 / .550 | 25.2% |
| Residents’ Experience | .362 / .046 | .188 / .649 | .145 / .806 | 84.4% |
| Staffing | .657 / .000 | .686 / .140 | .800 / .204 | 77.1% |

Previous ratings often dominated the fitted score. For Overall, adding
January’s rating lowered expected-star MAE from .196 to .185 while the
same whole-star predictions remained at four stars. For Quality and
Residents’ Experience, carry-forward alone beat the augmented model on
MAE and QWK. The Compliance fit classified all 70 April homes correctly,
including the single four-star home. Keep the lagged target out of the
static indicator weight table and keep carry-forward as a benchmark.

### A5 · Monthly trends

Each trend is a slope across the three prior months, calculated from at
least two measurements. A worsening trend gives a higher risk feature
value. Adding all 18 trends changed Residents’ Experience MAE from .362
to .348 and QWK from .046 to .131. In Quality, MAE and QWK were unchanged,
with Recall@10 falling from .368 to .316. Overall expected-star MAE
shifted from .196 to .197, while trends absorbed 38.7% of the Overall
weight. That trade-off favours the simpler mean-only Overall score.

## Robustness

![April lag, target definition, imputation and facility sensitivity experiments](experiment_figures/april_robustness.png)

### R1 · One-, two- and three-month lags

Each variant uses the single month at the specified lag. The three-month
mean in E2 is the reference. The table shows expected-star MAE.

| Rating | Three-month mean | One month earlier | Two months earlier | Three months earlier |
|---|---:|---:|---:|---:|
| Overall | .196 | .201 | .202 | .202 |
| Compliance | .161 | .161 | .164 | .160 |
| Quality | .788 | .790 | .795 | .819 |
| Residents’ Experience | .465 | .465 | .460 | .465 |
| Staffing | .776 | .778 | .781 | .773 |

One-month inputs gave Quality a lower whole-star MAE (.771 versus .800)
and higher AUPRC (.592 versus .553). The three-month mean gave the best
Overall expected-star result among these options. The CSV reports all
four primary metrics for each lag.

### R2 · What counts as a poor outcome?

The same C0 ordinal predictions are scored against both definitions on
matched April rows. Downgrade risk is the sum of the predicted probabilities
for all stars below the facility's previous rating. This measure counts
any downward move.

| Rating | Below three events | AUPRC / Recall@10 | Downgrade events | AUPRC / Recall@10 |
|---|---:|---|---:|---|
| Overall | 0 | — / — | 9 | .467 / .444 |
| Compliance | 0 | — / — | 0 | — / — |
| Quality | 19 | .553 / .368 | 22 | .446 / .182 |
| Residents’ Experience | 1 | .015 / .000 | 6 | .288 / .500 |
| Staffing | 28 | .418 / .107 | 32 | .680 / .219 |

These definitions have different event counts and answer different questions.
For Overall, the downgrade definition has observed positives to evaluate.

### R3 · Missing indicator handling

Every reference April row had all 18 aggregate inputs. The training
median, training mean and zero fill gave identical results on those
rows. To test scoring when data is missing, a seeded stress test removed
roughly 10% of April indicator cells. A separate stress test removed
Falls and Pressure Injury from every April row. Each method saw the same
missing cells and used the same earlier training rows and C0 regularisation.

Cells report expected-star MAE with **median / mean / zero fill**.

| Rating | Complete inputs | Random cells missing | Falls and Pressure Injury missing |
|---|---:|---|---|
| Overall | .196 | .195 / .196 / .185 | .199 / .201 / .156 |
| Compliance | .161 | .161 / .161 / .159 | .161 / .161 / .154 |
| Quality | .788 | .797 / .792 / .849 | .822 / .819 / .988 |
| Residents’ Experience | .465 | .458 / .458 / .461 | .465 / .465 / .465 |
| Staffing | .776 | .778 / .778 / .783 | .772 / .772 / .788 |

Removing Falls and Pressure Injury reduced Quality AUPRC from .553 to
.458 and Recall@10 from .368 to .263 with all three imputation methods.
Zero fill lowered Overall expected-star MAE in these scenarios while
the model kept predicting four stars for all homes. It also assigns the
lowest risk value to unavailable indicators. Keep training-median
imputation as the default and flag indicator coverage. These simulated
scenarios describe sensitivity, and their results depend on which data
go missing.

### R4 · Facility split sensitivity

Seeds 7, 19, 42, 73 and 101 each held out 14 homes. The models were
fit on the other 56 homes using earlier quarters only. A top-ten list in
this setting covers most of the test homes. The table reports the
range for C0 and how often it beat the paired equal-indicator baseline
on expected-star MAE.

| Rating | C0 MAE | C0 QWK | C0 AUPRC | C0 Recall@10 | C0 expected-star MAE wins |
|---|---|---|---|---|---:|
| Overall | .071–.214 | .000–.000 | — | — | 5 / 5 |
| Compliance | .000–.000 | — | — | — | 5 / 5 |
| Quality | .643–1.143 | .000–.248 | .486–1.000 | 1.000–1.000 | 2 / 5 |
| Residents’ Experience | .000–.429 | −.512–.176 | — | — | 4 / 5 |
| Staffing | .571–.786 | .000–.000 | .525–.706 | .600–.750 | 0 / 5 |

Overall expected-star MAE ranged from .137 to .265 with C0 and from .170
to .268 with equal indicators. The paired result is stronger evidence
than comparing the two ranges directly. It still covers one common outcome
wave. The single low-star Residents’ Experience home was absent from
each seeded test set, so those threshold metrics were undefined.

## Reproduce and inspect

```bash
python -m evaluation.model_experiments
```

[All metrics by experiment and rating](results/model_experiments/metrics.csv) ·
[All fitted weights](results/model_experiments/weights.csv) ·
[Weight rank comparisons](results/model_experiments/weight_similarity.csv) ·
[Outcome-definition metrics](results/model_experiments/outcome_definitions.csv) ·
[Facility split assignments](results/model_experiments/facility_splits.csv)
