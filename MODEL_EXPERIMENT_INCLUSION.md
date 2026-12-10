# Datathon experiments including copied ratings

The [20-indicator rerun](MODEL_RESULTS.md#20-indicator-rerun) repeats the full
October suite and both matched-training arms. April 2026 was the only
eligible full-feature validation snapshot in the matched three-month-mean
models. With the same October holdout, C0 Overall Rating expected-star MAE
was 0.2115 through April only and 0.2130 after adding the five copied months.
The five added development months and October holdout repeat April's ratings.
[Observed-training F1 metrics](results/f1/model_experiments_matched_observed/metrics.csv) ·
[Copied-training F1 metrics](results/f1/model_experiments_matched_copied/metrics.csv)

Adding the copied development labels **changed the learned weights and
had mixed effects on October error**. Overall Rating expected-star MAE
rose from .208 to .212 for C0. The other four targets had lower
expected-star MAE on the copied test. Carrying forward July's rating
matched every populated October label across all five targets.

## Evaluation setup

This reruns E1–E6, A1–A5 and R1–R4 for Overall, Compliance, Quality,
Residents’ Experience and Staffing. Each variant fits a separate ordinal
model for each target using its original observed star levels.

- Development includes the six quarterly snapshots from January 2025
  through April 2026, plus **every copied month from May through September
  2026**. **October 2026** is the holdout. The runner verifies that every
  populated copied label equals the April label for its home and rating
  type. November has no labels in the source.
- Each three-month indicator window ends before its target month. Rolling
  validation uses the third and later development snapshots and selects L2
  regularisation on expected-star MAE. Fitting and imputation use only
  earlier development rows in each fold. The monthly copies give April
  labels repeated influence during training, and the feature windows for
  adjacent months overlap.
- The separately tuned inclusion comparison evaluates equal indicators and C0 on
  the same October rows with three training histories. They end at April,
  add only the July quarterly copy, or add all five copied development
  months. Each history uses its own earlier folds for selection.
- The 18 F0 indicator means and training-median imputation are the
  reference. C0 learns weights summing to 100%, and C1 adds a 25%
  indicator cap. MAE and QWK use the most probable whole star. Expected-star
  MAE uses the probability-weighted prediction. AUPRC is average precision,
  and Recall@10 uses the ten highest probabilities of a rating below three
  stars, unless a different event definition is specified.

**Interpretation.** Even when a timestamp or facility is held out, the
October target is a copy of April's outcome. Models using the same home's
rating three months earlier receive July's copy of that exact target.
Use this report to assess how duplicate outcomes affect the models. The
[observed April evaluation](MODEL_EXPERIMENT.md) is the forecast test
against a new rating snapshot.

## October comparison with the same tuning dates

![October comparisons for matched and separately tuned training histories](experiment_figures/copied_training_comparisons.png)

Both arms use the same rolling validation snapshots (July 2025, October
2025, January 2026 and April 2026), selected L2 strengths, October test
rows and facility assignments. The observed-training arm refits through
April. The copied-training arm refits on those same rows plus the
May–September copies. The 255 shared comparisons have identical test
sample counts and selected regularisation. The copied arm also has 25
additional E3 fits for time windows available only after April.

Expected-star MAE on the same October labels:

| Rating | Equal, observed training | Equal, with copies | C0, observed training | C0, with copies | C1, observed training | C1, with copies |
|---|---:|---:|---:|---:|---:|---:|
| Overall | .212 | .219 | .208 | .212 | .206 | .212 |
| Compliance | .139 | .089 | .132 | .085 | .132 | .085 |
| Quality | .846 | .844 | .796 | .771 | .796 | .771 |
| Residents’ Experience | .492 | .486 | .451 | .439 | .462 | .446 |
| Staffing | .735 | .660 | .732 | .674 | .732 | .676 |

This comparison isolates the addition of copied labels under the same
selection protocol. It uses April as a validation month and scores a
copied October outcome. The primary [April forecast evaluation](MODEL_EXPERIMENT.md#evaluation-setup)
and [competition weight model](MODEL_RESULTS.md#competition-weighting-evaluation)
share the earlier tuning schedule and reserve April for testing.

```bash
python -m evaluation.model_experiments --matched-training observed
python -m evaluation.model_experiments --matched-training copied
```

[Observed-training metrics](results/model_experiments_matched_observed/metrics.csv) ·
[Copied-training metrics](results/model_experiments_matched_copied/metrics.csv)

## Separately tuned October comparison

All three histories score the same October inputs and labels. The
five copied training months supply 1,740 of 3,836 development labels.
Lower expected-star MAE is better.

| Rating | Equal through April | Equal + July copy | Equal + all copies | C0 through April | C0 + July copy | C0 + all copies |
|---|---:|---:|---:|---:|---:|---:|
| Overall | .212 | .214 | .219 | .208 | .209 | .212 |
| Compliance | .139 | .123 | .089 | .132 | .117 | .077 |
| Quality | .846 | .845 | .838 | .796 | .787 | .771 |
| Residents’ Experience | .492 | .490 | .486 | .451 | .449 | .439 |
| Staffing | .735 | .708 | .660 | .732 | .705 | .661 |

Pressure Injury and Falls together received **65.6%** in the Overall
C0 fit through April, **58.5%** after adding July, and **47.8%** after
adding all copies. ACQSC non-compliance became the largest individual
weight at **25.6%** with all copies. All three C0 fits predicted four
stars for every Overall Rating home, correctly classifying 60 of 69.

## Main experiments

![October weighting comparisons and target-specific indicator weights](experiment_figures/october_weighting.png)

![October stability across time windows and facility groups](experiment_figures/october_stability.png)

### E1, E2 and E6 · Weighting comparisons

Each cell reports **MAE / QWK / AUPRC / Recall@10**. A dash is an
undefined metric. The two E6 fits give each domain 20% of the weight.

| Rating | E1 equal indicators | E2 C0 learned | E2 C1 capped | E6 equal within domain | E6 learned within domain |
|---|---|---|---|---|---|
| Overall | .130 / .000 / — / — | .130 / .000 / — / — | .130 / .000 / — / — | .130 / .000 / — / — | .130 / .000 / — / — |
| Compliance | .014 / .000 / — / — | .014 / .000 / — / — | .014 / .000 / — / — | .014 / .000 / — / — | .014 / .000 / — / — |
| Quality | .829 / −.002 / .509 / .316 | .800 / .077 / .654 / .316 | .800 / .077 / .654 / .316 | .871 / .100 / .510 / .316 | .800 / .000 / .582 / .368 |
| Residents’ Experience | .377 / .000 / .014 / .000 | .348 / .102 / .015 / .000 | .348 / .131 / .015 / .000 | .377 / .000 / .014 / .000 | .377 / .000 / .015 / .000 |
| Staffing | .657 / .000 / .384 / .143 | .657 / .000 / .455 / .143 | .657 / .000 / .448 / .143 | .657 / .000 / .400 / .179 | .657 / .000 / .435 / .107 |

Learning weights improved Quality's AUPRC over equal indicators, with
the same number of low-rated homes in the top ten. Domain balancing
improved Recall@10 for Quality with learned within-domain weights and
for Staffing with fixed within-domain weights. Overall C0 and C1 both
had expected-star MAE of .212 to three decimals.

### E3 and E4 · Stability across periods and homes

E3 refits on each consecutive pair of development snapshots. The windows
include pairs of copies with overlapping inputs. E4 refits on two
disjoint groups of 28 development homes per seed and evaluates each
pair on a shared group of 14 unseen homes. The table shows the median
Spearman rank correlation, median top-five overlap and test metric ranges.

| Rating | E3 correlation / overlap | E3 MAE / QWK ranges | E4 correlation / overlap | E4 MAE / QWK ranges |
|---|---|---|---|---|
| Overall | .542 / 3 | .130–.130 / .000–.000 | .270 / 2 | .071–.214 / .000–.000 |
| Compliance | .363 / 2 | .014–.286 / −.025–.065 | .280 / 3 | .000–.071 / .000–.000 |
| Quality | .528 / 3 | .771–.886 / .040–.273 | .315 / 2 | .571–1.143 / −.024–.422 |
| Residents’ Experience | .513 / 3 | .319–.377 / .033–.223 | .255 / 2 | .000–.571 / −.098–.512 |
| Staffing | .649 / 4 | .643–.657 / .000–.050 | .373 / 3 | .571–.786 / .000–.000 |

### E5 · Separate fits by rating

The E2 C0 column reports all four primary metrics for the independent
fits. Rank correlations between their weight vectors ranged from −.106
to .782.

| Rating | Top three C0 weights |
|---|---|
| Overall | ACQSC non-compliance 25.6%, Pressure Injury 24.4%, Falls 23.4% |
| Compliance | Pressure Injury 33.7%, Care Minutes 21.4%, RN Minutes 16.5% |
| Quality | Falls 18.1%, SIRS 17.9%, Pressure Injury 10.4% |
| Residents’ Experience | Net Promoter Score 39.1%, ACQSC non-compliance 30.3%, Pressure Injury 24.9% |
| Staffing | Quality of Life 32.6%, Quality of Consumer Experience 28.3%, Medication Incident 26.1% |

## Ablations

![October domain, previous rating and trend ablations](experiment_figures/october_ablations.png)

### A1–A3 · Clinical and other domains

Cells show change versus the full C0 fit in **MAE / QWK / AUPRC /
Recall@10**. Negative MAE changes and positive changes elsewhere indicate
improvement. Values are rounded to three decimals.

| Variant | Overall | Compliance | Quality | Residents’ Experience | Staffing |
|---|---|---|---|---|---|
| A1 Without Clinical | 0 / 0 / — / — | 0 / 0 / — / — | 0 / −.077 / −.184 / 0 | +.014 / −.050 / +.001 / 0 | 0 / 0 / −.054 / −.036 |
| A2 Clinical only | 0 / 0 / — / — | 0 / 0 / — / — | −.043 / +.193 / −.084 / +.053 | +.029 / −.102 / +.001 / 0 | 0 / 0 / +.085 / +.107 |
| A3 Without Customer | 0 / 0 / — / — | 0 / 0 / — / — | +.029 / −.041 / −.119 / 0 | +.029 / −.102 / +.001 / 0 | 0 / 0 / +.085 / +.107 |
| A3 Without Operational | 0 / 0 / — / — | 0 / 0 / — / — | 0 / +.034 / +.003 / +.053 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| A3 Without People | 0 / 0 / — / — | 0 / 0 / — / — | −.014 / +.218 / −.020 / +.105 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| A3 Without Quality | 0 / 0 / — / — | 0 / 0 / — / — | 0 / 0 / −.002 / 0 | 0 / +.029 / 0 / 0 | 0 / 0 / 0 / 0 |

Quality AUPRC was .654 for the full fit, .470 without Clinical and .570
with Clinical alone. Removing Customer improved Staffing's top-ten
ranking on copied October outcomes. Removing it hurt the ranking on
the observed April outcomes.

### A4 · Previous-quarter rating

The lagged feature uses the target's own star rating three months
earlier. For October that is July's copy of April. The plain carry-forward
benchmark therefore reaches **zero MAE and QWK 1.000 for every target**.

| Rating | Indicator-only MAE / QWK | With lagged star MAE / QWK | Weight on previous rating |
|---|---|---|---:|
| Overall | .130 / .000 | .130 / .000 | 51.7% |
| Compliance | .014 / .000 | .014 / .000 | 55.1% |
| Quality | .800 / .077 | .329 / .852 | 45.0% |
| Residents’ Experience | .348 / .102 | .072 / .869 | 78.2% |
| Staffing | .657 / .000 | .400 / .600 | 80.3% |

### A5 · Monthly trends

Adding slopes across the three preceding indicator months changed Overall
expected-star MAE from .212 to .209 and kept whole-star MAE at .130.
Quality QWK rose from .077 to .112 and AUPRC fell from .654 to .645.
Residents’ Experience whole-star MAE rose from .348 to .362. Compliance
and Staffing whole-star MAE stayed unchanged.

## Robustness

![October lag, target definition, imputation and facility sensitivity experiments](experiment_figures/october_robustness.png)

### R1 · Single-month lags

The table shows expected-star MAE. For Quality, the one-month lag also
improved whole-star MAE from .800 to .729 and AUPRC from .654 to .739.

| Rating | Three-month mean | One month earlier | Two months earlier | Three months earlier |
|---|---:|---:|---:|---:|
| Overall | .212 | .212 | .214 | .214 |
| Compliance | .077 | .085 | .085 | .086 |
| Quality | .771 | .751 | .802 | .827 |
| Residents’ Experience | .439 | .447 | .441 | .446 |
| Staffing | .661 | .661 | .661 | .661 |

### R2 · Definitions of a poor outcome

October has **zero drops from July across all five targets**. Downgrade
AUPRC and Recall@10 are undefined. With the below-three-star definition,
Quality had 19 events (AUPRC .654, Recall@10 .316), Residents’ Experience
had one (.015, .000), and Staffing had 28 (.455, .143). Overall and
Compliance had zero low-star events.

### R3 · Missing indicators

All native three-month-average October rows were complete. Median, mean
and zero imputation scored identically on those rows. Cells report
expected-star MAE under the two simulated scenarios with **training
median / training mean / zero fill**.

| Rating | Complete | Roughly 10% of cells missing | Falls and Pressure Injury missing |
|---|---:|---|---|
| Overall | .212 | .210 / .210 / .197 | .210 / .210 / .147 |
| Compliance | .077 | .077 / .078 / .072 | .075 / .073 / .043 |
| Quality | .771 | .782 / .776 / .849 | .794 / .792 / .930 |
| Residents’ Experience | .439 | .444 / .445 / .450 | .448 / .446 / .402 |
| Staffing | .661 | .661 / .661 / .661 | .661 / .661 / .661 |

Zero fill lowered Overall expected-star error and raised Quality error
in both scenarios. A zero represents the lowest risk score, so assigning
it to missing indicators also changes the meaning of the operational score.

### R4 · Facility split sensitivity

Seeds 7, 19, 42, 73 and 101 each exclude the same 14 test homes from
training and validation for both variants within a seed. The table
reports C0 ranges and paired wins over the equal-indicator baseline.
Recall@10 covers most of this small test group.

| Rating | C0 MAE | C0 QWK | C0 AUPRC | C0 Recall@10 | Expected-star MAE wins |
|---|---|---|---|---|---:|
| Overall | .071–.214 | .000–.000 | — | — | 4 / 5 |
| Compliance | .000–.000 | — | — | — | 4 / 5 |
| Quality | .571–1.143 | −.024–.339 | .417–.810 | 1.000–1.000 | 5 / 5 |
| Residents’ Experience | .000–.571 | −.098–.282 | — | — | 4 / 5 |
| Staffing | .571–.786 | .000–.000 | .543–.783 | .625–1.000 | 2 / 5 |

## Reproduce and inspect

```bash
python -m evaluation.model_experiments --include-copied-ratings
```

[All metrics](results/model_experiments_inclusion/metrics.csv) ·
[Fitted weights](results/model_experiments_inclusion/weights.csv) ·
[Weight rank comparisons](results/model_experiments_inclusion/weight_similarity.csv) ·
[Outcome definitions](results/model_experiments_inclusion/outcome_definitions.csv) ·
[Facility assignments](results/model_experiments_inclusion/facility_splits.csv) ·
[Snapshot counts and provenance](results/model_experiments_inclusion/snapshot_counts.csv)
