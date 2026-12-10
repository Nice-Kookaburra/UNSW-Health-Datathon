# UNSW Health Data Science Datathon 2026

We built an explainable way to weight the indicators in Uniting’s Risk-Based
Support Model (RBSM). The score ranks residential aged care homes for review
and shows how much each indicator contributes. In the four-quarter backtest,
learned weights improved the Overall Rating review list compared with equal
weights. The previous Star Rating was a stronger baseline on its own, and
using the learned score to break ties on the previous rating improved the list
further.

## How the score works

- **Inputs.** Each RBSM indicator is a risk rating from 0 to 5. We average the
  three calendar months before each Star Rating snapshot, using at least two
  observed values per indicator. We fit median imputation on the training rows
  and flag imputed inputs in the competition score output.
- **Feature sets.** F0 uses 18 indicators and has the longer training history.
  F1 adds Consecutive and Significant Unplanned Weight Loss for a total of 20.
  Both exclude the Star Rating indicator from the weighting model. We evaluate
  the previous rating as a baseline and use it in a separate review ranking
  and downgrade forecast.
- **Weights.** L2-regularised ordinal regression learns separate non-negative
  weights for Overall Rating, Compliance, Quality, Residents’ Experience and
  Staffing. Weights sum to 100%. C0 allows an indicator to take up to 100%, C1
  caps it at 25%, and the backtest also evaluates C4 with a 30% cap. C2 and C3
  constrain each domain to 10–40%, with C3 also applying the 25% indicator cap.
- **Outputs.** The ordinal model returns probabilities for the Star Ratings.
  For one operational RBSM score, the direct Overall Rating fit supplies the
  indicator weights. With weights expressed as fractions summing to 1, the
  score is $20 \sum_i w_i r_i$, where $r_i$ is the indicator’s 0–5 risk rating.
  The score ranges from 0 to 100. Higher values indicate higher risk.

The two largest F0 C1 weights were **Falls and Pressure Injury (25% each)**,
followed by **Net Promoter Score (23.18%)**. See the
[capped and uncapped weights](MODEL_RESULTS.md#capped-and-uncapped-overall-rating-weights)
for both feature sets and the [indicator weight chart](backtest_figures/top_indicator_weights.png).

## What we found

The main evaluation held out **April 2026**, using January–March indicators
and training on snapshots through January 2026. The separate facility test
reserved 14 homes before tuning and used the same April outcome wave. Both
weight-loss indicators first appear in November 2025, making January the only
pre-April snapshot with usable F1 inputs. The full F1 ordinal fits used fixed
L2 regularisation of 0.01 because no earlier validation fold had observed
weight-loss values in training. The observed-quarter evaluations end in April.
The July and October 2026 experiments use labels that repeat April and measure
performance under that assumption. See the
[competition evaluation](MODEL_RESULTS.md#competition-weighting-evaluation),
[20-indicator results](MODEL_RESULTS.md#20-indicator-rerun) and
[copied-rating experiments](MODEL_EXPERIMENT_INCLUSION.md).

| Question | Result |
|---|---|
| Did the Overall weights improve April star forecasts? | Expected-star MAE moved from **0.209 to 0.202** with F0 C1 and from **0.209 to 0.204** with F1 C1. All 69 April homes with an Overall label still received a most-likely prediction of four stars. |
| Did the Overall score improve review prioritisation over time? | For July 2025 through April 2026, F0 C1 caught **9 of 27** homes rated three stars or fewer in the top ten per quarter, versus **6 of 27** with equal indicator weights and **11 of 27** using the previous rating. Using C4 risk only to break ties on the previous rating caught **13 of 27**. |
| Did the gains differ by rating type? | For Quality, F1 C1 caught **7 of 19** April homes rated one or two stars in the top ten, versus **5 of 19** with equal weights. Average precision was **0.551** for both to three decimal places. For Staffing, F1 C1 caught **3 of 28** versus **5 of 28**. |
| Did Clinical indicators add information? | In the F0 April comparison, including Clinical indicators raised average precision for detecting one- or two-star Quality ratings from **0.443 to 0.553**. |
| Did RBSM inputs help detect downgrades? | For Staffing, the previous-rating model caught **8 of 32** April downgrades in the top ten. Adding F0 kept **8 of 32** and increased average precision from **0.617 to 0.681**. Adding F1 caught **5 of 32**. |

Expected-star MAE measures error in the probability-weighted prediction.
Whole-star MAE uses the most probable rating. Average precision (AUPRC) and
top-ten hits measure how well a score ranks homes for review. The April
low-rating comparison uses **one or two stars**. The Overall review backtest
uses **three stars or fewer**. The downgrade forecast uses a **drop of at
least one star** from the previous quarter.

[Four-quarter backtest summary](backtest_figures/backtest_summary.png) ·
[Top-ten hits by quarter](backtest_figures/quarterly_top10_hits.png) ·
[Full results and limitations](MODEL_RESULTS.md)

## Reproduce the results

From the repository root, use the supplied dataset at `data/final_wide.csv`.
CSV files are ignored by Git. Use `--data PATH` to point the evaluation commands
at a local copy of the dataset.

```bash
python -m pip install -r requirements.txt
python -m evaluation.competition_weights --features F0
python -m evaluation.competition_weights --features F1
python -m evaluation.overall_backtest
python -m evaluation.backtest_figures
python -m evaluation.downgrade_forecast --features F0
python -m evaluation.downgrade_forecast --features F1
python -m pytest tests -q
```

The competition runs write April metrics, fixed weights, risk scores and
Joblib bundles to `results/competition_weights/` and
`results/f1/competition_weights/`. The bundles contain each fitted model,
training imputer and indicator order. Run both competition evaluations before
regenerating the figures, which read the exported April weights and write
charts and supporting CSVs to `backtest_figures/`.

### Additional experiments

```bash
python -m evaluation.model_experiments --features F0
python -m evaluation.model_experiments --features F1
python -m evaluation.model_experiments --features F1 --include-copied-ratings
python main.py --features F1 --target all --split facility
```

`main.py` also supports `--without-clinical`, alternative feature aggregation
with `--aggregation latest|max|recency`, and split controls including
`--validation-start`, `--test-start` and `--facility-train-fraction`. Its
default temporal run tests on July and October 2026, using the copied labels.
For classifier, imbalance, rating-band and split comparisons, follow the
[full experiment commands](MODEL_RESULTS.md#reproduce-the-f1-runs). See
[observed-rating experiments](MODEL_EXPERIMENT.md) for the detailed April
comparisons and [implementation notes](instructions.md) for the weighting
constraints and scoring API.
