"""Forecast April 2026 downgrades using only earlier data for fitting and tuning."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline

from config.settings import (
    DATA_PATH, DATE_COL, FACILITY_COL, FEATURE_CONFIGS, QUARTER_COL, RESULTS_DIR,
    TARGET_MONTHS, TARGETS,
)
from preprocessing.dataset import build_quarterly_dataset, load_monthly_data

HOLDOUT = pd.Timestamp("2026-04-01")
PREVIOUS = "previous_stars"
OUTCOME = "downgraded"
C_VALUES = (0.1, 1.0, 10.0)


def _transition_rows(quarterly, monthly, target, names):
    prior = monthly.loc[
        monthly[DATE_COL].dt.month.isin(TARGET_MONTHS), [FACILITY_COL, DATE_COL, target],
    ].dropna(subset=[target])
    prior[QUARTER_COL] = (prior[DATE_COL] + 3).dt.to_timestamp()
    prior = prior.rename(columns={target: PREVIOUS})
    paired = quarterly[[FACILITY_COL, QUARTER_COL, target, *names]].dropna(subset=[target]).merge(
        prior[[FACILITY_COL, QUARTER_COL, PREVIOUS]], on=[FACILITY_COL, QUARTER_COL],
        validate="one_to_one",
    )
    return paired.assign(**{OUTCOME: paired[target].lt(paired[PREVIOUS])})


def _fit_predict(train, forecast, features, c):
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        LogisticRegression(C=c, max_iter=1000),
    )
    model.fit(train[features] / 5, train[OUTCOME])
    return model.predict_proba(forecast[features] / 5)[:, 1]


def _scores(predictions, k):
    actual = predictions[OUTCOME]
    probability = predictions["downgrade_probability"]
    top = predictions.sort_values(
        ["downgrade_probability", FACILITY_COL], ascending=[False, True],
    ).head(k)
    hits = int(top[OUTCOME].sum())
    events = int(actual.sum())
    cutoff = top["downgrade_probability"].iloc[-1]
    ahead = probability.gt(cutoff)
    tied = probability.eq(cutoff)
    expected_hits = actual[ahead].sum() + (len(top) - ahead.sum()) * actual[tied].mean()
    return {
        "n": len(actual),
        "downgrades": events,
        "prevalence": actual.mean(),
        "average_precision": average_precision_score(actual, probability)
        if actual.nunique() == 2 else np.nan,
        "brier_score": brier_score_loss(actual, probability),
        "hits_at_k": hits,
        "expected_hits_at_k_with_random_ties": expected_hits,
        "precision_at_k": hits / len(top),
        "recall_at_k": hits / events if events else np.nan,
    }


def _select_c(development, features, k, *, require_observed=False):
    # Keep the first two available transition quarters for the initial fit.
    quarters = sorted(development[QUARTER_COL].unique())
    folds = []
    for quarter in quarters[2:]:
        train = development.loc[development[QUARTER_COL] < quarter]
        validation = development.loc[development[QUARTER_COL] == quarter]
        if require_observed and train[features].isna().all().any():
            continue
        if train[OUTCOME].nunique() == 2:
            folds.append((quarter, train, validation))

    results = []
    for c in C_VALUES:
        for quarter, train, validation in folds:
            scores = _scores(validation.assign(
                downgrade_probability=_fit_predict(train, validation, features, c),
            ), k)
            results.append({
                "c": c, "validation_quarter": quarter, "train_n": len(train),
                "train_quarters": train[QUARTER_COL].nunique(), **scores,
            })
    if not results:
        return 1.0, []
    means = pd.DataFrame(results).groupby("c")[["average_precision", "brier_score"]].mean()
    selected = means.sort_values(
        ["average_precision", "brier_score"], ascending=[False, True],
    ).index[0]
    return selected, [{**row, "selected_c": row["c"] == selected} for row in results]


def run(data_path, output, k=10, *, feature_config="F0"):
    names = list(FEATURE_CONFIGS[feature_config])
    monthly = load_monthly_data(data_path)
    monthly = monthly.loc[monthly[DATE_COL] <= HOLDOUT.to_period("M")]
    quarterly = build_quarterly_dataset(monthly, names)
    metrics, validation_rows, predictions, counts = [], [], [], []
    for target in TARGETS:
        paired = _transition_rows(quarterly, monthly, target, names)
        development = paired.loc[paired[QUARTER_COL] < HOLDOUT]
        test = paired.loc[paired[QUARTER_COL] == HOLDOUT]
        if development.empty or test.empty:
            raise ValueError(f"{target}: matched ratings are needed before and in April 2026")

        by_quarter = paired.groupby(QUARTER_COL)[OUTCOME].agg(n="size", downgrades="sum")
        counts.append(by_quarter.reset_index().assign(target=target))
        actual = test[[FACILITY_COL, QUARTER_COL, PREVIOUS, target, OUTCOME]].rename(
            columns={target: "actual_stars"},
        )
        baseline = actual.assign(downgrade_probability=0.0)
        baseline_scores = _scores(baseline, k)
        # A carry-forward prediction declares no downgrades and has no review ranking.
        baseline_scores.update(
            hits_at_k=np.nan, expected_hits_at_k_with_random_ties=np.nan,
            precision_at_k=np.nan, recall_at_k=np.nan,
        )
        metrics.append({
            "target": target, "model": "Carry forward", "status": "baseline", **baseline_scores,
        })
        predictions.append(baseline.assign(target=target, model="Carry forward"))

        for label, features in (
            ("Previous rating only", [PREVIOUS]),
            ("Previous rating + RBSM indicators", [PREVIOUS, *names]),
        ):
            keys = {"target": target, "model": label}
            if development[OUTCOME].nunique() < 2:
                metrics.append({
                    **keys, "status": "one_class_in_training", "n": len(test),
                    "downgrades": int(test[OUTCOME].sum()), "prevalence": test[OUTCOME].mean(),
                })
                continue
            if feature_config == "F1" and development[features].isna().all().any():
                metrics.append({
                    **keys, "status": "no_training_observations_for_indicators", "n": len(test),
                    "downgrades": int(test[OUTCOME].sum()), "prevalence": test[OUTCOME].mean(),
                })
                continue
            c, rows = _select_c(development, features, k, require_observed=feature_config == "F1")
            validation_rows.extend({**keys, **row} for row in rows)
            forecast = actual.assign(downgrade_probability=_fit_predict(development, test, features, c))
            predictions.append(forecast.assign(**keys))
            metrics.append({
                **keys, "status": "fitted", "c": c, "train_n": len(development),
                "rolling_folds": sum(row["selected_c"] for row in rows),
                "train_downgrades": int(development[OUTCOME].sum()), **_scores(forecast, k),
            })

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output / "april_metrics.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(output / "validation_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "april_predictions.csv", index=False)
    pd.concat(counts, ignore_index=True).to_csv(output / "transition_counts.csv", index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features", choices=FEATURE_CONFIGS, default="F0")
    parser.add_argument("--recall-k", type=int, default=10)
    args = parser.parse_args()
    if args.recall_k < 1:
        parser.error("--recall-k must be positive")
    output_root = RESULTS_DIR / "f1" if args.features == "F1" else RESULTS_DIR
    output = args.output_dir or output_root / "april_2026_downgrades"
    print(f"Results written to {run(args.data, output, args.recall_k, feature_config=args.features)}")
