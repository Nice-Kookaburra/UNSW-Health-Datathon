"""Backtest Overall Rating forecasts and review rankings on observed snapshots."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from config.settings import (
    CONSTRAINT_CONFIGS, DATA_PATH, DATE_COL, FACILITY_COL, FEATURE_CONFIGS,
    QUARTER_COL, RESULTS_DIR,
)
from evaluation.competition_weights import HOLDOUT, PREVIOUS, _evaluate, _fit
from preprocessing.dataset import build_quarterly_dataset, load_monthly_data
from rbsm.scoring import equal_indicator_weights

TARGET = "Overall_Rating"
REGULARISATION = 0.01
K = 10


def _scores(actual, expected, predicted, risk, facility):
    low = actual.le(3)
    ranked = pd.DataFrame({"risk": risk.to_numpy(), "low": low.to_numpy(), "facility": facility.to_numpy()})
    ranked = ranked.sort_values(["risk", "facility"], ascending=[False, True])
    top = ranked.head(K)
    cutoff = top["risk"].iloc[-1]
    above = ranked["risk"].gt(cutoff)
    tied = ranked["risk"].eq(cutoff)
    fixed_hits = int(top["low"].sum())
    expected_hits = ranked.loc[above, "low"].sum() + (len(top) - above.sum()) * ranked.loc[tied, "low"].mean()
    return {
        "n": len(actual), "low_count": int(low.sum()), "low_prevalence": low.mean(),
        "expected_mae": (actual - expected).abs().mean(), "whole_star_mae": (actual - predicted).abs().mean(),
        "whole_star_accuracy": actual.eq(predicted).mean(), "predicted_low": int(predicted.le(3).sum()),
        "auprc": average_precision_score(low, risk) if low.nunique() == 2 else float("nan"),
        "hits_at_10": fixed_hits, "expected_hits_at_10_random_ties": expected_hits,
    }


def observed_folds(monthly, quarterly, target):
    quarterly = quarterly.dropna(subset=[target])
    dates = sorted(quarterly[QUARTER_COL].unique())
    for date in dates[2:]:
        train = quarterly.loc[quarterly[QUARTER_COL].lt(date)]
        prior = monthly.loc[monthly[DATE_COL].eq(date.to_period("M") - 3)].set_index(FACILITY_COL)[target]
        test = quarterly.loc[quarterly[QUARTER_COL].eq(date)].copy()
        test[PREVIOUS] = test[FACILITY_COL].map(prior)
        test = test.dropna(subset=[PREVIOUS]).reset_index(drop=True)
        if test.empty:
            raise ValueError(f"{date:%Y-%m}: no homes with paired {target} ratings")
        yield date, train, test


def run(data_path, output):
    monthly = load_monthly_data(data_path)
    monthly = monthly.loc[monthly[DATE_COL].le(HOLDOUT.to_period("M"))]
    quarterly = build_quarterly_dataset(monthly, FEATURE_CONFIGS["F1"])
    metrics, predictions = [], []
    for date, train, test in observed_folds(monthly, quarterly, TARGET):
        base = {QUARTER_COL: date, "train_n": len(train)}
        mode = pd.Series(train[TARGET].mode().iloc[0], index=test.index)
        for method, stars in (("Training mode", mode), ("Previous rating", test[PREVIOUS])):
            metrics.append({
                **base, "features": "baseline", "method": method, "ranking": method, "status": "evaluated",
                **_scores(test[TARGET], stars, stars, -stars, test[FACILITY_COL]),
            })
        for features, names in FEATURE_CONFIGS.items():
            for method, options in (
                ("Equal weights", {"fixed_weights": equal_indicator_weights(names)}),
                ("C1 learned", CONSTRAINT_CONFIGS["C1"]),
            ):
                keys = {**base, "features": features, "method": method}
                missing = train[list(names)].isna().all()
                if missing.any():
                    metrics.append({
                        **keys, "status": "no training observations for indicators",
                        "missing_indicators": ", ".join(missing.index[missing]),
                    })
                    continue
                model, imputer = _fit(train, TARGET, names, options, REGULARISATION)
                _, forecast = _evaluate(model, imputer, test, TARGET, names, K)
                forecast["probability_3_or_less"] = forecast[
                    ["probability_1_stars", "probability_2_stars", "probability_3_stars"]
                ].sum(axis=1)
                predictions.append(forecast.assign(features=features, method=method))
                for ranking in ("risk_score", "probability_3_or_less"):
                    metrics.append({
                        **keys, "ranking": ranking, "status": "evaluated",
                        **_scores(forecast["actual_stars"], forecast["expected_stars"], forecast["predicted_stars"],
                                  forecast[ranking], forecast[FACILITY_COL]),
                    })
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(metrics)
    scores.to_csv(output / "quarterly_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "overall_backtest")
    args = parser.parse_args()
    print(f"Results written to {run(args.data, args.output_dir)}")
