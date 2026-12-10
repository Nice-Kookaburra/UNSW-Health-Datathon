"""Test training weights and decision thresholds on saved temporal splits."""

import argparse
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from config.settings import FACILITY_COL, QUARTER_COL, TARGETS
from evaluation import binary_logistic, binary_xgboost
from evaluation.binary_benchmark import evaluate_classifier, fit_classifier

MODELS = ("Ordinal", "Logistic", "XGBoost")
VARIANTS = ("Baseline", "Class weighted", "Cost sensitive", "Threshold adjusted", "Combined")
THRESHOLDS = np.linspace(0.0, 1.0, 21)


def _sample_weights(actual, multiplier):
    weights = np.where(actual, multiplier, 1.0)
    return weights / weights.mean()


def _decision_metrics(actual, scores, threshold, false_negative_cost):
    predicted = scores >= threshold
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    return {
        "threshold": threshold, "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "cost_per_100": 100 * (false_negative_cost * fn + fp) / len(actual),
    }


def _decision_threshold(actual, scores, false_negative_cost):
    choices = [
        _decision_metrics(actual, scores, threshold, false_negative_cost)
        for threshold in THRESHOLDS
    ]
    return min(choices, key=lambda row: (row["cost_per_100"], abs(row["threshold"] - 0.5)))[
        "threshold"
    ]


def _unweighted(candidates):
    for parameters, estimator in candidates:
        if parameters.get("class_weight", "none") == "none" and parameters.get("scale_pos_weight", 1) == 1:
            yield parameters, estimator


def _ordinal_scorer(bundle, train, target, names):
    baseline, imputer = bundle["model"], bundle["imputer"]
    X = imputer.transform(train[names]) / bundle["rating_max"]
    y = 6 - train[target].to_numpy(dtype=int)

    def score(frame, model):
        return model.predict_poor_probability(imputer.transform(frame[names]) / bundle["rating_max"])

    def train_and_score(validation, test, weights):
        model = baseline if weights is None else deepcopy(baseline).fit(X, y, sample_weight=weights)
        return score(validation, model), score(test, model)

    return train_and_score


def _binary_scorer(model, train, target, names):
    X = train[names] / 5
    y = train[target].le(2)
    parameter = f"{model.steps[-1][0]}__sample_weight"

    def train_and_score(validation, test, weights):
        fitted = model if weights is None else clone(model).fit(X, y, **{parameter: weights})
        return fitted.predict_proba(validation[names] / 5)[:, 1], fitted.predict_proba(test[names] / 5)[:, 1]

    return train_and_score


def compare(run_dir, false_negative_cost=3.0, k=10):
    if not np.isfinite(false_negative_cost) or false_negative_cost <= 1:
        raise ValueError("The false-negative cost must be finite and greater than one")
    splits = [
        pd.read_csv(run_dir / f"{part}.csv", dtype={FACILITY_COL: "string"})
        for part in ("train", "validation", "test")
    ]
    chosen = pd.read_csv(run_dir / "summary.csv").query("selected_model").set_index("target")
    rows, predictions = [], []
    for target in TARGETS:
        train, validation, test = [part.dropna(subset=[target]) for part in splits]
        train_actual, validation_actual, test_actual = [
            part[target].le(2).to_numpy() for part in (train, validation, test)
        ]
        common = {
            "target": target, "train_low": int(train_actual.sum()),
            "validation_low": int(validation_actual.sum()), "test_low": int(test_actual.sum()),
            "test_n": len(test_actual), "false_negative_cost": false_negative_cost,
        }
        if np.unique(train_actual).size < 2:
            rows.extend({
                **common, "model": model, "variant": variant, "status": "one_class_in_training",
            } for model in MODELS for variant in VARIANTS)
            continue

        method = chosen.loc[target, "method"]
        bundle = joblib.load(run_dir / target / f"{method}_model.joblib")
        names = bundle["indicator_names"]
        scorers = {"Ordinal": _ordinal_scorer(bundle, train, target, names)}
        for label, factory in (("Logistic", binary_logistic.estimators), ("XGBoost", binary_xgboost.estimators)):
            model, _ = fit_classifier(
                train, validation, target, names, lambda actual: _unweighted(factory(actual)),
            )
            scorers[label] = _binary_scorer(model, train, target, names)

        imbalance = int((~train_actual).sum()) / int(train_actual.sum())
        multipliers = (1.0, imbalance, false_negative_cost, 1.0, imbalance * false_negative_cost)
        for model, score in scorers.items():
            unweighted = score(validation, test, None)
            for variant, multiplier in zip(VARIANTS, multipliers):
                scores = unweighted if multiplier == 1 else score(
                    validation, test, _sample_weights(train_actual, multiplier),
                )
                validation_scores, test_scores = scores
                threshold = 0.5
                if variant in ("Threshold adjusted", "Combined"):
                    threshold = _decision_threshold(validation_actual, validation_scores, false_negative_cost)
                validation_metrics = _decision_metrics(
                    validation_actual, validation_scores, threshold, false_negative_cost,
                )
                test_metrics = _decision_metrics(test_actual, test_scores, threshold, false_negative_cost)
                ranking, frame, _ = evaluate_classifier(test, target, test_scores, k)
                rows.append({
                    **common, "model": model, "variant": variant, "status": "evaluated",
                    "positive_weight_ratio": multiplier,
                    "validation_cost_per_100": validation_metrics["cost_per_100"],
                    "auprc": ranking["auprc"], "recall_at_k": ranking["recall_at_k"], "k": k,
                    **test_metrics,
                })
                predictions.append(frame.assign(
                    target=target, model=model, variant=variant,
                    threshold=threshold, predicted_low=test_scores >= threshold,
                ))

    output = run_dir / "class_imbalance"
    output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "test_metrics.csv", index=False)
    prediction_columns = [
        FACILITY_COL, QUARTER_COL, "actual_stars", "poor_probability", "target",
        "model", "variant", "threshold", "predicted_low",
    ]
    prediction_table = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(
        columns=prediction_columns,
    )
    prediction_table.to_csv(output / "test_predictions.csv", index=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--false-negative-cost", type=float, default=3.0)
    parser.add_argument("--recall-k", type=int, default=10)
    args = parser.parse_args()
    if args.recall_k < 1:
        parser.error("--recall-k must be positive")
    print(f"Results written to {compare(args.run_dir, args.false_negative_cost, args.recall_k)}")
