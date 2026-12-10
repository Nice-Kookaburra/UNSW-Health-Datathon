"""Evaluate binary classifiers against Approach A on saved temporal splits."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

from config.settings import FACILITY_COL, QUARTER_COL, TARGETS
from evaluation.metrics import recall_at_k_by_quarter

KEYS = [FACILITY_COL, QUARTER_COL]


def _ranking_metrics(actual, probability):
    return {
        "auprc": average_precision_score(actual, probability) if np.unique(actual).size == 2 else np.nan,
        "brier_score": brier_score_loss(actual, probability),
    }


def fit_classifier(train, validation, target, names, estimators):
    y_train = train[target].le(2)
    y_validation = validation[target].le(2)
    candidates = []
    for parameters, estimator in estimators(y_train):
        model = make_pipeline(SimpleImputer(strategy="median"), estimator)
        model.fit(train[names] / 5, y_train)
        probability = model.predict_proba(validation[names] / 5)[:, 1]
        metrics = _ranking_metrics(y_validation, probability)
        candidates.append(({"target": target, **parameters, **metrics}, model))
    if y_validation.nunique() == 2:
        best, model = min(
            candidates, key=lambda candidate: (-candidate[0]["auprc"], candidate[0]["brier_score"]),
        )
    else:
        best, model = min(candidates, key=lambda candidate: candidate[0]["brier_score"])
    return model, [{**metrics, "selected": metrics is best} for metrics, _ in candidates]


def evaluate_classifier(test, target, probability, k, *, low_star_max=2):
    predictions = test[[*KEYS, target]].rename(columns={target: "actual_stars"}).copy()
    predictions["poor_probability"] = np.asarray(probability)
    actual = predictions["actual_stars"].le(low_star_max)
    positive = predictions["poor_probability"].ge(0.5)
    quarterly = recall_at_k_by_quarter(predictions, k, low_star_max=low_star_max)
    metrics = {
        **_ranking_metrics(actual, probability),
        "roc_auc": roc_auc_score(actual, probability) if actual.nunique() == 2 else np.nan,
        "recall_at_k": quarterly["recall_at_k"].mean(),
        "k": k,
        "predicted_low_at_0_5": int(positive.sum()),
        "precision_at_0_5": float(actual[positive].mean()) if positive.any() else np.nan,
        "recall_at_0_5": float(positive[actual].mean()) if actual.any() else np.nan,
    }
    return metrics, predictions, quarterly


def compare(run_dir, k, classifier, estimators):
    splits = [
        pd.read_csv(run_dir / f"{part}.csv", dtype={FACILITY_COL: "string"})
        for part in ("train", "validation", "test")
    ]
    chosen = pd.read_csv(run_dir / "summary.csv").query("selected_model").set_index("target")
    label = classifier.lower()
    output = run_dir / f"binary_{label}"
    output.mkdir(exist_ok=True)
    results, validation_rows = [], []
    for target in TARGETS:
        train, validation, test = [frame.dropna(subset=[target]) for frame in splits]
        low_train, low_validation, low_test = [int(frame[target].le(2).sum()) for frame in (
            train, validation, test,
        )]
        common = {
            "target": target, "train_n": len(train), "validation_n": len(validation),
            "test_n": len(test), "train_low": low_train, "validation_low": low_validation,
            "test_low": low_test,
        }
        method = chosen.loc[target, "method"]
        ordinal = pd.read_csv(
            run_dir / target / f"{method}_predictions.csv", dtype={FACILITY_COL: "string"},
        )
        aligned = test[KEYS].merge(ordinal, on=KEYS, how="left", validate="one_to_one")
        if not np.array_equal(aligned["actual_stars"], test[target]):
            raise ValueError(f"Saved ordinal predictions do not match the test rows for {target}")
        metrics, predictions, quarterly = evaluate_classifier(test, target, aligned["poor_probability"], k)
        results.append({**common, "model": "Ordinal", "configuration": method, "status": "fitted", **metrics})
        predictions.to_csv(output / f"{target}_ordinal_predictions.csv", index=False)
        quarterly.to_csv(output / f"{target}_ordinal_quarterly_recall.csv", index=False)
        if train[target].le(2).nunique() < 2:
            results.append({**common, "model": classifier, "status": "one_class_in_training"})
            continue

        names = pd.read_csv(run_dir / target / "selected_weights.csv")["indicator"].tolist()
        model, candidates = fit_classifier(train, validation, target, names, estimators)
        validation_rows.extend(candidates)
        selected = next(candidate for candidate in candidates if candidate["selected"])
        probability = model.predict_proba(test[names] / 5)[:, 1]
        metrics, predictions, quarterly = evaluate_classifier(test, target, probability, k)
        results.append({
            **common, "model": classifier, "status": "fitted",
            "configuration": ", ".join(
                f"{key}={value}" for key, value in selected.items()
                if key not in {"target", "auprc", "brier_score", "selected"}
            ),
            **metrics,
        })
        predictions.to_csv(output / f"{target}_{label}_predictions.csv", index=False)
        quarterly.to_csv(output / f"{target}_{label}_quarterly_recall.csv", index=False)
        joblib.dump({"model": model, "indicator_names": names, "rating_max": 5},
                    output / f"{target}_{label}.joblib")

    result = pd.DataFrame(results)
    result.to_csv(output / "test_metrics.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(output / "validation_metrics.csv", index=False)
    return output


def run_cli(description, compare_model):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--recall-k", type=int, default=10)
    args = parser.parse_args()
    if args.recall_k < 1:
        parser.error("--recall-k must be positive")
    print(f"Results written to {compare_model(args.run_dir, args.recall_k)}")
