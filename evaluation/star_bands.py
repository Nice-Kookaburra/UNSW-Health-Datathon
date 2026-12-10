"""Evaluate ordered Star Rating bands on saved temporal splits."""

import argparse
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config.settings import FACILITY_COL, QUARTER_COL, TARGETS
from evaluation.binary_benchmark import evaluate_classifier

WEIGHT_POWERS = (0.0, 0.5, 1.0)


def _band_probabilities(model, features, low_band_max):
    probabilities = model.predict_proba(features)
    columns = np.maximum(6 - model.classes_, low_band_max) - low_band_max
    return np.column_stack([
        probabilities[:, columns == index].sum(axis=1) for index in range(6 - low_band_max)
    ])


def _metrics(model, frame, features, target, k, bands, low_band_max):
    probabilities = _band_probabilities(model, features, low_band_max)
    actual = np.maximum(frame[target].to_numpy(dtype=int), low_band_max) - low_band_max
    predicted = probabilities.argmax(axis=1)
    support = np.bincount(actual, minlength=len(bands))
    correct = np.bincount(actual[actual == predicted], minlength=len(bands))
    recall = np.divide(correct, support, out=np.full(len(bands), np.nan), where=support > 0)
    low, predictions, _ = evaluate_classifier(
        frame, target, probabilities[:, 0], k, low_star_max=low_band_max,
    )
    metrics = {
        "accuracy": (actual == predicted).mean(),
        "balanced_accuracy": np.nanmean(recall),
        "band_mae": np.abs(actual - predicted).mean(),
        "quadratic_weighted_kappa": (
            cohen_kappa_score(actual, predicted, labels=range(len(bands)), weights="quadratic")
            if np.unique(np.r_[actual, predicted]).size > 1 else np.nan
        ),
        "low_auprc": low["auprc"], "low_recall_at_k": low["recall_at_k"], "k": k,
    }
    band_metrics = [
        {"band": band, "support": count, "correct": hits, "recall": rate,
         "predicted": int((predicted == index).sum())}
        for index, (band, count, hits, rate) in enumerate(zip(bands, support, correct, recall))
    ]
    predictions = predictions.assign(
        actual_band=np.asarray(bands)[actual], predicted_band=np.asarray(bands)[predicted],
    )
    for index, band in enumerate(bands):
        predictions[f"probability_{band}"] = probabilities[:, index]
    return metrics, band_metrics, predictions


def compare(run_dir, k=10, *, low_band_max=2):
    bands = (f"1–{low_band_max}", *(str(star) for star in range(low_band_max + 1, 6)))
    splits = {
        split: pd.read_csv(run_dir / f"{split}.csv", dtype={FACILITY_COL: "string"})
        for split in ("train", "validation", "test")
    }
    chosen = pd.read_csv(run_dir / "summary.csv").query("selected_model").set_index("target")
    metrics_rows, band_rows, class_counts, predictions = [], [], [], []
    for target in TARGETS:
        frames = {split: frame.dropna(subset=[target]) for split, frame in splits.items()}
        method = chosen.loc[target, "method"]
        bundle = joblib.load(run_dir / target / f"{method}_model.joblib")
        model, imputer, names = bundle["model"], bundle["imputer"], bundle["indicator_names"]
        features, grouped = {}, {}
        for split, frame in frames.items():
            features[split] = imputer.transform(frame[names]) / bundle["rating_max"]
            grouped[split] = np.maximum(frame[target].to_numpy(dtype=int), low_band_max)
            class_counts.extend(
                {"target": target, "split": split, "band": band, "support": int(count)}
                for band, count in zip(
                    bands, np.bincount(grouped[split] - low_band_max, minlength=len(bands)),
                )
            )

        counts = np.bincount(grouped["train"], minlength=6)
        models = {"Original ordinal, grouped predictions": model}
        for power in WEIGHT_POWERS:
            training_weights = (counts.max() / counts[grouped["train"]]) ** power
            models[f"Grouped ordinal, weight power {power:g}"] = deepcopy(model).fit(
                features["train"], 6 - grouped["train"], sample_weight=training_weights,
            )

        validation = {
            variant: _metrics(fit, frames["validation"], features["validation"], target, k, bands, low_band_max)
            for variant, fit in models.items()
        }
        selected = max(
            (variant for variant in models if variant.startswith("Grouped ordinal")),
            key=lambda variant: (
                validation[variant][0]["balanced_accuracy"], -validation[variant][0]["band_mae"],
            ),
        )
        for variant, fit in models.items():
            for split, result in (
                ("validation", validation[variant]),
                ("test", _metrics(fit, frames["test"], features["test"], target, k, bands, low_band_max)),
            ):
                metrics, per_band, frame = result
                keys = {
                    "target": target, "variant": variant, "split": split,
                    "selected_grouped_variant": variant == selected,
                }
                metrics_rows.append({**keys, **metrics})
                band_rows.extend({**keys, **band} for band in per_band)
                predictions.append(frame.assign(**keys))
    output = run_dir / ("star_bands" if low_band_max == 2 else f"star_bands_1_{low_band_max}")
    output.mkdir(exist_ok=True)
    pd.DataFrame(metrics_rows).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(band_rows).to_csv(output / "per_band_metrics.csv", index=False)
    pd.DataFrame(class_counts).to_csv(output / "class_counts.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        output / "predictions.csv", index=False, columns=[
            FACILITY_COL, QUARTER_COL, "target", "split", "variant", "selected_grouped_variant",
            "actual_stars", "actual_band", "predicted_band", "poor_probability",
            *(f"probability_{band}" for band in bands),
        ],
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--recall-k", type=int, default=10)
    parser.add_argument("--low-band-max", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    if args.recall_k < 1:
        parser.error("--recall-k must be positive")
    print(f"Results written to {compare(args.run_dir, args.recall_k, low_band_max=args.low_band_max)}")
