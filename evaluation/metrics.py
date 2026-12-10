import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, cohen_kappa_score,
    mean_absolute_error, mean_squared_error,
)

from config.settings import FACILITY_COL, QUARTER_COL


def prediction_frame(model, X, observations, target):
    probabilities = model.predict_proba(X)
    stars = 6 - model.classes_
    frame = observations[[FACILITY_COL, QUARTER_COL]].reset_index(drop=True)
    frame["actual_stars"] = observations[target].to_numpy(dtype=int)
    frame["predicted_stars"] = stars[probabilities.argmax(axis=1)]
    frame["expected_stars"] = probabilities @ stars
    frame["poor_probability"] = probabilities[:, stars <= 2].sum(axis=1)
    for star in range(1, 6):
        frame[f"probability_{star}_stars"] = probabilities[:, stars == star].sum(axis=1)
    return frame


def recall_at_k_by_quarter(predictions, k=10, *, low_star_max=2):
    if k < 1:
        raise ValueError("Recall@K requires a positive K")
    rows = []
    for quarter, group in predictions.groupby(QUARTER_COL):
        # Binary models provide only a poor-outcome probability.
        tie_breaks = ["expected_stars"] if "expected_stars" in group else []
        ranked = group.sort_values(
            ["poor_probability", *tie_breaks, FACILITY_COL],
            ascending=[False, *([True] * len(tie_breaks)), True],
        )
        low = ranked["actual_stars"].le(low_star_max)
        positives = int(low.sum())
        hits = int(low.head(k).sum())
        rows.append({
            QUARTER_COL: quarter, "n": len(group), "poor_count": positives,
            "k": min(len(group), k), "recall_at_k": hits / positives if positives else np.nan,
        })
    return pd.DataFrame(rows, columns=[QUARTER_COL, "n", "poor_count", "k", "recall_at_k"])


def _metrics(y_stars, predicted, expected, poor_probability):
    poor_actual = y_stars <= 2
    kappa = np.nan
    if np.unique(np.r_[y_stars, predicted]).size > 1:
        kappa = cohen_kappa_score(y_stars, predicted, labels=range(1, 6), weights="quadratic")
    return {
        "n": len(y_stars),
        "poor_count": int(poor_actual.sum()),
        "mae": mean_absolute_error(y_stars, predicted),
        "expected_mae": mean_absolute_error(y_stars, expected),
        "rmse": np.sqrt(mean_squared_error(y_stars, predicted)),
        "accuracy": accuracy_score(y_stars, predicted),
        "quadratic_weighted_kappa": kappa,
        "auprc": average_precision_score(poor_actual, poor_probability)
        if poor_actual.any() and not poor_actual.all() else np.nan,
        "brier_score": brier_score_loss(poor_actual, poor_probability),
    }


def evaluate_model(model, X, y_stars):
    probabilities = model.predict_proba(X)
    stars = 6 - model.classes_
    return _metrics(
        np.asarray(y_stars), stars[probabilities.argmax(axis=1)], probabilities @ stars,
        probabilities[:, stars <= 2].sum(axis=1),
    )


def evaluate_predictions(predictions, model, k=10):
    metrics = _metrics(
        predictions["actual_stars"].to_numpy(), predictions["predicted_stars"].to_numpy(),
        predictions["expected_stars"].to_numpy(), predictions["poor_probability"].to_numpy(),
    )
    quarterly_recall = recall_at_k_by_quarter(predictions, k)
    metrics["recall_at_k"] = quarterly_recall["recall_at_k"].mean()
    metrics["recall_k"] = k
    metrics["unseen_star_count"] = int(
        (~predictions["actual_stars"].isin(6 - model.classes_)).sum()
    )
    return metrics, quarterly_recall
