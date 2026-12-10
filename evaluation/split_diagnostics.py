"""Compare saved Approach A splits and check the stability of their learned weights."""

import argparse
from itertools import combinations
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer

from config.settings import CONSTRAINT_CONFIGS, FACILITY_COL, QUARTER_COL, TARGETS
from evaluation.metrics import evaluate_predictions, prediction_frame
from models.ordinal import ConstrainedOrdinalModel


KEYS = [FACILITY_COL, QUARTER_COL]


def _read(path):
    return pd.read_csv(path, dtype={FACILITY_COL: "string"})


def _selected(run):
    return _read(run / "summary.csv").loc[lambda frame: frame["selected_model"]].set_index("target")


def _stability(run, selected):
    train = _read(run / "train.csv")
    windows, weights, correlations = [], [], []
    months = sorted(train[QUARTER_COL].unique())[1:]
    for target, result in selected.iterrows():
        method = result["method"]
        bundle = joblib.load(run / target / f"{method}_model.joblib")
        names = list(bundle["indicator_names"])
        labelled = train.dropna(subset=[target])
        fits = {}
        for end in months:
            window = labelled.loc[labelled[QUARTER_COL].le(end)]
            X = window[names]
            missing = X.columns[X.isna().all()].tolist()
            status = "fitted"
            if missing:
                status = "no training observations for indicators"
            elif window[target].nunique() < 2:
                status = "one training class"
            windows.append({
                "target": target, "method": method, "end": end, "train_n": len(window), "status": status,
                "missing_training_indicators": ", ".join(missing),
            })
            if status != "fitted":
                continue
            model = ConstrainedOrdinalModel(
                names, bundle["model"].domain_mapping, result["regularisation"], **CONSTRAINT_CONFIGS[method],
            )
            model.fit(SimpleImputer(strategy="median").fit_transform(X) / 5, 6 - window[target].to_numpy())
            fits[end] = model.weights_.round(8)
            weights.extend(
                {"target": target, "end": end, "indicator": name, "weight_pct": weight * 100}
                for name, weight in zip(names, model.weights_)
            )
        ranks = [spearmanr(left, right).statistic for left, right in combinations(fits.values(), 2)]
        valid_ranks = pd.Series(ranks, dtype=float)
        correlations.append({
            "target": target, "method": method, "eligible_windows": len(fits),
            "median_pairwise_spearman": valid_ranks.median() if valid_ranks.notna().any() else None,
            "minimum_pairwise_spearman": valid_ranks.min() if valid_ranks.notna().any() else None,
        })
    return windows, weights, correlations


def run(original, larger, output):
    output.mkdir(parents=True, exist_ok=True)
    matched, overfit = [], []
    for design in ("temporal", "facility"):
        old_run = original / f"F1_{design}_mean"
        new_run = larger / f"F1_{design}_mean"
        if design == "temporal":
            for run_dir in (old_run, new_run):
                logistic = _read(run_dir / "binary_logistic" / "test_metrics.csv")
                xgboost = _read(run_dir / "binary_xgboost" / "test_metrics.csv")
                comparison = pd.concat([logistic, xgboost.loc[xgboost["model"].eq("XGBoost")]], ignore_index=True)
                comparison.sort_values(["target", "model"]).to_csv(
                    run_dir / "binary_xgboost" / "model_comparison.csv", index=False,
                )
        old_selected, new_selected = _selected(old_run), _selected(new_run)
        for target in TARGETS:
            old, new = old_selected.loc[target], new_selected.loc[target]
            old_predictions = _read(old_run / target / f"{old['method']}_predictions.csv")
            new_predictions = _read(new_run / target / f"{new['method']}_predictions.csv")
            pair = old_predictions.merge(new_predictions, on=[*KEYS, "actual_stars"], validate="one_to_one",
                                         suffixes=("_original", "_larger"))
            if pair.empty:
                raise ValueError(f"No common holdout rows for {design}, {target}")
            matched.append({
                "design": design, "target": target, "matched_n": len(pair),
                "matched_facilities": pair[FACILITY_COL].nunique(),
                **{
                    f"{label}_{metric}": (pair["actual_stars"] - pair[f"{column}_{label}"]).abs().mean()
                    for label in ("original", "larger")
                    for column, metric in (("expected_stars", "expected_mae"), ("predicted_stars", "mae"))
                },
            })
            if design == "temporal":
                bundle = joblib.load(new_run / target / f"{new['method']}_model.joblib")
                for split in ("train", "validation", "test"):
                    frame = _read(new_run / f"{split}.csv").dropna(subset=[target])
                    X = bundle["imputer"].transform(frame[bundle["indicator_names"]]) / bundle["rating_max"]
                    predictions = prediction_frame(bundle["model"], X, frame, target)
                    metrics, _ = evaluate_predictions(predictions, bundle["model"])
                    overfit.append({"target": target, "split": split, **metrics})
    windows, weights, correlations = _stability(original / "F1_temporal_mean", _selected(original / "F1_temporal_mean"))
    for filename, rows in (
        ("matched_splits", matched), ("overfitting", overfit),
        ("stability_windows", windows), ("stability_weights", weights), ("stability_correlations", correlations),
    ):
        pd.DataFrame(rows).to_csv(output / f"{filename}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("results/f1"))
    args = parser.parse_args()
    run(args.run_root, args.run_root / "split_70_15_15", args.run_root / "split_diagnostics")
