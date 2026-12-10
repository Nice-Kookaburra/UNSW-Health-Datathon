"""Evaluate fixed RBSM weights on observed Star Ratings through April 2026."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from config.settings import (
    CONSTRAINT_CONFIGS, DATA_PATH, DATE_COL, DOMAIN_MAPPING, FACILITY_COL,
    FEATURE_CONFIGS, QUARTER_COL, RANDOM_SEED, REGULARISATION_VALUES, RESULTS_DIR, TARGETS,
    WEIGHT_LOSS_INDICATORS,
)
from evaluation.metrics import evaluate_predictions, prediction_frame
from models.ordinal import ConstrainedOrdinalModel
from preprocessing.dataset import build_quarterly_dataset, load_monthly_data
from rbsm.scoring import calculate_risk_score, equal_indicator_weights

HOLDOUT = pd.Timestamp("2026-04-01")
PREVIOUS = "previous_stars"
PRIMARY = "C1 F0"
WEIGHT_LOSS_SPLIT = "April weight-loss matched"
F1_FALLBACK_REGULARISATION = 0.01


def _variants(features):
    names = FEATURE_CONFIGS[features]
    nonclinical = tuple(name for name in names if DOMAIN_MAPPING[name] != "Clinical")
    return {
        f"Equal {features}": (names, {"fixed_weights": equal_indicator_weights(names)}),
        f"C0 {features}": (names, CONSTRAINT_CONFIGS["C0"]),
        f"C1 {features} without Clinical": (nonclinical, CONSTRAINT_CONFIGS["C1"]),
        PRIMARY: (FEATURE_CONFIGS["F0"], CONSTRAINT_CONFIGS["C1"]),
        "C1 F1": (FEATURE_CONFIGS["F1"], CONSTRAINT_CONFIGS["C1"]),
    }


def _fit(frame, target, names, options, regularisation, *, strategy="median", domains=DOMAIN_MAPPING):
    training = frame.loc[frame[target].notna()]
    features = training[list(names)]
    if features.isna().all().any():
        raise ValueError(f"{target}: no training observations for {features.columns[features.isna().all()].tolist()}")
    imputer = SimpleImputer(strategy=strategy, fill_value=0 if strategy == "constant" else None)
    X = imputer.fit_transform(features) / 5
    model = ConstrainedOrdinalModel(names, domains, regularisation, **options)
    model.fit(X, 6 - training[target].to_numpy(dtype=int))
    return model, imputer


def _select(development, target, names, options, *, fallback=None, **fit_options):
    quarters = sorted(development[QUARTER_COL].unique())
    folds = [
        (quarter, development.loc[development[QUARTER_COL] < quarter],
         development.loc[development[QUARTER_COL] == quarter].dropna(subset=[target]))
        for quarter in quarters[2:]
    ]
    rows, fits = [], {}
    for strength in REGULARISATION_VALUES:
        for quarter, train, validation in folds:
            if train[target].nunique() < 2 or validation.empty:
                continue
            if fallback is not None and train.loc[train[target].notna(), list(names)].isna().all().any():
                continue
            model, imputer = _fit(train, target, names, options, strength, **fit_options)
            X = imputer.transform(validation[list(names)]) / 5
            mae = np.abs(validation[target].to_numpy() - model.predict_expected_stars(X)).mean()
            fits[strength, quarter] = model
            rows.append({
                "validation_quarter": quarter, "regularisation": strength,
                "train_facilities": train[FACILITY_COL].nunique(), "validation_n": len(validation),
                "expected_mae": mae,
            })
    if not rows:
        if fallback is not None:
            return fallback, pd.DataFrame(columns=[
                "validation_quarter", "regularisation", "train_facilities", "validation_n",
                "expected_mae", "selected",
            ]), {}
        raise ValueError(f"{target}: no eligible rolling validation quarters")
    validation = pd.DataFrame(rows)
    selected = validation.groupby("regularisation")["expected_mae"].mean().idxmin()
    validation["selected"] = validation["regularisation"].eq(selected)
    return selected, validation, {quarter: fit for (strength, quarter), fit in fits.items() if strength == selected}


def _weight_rows(model):
    return pd.DataFrame({
        "indicator": model.indicator_names,
        "domain": [DOMAIN_MAPPING[name] for name in model.indicator_names],
        "weight_pct": 100 * model.weights_,
    })


def _evaluate(model, imputer, test, target, names, k):
    observed = test[list(names)]
    imputed = imputer.transform(observed)
    forecast = prediction_frame(model, imputed / 5, test, target)
    metrics, _ = evaluate_predictions(forecast, model, k)
    forecast[PREVIOUS] = test[PREVIOUS].to_numpy()
    forecast["risk_score"] = [calculate_risk_score(row, model.weights_)["risk_score"] for row in imputed]
    forecast["imputed_indicators"] = observed.isna().sum(axis=1).to_numpy()
    forecast["observed_weight_pct"] = 100 * (observed.notna().to_numpy() @ model.weights_)
    paired = forecast.dropna(subset=[PREVIOUS])
    metrics.update(
        previous_rating_n=len(paired),
        previous_rating_mae=(paired["actual_stars"] - paired[PREVIOUS]).abs().mean(),
        expected_mae_on_previous_rating_rows=(paired["actual_stars"] - paired["expected_stars"]).abs().mean(),
    )
    return metrics, forecast


def run(data_path, output, k=10, *, features="F0"):
    monthly = load_monthly_data(data_path)
    monthly = monthly.loc[monthly[DATE_COL] <= HOLDOUT.to_period("M")]
    quarterly = build_quarterly_dataset(monthly, FEATURE_CONFIGS["F1"])
    development = quarterly.loc[quarterly[QUARTER_COL] < HOLDOUT]
    april = quarterly.loc[quarterly[QUARTER_COL] == HOLDOUT]
    if development.empty or april.empty:
        raise ValueError("Observed snapshots before and in April 2026 are required")
    prior = monthly.loc[monthly[DATE_COL].eq(HOLDOUT.to_period("M") - 3)].set_index(FACILITY_COL)
    _, held_out = train_test_split(
        sorted(development[FACILITY_COL].unique()), test_size=0.20, random_state=RANDOM_SEED,
    )
    splits = {
        "April temporal": (development, april),
        "April unseen facilities": (
            development.loc[~development[FACILITY_COL].isin(held_out)],
            april.loc[april[FACILITY_COL].isin(held_out)],
        ),
    }
    weight_loss_train = development.dropna(subset=list(WEIGHT_LOSS_INDICATORS))
    splits[WEIGHT_LOSS_SPLIT] = (weight_loss_train, april)
    metrics, validation, forecasts, weights, fold_weights = [], [], [], [], []
    bundles = {}
    variants = _variants(features)
    primary = f"C1 {features}"
    equal = f"Equal {features}"
    comparisons = {
        "April temporal": (equal, f"C0 {features}", primary, f"{primary} without Clinical"),
        "April unseen facilities": (equal, primary),
        WEIGHT_LOSS_SPLIT: (PRIMARY, "C1 F1"),
    }
    for split, (train, holdout) in splits.items():
        for target in TARGETS:
            test = holdout.dropna(subset=[target]).copy()
            if test.empty:
                raise ValueError(f"{split}, {target}: no observed April ratings")
            test[PREVIOUS] = test[FACILITY_COL].map(prior[target])
            for variant in comparisons[split]:
                names, options = variants[variant]
                keys = {"split": split, "target": target, "variant": variant}
                rolling_models = {}
                if split == WEIGHT_LOSS_SPLIT:
                    strength = bundles[target]["model"].regularisation
                else:
                    fallback = F1_FALLBACK_REGULARISATION if features == "F1" else None
                    strength, selection, rolling_models = _select(train, target, names, options, fallback=fallback)
                    validation.append(selection.assign(**keys))
                model, imputer = _fit(train, target, names, options, strength)
                scores, predictions = _evaluate(model, imputer, test, target, names, k)
                metrics.append({
                    **keys, "regularisation": strength, "scale": model.scale_,
                    "rolling_folds": len(rolling_models),
                    "train_n": int(train[target].notna().sum()), **scores,
                })
                forecasts.append(predictions.assign(**keys))
                weights.append(_weight_rows(model).assign(**keys))
                if variant == primary:
                    fold_weights.extend(
                        _weight_rows(fit).assign(**keys, validation_quarter=quarter, scale=fit.scale_)
                        for quarter, fit in rolling_models.items()
                    )
                    if split == "April temporal":
                        bundles[target] = {
                            "model": model, "imputer": imputer, "indicator_names": names, "rating_max": 5,
                        }

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output / "april_metrics.csv", index=False)
    pd.concat(validation, ignore_index=True).to_csv(output / "rolling_validation.csv", index=False)
    forecast_table = pd.concat(forecasts, ignore_index=True)
    forecast_table.to_csv(output / "april_scores_and_predictions.csv", index=False)
    overall = forecast_table.loc[
        forecast_table["split"].eq("April temporal") & forecast_table["target"].eq("Overall_Rating"),
    ]
    equal_scores = overall.loc[overall["variant"].eq(equal)].set_index(FACILITY_COL)["risk_score"]
    score_table = overall.loc[overall["variant"].eq(primary), [
        FACILITY_COL, QUARTER_COL, "risk_score", "expected_stars", "predicted_stars", "actual_stars",
        "imputed_indicators", "observed_weight_pct",
    ]].rename(columns={"risk_score": "weighted_risk_score"})
    score_table["equal_weight_risk_score"] = score_table[FACILITY_COL].map(equal_scores)
    score_table.sort_values(["weighted_risk_score", FACILITY_COL], ascending=[False, True]).to_csv(
        output / "overall_risk_scores.csv", index=False,
    )
    weight_table = pd.concat(weights, ignore_index=True)
    weight_table.to_csv(output / "all_weights.csv", index=False)
    rolling_weights = pd.concat(fold_weights, ignore_index=True) if fold_weights else pd.DataFrame(
        columns=[*weight_table.columns, "validation_quarter", "scale"],
    )
    rolling_weights.to_csv(output / "rolling_weights.csv", index=False)
    submission_weights = weight_table.loc[
        weight_table["split"].eq("April temporal") & weight_table["variant"].eq(primary),
    ].pivot(index=["domain", "indicator"], columns="target", values="weight_pct")
    submission_weights[TARGETS].to_csv(output / "fixed_weights_pct.csv")
    joblib.dump(bundles, output / "fixed_ordinal_models.joblib")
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
    output = args.output_dir or (
        RESULTS_DIR / "f1" / "competition_weights" if args.features == "F1"
        else RESULTS_DIR / "competition_weights"
    )
    print(f"Results written to {run(args.data, output, args.recall_k, features=args.features)}")
