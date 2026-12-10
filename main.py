"""Train and evaluate Approach A on historical monthly RBSM indicators."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer

from config.settings import (
    CONSTRAINT_CONFIGS, DATA_PATH, DATE_COL, DOMAIN_MAPPING, FACILITY_COL,
    FACILITY_TRAIN_FRACTION, FEATURE_CONFIGS, REGULARISATION_VALUES, RESULTS_DIR,
    TARGET_MONTHS, TARGETS, TEST_START, VALIDATION_START,
)
from evaluation.metrics import evaluate_predictions, prediction_frame
from guardrails.data_quality import check_data_quality
from models.ordinal import ConstrainedOrdinalModel
from preprocessing.dataset import AGGREGATIONS, build_quarterly_dataset, load_monthly_data
from preprocessing.splits import facility_split, temporal_split
from rbsm.explanations import explain_risk_score
from rbsm.scoring import equal_domain_weights, equal_indicator_weights


def _method_options(names, without_clinical):
    fixed = {
        "Equal_Indicator": equal_indicator_weights(names),
        "Equal_Domain": equal_domain_weights(names, DOMAIN_MAPPING),
    }
    methods = {name: {"fixed_weights": weights} for name, weights in fixed.items()}
    methods.update({
        name: config for name, config in CONSTRAINT_CONFIGS.items()
        if not (without_clinical and config["domain_limits"])
    })
    return methods


def _fit_methods(names, X, y, validation, X_validation, target, recall_k, methods):
    fitted = {}
    validation_rows = []
    for method, options in methods.items():
        candidates = []
        for regularisation in REGULARISATION_VALUES:
            model = ConstrainedOrdinalModel(names, DOMAIN_MAPPING, regularisation, **options)
            model.fit(X, y)
            predictions = prediction_frame(model, X_validation, validation, target)
            metrics, _ = evaluate_predictions(predictions, model, recall_k)
            row = {
                "method": method, "regularisation": regularisation,
                "scale": model.scale_, "identifiable_weights": model.scale_ > 1e-6,
                **metrics,
            }
            candidates.append((row, model))
        best = min(candidates, key=lambda candidate: candidate[0]["expected_mae"])
        fitted[method] = best[1]
        validation_rows.extend({
            **row, "selected_regularisation": model is best[1],
        } for row, model in candidates)
    learned = [
        row for row in validation_rows
        if row["selected_regularisation"] and row["identifiable_weights"]
        and row["method"] in CONSTRAINT_CONFIGS
    ]
    selected = min(learned, key=lambda row: row["expected_mae"])["method"] if learned else None
    for row in validation_rows:
        row["selected_model"] = row["method"] == selected and row["selected_regularisation"]
    return fitted, pd.DataFrame(validation_rows), selected


def _weight_table(method, model):
    return pd.DataFrame({
        "method": method, "indicator": model.indicator_names,
        "domain": [model.domain_mapping[name] for name in model.indicator_names],
        "weight": model.weights_, "weight_pct": 100 * model.weights_,
        "identifiable_weights": model.scale_ > 1e-6,
    })


def _export_monthly_scores(monthly, model, output):
    names = model.indicator_names
    scores, indicators, domains = [], [], []
    for facility, month, *ratings in monthly[[FACILITY_COL, DATE_COL, *names]].itertuples(
        index=False, name=None,
    ):
        keys = {FACILITY_COL: facility, DATE_COL: str(month)}
        quality = check_data_quality(ratings, model.weights_)
        row = {**keys, **quality, "risk_score": None}
        if quality["complete"]:
            explanation = explain_risk_score(names, ratings, model.weights_, model.domain_mapping)
            indicator_summary = explanation["indicator_summary"].assign(**keys)
            row["risk_score"] = indicator_summary["risk_contribution"].sum()
            indicators.append(indicator_summary)
            domains.append(explanation["domain_summary"].assign(**keys))
        scores.append(row)
    pd.DataFrame(scores).to_csv(output / "monthly_risk_scores.csv", index=False)
    for frames, filename, columns in (
        (indicators, "indicator_contributions.csv",
         ["indicator", "rating", "weight", "domain", "weight_pct", "risk_contribution"]),
        (domains, "domain_contributions.csv", ["domain", "weight_pct", "risk_contribution"]),
    ):
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=[FACILITY_COL, DATE_COL, *columns],
        )
        frame.to_csv(output / filename, index=False)


def _prepare_target(target, names, splits):
    train, validation, test = (part.dropna(subset=[target]) for part in splits)
    if any(part.empty for part in (train, validation, test)):
        raise ValueError(f"{target}: labels are required in all three splits")
    missing = train[names].columns[train[names].isna().all()].tolist()
    if missing:
        raise ValueError(f"{target}: indicators entirely missing in training: {missing}")

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(train[names]) / 5
    X_validation = imputer.transform(validation[names]) / 5
    return imputer, X, 6 - train[target].to_numpy(dtype=int), validation, X_validation, test


def _run_target(target, names, monthly, splits, output, options):
    imputer, X, y, validation, X_validation, test = _prepare_target(target, names, splits)
    models, validation_metrics, selected = _fit_methods(
        names, X, y, validation, X_validation, target, options.recall_k,
        _method_options(names, options.without_clinical),
    )
    output.mkdir(parents=True, exist_ok=True)
    validation_metrics.to_csv(output / "validation_metrics.csv", index=False)
    X_test = imputer.transform(test[names]) / 5
    test_rows, weights = [], []
    for method, model in models.items():
        predictions = prediction_frame(model, X_test, test, target)
        metrics, quarterly_recall = evaluate_predictions(predictions, model, options.recall_k)
        table = _weight_table(method, model)
        weights.append(table)
        test_rows.append({
            "method": method, "regularisation": model.regularisation, "scale": model.scale_,
            "selected_model": method == selected, **metrics,
        })
        table.to_csv(output / f"{method}_weights.csv", index=False)
        predictions.to_csv(output / f"{method}_predictions.csv", index=False)
        quarterly_recall.to_csv(output / f"{method}_quarterly_recall.csv", index=False)
        joblib.dump(
            {"model": model, "imputer": imputer, "indicator_names": names, "rating_max": 5},
            output / f"{method}_model.joblib",
        )
    pd.concat(weights, ignore_index=True).to_csv(output / "all_weights.csv", index=False)
    test_metrics = pd.DataFrame(test_rows)
    test_metrics.to_csv(output / "test_metrics.csv", index=False)
    if selected:
        _weight_table(selected, models[selected]).to_csv(output / "selected_weights.csv", index=False)
        _export_monthly_scores(monthly, models[selected], output)
    else:
        # A rerun in the same directory must not expose stale operational weights.
        for filename in (
            "selected_weights.csv", "monthly_risk_scores.csv",
            "indicator_contributions.csv", "domain_contributions.csv",
        ):
            (output / filename).unlink(missing_ok=True)
        print(f"{target}: no learned model had a usable predictive scale")
    best_validation = validation_metrics.loc[
        validation_metrics["selected_regularisation"], ["method", "expected_mae"],
    ].rename(columns={"expected_mae": "validation_expected_mae"})
    return (
        test_metrics.merge(best_validation, on="method").assign(target=target),
        models[selected].weights_ if selected else None,
    )


def _compare_target_weights(names, splits, selected_weights, summary, output, recall_k):
    """Compare independently learned weights with weight vectors reused across targets."""
    matrix = pd.DataFrame({
        "indicator": names, "domain": [DOMAIN_MAPPING[name] for name in names],
    })
    for target, weights in selected_weights.items():
        matrix[target] = weights * 100 if weights is not None else float("nan")
    matrix.to_csv(output / "target_weight_matrix_pct.csv", index=False)

    overall, *subcategories = TARGETS
    reference_weights = selected_weights[overall]
    comparisons = {
        target: ("Shared_Overall_Weights", reference_weights)
        for target in subcategories if reference_weights is not None
    }
    if all(selected_weights[target] is not None for target in subcategories):
        blend = sum(selected_weights[target] for target in subcategories) / len(subcategories)
        comparisons[overall] = ("Equal_Subcategory_Blend", blend)
    rows = []
    for target, (method, weights) in comparisons.items():
        imputer, X, y, validation, X_validation, test = _prepare_target(target, names, splits)
        models, val, _ = _fit_methods(
            names, X, y, validation, X_validation, target, recall_k,
            {method: {"fixed_weights": weights}},
        )
        model = models[method]
        predictions = prediction_frame(model, imputer.transform(test[names]) / 5, test, target)
        metrics, quarterly_recall = evaluate_predictions(predictions, model, recall_k)
        rows.append({
            "target": target, "method": method, "selected_model": False,
            "regularisation": model.regularisation, "scale": model.scale_,
            "validation_expected_mae": val.loc[val["selected_regularisation"], "expected_mae"].item(),
            **metrics,
        })
        target_output = output / target
        _weight_table(method, model).to_csv(target_output / f"{method}_weights.csv", index=False)
        predictions.to_csv(target_output / f"{method}_predictions.csv", index=False)
        quarterly_recall.to_csv(target_output / f"{method}_quarterly_recall.csv", index=False)
    pd.concat([
        summary.loc[summary["selected_model"]],
        pd.DataFrame(rows, columns=summary.columns),
    ], ignore_index=True).sort_values(["target", "selected_model"], ascending=[True, False]).to_csv(
        output / "target_weight_comparison.csv", index=False,
    )


def run(options):
    names = [
        name for name in FEATURE_CONFIGS[options.features]
        if not (options.without_clinical and DOMAIN_MAPPING[name] == "Clinical")
    ]
    if options.without_clinical:
        print("Clinical ablation will compare both baselines, C0 and C1.")
    csv_path = options.data
    if csv_path is None:
        root_csv = DATA_PATH.parent.parent / DATA_PATH.name
        csv_path = DATA_PATH if DATA_PATH.is_file() else root_csv
    monthly = load_monthly_data(csv_path)
    quarterly = build_quarterly_dataset(monthly, names, options.aggregation, options.target_months)
    splits = (
        temporal_split(quarterly, options.validation_start, options.test_start)
        if options.split == "temporal"
        else facility_split(quarterly, train_fraction=options.facility_train_fraction)
    )
    run_name = f"{options.features}_{options.split}_{options.aggregation}"
    if options.without_clinical:
        run_name += "_without_clinical"
    output = options.output_dir / run_name
    output.mkdir(parents=True, exist_ok=True)
    quarterly.to_csv(output / "quarterly_dataset.csv", index=False)
    for name, frame in zip(("train", "validation", "test"), splits):
        frame.to_csv(output / f"{name}.csv", index=False)
    targets = TARGETS if options.target == "all" else [options.target]
    runs = {
        target: _run_target(target, names, monthly, splits, output / target, options)
        for target in targets
    }
    summary = pd.concat([metrics for metrics, _ in runs.values()], ignore_index=True)
    summary.to_csv(output / "summary.csv", index=False)
    if options.target == "all":
        selected_weights = {target: weights for target, (_, weights) in runs.items()}
        _compare_target_weights(names, splits, selected_weights, summary, output, options.recall_k)
    print(f"Results written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to final_wide.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--features", choices=FEATURE_CONFIGS, default="F0")
    parser.add_argument("--split", choices=("temporal", "facility"), default="temporal")
    parser.add_argument("--aggregation", choices=AGGREGATIONS, default="mean")
    parser.add_argument("--target", choices=[*TARGETS, "all"], default=TARGETS[0])
    parser.add_argument("--target-months", type=int, nargs="+", default=TARGET_MONTHS)
    parser.add_argument("--validation-start", default=VALIDATION_START)
    parser.add_argument("--test-start", default=TEST_START)
    parser.add_argument(
        "--facility-train-fraction", type=float, default=FACILITY_TRAIN_FRACTION,
        help="Fraction of facilities for training. Split the rest evenly between validation and test.",
    )
    parser.add_argument("--recall-k", type=int, default=10)
    parser.add_argument("--without-clinical", action="store_true")
    options = parser.parse_args()
    if options.recall_k < 1:
        parser.error("--recall-k must be positive")
    try:
        run(options)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
