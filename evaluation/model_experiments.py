"""Run the datathon weighting experiments, optionally including copied ratings."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score
from sklearn.model_selection import train_test_split

from config.settings import (
    CONSTRAINT_CONFIGS, DATA_PATH, DATE_COL, DOMAIN_MAPPING, FACILITY_COL, FEATURE_CONFIGS,
    QUARTER_COL, RESULTS_DIR, TARGET_MONTHS, TARGETS,
)
from evaluation.competition_weights import F1_FALLBACK_REGULARISATION, HOLDOUT, PREVIOUS, _fit, _select
from evaluation.metrics import evaluate_predictions, prediction_frame
from preprocessing.dataset import build_quarterly_dataset, load_monthly_data
from rbsm.scoring import equal_domain_weights, equal_indicator_weights

KEYS = [FACILITY_COL, QUARTER_COL]
SEEDS = (7, 19, 42, 73, 101)
COPIED_HOLDOUT = pd.Timestamp("2026-10-01")
LEARNED = CONSTRAINT_CONFIGS["C0"]
LAGGED_STAR = "Previous-quarter rating (reversed)"


def _panel(monthly, names, trends, include_copied=False):
    target_months = tuple(range(1, 13)) if include_copied else TARGET_MONTHS
    panel = build_quarterly_dataset(monthly, names, target_months=target_months)
    if include_copied:
        dates = panel[QUARTER_COL]
        panel = panel.loc[dates.dt.month.isin(TARGET_MONTHS) | dates.gt(HOLDOUT)].copy()
    keys = panel[KEYS]
    indexed = monthly.set_index([FACILITY_COL, DATE_COL])
    quarter = keys[QUARTER_COL].dt.to_period("M")
    monthly_rows = [
        indexed.reindex(pd.MultiIndex.from_arrays([keys[FACILITY_COL], quarter - lag]))
        for lag in (1, 2, 3)
    ]
    for lag, rows in enumerate(monthly_rows, 1):
        panel[[f"{name} month -{lag}" for name in names]] = rows[list(names)].to_numpy()
    prior = monthly_rows[-1]
    for target in TARGETS:
        panel[f"{PREVIOUS}_{target}"] = prior[target].to_numpy()

    # OLS slope over the three months, using two or more actual observations.
    # Convert a slope of -5 to +5 risk points/month to the model's 0–5 scale.
    values = np.stack([rows[list(names)].to_numpy() for rows in reversed(monthly_rows)])
    observed = np.isfinite(values)
    time = np.arange(3, dtype=float)[:, None, None]
    count = observed.sum(axis=0)
    mean_time = (time * observed).sum(axis=0) / np.maximum(count, 1)
    centred = (time - mean_time) * observed
    denominator = np.square(centred).sum(axis=0)
    slope = np.divide(
        (centred * np.nan_to_num(values)).sum(axis=0), denominator,
        where=count >= 2, out=np.full_like(denominator, np.nan),
    )
    panel[list(trends)] = np.clip((slope + 5) / 2, 0, 5)
    return panel


def _event_metrics(forecast, previous, k):
    """Compare the two definitions using the same test homes and probability model."""
    prior = np.asarray(previous)
    valid = np.isfinite(prior)
    frame = forecast.loc[valid].copy()
    prior = prior[valid]
    if frame.empty:
        return []
    probabilities = frame[[f"probability_{star}_stars" for star in range(1, 6)]].to_numpy()
    actual = frame["actual_stars"].to_numpy()
    definitions = {
        "Below 3 stars": (actual < 3, frame["poor_probability"].to_numpy()),
        "Drop from previous quarter": (
            actual < prior, (probabilities * (np.arange(1, 6) < prior[:, None])).sum(axis=1),
        ),
    }
    rows = []
    for definition, (events, scores) in definitions.items():
        # Expected star rating provides the same secondary ranking used by the primary metrics.
        ranked = frame.assign(event=events, score=scores).sort_values(
            ["score", "expected_stars", FACILITY_COL], ascending=[False, True, True],
        )
        positives = int(events.sum())
        rows.append({
            "definition": definition, "n": len(frame), "positives": positives,
            "auprc": average_precision_score(events, scores) if 0 < positives < len(frame) else np.nan,
            "recall_at_k": ranked.head(k)["event"].sum() / positives if positives else np.nan,
        })
    return rows


def _weight_similarity(first, second):
    left, right = first.align(second, join="inner")
    left, right = left.round(8), right.round(8)
    rho = spearmanr(left, right).statistic if left.nunique() > 1 and right.nunique() > 1 else np.nan
    a, b = left.nlargest(5).index, right.nlargest(5).index
    return rho, len(a.intersection(b))


def _run_fit(train, test, target, names, options, k, fit_options, strength=None, tuning_end=None, fallback=None):
    if train[target].nunique() < 2:
        return {"status": "one training class", "n": len(test), "train_n": int(train[target].count())}, None, None
    labelled = train.loc[train[target].notna()]
    if fallback is not None:
        missing = labelled[list(names)].isna().all()
        if missing.any():
            return {
                "status": "no training observations for indicators", "n": len(test), "train_n": len(labelled),
                "missing_training_indicators": ", ".join(missing.index[missing]),
            }, None, None
    rolling_folds = None
    if strength is None:
        tuning = train if tuning_end is None else train.loc[train[QUARTER_COL].le(tuning_end)]
        strength, _, fits = _select(tuning, target, names, options, fallback=fallback, **fit_options)
        rolling_folds = len(fits)
    model, imputer = _fit(train, target, names, options, strength, **fit_options)
    forecast = prediction_frame(model, imputer.transform(test[list(names)]) / 5, test, target)
    scores, _ = evaluate_predictions(forecast, model, k)
    return {
        "status": "fitted", "regularisation": strength, "train_n": int(train[target].count()),
        "rolling_folds": rolling_folds,
        "train_facilities": train.loc[train[target].notna(), FACILITY_COL].nunique(),
        "complete_test_rows": int(test[list(names)].notna().all(axis=1).sum()),
        "scale": model.scale_, **scores,
    }, pd.Series(model.weights_, index=names, name="weight"), forecast


def _verify_copies(monthly):
    original = monthly.loc[monthly[DATE_COL].eq(HOLDOUT.to_period("M"))].set_index(FACILITY_COL)
    copied = monthly.loc[monthly[DATE_COL].gt(HOLDOUT.to_period("M"))]
    expected = original[TARGETS].reindex(copied[FACILITY_COL])
    mismatches = copied[TARGETS].notna() & copied[TARGETS].ne(expected.to_numpy())
    if mismatches.any().any():
        raise ValueError("A post-April label differs from April for the same facility")


def run(data_path, output, k=10, *, include_copied=False, matched_training=None, features="F0"):
    base_names = FEATURE_CONFIGS[features]
    trends = tuple(f"{name} trend" for name in base_names)
    domains = {
        **DOMAIN_MAPPING, LAGGED_STAR: "Previous rating",
        **dict(zip(trends, (DOMAIN_MAPPING[name] for name in base_names))),
    }
    equal = {"fixed_weights": equal_indicator_weights(base_names)}
    fallback = F1_FALLBACK_REGULARISATION if features == "F1" else None
    copied_holdout = include_copied or matched_training is not None
    test_date = COPIED_HOLDOUT if copied_holdout else HOLDOUT
    tuning_end = HOLDOUT if matched_training is not None else None
    monthly = load_monthly_data(data_path)
    monthly = monthly.loc[monthly[DATE_COL] <= test_date.to_period("M")]
    if copied_holdout:
        _verify_copies(monthly)
    panel = _panel(monthly, base_names, trends, copied_holdout)
    development = panel.loc[panel[QUARTER_COL] < test_date]
    if matched_training == "observed":
        development = development.loc[development[QUARTER_COL].le(HOLDOUT)]
    test_panel = panel.loc[panel[QUARTER_COL] == test_date]
    if development[QUARTER_COL].nunique() < 3 or test_panel.empty:
        raise ValueError(f"At least three earlier snapshots and labels for {test_date:%Y-%m} are required")
    random_mask = np.random.default_rng(42).random((len(test_panel), len(base_names))) < 0.10
    masked_test = {
        "10% random cells missing": test_panel.assign(
            **test_panel[list(base_names)].mask(random_mask).to_dict("series"),
        ),
        "Falls and Pressure Injury missing": test_panel.assign(**{"Falls": np.nan, "Pressure Injury": np.nan}),
    }
    metrics, weights, similarities, events, manifest = [], [], [], [], []

    def evaluate(experiment, variant, target, train, test, *, names=base_names, options=LEARNED,
                 strategy="median", strength=None, seed=None):
        names = tuple(names)
        keys = {"experiment": experiment, "variant": variant, "target": target, "seed": seed}
        test = test.dropna(subset=[target])
        scores, fit_weights, forecast = _run_fit(
            train, test, target, names, options, k,
            {"strategy": strategy, "domains": domains}, strength, tuning_end, fallback,
        )
        metrics.append({**keys, **scores})
        if fit_weights is not None:
            weights.extend(
                {**keys, "indicator": name, "domain": domains[name], "weight_pct": weight * 100}
                for name, weight in fit_weights.items()
            )
        return scores, fit_weights, forecast

    def compare_weights(experiment, target, left_label, right_label, first, second, seed=None):
        if first is not None and second is not None:
            rho, overlap = _weight_similarity(first, second)
            similarities.append({
                "experiment": experiment, "target": target, "first": left_label, "second": right_label,
                "seed": seed, "spearman": rho, "top_5_overlap": overlap,
            })

    strengths, final_weights = {}, {}
    training_dates = sorted(development[QUARTER_COL].unique())
    for target in TARGETS:
        evaluate("E1", "Equal indicator", target, development, test_panel, options=equal)
        scores, final_weights[target], forecast = evaluate("E2", "C0 learned", target, development, test_panel)
        strengths[target] = scores.get("regularisation")
        evaluate("E2", "C1 capped", target, development, test_panel, options=CONSTRAINT_CONFIGS["C1"])
        equal_domains = equal_domain_weights(base_names, DOMAIN_MAPPING)
        evaluate("E6", "Equal domain and equal within domain", target, development, test_panel,
                 options={"fixed_weights": equal_domains})
        evaluate("E6", "Equal domain and learned within domain", target, development, test_panel,
                 options={"domain_limits": {domain: (0.2, 0.2) for domain in dict.fromkeys(DOMAIN_MAPPING.values())}})
        for domain in sorted({DOMAIN_MAPPING[name] for name in base_names}):
            names = [name for name in base_names if DOMAIN_MAPPING[name] != domain]
            evaluate("A1" if domain == "Clinical" else "A3", f"Without {domain}", target, development, test_panel,
                     names=names)
        evaluate("A2", "Clinical only", target, development, test_panel,
                 names=[name for name in base_names if DOMAIN_MAPPING[name] == "Clinical"])

        previous = f"{PREVIOUS}_{target}"
        paired_train = development.dropna(subset=[previous]).assign(
            **{LAGGED_STAR: lambda frame: 6 - frame[previous]},
        )
        paired_test = test_panel.dropna(subset=[previous]).assign(
            **{LAGGED_STAR: lambda frame: 6 - frame[previous]},
        )
        evaluate("A4", "Without previous rating", target, paired_train, paired_test)
        evaluate("A4", "With previous rating", target, paired_train, paired_test, names=(*base_names, LAGGED_STAR))
        pair = paired_test.dropna(subset=[target])
        actual, carried = pair[target], pair[previous]
        metrics.append({
            "experiment": "A4", "variant": "Carry forward previous rating", "target": target,
            "status": "baseline", "n": len(pair), "mae": (actual - carried).abs().mean(),
            "quadratic_weighted_kappa": cohen_kappa_score(actual, carried, labels=range(1, 6), weights="quadratic")
            if len(set(actual) | set(carried)) > 1 else np.nan,
        })
        evaluate("A5", "Three-month mean + trend", target, development, test_panel, names=(*base_names, *trends))
        for lag in (1, 2, 3):
            suffix = f" month -{lag}"
            rename = {f"{name}{suffix}": name for name in base_names}
            evaluate("R1", f"Month -{lag} only", target,
                     development.drop(columns=list(base_names)).rename(columns=rename),
                     test_panel.drop(columns=list(base_names)).rename(columns=rename))

        observed_test = test_panel.dropna(subset=[target])
        if forecast is not None:
            events.extend({"target": target, **row} for row in _event_metrics(forecast, observed_test[previous], k))
        for strategy, label in (("mean", "Training mean"), ("constant", "Zero fill")):
            evaluate("R3", label, target, development, test_panel, strategy=strategy)
        for scenario, masked in masked_test.items():
            for strategy, label in (("median", "Training median"), ("mean", "Training mean"),
                                    ("constant", "Zero fill")):
                evaluate("R3", f"{scenario}, {label}", target, development, masked,
                         strategy=strategy, strength=strengths[target])

        period_fits = {}
        for start, end in zip(training_dates, training_dates[1:]):
            label = f"{start:%Y-%m} to {end:%Y-%m}"
            _, period_fits[label], _ = evaluate(
                "E3", label, target, development.loc[development[QUARTER_COL].isin([start, end])], test_panel,
                strength=strengths[target],
            )
        for (left_label, left), (right_label, right) in combinations(period_fits.items(), 2):
            compare_weights("E3", target, left_label, right_label, left, right)
        if include_copied and matched_training is None:
            controls = {
                "Through April": development.loc[development[QUARTER_COL].le(HOLDOUT)],
                "Through July (quarterly)": development.loc[development[QUARTER_COL].dt.month.isin(TARGET_MONTHS)],
            }
            for label, train in controls.items():
                evaluate("Inclusion control", f"{label}, equal indicator", target, train, test_panel, options=equal)
                evaluate("Inclusion control", f"{label}, C0 learned", target, train, test_panel)

    for first, second in combinations(TARGETS, 2):
        compare_weights("E5", "Across rating types", first, second, final_weights[first], final_weights[second])

    homes = sorted(development[FACILITY_COL].unique())
    for seed in SEEDS:
        training, test_ids = train_test_split(homes, test_size=0.2, random_state=seed)
        left, right = train_test_split(training, test_size=0.5, random_state=seed)
        holdout = test_panel.loc[test_panel[FACILITY_COL].isin(test_ids)]
        for group, ids in (("Group A", left), ("Group B", right), (f"{test_date:%B} holdout", test_ids)):
            manifest.extend({"seed": seed, "group": group, FACILITY_COL: home} for home in ids)
        for target in TARGETS:
            pool = development.loc[development[FACILITY_COL].isin(training)]
            evaluate("R4", "Equal indicator", target, pool, holdout, options=equal, seed=seed)
            pooled_scores, _, _ = evaluate("R4", "C0 learned", target, pool, holdout, seed=seed)
            strength = pooled_scores.get("regularisation")
            _, first, _ = evaluate("E4", "Group A", target, development.loc[development[FACILITY_COL].isin(left)],
                                   holdout, strength=strength, seed=seed)
            _, second, _ = evaluate("E4", "Group B", target, development.loc[development[FACILITY_COL].isin(right)],
                                    holdout, strength=strength, seed=seed)
            compare_weights("E4", target, "Group A", "Group B", first, second, seed)

    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("metrics.csv", metrics), ("weights.csv", weights), ("weight_similarity.csv", similarities),
        ("outcome_definitions.csv", events), ("facility_splits.csv", manifest),
    ):
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    if copied_holdout:
        counts = panel.groupby(QUARTER_COL)[TARGETS].count()
        roles = pd.Series("excluded", index=counts.index)
        roles.loc[development[QUARTER_COL].unique()] = "development"
        roles.loc[test_date] = "test"
        counts = counts.assign(copied=counts.index > HOLDOUT, role=roles)
        if tuning_end is not None:
            tuning_dates = counts.index[counts["role"].eq("development") & (counts.index <= tuning_end)]
            counts["rolling_validation"] = counts.index.isin(tuning_dates[2:])
        counts.to_csv(output / "snapshot_counts.csv")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features", choices=FEATURE_CONFIGS, default="F0")
    parser.add_argument("--recall-k", type=int, default=10)
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--include-copied-ratings", action="store_true")
    protocol.add_argument("--matched-training", choices=("observed", "copied"),
                          help="Compare fixed April-or-earlier tuning and the same October test rows.")
    args = parser.parse_args()
    if args.recall_k < 1:
        parser.error("--recall-k must be positive")
    output_name = "model_experiments_inclusion" if args.include_copied_ratings else "model_experiments"
    if args.matched_training:
        output_name = f"model_experiments_matched_{args.matched_training}"
    output_root = RESULTS_DIR / "f1" if args.features == "F1" else RESULTS_DIR
    output = args.output_dir or output_root / output_name
    result = run(
        args.data, output, args.recall_k, include_copied=args.include_copied_ratings,
        matched_training=args.matched_training, features=args.features,
    )
    print(f"Results written to {result}")
