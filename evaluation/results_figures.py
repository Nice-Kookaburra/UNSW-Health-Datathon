"""Render the saved results from the three experiment reports."""

import argparse
from pathlib import Path
from textwrap import fill

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.settings import RESULTS_DIR, TARGETS
from evaluation.backtest_figures import INK, PAPER

RATINGS = dict(zip(TARGETS, ("Overall", "Compliance", "Quality", "Residents’ Experience", "Staffing")))
EXPECTED = "expected_mae"
MAE = "Whole-star MAE (stars) · lower is better"
EXPECTED_MAE = "Expected-star MAE (stars) · lower is better"
AUPRC = "Average precision · higher is better"
RECALL = "Recall@10 · higher is better"
BALANCED = "Balanced accuracy · higher is better"
BASE = "F0_temporal_mean"
LARGER = "split_70_15_15/F0_temporal_mean"
F1 = "f1/F1_temporal_mean"
F1_LARGER = "f1/split_70_15_15/F1_temporal_mean"


def _read(path):
    return pd.read_csv(path)


def _matrix(frame, column, value, *, index="target"):
    table = frame.pivot(index=index, columns=column, values=value)
    table = table.reindex(index=frame[index].unique(), columns=frame[column].unique())
    if index == "target":
        table = table.reindex(TARGETS).rename(index=RATINGS)
    return table


def _plot(folder, filename, title, subtitle, panels):
    """Render labelled comparisons. Missing metrics remain visually distinct from zero."""
    columns = min(2, len(panels))
    pairs = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    width = max(9, sum(max(5.3, .66 * max(len(row[col][1].columns) for row in pairs if col < len(row)) + 3.2)
                       for col in range(columns)))
    heights = [max(.39 * len(panel[1].index) + 1.4 for panel in row) for row in pairs]
    fig, axes = plt.subplots(len(pairs), columns, figsize=(width, sum(heights) + .9),
                             height_ratios=heights, squeeze=False, layout="constrained", facecolor=PAPER)
    fig.suptitle(title, x=.02, ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.supxlabel(subtitle, x=.02, ha="left", fontsize=9, color=INK)
    for ax, (label, table, palette, bounds, fmt) in zip(axes.flat, panels):
        values = table.to_numpy(dtype=float)
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#e4e9ed")
        chart = ax.imshow(values, aspect="auto", cmap=cmap, vmin=bounds[0], vmax=bounds[1])
        ax.set_title(fill(label, width=39), loc="left", fontsize=10, color=INK, fontweight="bold", pad=9)
        ax.set_xticks(range(len(table.columns)), table.columns, rotation=27, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(table.index)), table.index)
        ax.tick_params(length=0, labelsize=8, labelcolor=INK)
        ax.spines[:].set_visible(False)
        for row, col in np.ndindex(values.shape):
            value = values[row, col]
            shade = cmap(chart.norm(value))[:3] if np.isfinite(value) else (1, 1, 1)
            luminance = np.dot(shade, [.2126, .7152, .0722])
            ax.text(col, row, fmt.format(value) if np.isfinite(value) else "—",
                    ha="center", va="center", fontsize=8, color="white" if luminance < .43 else INK)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_axis_off()
    fig.savefig(folder / f"{filename}.png", dpi=150, facecolor=PAPER)
    plt.close(fig)


def _error(label, table, maximum=1.0):
    return label, table, "Blues_r", (0, maximum), "{:.3f}"


def _rate(label, table):
    return label, table, "GnBu", (0, 1), "{:.3f}"


def _change(label, table):
    stop = max(.01, np.nanmax(np.abs(table.to_numpy(dtype=float))))
    return label, table, "RdBu_r", (-stop, stop), "{:+.3f}"


def _selected(path):
    return _read(path).loc[lambda rows: rows.selected_model].set_index("target")["expected_mae"]


def _split_training(path):
    summary = _read(path / "summary.csv").loc[lambda rows: rows.selected_model]
    splits = {split: _read(path / f"{split}.csv") for split in ("train", "validation", "test")}
    result = []
    for row in summary.itertuples():
        bundle = joblib.load(path / row.target / f"{row.method}_model.joblib")
        for split, table in splits.items():
            frame = table.dropna(subset=[row.target])
            features = bundle["imputer"].transform(frame[bundle["indicator_names"]]) / bundle["rating_max"]
            expected = bundle["model"].predict_expected_stars(features)
            result.append({"target": row.target, "split": split, EXPECTED: (frame[row.target] - expected).abs().mean()})
    return _matrix(pd.DataFrame(result), "split", EXPECTED)


def _core_figures(results, folder):
    weighting = _read(results / BASE / "target_weight_comparison.csv")
    table = _matrix(weighting.assign(fit=np.where(weighting.selected_model, "Target-specific", "Shared / blend")),
                    "fit", EXPECTED)
    feature_errors = pd.DataFrame({
        name: _selected(results / path / "summary.csv")
        for name, path in (("F0", BASE), ("F0 without Clinical", BASE + "_without_clinical"), ("F1", F1))
    }).reindex(TARGETS).rename(index=RATINGS)
    _plot(folder, "five_target_comparison", "Target-specific weights and feature sets",
          "Expected-star MAE. July and October 2026 test labels repeat April.",
          [_error("Target-specific versus shared or blended weights", table),
           _error("Clinical ablation and 20-indicator model", feature_errors)])
    rank = _read(results / BASE / "indicator_rank_stability.csv").set_index("target").reindex(TARGETS).rename(index=RATINGS)
    rank = rank[["median_pairwise_spearman", "minimum_pairwise_spearman"]].set_axis(["Median", "Minimum"], axis=1)
    weights = _read(results / BASE / "target_weight_matrix_pct.csv").set_index("indicator")[TARGETS]
    _plot(folder, "weight_stability", "Weight stability and selected indicator weights",
          "Stability uses four expanding F0 training windows. Weights are percentages from the selected temporal models.",
          [_rate("Pairwise Spearman rank correlation", rank), ("Selected weight (%)", weights.rename(columns=RATINGS),
           "GnBu", (0, weights.max().max()), "{:.1f}")])

    match = _read(results / "split_70_15_15/split_comparison.csv")
    f1_match = _read(results / "f1/split_diagnostics/matched_splits.csv")
    panels = []
    for feature, frame, cols in (("F0", match, ["old_matched_expected_mae", "new_matched_expected_mae"]),
                                 ("F1", f1_match, ["original_expected_mae", "larger_expected_mae"])):
        for design in ("temporal", "facility"):
            table = frame.loc[frame.design.eq(design)].set_index("target").reindex(TARGETS)[cols]
            table = table.rename(index=RATINGS).set_axis(["Original", "Larger training set"], axis=1)
            panels.append(_error(f"{feature} {design} · {EXPECTED_MAE}", table))
    _plot(folder, "split_comparison", "Original versus larger training splits",
          "Each comparison uses only test rows shared by both versions of that split.", panels)
    _plot(folder, "overfitting", "Training, validation and test error",
          "Larger temporal split with a copied October holdout. Lower expected-star MAE is better.",
          [_error("F0", _split_training(results / LARGER)), _error("F1", _split_training(results / F1_LARGER))])
    panels = []
    for feature, path in (("F0", results), ("F1", results / "f1")):
        table = pd.DataFrame({
            label: _selected(path / f"{feature}_temporal_{aggregation}" / "summary.csv")
            for label, aggregation in (("Mean", "mean"), ("Latest", "latest"), ("Maximum", "max"), ("Recency", "recency"))
        }).reindex(TARGETS).rename(index=RATINGS)
        panels.append(_error(feature, table))
    _plot(folder, "aggregation", "Comparing indicator aggregation windows",
          "Expected-star MAE on copied July and October ratings. A dash marks a target outside a saved run.",
          panels)


def _classifier_figures(results, folder):
    designs = (("F0 original", BASE), ("F0 larger", LARGER), ("F1 original", F1), ("F1 larger", F1_LARGER))
    for module in ("logistic", "xgboost"):
        for value, label in (("auprc", AUPRC), ("recall_at_k", RECALL)):
            panels = []
            for design, path in designs:
                rows = _read(results / path / f"binary_{module}/test_metrics.csv")
                rows = rows.loc[rows.status.eq("fitted")]
                panels.append(_rate(design, _matrix(rows, "model", value)))
            _plot(folder, f"binary_{module}_{value}", f"Binary {module.title()} · {label}",
                  "Event is a one- or two-star rating. A dash marks an undefined metric or unsupported fit.", panels)
    for feature, first, second in (("F0", BASE, LARGER), ("F1", F1, F1_LARGER)):
        panels = []
        for label, path in (("Original", first), ("Larger", second)):
            rows = _read(results / path / "class_imbalance/test_metrics.csv").loc[lambda r: r.status.eq("evaluated")]
            rows = rows.assign(fit=rows.model + " · " + rows.target.map(RATINGS))
            panels.extend([_error(f"{label} split · cost per 100", _matrix(rows, "variant", "cost_per_100", index="fit"), 240),
                           _rate(f"{label} split · {RECALL}", _matrix(rows, "variant", "recall_at_k", index="fit"))])
        _plot(folder, f"class_imbalance_{feature.lower()}", f"{feature} class imbalance interventions",
              "Cost per 100 test rows. A missed low rating costs three times a false alert.", panels)
    for filename, title in (("star_bands", "Four rating bands"), ("star_bands_1_3", "Three rating bands")):
        panels = []
        for design, path in designs:
            rows = _read(results / path / filename / "metrics.csv").query("split == 'test'").copy()
            rows["variant"] = rows["variant"].replace({
                "Original ordinal, grouped predictions": "Original",
                "Grouped ordinal, weight power 0": "Unweighted",
                "Grouped ordinal, weight power 0.5": "Square-root weights",
                "Grouped ordinal, weight power 1": "Inverse weights",
            })
            panels.append(_rate(design, _matrix(rows, "variant", "balanced_accuracy")))
        _plot(folder, filename, title,
              "Test balanced accuracy. Validation selected the refits reported in the text.", panels)


def _april_figures(results, folder):
    panels = []
    for features, path in (("F0", results), ("F1", results / "f1")):
        downgrade = _read(path / "april_2026_downgrades/april_metrics.csv")
        downgrade = downgrade.loc[downgrade.model.ne("Carry forward")]
        panels.extend([_rate(f"{features} · {AUPRC}", _matrix(downgrade, "model", "average_precision")),
                       (f"{features} · Downgrades in the top ten", _matrix(downgrade, "model", "hits_at_k"),
                        "GnBu", (0, 10), "{:.0f}")])
    _plot(folder, "downgrade_forecast", "April downgrade forecast",
          "A downgrade is a drop of at least one star from the previous quarter.", panels)
    panels = []
    for features, path in (("F0", results), ("F1", results / "f1")):
        metrics = _read(path / "competition_weights/april_metrics.csv")
        for split, label in (("April temporal", "April holdout"), ("April unseen facilities", "Unseen homes"),
                             ("April weight-loss matched", "Matched weight-loss comparison")):
            rows = metrics.loc[metrics.split.eq(split)].copy()
            rows["variant"] = rows["variant"].str.replace(" without Clinical", "\nwithout Clinical", regex=False)
            panels.append(_error(f"{features} · {label}", _matrix(rows, "variant", EXPECTED)))
    _plot(folder, "competition_weights", "April competition weighting evaluation",
          "Expected-star MAE in stars. The matched weight-loss comparison uses the same January training rows.",
          panels)


def _suite_figures(results, folder, protocol, suffix, caption):
    panels_by_family = {"weighting": [], "stability": [], "ablations": [], "robustness": []}
    for feature, root in (("F0", results), ("F1", results / "f1")):
        path = root / protocol
        rows = _read(path / "metrics.csv")
        base = rows.loc[rows.experiment.eq("E2") & rows.variant.eq("C0 learned")].set_index("target")
        weighting = rows.loc[rows.experiment.isin(["E1", "E2", "E6"])].copy()
        weighting["variant"] = weighting["variant"].replace({
            "Equal domain and equal within domain": "Equal within domain",
            "Equal domain and learned within domain": "Learned within domain",
        })
        panels_by_family["weighting"].append(_error(f"{feature} · E1, E2 and E6 expected-star MAE",
                                                  _matrix(weighting, "variant", EXPECTED)))

        similarity = _read(path / "weight_similarity.csv")
        similarity = similarity.loc[similarity.experiment.isin(("E3", "E4"))]
        for value, label, fmt, lim in (("spearman", "rank correlation", "{:.2f}", (-1, 1)),
                                       ("top_5_overlap", "shared top-five indicators", "{:.1f}", (0, 5))):
            median = similarity.groupby(["experiment", "target"], as_index=False)[value].median()
            if value == "spearman":
                panels_by_family["stability"].append((f"{feature} · E3/E4 median {label}",
                    _matrix(median, "experiment", value).reindex(columns=["E3", "E4"]), "RdBu", lim, fmt))
            else:
                panels_by_family["stability"].append((f"{feature} · E3/E4 median {label}",
                    _matrix(median, "experiment", value).reindex(columns=["E3", "E4"]), "GnBu", lim, fmt))
        target_weights = _read(path / "weights.csv")
        target_weights = target_weights.loc[target_weights.experiment.eq("E2") & target_weights.variant.eq("C0 learned")]
        table = _matrix(target_weights, "target", "weight_pct", index="indicator")
        panels_by_family["weighting"].append((f"{feature} · E5 target-specific weights (%)", table.reindex(columns=TARGETS)
                                              .rename(columns=RATINGS), "GnBu", (0, 100), "{:.1f}"))

        domains = rows.loc[rows.experiment.isin(["A1", "A2", "A3"])].copy()
        domains["change"] = domains[EXPECTED] - domains.target.map(base[EXPECTED])
        paired = rows.loc[rows.experiment.eq("A4")]
        trends = rows.loc[rows.experiment.eq("A5")].copy()
        trends["change"] = trends[EXPECTED] - trends.target.map(base[EXPECTED])
        panels_by_family["ablations"].extend([
            _change(f"{feature} · A1–A3 change in expected-star MAE", _matrix(domains, "variant", "change")),
            _error(f"{feature} · A4 previous rating · whole-star MAE", _matrix(paired, "variant", "mae")),
            _change(f"{feature} · A5 change after adding trends", _matrix(trends, "variant", "change")),
        ])

        lags = rows.loc[rows.experiment.eq("R1")]
        outcomes = _read(path / "outcome_definitions.csv")
        imputation = rows.loc[rows.experiment.eq("R3")].copy()
        imputation = pd.concat([base.reset_index().assign(variant="Training median"), imputation])
        imputation["variant"] = imputation["variant"].str.replace("Falls and Pressure Injury missing", "Falls and pressure injury absent")
        imputation["variant"] = imputation["variant"].str.replace(", ", "\n", regex=False)
        seeds = rows.loc[rows.experiment.eq("R4")].pivot(index=["target", "seed"], columns="variant", values=EXPECTED)
        wins = (seeds["C0 learned"] < seeds["Equal indicator"]).groupby(level="target").sum().reindex(TARGETS)
        wins = wins.rename(index=RATINGS).to_frame("C0 wins")
        panels_by_family["robustness"].extend([
            _error(f"{feature} · R1 single-month lag · {EXPECTED_MAE}", _matrix(lags, "variant", EXPECTED)),
            _rate(f"{feature} · R2 outcome definition · {AUPRC}", _matrix(outcomes, "definition", "auprc")),
            _error(f"{feature} · R3 imputation · {EXPECTED_MAE}", _matrix(imputation, "variant", EXPECTED).T, 1.2),
            (f"{feature} · R4 expected-star MAE wins over equal weights", wins, "GnBu", (0, 5), "{:.0f}"),
        ])
    for family, panels in panels_by_family.items():
        if family == "weighting":
            panels = [panels[i] for i in (0, 2, 1, 3)]
        _plot(folder, f"{suffix}_{family}", f"{suffix.title()} · {family.title()} experiments", caption, panels)


def _inclusion_figures(results, folder):
    panels = []
    for features, root in (("F0", results), ("F1", results / "f1")):
        matched = []
        for protocol, label in (("observed", "Through April"), ("copied", "With May–September copies")):
            rows = _read(root / f"model_experiments_matched_{protocol}/metrics.csv")
            subset = rows.loc[rows.experiment.isin(["E1", "E2"])].copy()
            matched.append(subset.assign(fit=subset.variant + "\n" + label))
        panels.append(_error(f"{features} · Matched tuning dates", _matrix(pd.concat(matched), "fit", EXPECTED)))
        separately = _read(root / "model_experiments_inclusion/metrics.csv")
        rows = separately.loc[separately.experiment.eq("Inclusion control")].copy()
        reference = separately.loc[separately.variant.isin(["Equal indicator", "C0 learned"])]
        reference = reference.loc[reference.experiment.isin(["E1", "E2"])]
        reference = reference.assign(variant="All copies, " + reference.variant.str.lower())
        subset = pd.concat([rows, reference])
        subset["variant"] = subset["variant"].str.replace(", ", "\n", regex=False)
        panels.append(_error(f"{features} · Separately tuned histories", _matrix(subset, "variant", EXPECTED)))
    _plot(folder, "copied_training_comparisons", "How adding copied ratings changes October scores",
          "Expected-star MAE on October labels that repeat April. The paired runs use the same tuning cutoff.", panels)


def run(results, output):
    output.mkdir(parents=True, exist_ok=True)
    _core_figures(results, output)
    _classifier_figures(results, output)
    _april_figures(results, output)
    _suite_figures(results, output, "model_experiments", "april",
                   "Observed April holdout. F1 uses fixed regularisation where full-feature rolling validation is unavailable.")
    _suite_figures(results, output, "model_experiments_inclusion", "october",
                   "October holdout labels repeat April. The training data also contain copied outcomes.")
    _inclusion_figures(results, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR.parent / "experiment_figures")
    args = parser.parse_args()
    run(args.results_root, args.output_dir)
    print(f"Figures written to {args.output_dir}")
