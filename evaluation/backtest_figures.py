"""Render the observed-quarter backtest and April competition weight figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import cohen_kappa_score

from config.settings import (
    CONSTRAINT_CONFIGS, DATA_PATH, DATE_COL, DOMAIN_MAPPING, FACILITY_COL, FEATURE_CONFIGS, RESULTS_DIR,
)
from evaluation.competition_weights import HOLDOUT, PREVIOUS, _evaluate, _fit
from evaluation.overall_backtest import K, REGULARISATION, TARGET, observed_folds
from preprocessing.dataset import build_quarterly_dataset, load_monthly_data
from rbsm.scoring import equal_domain_weights, equal_indicator_weights

EQUAL = "Equal indicator"
PERSISTENCE = "Previous rating"
HYBRID = "Previous rating + C4"
METHOD_LABELS = {
    EQUAL: EQUAL,
    "Equal domain": "Equal domain",
    "C0": "C0 · uncapped",
    "C1": "C1 · 25% cap",
    "C2": "C2 · domain bounds",
    "C3": "C3 · 25% cap + domain bounds",
    "C4": "C4 · 30% cap",
    PERSISTENCE: PERSISTENCE,
    HYBRID: "Previous rating + C4 tie-break",
}
COLORS = {EQUAL: "#617281", "Equal domain": "#617281", PERSISTENCE: "#617281", HYBRID: "#9b571a", "C4": "#46579c"}
INK = "#192b3a"
TEAL = "#18786b"
PAPER = "#f8fafb"


def _quarter_rows(monthly, quarterly, names):
    variants = {
        EQUAL: {"fixed_weights": equal_indicator_weights(names)},
        "Equal domain": {"fixed_weights": equal_domain_weights(names, DOMAIN_MAPPING)},
        **CONSTRAINT_CONFIGS,
        "C4": {"default_bounds": (0.0, 0.30)},
    }
    predictions = []
    for target in (TARGET, "Quality"):
        for date, train, test in observed_folds(monthly, quarterly, target):
            common = {"quarter": date, "target": target}
            for method, options in variants.items():
                model, imputer = _fit(train, target, names, options, REGULARISATION)
                _, forecast = _evaluate(model, imputer, test, target, names, K)
                predictions.append(forecast.assign(method=method, **common))
            baseline = test[[FACILITY_COL, PREVIOUS, target]].rename(columns={target: "actual_stars"})
            predictions.append(baseline.assign(
                method=PERSISTENCE, predicted_stars=baseline[PREVIOUS], risk_score=-baseline[PREVIOUS], **common,
            ))
    return pd.concat(predictions, ignore_index=True)


def _summarise(predictions):
    overall = predictions.loc[predictions["target"].eq(TARGET)]
    quality = predictions.loc[predictions["target"].eq("Quality")]
    hits, summary = [], []
    for method in METHOD_LABELS:
        source = "C4" if method == HYBRID else method
        overall_rows = overall.loc[overall["method"].eq(source)]
        quality_rows = quality.loc[quality["method"].eq(source)]
        for quarter, group in overall_rows.groupby("quarter"):
            keys = [PREVIOUS, "risk_score", FACILITY_COL] if method == HYBRID else ["risk_score", FACILITY_COL]
            ranked = group.sort_values(keys, ascending=[True, False, True] if method == HYBRID else [False, True])
            hits.append({
                "method": method, "quarter": quarter, "hits_at_10": int(ranked.head(K)["actual_stars"].le(3).sum()),
                "low_count": int(group["actual_stars"].le(3).sum()), "n": len(group),
            })
        summary.append({
            "method": method,
            "overall_whole_star_mae": (
                (overall_rows["actual_stars"] - overall_rows["predicted_stars"]).abs().mean()
                if method != HYBRID else np.nan
            ),
            "quality_qwk": (
                cohen_kappa_score(quality_rows["actual_stars"], quality_rows["predicted_stars"],
                                  labels=range(1, 6), weights="quadratic")
                if method not in (PERSISTENCE, HYBRID) else np.nan
            ),
        })
    quarterly = pd.DataFrame(hits)
    totals = quarterly.groupby("method", sort=False)[["hits_at_10", "low_count"]].sum()
    return quarterly, pd.DataFrame(summary).join(totals, on="method")


def _save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=200, facecolor=PAPER)
    plt.close(fig)


def _summary_plot(summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.9), sharey=True, facecolor=PAPER)
    fig.subplots_adjust(left=.22, right=.965, bottom=.15, top=.77, wspace=.22)
    fig.text(.04, .94, "Four-quarter backtest", fontsize=25, fontweight="bold", color=INK)
    fig.text(.04, .875, "July 2025 to April 2026  |  18 indicators  |  observed Star Ratings", fontsize=12, color=INK)
    y = np.arange(len(summary))
    labels = summary["method"].map(METHOD_LABELS)
    colors = [COLORS.get(method, TEAL) for method in summary["method"]]
    panels = (
        ("hits_at_10", f"Overall top-10 hits (≤3 stars)\nOut of {summary['low_count'].iloc[0]} cases", "{:.0f}"),
        ("overall_whole_star_mae", "Overall whole-star MAE\nLower is better", "{:.3f}"),
        ("quality_qwk", "Quality quadratic weighted kappa\nHigher is better", "{:.3f}"),
    )
    for ax, (column, title, number) in zip(axes, panels):
        values = summary[column]
        ax.set_facecolor(PAPER)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4e9", linewidth=.7)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.axvline(0, color="#8295a3", linewidth=.8)
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=11)
        ax.barh(y, values.fillna(0), color=colors, height=.55)
        ax.set_xlim(min(0, values.min() * 1.2), max(.01, values.max() * 1.25))
        ax.tick_params(axis="both", length=0, labelcolor=INK, labelsize=9)
        for position, value in zip(y, values):
            ax.annotate(number.format(value) if pd.notna(value) else "—",
                        (0 if pd.isna(value) else value, position), xytext=(5, 0),
                        textcoords="offset points", va="center",
                        color="white" if pd.notna(value) and value < 0 else INK, fontsize=9)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.text(.04, .055, "Top ten per quarter. C4 uses a 30% cap. The hybrid uses the C4 score only to break previous-rating ties.",
             fontsize=9, color=INK)
    _save(fig, output, "backtest_summary")


def _quarter_plot(quarterly, output):
    matrix = quarterly.pivot(index="method", columns="quarter", values="hits_at_10").reindex(METHOD_LABELS)
    support = quarterly.groupby("quarter")["low_count"].first()
    fig, ax = plt.subplots(figsize=(10.2, 6.3), facecolor=PAPER)
    fig.subplots_adjust(left=.34, right=.94, bottom=.18, top=.75)
    fig.text(.05, .94, "Who made the top ten each quarter?", fontsize=21, fontweight="bold", color=INK)
    fig.text(.05, .875, "Homes rated three stars or fewer among the ten highest-ranked each quarter", fontsize=11, color=INK)
    cmap = LinearSegmentedColormap.from_list("hits", ["#eaf2f1", "#7ebcb4", "#106b5e"])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(1, matrix.max().max()), aspect="auto")
    ax.set_yticks(range(len(matrix)), [METHOD_LABELS[method] for method in matrix.index])
    ax.set_xticks(range(len(matrix.columns)), [f"{date:%b %Y}\n{support[date]} cases" for date in matrix.columns])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=10, labelcolor=INK)
    ax.spines[:].set_visible(False)
    for row, values in enumerate(matrix.to_numpy()):
        for col, value in enumerate(values):
            color = "white" if value >= matrix.max().max() * .7 else INK
            ax.text(col, row, f"{value:.0f}", ha="center", va="center", color=color, fontweight="bold", fontsize=12)
    fig.text(.05, .075, "Previous rating breaks ties by facility ID. The hybrid first uses C4 risk to break those ties.",
             color=INK, fontsize=9)
    _save(fig, output, "quarterly_top10_hits")


def _load_weights(results_root):
    frames = []
    for features, base in (("F0", results_root), ("F1", results_root / "f1")):
        weights = pd.read_csv(base / "competition_weights" / "all_weights.csv")
        variants = [f"C0 {features}", f"C1 {features}"]
        selected = weights.loc[weights["split"].eq("April temporal") & weights["variant"].isin(variants)].copy()
        selected["features"] = features
        selected["method"] = selected["variant"].str.split().str[0]
        frames.append(selected[["features", "method", "target", "domain", "indicator", "weight_pct"]])
    return pd.concat(frames, ignore_index=True)


def _weights_plot(weights, output):
    overall = weights.loc[weights["target"].eq(TARGET)]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.6), sharex=True, facecolor=PAPER)
    fig.subplots_adjust(left=.20, right=.96, bottom=.17, top=.75, wspace=.66)
    fig.text(.045, .94, "Highest-weighted Overall Rating indicators", fontsize=21, fontweight="bold", color=INK)
    fig.text(.045, .88, "April 2026 holdout models  |  Indicator weights as a share of the total", fontsize=11, color=INK)
    for ax, features, title in zip(axes, ("F0", "F1"), ("F0 · 18 indicators", "F1 · 20 indicators")):
        feature_rows = overall.loc[overall["features"].eq(features)]
        matrix = feature_rows.pivot(index="indicator", columns="method", values="weight_pct")
        leaders = matrix.max(axis=1).nlargest(6).index
        matrix = matrix.loc[leaders]
        short_labels = [label.replace("Unplanned Weight Loss", "Weight Loss") for label in matrix.index]
        y = np.arange(len(matrix))
        ax.barh(y - .17, matrix["C0"], .30, label="C0 uncapped", color="#46579c")
        ax.barh(y + .17, matrix["C1"], .30, label="C1 capped at 25%", color=TEAL)
        ax.set_yticks(y, short_labels)
        ax.invert_yaxis()
        ax.set_facecolor(PAPER)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.7, color="#dce4e9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=INK, labelsize=9)
        ax.xaxis.set_major_formatter("{x:.0f}%")
        for position, (uncapped, capped) in enumerate(matrix[["C0", "C1"]].to_numpy()):
            for offset, weight in ((-.17, uncapped), (.17, capped)):
                ax.annotate(f"{weight:.1f}%", (weight, position + offset), xytext=(4, 0),
                            textcoords="offset points", va="center", color=INK, fontsize=8)
    axes[0].set_xlim(0, overall["weight_pct"].max() * 1.24)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.04, .045), ncol=2, frameon=False)
    _save(fig, output, "top_indicator_weights")


def run(data_path, results_root, output):
    names = FEATURE_CONFIGS["F0"]
    monthly = load_monthly_data(data_path)
    monthly = monthly.loc[monthly[DATE_COL].le(HOLDOUT.to_period("M"))]
    quarterly_ratings = build_quarterly_dataset(monthly, names)
    quarterly, summary = _summarise(_quarter_rows(monthly, quarterly_ratings, names))
    weights = _load_weights(results_root)
    output.mkdir(parents=True, exist_ok=True)
    quarterly.to_csv(output / "quarterly_top10_hits.csv", index=False)
    summary.to_csv(output / "backtest_summary.csv", index=False)
    weights.to_csv(output / "competition_weights_by_target.csv", index=False)
    _summary_plot(summary, output)
    _quarter_plot(quarterly, output)
    _weights_plot(weights, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR.parent / "backtest_figures")
    args = parser.parse_args()
    run(args.data, args.results_root, args.output_dir)
    print(f"Figures and data written to {args.output_dir}")
