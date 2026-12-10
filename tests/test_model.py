import numpy as np
import pandas as pd
import pytest

from config.settings import ALL_INDICATORS, DATE_COL, FACILITY_COL, QUARTER_COL, TARGETS
from constraints.weights import check_feasibility, get_weight_bounds, validate_weights
from evaluation.metrics import recall_at_k_by_quarter
from guardrails.data_quality import check_data_quality
from models.ordinal import ConstrainedOrdinalModel
from preprocessing.dataset import build_quarterly_dataset, load_monthly_data
from preprocessing.splits import facility_split, temporal_split
from rbsm.explanations import explain_risk_score
from rbsm.scoring import calculate_risk_score, equal_domain_weights, equal_indicator_weights

NAMES = ["A", "B", "C", "D"]
DOMAINS = {"A": "Clinical", "B": "Clinical", "C": "People", "D": "Operational"}


def test_constraint_feasibility_and_validation():
    bounds = get_weight_bounds(NAMES, {"A": (0.1, 0.2)}, default_bounds=(0, 0.4))
    domains = {"Clinical": (0.3, 0.5)}
    feasible = check_feasibility(NAMES, bounds, DOMAINS, domains)
    assert feasible["feasible"]
    assert validate_weights(feasible["initial_weights"], NAMES, bounds, DOMAINS, domains)[0]
    assert not validate_weights([0.6, 0, 0.4, 0], NAMES, bounds, DOMAINS, domains)[0]
    assert not check_feasibility(NAMES, [(0, 0.2)] * 4, DOMAINS)["feasible"]
    with pytest.raises(ValueError, match="No indicators"):
        check_feasibility(NAMES, bounds, DOMAINS, {"Absent": (0, 0.5)})
    with pytest.raises(ValueError, match="Unknown"):
        get_weight_bounds(NAMES, {"Absent": (0, 0.5)})


def test_equal_weights_and_contributions():
    weights = equal_indicator_weights(NAMES)
    np.testing.assert_allclose(weights, [0.25] * 4)
    np.testing.assert_allclose(equal_domain_weights(NAMES, DOMAINS), [1/6, 1/6, 1/3, 1/3])
    assert calculate_risk_score([0] * 4, weights)["risk_score"] == 0
    assert calculate_risk_score([5] * 4, weights)["risk_score"] == 100
    ratings = [1, 2, 3, 4]
    score = calculate_risk_score(ratings, weights)["risk_score"]
    assert score == 100 * sum(ratings) / (5 * len(ratings))
    assert calculate_risk_score([2, 2, 3, 4], weights)["risk_score"] > score
    explanation = explain_risk_score(NAMES, ratings, weights, DOMAINS)
    for summary in explanation.values():
        assert summary["risk_contribution"].sum() == score
    assert explanation["domain_summary"].set_index("domain").loc["Clinical", "risk_contribution"] == 15


def test_guardrails_reject_invalid_and_incomplete_ratings():
    weights = [0.5, 0.5]
    quality = check_data_quality([0, np.nan], weights)
    assert quality["valid"] and not quality["complete"]
    assert quality["weighted_coverage"] == 0.5
    with pytest.raises(ValueError, match="Incomplete"):
        calculate_risk_score([0, np.nan], weights)
    with pytest.raises(ValueError, match="Invalid risk"):
        calculate_risk_score([6, 0], weights)
    with pytest.raises(ValueError, match="weight"):
        calculate_risk_score([1, 2], [1.1, -0.1])
    with pytest.raises(ValueError, match="dimensions"):
        calculate_risk_score([[1, 2]], [[0.5, 0.5]])


def test_ordinal_weights_shift_intercept_only_class_probabilities():
    X = np.zeros((4, len(NAMES)))
    y = [1, 2, 2, 4]
    model = ConstrainedOrdinalModel(NAMES, DOMAINS).fit(X, y, sample_weight=[1, 2, 1, 4])
    np.testing.assert_allclose(model.predict_proba(X[:1]), [[0.125, 0.375, 0.5]], atol=1e-6)
    with pytest.raises(ValueError, match="sample weights"):
        model.fit(X, y, sample_weight=[0, 0, 0, 0])


@pytest.mark.parametrize("classes", [[1, 4], [1, 2, 4], [1, 2, 3, 4, 5]])
@pytest.mark.parametrize("fixed", [False, True])
def test_ordinal_fits_and_preserves_probability_and_weight_constraints(classes, fixed):
    risk = np.linspace(0, 1, len(classes) * 30)
    X = np.column_stack((risk, np.full((len(risk), 3), 0.2)))
    y = np.repeat(classes, 30)
    fixed_weights = [0.4, 0.1, 0.25, 0.25] if fixed else None
    model = ConstrainedOrdinalModel(
        NAMES, DOMAINS, default_bounds=(0, 0.5),
        domain_limits={"Clinical": (0.3, 0.6)}, fixed_weights=fixed_weights,
    ).fit(X, y)
    valid, errors = validate_weights(
        model.weights_, NAMES, [(0, 0.5)] * 4, DOMAINS, {"Clinical": (0.3, 0.6)},
    )
    assert valid, errors
    if fixed:
        np.testing.assert_allclose(model.weights_, fixed_weights)
    assert len(model.thresholds_) == len(classes) - 1
    assert np.all(np.diff(model.thresholds_) > 0)
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (len(X), len(classes))
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert model.predict_expected_stars(X)[0] > model.predict_expected_stars(X)[-1]
    assert model.predict_poor_probability(X)[0] < model.predict_poor_probability(X)[-1]
    assert set(model.predict_stars(X)) <= {6 - rating for rating in classes}


@pytest.mark.parametrize(
    ("method", "expected"), [("mean", 2.5), ("max", 4), ("latest", 4), ("recency", 3.25)]
)
def test_quarterly_history_uses_calendar_months_and_excludes_snapshot(tmp_path, method, expected):
    frame = pd.DataFrame({
        FACILITY_COL: ["001"] * 5, DATE_COL: pd.period_range("2025-01", periods=5, freq="M").astype(str),
        **{name: [1, np.nan, 4, 5, 5] for name in ALL_INDICATORS},
        **{name: [4] * 5 for name in TARGETS},
    })
    path = tmp_path / "monthly.csv"
    frame.to_csv(path, index=False)
    monthly = load_monthly_data(path)
    quarterly = build_quarterly_dataset(monthly, [ALL_INDICATORS[0]], aggregation=method)
    assert quarterly[FACILITY_COL].tolist() == ["001"]
    assert quarterly[QUARTER_COL].tolist() == [pd.Timestamp("2025-04-01")]
    assert quarterly[ALL_INDICATORS[0]].tolist() == [expected]


def test_splits_respect_dates_and_facilities():
    frame = pd.DataFrame(
        [(facility, date) for facility in range(10) for date in
         pd.date_range("2026-01-01", periods=3, freq="QS")],
        columns=[FACILITY_COL, QUARTER_COL],
    )
    train, validation, test = temporal_split(frame)
    assert train[QUARTER_COL].max() < validation[QUARTER_COL].min()
    assert validation[QUARTER_COL].max() < test[QUARTER_COL].min()
    groups = [set(part[FACILITY_COL]) for part in facility_split(frame)]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 10


def test_facility_split_can_use_seventy_percent_for_training():
    frame = pd.DataFrame({
        FACILITY_COL: np.repeat(np.arange(70), 2),
        QUARTER_COL: np.tile(["2026-04-01", "2026-07-01"], 70),
    })
    groups = [set(part[FACILITY_COL]) for part in facility_split(frame, train_fraction=0.70)]
    assert list(map(len, groups)) == [49, 10, 11]
    assert len(set.union(*groups)) == 70


def test_recall_budgets_restart_each_quarter_and_skip_undefined_quarters():
    frame = pd.DataFrame({
        FACILITY_COL: list("ABC") * 3, QUARTER_COL: np.repeat([1, 2, 3], 3),
        "actual_stars": [2, 4, 2, 4, 2, 4, 5, 5, 5],
        "poor_probability": [0.9, 0.8, 0.7] * 3, "expected_stars": [2, 3, 4] * 3,
    })
    recall = recall_at_k_by_quarter(frame, k=1)
    np.testing.assert_allclose(recall["recall_at_k"], [0.5, 0, np.nan], equal_nan=True)
