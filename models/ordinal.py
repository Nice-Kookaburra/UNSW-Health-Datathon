import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit
from sklearn.exceptions import NotFittedError

from constraints.weights import (
    check_feasibility, get_domain_constraints, get_weight_bounds, get_weight_constraints,
    validate_weights,
)


def _log_interval(lower, upper, gap):
    return log_expit(upper) + log_expit(-lower) + np.log(-np.expm1(-gap))


class ConstrainedOrdinalModel:
    """Proportional-odds logistic model for reversed stars (risk = 6 - stars)."""

    def __init__(
        self, indicator_names, domain_mapping, regularisation=0.01,
        default_bounds=(0.0, 1.0), domain_limits=None, indicator_limits=None,
        fixed_weights=None, max_iter=1000,
    ):
        self.indicator_names = list(indicator_names)
        self.domain_mapping = domain_mapping
        self.regularisation = regularisation
        self.default_bounds = default_bounds
        self.domain_limits = domain_limits
        self.indicator_limits = indicator_limits
        self.fixed_weights = fixed_weights
        self.max_iter = max_iter

    def _check_features(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.indicator_names):
            raise ValueError("Feature columns must match the indicator order")
        if not np.isfinite(X).all() or np.any((X < 0) | (X > 1)):
            raise ValueError("Model inputs must be finite risk ratings in [0, 1]")
        return X

    def fit(self, X, y, sample_weight=None):
        X = self._check_features(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or not np.isin(y, np.arange(1, 6)).all():
            raise ValueError("Expected one reversed Star Rating (1–5) per row")
        weights_by_row = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if (
            weights_by_row.shape != y.shape or not np.isfinite(weights_by_row).all()
            or np.any(weights_by_row < 0) or not np.any(weights_by_row > 0)
        ):
            raise ValueError("Expected finite nonnegative sample weights with a positive total")
        included = weights_by_row > 0
        X, y, weights_by_row = X[included], y[included], weights_by_row[included]
        weights_by_row = weights_by_row / weights_by_row.max()
        weights_by_row /= weights_by_row.sum()
        classes, category = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Training requires at least two observed ordinal categories")
        if not np.isfinite(self.regularisation) or self.regularisation < 0:
            raise ValueError("Regularisation must be finite and nonnegative")

        names = self.indicator_names
        n = len(names)
        bounds = get_weight_bounds(
            names, self.indicator_limits, default_bounds=self.default_bounds,
        )
        domain_constraints = get_domain_constraints(names, self.domain_mapping, self.domain_limits)
        initial_weights = np.full(n, 1 / n)
        if self.fixed_weights is not None:
            initial_weights = np.asarray(self.fixed_weights, dtype=float)
            valid, errors = validate_weights(
                initial_weights, names, bounds, self.domain_mapping, self.domain_limits,
                tolerance=1e-12,
            )
            if not valid or np.any(initial_weights < 0):
                raise ValueError(f"Invalid fixed weights: {errors or ['Negative weights']}")
            bounds = [(weight, weight) for weight in initial_weights]
        else:
            feasibility = check_feasibility(names, bounds, self.domain_mapping, self.domain_limits)
            if not feasibility["feasible"]:
                raise ValueError(f"Infeasible weight constraints: {feasibility['message']}")
            valid, _ = validate_weights(
                initial_weights, names, bounds, self.domain_mapping, self.domain_limits,
            )
            if not valid:
                initial_weights = feasibility["initial_weights"]

        # Optimise the first threshold and positive gaps to keep trial thresholds ordered.
        class_mass = np.bincount(category, weights=weights_by_row)
        initial_thresholds = (
            logit(np.cumsum(class_mass)[:-1]) + weights_by_row @ (X @ initial_weights)
        )
        initial = np.r_[initial_weights, 1.0, initial_thresholds[0], np.diff(initial_thresholds)]
        lower_index = category - 1
        upper_index = category
        has_lower = lower_index >= 0
        has_upper = upper_index < len(initial_thresholds)
        interior = has_lower & has_upper

        def objective(parameters):
            weights, scale = parameters[:n], parameters[n]
            thresholds = np.cumsum(parameters[n + 1:])
            coefficients = scale * weights
            z = X @ coefficients
            lower = np.full(len(X), -np.inf)
            upper = np.full(len(X), np.inf)
            lower[has_lower] = thresholds[lower_index[has_lower]] - z[has_lower]
            upper[has_upper] = thresholds[upper_index[has_upper]] - z[has_upper]
            gaps = parameters[n + 1 + upper_index[interior]]
            log_probability = log_expit(upper) + log_expit(-lower)
            log_probability[interior] = _log_interval(lower[interior], upper[interior], gaps)

            # Differentiate the stable log probability with respect to its endpoints.
            upper_slope = expit(-upper)
            lower_slope = -expit(lower)
            gap_term = np.exp(-gaps) / -np.expm1(-gaps)
            upper_slope[interior] += gap_term
            lower_slope[interior] -= gap_term
            threshold_grad = -(
                np.bincount(upper_index[has_upper], weights=(weights_by_row * upper_slope)[has_upper],
                            minlength=len(thresholds))
                + np.bincount(lower_index[has_lower], weights=(weights_by_row * lower_slope)[has_lower],
                              minlength=len(thresholds))
            )
            coefficient_grad = (
                X.T @ (weights_by_row * (expit(-upper) - expit(lower)))
                + 2 * self.regularisation * coefficients
            )
            loss = -(weights_by_row @ log_probability) + self.regularisation * (coefficients @ coefficients)
            return loss, np.r_[
                scale * coefficient_grad, weights @ coefficient_grad,
                np.cumsum(threshold_grad[::-1])[::-1],
            ]

        constraints = get_weight_constraints(n) + domain_constraints
        if self.fixed_weights is not None:
            # Weight-only constraints were validated above. Keeping their equality in
            # SLSQP would leave a zero Jacobian after the fixed variables are removed.
            constraints = []
        result = minimize(
            objective, initial, jac=True, method="SLSQP", constraints=constraints,
            bounds=[*bounds, (0, None), (None, None), *([(1e-6, None)] * (len(classes) - 2))],
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Ordinal optimisation failed: {result.message}")

        weights = result.x[:n]
        valid, errors = validate_weights(weights, names, bounds, self.domain_mapping, self.domain_limits)
        thresholds = np.cumsum(result.x[n + 1:])
        if not valid or np.any(weights < 0) or np.any(np.diff(thresholds) <= 0):
            raise RuntimeError(f"Invalid fitted ordinal parameters: {errors}")
        self.weights_ = weights
        self.scale_ = float(result.x[n])
        self.thresholds_ = thresholds
        self.classes_ = classes
        return self

    def predict_proba(self, X):
        """Return class probabilities in ascending reversed-Star order."""
        if not hasattr(self, "weights_"):
            raise NotFittedError("Fit the ordinal model before predicting")
        z = self.scale_ * (self._check_features(X) @ self.weights_)
        offsets = self.thresholds_ - z[:, None]
        middle = np.exp(_log_interval(
            offsets[:, :-1], offsets[:, 1:], np.diff(self.thresholds_),
        ))
        return np.column_stack((expit(offsets[:, 0]), middle, expit(-offsets[:, -1])))

    def predict_stars(self, X):
        return 6 - self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_expected_stars(self, X):
        return self.predict_proba(X) @ (6 - self.classes_)

    def predict_poor_probability(self, X):
        return self.predict_proba(X)[:, self.classes_ >= 4].sum(axis=1)
