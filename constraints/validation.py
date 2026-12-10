import numpy as np


def validate_weights(
    weights,
    indicator_names,
    bounds,
    domain_mapping,
    domain_limits=None,
    tolerance=1e-6
):
    weights = np.asarray(weights, dtype=float)
    domain_limits = domain_limits or {}
    errors = []

    if weights.shape != (len(indicator_names),):
        return False, ["Incorrect weight dimensions"]

    if len(bounds) != len(indicator_names):
        return False, ["Incorrect bounds dimensions"]

    if not np.all(np.isfinite(weights)):
        return False, ["Non-finite weights"]

    if not np.isclose(
        weights.sum(),
        1.0,
        atol=tolerance,
        rtol=0
    ):
        errors.append("Weights do not sum to one")

    for name, weight, (lower, upper) in zip(
        indicator_names, weights, bounds
    ):
        if not lower - tolerance <= weight <= upper + tolerance:
            errors.append(
                f"Weight constraint violated: {name}"
            )

    for domain, (lower, upper) in domain_limits.items():
        members = [domain_mapping.get(name) == domain for name in indicator_names]
        if not any(members):
            errors.append(f"No indicators for domain {domain}")
            continue
        domain_weight = weights[members].sum()

        if not lower - tolerance <= domain_weight <= upper + tolerance:
            errors.append(
                f"Domain constraint violated: {domain}"
            )

    return len(errors) == 0, errors
