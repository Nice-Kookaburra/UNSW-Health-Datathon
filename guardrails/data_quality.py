import numpy as np


def check_data_quality(ratings, weights):
    ratings = np.asarray(ratings, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if ratings.ndim != 1 or ratings.shape != weights.shape:
        raise ValueError("Incorrect input dimensions")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid weight vector")
    if not np.isclose(weights.sum(), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Weights must sum to one")

    missing = np.isnan(ratings)

    invalid = (
        np.isinf(ratings)
        | (~missing & ((ratings < 0) | (ratings > 5)))
    )

    available = ~missing & ~invalid

    return {
        "count_coverage": float(available.mean()),
        "weighted_coverage": float(
            weights[available].sum()
        ),
        "missing_count": int(missing.sum()),
        "invalid_count": int(invalid.sum()),
        "complete": bool(available.all()),
        "valid": not bool(invalid.any())
    }
