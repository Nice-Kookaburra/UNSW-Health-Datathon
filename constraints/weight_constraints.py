import numpy as np

# Non-negative weights + weight bounds between 0 and 1.
#   i.e. 0 <= w_i <= 1
# Optionally we can set limits to each weight
#   i.e. l_i <= w_i <= u_i

def get_weight_bounds(
    indicator_names,
    indicator_limits=None,
    *,
    default_bounds=(0.0, 1.0),
):
    indicator_limits = indicator_limits or {}
    if not len(indicator_names) or len(set(indicator_names)) != len(indicator_names):
        raise ValueError("Expected unique indicator names")
    unknown = set(indicator_limits) - set(indicator_names)
    if unknown:
        raise ValueError(f"Unknown indicators: {sorted(unknown)}")

    bounds = [indicator_limits.get(name, default_bounds) for name in indicator_names]
    for name, (lower, upper) in zip(indicator_names, bounds):
        if not 0 <= lower <= upper <= 1:
            raise ValueError(f"Invalid weight bounds for {name}")
    return bounds

# Sum-to-one weights: All weights sum to one.
def get_weight_constraints(n_indicators):
    return [
        {
            "type": "eq",
            "fun": lambda theta: (
                np.sum(theta[:n_indicators]) - 1.0
            )
        }
    ]
