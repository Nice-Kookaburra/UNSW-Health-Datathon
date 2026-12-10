import numpy as np

# Confiurable indicator and domain constraints
# There could be some additional limits that could be added.
def get_domain_constraints(
    indicator_names,
    domain_mapping,
    domain_limits=None
):
    domain_limits = domain_limits or {}
    constraints = []
    missing = set(indicator_names) - set(domain_mapping)
    if domain_limits and missing:
        raise ValueError(f"Missing domain mappings: {sorted(missing)}")

    for domain, (lower, upper) in domain_limits.items():

        if not 0 <= lower <= upper <= 1:
            raise ValueError(
                f"Invalid bounds for {domain}"
            )

        indices = [
            i for i, name in enumerate(indicator_names)
            if domain_mapping[name] == domain
        ]

        if not indices:
            raise ValueError(
                f"No indicators for domain {domain}"
            )

        constraints.append({
            "type": "ineq",
            "fun": lambda theta, idx=indices, lo=lower:
                np.sum(theta[idx]) - lo
        })

        constraints.append({
            "type": "ineq",
            "fun": lambda theta, idx=indices, hi=upper:
                hi - np.sum(theta[idx])
        })

    return constraints
