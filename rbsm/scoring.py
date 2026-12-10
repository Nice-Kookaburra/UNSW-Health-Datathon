from collections import Counter

import numpy as np

from guardrails.data_quality import check_data_quality

# Existing RBSM risk calculation:
#   R_old = (sum of all ratings) / (5 * indicators) * 100
# Proposed:
#   R_new = 100 * (sum of all w * rating / 5) 
def calculate_risk_score(ratings, weights):
    ratings = np.asarray(ratings, dtype=float)
    weights = np.asarray(weights, dtype=float)

    quality = check_data_quality(ratings, weights)
    if not quality["valid"]:
        raise ValueError("Invalid risk ratings")
    if not quality["complete"]:
        raise ValueError("Incomplete risk ratings")

    contributions = 20 * weights * ratings

    return {
        "risk_score": float(contributions.sum()),
        "contributions": contributions.tolist()
    }


def equal_indicator_weights(indicator_names):
    count = len(indicator_names)
    if not count or len(set(indicator_names)) != count:
        raise ValueError("Expected unique indicator names")
    return np.full(count, 1 / count)


def equal_domain_weights(indicator_names, domain_mapping):
    equal_indicator_weights(indicator_names)
    missing = set(indicator_names) - set(domain_mapping)
    if missing:
        raise ValueError(f"Missing domain mappings: {sorted(missing)}")
    domains = [domain_mapping[name] for name in indicator_names]
    counts = Counter(domains)
    return np.array([1 / (len(counts) * counts[domain]) for domain in domains])
