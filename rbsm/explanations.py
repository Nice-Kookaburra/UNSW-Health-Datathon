import pandas as pd

from rbsm.scoring import calculate_risk_score


def explain_risk_score(
    indicator_names,
    ratings,
    weights,
    domain_mapping
):
    if len(set(indicator_names)) != len(indicator_names):
        raise ValueError("Duplicate indicator names")
    missing = set(indicator_names) - set(domain_mapping)
    if missing:
        raise ValueError(f"Missing domain mappings: {sorted(missing)}")
    score = calculate_risk_score(ratings, weights)
    df = pd.DataFrame({
        "indicator": indicator_names,
        "rating": ratings,
        "weight": weights
    })

    df["domain"] = df["indicator"].map(
        domain_mapping
    )

    df["weight_pct"] = df["weight"] * 100

    df["risk_contribution"] = score["contributions"]

    domain_summary = (
        df.groupby("domain")[
            ["weight_pct", "risk_contribution"]
        ]
        .sum()
        .reset_index()
    )

    return {
        "indicator_summary": df.sort_values(
            "risk_contribution",
            ascending=False
        ),
        "domain_summary": domain_summary
    }
