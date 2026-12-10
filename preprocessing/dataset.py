import numpy as np
import pandas as pd

from config.settings import (
    ALL_INDICATORS, DATE_COL, FACILITY_COL, LOOKBACK_MONTHS, MIN_AVAILABLE_MONTHS,
    QUARTER_COL, TARGET_MONTHS, TARGETS,
)

AGGREGATIONS = ("mean", "max", "latest", "recency")


def load_monthly_data(path):
    df = pd.read_csv(path, dtype={FACILITY_COL: "string"})
    required = [FACILITY_COL, DATE_COL, *ALL_INDICATORS, *TARGETS]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[FACILITY_COL] = df[FACILITY_COL].str.strip()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="raise").dt.to_period("M")
    if df[[FACILITY_COL, DATE_COL]].isna().any().any() or df[FACILITY_COL].eq("").any():
        raise ValueError("Every row needs a facility and month")
    if df.duplicated([FACILITY_COL, DATE_COL]).any():
        raise ValueError("Duplicate facility-month records")

    for column in (*ALL_INDICATORS, *TARGETS):
        values = pd.to_numeric(df[column], errors="raise")
        observed = values.dropna()
        valid = observed.between(0, 5) if column in ALL_INDICATORS else observed.isin(range(1, 6))
        if not valid.all():
            raise ValueError(f"Invalid ratings in {column}")
        df[column] = values.astype(float)
    return df.sort_values([DATE_COL, FACILITY_COL]).reset_index(drop=True)


def build_quarterly_dataset(
    monthly, indicator_names=ALL_INDICATORS, aggregation="mean",
    target_months=TARGET_MONTHS, min_available_months=MIN_AVAILABLE_MONTHS,
):
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    if not 1 <= min_available_months <= LOOKBACK_MONTHS:
        raise ValueError("Minimum history must be between one and the lookback length")
    if not target_months or not set(target_months) <= set(range(1, 13)):
        raise ValueError("Target months must be integers from 1 to 12")

    names = list(indicator_names)
    history = monthly.set_index([FACILITY_COL, DATE_COL], drop=False)
    snapshots = monthly.loc[
        monthly[DATE_COL].dt.month.isin(target_months) & monthly[TARGETS].notna().any(axis=1)
    ]
    rows = []
    recency = np.arange(1, LOOKBACK_MONTHS + 1)
    for facility, month, *outcomes in snapshots[[FACILITY_COL, DATE_COL, *TARGETS]].itertuples(
        index=False, name=None
    ):
        months = pd.period_range(end=month - 1, periods=LOOKBACK_MONTHS, freq="M")
        index = pd.MultiIndex.from_product([[facility], months])
        window = history.reindex(index)
        if window[DATE_COL].count() < min_available_months:
            continue
        ratings = window[names]
        available = ratings.notna()
        if aggregation == "mean":
            aggregated = ratings.mean()
        elif aggregation == "max":
            aggregated = ratings.max()
        elif aggregation == "latest":
            aggregated = ratings.iloc[-1]
        else:
            denominator = available.mul(recency, axis=0).sum().replace(0, np.nan)
            aggregated = ratings.mul(recency, axis=0).sum() / denominator
        aggregated = aggregated.where(available.sum() >= min_available_months)
        rows.append({
            FACILITY_COL: facility, QUARTER_COL: month.to_timestamp(),
            **aggregated.to_dict(), **dict(zip(TARGETS, outcomes)),
        })
    return pd.DataFrame(rows, columns=[FACILITY_COL, QUARTER_COL, *names, *TARGETS])
