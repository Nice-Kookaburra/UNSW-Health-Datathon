from decimal import Decimal

import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import (
    FACILITY_COL, FACILITY_TRAIN_FRACTION, QUARTER_COL, RANDOM_SEED, TEST_START, VALIDATION_START,
)


def _require_nonempty(train, validation, test):
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("The split requires nonempty train, validation and test sets")
    return train, validation, test


def temporal_split(df, validation_start=VALIDATION_START, test_start=TEST_START):
    dates = pd.to_datetime(df[QUARTER_COL])
    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)
    if validation_start >= test_start:
        raise ValueError("Validation must start before test")
    return _require_nonempty(
        df.loc[dates < validation_start].copy(),
        df.loc[(dates >= validation_start) & (dates < test_start)].copy(),
        df.loc[dates >= test_start].copy(),
    )


def facility_split(df, random_seed=RANDOM_SEED, train_fraction=FACILITY_TRAIN_FRACTION):
    facilities = sorted(df[FACILITY_COL].unique())
    if len(facilities) < 3:
        raise ValueError("Facility splitting requires at least three distinct facilities")
    if not 0 < train_fraction < 1:
        raise ValueError("Facility training fraction must be between zero and one")
    requested_count = int(len(facilities) * Decimal(str(train_fraction)))
    train_count = min(len(facilities) - 2, max(1, requested_count))
    train, held_out = train_test_split(
        facilities, train_size=train_count, random_state=random_seed
    )
    validation, test = train_test_split(held_out, test_size=0.5, random_state=random_seed)
    return _require_nonempty(
        *(df.loc[df[FACILITY_COL].isin(group)].copy() for group in (train, validation, test))
    )
