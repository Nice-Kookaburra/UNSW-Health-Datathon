from pathlib import Path

from config.constraint_configs import CONSTRAINT_CONFIGS

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "final_wide.csv"
RESULTS_DIR = ROOT_DIR / "results"
FACILITY_COL = "Facility_Number"
DATE_COL = "Month"
QUARTER_COL = "Target_Quarter"
TARGETS = ["Overall_Rating", "Compliance", "Quality", "Resident_Experience", "Staffing"]

WEIGHT_LOSS_INDICATORS = (
    "Unplanned Weight Loss - Consecutive",
    "Unplanned Weight Loss - Significant",
)
DOMAIN_INDICATORS = {
    "Clinical": (
        "Falls", "IAD", "Medication Incident", "Pressure Injury", "SIRS",
        *WEIGHT_LOSS_INDICATORS,
    ),
    "Customer": (
        "Complaints - Severity 1", "Net Promoter Score",
        "Quality of Consumer Experience", "Quality of Life",
    ),
    "Quality": ("ACQSC Non compliance",),
    "Operational": ("Care Minutes", "Contribution Margin FYTD", "Occupancy", "RN Minutes"),
    "People": (
        "Absenteeism", "Annualised Turnover less than 6 months tenure",
        "Annualised Turnover overall", "Injury Rate as % Workforce",
    ),
}
DOMAIN_MAPPING = {
    indicator: domain
    for domain, indicators in DOMAIN_INDICATORS.items()
    for indicator in indicators
}
ALL_INDICATORS = tuple(DOMAIN_MAPPING)
FEATURE_CONFIGS = {
    "F0": tuple(name for name in ALL_INDICATORS if name not in WEIGHT_LOSS_INDICATORS),
    "F1": ALL_INDICATORS,
}

TARGET_MONTHS = (1, 4, 7, 10)
LOOKBACK_MONTHS = 3
MIN_AVAILABLE_MONTHS = 2
VALIDATION_START = "2026-04-01"
TEST_START = "2026-07-01"
RANDOM_SEED = 42
FACILITY_TRAIN_FRACTION = 0.60
REGULARISATION_VALUES = (0.001, 0.01, 0.1)
