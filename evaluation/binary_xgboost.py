"""Compare binary XGBoost with Approach A on saved temporal splits."""

from sklearn.model_selection import ParameterGrid
from xgboost import XGBClassifier

from config.settings import RANDOM_SEED
from evaluation import binary_benchmark


def estimators(y_train):
    positive_weight = int((~y_train).sum()) / int(y_train.sum())
    grid = ParameterGrid({
        "max_depth": [1, 2, 3],
        "n_estimators": [25, 75, 150],
        "scale_pos_weight": sorted({1.0, positive_weight}),
    })
    for parameters in grid:
        yield parameters, XGBClassifier(
            objective="binary:logistic", tree_method="hist", learning_rate=0.1,
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=1, **parameters,
        )


def compare(run_dir, k=10):
    return binary_benchmark.compare(run_dir, k, "XGBoost", estimators)


if __name__ == "__main__":
    binary_benchmark.run_cli(__doc__, compare)
