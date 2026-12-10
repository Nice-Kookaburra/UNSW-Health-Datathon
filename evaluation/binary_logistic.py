"""Compare binary logistic regression with Approach A on saved temporal splits."""

from sklearn.linear_model import LogisticRegression

from evaluation import binary_benchmark


def estimators(_y_train):
    for C in (0.01, 0.1, 1.0, 10.0):
        for class_weight in (None, "balanced"):
            yield (
                {"C": C, "class_weight": class_weight or "none"},
                LogisticRegression(C=C, class_weight=class_weight, max_iter=1000),
            )


def compare(run_dir, k=10):
    return binary_benchmark.compare(run_dir, k, "Logistic", estimators)


if __name__ == "__main__":
    binary_benchmark.run_cli(__doc__, compare)
