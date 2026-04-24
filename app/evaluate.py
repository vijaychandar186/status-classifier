import numpy as np
from loguru import logger
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline


def evaluate(
    pipeline: Pipeline,
    X_test: list[str],
    y_test: NDArray[np.int_],
) -> dict[str, float]:
    y_pred: NDArray[np.int_] = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
    }
    for name, value in metrics.items():
        logger.info("{}: {:.4f}", name.capitalize(), value)
    return metrics
