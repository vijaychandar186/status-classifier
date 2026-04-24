from dataclasses import dataclass

import numpy as np
from loguru import logger
from numpy.typing import NDArray
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

_CANDIDATES: dict[str, ClassifierMixin] = {
    "LinearSVC": LinearSVC(C=1.0, max_iter=2000),
    "SVM (RBF)": SVC(kernel="rbf", C=10.0, gamma="scale"),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

_SCORING = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float


def compare_models(
    records: list[dict[str, str]],
    cv_folds: int = 5,
) -> list[ModelResult]:
    X = [r["externalStatus"] for r in records]
    y_raw = [r["internalStatus"] for r in records]
    encoder = LabelEncoder()
    y: NDArray[np.int_] = encoder.fit_transform(y_raw)

    results: list[ModelResult] = []
    for name, clf in _CANDIDATES.items():
        logger.info("Evaluating {}", name)
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                ("clf", clf),
            ]
        )
        scores = cross_validate(
            pipeline, X, y, cv=cv_folds, scoring=_SCORING, n_jobs=-1
        )
        result = ModelResult(
            name=name,
            accuracy=float(np.mean(scores["test_accuracy"])),
            precision=float(np.mean(scores["test_precision_weighted"])),
            recall=float(np.mean(scores["test_recall_weighted"])),
            f1=float(np.mean(scores["test_f1_weighted"])),
        )
        results.append(result)

    results.sort(key=lambda r: r.f1, reverse=True)
    return results


def print_table(results: list[ModelResult]) -> None:
    col = 22
    header = (
        f"{'Model':<{col}} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
    )
    sep = "-" * len(header)
    logger.info("{}", header)
    logger.info("{}", sep)
    for r in results:
        logger.info(
            "{:<{col}} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}",
            r.name,
            r.accuracy,
            r.precision,
            r.recall,
            r.f1,
            col=col,
        )
