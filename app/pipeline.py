from pathlib import Path

import joblib
import numpy as np
from loguru import logger
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

_ARTIFACT_DIR = Path(__file__).parent.parent / "data" / "models"


def _create_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("svm", LinearSVC(C=1.0, max_iter=2000)),
        ]
    )


def fit(
    records: list[dict[str, str]],
    artifact_dir: Path | None = None,
    test_size: float = 0.2,
    cv_folds: int = 5,
) -> tuple[Pipeline, LabelEncoder, list[str], NDArray[np.int_]]:
    directory = artifact_dir or _ARTIFACT_DIR
    directory.mkdir(parents=True, exist_ok=True)

    X = [r["externalStatus"] for r in records]
    y_raw = [r["internalStatus"] for r in records]

    encoder = LabelEncoder()
    y: NDArray[np.int_] = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    pipeline = _create_pipeline()
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv_folds, scoring="accuracy", n_jobs=-1
    )
    logger.info("CV accuracy: {:.4f} ± {:.4f}", cv_scores.mean(), cv_scores.std())

    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, directory / "pipeline.joblib")
    joblib.dump(encoder, directory / "encoder.joblib")
    logger.info("Artifacts saved to {}", directory)

    return pipeline, encoder, X_test, y_test


def load(artifact_dir: Path | None = None) -> tuple[Pipeline, LabelEncoder]:
    directory = artifact_dir or _ARTIFACT_DIR
    pipeline: Pipeline = joblib.load(directory / "pipeline.joblib")
    encoder: LabelEncoder = joblib.load(directory / "encoder.joblib")
    return pipeline, encoder


def predict(external_status: str, pipeline: Pipeline, encoder: LabelEncoder) -> str:
    y_pred: NDArray[np.int_] = pipeline.predict([external_status])
    result: NDArray[np.str_] = encoder.inverse_transform(y_pred)
    return str(result[0])
