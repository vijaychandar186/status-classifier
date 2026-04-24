from pathlib import Path

import pytest

import app.api as api_module
import app.pipeline as status_pipeline
from app.data import load_dataset
from app.evaluate import evaluate

# 5 classes × 20 samples = 100 records; enough for stratified CV and split
_SAMPLE_RECORDS = [
    {"externalStatus": "PORT OUT", "internalStatus": "Port Out"},
    {"externalStatus": "TERMINAL IN", "internalStatus": "Inbound Terminal"},
    {"externalStatus": "ARRIVAL", "internalStatus": "Arrived"},
    {"externalStatus": "DEPARTURE", "internalStatus": "Departed"},
    {"externalStatus": "CUSTOMS CLEARED", "internalStatus": "Cleared"},
] * 20


def test_load_dataset_returns_records() -> None:
    records = load_dataset()
    assert len(records) > 0
    assert "externalStatus" in records[0]
    assert "internalStatus" in records[0]


def test_fit_returns_artifacts(tmp_path: Path) -> None:
    pipeline, encoder, X_test, y_test = status_pipeline.fit(
        _SAMPLE_RECORDS, artifact_dir=tmp_path, cv_folds=2
    )
    assert pipeline is not None
    assert encoder is not None
    assert len(X_test) > 0
    assert len(y_test) > 0
    assert (tmp_path / "pipeline.joblib").exists()
    assert (tmp_path / "encoder.joblib").exists()


def test_evaluate_returns_valid_metrics(tmp_path: Path) -> None:
    pipeline, _, X_test, y_test = status_pipeline.fit(
        _SAMPLE_RECORDS, artifact_dir=tmp_path, cv_folds=2
    )
    metrics = evaluate(pipeline, X_test, y_test)
    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_predict_known_status(tmp_path: Path) -> None:
    pipeline, encoder, _, _ = status_pipeline.fit(
        _SAMPLE_RECORDS, artifact_dir=tmp_path, cv_folds=2
    )
    result = status_pipeline.predict("PORT OUT", pipeline, encoder)
    assert result == "Port Out"


def test_load_roundtrip(tmp_path: Path) -> None:
    status_pipeline.fit(_SAMPLE_RECORDS, artifact_dir=tmp_path, cv_folds=2)
    loaded_pipeline, loaded_encoder = status_pipeline.load(artifact_dir=tmp_path)
    result = status_pipeline.predict("TERMINAL IN", loaded_pipeline, loaded_encoder)
    assert result == "Inbound Terminal"


def test_compare_models_returns_all_candidates(tmp_path: Path) -> None:  # noqa: ARG001
    from app.compare import compare_models, _CANDIDATES

    results = compare_models(_SAMPLE_RECORDS, cv_folds=2)
    assert len(results) == len(_CANDIDATES)
    for r in results:
        assert 0.0 <= r.accuracy <= 1.0
        assert 0.0 <= r.f1 <= 1.0
    # sorted descending by F1
    assert results[0].f1 >= results[-1].f1


def test_api_predict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fitted_pipeline, encoder, _, _ = status_pipeline.fit(
        _SAMPLE_RECORDS, artifact_dir=tmp_path, cv_folds=2
    )
    monkeypatch.setattr(
        api_module, "load", lambda artifact_dir=None: (fitted_pipeline, encoder)
    )

    from fastapi.testclient import TestClient

    with TestClient(api_module.app) as client:
        response = client.post("/predict/", json={"externalStatus": "PORT OUT"})

    assert response.status_code == 200
    assert response.json()["internalStatus"] == "Port Out"
