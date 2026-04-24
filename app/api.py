from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger
from pydantic import BaseModel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from app.pipeline import load
from app.pipeline import predict as predict_fn


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Loading model artifacts")
    app_instance.state.pipeline, app_instance.state.encoder = load()
    logger.info("Model ready")
    yield


app = FastAPI(title="Status Classifier API", lifespan=lifespan)


class PredictRequest(BaseModel):
    externalStatus: str


class PredictResponse(BaseModel):
    internalStatus: str


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "docs": "/docs"}


@app.post("/predict/", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    pipeline: Pipeline = app.state.pipeline
    encoder: LabelEncoder = app.state.encoder
    internal = predict_fn(request.externalStatus, pipeline, encoder)
    logger.info("'{}' -> '{}'", request.externalStatus, internal)
    return PredictResponse(internalStatus=internal)
