"""Day 3 API. Run train.py before starting Uvicorn."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sentiment import analyse_feedback

log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).with_name("telco-churn.joblib")
Contract = Literal["Month-to-month", "One year", "Two year"]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)
    Contract: Contract


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Features] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    churn_probability: float = Field(ge=0, le=1)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


def infer(items: list[Features]) -> list[Prediction]:
    try:
        frame = pd.DataFrame([item.model_dump() for item in items])
        frame["TotalCharges"] = frame["TotalCharges"].astype(float)
        model = app.state.model
        yes_column = list(model.classes_).index(1)
        probabilities = model.predict_proba(frame)[:, yes_column]
        return [
            Prediction(prediction="Yes" if score > 0.5 else "No",
                       churn_probability=float(score))
            for score in probabilities
        ]
    except Exception:
        log.exception("Churn inference failed")
        raise HTTPException(500, "Prediction unavailable")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features) -> Prediction:
    return infer([features])[0]


@app.post("/batch_predict")
def batch_predict(batch: Batch) -> BatchPrediction:
    return BatchPrediction(predictions=infer(batch.items))


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Feedback cannot be blank")
        return value


class SentimentPrediction(BaseModel):
    sentiment: Literal["POSITIVE", "NEGATIVE"]
    score: float = Field(ge=0, le=1)


@app.post("/sentiment", tags=["Day 5"])
def sentiment(feedback: Feedback) -> SentimentPrediction:
    try:
        return SentimentPrediction(**analyse_feedback(feedback.text))
    except Exception:
        log.exception("Sentiment model unavailable")
        raise HTTPException(
            503, "Sentiment unavailable. Check Day 5 dependencies and model cache."
        )
