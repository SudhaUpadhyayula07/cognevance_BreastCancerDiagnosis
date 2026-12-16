"""
api.py
-------
FastAPI service exposing the trained tumor-classification model as a
/predict endpoint. Loads best_model.joblib and scaler.joblib produced by
train_models.py.

Run with: uvicorn api:app --reload
Then visit http://127.0.0.1:8000/docs for interactive API testing.
"""

import json
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Breast Cancer Diagnosis Prediction API",
    description="Predicts malignant vs benign tumor classification from cell nuclei measurements.",
    version="1.0.0",
)

model = joblib.load("best_model.joblib")
scaler = joblib.load("scaler.joblib")

with open("feature_names.json") as f:
    FEATURE_NAMES = json.load(f)

with open("target_names.json") as f:
    TARGET_NAMES = json.load(f)  # ['malignant', 'benign']


class PredictionRequest(BaseModel):
    # 30 numeric features, matching FEATURE_NAMES order exactly
    features: List[float] = Field(
        ..., min_length=30, max_length=30,
        description="30 numeric features in the exact order of feature_names.json"
    )


class PredictionResponse(BaseModel):
    prediction: str
    prediction_code: int
    confidence: float
    class_probabilities: dict


@app.get("/")
def root():
    return {
        "message": "Breast Cancer Diagnosis Prediction API is running.",
        "docs": "/docs",
        "feature_count": len(FEATURE_NAMES),
        "feature_order": FEATURE_NAMES,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if len(request.features) != len(FEATURE_NAMES):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(FEATURE_NAMES)} features, got {len(request.features)}."
        )

    X = np.array(request.features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    pred_code = int(model.predict(X_scaled)[0])
    probs = model.predict_proba(X_scaled)[0]

    return PredictionResponse(
        prediction=TARGET_NAMES[pred_code],
        prediction_code=pred_code,
        confidence=round(float(max(probs)), 4),
        class_probabilities={
            TARGET_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)
        },
    )
