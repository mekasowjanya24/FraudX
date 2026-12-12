"""FastAPI inference service for the FraudX fraud detection model.

Features:
- Loads saved XGBoost pipeline, threshold, and SHAP TreeExplainer ONCE at startup.
- Validates every input field strictly via Pydantic (returns 422 on bad input).
- Never logs raw card features (Time, Amount, V1..V28) to protect privacy.
- Optional ?include_shap=true returns top-5 SHAP feature contributions.
"""

from contextlib import asynccontextmanager
import logging
import math
from typing import List, Optional

from fastapi import FastAPI, Query
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
import shap

from src.config import MODELS_DIR

# Configure logger; only log aggregate counts/decisions, never raw card features
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraudx.api")

PIPELINE_PATH = MODELS_DIR / "xgb_fraud_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.joblib"

SHAP_PRIVACY_NOTE = (
    "V1-V28 are anonymized PCA components from original bank features; "
    "SHAP shows which model inputs drove this score, not human merchant/user reasons."
)

# Holds loaded model artifacts in memory after startup
artifacts = {}


def load_artifacts() -> dict:
    """Load saved pipeline, threshold metadata, and SHAP explainer once."""
    if not artifacts:
        pipeline = joblib.load(PIPELINE_PATH)
        metadata = joblib.load(METADATA_PATH)
        xgb_classifier = pipeline.named_steps["classifier"]
        explainer = shap.TreeExplainer(xgb_classifier)

        artifacts["pipeline"] = pipeline
        artifacts["feature_pipeline"] = pipeline[:-1]
        artifacts["explainer"] = explainer
        artifacts["threshold"] = float(metadata["threshold"])
        artifacts["model_version"] = str(metadata["model_name"])
        artifacts["feature_columns"] = list(metadata["raw_input_columns"])

        logger.info(
            "Loaded model=%s threshold=%.4f",
            artifacts["model_version"],
            artifacts["threshold"],
        )
    return artifacts


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artifacts once when FastAPI starts up."""
    load_artifacts()
    yield
    artifacts.clear()


app = FastAPI(
    title="FraudX Adaptive Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


class TransactionInput(BaseModel):
    """Schema for a single credit card transaction (Time, V1..V28, Amount)."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., ge=0.0, description="Seconds elapsed since first transaction")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount")

    @field_validator("*")
    @classmethod
    def check_finite_number(cls, value: float) -> float:
        """Reject NaN or infinite values with a clear 422 validation error."""
        if not math.isfinite(value):
            raise ValueError("Value must be a finite number (not NaN or inf).")
        return value


class BatchTransactionInput(BaseModel):
    """Schema for a batch of transactions."""

    transactions: List[TransactionInput] = Field(..., min_length=1, max_length=5000)


class ShapReason(BaseModel):
    """Single top SHAP feature contribution."""

    feature: str
    shap_value: float
    effect: str


class PredictionOutput(BaseModel):
    """Prediction response for a single transaction."""

    fraud_probability: float
    decision: str
    threshold: float
    model_version: str
    top_shap_reasons: Optional[List[ShapReason]] = None
    shap_note: Optional[str] = None


class BatchPredictionOutput(BaseModel):
    """Prediction response for a batch of transactions."""

    count: int
    fraud_count: int
    predictions: List[PredictionOutput]


def score_dataframe(df: pd.DataFrame, include_shap: bool = False) -> List[PredictionOutput]:
    """Run saved pipeline on a DataFrame of transactions and format responses."""
    state = load_artifacts()
    pipeline = state["pipeline"]
    threshold = state["threshold"]
    model_version = state["model_version"]
    ordered_df = df[state["feature_columns"]]

    probs = pipeline.predict_proba(ordered_df)[:, 1]

    shap_values_matrix = None
    transformed_cols = None
    if include_shap:
        transformed = state["feature_pipeline"].transform(ordered_df)
        transformed_cols = list(transformed.columns)
        shap_values_matrix = state["explainer"].shap_values(transformed)

    results = []
    for row_idx in range(len(ordered_df)):
        prob = float(probs[row_idx])
        decision = "FRAUD" if prob >= threshold else "LEGIT"

        reasons = None
        note = None
        if include_shap and shap_values_matrix is not None:
            row_shap = shap_values_matrix[row_idx]
            top_indices = np.argsort(np.abs(row_shap))[::-1][:5]
            reasons = []
            for feat_idx in top_indices:
                val = float(row_shap[feat_idx])
                effect = "increases fraud risk" if val > 0 else "decreases fraud risk"
                reasons.append(
                    ShapReason(
                        feature=transformed_cols[feat_idx],
                        shap_value=round(val, 4),
                        effect=effect,
                    )
                )
            note = SHAP_PRIVACY_NOTE

        results.append(
            PredictionOutput(
                fraud_probability=round(prob, 6),
                decision=decision,
                threshold=threshold,
                model_version=model_version,
                top_shap_reasons=reasons,
                shap_note=note,
            )
        )

    return results


@app.get("/health")
def health_check() -> dict:
    """Confirm the service is up and the model is loaded."""
    state = load_artifacts()
    return {
        "status": "ok",
        "model_version": state["model_version"],
        "threshold": state["threshold"],
    }


@app.post("/predict", response_model=PredictionOutput)
def predict_single(
    tx: TransactionInput,
    include_shap: bool = Query(default=False, description="Include top-5 SHAP features"),
) -> PredictionOutput:
    """Score one transaction; never logs raw feature values."""
    df = pd.DataFrame([tx.model_dump()])
    output = score_dataframe(df, include_shap=include_shap)[0]
    logger.info("Scored 1 transaction -> decision=%s", output.decision)
    return output


@app.post("/predict_batch", response_model=BatchPredictionOutput)
def predict_batch(
    payload: BatchTransactionInput,
    include_shap: bool = Query(default=False, description="Include top-5 SHAP features"),
) -> BatchPredictionOutput:
    """Score a batch of transactions; logs only counts, never raw features."""
    rows = [item.model_dump() for item in payload.transactions]
    df = pd.DataFrame(rows)
    outputs = score_dataframe(df, include_shap=include_shap)
    fraud_count = sum(1 for item in outputs if item.decision == "FRAUD")

    logger.info("Scored batch count=%d fraud_count=%d", len(outputs), fraud_count)
    return BatchPredictionOutput(
        count=len(outputs),
        fraud_count=fraud_count,
        predictions=outputs,
    )
