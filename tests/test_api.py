"""Pytest suite for the FastAPI fraud inference service (app/api.py)."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.api import app
from src.baseline import load_and_split_by_time
from src.config import DATA_DIR


@pytest.fixture(scope="module")
def test_data():
    """Load real chronological test transactions once for API tests."""
    _, X_test, _, y_test = load_and_split_by_time(DATA_DIR / "creditcard.csv")
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


@pytest.fixture(scope="module")
def client():
    """Create FastAPI TestClient with startup lifespan triggered."""
    with TestClient(app) as test_client:
        yield test_client


def row_to_payload(row) -> dict:
    """Convert a pandas Series transaction row into a JSON-ready dict."""
    return {col: float(row[col]) for col in row.index}


def test_health_endpoint(client):
    """GET /health returns status ok and loaded threshold."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert abs(body["threshold"] - 0.2682) < 1e-4


def test_predict_valid_input_with_shap(client, test_data):
    """POST /predict returns valid fields and optional top-5 SHAP reasons."""
    X_test, _ = test_data
    payload = row_to_payload(X_test.iloc[0])

    resp = client.post("/predict?include_shap=true", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in ("FRAUD", "LEGIT")
    assert abs(body["threshold"] - 0.2682) < 1e-4
    assert "XGBoost" in body["model_version"]
    assert len(body["top_shap_reasons"]) == 5
    assert "anonymized" in body["shap_note"].lower()


def test_predict_missing_field_returns_422(client, test_data):
    """POST /predict returns 422 when a required field is missing."""
    X_test, _ = test_data
    payload = row_to_payload(X_test.iloc[0])
    del payload["Amount"]

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_wrong_type_returns_422(client, test_data):
    """POST /predict returns 422 when a field has wrong type or invalid value."""
    X_test, _ = test_data
    payload = row_to_payload(X_test.iloc[0])
    payload["Amount"] = "not-a-number"

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_negative_amount_returns_422(client, test_data):
    """POST /predict returns 422 for negative Amount."""
    X_test, _ = test_data
    payload = row_to_payload(X_test.iloc[0])
    payload["Amount"] = -10.0

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_known_fraud_is_flagged(client, test_data):
    """A known true-positive fraud row from Test is flagged as FRAUD."""
    X_test, y_test = test_data
    # First fraud row in test set (index 1867 is TP_1 from src/explain.py)
    fraud_idx = int(np.where(y_test.values == 1)[0][0])
    payload = row_to_payload(X_test.iloc[fraud_idx])

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "FRAUD"
    assert body["fraud_probability"] >= body["threshold"]


def test_predict_known_legit_is_not_flagged(client, test_data):
    """A known legit row from Test is scored as LEGIT."""
    X_test, y_test = test_data
    legit_idx = int(np.where(y_test.values == 0)[0][0])
    payload = row_to_payload(X_test.iloc[legit_idx])

    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "LEGIT"
    assert body["fraud_probability"] < body["threshold"]


def test_predict_batch(client, test_data):
    """POST /predict_batch scores multiple transactions and counts frauds."""
    X_test, y_test = test_data
    fraud_idx = int(np.where(y_test.values == 1)[0][0])
    legit_idx = int(np.where(y_test.values == 0)[0][0])

    batch_payload = {
        "transactions": [
            row_to_payload(X_test.iloc[legit_idx]),
            row_to_payload(X_test.iloc[fraud_idx]),
        ]
    }
    resp = client.post("/predict_batch", json=batch_payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["count"] == 2
    assert body["fraud_count"] == 1
    assert body["predictions"][0]["decision"] == "LEGIT"
    assert body["predictions"][1]["decision"] == "FRAUD"
