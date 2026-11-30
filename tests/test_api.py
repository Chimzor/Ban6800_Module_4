"""API tests: the service must be usable and must refuse to be a decision system."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402

client = TestClient(app)

VALID = {
    "gender": "Female",
    "age": 34,
    "region": "England",
    "job_classification": "White Collar",
    "tenure_days": 120,
    "marketing_consent": True,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_status"] == "withheld"


def test_predict_returns_a_bounded_score():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["high_value_probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert len(body["top_drivers"]) == 3


def test_predict_refuses_decision_use():
    body = client.post("/predict", json=VALID).json()
    assert body["decision_use"] == "prohibited"
    assert body["model_status"] == "withheld"
    assert body["human_approval_required"] is True


def test_predict_respects_consent():
    body = client.post("/predict", json={**VALID, "marketing_consent": False}).json()
    assert body["eligible_for_outreach"] is False


@pytest.mark.parametrize("age", [17, 101, 0, -5])
def test_predict_rejects_out_of_range_age(age):
    response = client.post("/predict", json={**VALID, "age": age})
    assert response.status_code == 422


def test_predict_rejects_unknown_region():
    response = client.post("/predict", json={**VALID, "region": "Mars"})
    assert response.status_code == 422


def test_model_card_is_served():
    response = client.get("/model-card")
    assert response.status_code == 200
    assert "WITHHELD" in response.text


def test_metrics_endpoint_reports_the_null():
    body = client.get("/metrics").json()
    assert body["status"] == "withheld"
    assert body["test"]["roc_auc"] < 0.60
