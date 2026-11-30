"""FastAPI scoring service for the BAN6800 Module 4 probe.

The endpoint deliberately refuses to present itself as a decision system. It
returns a probability, a risk band and the leading SHAP drivers, and it stamps
every response with ``decision_use: prohibited`` and ``model_status: withheld``.
That is the API-level expression of the release gate described in the report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "models" / "model.joblib"
CARD_PATH = ROOT / "docs" / "MODEL_CARD.md"
METRICS_PATH = ROOT / "artifacts" / "training_results.json"

if not BUNDLE_PATH.exists():  # pragma: no cover - startup guard
    raise RuntimeError(
        f"serialized model not found at {BUNDLE_PATH}. Run `python -m src.run_all` first."
    )

BUNDLE = joblib.load(BUNDLE_PATH)
PIPELINE = BUNDLE["pipeline"]
PREPROCESSOR = BUNDLE["preprocessor"]
ESTIMATOR = BUNDLE["estimator"]
FEATURE_NAMES = BUNDLE["feature_names"]
THRESHOLD = float(BUNDLE["threshold"])
EXPLAINER = shap.TreeExplainer(ESTIMATOR)

MODEL_CARD = CARD_PATH.read_text(encoding="utf-8") if CARD_PATH.exists() else "Model card not generated."
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

app = FastAPI(
    title="BAN6800 Module 4 — high-value probe",
    version="0.1.0",
    description=(
        "Validation probe for the Module 3 extract. WITHHELD: not approved for any "
        "customer decision. Every response carries decision_use=prohibited."
    ),
)


class CustomerFeatures(BaseModel):
    gender: Literal["Male", "Female"] = Field(description="Protected attribute; audited, also used as a feature.")
    age: int = Field(ge=18, le=100, description="Age in years at the snapshot date.")
    region: Literal["England", "Scotland", "Wales", "Northern Ireland"]
    job_classification: Literal["White Collar", "Blue Collar", "Other"]
    tenure_days: int = Field(ge=0, le=365, description="Days since the account was opened.")
    marketing_consent: bool = Field(default=False, description="CRM consent flag. False suppresses any outreach recommendation.")


class Driver(BaseModel):
    feature: str
    shap_log_odds: float
    direction: Literal["increases", "decreases"]


class PredictionResponse(BaseModel):
    high_value_probability: float
    risk_band: Literal["low", "medium", "high"]
    operating_threshold: float
    top_drivers: list[Driver]
    model_name: str
    model_status: Literal["withheld"]
    decision_use: Literal["prohibited"]
    human_approval_required: bool
    eligible_for_outreach: bool
    explanation: str


def _band(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"


def _explain(frame: pd.DataFrame) -> list[Driver]:
    matrix = np.asarray(PREPROCESSOR.transform(frame), dtype=float)
    values = EXPLAINER.shap_values(matrix)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 1]
    row = values[0]
    order = np.argsort(np.abs(row))[::-1][:3]
    return [
        Driver(
            feature=FEATURE_NAMES[i],
            shap_log_odds=round(float(row[i]), 4),
            direction="increases" if row[i] >= 0 else "decreases",
        )
        for i in order
    ]


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_status": BUNDLE["validation_status"],
        "model_name": BUNDLE["model_name"],
        "threshold": THRESHOLD,
        "features": BUNDLE["raw_features"],
    }


@app.get("/model-card", response_class=PlainTextResponse)
def model_card() -> str:
    return MODEL_CARD


@app.get("/metrics")
def metrics() -> dict[str, object]:
    best = METRICS.get("best_model")
    if not best:
        raise HTTPException(status_code=503, detail="training artefacts not available")
    return {
        "best_model": best,
        "test": METRICS["results"][best]["test"],
        "auc_interval": METRICS["results"][best]["auc"],
        "permutation": METRICS["results"][best]["permutation"],
        "status": "withheld",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    frame = pd.DataFrame(
        [
            {
                "gender": payload.gender,
                "age": payload.age,
                "region": payload.region,
                "job_classification": payload.job_classification,
                "tenure_days": payload.tenure_days,
            }
        ]
    )
    try:
        score = float(PIPELINE.predict_proba(frame)[:, 1][0])
        drivers = _explain(frame)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"scoring failed: {exc}") from exc

    return PredictionResponse(
        high_value_probability=round(score, 4),
        risk_band=_band(score),
        operating_threshold=round(THRESHOLD, 4),
        top_drivers=drivers,
        model_name=BUNDLE["model_name"],
        model_status="withheld",
        decision_use="prohibited",
        human_approval_required=True,
        eligible_for_outreach=bool(payload.marketing_consent),
        explanation=(
            "This score is a validation artefact from a probe with no demonstrated "
            "discrimination (test AUC "
            f"{METRICS.get('results', {}).get(BUNDLE['model_name'], {}).get('test', {}).get('roc_auc', float('nan')):.3f}). "
            "It must not be used to decide anything about a customer."
        ),
    )
