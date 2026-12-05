"""Scoring API: probability that an indebted household depends mainly on informal credit,
with the top reasons (SHAP contributions) for each prediction.

    uvicorn api.main:app --reload        # docs at http://localhost:8000/docs
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

from credit_exclusion.explain import top_reasons
from credit_exclusion.features import CATEGORICAL_FEATURES, FEATURES, to_features

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))
STATE: dict = {}

# Request schema generated from the feature list, so the API can never drift from training.
# Every field is optional: missing values are imputed exactly as in training.
_fields = {
    f: ((str | None) if f in CATEGORICAL_FEATURES else (float | None), Field(default=None)) for f in FEATURES
}
Household = create_model("Household", __config__=ConfigDict(extra="forbid"), **_fields)


class PredictRequest(BaseModel):
    households: list[Household] = Field(min_length=1, max_length=1000)  # type: ignore[valid-type]
    explain: bool = True
    top_k: int = Field(default=5, ge=1, le=20)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "households": [
                    {
                        "state": "Bihar",
                        "sector": "rural",
                        "hh_type": "rural: casual labour agri",
                        "size": 5,
                        "mpce_per_capita": 1500,
                        "any_bank_account": 1,
                        "any_card": 0,
                        "any_shg_member": 0,
                        "land_possessed": 0.3,
                        "physical_assets": 250000,
                        "bank_deposits": 2000,
                        "head_edu": 1,
                    }
                ]
            }
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["model"] = joblib.load(MODEL_DIR / "model.joblib")
    STATE["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    yield
    STATE.clear()


app = FastAPI(
    title="Credit Exclusion Scoring API",
    description="Scores Indian households (AIDIS/NSS features) for dependence on informal credit.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model-info")
def model_info() -> dict:
    meta = STATE["meta"]
    return {
        k: meta[k]
        for k in (
            "model",
            "target",
            "threshold",
            "trained_at",
            "survey_round",
            "data_fingerprint",
            "test_metrics",
        )
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    meta = STATE["meta"]
    X = to_features(pd.DataFrame([h.model_dump() for h in req.households]))
    try:
        p = STATE["model"].predict_proba(X)[:, 1]
    except Exception as e:  # pragma: no cover - surfaced to the client
        raise HTTPException(status_code=422, detail=f"could not score input: {e}") from e
    reasons = top_reasons(STATE["model"], X, req.top_k) if req.explain else [None] * len(X)
    return {
        "model": meta["model"],
        "threshold": meta["threshold"],
        "predictions": [
            {
                "probability_informal_dependent": round(float(pi), 4),
                "flag": bool(pi >= meta["threshold"]),
                "top_reasons": r,
            }
            for pi, r in zip(p, reasons, strict=True)
        ],
    }
