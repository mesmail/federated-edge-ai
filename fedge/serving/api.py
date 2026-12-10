"""FastAPI inference service (gateway-side reference / debugging endpoint).

Run::

    FEDGE_ARTIFACT=artifacts/node0 uvicorn fedge.serving.api:app --host 0.0.0.0 --port 8000

Replaces ``legacy/server.py``. The legacy ``POST /predict?x=..&y=..`` endpoint
served a 2-feature toy model and is intentionally not carried over (see
docs/MIGRATION.md). On-device inference is the target; this API exists for
gateway-side scoring, integration tests and demonstrations.
"""

from __future__ import annotations

import os
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fedge.artifact import ModelArtifact
from fedge.logging_utils import get_logger, log_event

log = get_logger(__name__)


class WindowRequest(BaseModel):
    window: Annotated[list[list[float]], Field(description="W rows x C channels of raw readings, "
                                                          "channel order as GET /model 'channels'")]
    device_id: str | None = None


class PredictionResponse(BaseModel):
    score: float
    threshold: float
    anomaly: bool
    device_id: str | None = None


def create_app(artifact: ModelArtifact | None = None) -> FastAPI:
    app = FastAPI(title="fedge inference", version="0.2.0")
    state: dict[str, ModelArtifact | None] = {"artifact": artifact}

    def get_artifact() -> ModelArtifact:
        art = state["artifact"]
        if art is None:
            path = os.environ.get("FEDGE_ARTIFACT")
            if not path:
                raise HTTPException(503, "no model loaded; set FEDGE_ARTIFACT to an artifact directory")
            try:
                art = ModelArtifact.load(path)
            except (OSError, KeyError, ValueError) as e:
                raise HTTPException(503, f"failed to load artifact: {e}") from e
            state["artifact"] = art
        return art

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": state["artifact"] is not None}

    @app.get("/model")
    def model_info() -> dict:
        a = get_artifact()
        return {"window": a.window, "channels": list(a.channels), "threshold": a.threshold,
                "n_params": int(sum(w.size for w in a.weights)),
                "synthetic_training_data": a.synthetic_training_data, "note": a.note}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(req: WindowRequest) -> PredictionResponse:
        a = get_artifact()
        arr = np.asarray(req.window, dtype=np.float64)
        try:
            out = a.predict(arr)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        log_event(log, "prediction", device_id=req.device_id, **out)
        return PredictionResponse(device_id=req.device_id, **out)

    return app


app = create_app()
