import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fedge.artifact import ModelArtifact
from fedge.models.autoencoder import AETrainer
from fedge.serving.api import create_app
from fedge.serving.mqtt_service import handle_message


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    tr = AETrainer(60, 8, 4, 1e-3, 32, seed=0)
    art = ModelArtifact(tr.initial_weights, np.full(5, 20, np.float32), np.ones(5, np.float32), 1.0, 12)
    d = tmp_path_factory.mktemp("art")
    art.save(d)
    return ModelArtifact.load(d)


def test_artifact_roundtrip(artifact):
    assert artifact.window == 12 and artifact.synthetic_training_data
    assert isinstance(artifact.predict(np.full((12, 5), 20.0))["anomaly"], bool)


def test_api_predict_and_validation(artifact):
    c = TestClient(create_app(artifact))
    assert c.get("/health").json()["model_loaded"]
    assert c.get("/model").json()["channels"][0] == "temp"
    r = c.post("/predict", json={"window": np.full((12, 5), 20.0).tolist(), "device_id": "n1"})
    assert r.status_code == 200 and r.json()["device_id"] == "n1"
    assert c.post("/predict", json={"window": [[1, 2]]}).status_code == 422  # wrong shape
    bad = np.full((12, 5), 20.0).tolist()
    bad[0][0] = float("inf")
    assert c.post("/predict", content=json.dumps({"window": bad}).replace("Infinity", "1e999"),
                  headers={"content-type": "application/json"}).status_code == 422


def test_api_without_model_returns_503(monkeypatch):
    monkeypatch.delenv("FEDGE_ARTIFACT", raising=False)
    assert TestClient(create_app(None)).get("/model").status_code == 503


@pytest.mark.parametrize("payload", [b"not json", b"[]", b'{"x": 1}', b'{"window": [[1]]}', b"\xff\xfe"])
def test_mqtt_handler_never_raises_on_bad_input(artifact, payload):
    topic, resp = handle_message(artifact, "fedge/node7/window", payload)
    assert topic == "fedge/node7/anomaly" and "error" in resp


def test_mqtt_handler_ok(artifact):
    payload = json.dumps({"window": np.full((12, 5), 20.0).tolist()}).encode()
    topic, resp = handle_message(artifact, "fedge/node7/window", payload)
    assert resp["device_id"] == "node7" and "score" in resp
