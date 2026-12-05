import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(model_dir, monkeypatch_module):
    monkeypatch_module.setenv("MODEL_DIR", str(model_dir))
    import api.main

    importlib.reload(api.main)
    with TestClient(api.main.app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["target"] == "informal_dependent"


def test_predict_with_partial_features(client):
    body = {
        "households": [
            {"state": "Bihar", "sector": "rural", "size": 5, "any_bank_account": 0, "mpce_per_capita": 1200},
            {"state": "Kerala", "sector": "urban", "size": 3, "any_bank_account": 1, "any_card": 1},
        ]
    }
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    for p in preds:
        assert 0 <= p["probability_informal_dependent"] <= 1
        assert len(p["top_reasons"]) == 5


def test_unknown_state_is_handled(client):
    r = client.post("/predict", json={"households": [{"state": "Atlantis"}], "explain": False})
    assert r.status_code == 200


def test_typo_in_feature_is_rejected(client):
    r = client.post("/predict", json={"households": [{"sise": 5}]})
    assert r.status_code == 422


def test_empty_request_rejected(client):
    assert client.post("/predict", json={"households": []}).status_code == 422
