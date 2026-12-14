import pytest

import app as app_module
import live_data

GOOD = {"city": "Delhi", "date": "2026-12-14", "aqi": 182, "lag1": 175, "lag2": 168,
        "lag3": 190, "lag7": 160, "roll3": 175, "roll7": 171}


@pytest.fixture
def client(monkeypatch, fake_predictor):
    monkeypatch.setattr(app_module, "predictor", fake_predictor)
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_index_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b'id="live-btn"' in r.data and b'id="predict-form"' in r.data


def test_health(client):
    assert client.get("/health").get_json()["model_loaded"] is True


def test_predict_ok(client):
    body = client.post("/api/predict", json=GOOD).get_json()
    assert body["ok"] and body["result"]["city"] == "Delhi"


def test_predict_validation(client):
    r = client.post("/api/predict", json={**GOOD, "aqi": -1})
    assert r.status_code == 422 and "aqi" in r.get_json()["errors"]


def test_predict_requires_json(client):
    assert client.post("/api/predict", data="x").status_code == 400


def test_predict_without_model(monkeypatch, client):
    monkeypatch.setattr(app_module, "predictor", None)
    assert client.post("/api/predict", json=GOOD).status_code == 503


def test_live_ok(monkeypatch, client):
    fake = {"city": "Delhi", "date": "2026-12-14", "values": {"aqi": 100}}
    monkeypatch.setattr(live_data, "live_inputs", lambda city: fake)
    body = client.get("/api/live?city=Delhi").get_json()
    assert body == {"ok": True, "live": fake}


def test_live_unsupported_city(client):
    assert client.get("/api/live?city=Atlantis").status_code == 400


def test_live_service_down(monkeypatch, client):
    def fail(city):
        raise live_data.LiveDataError("service down")
    monkeypatch.setattr(live_data, "live_inputs", fail)
    r = client.get("/api/live?city=Delhi")
    assert r.status_code == 502 and r.get_json()["error"] == "service down"


def test_unknown_api_route(client):
    assert client.get("/api/nope").status_code == 404


def test_dashboard(client):
    body = client.get("/api/dashboard?city=All").get_json()
    if not body["available"]:
        pytest.skip("historical data not present")
    assert len(body["seasonal"]["months"]) == 12
    assert client.get("/api/dashboard?city=Atlantis").status_code == 404
