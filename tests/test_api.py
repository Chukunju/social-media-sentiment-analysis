import pytest
from fastapi.testclient import TestClient

import api
from helpers import sample_df


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "_dataset", lambda brand: sample_df())
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)   # report uses the offline template
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze(client):
    r = client.post("/analyze", json={"brand": "Test brand"})
    assert r.status_code == 200
    body = r.json()
    assert body["collected"] == 32 and body["on_topic"] == 31
    assert abs(sum(body["share_pct"].values()) - 100) < 0.5


def test_report_offline(client):
    r = client.post("/report", json={"brand": "Test brand"})
    assert r.status_code == 200
    assert {a["aspect"] for a in r.json()["aspects"]} == {"battery", "design", "price"}


def test_short_brand_rejected(client):
    assert client.post("/analyze", json={"brand": " a "}).status_code == 422


def test_pipeline_failure_is_502(monkeypatch):
    def boom(brand):
        raise RuntimeError("quota")
    monkeypatch.setattr(api, "_dataset", boom)
    r = TestClient(api.app).post("/analyze", json={"brand": "Nike shoes"})
    assert r.status_code == 502
