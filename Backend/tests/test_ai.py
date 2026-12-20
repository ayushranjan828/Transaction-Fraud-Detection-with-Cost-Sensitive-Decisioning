import httpx
import pytest
from fastapi.testclient import TestClient

from app import llm
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def grok(client, monkeypatch):
    """Enable Grok with a fake key and capture the requests instead of calling xAI."""
    sent = []

    def fake_post(url, headers, json, timeout):
        sent.append({"url": url, "headers": headers, "json": json})
        return httpx.Response(200, json={"choices": [{"message": {"content": "### Verdict\n- **Looks fine**"}}]})

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(client.app.state.llm, "api_key", "test-key")
    client.app.state.llm._cache.clear()
    return sent


def test_disabled_without_key(client, monkeypatch):
    monkeypatch.setattr(client.app.state.llm, "api_key", "")   # independent of a real key in .env
    status = client.get("/ai/status").json()
    assert status["enabled"] is False and "GROK" in status["reason"]
    client.post("/predict", json={"transaction_id": "AI-0", "Time": 100, "Amount": 10})
    r = client.post("/ai/explain/AI-0")
    assert r.status_code == 503 and "GROK" in r.json()["detail"]


def test_explain_transaction(client, grok):
    client.post("/predict", json={"transaction_id": "AI-1", "Time": 200, "Amount": 900, "V14": -8, "V17": -6})
    r = client.post("/ai/explain/AI-1")
    assert r.status_code == 200 and "Looks fine" in r.json()["text"]
    req = grok[0]
    assert req["url"].endswith("/chat/completions") and req["headers"]["Authorization"] == "Bearer test-key"
    prompt = req["json"]["messages"][1]["content"]
    assert "AI-1" in prompt and "V14" in prompt and "blank and set to 0" in prompt
    client.post("/ai/explain/AI-1")
    assert len(grok) == 1                                   # cached for the same scoring
    assert client.post("/ai/explain/missing").status_code == 404


@pytest.mark.parametrize("body", [
    {"page": "analytics"},
    {"page": "overview"},
    {"page": "performance", "threshold": 0.3},
    {"page": "costs", "fp_cost": 20, "review_cost": 2, "min_fn_cost": 1, "use_review": False},
    {"page": "explainability"},
    {"page": "monitoring", "windows": 3},
])
def test_page_insight(client, grok, body):
    r = client.post("/ai/insight", json=body)
    if r.status_code == 503 and not grok:                   # dataset not available on this machine
        pytest.skip(r.json()["detail"])
    assert r.status_code == 200, r.text
    assert len(grok[0]["json"]["messages"][1]["content"]) < 16_000


def test_grok_error_is_reported(client, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: httpx.Response(401, json={"error": "bad key"}))
    monkeypatch.setattr(client.app.state.llm, "api_key", "wrong")
    client.post("/predict", json={"transaction_id": "AI-2", "Time": 300, "Amount": 5})
    r = client.post("/ai/explain/AI-2")
    assert r.status_code == 503 and "401" in r.json()["detail"] and "GROK key" in r.json()["detail"]


def test_bad_page_rejected(client):
    assert client.post("/ai/insight", json={"page": "secrets"}).status_code == 422
