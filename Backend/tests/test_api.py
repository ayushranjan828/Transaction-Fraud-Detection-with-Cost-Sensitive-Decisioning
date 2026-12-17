import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import CostSensitiveDecisionEngine, FeatureBuilder


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def clean(client):
    client.post("/reset")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_and_explain(client):
    r = client.post("/predict", json={"transaction_id": "TXN-1", "Time": 10000, "Amount": 2500, "V1": -1.2, "V2": 0.8})
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "TXN-1"
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert body["expected_cost"] == min(body["expected_costs"].values())
    assert "V3" in body["defaulted_features"]

    e = client.get("/explain/TXN-1").json()
    assert e["decision"] == body["decision"] and len(e["factors"]) == 10
    assert client.get("/explain/missing").status_code == 404


def test_samples_fraud_scores_higher(client):
    samples = client.get("/samples").json()
    probs = {s["label"]: [] for s in samples}
    for s in samples:
        probs[s["label"]].append(client.post("/predict", json=s["transaction"]).json()["fraud_probability"])
    assert max(probs["Genuine"]) < min(probs["Fraud"])


def test_validation(client):
    assert client.post("/predict", json={"Time": 1, "Amount": -5}).status_code == 422
    assert client.post("/predict", json={"Time": 1, "Amount": 5, "V99": 1}).status_code == 422
    # Non-finite numbers would crash the scaler (inf) or break JSON / JSONB storage (NaN)
    for body in ('{"Time": 1, "Amount": 5, "V1": NaN}', '{"Time": 1, "Amount": Infinity}'):
        r = client.post("/predict", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 422, body


def test_metrics_and_transactions(client):
    for i in range(3):
        client.post("/predict", json={"Time": 100 + i, "Amount": 10})
    m = client.get("/metrics").json()
    assert m["transactions_scored"] == 3 and sum(m["decisions"].values()) == 3
    assert len(client.get("/transactions").json()) == 3
    assert client.get("/model-info").json()["n_features"] == 46


def test_decision_engine_matches_notebook():
    eng = CostSensitiveDecisionEngine(fp_cost=10, review_cost=3, min_fn_cost=1)
    assert eng.decide(0.0001, 5)[0] == "APPROVE"
    assert eng.decide(0.05, 500)[0] == "REVIEW"
    assert eng.decide(0.99, 500)[0] == "BLOCK"
    assert eng.decide(0.5, 0)[1]["APPROVE"] == 0.5        # amount floored at min_fn_cost


def test_features_match_notebook_rolling():
    """Streaming features must equal the notebook's pandas rolling(closed='left') output."""
    class IdentityScaler:
        def transform(self, x):
            return x

    rng = np.random.default_rng(0)
    times = np.sort(rng.integers(0, 7200, 300)).astype(float)
    amounts = rng.exponential(80, 300).round(2)

    ts = pd.to_datetime(times, unit="s")
    amt = pd.Series(amounts, index=ts)
    ones = pd.Series(1, index=ts)
    expected = pd.DataFrame({
        "Amount_mean_1h": amt.rolling("1h", closed="left").mean().fillna(22.0).values,
        "Amount_std_1h": amt.rolling("1h", closed="left").std().fillna(0).values,
        "Amount_mean_10min": amt.rolling("10min", closed="left").mean().fillna(22.0).values,
        "Txn_count_1min": ones.rolling("1min", closed="left").count().fillna(0).values,
        "Txn_count_10min": ones.rolling("10min", closed="left").count().fillna(0).values,
        "Secs_since_prev": pd.Series(times).diff().fillna(0).values,
    })

    fb = FeatureBuilder(IdentityScaler(), default_mean=22.0)
    zeros = {f"V{i}": 0.0 for i in range(1, 29)}
    got = []
    for t, a in zip(times, amounts):
        got.append(fb.build(t, a, zeros))
        fb.record(t, a)
    got = pd.DataFrame(got)[expected.columns]
    pd.testing.assert_frame_equal(got, expected, check_dtype=False, atol=1e-6)


def test_verdict_and_basis(client):
    body = client.post("/predict", json={"Time": 500, "Amount": 100}).json()
    assert body["verdict"] in {"GENUINE", "SUSPICIOUS", "FRAUD"}
    zones = body["decision_basis"]["zones"]
    assert zones[0]["p_from"] == 0 and zones[-1]["p_to"] == 1
    p = body["fraud_probability"]
    assert next(z["action"] for z in zones if z["p_from"] <= p <= z["p_to"]) == body["decision"]


def test_zones_match_decide():
    eng = CostSensitiveDecisionEngine(fp_cost=10, review_cost=3, min_fn_cost=1)
    for amount in [0, 1.5, 5, 50, 2500]:
        for z in eng.zones(amount):
            mid = (z["p_from"] + z["p_to"]) / 2
            assert eng.decide(mid, amount)[0] == z["action"]


def test_batch_analytics_and_ground_truth(client):
    samples = client.get("/samples").json()
    txns = [dict(s["transaction"], actual_class=int(s["label"] == "Fraud")) for s in samples]
    r = client.post("/predict/batch", json=txns)
    assert r.status_code == 200 and len(r.json()) == len(txns)
    a = client.get("/analytics").json()
    assert a["count"] == len(txns) and sum(a["decisions"].values()) == len(txns)
    assert a["strategies"]["Cost-sensitive engine"] <= a["strategies"]["Approve everything"]
    gt = a["ground_truth"]
    assert gt["labelled"] == len(txns) and gt["frauds"] == 3
    e = client.get(f"/explain/{r.json()[0]['transaction_id']}").json()
    assert e["outcome"] and "Amount_ratio_1h" in e["context"]
