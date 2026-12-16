"""Dashboard endpoints (offline evaluation on the labelled test period). Need Dataset/creditcard.csv."""
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("WARM_UP_EVALUATION", "false")

from app import config  # noqa: E402
from app.evaluation import cost_breakdown, psi, vector_decide  # noqa: E402
from app.main import app  # noqa: E402
from app.services import CostSensitiveDecisionEngine  # noqa: E402

needs_data = pytest.mark.skipif(not config.DATASET_PATH.is_file(), reason="creditcard.csv not available")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_vector_decide_matches_engine():
    eng = CostSensitiveDecisionEngine(fp_cost=10, review_cost=3, min_fn_cost=1)
    rng = np.random.default_rng(1)
    p, a = rng.random(500) ** 3, rng.exponential(200, 500)
    got = vector_decide(p, a, 10, 3, 1, True)
    assert list(got) == [eng.decide(pi, ai)[0] for pi, ai in zip(p, a)]


def test_cost_breakdown():
    dec = np.array(["APPROVE", "APPROVE", "BLOCK", "REVIEW"])
    out = cost_breakdown(dec, np.array([100.0, 0.0, 5.0, 7.0]), np.array([1, 0, 0, 1]), 10, 3, 1)
    assert out["missed_fraud_loss"] == 100 and out["false_decline_cost"] == 10 and out["review_cost"] == 3
    assert out["total_cost"] == 113 and out["frauds_caught"] == 1


def test_psi_zero_for_identical():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)


@needs_data
def test_overview(client):
    o = client.get("/overview").json()
    assert o["dataset"]["rows"] == 284_807 and o["dataset"]["frauds"] == 492
    tp = o["test_period"]
    assert 0 < tp["frauds_detected"] <= tp["frauds"]
    assert tp["cost_savings"] == pytest.approx(tp["realized_cost_if_approve_all"] - tp["realized_cost"])
    assert len(o["hourly"]) == 24 and "latency_ms" in o["live"]


@needs_data
def test_performance(client):
    p = client.get("/performance", params={"threshold": 0.5}).json()
    cm = p["confusion_matrix"]
    assert sum(cm.values()) == p["n"] and cm["tp"] + cm["fn"] == p["frauds"]
    assert 0 < p["pr_auc"] <= 1 and len(p["pr_curve"]["precision"]) > 50
    assert sum(b["count"] for b in p["calibration"]) == p["n"]


@needs_data
def test_cost_analysis(client):
    c = client.get("/cost-analysis", params={"fp_cost": 25, "use_review": False}).json()
    s = c["strategies"]
    assert "Review everything" not in s
    assert s["Cost-sensitive engine"]["total_cost"] < s["Approve everything"]["total_cost"]
    sweep = c["threshold_sweep"]
    assert min(sweep["total_cost"]) == pytest.approx(c["best_threshold"]["total_cost"])
    assert s["Cost-sensitive engine"]["review_cost"] == 0


@needs_data
def test_explainability(client):
    e = client.get("/explainability", params={"top_n": 5}).json()
    assert len(e["beeswarm"]) == 5 and len(e["importance"]) == 46
    imp = [f["mean_abs_shap"] for f in e["importance"]]
    assert imp == sorted(imp, reverse=True)
    assert client.get("/explainability/dependence", params={"feature": "V14"}).status_code == 200
    assert client.get("/explainability/dependence", params={"feature": "nope"}).status_code == 404


@needs_data
def test_monitoring(client):
    m = client.get("/monitoring", params={"windows": 3, "simulate_shift": True}).json()
    assert [w["window"] for w in m["windows"]] == ["W1", "W2", "W3"]
    last = m["windows"][-1]
    assert last["simulated_shift"] and "amount shift" in last["alerts"] and "missing values" in last["alerts"]
    assert sum(w["rows"] for w in m["windows"]) == client.get("/overview").json()["test_period"]["transactions"]
    v = client.get("/monitoring/versions").json()
    assert v["deployed"]["sha256"] and "versions" in v["registry"]
    assert client.get("/monitoring/reports").status_code == 200
    assert client.get("/monitoring/reports/drift/..%2F..%2Fmlflow.db").status_code == 404
