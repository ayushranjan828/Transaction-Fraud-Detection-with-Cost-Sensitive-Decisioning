"""FastAPI app: real-time fraud scoring with a cost-sensitive decision engine.

Run from the Backend folder:  uvicorn app.main:app --reload --port 8000
"""
import json
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .evaluation import EvaluationUnavailable, list_reports, mlflow_versions, report_path
from .schemas import Explanation, PredictionResponse, SimulateRequest, Transaction, TransactionRecord
from .services import FraudService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = FraudService()          # load the model once at startup
    if config.WARM_UP_EVALUATION:
        app.state.service.evaluator.warm_up()   # score the labelled test period in the background
    app.state.versions_cache = {}
    yield


app = FastAPI(
    title="Transaction Fraud Detection API",
    description="XGBoost fraud probability + cost-sensitive APPROVE / REVIEW / BLOCK decisions with SHAP reasons.",
    version=config.MODEL_VERSION,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(EvaluationUnavailable)
def evaluation_unavailable(_: Request, exc: EvaluationUnavailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def svc(request: Request) -> FraudService:
    return request.app.state.service


@app.get("/health", tags=["ops"])
def health(request: Request):
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "service"),
            "model_version": config.MODEL_VERSION}


@app.post("/predict", response_model=PredictionResponse, tags=["scoring"])
def predict(txn: Transaction, request: Request):
    return svc(request).predict(txn.model_dump())


@app.get("/explain/{transaction_id}", response_model=Explanation, tags=["scoring"])
def explain(transaction_id: str, request: Request, top_n: int = Query(10, ge=1, le=46)):
    result = svc(request).explain(transaction_id, top_n)
    if result is None:
        raise HTTPException(404, f"Transaction {transaction_id} not found")
    return result


@app.get("/transactions", response_model=list[TransactionRecord], tags=["scoring"])
def transactions(request: Request, limit: int = Query(50, ge=1, le=10_000)):
    return svc(request).recent(limit)


@app.post("/predict/batch", response_model=list[PredictionResponse], tags=["scoring"])
def predict_batch(txns: list[Transaction], request: Request):
    """Score many transactions at once (sorted by Time so rolling features stay correct)."""
    if not 1 <= len(txns) <= 5000:
        raise HTTPException(422, "Send between 1 and 5000 transactions")
    ordered = sorted((t.model_dump() for t in txns), key=lambda t: t["Time"])
    return svc(request).predict_batch(ordered, source="batch")


@app.get("/analytics", tags=["analytics"])
def analytics(request: Request):
    """Aggregates over every stored transaction, for the dashboard."""
    return svc(request).analytics()


@app.get("/dataset", tags=["demo"])
def dataset(request: Request):
    return svc(request).testset.info()


@app.post("/simulate", tags=["demo"])
def simulate(req: SimulateRequest, request: Request):
    """Replay real, labelled transactions from the notebook's test period (latest 20% by Time)."""
    service = svc(request)
    if not service.testset.available:
        raise HTTPException(404, f"Dataset not found at {config.DATASET_PATH.name}")
    return service.simulate(req.n, req.fraud_share, req.seed)


@app.get("/samples/random", tags=["demo"])
def random_sample(request: Request, label: Literal["fraud", "genuine"] = "fraud", seed: Optional[int] = None):
    """One real transaction of the given class from the test period, with its true label."""
    service = svc(request)
    if not service.testset.available:
        raise HTTPException(404, "Dataset not available")
    txn = service.testset.random(1 if label == "fraud" else 0, seed)
    return {"name": f"Random {label}", "label": label.capitalize(), "transaction": txn}


@app.get("/metrics", tags=["ops"])
def metrics(request: Request):
    return svc(request).metrics.snapshot()


@app.get("/model-info", tags=["ops"])
def model_info(request: Request):
    return svc(request).model_info()


@app.get("/samples", tags=["demo"])
def samples():
    return json.loads(config.SAMPLES_PATH.read_text())


@app.post("/reset", tags=["demo"])
def reset(request: Request):
    """Clear scored transactions, rolling-feature history and metrics."""
    svc(request).reset()
    return {"status": "reset"}


# ---------------------------------------------------------------- dashboard (offline evaluation)
@app.get("/evaluation/status", tags=["dashboard"])
def evaluation_status(request: Request):
    """Whether the labelled test period has been scored yet (it takes a few seconds after startup)."""
    return svc(request).evaluator.status()


@app.get("/overview", tags=["dashboard"])
def overview(request: Request):
    """Dataset statistics, test-period KPIs and live API latency."""
    service = svc(request)
    body = service.evaluator.overview()
    live = service.metrics.snapshot()
    body["live"] = {"transactions_scored": live["transactions_scored"], "latency_ms": live["latency_ms"],
                    "expected_cost_savings": live["expected_cost_savings"], "decisions": live["decisions"]}
    return body


@app.get("/performance", tags=["dashboard"])
def performance(request: Request, threshold: float = Query(0.5, ge=0.0, le=1.0)):
    """PR and ROC curves, confusion matrix at `threshold`, calibration, on the test period."""
    return svc(request).evaluator.performance(threshold)


@app.get("/cost-analysis", tags=["dashboard"])
def cost_analysis(request: Request,
                  fp_cost: float = Query(config.FP_COST, ge=0, description="Cost of declining a genuine customer"),
                  review_cost: float = Query(config.REVIEW_COST, ge=0, description="Cost of one manual review"),
                  min_fn_cost: float = Query(config.MIN_FN_COST, ge=0, description="Floor on a missed fraud's loss"),
                  use_review: bool = Query(config.USE_REVIEW)):
    """Financial loss across thresholds and strategies for any cost matrix (test period)."""
    return svc(request).evaluator.cost_analysis(fp_cost, review_cost, min_fn_cost, use_review)


@app.get("/explainability", tags=["dashboard"])
def explainability(request: Request, top_n: int = Query(15, ge=1, le=46), points: int = Query(600, ge=50, le=3000)):
    """Global TreeSHAP: feature importance and beeswarm data."""
    return svc(request).evaluator.explainability(top_n, points)


@app.get("/explainability/dependence", tags=["dashboard"])
def dependence(request: Request, feature: str):
    try:
        return svc(request).evaluator.dependence(feature)
    except KeyError:
        raise HTTPException(404, f"Unknown feature {feature}")


@app.get("/monitoring", tags=["dashboard"])
def monitoring(request: Request, windows: int = Query(4, ge=2, le=12),
               simulate_shift: bool = Query(False, description="Demo: inflate amounts and blank values in the last window")):
    """Feature / prediction drift and labelled performance per time window of the test period."""
    service = svc(request)
    body = dict(service.evaluator.monitoring(windows, simulate_shift))
    body["live"] = service.evaluator.live_drift(service.all())
    return body


@app.get("/monitoring/versions", tags=["dashboard"])
def model_versions(request: Request):
    """Deployed model file plus registered MLflow versions (champion / challenger), if tracked."""
    service = svc(request)
    return {"deployed": {**service.model_file, "model_version": config.MODEL_VERSION,
                         "loaded_at": service.loaded_at},
            "registry": mlflow_versions(request.app.state.versions_cache)}


@app.get("/monitoring/reports", tags=["dashboard"])
def reports():
    """Reports written by monitoring/drift_monitor.py and performance_monitor.py."""
    return list_reports()


@app.get("/monitoring/reports/{folder}/{name}", tags=["dashboard"], include_in_schema=False)
def report_file(folder: str, name: str):
    path = report_path(folder, name)
    if path is None:
        raise HTTPException(404, "Report not found")
    return FileResponse(path)


# Serve the JS dashboard at / (API routes above take precedence)
if config.FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
