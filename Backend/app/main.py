"""FastAPI app: real-time fraud scoring with a cost-sensitive decision engine.

Run from the Backend folder:  uvicorn app.main:app --reload --port 8000
"""
import json
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import config
from .schemas import Explanation, PredictionResponse, SimulateRequest, Transaction, TransactionRecord
from .services import FraudService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = FraudService()          # load the model once at startup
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


# Serve the JS dashboard at / (API routes above take precedence)
if config.FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
