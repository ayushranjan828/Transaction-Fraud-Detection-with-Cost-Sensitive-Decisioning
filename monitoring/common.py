"""Shared helpers for Phase 9: feature engineering, scoring, cost-sensitive decisions and metrics.

Feature engineering and the cost matrix mirror the notebook and Backend/app (same config values),
so offline tracking, monitoring and the live API all measure the same thing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Backend"))
from app import config  # noqa: E402  (cost matrix, thresholds, dataset/model paths)
from app.batch_features import TOP_V, build_features, scale_amount  # noqa: E402,F401  (shared with the API)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

REPORTS_DIR = Path(os.getenv("MONITORING_REPORTS_DIR", ROOT / "monitoring" / "reports"))
TRACKING_URI = config.MLFLOW_TRACKING_URI   # Postgres (<DATABASE_URL db>_mlflow) or SQLite fallback
if TRACKING_URI.startswith("postgresql"):
    from app.db import ensure_database  # noqa: E402
    ensure_database(TRACKING_URI)          # MLflow creates its tables, but not the database itself
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "fraud-detection")
MONITORING_EXPERIMENT = os.getenv("MLFLOW_MONITORING_EXPERIMENT", "fraud-detection-monitoring")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "fraud-xgb")

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", *V_COLS, "Amount"]
ACTIONS = np.array(["APPROVE", "BLOCK", "REVIEW"])   # same tie-break order as the API's dict


# --------------------------------------------------------------------------- data + features
def load_raw(path: Path | str = config.DATASET_PATH) -> pd.DataFrame:
    return pd.read_csv(path).sort_values("Time", kind="mergesort").reset_index(drop=True)


def chronological_split(df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION):
    """Earliest (1 - test_fraction) for training, latest for test - same as the notebook."""
    split = int(len(df) * (1 - test_fraction))
    return df.iloc[:split].copy(), df.iloc[split:].copy()


def load_bundle(path: Path | str = config.MODEL_PATH) -> dict:
    return joblib.load(path)


def score(bundle: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Raw creditcard-style rows (time sorted) -> features + fraud_probability + decision + costs."""
    feats = scale_amount(build_features(raw), bundle["amount_scaler"])
    p = bundle["model"].predict_proba(feats[bundle["feature_cols"]])[:, 1]
    feats["fraud_probability"] = p
    feats["decision"], feats["expected_cost"] = decide(p, feats["Amount"].to_numpy())
    return feats


# --------------------------------------------------------------------------- cost-sensitive policy
def decide(p: np.ndarray, amount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised CostSensitiveDecisionEngine.decide: lowest expected-cost action per row."""
    a = np.maximum(amount, config.MIN_FN_COST)
    review = np.full_like(p, config.REVIEW_COST if config.USE_REVIEW else np.inf, dtype=float)
    costs = np.column_stack([p * a, (1 - p) * config.FP_COST, review])
    idx = costs.argmin(axis=1)
    return ACTIONS[idx], costs[np.arange(len(p)), idx]


def realized_cost(decision: np.ndarray, amount: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cost actually incurred once the true label is known (same as the API)."""
    a = np.maximum(amount, config.MIN_FN_COST)
    return np.select(
        [decision == "REVIEW", decision == "APPROVE"],
        [np.full(len(a), config.REVIEW_COST), np.where(y == 1, a, 0.0)],
        default=np.where(y == 0, config.FP_COST, 0.0),
    )


def cost_params() -> dict:
    return {"fp_cost": config.FP_COST, "review_cost": config.REVIEW_COST,
            "min_fn_cost": config.MIN_FN_COST, "use_review": config.USE_REVIEW}


# --------------------------------------------------------------------------- metrics
def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y, p, amount, threshold: float = 0.5, decision=None) -> dict:
    """Model quality (PR-AUC, precision, recall, calibration) + financial cost of the policy."""
    y, p, amount = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(amount, float)
    if decision is None:
        decision, exp_cost = decide(p, amount)
    else:
        decision = np.asarray(decision)
        _, exp_cost = decide(p, amount)
    pred = (p >= threshold).astype(int)
    flagged = (decision != "APPROVE").astype(int)            # BLOCK or REVIEW stops the fraud
    real = realized_cost(decision, amount, y)
    approve_all = np.where(y == 1, np.maximum(amount, config.MIN_FN_COST), 0.0).sum()
    both = 0 < y.sum() < len(y)
    return {
        "n_transactions": int(len(y)),
        "n_fraud": int(y.sum()),
        "fraud_rate": float(y.mean()) if len(y) else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "policy_precision": float(precision_score(y, flagged, zero_division=0)),
        "policy_recall": float(recall_score(y, flagged, zero_division=0)),
        "brier_score": float(brier_score_loss(y, p)) if len(y) else float("nan"),
        "ece": expected_calibration_error(y, p),
        "mean_predicted_prob": float(p.mean()),
        "expected_cost": float(exp_cost.sum()),
        "realized_cost": float(real.sum()),
        "realized_cost_per_txn": float(real.mean()) if len(y) else float("nan"),
        "approve_all_cost": float(approve_all),
        "savings_vs_approve_all": float(approve_all - real.sum()),
        "share_block": float((decision == "BLOCK").mean()),
        "share_review": float((decision == "REVIEW").mean()),
        "missed_fraud_amount": float(amount[(y == 1) & (decision == "APPROVE")].sum()),
    }


def split_windows(df: pd.DataFrame, n: int) -> list[pd.DataFrame]:
    """Split a time-sorted frame into n consecutive, near-equal windows."""
    edges = np.linspace(0, len(df), n + 1).astype(int)
    return [df.iloc[a:b] for a, b in zip(edges[:-1], edges[1:])]
