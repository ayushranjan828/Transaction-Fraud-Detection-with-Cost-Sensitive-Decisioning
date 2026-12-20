"""Model loading, feature engineering, cost-sensitive decisions, SHAP explanations and metrics."""
from __future__ import annotations

import bisect
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from . import config
from .batch_features import read_dataset
from .db import TransactionRepository
from .evaluation import OfflineEvaluator, model_file_info
from .schemas import V_FEATURES

log = logging.getLogger(__name__)

TOP_V = ["V17", "V14", "V12", "V10"]
WINDOWS = {"10min": 600, "1h": 3600}

FEATURE_DESCRIPTIONS = {
    "Amount_scaled": "Transaction amount",
    "Hour_sin": "Time of day",
    "Hour_cos": "Time of day",
    "Time_days": "Elapsed time in the stream",
    "Amount_mean_10min": "Average amount, last 10 min",
    "Amount_std_10min": "Amount volatility, last 10 min",
    "Amount_mean_1h": "Average amount, last hour",
    "Amount_std_1h": "Amount volatility, last hour",
    "Amount_ratio_1h": "Amount vs last-hour average",
    "Amount_zscore_1h": "How unusual the amount is vs last hour",
    "Txn_count_1min": "Transaction volume, last minute",
    "Txn_count_10min": "Transaction volume, last 10 min",
    "Secs_since_prev": "Seconds since previous transaction",
    "V14_x_V17": "Interaction V14 x V17",
    "V12_x_V14": "Interaction V12 x V14",
    "V10_x_V17": "Interaction V10 x V17",
    "TopV_sum": "Sum of top fraud signals (V10, V12, V14, V17)",
    "TopV_abs_mag": "Magnitude of top fraud signals",
}


def describe(feature: str) -> str:
    if feature in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature]
    if feature in V_FEATURES:
        return f"Anonymised PCA component {feature}"
    return feature


def risk_level(decision: str) -> str:
    return {"BLOCK": "HIGH", "REVIEW": "MEDIUM", "APPROVE": "LOW"}[decision]


def verdict(p: float) -> str:
    if p >= config.FRAUD_PROB:
        return "FRAUD"
    return "SUSPICIOUS" if p >= config.SUSPICIOUS_PROB else "GENUINE"


OUTCOMES = {  # (actual_class, decision) -> outcome once the truth is known
    (1, "BLOCK"): "Fraud blocked",
    (1, "REVIEW"): "Fraud caught in review",
    (1, "APPROVE"): "Missed fraud",
    (0, "APPROVE"): "Correct approval",
    (0, "REVIEW"): "Unneeded review",
    (0, "BLOCK"): "False decline",
}

CONTEXT_FEATURES = ["Amount_mean_1h", "Amount_ratio_1h", "Amount_zscore_1h", "Txn_count_1min",
                    "Txn_count_10min", "Secs_since_prev", "TopV_sum", "TopV_abs_mag"]

PROB_BINS = [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
AMOUNT_BANDS = [0, 10, 50, 100, 250, 1000, float("inf")]


class TestSet:
    """Lazy loader for the notebook's chronological test split (latest TEST_FRACTION of rows)."""

    def __init__(self, path, shared=None):
        self.path = path
        self.shared = shared      # callable returning the evaluator's test split, so the CSV is held once
        self._df: pd.DataFrame | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.path.is_file()

    def frame(self) -> pd.DataFrame:
        with self._lock:
            if self._df is None:
                if self.shared is not None:
                    try:
                        self._df = self.shared()
                        return self._df
                    except Exception:  # evaluation failed: load the test split directly
                        logging.getLogger(__name__).exception("Shared test split unavailable")
                df = read_dataset(self.path)
                self._df = df.iloc[int(len(df) * (1 - config.TEST_FRACTION)):].reset_index(drop=True)
            return self._df

    def info(self) -> dict:
        if not self.available:
            return {"available": False}
        df = self.frame()
        return {"available": True, "rows": len(df), "frauds": int(df["Class"].sum()),
                "fraud_rate": round(float(df["Class"].mean()), 6)}

    def sample(self, n: int, fraud_share: float, seed: int | None) -> list[dict]:
        df = self.frame()
        rng = np.random.default_rng(seed)
        fraud, genuine = df[df["Class"] == 1], df[df["Class"] == 0]
        k = min(int(round(n * fraud_share)), len(fraud))
        idx = np.concatenate([rng.choice(fraud.index, k, replace=False),
                              rng.choice(genuine.index, n - k, replace=False)])
        rows = df.loc[np.sort(idx)]                      # keep time order for the rolling features
        return [self._txn(r) for r in rows.to_dict("records")]

    def random(self, label: int, seed: int | None = None) -> dict:
        df = self.frame()
        pool = df[df["Class"] == label]
        row = pool.iloc[int(np.random.default_rng(seed).integers(len(pool)))].to_dict()
        return self._txn(row)

    @staticmethod
    def _txn(row: dict) -> dict:
        txn = {"Time": float(row["Time"]), "Amount": float(row["Amount"]), "actual_class": int(row["Class"])}
        txn.update({v: round(float(row[v]), 6) for v in V_FEATURES})
        return txn


class FeatureBuilder:
    """Rebuilds the notebook's features for one transaction.

    Rolling features only use transactions seen *before* this one (window [t - w, t)),
    matching pandas `rolling(w, closed="left")` in the notebook.
    """

    def __init__(self, amount_scaler, default_mean: float):
        self.amount_scaler = amount_scaler
        self.default_mean = default_mean
        self._times: list[float] = []      # sorted
        self._amounts: list[float] = []
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._times.clear()
            self._amounts.clear()

    def history_size(self) -> int:
        return len(self._times)

    def build(self, t: float, amount: float, v: dict[str, float]) -> dict[str, float]:
        with self._lock:
            hi = bisect.bisect_left(self._times, t)          # strictly earlier transactions
            f: dict[str, float] = dict(v)

            amount_log = np.log1p(amount)
            scaled = self.amount_scaler.transform(pd.DataFrame({"Amount_log": [amount_log]}))
            f["Amount_scaled"] = float(np.asarray(scaled)[0, 0])

            hour = (t // 3600) % 24
            f["Hour_sin"] = float(np.sin(2 * np.pi * hour / 24))
            f["Hour_cos"] = float(np.cos(2 * np.pi * hour / 24))
            f["Time_days"] = t / 86400

            for name, secs in WINDOWS.items():
                lo = bisect.bisect_left(self._times, t - secs, 0, hi)
                window = np.asarray(self._amounts[lo:hi], dtype=float)
                f[f"Amount_mean_{name}"] = float(window.mean()) if len(window) else self.default_mean
                f[f"Amount_std_{name}"] = float(window.std(ddof=1)) if len(window) > 1 else 0.0

            f["Amount_ratio_1h"] = amount / (f["Amount_mean_1h"] + 1)
            f["Amount_zscore_1h"] = (amount - f["Amount_mean_1h"]) / (f["Amount_std_1h"] + 1)

            f["Txn_count_1min"] = float(hi - bisect.bisect_left(self._times, t - 60, 0, hi))
            f["Txn_count_10min"] = float(hi - bisect.bisect_left(self._times, t - 600, 0, hi))

            prev_idx = bisect.bisect_right(self._times, t) - 1  # latest transaction at or before t
            f["Secs_since_prev"] = float(t - self._times[prev_idx]) if prev_idx >= 0 else 0.0

            f["V14_x_V17"] = v["V14"] * v["V17"]
            f["V12_x_V14"] = v["V12"] * v["V14"]
            f["V10_x_V17"] = v["V10"] * v["V17"]
            f["TopV_sum"] = sum(v[c] for c in TOP_V)
            f["TopV_abs_mag"] = sum(abs(v[c]) for c in TOP_V)
            return f

    def record(self, t: float, amount: float) -> None:
        """Add a scored transaction to history and drop what no window can reach."""
        with self._lock:
            i = bisect.bisect_right(self._times, t)
            self._times.insert(i, t)
            self._amounts.insert(i, amount)
            cutoff = bisect.bisect_left(self._times, self._times[-1] - max(WINDOWS.values()))
            cutoff = min(cutoff, len(self._times) - 1)           # keep at least one for Secs_since_prev
            if cutoff > 0:
                del self._times[:cutoff]
                del self._amounts[:cutoff]


class CostSensitiveDecisionEngine:
    """Pick the action with the lowest expected cost (same logic as the notebook)."""

    def __init__(self, fp_cost: float, review_cost: float, min_fn_cost: float, use_review: bool = True):
        self.fp_cost = fp_cost
        self.review_cost = review_cost
        self.min_fn_cost = min_fn_cost
        self.use_review = use_review

    def expected_costs(self, p: float, amount: float) -> dict[str, float]:
        costs = {
            "APPROVE": p * max(amount, self.min_fn_cost),   # fraud gets through
            "BLOCK": (1 - p) * self.fp_cost,                 # genuine customer blocked
        }
        if self.use_review:
            costs["REVIEW"] = self.review_cost               # analyst checks it
        return costs

    def decide(self, p: float, amount: float) -> tuple[str, dict[str, float]]:
        costs = self.expected_costs(p, amount)
        return min(costs, key=costs.get), costs

    def zones(self, amount: float) -> list[dict]:
        """Probability ranges in which each action is the cheapest, for a given amount.

        APPROVE < REVIEW where p * a < r          ->  p < r / a
        REVIEW  < BLOCK  where r < (1 - p) * F    ->  p < 1 - r / F
        APPROVE < BLOCK  where p * a < (1 - p) F  ->  p < F / (a + F)
        """
        a = max(amount, self.min_fn_cost)
        r, f = self.review_cost, self.fp_cost
        lo, hi = r / a, 1 - r / f
        if self.use_review and lo < hi:
            cuts = [("APPROVE", 0.0, lo), ("REVIEW", lo, hi), ("BLOCK", hi, 1.0)]
        else:
            t = f / (a + f)
            cuts = [("APPROVE", 0.0, t), ("BLOCK", t, 1.0)]
        return [{"action": act, "p_from": round(max(0.0, s), 6), "p_to": round(min(1.0, e), 6)}
                for act, s, e in cuts if min(1.0, e) > max(0.0, s)]

    def basis(self, p: float, amount: float, decision: str, costs: dict[str, float]) -> dict:
        """Plain-English reasons for the chosen action."""
        a = max(amount, self.min_fn_cost)
        zones = self.zones(amount)
        ranked = sorted(costs, key=costs.get)
        runner_up = ranked[1] if len(ranked) > 1 else None
        margin = costs[runner_up] - costs[decision] if runner_up else 0.0
        reasons = [
            f"APPROVE: if it is fraud, the full amount is lost → {p:.2%} × {a:,.2f} = {costs['APPROVE']:,.4f} expected loss.",
            f"BLOCK: if it is genuine, a good customer is declined → {1 - p:.2%} × {self.fp_cost:,.2f} = {costs['BLOCK']:,.4f}.",
        ]
        if "REVIEW" in costs:
            reasons.append(f"REVIEW: an analyst checks it for a flat {self.review_cost:,.2f}, and any fraud is caught.")
        reasons.append(f"{decision} has the lowest expected cost ({costs[decision]:,.4f})"
                       + (f", {margin:,.4f} cheaper than {runner_up}." if runner_up else "."))
        rng = "; ".join(f"{z['action']} {z['p_from']:.2%}–{z['p_to']:.2%}" for z in zones)
        reasons.append(f"For an amount of {amount:,.2f} the policy is: {rng}.")
        return {"zones": zones, "reasons": reasons, "margin": round(margin, 4), "runner_up": runner_up}

    def realized_cost(self, decision: str, amount: float, actual_class: int) -> float:
        """Cost actually incurred once the true outcome is known."""
        if decision == "REVIEW":
            return self.review_cost
        if decision == "APPROVE":
            return max(amount, self.min_fn_cost) if actual_class == 1 else 0.0
        return self.fp_cost if actual_class == 0 else 0.0

    def as_dict(self) -> dict:
        return {
            "fp_cost": self.fp_cost,
            "review_cost": self.review_cost,
            "min_fn_cost": self.min_fn_cost,
            "use_review": self.use_review,
            "fn_cost": "transaction amount (floored at min_fn_cost)",
        }


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.started = time.time()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.total = 0
            self.decisions = {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}
            self.latencies: deque[float] = deque(maxlen=1000)
            self.probabilities: deque[float] = deque(maxlen=1000)
            self.expected_cost = 0.0
            self.approve_all_cost = 0.0
            self.amount_scored = 0.0
            self.amount_blocked = 0.0

    def observe(self, decision: str, p: float, amount: float, costs: dict, latency_ms: float) -> None:
        with self._lock:
            self.total += 1
            self.decisions[decision] += 1
            self.latencies.append(latency_ms)
            self.probabilities.append(p)
            self.expected_cost += costs[decision]
            self.approve_all_cost += costs["APPROVE"]
            self.amount_scored += amount
            if decision == "BLOCK":
                self.amount_blocked += amount

    def snapshot(self) -> dict:
        with self._lock:
            lat = np.asarray(self.latencies) if self.latencies else np.array([0.0])
            probs = np.asarray(self.probabilities) if self.probabilities else np.array([0.0])
            return {
                "uptime_seconds": round(time.time() - self.started, 1),
                "transactions_scored": self.total,
                "decisions": dict(self.decisions),
                "flagged": self.decisions["BLOCK"] + self.decisions["REVIEW"],
                "latency_ms": {
                    "avg": round(float(lat.mean()), 2),
                    "p50": round(float(np.percentile(lat, 50)), 2),
                    "p95": round(float(np.percentile(lat, 95)), 2),
                    "max": round(float(lat.max()), 2),
                },
                "fraud_probability": {
                    "mean": round(float(probs.mean()), 6),
                    "p95": round(float(np.percentile(probs, 95)), 6),
                },
                "expected_cost_total": round(self.expected_cost, 2),
                "expected_cost_if_approve_all": round(self.approve_all_cost, 2),
                "expected_cost_savings": round(self.approve_all_cost - self.expected_cost, 2),
                "amount_scored": round(self.amount_scored, 2),
                "amount_blocked": round(self.amount_blocked, 2),
            }


class FraudService:
    def __init__(self):
        bundle = joblib.load(config.MODEL_PATH)
        self.model = bundle["model"]
        self.booster: xgb.Booster = self.model.get_booster()
        self.feature_cols: list[str] = list(bundle["feature_cols"])
        self.model_threshold = float(bundle.get("threshold", 0.5))
        self.features = FeatureBuilder(bundle["amount_scaler"], config.DEFAULT_AMOUNT_MEDIAN)
        self.engine = CostSensitiveDecisionEngine(
            config.FP_COST, config.REVIEW_COST, config.MIN_FN_COST, config.USE_REVIEW
        )
        self.metrics = Metrics()
        self.testset = TestSet(config.DATASET_PATH)
        self.store: OrderedDict[str, dict] = OrderedDict()
        self._store_lock = threading.Lock()
        self.repo = TransactionRepository(config.DATABASE_URL) if config.DATABASE_URL else None
        self._restore()
        self.loaded_at = datetime.now(timezone.utc).isoformat()
        self.model_file = model_file_info(config.MODEL_PATH)
        self.evaluator = OfflineEvaluator(bundle, self.engine, config.DATASET_PATH)
        self.testset.shared = lambda: self.evaluator.data()["raw_test"]

    # ---------- scoring ----------
    def predict(self, txn: dict, source: str = "manual") -> dict:
        return self.predict_batch([txn], source)[0]

    def predict_batch(self, txns: list[dict], source: str = "manual") -> list[dict]:
        """Score transactions in order. Features are built one by one (each sees the ones before it),
        then the model and TreeSHAP run once on the whole matrix."""
        start = time.perf_counter()
        prepared = []
        for txn in txns:
            t, amount = float(txn["Time"]), float(txn["Amount"])
            v = {c: float(txn.get(c) or 0.0) for c in V_FEATURES}
            prepared.append({
                "txn_id": txn.get("transaction_id") or f"TXN-{uuid.uuid4().hex[:10].upper()}",
                "t": t, "amount": amount,
                "defaulted": [c for c in V_FEATURES if txn.get(c) is None],
                "actual_class": txn.get("actual_class"),
                "feats": self.features.build(t, amount, v),
            })
            self.features.record(t, amount)

        X = pd.DataFrame([p["feats"] for p in prepared], columns=self.feature_cols)
        probs = self.model.predict_proba(X)[:, 1]
        contribs = self.booster.predict(xgb.DMatrix(X), pred_contribs=True)   # TreeSHAP, log-odds
        values = X.to_numpy()
        latency_ms = (time.perf_counter() - start) * 1000 / len(prepared)

        results, records = [], []
        for i, prep in enumerate(prepared):
            p, amount = float(probs[i]), prep["amount"]
            decision, costs = self.engine.decide(p, amount)
            factors = self._factors(values[i], contribs[i][:-1])
            basis = self.engine.basis(p, amount, decision, costs)
            self.metrics.observe(decision, p, amount, costs, latency_ms)
            actual = prep["actual_class"]
            result = {
                "transaction_id": prep["txn_id"],
                "fraud_probability": round(p, 6),
                "verdict": verdict(p),
                "decision": decision,
                "risk_level": risk_level(decision),
                "expected_costs": {k: round(c, 4) for k, c in costs.items()},
                "expected_cost": round(costs[decision], 4),
                "decision_basis": basis,
                "top_factors": factors[:5],
                "defaulted_features": prep["defaulted"],
                "latency_ms": round(latency_ms, 2),
                "model_version": config.MODEL_VERSION,
            }
            records.append({
                **result,
                "time": prep["t"],
                "amount": amount,
                "actual_class": actual,
                "outcome": OUTCOMES.get((actual, decision)) if actual is not None else None,
                "realized_cost": self.engine.realized_cost(decision, amount, actual) if actual is not None else None,
                "context": {k: round(float(prep["feats"][k]), 4) for k in CONTEXT_FEATURES},
                "base_value": float(contribs[i][-1]),
                "factors": factors,
                "scored_at": datetime.now(timezone.utc).isoformat(),
                "source": source,
            })
            results.append(result)
        self._save(records)
        return results

    def simulate(self, n: int, fraud_share: float, seed: int | None) -> dict:
        txns = self.testset.sample(n, fraud_share, seed)
        results = self.predict_batch(txns, source="replay")
        decisions = {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}
        for r in results:
            decisions[r["decision"]] += 1
        return {"scored": len(results), "frauds": sum(t["actual_class"] for t in txns), "decisions": decisions,
                "latency_ms_per_txn": results[0]["latency_ms"] if results else 0}

    def _factors(self, values: np.ndarray, shap_values: np.ndarray) -> list[dict]:
        order = np.argsort(-np.abs(shap_values))
        return [
            {
                "feature": self.feature_cols[i],
                "description": describe(self.feature_cols[i]),
                "value": round(float(values[i]), 6),
                "contribution": round(float(shap_values[i]), 6),
                "effect": "raises fraud risk" if shap_values[i] > 0 else "lowers fraud risk",
            }
            for i in order
        ]

    # ---------- storage ----------
    def _save(self, records: list[dict]) -> None:
        with self._store_lock:
            for record in records:
                self.store[record["transaction_id"]] = record
                self.store.move_to_end(record["transaction_id"])
            while len(self.store) > config.MAX_STORED_TRANSACTIONS:
                self.store.popitem(last=False)
        if self.repo is not None:
            try:
                self.repo.save_many(records)
            except Exception:  # noqa: BLE001 - scoring must not fail because the database is down
                log.exception("Could not write %d scored transaction(s) to the database", len(records))

    def _restore(self) -> None:
        """Reload the latest scored transactions from Postgres: memory cache, rolling history and metrics."""
        if self.repo is None:
            return
        records = self.repo.latest(config.MAX_STORED_TRANSACTIONS)
        for rec in sorted(records, key=lambda r: r["time"]):
            self.features.record(rec["time"], rec["amount"])
        for rec in records:
            self.store[rec["transaction_id"]] = rec
            self.metrics.observe(rec["decision"], rec["fraud_probability"], rec["amount"],
                                 rec["expected_costs"], rec["latency_ms"])
        log.info("Restored %d scored transaction(s) from the database", len(records))

    def get(self, txn_id: str) -> dict | None:
        with self._store_lock:
            return self.store.get(txn_id)

    def all(self) -> list[dict]:
        with self._store_lock:
            return list(self.store.values())

    def recent(self, limit: int) -> list[dict]:
        with self._store_lock:
            return list(reversed(list(self.store.values())[-limit:]))

    def reset(self) -> None:
        with self._store_lock:
            if self.repo is not None:
                self.repo.clear()     # first: if the database is down, nothing is half-reset
            self.store.clear()
        self.features.reset()
        self.metrics.reset()

    # ---------- explanations ----------
    def explain(self, txn_id: str, top_n: int = 10) -> dict | None:
        rec = self.get(txn_id)
        if rec is None:
            return None
        factors = rec["factors"][:top_n]
        raising = [f["description"] for f in factors if f["contribution"] > 0][:3]
        lowering = [f["description"] for f in factors if f["contribution"] < 0][:3]
        label = {"FRAUD": "looks like fraud", "SUSPICIOUS": "looks suspicious",
                 "GENUINE": "looks genuine"}[rec["verdict"]]
        summary = (f"The model gives a {rec['fraud_probability']:.2%} fraud probability, so the transaction {label}. "
                   f"Weighing that against the amount ({rec['amount']:,.2f}), {rec['decision']} is the cheapest action.")
        if raising:
            summary += " Main drivers of risk: " + "; ".join(raising) + "."
        if lowering:
            summary += " Pulling risk down: " + "; ".join(lowering) + "."
        return {
            **{k: rec[k] for k in ["transaction_id", "fraud_probability", "verdict", "decision", "risk_level",
                                   "amount", "time", "actual_class", "outcome", "expected_costs",
                                   "decision_basis", "context", "base_value", "defaulted_features"]},
            "factors": factors,
            "summary": summary,
        }

    # ---------- analytics ----------
    def analytics(self) -> dict:
        recs = self.all()
        actions = ["APPROVE", "REVIEW", "BLOCK"]
        n = len(recs)

        def by_decision(key_fn, n_buckets):
            out = {a: [0] * n_buckets for a in actions}
            for r in recs:
                b = key_fn(r)
                if b is not None:
                    out[r["decision"]][b] += 1
            return out

        def bucket(x, edges):
            i = bisect.bisect_right(edges, x) - 1
            return min(max(i, 0), len(edges) - 2)

        prob_hist = by_decision(lambda r: bucket(r["fraud_probability"], PROB_BINS), len(PROB_BINS) - 1)
        amount_hist = by_decision(lambda r: bucket(r["amount"], AMOUNT_BANDS), len(AMOUNT_BANDS) - 1)
        hourly = by_decision(lambda r: int(r["time"] // 3600) % 24, 24)

        strategies = {
            "Cost-sensitive engine": sum(r["expected_cost"] for r in recs),
            "Approve everything": sum(r["expected_costs"]["APPROVE"] for r in recs),
            "Block everything": sum(r["expected_costs"]["BLOCK"] for r in recs),
        }
        if self.engine.use_review:
            strategies["Review everything"] = n * self.engine.review_cost
        strategies["Model threshold only (no costs)"] = sum(
            r["expected_costs"]["BLOCK"] if r["fraud_probability"] >= self.model_threshold
            else r["expected_costs"]["APPROVE"] for r in recs)

        # Global drivers: mean |SHAP| across all scored transactions, and the average push on flagged ones
        drivers: dict[str, dict] = {}
        flagged = [r for r in recs if r["decision"] != "APPROVE"]
        for r in recs:
            for f in r["factors"]:
                d = drivers.setdefault(f["feature"], {"feature": f["feature"], "description": f["description"],
                                                       "mean_abs": 0.0, "flagged_mean": 0.0})
                d["mean_abs"] += abs(f["contribution"]) / n
        for r in flagged:
            for f in r["factors"]:
                drivers[f["feature"]]["flagged_mean"] += f["contribution"] / len(flagged)
        top_drivers = sorted(drivers.values(), key=lambda d: -d["mean_abs"])[:10]
        for d in top_drivers:
            d["mean_abs"], d["flagged_mean"] = round(d["mean_abs"], 4), round(d["flagged_mean"], 4)

        verdicts = {"GENUINE": 0, "SUSPICIOUS": 0, "FRAUD": 0}
        for r in recs:
            verdicts[r["verdict"]] += 1

        return {
            "count": n,
            "decisions": {a: sum(r["decision"] == a for r in recs) for a in actions},
            "verdicts": verdicts,
            "amounts": {a: round(sum(r["amount"] for r in recs if r["decision"] == a), 2) for a in actions},
            "prob_bins": PROB_BINS,
            "prob_hist": prob_hist,
            "amount_bands": [b if b != float("inf") else None for b in AMOUNT_BANDS],
            "amount_hist": amount_hist,
            "hourly": hourly,
            "strategies": {k: round(v, 2) for k, v in strategies.items()},
            "top_drivers": top_drivers,
            "top_alerts": [
                {k: r[k] for k in ["transaction_id", "amount", "fraud_probability", "verdict", "decision",
                                   "actual_class", "outcome"]}
                for r in sorted(recs, key=lambda r: -r["fraud_probability"])[:8]
            ],
            "ground_truth": self._ground_truth([r for r in recs if r["actual_class"] is not None]),
        }

    def _ground_truth(self, recs: list[dict]) -> dict | None:
        if not recs:
            return None
        frauds = [r for r in recs if r["actual_class"] == 1]
        genuine = [r for r in recs if r["actual_class"] == 0]
        matrix = {lbl: {a: sum(r["decision"] == a for r in grp) for a in ["APPROVE", "REVIEW", "BLOCK"]}
                  for lbl, grp in [("Fraud", frauds), ("Genuine", genuine)]}
        outcomes: dict[str, int] = {}
        for r in recs:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        caught = sum(r["decision"] != "APPROVE" for r in frauds)
        fraud_amount = sum(r["amount"] for r in frauds)
        caught_amount = sum(r["amount"] for r in frauds if r["decision"] != "APPROVE")
        realized = sum(r["realized_cost"] for r in recs)
        approve_all = sum(max(r["amount"], self.engine.min_fn_cost) for r in frauds)
        return {
            "labelled": len(recs),
            "frauds": len(frauds),
            "genuine": len(genuine),
            "matrix": matrix,
            "outcomes": outcomes,
            "fraud_catch_rate": round(caught / len(frauds), 4) if frauds else None,
            "fraud_amount_caught_rate": round(caught_amount / fraud_amount, 4) if fraud_amount else None,
            "false_decline_rate": round(matrix["Genuine"]["BLOCK"] / len(genuine), 4) if genuine else None,
            "review_rate": round(sum(r["decision"] == "REVIEW" for r in recs) / len(recs), 4),
            "precision_flagged": round(caught / max(1, sum(r["decision"] != "APPROVE" for r in recs)), 4),
            "realized_cost": round(realized, 2),
            "realized_cost_if_approve_all": round(approve_all, 2),
            "realized_savings": round(approve_all - realized, 2),
        }

    # ---------- info ----------
    def model_info(self) -> dict:
        params = self.model.get_params()
        return {
            "model_version": config.MODEL_VERSION,
            "model_type": type(self.model).__name__,
            "model_path": config.MODEL_PATH.name,
            "loaded_at": self.loaded_at,
            "n_features": len(self.feature_cols),
            "feature_cols": self.feature_cols,
            "feature_descriptions": {c: describe(c) for c in self.feature_cols},
            "hyperparameters": {k: params.get(k) for k in
                                ["n_estimators", "learning_rate", "max_depth", "subsample",
                                 "colsample_bytree", "scale_pos_weight"]},
            "decision_engine": self.engine.as_dict(),
            "verdict_bands": {"FRAUD": config.FRAUD_PROB, "SUSPICIOUS": config.SUSPICIOUS_PROB},
            "notebook_threshold": self.model_threshold,
            "explainability": "TreeSHAP via XGBoost pred_contribs (log-odds)",
            "history_size": self.features.history_size(),
            "dataset_available": self.testset.available,
            "storage": "postgresql" if self.repo is not None else "memory",
            "model_file": self.model_file,
            "evaluation": self.evaluator.status(),
        }
