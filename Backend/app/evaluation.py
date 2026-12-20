"""Offline evaluation on the labelled data, for the dashboard.

Everything here is computed once from `creditcard.csv` (time-sorted, latest TEST_FRACTION = test
period, exactly as in the notebook) and then served from memory:

* overview      - dataset statistics and the policy's results on the test period
* performance   - PR / ROC curves, confusion matrix at any threshold, calibration
* cost analysis - financial loss across thresholds and strategies, for any cost matrix
* explainability- global TreeSHAP (importance, beeswarm, dependence)
* monitoring    - feature / prediction drift and labelled performance per time window,
                  model versions (MLflow registry when available) and saved drift reports
"""
from __future__ import annotations

import hashlib
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import wasserstein_distance
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

from . import config
from .batch_features import build_features, read_dataset, scale_amount
from .schemas import V_FEATURES

ACTIONS = np.array(["APPROVE", "BLOCK", "REVIEW"])          # same tie-break order as the live engine
PROB_BINS = [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 + 1e-9]
AMOUNT_BANDS = [0, 10, 50, 100, 250, 1000, np.inf]
AMOUNT_BAND_LABELS = ["<10", "10-50", "50-100", "100-250", "250-1k", "1k+"]

# Drift settings - same as monitoring/drift_monitor.py
EXCLUDE_FROM_DRIFT = {"Time", "Time_days"}     # monotonic in time: always "drifts"
WASSERSTEIN_THRESHOLD = 0.1
DATASET_DRIFT_SHARE = 0.5
PSI_ALERT = 0.2
MISSING_ALERT = 0.01
AMOUNT_ALERT = 0.25
DEGRADATION_PR_AUC = 0.8                       # window PR-AUC below 80% of the test-period value
DEGRADATION_RECALL_PP = 0.10                   # or policy recall 10 points below


class EvaluationUnavailable(RuntimeError):
    """Raised when the labelled dataset is missing or evaluation failed."""


# --------------------------------------------------------------------------- helpers
def clean(obj):
    """Make numpy values JSON-safe; NaN / inf become None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def downsample(n_points: int, *arrays, keep_changes_in=None):
    """Evenly spaced points, plus (optionally) every point where `keep_changes_in` changes value,
    so step-shaped curves such as precision-recall keep their shape."""
    idx = np.linspace(0, len(arrays[0]) - 1, n_points).round().astype(int)
    if keep_changes_in is not None:
        ch = np.flatnonzero(np.diff(np.asarray(keep_changes_in)) != 0)
        idx = np.concatenate([idx, ch, ch + 1])
    idx = np.unique(idx)
    return [np.asarray(a)[idx] for a in arrays]


def vector_decide(p, amount, fp_cost, review_cost, min_fn_cost, use_review) -> np.ndarray:
    """Vectorised CostSensitiveDecisionEngine.decide."""
    a = np.maximum(amount, min_fn_cost)
    review = np.full(len(p), review_cost if use_review else np.inf, dtype=float)
    costs = np.column_stack([p * a, (1 - p) * fp_cost, review])
    return ACTIONS[costs.argmin(axis=1)]


def cost_breakdown(decision, amount, y, fp_cost, review_cost, min_fn_cost) -> dict:
    """Realised cost of a set of decisions once the labels are known."""
    a = np.maximum(amount, min_fn_cost)
    missed = (y == 1) & (decision == "APPROVE")
    declined = (y == 0) & (decision == "BLOCK")
    reviews = decision == "REVIEW"
    out = {
        "missed_fraud_loss": float(a[missed].sum()),
        "false_decline_cost": float(declined.sum() * fp_cost),
        "review_cost": float(reviews.sum() * review_cost),
        "frauds_caught": int(((y == 1) & (decision != "APPROVE")).sum()),
        "frauds_missed": int(missed.sum()),
        "false_declines": int(declined.sum()),
        "reviews": int(reviews.sum()),
        "blocks": int((decision == "BLOCK").sum()),
    }
    out["total_cost"] = out["missed_fraud_loss"] + out["false_decline_cost"] + out["review_cost"]
    return out


def psi(ref: np.ndarray, cur: np.ndarray, bins=None, n_bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    if bins is None:
        bins = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
        bins[0], bins[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, bins)[0] / len(ref), 1e-6, None)
    k = np.clip(np.histogram(cur, bins)[0] / len(cur), 1e-6, None)
    return float(np.sum((k - r) * np.log(k / r)))


def normed_wasserstein(ref: np.ndarray, cur: np.ndarray) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    sd = ref.std()
    return float(wasserstein_distance(ref, cur) / sd) if sd > 0 else 0.0


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
                     for b in range(n_bins) if (bins == b).any()))


def amount_stats(a: np.ndarray) -> dict:
    a = a[~np.isnan(a)]
    return {"mean": a.mean(), "median": np.median(a), "p95": np.quantile(a, 0.95),
            "p99": np.quantile(a, 0.99), "share_over_1000": (a > 1000).mean()}


def simulate_shift(raw: pd.DataFrame, start: int, seed: int = 42) -> pd.DataFrame:
    """Demo only (same as drift_monitor): inflate amounts by 80% and blank 3% of V1-V5 after `start`."""
    raw = raw.copy()
    rng = np.random.default_rng(seed)
    idx = raw.index[start:]
    raw.loc[idx, "Amount"] *= 1.8
    for col in ["V1", "V2", "V3", "V4", "V5"]:
        raw.loc[rng.choice(idx, int(len(idx) * 0.03), replace=False), col] = np.nan
    return raw


# --------------------------------------------------------------------------- evaluator
class OfflineEvaluator:
    def __init__(self, bundle: dict, engine, dataset_path: Path = config.DATASET_PATH):
        self.model = bundle["model"]
        self.booster: xgb.Booster = self.model.get_booster()
        self.feature_cols: list[str] = list(bundle["feature_cols"])
        self.scaler = bundle["amount_scaler"]
        self.model_threshold = float(bundle.get("threshold", 0.5))
        self.engine = engine
        self.path = Path(dataset_path)
        self._lock = threading.Lock()
        self._d: dict | None = None
        self._state, self._error, self._seconds = "idle", None, None
        self._cache: dict = {}
        self._versions_cache: tuple[float, dict] | None = None

    # ---------- lifecycle ----------
    @property
    def available(self) -> bool:
        return self.path.is_file()

    def status(self) -> dict:
        return {"dataset_available": self.available, "state": self._state,
                "error": self._error, "compute_seconds": self._seconds}

    def warm_up(self) -> None:
        if self.available:
            threading.Thread(target=self._try_load, name="evaluation-warm-up", daemon=True).start()

    def _try_load(self) -> None:
        try:
            self.data()
        except Exception:      # the error is kept in status(); requests will re-raise it
            pass

    def data(self) -> dict:
        if self._d is not None:
            return self._d
        if not self.available:
            raise EvaluationUnavailable(f"Dataset not found at {self.path}. Download creditcard.csv into Dataset/.")
        with self._lock:
            if self._d is None:
                self._state, start = "computing", time.perf_counter()
                try:
                    self._d = self._compute()
                except Exception as exc:
                    self._state, self._error = "error", f"{type(exc).__name__}: {exc}"
                    raise EvaluationUnavailable(self._error) from exc
                self._state, self._error = "ready", None
                self._seconds = round(time.perf_counter() - start, 1)
        return self._d

    def _score_frame(self, feats: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(feats[self.feature_cols])[:, 1]

    def _decide(self, p, amount):
        e = self.engine
        return vector_decide(p, amount, e.fp_cost, e.review_cost, e.min_fn_cost, e.use_review)

    def _compute(self) -> dict:
        raw = read_dataset(self.path)
        raw_cols = list(raw.columns)
        feats = scale_amount(build_features(raw), self.scaler, copy=False)   # build_features already copied
        del raw                    # feats keeps every raw column: one full-size frame in memory, not two
        p = self._score_frame(feats)
        y = feats["Class"].to_numpy(int)
        amount = feats["Amount"].to_numpy(float)
        split = int(len(feats) * (1 - config.TEST_FRACTION))
        rng = np.random.default_rng(42)

        # Whole-dataset statistics
        hour = ((feats["Time"] // 3600) % 24).astype(int).to_numpy()
        hourly = [{"hour": h, "transactions": int((hour == h).sum()), "frauds": int(y[hour == h].sum())}
                  for h in range(24)]
        edges = np.concatenate([[0], np.logspace(0, np.log10(max(amount.max(), 10) + 1), 30)])
        amount_hist = {"edges": edges.round(2).tolist(),
                       "genuine": np.histogram(amount[y == 0], edges)[0].tolist(),
                       "fraud": np.histogram(amount[y == 1], edges)[0].tolist()}
        summary = {
            "rows": len(feats), "frauds": int(y.sum()), "fraud_rate": float(y.mean()),
            "total_amount": float(amount.sum()), "fraud_amount": float(amount[y == 1].sum()),
            "median_amount": float(np.median(amount)),
            "median_fraud_amount": float(np.median(amount[y == 1])),
            "hours_covered": float(feats["Time"].max() / 3600),
            "train_rows": split, "train_frauds": int(y[:split].sum()),
            "test_rows": len(feats) - split, "test_frauds": int(y[split:].sum()),
        }

        # Test period, scored and decided by the cost-sensitive engine
        test_feats = feats.iloc[split:].copy()
        test_feats["fraud_probability"] = p[split:]
        test_feats["decision"] = self._decide(p[split:], amount[split:])
        test_feats["Class"] = y[split:]

        # Drift reference: a sample of the training period
        ref_idx = np.sort(rng.choice(split, min(config.DRIFT_REFERENCE_ROWS, split), replace=False))
        ref_feats = feats.iloc[ref_idx].copy()
        ref_feats["fraud_probability"] = p[ref_idx]
        ref_feats["decision"] = self._decide(p[ref_idx], amount[ref_idx])
        raw_test = feats.iloc[split:][raw_cols].reset_index(drop=True)   # replay / sampling / drift shift
        del feats

        # TreeSHAP on every test fraud + a random sample of genuine test transactions
        yt = y[split:]
        fraud_pos = np.flatnonzero(yt == 1)
        gen_pos = rng.choice(np.flatnonzero(yt == 0), min(config.SHAP_SAMPLE_GENUINE, int((yt == 0).sum())),
                             replace=False)
        shap_pos = np.concatenate([fraud_pos, np.sort(gen_pos)])
        X_shap = test_feats.iloc[shap_pos][self.feature_cols]
        contribs = self.booster.predict(xgb.DMatrix(X_shap), pred_contribs=True)

        # Benchmark: single-transaction model + SHAP latency (no network, no feature history)
        bench_rows = test_feats[self.feature_cols].iloc[:50]
        t0 = time.perf_counter()
        for i in range(len(bench_rows)):
            row = bench_rows.iloc[[i]]
            self.model.predict_proba(row)
            self.booster.predict(xgb.DMatrix(row), pred_contribs=True)
        bench_ms = (time.perf_counter() - t0) * 1000 / len(bench_rows)

        return {
            "summary": summary, "hourly": hourly, "amount_hist": amount_hist,
            "raw_test": raw_test,
            "test": test_feats.reset_index(drop=True),
            "ref": ref_feats.reset_index(drop=True),
            "y": yt, "p": p[split:], "amount": amount[split:],
            "shap": {"values": contribs[:, :-1], "base": float(contribs[0, -1]),
                     "X": X_shap.to_numpy(float), "y": yt[shap_pos],
                     "n_fraud": len(fraud_pos), "n_genuine": len(gen_pos)},
            "benchmark_latency_ms": bench_ms,
            "computed_at": datetime.now(timezone.utc).isoformat(),
        }

    # ---------- overview ----------
    def overview(self) -> dict:
        d = self.data()
        y, p, amount = d["y"], d["p"], d["amount"]
        e = self.engine
        decision = d["test"]["decision"].to_numpy()
        engine = cost_breakdown(decision, amount, y, e.fp_cost, e.review_cost, e.min_fn_cost)
        approve_all = float(np.maximum(amount[y == 1], e.min_fn_cost).sum())
        flagged_fraud = (y == 1) & (decision != "APPROVE")
        a_exp = np.maximum(amount, e.min_fn_cost)
        expected = np.select([decision == "APPROVE", decision == "BLOCK"],
                             [p * a_exp, (1 - p) * e.fp_cost], default=e.review_cost)
        return clean({
            "dataset": d["summary"],
            "test_period": {
                "transactions": len(y), "frauds": int(y.sum()),
                "frauds_detected": int(flagged_fraud.sum()),
                "detection_rate": flagged_fraud.sum() / max(1, y.sum()),
                "fraud_amount": float(amount[y == 1].sum()),
                "fraud_amount_caught": float(amount[flagged_fraud].sum()),
                "decisions": {a: int((decision == a).sum()) for a in ["APPROVE", "REVIEW", "BLOCK"]},
                "expected_cost": float(expected.sum()),
                "expected_cost_if_approve_all": float((p * a_exp).sum()),
                "realized_cost": engine["total_cost"],
                "realized_cost_if_approve_all": approve_all,
                "cost_savings": approve_all - engine["total_cost"],
                "savings_rate": (approve_all - engine["total_cost"]) / approve_all if approve_all else None,
                "false_declines": engine["false_declines"],
                "reviews": engine["reviews"],
                "pr_auc": average_precision_score(y, p),
                "roc_auc": roc_auc_score(y, p),
            },
            "hourly": d["hourly"],
            "amount_hist": d["amount_hist"],
            "benchmark_latency_ms": d["benchmark_latency_ms"],
            "cost_matrix": e.as_dict(),
            "computed_at": d["computed_at"],
        })

    # ---------- model performance ----------
    def performance(self, threshold: float) -> dict:
        d = self.data()
        y, p = d["y"], d["p"]
        prec, rec, thr = precision_recall_curve(y, p)
        thr_full = np.append(thr, 1.0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
        best = int(np.argmax(f1[:-1]))
        fpr, tpr, roc_thr = roc_curve(y, p)
        pr_p, pr_r, pr_t = downsample(300, prec, rec, thr_full, keep_changes_in=rec)
        roc_f, roc_t, roc_th = downsample(400, fpr, tpr, np.clip(roc_thr, 0, 1))

        pred = p >= threshold
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        idx = np.digitize(p, PROB_BINS) - 1
        calibration = [{"bin": f"{PROB_BINS[b]:g}-{min(PROB_BINS[b + 1], 1):g}",
                        "mean_predicted": float(p[idx == b].mean()), "fraud_rate": float(y[idx == b].mean()),
                        "count": int((idx == b).sum()), "frauds": int(y[idx == b].sum())}
                       for b in range(len(PROB_BINS) - 1) if (idx == b).any()]

        log_edges = np.linspace(-6, 0, 37)
        lp = np.log10(np.clip(p, 1e-6, 1))
        decision = d["test"]["decision"].to_numpy()
        policy_matrix = {lbl: {a: int(((y == cls) & (decision == a)).sum()) for a in ["APPROVE", "REVIEW", "BLOCK"]}
                         for lbl, cls in [("Fraud", 1), ("Genuine", 0)]}
        flagged = decision != "APPROVE"
        return clean({
            "n": len(y), "frauds": int(y.sum()), "base_rate": float(y.mean()),
            "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier_score": brier_score_loss(y, p), "ece": ece(y, p),
            "pr_curve": {"precision": pr_p, "recall": pr_r, "threshold": pr_t},
            "roc_curve": {"fpr": roc_f, "tpr": roc_t, "threshold": roc_th},
            "threshold": threshold,
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "at_threshold": {"precision": precision, "recall": recall,
                             "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                             "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
                             "flag_rate": float(pred.mean())},
            "best_f1": {"threshold": float(thr[best]), "f1": float(f1[best]),
                        "precision": float(prec[best]), "recall": float(rec[best])},
            "notebook_threshold": self.model_threshold,
            "policy": {"matrix": policy_matrix,
                       "precision": float(((y == 1) & flagged).sum() / max(1, flagged.sum())),
                       "recall": float(((y == 1) & flagged).sum() / max(1, y.sum()))},
            "calibration": calibration,
            "score_hist": {"log10_edges": log_edges,
                           "genuine": np.histogram(lp[y == 0], log_edges)[0],
                           "fraud": np.histogram(lp[y == 1], log_edges)[0]},
        })

    # ---------- cost analysis ----------
    def cost_analysis(self, fp_cost: float, review_cost: float, min_fn_cost: float, use_review: bool) -> dict:
        d = self.data()
        y, p, amount = d["y"], d["p"], d["amount"]
        a = np.maximum(amount, min_fn_cost)

        # Single-threshold policy (BLOCK if p >= t else APPROVE), all thresholds at once
        order = np.argsort(p[y == 1])
        pf, af = p[y == 1][order], a[y == 1][order]
        cum_loss = np.concatenate([[0.0], np.cumsum(af)])
        pg = np.sort(p[y == 0])
        thresholds = np.unique(np.concatenate([np.logspace(-4, 0, 121)[:-1], np.linspace(0.01, 0.99, 99)]))
        k_missed = np.searchsorted(pf, thresholds, side="left")
        missed_loss = cum_loss[k_missed]
        false_declines = len(pg) - np.searchsorted(pg, thresholds, side="left")
        decline_cost = false_declines * fp_cost
        total = missed_loss + decline_cost
        best = int(np.argmin(total))

        def single(t):
            return np.where(p >= t, "BLOCK", "APPROVE")

        engine_decision = vector_decide(p, amount, fp_cost, review_cost, min_fn_cost, use_review)
        args = (amount, y, fp_cost, review_cost, min_fn_cost)
        strategies = {
            "Approve everything": cost_breakdown(np.full(len(y), "APPROVE"), *args),
            "Block everything": cost_breakdown(np.full(len(y), "BLOCK"), *args),
        }
        if use_review:
            strategies["Review everything"] = cost_breakdown(np.full(len(y), "REVIEW"), *args)
        strategies["Threshold 0.5"] = cost_breakdown(single(0.5), *args)
        if not np.isclose(self.model_threshold, 0.5):
            strategies[f"Notebook threshold ({self.model_threshold:.3g})"] = cost_breakdown(
                single(self.model_threshold), *args)
        strategies[f"Best single threshold ({thresholds[best]:.3g}, hindsight)"] = cost_breakdown(
            single(thresholds[best]), *args)
        strategies["Cost-sensitive engine"] = cost_breakdown(engine_decision, *args)
        baseline = strategies["Approve everything"]["total_cost"]
        for s in strategies.values():
            s["savings_vs_approve_all"] = baseline - s["total_cost"]

        band = np.digitize(amount, AMOUNT_BANDS) - 1
        by_band = []
        for b, label in enumerate(AMOUNT_BAND_LABELS):
            m = band == b
            row = {"band": label, "transactions": int(m.sum()), "frauds": int(y[m].sum()),
                   "fraud_amount": float(amount[m & (y == 1)].sum())}
            for name, dec in [("engine", engine_decision), ("threshold_0_5", single(0.5))]:
                row[name] = cost_breakdown(dec[m], amount[m], y[m], fp_cost, review_cost, min_fn_cost)["total_cost"]
            row["approve_all"] = float(a[m & (y == 1)].sum())
            by_band.append(row)

        return clean({
            "cost_matrix": {"fp_cost": fp_cost, "review_cost": review_cost, "min_fn_cost": min_fn_cost,
                            "use_review": use_review, "fn_cost": "transaction amount"},
            "n": len(y), "frauds": int(y.sum()),
            "threshold_sweep": {"threshold": thresholds, "missed_fraud_loss": missed_loss,
                                "false_decline_cost": decline_cost, "total_cost": total,
                                "frauds_caught": int(y.sum()) - k_missed, "false_declines": false_declines},
            "best_threshold": {"threshold": thresholds[best], "total_cost": total[best]},
            "strategies": strategies,
            "by_amount_band": by_band,
            "note": "Single-threshold policies block when p >= threshold. The best threshold is picked on the "
                    "test set itself, so it is optimistic; the cost-sensitive engine needs no tuning.",
        })

    # ---------- explainability ----------
    def explainability(self, top_n: int = 15, points: int = 600) -> dict:
        s = self.data()["shap"]
        sv, X, y = s["values"], s["X"], s["y"]
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(-mean_abs)
        from .services import describe          # local import: services imports this module
        importance = [{"feature": self.feature_cols[i], "description": describe(self.feature_cols[i]),
                       "mean_abs_shap": float(mean_abs[i]),
                       "mean_shap_fraud": float(sv[y == 1, i].mean()) if (y == 1).any() else None,
                       "mean_shap_genuine": float(sv[y == 0, i].mean())}
                      for i in order]

        rng = np.random.default_rng(0)
        fraud_idx = np.flatnonzero(y == 1)
        gen_idx = np.flatnonzero(y == 0)
        pick = np.concatenate([fraud_idx, rng.choice(gen_idx, min(len(gen_idx), max(0, points - len(fraud_idx))),
                                                     replace=False)])
        beeswarm = []
        for i in order[:top_n]:
            col = X[:, i]
            rank = pd.Series(col).rank(pct=True).to_numpy()      # colour = feature value percentile
            beeswarm.append({"feature": self.feature_cols[i], "shap": sv[pick, i],
                             "value_pct": rank[pick], "is_fraud": y[pick] == 1})
        return clean({
            "base_value": s["base"], "units": "log-odds",
            "sample": {"frauds": s["n_fraud"], "genuine": s["n_genuine"],
                       "note": "All test-period frauds plus a random sample of genuine transactions."},
            "importance": importance,
            "beeswarm": beeswarm,
            "note": "SHAP explains model behaviour, not the actual cause of fraud.",
        })

    def dependence(self, feature: str) -> dict:
        if feature not in self.feature_cols:
            raise KeyError(feature)
        s = self.data()["shap"]
        i = self.feature_cols.index(feature)
        return clean({"feature": feature, "value": s["X"][:, i], "shap": s["values"][:, i],
                      "is_fraud": s["y"] == 1})

    # ---------- monitoring ----------
    def monitoring(self, n_windows: int = 4, simulate: bool = False) -> dict:
        key = (n_windows, simulate)
        if key not in self._cache:
            self._cache[key] = self._monitoring(n_windows, simulate)
        return self._cache[key]

    def _monitoring(self, n_windows: int, simulate: bool) -> dict:
        d = self.data()
        e = self.engine
        ref, test = d["ref"], d["test"]
        edges = np.linspace(0, len(test), n_windows + 1).astype(int)
        if simulate:
            raw = simulate_shift(d["raw_test"], int(edges[-2]))
            shifted = scale_amount(build_features(raw), self.scaler)
            shifted["fraud_probability"] = self._score_frame(shifted)
            shifted["decision"] = self._decide(shifted["fraud_probability"].to_numpy(), raw["Amount"].to_numpy())
            shifted["Class"] = raw["Class"].to_numpy()
            test = pd.concat([test.iloc[:edges[-2]], shifted.iloc[edges[-2]:]], ignore_index=True)

        cols = [c for c in self.feature_cols if c not in EXCLUDE_FROM_DRIFT] + ["Amount"]
        raw_cols = ["Amount", *V_FEATURES]
        ref_p = ref["fraud_probability"].to_numpy()
        ref_amount = amount_stats(ref["Amount"].to_numpy(float))
        ref_missing = ref[raw_cols].isna().mean()

        yt, pt = d["y"], d["p"]
        dt = test["decision"].to_numpy()
        baseline = {"pr_auc": average_precision_score(yt, pt),
                    "policy_recall": float(((yt == 1) & (dt != "APPROVE")).sum() / max(1, yt.sum()))}

        windows, heat = [], {}
        for w in range(n_windows):
            cur = test.iloc[edges[w]:edges[w + 1]]
            name = f"W{w + 1}"
            drift = []
            for col in cols:
                r, k = ref[col].to_numpy(float), cur[col].to_numpy(float)
                wd = normed_wasserstein(r, k)
                drift.append({"column": col, "wasserstein_normed": wd, "psi": psi(r, k),
                              "drifted": bool(wd > WASSERSTEIN_THRESHOLD)})
                heat.setdefault(col, []).append(wd)
            drift.sort(key=lambda r: -(r["wasserstein_normed"] or 0))
            n_drift = sum(r["drifted"] for r in drift)

            cur_p = cur["fraud_probability"].to_numpy()
            cur_amount = amount_stats(cur["Amount"].to_numpy(float))
            missing = cur[raw_cols].isna().mean()
            missing_cols = list(missing[missing > ref_missing + MISSING_ALERT].index)
            y, dec, amt = cur["Class"].to_numpy(int), cur["decision"].to_numpy(), cur["Amount"].to_numpy(float)
            both = 0 < y.sum() < len(y)
            perf = {
                "frauds": int(y.sum()),
                "pr_auc": average_precision_score(y, cur_p) if both else None,
                "policy_recall": float(((y == 1) & (dec != "APPROVE")).sum() / y.sum()) if y.sum() else None,
                "policy_precision": float(((y == 1) & (dec != "APPROVE")).sum() / max(1, (dec != "APPROVE").sum())),
                **{k: v for k, v in cost_breakdown(dec, amt, y, e.fp_cost, e.review_cost, e.min_fn_cost).items()
                   if k in ("total_cost", "missed_fraud_loss")},
            }
            perf["realized_cost_per_txn"] = perf["total_cost"] / len(cur)

            alerts = []
            if n_drift / len(cols) >= DATASET_DRIFT_SHARE:
                alerts.append("dataset drift")
            pred_psi = psi(ref_p, cur_p, bins=PROB_BINS)
            if pred_psi > PSI_ALERT:
                alerts.append("prediction drift")
            if missing_cols:
                alerts.append("missing values")
            mean_change = cur_amount["mean"] / ref_amount["mean"] - 1
            p95_change = cur_amount["p95"] / ref_amount["p95"] - 1
            if abs(mean_change) > AMOUNT_ALERT or abs(p95_change) > AMOUNT_ALERT:
                alerts.append("amount shift")
            degraded = bool(
                (perf["pr_auc"] is not None and perf["pr_auc"] < DEGRADATION_PR_AUC * baseline["pr_auc"])
                or (perf["policy_recall"] is not None
                    and perf["policy_recall"] < baseline["policy_recall"] - DEGRADATION_RECALL_PP))
            drifted = bool(alerts)
            status = ("retrain recommended" if drifted and degraded else "watch" if drifted
                      else "investigate" if degraded else "healthy")
            windows.append({
                "window": name, "rows": len(cur),
                "hours_from": float(cur["Time"].min() / 3600), "hours_to": float(cur["Time"].max() / 3600),
                "simulated_shift": simulate and w == n_windows - 1,
                "drifted_columns": n_drift, "drift_share": n_drift / len(cols),
                "top_drifted": [r["column"] for r in drift if r["drifted"]][:5],
                "columns": drift,
                "prediction_psi": pred_psi,
                "mean_fraud_probability": float(cur_p.mean()),
                "prob_dist": (np.histogram(cur_p, PROB_BINS)[0] / len(cur_p)),
                "flag_rate": float((dec != "APPROVE").mean()),
                "decisions": {a: int((dec == a).sum()) for a in ["APPROVE", "REVIEW", "BLOCK"]},
                "amount": cur_amount, "amount_mean_change": mean_change, "amount_p95_change": p95_change,
                "max_missing_share": float(missing.max()), "missing_columns": missing_cols,
                "performance": perf, "degraded": degraded,
                "alerts": alerts, "drift_detected": drifted, "status": status,
            })

        top_cols = sorted(heat, key=lambda c: -np.nanmax(heat[c]))[:15]
        return clean({
            "reference": {"rows": len(ref), "period": "training period sample",
                          "mean_fraud_probability": float(ref_p.mean()),
                          "prob_dist": np.histogram(ref_p, PROB_BINS)[0] / len(ref_p),
                          "flag_rate": float((ref["decision"] != "APPROVE").mean()),
                          "amount": ref_amount},
            "prob_bins": PROB_BINS[:-1] + [1.0],
            "baseline": baseline,
            "windows": windows,
            "heatmap": {"columns": top_cols, "windows": [w["window"] for w in windows],
                        "values": [heat[c] for c in top_cols]},
            "thresholds": {"wasserstein": WASSERSTEIN_THRESHOLD, "dataset_drift_share": DATASET_DRIFT_SHARE,
                           "psi": PSI_ALERT, "amount_change": AMOUNT_ALERT,
                           "degradation_pr_auc_ratio": DEGRADATION_PR_AUC,
                           "degradation_recall_points": DEGRADATION_RECALL_PP},
            "note": "Drift is a warning only. Retraining is recommended when drift comes with degraded "
                    "labelled performance.",
        })

    def live_drift(self, records: list[dict]) -> dict | None:
        """Compare transactions scored by the live API with the test period."""
        if len(records) < 20 or self._d is None:
            return None
        p = np.array([r["fraud_probability"] for r in records])
        amt = np.array([r["amount"] for r in records], dtype=float)
        dec = np.array([r["decision"] for r in records])
        ref_p, ref_a = self._d["p"], self._d["amount"]
        return clean({
            "transactions": len(records),
            "prediction_psi": psi(ref_p, p, bins=PROB_BINS),
            "amount_psi": psi(ref_a, amt),
            "mean_fraud_probability": float(p.mean()), "mean_fraud_probability_ref": float(ref_p.mean()),
            "flag_rate": float((dec != "APPROVE").mean()),
            "flag_rate_ref": float((self._d["test"]["decision"] != "APPROVE").mean()),
            "prob_dist": np.histogram(p, PROB_BINS)[0] / len(p),
            "prob_dist_ref": np.histogram(ref_p, PROB_BINS)[0] / len(ref_p),
        })


# --------------------------------------------------------------------------- versions + reports
def model_file_info(path: Path) -> dict:
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": path.name, "size_mb": round(stat.st_size / 1e6, 2), "sha256": digest[:12],
            "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}


REGISTRY_METRICS = ["pr_auc", "roc_auc", "policy_precision", "policy_recall", "brier_score", "ece",
                    "realized_cost", "savings_vs_approve_all"]


def mlflow_versions(cache: dict, ttl: float = 30.0) -> dict:
    """Registered model versions from MLflow, if a tracking database exists. Cached for `ttl` seconds."""
    now = time.time()
    if cache.get("at", 0) > now - ttl:
        return cache["value"]
    db = config.MLFLOW_TRACKING_URI
    if db.startswith("sqlite:///") and not Path(db.removeprefix("sqlite:///")).is_file():
        value = {"available": False, "versions": [],
                 "reason": "No MLflow database yet. Run: python -m monitoring.train_mlflow --log-existing --promote"}
    else:
        try:
            from mlflow.tracking import MlflowClient
            client = MlflowClient(tracking_uri=db)
            versions = []
            # search_model_versions leaves `aliases` empty; the registered model carries {alias: version}
            alias_map: dict[int, list[str]] = {}
            try:
                for alias, ver in (client.get_registered_model(config.MLFLOW_MODEL_NAME).aliases or {}).items():
                    alias_map.setdefault(int(ver), []).append(alias)
            except Exception:  # noqa: BLE001 - model not registered yet
                pass
            for mv in client.search_model_versions(f"name='{config.MLFLOW_MODEL_NAME}'"):
                run = client.get_run(mv.run_id) if mv.run_id else None
                versions.append({
                    "version": int(mv.version),
                    "aliases": sorted(set(getattr(mv, "aliases", None) or []) | set(alias_map.get(int(mv.version), []))),
                    "status": mv.status, "run_id": mv.run_id,
                    "created": datetime.fromtimestamp(mv.creation_timestamp / 1000, timezone.utc).isoformat(),
                    "strategy": run.data.params.get("imbalance_strategy") if run else None,
                    "metrics": {k: run.data.metrics.get(k) for k in REGISTRY_METRICS} if run else {},
                })
            versions.sort(key=lambda v: -v["version"])
            value = {"available": True, "model_name": config.MLFLOW_MODEL_NAME, "versions": versions,
                     "reason": None if versions else "No registered versions yet."}
        except Exception as exc:          # mlflow missing or DB unreadable: the page still works
            value = {"available": False, "versions": [], "reason": f"{type(exc).__name__}: {exc}"}
    cache.update(at=now, value=clean(value))
    return cache["value"]


REPORT_FOLDERS = ("drift", "performance")


def list_reports() -> list[dict]:
    out = []
    for folder in REPORT_FOLDERS:
        base = config.REPORTS_DIR / folder
        if not base.is_dir():
            continue
        for f in sorted(base.iterdir(), key=lambda f: -f.stat().st_mtime):
            if f.suffix.lower() in {".html", ".csv", ".png"}:
                out.append({"folder": folder, "name": f.name, "kind": f.suffix.lstrip(".").lower(),
                            "size_kb": round(f.stat().st_size / 1024, 1),
                            "modified": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
                            "url": f"/monitoring/reports/{folder}/{f.name}"})
    return out


def report_path(folder: str, name: str) -> Path | None:
    if folder not in REPORT_FOLDERS or Path(name).name != name:
        return None
    path = (config.REPORTS_DIR / folder / name).resolve()
    return path if path.is_file() and path.parent == (config.REPORTS_DIR / folder).resolve() else None
