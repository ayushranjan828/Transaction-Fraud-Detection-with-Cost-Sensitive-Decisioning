"""Actual performance monitoring once delayed fraud labels are available.

Fraud labels arrive late (chargebacks, customer disputes, analyst reviews). For each time window this
computes ACTUAL precision, recall, PR-AUC, calibration and realized cost on the transactions whose
labels have arrived, compares them with the registered model's baseline, and joins the result with
the drift report:

    drift?  degraded?   verdict
    no      no          healthy
    yes     no          drift only - watch, do not retrain on drift alone
    yes     yes         drift + degradation - retrain / recalibrate
    no      yes         degradation without input drift - concept drift or label issue, investigate
    -       -           insufficient labels - wait for more labels

Examples (from the repo root):
    python -m monitoring.performance_monitor                                  # simulated delayed labels
    python -m monitoring.performance_monitor --as-of-hours 2                  # only labels arrived 2h after the period
    python -m monitoring.performance_monitor --predictions preds.csv --labels labels.csv
        preds.csv : txn_id, Time, Amount, fraud_probability, decision
        labels.csv: txn_id, Class, label_time   (label_time in the same seconds clock as Time)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from . import common as c
from .drift_monitor import simulate_shift

TOLERANCE = {                       # allowed change vs baseline before "degraded"
    "policy_recall": -0.10,         # absolute drop
    "policy_precision": -0.10,
    "pr_auc": -0.10,
    "realized_cost_per_txn": 0.25,  # relative increase
}


def simulate_logs(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the test period and simulate label arrival: frauds after an exponential delay
    (mean --fraud-delay-hours), genuine transactions confirmed after --maturity-hours."""
    raw = c.load_raw()
    split = int(len(raw) * (1 - c.config.TEST_FRACTION))
    if args.simulate_shift:
        raw = simulate_shift(raw, split + (len(raw) - split) * (args.windows - 1) // args.windows)
    scored = c.score(c.load_bundle(), raw).iloc[split:].reset_index(drop=True)
    scored["txn_id"] = np.arange(len(scored))
    rng = np.random.default_rng(42)
    delay = np.where(scored["Class"] == 1,
                     rng.exponential(args.fraud_delay_hours * 3600, len(scored)),
                     args.maturity_hours * 3600)
    preds = scored[["txn_id", "Time", "Amount", "fraud_probability", "decision"]]
    labels = pd.DataFrame({"txn_id": scored["txn_id"], "Class": scored["Class"],
                           "label_time": scored["Time"] + delay})
    return preds, labels


def baseline_metrics(windows: list[dict]) -> tuple[dict, str]:
    """Baseline from the champion (or latest) registered model version, else the first usable window."""
    try:
        mlflow.set_tracking_uri(c.TRACKING_URI)
        client = MlflowClient()
        try:
            mv = client.get_model_version_by_alias(c.MODEL_NAME, "champion")
        except Exception:
            mv = max(client.search_model_versions(f"name='{c.MODEL_NAME}'"), key=lambda v: int(v.version))
        base = {k.removeprefix("baseline_"): float(v) for k, v in mv.tags.items() if k.startswith("baseline_")}
        if all(k in base for k in TOLERANCE):
            return base, f"{c.MODEL_NAME} v{mv.version}"
    except Exception:
        pass
    first = next((w for w in windows if w["status"] == "ok"), None)
    return ({k: first[k] for k in TOLERANCE} if first else {}), "first labelled window"


def degradation(w: dict, base: dict) -> list[str]:
    issues = []
    for k, tol in TOLERANCE.items():
        if k not in base or not np.isfinite(w.get(k, np.nan)):
            continue
        if k == "realized_cost_per_txn":
            if base[k] > 0 and w[k] / base[k] - 1 > tol:
                issues.append(f"{k} +{w[k] / base[k] - 1:.0%}")
        elif w[k] - base[k] < tol:
            issues.append(f"{k} {w[k] - base[k]:+.3f}")
    return issues


def verdict(status: str, drift: bool | None, degraded: bool) -> str:
    if status != "ok":
        return "insufficient labels - wait"
    if degraded and drift:
        return "drift + degradation - retrain / recalibrate"
    if degraded:
        return "degradation without input drift - investigate concept drift / labels"
    if drift:
        return "drift only - watch, performance still OK"
    return "healthy"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", help="prediction log CSV")
    ap.add_argument("--labels", help="delayed label CSV")
    ap.add_argument("--windows", type=int, default=4, help="time windows (match drift_monitor for the join)")
    ap.add_argument("--as-of-hours", type=float, default=None,
                    help="evaluate with labels arrived by end-of-period + N hours (default: all labels)")
    ap.add_argument("--fraud-delay-hours", type=float, default=3.0, help="simulation: mean fraud label delay")
    ap.add_argument("--maturity-hours", type=float, default=1.0, help="simulation: genuine label delay")
    ap.add_argument("--min-coverage", type=float, default=0.8, help="min share of labelled rows in a window")
    ap.add_argument("--min-frauds", type=int, default=5, help="min labelled frauds for precision/recall")
    ap.add_argument("--simulate-shift", action="store_true", help="same injected shift as drift_monitor")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    if args.predictions and args.labels:
        preds, labels = pd.read_csv(args.predictions), pd.read_csv(args.labels)
    else:
        preds, labels = simulate_logs(args)

    df = preds.merge(labels, on="txn_id", how="left").sort_values("Time").reset_index(drop=True)
    as_of = df["Time"].max() + args.as_of_hours * 3600 if args.as_of_hours is not None else np.inf
    df["labelled"] = df["Class"].notna() & (df["label_time"] <= as_of)

    rows = []
    for i, part in enumerate(c.split_windows(df, args.windows)):
        lab = part[part["labelled"]]
        coverage = len(lab) / len(part) if len(part) else 0.0
        n_fraud = int(lab["Class"].sum())
        status = "ok" if coverage >= args.min_coverage and n_fraud >= args.min_frauds else "insufficient_labels"
        m = c.evaluate(lab["Class"].to_numpy(), lab["fraud_probability"].to_numpy(),
                       lab["Amount"].to_numpy(), decision=lab["decision"].to_numpy()) if len(lab) else {}
        rows.append({"window": f"w{i + 1}", "time_from": float(part["Time"].min()),
                     "time_to": float(part["Time"].max()), "rows": len(part),
                     "label_coverage": coverage, "status": status, **m})

    base, base_src = baseline_metrics(rows)
    drift = {}
    drift_file = c.REPORTS_DIR / "drift" / "drift_summary.csv"
    if drift_file.is_file():
        d = pd.read_csv(drift_file)
        drift = dict(zip(d["window"], d["drift_detected"].astype(bool)))
    for r in rows:
        issues = degradation(r, base) if r["status"] == "ok" else []
        r["degraded"] = bool(issues)
        r["degradation"] = "; ".join(issues)
        r["drift_detected"] = drift.get(r["window"])
        r["verdict"] = verdict(r["status"], r["drift_detected"], r["degraded"])

    out_dir = c.REPORTS_DIR / "performance"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "performance_summary.csv", index=False)

    if not args.no_mlflow:
        mlflow.set_tracking_uri(c.TRACKING_URI)
        mlflow.set_experiment(c.MONITORING_EXPERIMENT)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        with mlflow.start_run(run_name=f"performance-{stamp}"):
            mlflow.set_tags({"monitor": "performance", "baseline": base_src,
                             "as_of_hours": str(args.as_of_hours)})
            mlflow.log_params({f"tolerance_{k}": v for k, v in TOLERANCE.items()})
            for step, r in enumerate(rows):
                mlflow.log_metrics({k: float(v) for k, v in r.items()
                                    if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)
                                    and np.isfinite(v)}, step=step)
            mlflow.log_artifacts(str(out_dir), "performance")

    show = ["window", "rows", "label_coverage", "n_fraud", "policy_precision", "policy_recall",
            "pr_auc", "ece", "realized_cost", "drift_detected", "verdict"]
    print(f"Baseline: {base_src} {({k: round(v, 4) for k, v in base.items() if k in TOLERANCE})}")
    print(summary[[s for s in show if s in summary]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nReport: {out_dir / 'performance_summary.csv'}")


if __name__ == "__main__":
    main()
