"""Data / prediction drift monitoring with Evidently (plus a built-in fallback).

Monitors, for each current window against the training reference:
  * feature distribution drift      (Evidently DataDriftPreset; fallback: normed Wasserstein + PSI)
  * prediction distribution drift   (fraud_probability, decision mix)
  * missing values                  (raw input columns)
  * changes in transaction amounts  (mean / median / p95 / p99 / share > 1000, Amount drift)

Drift is a WARNING signal only. It does not prove the model got worse: use
performance_monitor.py once delayed fraud labels arrive.

Examples (from the repo root):
    python -m monitoring.drift_monitor                          # test period in 4 time windows
    python -m monitoring.drift_monitor --simulate-shift         # inject amount inflation + missing values in the last window
    python -m monitoring.drift_monitor --current new_batch.csv  # production batch in creditcard.csv format
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from . import common as c

PROB_BINS = [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 + 1e-9]
EXCLUDE_FROM_DRIFT = {"Time", "Time_days"}   # monotonic in time: always "drifts", not informative
WASSERSTEIN_THRESHOLD = 0.1                  # Evidently's default for large numerical columns
DATASET_DRIFT_SHARE = 0.5                    # Evidently's default share of drifted columns
PSI_ALERT = 0.2
MISSING_ALERT = 0.01                         # +1 pp missing vs reference
AMOUNT_ALERT = 0.25                          # +/-25% change in mean or p95 amount


# --------------------------------------------------------------------------- built-in statistics
def psi(ref: np.ndarray, cur: np.ndarray, bins=None, n_bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    if bins is None:
        bins = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
        bins[0], bins[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins)[0] / len(ref)
    k = np.histogram(cur, bins)[0] / len(cur)
    r, k = np.clip(r, 1e-6, None), np.clip(k, 1e-6, None)
    return float(np.sum((k - r) * np.log(k / r)))


def normed_wasserstein(ref: np.ndarray, cur: np.ndarray) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    sd = ref.std()
    return float(wasserstein_distance(ref, cur) / sd) if sd > 0 else 0.0


def amount_stats(a: pd.Series) -> dict:
    a = a.dropna()
    return {"mean": a.mean(), "median": a.median(), "p95": a.quantile(0.95),
            "p99": a.quantile(0.99), "share_over_1000": (a > 1000).mean()}


def column_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        r, k = ref[col].to_numpy(float), cur[col].to_numpy(float)
        wd = normed_wasserstein(r, k)
        rows.append({"column": col, "wasserstein_normed": wd, "psi": psi(r, k),
                     "drifted": bool(wd > WASSERSTEIN_THRESHOLD),
                     "missing_share_ref": float(np.isnan(r).mean()),
                     "missing_share_cur": float(np.isnan(k).mean())})
    return pd.DataFrame(rows).sort_values("wasserstein_normed", ascending=False)


# --------------------------------------------------------------------------- Evidently
def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], html_path) -> dict:
    """Run the Evidently report, save HTML, return headline numbers. {} if Evidently is unavailable."""
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.metrics import DatasetMissingValueCount, MissingValueCount, ValueDrift
        from evidently.presets import DataDriftPreset
    except Exception as e:  # e.g. evidently 0.7.x + pandas 3.x import error
        warnings.warn(f"Evidently unavailable ({type(e).__name__}: {e}); using built-in drift statistics only.")
        return {}

    num = cols + ["fraud_probability"]
    definition = DataDefinition(numerical_columns=num, categorical_columns=["decision"])
    keep = num + ["decision"]
    ref_ds = Dataset.from_pandas(ref[keep], data_definition=definition)
    cur_ds = Dataset.from_pandas(cur[keep], data_definition=definition)

    report = Report([
        DataDriftPreset(columns=cols),                 # feature distribution drift
        ValueDrift(column="fraud_probability"),        # prediction drift
        ValueDrift(column="decision"),                 # decision-mix drift
        ValueDrift(column="Amount"),                   # transaction amount drift
        DatasetMissingValueCount(),
        *[MissingValueCount(column=col) for col in ["Amount", *c.V_COLS]],
    ])
    snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)
    snapshot.save_html(str(html_path))

    out = {}
    for m in snapshot.dict()["metrics"]:
        name, value = m.get("metric_name", ""), m.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            out["evidently_drifted_columns"] = value.get("count")
            out["evidently_drift_share"] = value.get("share")
        elif name.startswith("ValueDrift") and "fraud_probability" in name:
            out["evidently_prediction_drift_score"] = value
        elif name.startswith("ValueDrift") and "column=Amount" in name:
            out["evidently_amount_drift_score"] = value
        elif name.startswith("DatasetMissingValueCount") and isinstance(value, dict):
            out["evidently_missing_share"] = value.get("share")
    return out


# --------------------------------------------------------------------------- windows
def simulate_shift(raw: pd.DataFrame, start: int, seed: int = 42) -> pd.DataFrame:
    """Demo only: inflate amounts by 80% and blank 3% of V1-V5 after row `start`."""
    raw = raw.copy()
    rng = np.random.default_rng(seed)
    idx = raw.index[start:]
    raw.loc[idx, "Amount"] *= 1.8
    for col in ["V1", "V2", "V3", "V4", "V5"]:
        raw.loc[rng.choice(idx, int(len(idx) * 0.03), replace=False), col] = np.nan
    return raw


def analyse_window(name: str, ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], out_dir) -> dict:
    drift = column_drift(ref, cur, cols)
    drift.to_csv(out_dir / f"drift_columns_{name}.csv", index=False)

    ref_a, cur_a = amount_stats(ref["Amount"]), amount_stats(cur["Amount"])
    pred_psi = psi(ref["fraud_probability"].to_numpy(), cur["fraud_probability"].to_numpy(), bins=PROB_BINS)
    raw_missing = cur[["Amount", *c.V_COLS]].isna().mean()
    ref_missing = ref[["Amount", *c.V_COLS]].isna().mean()

    row = {
        "window": name,
        "time_from": float(cur["Time"].min()), "time_to": float(cur["Time"].max()), "rows": len(cur),
        "drifted_columns": int(drift["drifted"].sum()),
        "drift_share": float(drift["drifted"].mean()),
        "top_drifted": ", ".join(drift.loc[drift["drifted"], "column"].head(5)),
        "prediction_psi": pred_psi,
        "mean_fraud_probability_ref": float(ref["fraud_probability"].mean()),
        "mean_fraud_probability_cur": float(cur["fraud_probability"].mean()),
        "flag_rate_ref": float((ref["decision"] != "APPROVE").mean()),
        "flag_rate_cur": float((cur["decision"] != "APPROVE").mean()),
        "max_missing_share": float(raw_missing.max()),
        "missing_columns": ", ".join(raw_missing[raw_missing > ref_missing + MISSING_ALERT].index),
        "amount_psi": psi(ref["Amount"].to_numpy(float), cur["Amount"].to_numpy(float)),
        **{f"amount_{k}_ref": float(v) for k, v in ref_a.items()},
        **{f"amount_{k}_cur": float(v) for k, v in cur_a.items()},
        "amount_mean_change": float(cur_a["mean"] / ref_a["mean"] - 1),
        "amount_p95_change": float(cur_a["p95"] / ref_a["p95"] - 1),
    }
    row.update(evidently_report(ref, cur, cols, out_dir / f"evidently_{name}.html"))

    alerts = []
    if row["drift_share"] >= DATASET_DRIFT_SHARE:
        alerts.append("dataset_drift")
    if row["prediction_psi"] > PSI_ALERT:
        alerts.append("prediction_drift")
    if row["missing_columns"]:
        alerts.append("missing_values")
    if abs(row["amount_mean_change"]) > AMOUNT_ALERT or abs(row["amount_p95_change"]) > AMOUNT_ALERT:
        alerts.append("amount_shift")
    row["alerts"] = ", ".join(alerts)
    row["drift_detected"] = bool(alerts)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--current", help="CSV of new transactions (creditcard.csv columns; Class optional)")
    ap.add_argument("--windows", type=int, default=4, help="time windows to split the test period into")
    ap.add_argument("--ref-sample", type=int, default=50_000, help="reference rows sampled from training period")
    ap.add_argument("--simulate-shift", action="store_true", help="inject a drift into the last window (demo)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    out_dir = c.REPORTS_DIR / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = c.load_bundle()
    cols = [col for col in bundle["feature_cols"] if col not in EXCLUDE_FROM_DRIFT] + ["Amount"]

    raw = c.load_raw()
    split = int(len(raw) * (1 - c.config.TEST_FRACTION))
    if args.simulate_shift and not args.current:
        last_start = split + (len(raw) - split) * (args.windows - 1) // args.windows
        raw = simulate_shift(raw, last_start)
    scored = c.score(bundle, raw)            # score the whole stream so rolling features have history
    ref = scored.iloc[:split]
    ref = ref.sample(min(args.ref_sample, len(ref)), random_state=42).sort_values("Time")

    if args.current:
        cur = c.score(bundle, pd.read_csv(args.current).sort_values("Time", kind="mergesort").reset_index(drop=True))
        windows = [("current", cur)]
    else:
        test = scored.iloc[split:]
        windows = [(f"w{i + 1}", part) for i, part in enumerate(c.split_windows(test, args.windows))]

    rows = [analyse_window(name, ref, cur, cols, out_dir) for name, cur in windows]
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "drift_summary.csv", index=False)

    if not args.no_mlflow:
        mlflow.set_tracking_uri(c.TRACKING_URI)
        mlflow.set_experiment(c.MONITORING_EXPERIMENT)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        with mlflow.start_run(run_name=f"drift-{stamp}"):
            mlflow.set_tags({"monitor": "drift", "simulated_shift": str(args.simulate_shift),
                             "note": "Drift is a warning, not proof of degradation"})
            for step, r in enumerate(rows):
                mlflow.log_metrics({k: float(v) for k, v in r.items()
                                    if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)
                                    and np.isfinite(v)}, step=step)
            mlflow.log_artifacts(str(out_dir), "drift")

    show = ["window", "rows", "drifted_columns", "drift_share", "prediction_psi", "flag_rate_cur",
            "max_missing_share", "amount_mean_change", "amount_p95_change", "alerts"]
    print(summary[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nReports: {out_dir}")
    print("Note: drift alone does not mean performance degraded - confirm with performance_monitor once labels arrive.")
    (out_dir / "last_run.json").write_text(json.dumps({"windows": len(rows), "simulated_shift": args.simulate_shift}))


if __name__ == "__main__":
    main()
