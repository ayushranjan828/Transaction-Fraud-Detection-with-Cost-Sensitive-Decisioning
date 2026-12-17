"""Train (or log the existing) fraud model with MLflow tracking and Model Registry versioning.

Tracks: model parameters, PR-AUC, recall, precision, calibration (Brier, ECE, reliability plot),
expected and realized financial cost, and a registered model version with aliases.

Examples (from the repo root):
    python -m monitoring.train_mlflow --log-existing             # version the current models/ bundle
    python -m monitoring.train_mlflow --strategy class_weights   # retrain + log + register
    python -m monitoring.train_mlflow --strategy smote --promote # make this version the champion
    mlflow ui --backend-store-uri "<MLFLOW_TRACKING_URI>"       # Postgres: <DATABASE_URL db>_mlflow
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import matplotlib
import mlflow
import numpy as np
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from . import common as c

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRATEGIES = ["none", "class_weights", "undersample", "smote"]


def prepare_data():
    raw = c.load_raw()
    train_df, test_df = c.chronological_split(c.build_features(raw))
    scaler = RobustScaler().fit(train_df[["Amount_log"]])          # train split only (no leakage)
    return c.scale_amount(train_df, scaler), c.scale_amount(test_df, scaler), scaler


def train(X, y, strategy: str, params: dict) -> XGBClassifier:
    spw = 1.0
    if strategy == "class_weights":
        spw = float((y == 0).sum() / (y == 1).sum())
    elif strategy == "undersample":
        from imblearn.under_sampling import RandomUnderSampler
        X, y = RandomUnderSampler(random_state=42).fit_resample(X, y)
    elif strategy == "smote":
        from imblearn.over_sampling import SMOTE
        X, y = SMOTE(random_state=42).fit_resample(X, y)
    model = XGBClassifier(**params, scale_pos_weight=spw, objective="binary:logistic",
                          eval_metric="aucpr", random_state=42, n_jobs=-1)
    return model.fit(X, y)


def plots(y, p, out: Path) -> list[Path]:
    files = []
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", label="Model")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraud rate", title="Calibration (quantile bins)")
    ax.legend()
    files.append(out / "calibration_curve.png")
    fig.savefig(files[-1], dpi=120, bbox_inches="tight")
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rec, prec)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    files.append(out / "pr_curve.png")
    fig.savefig(files[-1], dpi=120, bbox_inches="tight")
    plt.close(fig)
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", choices=STRATEGIES, default="smote",
                    help="imbalance handling (the saved bundle was trained with SMOTE)")
    ap.add_argument("--log-existing", action="store_true", help="log models/xgb_fraud_pipeline.pkl, no retraining")
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--colsample-bytree", type=float, default=0.8)
    ap.add_argument("--threshold", type=float, default=0.5, help="label threshold for precision/recall")
    ap.add_argument("--promote", action="store_true", help="set the 'champion' alias on this version")
    ap.add_argument("--save-bundle", action="store_true", help="overwrite models/xgb_fraud_pipeline.pkl (API model)")
    args = ap.parse_args()

    mlflow.set_tracking_uri(c.TRACKING_URI)
    mlflow.set_experiment(c.EXPERIMENT)

    train_df, test_df, scaler = prepare_data()
    if args.log_existing:
        bundle = c.load_bundle()
        feature_cols, model = bundle["feature_cols"], bundle["model"]
        test_df = c.scale_amount(test_df, bundle["amount_scaler"])
        run_name, strategy = "existing-bundle", "existing"
    else:
        feature_cols = list(c.load_bundle()["feature_cols"])
        params = {"n_estimators": args.n_estimators, "learning_rate": args.learning_rate,
                  "max_depth": args.max_depth, "subsample": args.subsample,
                  "colsample_bytree": args.colsample_bytree}
        model = train(train_df[feature_cols], train_df["Class"], args.strategy, params)
        bundle = {"model": model, "amount_scaler": scaler, "feature_cols": feature_cols, "threshold": args.threshold}
        run_name, strategy = f"xgb-{args.strategy}", args.strategy

    X_test, y_test = test_df[feature_cols], test_df["Class"].to_numpy()
    p = model.predict_proba(X_test)[:, 1]
    metrics = c.evaluate(y_test, p, test_df["Amount"].to_numpy(), threshold=args.threshold)

    with mlflow.start_run(run_name=run_name) as run:
        xgb_params = {k: v for k, v in model.get_params().items()
                      if v is not None and not (isinstance(v, float) and np.isnan(v))}
        mlflow.log_params({**xgb_params, "imbalance_strategy": strategy, "threshold": args.threshold,
                           "n_features": len(feature_cols), "train_rows": len(train_df),
                           "test_rows": len(test_df), **{f"cost_{k}": v for k, v in c.cost_params().items()}})
        mlflow.log_metrics({k: v for k, v in metrics.items() if np.isfinite(v)})
        mlflow.set_tags({"phase": "9", "split": "chronological 80/20", "dataset": c.config.DATASET_PATH.name})
        mlflow.log_input(mlflow.data.from_pandas(test_df[feature_cols + ["Class"]].head(5000),
                                                 targets="Class", name="test_split_sample"), context="evaluation")

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for f in plots(y_test, p, tmp):
                mlflow.log_artifact(str(f), "evaluation")
            (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2))
            mlflow.log_artifact(str(tmp / "metrics.json"), "evaluation")
            joblib.dump(bundle, tmp / "xgb_fraud_pipeline.pkl")      # what the API loads
            mlflow.log_artifact(str(tmp / "xgb_fraud_pipeline.pkl"), "api_bundle")

        info = mlflow.xgboost.log_model(
            model, name="model", registered_model_name=c.MODEL_NAME,
            signature=infer_signature(X_test.head(100), p[:100]), input_example=X_test.head(5),
        )

    client = MlflowClient()
    version = str(info.registered_model_version)
    for k in ["pr_auc", "precision", "recall", "policy_precision", "policy_recall", "brier_score", "ece", "realized_cost_per_txn"]:
        client.set_model_version_tag(c.MODEL_NAME, version, f"baseline_{k}", f"{metrics[k]:.6f}")
    client.set_model_version_tag(c.MODEL_NAME, version, "imbalance_strategy", strategy)
    client.set_registered_model_alias(c.MODEL_NAME, "challenger", version)
    if args.promote:
        client.set_registered_model_alias(c.MODEL_NAME, "champion", version)
    if args.save_bundle:
        joblib.dump(bundle, c.config.MODEL_PATH)

    print(f"Run {run.info.run_id} -> {c.MODEL_NAME} v{version}"
          f"{' (champion)' if args.promote else ' (challenger)'}")
    for k in ["pr_auc", "precision", "recall", "policy_precision", "policy_recall", "brier_score", "ece",
              "expected_cost", "realized_cost", "savings_vs_approve_all"]:
        print(f"  {k:24s} {metrics[k]:,.4f}")


if __name__ == "__main__":
    main()
