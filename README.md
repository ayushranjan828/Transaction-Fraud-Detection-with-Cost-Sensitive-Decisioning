https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud


## Web app (API + dashboard)

```bash
cd Backend
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. API docs are at http://localhost:8000/docs.

The dashboard is plain HTML/CSS/JS (`Frontend/`), served by FastAPI. No build step.

| Page | What it shows | API |
|---|---|---|
| Overview | KPIs (transactions analyzed, fraud detected, expected cost savings, latency), class mix, fraud by hour and amount | `/overview` |
| Transaction Analyzer | Score one transaction: verdict, action (APPROVE / REVIEW / BLOCK), expected cost per action, SHAP drivers. **Scored transactions** sub-tab: filter, sort, export CSV | `/predict`, `/transactions` |
| Model Performance | PR and ROC curves, confusion matrix with a threshold slider, policy vs truth, calibration, score distribution (chronological test set) | `/performance?threshold=` |
| Cost Analysis | Total cost across thresholds for editable FP / review / min-FN costs, strategy comparison, cost by amount band, policy map | `/cost-analysis` |
| Explainability | Global SHAP importance, beeswarm, dependence plot, local explanation for any transaction | `/explainability`, `/explainability/dependence` |
| Model Monitoring | **Drift reports**: per-window Wasserstein/PSI drift, labelled performance, status (optionally a simulated shift). **Live traffic**: replay stream KPIs and live drift. **Model versions**: deployed file, MLflow registry | `/monitoring`, `/monitoring/versions`, `/monitoring/reports` |

The offline pages score the full dataset once at startup in the background (`/evaluation/status`; disable with `WARM_UP_EVALUATION=false`). Until it is ready those endpoints return 503. Replay, random samples and the offline pages need `Dataset/creditcard.csv`. Costs are set with the `FP_COST`, `REVIEW_COST` and `USE_REVIEW` environment variables, and verdict bands with `FRAUD_PROB` and `SUSPICIOUS_PROB` (see `Backend/app/config.py`). Link to a scored transaction with `/?txn=<id>`.

## Docker

```bash
docker compose up --build        # http://localhost:8000
```

Or without Compose:

```bash
docker build -t fraud-detection .                                   # add --build-arg INSTALL_MLFLOW=true for MLflow
docker run -p 8000:8000 -v "$PWD/Dataset:/app/Dataset:ro" fraud-detection
```

- The image contains the API, the dashboard and `models/`. `Dataset/creditcard.csv` is mounted at run time, not copied into the image. Without it, scoring still works, but replay, random samples and the offline pages don't.
- Map host port **8000**. The dashboard calls the API on `localhost:8000`.
- Run one worker. Scored transactions and metrics live in process memory.
- The Python dependencies are pinned in `Backend/requirements-docker.txt` to match the versions that pickled the model.
- Costs and thresholds are set with environment variables (`FP_COST`, `REVIEW_COST`, `USE_REVIEW`, …), the same as above.

Compose builds with MLflow and keeps reports and the MLflow database in named volumes. Run the monitoring scripts inside the container:

```bash
docker compose exec -w /app/data api python -m monitoring.train_mlflow --log-existing --promote
docker compose exec -w /app/data api python -m monitoring.drift_monitor
docker compose exec -w /app/data api python -m monitoring.performance_monitor
```

## MLflow tracking and model monitoring (Phase 9)

Run from the repo root. MLflow uses `sqlite:///mlflow.db` (override with `MLFLOW_TRACKING_URI`).

```bash
python -m monitoring.train_mlflow --log-existing --promote   # version the current model as "champion"
python -m monitoring.train_mlflow --strategy class_weights   # retrain, log, register as "challenger"
python -m monitoring.drift_monitor [--simulate-shift]        # Evidently drift: features, predictions, missing values, amounts
python -m monitoring.performance_monitor [--as-of-hours 2]   # actual precision / recall / cost once delayed labels arrive
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

| Script | Tracks |
|---|---|
| `train_mlflow.py` | Parameters, PR-AUC, precision, recall, policy precision/recall, calibration (Brier, ECE, reliability plot), expected and realized cost, registered model versions (`champion` / `challenger` aliases) |
| `drift_monitor.py` | Feature drift, prediction drift (fraud probability, decision mix), missing values, transaction-amount changes. HTML reports in `monitoring/reports/drift/` |
| `performance_monitor.py` | Per-window actual precision, recall, PR-AUC, calibration and realized cost on labels that have arrived, compared with the champion's baseline |

Drift is only a warning. A retrain is recommended only when labelled performance also degrades
(`drift + degradation`); `drift only` means watch. Evidently 0.7 needs `pandas<3`; with pandas 3 the
drift monitor falls back to built-in Wasserstein/PSI statistics.
