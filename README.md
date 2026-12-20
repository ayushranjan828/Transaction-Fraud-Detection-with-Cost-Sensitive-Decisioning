# Transaction Fraud Detection with Cost-Sensitive Decisioning

Credit-card fraud detection that picks the **cheapest action** for each transaction instead of applying a fixed 0.5 cutoff. An XGBoost model estimates the fraud probability. A cost-sensitive decision engine then chooses **APPROVE**, **REVIEW** or **BLOCK** by comparing expected costs.

The project includes:

- A research notebook covering EDA, feature engineering, model comparison, the cost engine, calibration and SHAP.
- A FastAPI service with a no-build HTML/JS dashboard.
- Optional PostgreSQL persistence and AI-written (LLM) explanations.
- MLflow model tracking and Evidently drift/performance monitoring.
- Docker support.

---

## Table of contents

- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Web app (API + dashboard)](#web-app-api--dashboard)
- [API reference](#api-reference)
- [AI explanations (optional)](#ai-explanations-optional)
- [PostgreSQL persistence (optional)](#postgresql-persistence-optional)
- [Docker](#docker)
- [MLflow tracking and model monitoring](#mlflow-tracking-and-model-monitoring)
- [Testing](#testing)
- [Limitations](#limitations)

---

## Dataset

**Credit Card Fraud Detection** (ULB Machine Learning Group): <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>

| Property | Value |
|---|---|
| Transactions | 284,807 over two days (September 2013, European cardholders) |
| Frauds | 492 (≈ 0.17%), so the classes are highly imbalanced |
| Features | `Time`, `Amount`, and `V1`–`V28`, which are anonymised PCA components |
| Label | `Class` (1 = fraud, 0 = genuine) |

The dataset is **not** in this repository. Download `creditcard.csv` from Kaggle and place it here:

```
Dataset/creditcard.csv
```

The notebook needs this file. The API can score single transactions without it, but replay, random samples and the dashboard's offline pages require it.

---

## Approach

### 1. Preprocessing
- Fill missing values with the median and drop duplicate rows (after deduplication, 283,726 rows remain, including 473 frauds).
- `Amount` is log-transformed and then scaled with `RobustScaler`. The scaler is fitted on the training split only.
- `Time` becomes the hour of day, encoded cyclically (`Hour_sin`, `Hour_cos`), plus `Time_days`.

### 2. Feature engineering (46 features in total)
| Group | Features |
|---|---|
| Original | `V1`–`V28`, `Amount_scaled` |
| Time | `Hour_sin`, `Hour_cos`, `Time_days` |
| Amount behaviour | rolling mean/std over 10 min and 1 h, `Amount_ratio_1h`, `Amount_zscore_1h` |
| Velocity | `Txn_count_1min`, `Txn_count_10min`, `Secs_since_prev` |
| Interactions | `V14_x_V17`, `V12_x_V14`, `V10_x_V17`, `TopV_sum`, `TopV_abs_mag` |

All rolling features look only at past transactions (`closed="left"`), so there is no look-ahead.

### 3. Chronological split
The model trains on the **earliest 80%** of transactions and is tested on the **latest 20%** (56,746 rows, 74 frauds). This mirrors deployment: train on the past, score the future.

### 4. Models
Logistic Regression, Random Forest and XGBoost were each trained with four imbalance strategies: none, class weights, SMOTE and random undersampling. They were compared on PR-AUC (average precision), ROC-AUC, precision, recall, Brier score and **business cost**. The deployed model is **XGBoost + SMOTE** (`models/xgb_fraud_pipeline.pkl`).

### 5. Cost-sensitive decision engine
For fraud probability `p` and transaction amount `A`:

| Action | Expected cost |
|---|---|
| APPROVE | `p × max(A, MIN_FN_COST)`, the expected fraud loss |
| BLOCK | `(1 − p) × FP_COST`, the cost of declining a genuine customer |
| REVIEW | `REVIEW_COST`, a flat analyst fee |

The engine takes the action with the lowest expected cost. The defaults are `FP_COST = 10`, `REVIEW_COST = 3` and `MIN_FN_COST = 1`. A separate **verdict** label (GENUINE / SUSPICIOUS / FRAUD) comes from probability bands and is independent of the action.

### 6. Explainability and calibration
- Global and per-transaction SHAP explanations (importance, beeswarm, dependence and local drivers).
- Calibration is checked with reliability curves, the Brier score and ECE.

---

## Results

These figures come from the chronological test set (latest 20% of transactions; 74 frauds) with the deployed XGBoost + SMOTE model.

| Strategy | Total cost | Fraud caught | Fraud missed | Reviewed | Blocked |
|---|---:|---:|---:|---:|---:|
| Fixed threshold 0.5 | 2,572.01 | – | – | – | – |
| Best global threshold (0.73) | 2,512.01 | – | – | – | – |
| Approve / Block (cost-based) | 3,782.01 | 57 | 17 | 0 | 195 |
| **Approve / Review / Block (cost-based)** | **2,290.91** | **59** | **15** | 371 | 63 |

- Approve / Review / Block has the **lowest total cost**: about 11% cheaper than a fixed 0.5 threshold.
- Only 6 genuine customers are blocked (false-block cost: 60).
- The model's ROC-AUC is 0.98, with PR-AUC ≈ 0.80.
- Full model comparison tables are in [Notebook.ipynb](Notebook.ipynb).

---

## Project structure

```
├── Backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app and routes
│   │   ├── services.py        # scoring, cost engine, SHAP, in-memory store
│   │   ├── batch_features.py  # rolling/velocity features for incoming transactions
│   │   ├── evaluation.py      # offline evaluation for dashboard pages
│   │   ├── llm.py             # Grok (xAI) plain-language explanations
│   │   ├── db.py              # PostgreSQL persistence (optional)
│   │   ├── config.py          # settings (all overridable by env vars)
│   │   ├── schemas.py         # Pydantic request/response models
│   │   └── data/samples.json  # sample transactions
│   ├── tests/                 # pytest suite
│   ├── requirements.txt
│   └── requirements-docker.txt  # pinned versions for the Docker image
├── Frontend/                  # dashboard: index.html, app.js, pages.js, charts.js, ai.js, styles.css
├── monitoring/                # MLflow training/registry, drift & performance monitors, MLflow migration
├── models/                    # xgb_fraud_pipeline.pkl (model + scaler + feature list), xgb_fraud_model.json
├── Dataset/                   # put creditcard.csv here (git-ignored)
├── Notebook.ipynb             # full research workflow
├── Fraud_Detection_Project_B.pdf  # project brief
├── Dockerfile
├── docker-compose.yml
└── requirements.txt           # full environment (notebook + app + monitoring)
```

---

## Quick start

Requires **Python 3.11+**. The Docker image uses Python 3.14.

```bash
git clone <repo-url>
cd Transaction-Fraud-Detection-with-Cost-Sensitive-Decisioning

python -m venv myenv
# Windows: myenv\Scripts\activate    macOS/Linux: source myenv/bin/activate
pip install -r requirements.txt      # notebook + app + monitoring

# Download creditcard.csv from Kaggle into Dataset/
```

- **Notebook:** open `Notebook.ipynb` and run all cells.
- **Web app:** see [Web app](#web-app-api--dashboard).
- **Docker:** see [Docker](#docker).

---

## Configuration

Every setting can be overridden with an environment variable or with a `.env` file in the repo root. A real environment variable takes precedence over `.env`. The full list is in [Backend/app/config.py](Backend/app/config.py).

| Variable | Default | Purpose |
|---|---|---|
| `FP_COST` | `10` | Cost of blocking a genuine transaction |
| `REVIEW_COST` | `3` | Cost of one manual review |
| `MIN_FN_COST` | `1` | Minimum loss counted for a missed fraud |
| `USE_REVIEW` | `true` | Enable the REVIEW action |
| `FRAUD_PROB` / `SUSPICIOUS_PROB` | `0.5` / `0.1` | Verdict bands |
| `DATASET_PATH` | `Dataset/creditcard.csv` | Labelled data for replay and offline pages |
| `MODEL_PATH` | `models/xgb_fraud_pipeline.pkl` | Model bundle |
| `WARM_UP_EVALUATION` | `true` | Compute the offline dashboard pages at startup |
| `DATABASE_URL` | *(empty)* | PostgreSQL URL. If empty, transactions are kept in memory only |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow store (or `<db>_mlflow` on the Postgres server) |
| `GROK` / `GROK_API_KEY` | *(empty)* | xAI key for AI explanations. If empty, the AI buttons explain how to enable them |
| `GROK_MODEL` | `grok-4-fast-non-reasoning` | LLM model |
| `CORS_ORIGINS` | `*` | Allowed origins |

Example `.env` (never commit it; it is already in `.gitignore`):

```env
DATABASE_URL=postgresql+psycopg2://user:password@127.0.0.1:5432/Fraud_Detection
GROK=xai-...
```

---

## Web app (API + dashboard)

```bash
cd Backend
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open <http://localhost:8000>. Interactive API docs are at <http://localhost:8000/docs>.

The dashboard is plain HTML/CSS/JS (`Frontend/`), served by FastAPI. It has no build step.

| Page | What it shows | API |
|---|---|---|
| Overview | KPIs (transactions analyzed, fraud detected, expected cost savings, latency), class mix, fraud by hour and by amount | `/overview` |
| Transaction Analyzer | Scores one transaction: verdict, action (APPROVE / REVIEW / BLOCK), expected cost per action, SHAP drivers. The **Scored transactions** sub-tab lets you filter, sort and export to CSV | `/predict`, `/transactions` |
| Model Performance | PR and ROC curves, confusion matrix with a threshold slider, policy vs truth, calibration, score distribution | `/performance?threshold=` |
| Cost Analysis | Total cost across thresholds for editable FP / review / min-FN costs, strategy comparison, cost by amount band, policy map | `/cost-analysis` |
| Explainability | Global SHAP importance, beeswarm, dependence plot, local explanation for any transaction | `/explainability`, `/explainability/dependence` |
| Model Monitoring | **Drift reports**: per-window Wasserstein/PSI drift, labelled performance and status, with an optional simulated shift. **Live traffic**: replay stream KPIs and live drift. **Model versions**: the deployed file and the MLflow registry | `/monitoring`, `/monitoring/versions`, `/monitoring/reports` |

Notes:
- At startup, the offline pages score the full dataset in the background (`/evaluation/status`). Until that finishes, those endpoints return **503**.
- To link to a scored transaction, use `/?txn=<id>`.

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Score one transaction: probability, verdict, action, expected costs |
| `POST` | `/predict/batch` | Score a list of transactions |
| `GET` | `/explain/{transaction_id}` | SHAP drivers for a scored transaction |
| `GET` | `/transactions` | Recently scored transactions |
| `GET` | `/analytics` | Aggregates over scored transactions |
| `POST` | `/simulate` | Replay real test-period transactions |
| `GET` | `/samples`, `/samples/random` | Sample transactions (fraud / genuine) |
| `POST` | `/reset` | Clear scored transactions |
| `GET` | `/health`, `/metrics`, `/model-info` | Ops endpoints |
| `GET` | `/overview`, `/performance`, `/cost-analysis`, `/explainability`, `/monitoring` | Dashboard data |
| `GET` | `/ai/status` | Whether AI explanations are enabled |
| `POST` | `/ai/explain/{transaction_id}`, `/ai/insight` | LLM explanation of a transaction or dashboard page |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 10000, "Amount": 2500, "V1": -1.2, "V2": 0.8}'
```

Only `Time` and `Amount` are required; omitted `V` features are treated as 0, and `transaction_id` is generated if not given. Full sample transactions are in [Backend/app/data/samples.json](Backend/app/data/samples.json).

---

## AI explanations (optional)

When `GROK` (an xAI API key) is set, the dashboard shows **Explain with AI** buttons. Grok turns numbers the app has already computed (probability, SHAP contributions, expected costs, page metrics) into short, plain-language notes for an analyst. It is instructed to use only the figures it is given; the model and the cost engine still make every decision. Without a key, these features are hidden.

---

## PostgreSQL persistence (optional)

When `DATABASE_URL` is set:
- Every scored transaction is written to the `scored_transactions` table. Common filter fields are stored as columns, and the full record is stored as JSONB.
- The database is created if it does not exist.
- The latest rows are cached in memory and reloaded at startup.

When `DATABASE_URL` is empty, scored transactions live in process memory only.

To move an existing SQLite MLflow store into Postgres:

```bash
python -m monitoring.migrate_mlflow [--source mlflow.db]
```

---

## Docker

```bash
docker compose up --build        # http://localhost:8000
```

Compose starts:
- **api**: the app, built with MLflow.
- **db**: PostgreSQL 17, holding scored transactions plus a separate `<db>_mlflow` database for MLflow tracking.

Reports, MLflow artifacts and Postgres data are kept in named volumes. Put `GROK` in `.env` to enable AI explanations.

Without Compose:

```bash
docker build -t fraud-detection .                                   # add --build-arg INSTALL_MLFLOW=true for MLflow
docker run -p 8000:8000 --env-file .env fraud-detection
```

- The image contains the API, the dashboard and `models/`. The dataset is optional: `Dataset/creditcard.csv` is baked in when it exists in the build context; otherwise pass `--build-arg DATASET_URL=<direct link to creditcard.csv>`; with neither, scoring works but replay and the offline dashboard pages report "Dataset not found".
- The server listens on `$PORT` (default **8000**). Locally, map host port 8000, because a dashboard opened from a static server calls `localhost:8000`.
- Run **one worker**. The in-memory cache and metrics are per process.
- Dependencies are pinned in `Backend/requirements-docker.txt` to the versions that pickled the model.

### Deploying on Render

Render builds the `Dockerfile` from the Git repo, so anything gitignored (`.env`, `Dataset/creditcard.csv`) is **not** available there. In the web service's **Environment** tab set:

| Variable | Value |
|---|---|
| `GROK` | your xAI API key. **Required for the AI buttons**; without it they show how to enable AI |
| `DATABASE_URL` | the Render Postgres *Internal Database URL* (`postgres://` URLs are converted automatically) |
| `DATASET_URL` | optional: a direct download link to `creditcard.csv` (Render passes env vars to the Docker build) |
| `GROK_MODEL` | optional: override the model if xAI retires the default |

Then **Manual Deploy → Deploy latest commit** (a rebuild is needed for `DATASET_URL`; a restart is enough for `GROK`). Check the logs for `AI explanations enabled` and visit `/ai/status`. Render sets `PORT`; the container uses it automatically. On small instances (512 MB), the offline evaluation of the full dataset may run out of memory: set `WARM_UP_EVALUATION=false` or use a larger instance.

To run the monitoring scripts inside the container:

```bash
docker compose exec -w /app/data api python -m monitoring.train_mlflow --log-existing --promote
docker compose exec -w /app/data api python -m monitoring.drift_monitor
docker compose exec -w /app/data api python -m monitoring.performance_monitor
```

---

## MLflow tracking and model monitoring

Run these from the repo root. MLflow uses `sqlite:///mlflow.db` by default; override it with `MLFLOW_TRACKING_URI`.

```bash
python -m monitoring.train_mlflow --log-existing --promote   # version the current model as "champion"
python -m monitoring.train_mlflow --strategy class_weights   # retrain, log, register as "challenger"
python -m monitoring.drift_monitor [--simulate-shift]        # Evidently drift: features, predictions, missing values, amounts
python -m monitoring.performance_monitor [--as-of-hours 2]   # actual precision / recall / cost once delayed labels arrive
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

| Script | Tracks |
|---|---|
| `train_mlflow.py` | Parameters, PR-AUC, precision, recall, policy precision/recall, calibration (Brier, ECE, reliability plot), expected and realized cost, and registered model versions (`champion` / `challenger` aliases) |
| `drift_monitor.py` | Feature drift, prediction drift (fraud probability, decision mix), missing values and changes in transaction amounts. Writes HTML reports to `monitoring/reports/drift/` |
| `performance_monitor.py` | Per-window actual precision, recall, PR-AUC, calibration and realized cost on the labels that have arrived, compared with the champion's baseline |
| `migrate_mlflow.py` | Copies a SQLite MLflow store into Postgres |

**Retraining policy:** drift alone is only a warning (status `drift only`, meaning watch). A retrain is recommended only when labelled performance also degrades (`drift + degradation`).

Evidently 0.7 requires `pandas<3`. With pandas 3, the drift monitor falls back to built-in Wasserstein/PSI statistics.

---

## Testing

```bash
cd Backend
pytest
```

The tests cover scoring, the dashboard endpoints and the AI endpoints. The LLM is mocked, so no API key is needed.

---

## Limitations

- `V1`–`V28` are anonymised PCA components, so SHAP explains how they moved the risk but not what they mean in the real world.
- The rolling and velocity features are computed across **all cards**, because the dataset has no card ID.
- Costs are assumptions. Set `FP_COST`, `REVIEW_COST` and `MIN_FN_COST` to match real business figures.
- The dataset covers only two days, so seasonality and long-term drift cannot be evaluated.
- Labels arrive late in production. The performance monitor simulates that delay.
