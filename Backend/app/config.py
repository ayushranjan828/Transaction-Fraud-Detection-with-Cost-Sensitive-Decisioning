"""Runtime settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]          # repo root
load_dotenv(ROOT_DIR / ".env", override=False)          # real environment variables win over .env
APP_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "models" / "xgb_fraud_pipeline.pkl"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0")
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", ROOT_DIR / "Frontend"))
SAMPLES_PATH = APP_DIR / "data" / "samples.json"
# Optional: labelled dataset used to replay real test-period transactions (latest 20% by Time, as in the notebook)
DATASET_PATH = Path(os.getenv("DATASET_PATH", ROOT_DIR / "Dataset" / "creditcard.csv"))
TEST_FRACTION = float(os.getenv("TEST_FRACTION", 0.2))

# Verdict bands on the fraud probability (the model's own label, independent of the action taken)
FRAUD_PROB = float(os.getenv("FRAUD_PROB", 0.5))            # >= this -> FRAUD
SUSPICIOUS_PROB = float(os.getenv("SUSPICIOUS_PROB", 0.1))  # >= this -> SUSPICIOUS, else GENUINE

# Cost matrix - same assumptions as the notebook's decision engine
FP_COST = float(os.getenv("FP_COST", 10.0))             # blocking a genuine customer
REVIEW_COST = float(os.getenv("REVIEW_COST", 3.0))      # one manual review
MIN_FN_COST = float(os.getenv("MIN_FN_COST", 1.0))      # floor so $0 frauds still matter
USE_REVIEW = os.getenv("USE_REVIEW", "true").lower() == "true"

# Fallback for rolling-mean features when there is no recent history (notebook: median Amount)
DEFAULT_AMOUNT_MEDIAN = float(os.getenv("DEFAULT_AMOUNT_MEDIAN", 22.0))

MAX_STORED_TRANSACTIONS = int(os.getenv("MAX_STORED_TRANSACTIONS", 10_000))   # kept in memory (all rows stay in Postgres)

def _normalize_database_url(url: str) -> str:
    """Use the psycopg2 driver installed by the Docker image for Render-style URLs."""
    if url.startswith("postgres://"):
        return f"postgresql+psycopg2://{url[len('postgres://'):]}"
    if url.startswith("postgresql://"):
        return f"postgresql+psycopg2://{url[len('postgresql://'):]}"
    return url


# PostgreSQL for scored transactions, e.g. postgresql+psycopg2://user:pass@host:5432/db.
# Empty -> transactions are kept in process memory only.
DATABASE_URL = _normalize_database_url(os.getenv("DATABASE_URL", "").strip())

# Offline evaluation on the labelled test split (dashboard pages: performance, costs, SHAP, monitoring)
WARM_UP_EVALUATION = os.getenv("WARM_UP_EVALUATION", "true").lower() == "true"   # compute in background at startup
SHAP_SAMPLE_GENUINE = int(os.getenv("SHAP_SAMPLE_GENUINE", 3000))   # genuine rows added to every test fraud
DRIFT_REFERENCE_ROWS = int(os.getenv("DRIFT_REFERENCE_ROWS", 50_000))
REPORTS_DIR = Path(os.getenv("MONITORING_REPORTS_DIR", ROOT_DIR / "monitoring" / "reports"))


def _default_tracking_uri() -> str:
    """MLflow gets its own database on the app's Postgres server (<db>_mlflow); SQLite without DATABASE_URL."""
    if DATABASE_URL:
        from sqlalchemy.engine import make_url
        url = make_url(DATABASE_URL)
        return url.set(database=f"{url.database}_mlflow").render_as_string(hide_password=False)
    return f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"


MLFLOW_TRACKING_URI = _normalize_database_url(os.getenv("MLFLOW_TRACKING_URI", "").strip()) or _default_tracking_uri()
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "fraud-xgb")

# Grok (xAI) for plain-language explanations. Empty key -> AI features are off (the UI says how to enable them).
GROK_API_KEY = (os.getenv("GROK") or os.getenv("GROK_API_KEY") or "").strip()
GROK_MODEL = os.getenv("GROK_MODEL", "grok-4-fast-non-reasoning")
GROK_BASE_URL = os.getenv("GROK_BASE_URL", "https://api.x.ai/v1").rstrip("/")
GROK_TIMEOUT = float(os.getenv("GROK_TIMEOUT", 60))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
