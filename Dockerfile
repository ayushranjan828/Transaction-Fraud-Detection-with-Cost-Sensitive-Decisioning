# Fraud detection API + dashboard (FastAPI serves Frontend/ as static files).
#
#   docker build -t fraud-detection .
#   docker run -p 8000:8000 -v "$PWD/Dataset:/app/Dataset:ro" fraud-detection
#
# Build with MLflow (model registry page + monitoring CLIs):
#   docker build --build-arg INSTALL_MLFLOW=true -t fraud-detection .

FROM python:3.14-slim

ARG INSTALL_MLFLOW=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1: OpenMP runtime needed by xgboost
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY Backend/requirements-docker.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
 && if [ "$INSTALL_MLFLOW" = "true" ]; then pip install mlflow==3.18.1 imbalanced-learn==0.14.2; fi

# Layout mirrors the repo: config.py resolves models/, Frontend/ and Dataset/ from /app
COPY Backend/app ./Backend/app
COPY Frontend ./Frontend
COPY models ./models
COPY monitoring ./monitoring
COPY Dataset/creditcard.csv ./Dataset/creditcard.csv

# Non-root user; writable dirs for monitoring reports, MLflow DB and the mounted dataset
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/Dataset /app/monitoring/reports /app/data \
 && chown -R appuser:appuser /app/monitoring/reports /app/data

USER appuser
WORKDIR /app/Backend

# The dashboard calls the API on port 8000, so keep the container and host port at 8000.
# PYTHONPATH lets `python -m monitoring.<script>` run from /app/data, where MLflow writes ./mlruns.
ENV DATASET_PATH=/app/Dataset/creditcard.csv \
    MLFLOW_TRACKING_URI=sqlite:////app/data/mlflow.db \
    PYTHONPATH=/app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# Single worker: rolling-feature history and metrics are kept in process memory
# (scored transactions are also persisted to Postgres when DATABASE_URL is set).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
