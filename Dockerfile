# Fraud detection API + dashboard (FastAPI serves Frontend/ as static files).
#
#   docker build -t fraud-detection .
#   docker run -p 8000:8000 --env-file .env fraud-detection
#
# Labelled dataset (needed for replay and the offline dashboard pages), first match wins:
#   1. Dataset/creditcard.csv in the build context (local builds) is baked into the image
#   2. --build-arg DATASET_URL=https://.../creditcard.csv downloads it at build time
#      (Render passes service environment variables as build args, so set DATASET_URL there)
#   3. neither: the API still scores transactions; dataset pages report "Dataset not found"
#
# Build with MLflow (model registry page + monitoring CLIs):
#   docker build --build-arg INSTALL_MLFLOW=true -t fraud-detection .

FROM python:3.14-slim

ARG INSTALL_MLFLOW=false
ARG DATASET_URL=""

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

# Dataset: the [v] wildcard makes the CSV optional (Dataset/ is gitignored, so git-based builds such as
# Render do not have it); requirements-docker.txt is listed only so the COPY always has one source.
COPY Backend/requirements-docker.txt Dataset/creditcard.cs[v] /tmp/dataset/
RUN mkdir -p /app/Dataset \
 && if [ -f /tmp/dataset/creditcard.csv ]; then \
      mv /tmp/dataset/creditcard.csv /app/Dataset/creditcard.csv; \
    elif [ -n "$DATASET_URL" ]; then \
      echo "Downloading dataset from DATASET_URL" \
      && python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
           "$DATASET_URL" /app/Dataset/creditcard.csv \
      && head -c 200 /app/Dataset/creditcard.csv | grep -q '"Time"' \
      || { echo "DATASET_URL did not return creditcard.csv" >&2; exit 1; }; \
    else \
      echo "No dataset: replay and offline dashboard pages will be unavailable"; \
    fi \
 && rm -rf /tmp/dataset

# Layout mirrors the repo: config.py resolves models/, Frontend/ and Dataset/ from /app
COPY Backend/app ./Backend/app
COPY Frontend ./Frontend
COPY models ./models
COPY monitoring ./monitoring

# Non-root user; writable dirs for monitoring reports and the MLflow DB
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/monitoring/reports /app/data \
 && chown -R appuser:appuser /app/monitoring/reports /app/data

USER appuser
WORKDIR /app/Backend

# PYTHONPATH lets `python -m monitoring.<script>` run from /app/data, where MLflow writes ./mlruns.
# PORT: Render (and most PaaS) inject it; 8000 locally.
ENV DATASET_PATH=/app/Dataset/creditcard.csv \
    MLFLOW_TRACKING_URI=sqlite:////app/data/mlflow.db \
    PYTHONPATH=/app \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4).status == 200 else 1)"

# Single worker: rolling-feature history and metrics are kept in process memory
# (scored transactions are also persisted to Postgres when DATABASE_URL is set).
# Shell form so ${PORT} is expanded; exec keeps uvicorn as PID 1 for clean shutdowns.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
