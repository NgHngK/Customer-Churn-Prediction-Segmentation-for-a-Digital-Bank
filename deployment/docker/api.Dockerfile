# API image. Build from the project root:
#   docker build -f deployment/docker/api.Dockerfile -t churn-api .
# Only the files the API needs are copied: deployment code, models/inference.py,
# the two selected checkpoints, the final feature table and the Customer
# Intelligence rules (customer_intelligence).
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user

COPY deployment/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /app
COPY --chown=user models/inference.py models/inference.py
COPY --chown=user models/classification/best_model.joblib models/classification/best_model.joblib
COPY --chown=user models/clustering/best_model.joblib models/clustering/best_model.joblib
COPY --chown=user data/final/final_features.csv data/final/final_features.csv
COPY --chown=user customer_intelligence/*.py customer_intelligence/
COPY --chown=user customer_intelligence/rules customer_intelligence/rules
COPY --chown=user deployment/core deployment/core
COPY --chown=user deployment/api deployment/api
COPY --chown=user deployment/monitoring deployment/monitoring

USER user
WORKDIR /app/deployment
ENV PROJECT_ROOT=/app \
    RUNTIME_DIR=/tmp/churn-runtime \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# Build the monitoring reports once, so the service starts with them ready
RUN python -m monitoring.run_monitoring

EXPOSE 8000
# Hosting platforms such as Render pass the port in $PORT
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT}
