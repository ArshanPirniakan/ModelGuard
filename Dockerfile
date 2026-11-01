FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is required by XGBoost / scikit-learn wheels on slim images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY modelguard.py schema.sql ./

RUN useradd --create-home --uid 1000 modelguard \
    && mkdir -p /app/storage/data /app/storage/models \
    && chown -R modelguard:modelguard /app
USER modelguard

ENV DATA_DIR=/app/storage/data \
    MODEL_DIR=/app/storage/models

EXPOSE 8000 8501

# Default: API. docker-compose overrides the command for the dashboard service.
CMD ["uvicorn", "modelguard:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
