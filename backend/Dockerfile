FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first to leverage layer cache
COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
RUN pip install -U pip && pip install -e ".[dev]"

COPY scripts /app/scripts
COPY tests /app/tests

# data dirs created at container start if missing
RUN mkdir -p /app/data/datasets /app/data/models /app/data/uploads

EXPOSE 8000

# Default command runs the API. docker-compose overrides this for the inference service.
CMD ["python", "scripts/run_api.py"]
