# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# libgomp1 is required by LightGBM's OpenMP runtime on Linux containers
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for secure container runtime
RUN useradd --create-home --shell /bin/bash stratascan

# Copy package metadata and project assets
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY models/ ./models/
COPY data/sample/ ./data/sample/
COPY .streamlit/ ./.streamlit/
COPY scripts/ ./scripts/

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[ml,api,viz,ui]" \
    && chmod +x /app/scripts/start_demo.sh \
    && chown -R stratascan:stratascan /app

USER stratascan

EXPOSE 8000 8501 7860

CMD ["uvicorn", "stratascan.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
