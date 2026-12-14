# syntax=docker/dockerfile:1

# ── Stage 1: Dependency & Wheel Builder ───────────────────────────────────────
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install dependencies first for optimal Docker layer caching across source edits
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip hatchling \
    && python -c 'import tomllib; d = tomllib.load(open("pyproject.toml", "rb")); deps = list(d["project"]["dependencies"]); opt = d["project"].get("optional-dependencies", {}); [deps.extend(opt.get(k, [])) for k in ("ml", "api", "viz", "ui")]; open("/tmp/requirements.txt", "w").write("\n".join(dict.fromkeys(deps)) + "\n")' \
    && pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

COPY README.md LICENSE ./
COPY src/ ./src/
COPY models/ ./models/
COPY data/sample/ ./data/sample/

RUN pip install --no-cache-dir --no-build-isolation --no-deps .

# ── Stage 2: Minimal Non-Root Runtime ─────────────────────────────────────────
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# libgomp1 is required by LightGBM's OpenMP runtime on Linux containers
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash stratascan

COPY --from=builder /opt/venv /opt/venv
COPY --chown=stratascan:stratascan pyproject.toml README.md LICENSE ./
COPY --chown=stratascan:stratascan src/ ./src/
COPY --chown=stratascan:stratascan models/ ./models/
COPY --chown=stratascan:stratascan data/sample/ ./data/sample/
COPY --chown=stratascan:stratascan .streamlit/ ./.streamlit/
COPY --chown=stratascan:stratascan scripts/ ./scripts/

RUN chmod +x /app/scripts/start_demo.sh

USER stratascan

EXPOSE 8000 8501 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json, urllib.request; p = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()); assert p.get('model_loaded') is True"

CMD ["uvicorn", "stratascan.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
