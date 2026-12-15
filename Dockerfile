# syntax=docker/dockerfile:1

# ── Stage 1: Build pure StrataScan wheel cleanly (hatchling isolated here) ─────
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY models/ ./models/
COPY data/sample/ ./data/sample/

RUN pip install --no-cache-dir --upgrade pip hatchling \
    && pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .

# ── Stage 2a: Headless API virtualenv (no plotly, streamlit, pandas, hatchling) ─
FROM python:3.11-slim AS builder-api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
COPY --from=builder /wheels /wheels
RUN python -c 'import tomllib; d = tomllib.load(open("pyproject.toml", "rb")); deps = list(d["project"]["dependencies"]); opt = d["project"].get("optional-dependencies", {}); [deps.extend(opt.get(k, [])) for k in ("ml", "api")]; open("/tmp/req-api.txt", "w").write("\n".join(dict.fromkeys(deps)) + "\n")' \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/req-api.txt \
    && pip install --no-cache-dir --no-deps /wheels/*.whl \
    && rm -rf /tmp/req-api.txt /wheels

# ── Stage 2b: Streamlit UI virtualenv (no fastapi, lightgbm, fpdf2, hatchling) ──
FROM python:3.11-slim AS builder-ui

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
COPY --from=builder /wheels /wheels
RUN python -c 'import tomllib; d = tomllib.load(open("pyproject.toml", "rb")); deps = list(d["project"]["dependencies"]); opt = d["project"].get("optional-dependencies", {}); deps.extend(opt.get("ui", [])); open("/tmp/req-ui.txt", "w").write("\n".join(dict.fromkeys(deps)) + "\n")' \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/req-ui.txt \
    && pip install --no-cache-dir --no-deps /wheels/*.whl \
    && rm -rf /tmp/req-ui.txt /wheels

# ── Stage 2c: Full demo virtualenv (api + ui + viz) ────────────────────────────
FROM builder-api AS builder-demo

RUN python -c 'import tomllib; d = tomllib.load(open("pyproject.toml", "rb")); opt = d["project"].get("optional-dependencies", {}); deps = []; [deps.extend(opt.get(k, [])) for k in ("viz", "ui")]; open("/tmp/req-demo.txt", "w").write("\n".join(dict.fromkeys(deps)) + "\n")' \
    && pip install --no-cache-dir -r /tmp/req-demo.txt \
    && rm -f /tmp/req-demo.txt

# ── Shared minimal non-root runtime base with root-owned read-only /app ────────
FROM python:3.11-slim AS runtime-base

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

# Root owns /app (read-only for non-root runtime user)
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY models/ ./models/
COPY data/sample/ ./data/sample/
COPY .streamlit/ ./.streamlit/
COPY scripts/ ./scripts/
RUN chmod 755 /app/scripts/start_demo.sh

# ── Target: api ───────────────────────────────────────────────────────────────
FROM runtime-base AS api
COPY --from=builder-api /opt/venv /opt/venv
USER stratascan
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json, urllib.request; p = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()); assert p.get('model_loaded') is True"
CMD ["uvicorn", "stratascan.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ── Target: ui ────────────────────────────────────────────────────────────────
FROM runtime-base AS ui
COPY --from=builder-ui /opt/venv /opt/venv
USER stratascan
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; assert urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2).status == 200"
CMD ["streamlit", "run", "src/stratascan/ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

# ── Default target: demo (API + UI + VIZ) ─────────────────────────────────────
FROM runtime-base AS demo
COPY --from=builder-demo /opt/venv /opt/venv
USER stratascan
EXPOSE 8000 8501 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json, urllib.request; p = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()); assert p.get('model_loaded') is True"
CMD ["uvicorn", "stratascan.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
