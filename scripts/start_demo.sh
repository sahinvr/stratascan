#!/usr/bin/env bash
set -euo pipefail

# Single-container launcher for free demo hosts (Hugging Face Spaces / Render).
# Starts FastAPI on 127.0.0.1:8000, waits for /health readiness using Python stdlib,
# then serves Streamlit on 0.0.0.0:${PORT:-7860}.

export STRATASCAN_API_URL="${STRATASCAN_API_URL:-http://127.0.0.1:8000}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
UI_PORT="${PORT:-7860}"

uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000 --log-level info &
API_PID=$!

cleanup() {
  if kill -0 "${API_PID}" 2>/dev/null; then
    kill "${API_PID}" 2>/dev/null || true
    wait "${API_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Waiting for StrataScan FastAPI on http://127.0.0.1:8000/health ..."
python - <<'PY'
import sys
import time
import urllib.request

url = "http://127.0.0.1:8000/health"
for attempt in range(45):
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            if resp.status == 200:
                print(f"StrataScan API ready after {attempt + 1} check(s).")
                sys.exit(0)
    except Exception:
        time.sleep(1.0)
print("ERROR: StrataScan API did not become healthy within 45 seconds.", file=sys.stderr)
sys.exit(1)
PY

exec streamlit run src/stratascan/ui/app.py \
  --server.address=0.0.0.0 \
  --server.port="${UI_PORT}" \
  --server.headless=true \
  --browser.gatherUsageStats=false
