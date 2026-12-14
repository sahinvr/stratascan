#!/usr/bin/env bash
set -euo pipefail

# Single-container launcher for free demo hosts (Hugging Face Spaces / Render).
# Starts FastAPI on 127.0.0.1:8000, waits for /health readiness (including model_loaded=true)
# using Python stdlib, then runs Streamlit on 0.0.0.0:${PORT:-7860} under a clean supervisor.

export STRATASCAN_API_URL="${STRATASCAN_API_URL:-http://127.0.0.1:8000}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
UI_PORT="${PORT:-7860}"

uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000 --log-level info &
API_PID=$!
UI_PID=""

cleanup() {
  for pid in "${UI_PID}" "${API_PID}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

echo "Waiting for StrataScan FastAPI on http://127.0.0.1:8000/health ..."
API_PID="${API_PID}" python - <<'PY'
import json
import os
import sys
import time
import urllib.request

url = "http://127.0.0.1:8000/health"
api_pid = int(os.environ["API_PID"])
for attempt in range(45):
    try:
        os.kill(api_pid, 0)
    except OSError:
        print("ERROR: StrataScan API process exited prematurely during startup.", file=sys.stderr)
        sys.exit(1)
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("model_loaded") is True:
                    print(f"StrataScan API + model ready after {attempt + 1} check(s).")
                    sys.exit(0)
    except Exception:
        pass
    time.sleep(1.0)
print("ERROR: StrataScan API or LightGBM model did not become ready within 45 seconds.", file=sys.stderr)
sys.exit(1)
PY

streamlit run src/stratascan/ui/app.py \
  --server.address=0.0.0.0 \
  --server.port="${UI_PORT}" \
  --server.headless=true \
  --browser.gatherUsageStats=false &
UI_PID=$!

# Monitor both processes; if either exits, terminate the other cleanly
while kill -0 "${API_PID}" 2>/dev/null && kill -0 "${UI_PID}" 2>/dev/null; do
  sleep 2
done

echo "ERROR: A StrataScan process exited unexpectedly; shutting down." >&2
exit 1
