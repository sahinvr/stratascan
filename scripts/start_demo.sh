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
STOP_REQUESTED=0

terminate_pid() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM "${pid}" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if ! kill -0 "${pid}" 2>/dev/null; then
        wait "${pid}" 2>/dev/null || true
        return 0
      fi
      sleep 0.5
    done
    kill -KILL "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}

cleanup() {
  terminate_pid "${UI_PID}"
  terminate_pid "${API_PID}"
}

on_signal() {
  STOP_REQUESTED=1
  cleanup
  exit 0
}

trap on_signal INT TERM
trap cleanup EXIT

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

# Reap whichever child exits first (requires Bash >= 4.3, provided in container base image)
wait -n "${API_PID}" "${UI_PID}"
EXIT_CODE=$?
if [[ "${STOP_REQUESTED}" -eq 1 ]]; then
  exit 0
fi

echo "ERROR: A StrataScan process exited unexpectedly (code=${EXIT_CODE}); shutting down." >&2
exit 1
