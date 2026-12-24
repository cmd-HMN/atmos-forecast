#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-hourly}"
SPACE_ID="${HF_SPACE_ID:-cmd-HMN/atmos}"
SPACE_URL="${HF_SPACE_URL:-https://cmd-hmn-atmos.hf.space}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-150}"
POLL_INTERVAL="${POLL_INTERVAL:-10}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[ERROR] HF_TOKEN is required to wake/access HuggingFace Space ${SPACE_ID}." >&2
  exit 1
fi

if [[ -z "${CRON_SECRET:-}" ]]; then
  echo "[ERROR] CRON_SECRET is required to authenticate /api/trigger/*." >&2
  exit 1
fi

if [[ "$MODE" != "hourly" && "$MODE" != "daily" && "$MODE" != "watchdog" ]]; then
  echo "[ERROR] Invalid mode '${MODE}'. Expected: hourly | daily | watchdog" >&2
  exit 1
fi

health_code() {
  curl -sS -o /dev/null -w "%{http_code}" \
    --max-time 15 \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    "${SPACE_URL}/api/health" || echo "000"
}

wake_space_if_needed() {
  local code
  code="$(health_code)"
  echo "[INFO] Initial /api/health HTTP status: ${code}"
  if [[ "$code" == "200" ]]; then
    echo "[OK] Space is already awake."
    return 0
  fi

  echo "[WARN] Space unavailable (HTTP ${code}). Triggering HF Hub restart for ${SPACE_ID}..."
  local restart_code
  restart_code="$(curl -sS -o /tmp/hf_restart.json -w "%{http_code}" \
    --max-time 20 \
    -X POST \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    "https://huggingface.co/api/spaces/${SPACE_ID}/restart" || echo "000")"
  echo "[INFO] HF restart API returned HTTP ${restart_code}"
  if [[ "$restart_code" != "200" && "$restart_code" != "202" ]]; then
    cat /tmp/hf_restart.json 2>/dev/null || true
    echo ""
  fi

  local elapsed=0
  while (( elapsed < MAX_WAIT_SECONDS )); do
    sleep "$POLL_INTERVAL"
    elapsed=$((elapsed + POLL_INTERVAL))
    code="$(health_code)"
    echo "[INFO] Poll (${elapsed}s/${MAX_WAIT_SECONDS}s): /api/health -> HTTP ${code}"
    if [[ "$code" == "200" ]]; then
      echo "[OK] Space woke up in ${elapsed}s."
      return 0
    fi
  done

  echo "[ERROR] Space did not reach HTTP 200 within ${MAX_WAIT_SECONDS}s (last HTTP ${code})." >&2
  exit 1
}

fire_trigger() {
  local trigger_name="$1"
  echo "[INFO] Firing POST ${SPACE_URL}/api/trigger/${trigger_name}..."
  local resp_code
  resp_code="$(curl -sS -o /tmp/hf_trigger_resp.json -w "%{http_code}" \
    --max-time 30 \
    -X POST \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    -H "X-API-Key: ${CRON_SECRET}" \
    "${SPACE_URL}/api/trigger/${trigger_name}" || echo "000")"
  echo "[INFO] Trigger response (HTTP ${resp_code}): $(cat /tmp/hf_trigger_resp.json 2>/dev/null || true)"
  if [[ "$resp_code" != "202" && "$resp_code" != "200" && "$resp_code" != "409" ]]; then
    echo "[ERROR] Trigger '${trigger_name}' failed with HTTP ${resp_code}." >&2
    exit 1
  fi
}

check_today_daily_present() {
  local max_age_hours="${MAX_REPORT_AGE_HOURS:-20}"
  local report_json
  report_json="$(curl -sS --max-time 20 \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    "${SPACE_URL}/api/report" || echo "{}")"

  python3 - "$max_age_hours" "$report_json" <<'PY'
import json
import sys
from datetime import UTC, datetime

max_age_h = float(sys.argv[1])
raw = sys.argv[2]
try:
    data = json.loads(raw)
except json.JSONDecodeError:
    print("[WARN] Could not parse /api/report JSON.")
    sys.exit(1)

latest = data.get("latest") or {}
time_utc = str(latest.get("time_utc") or "").strip()
if not time_utc:
    print("[WARN] No latest report timestamp found.")
    sys.exit(1)

try:
    ts = datetime.fromisoformat(time_utc.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
except ValueError:
    print(f"[WARN] Unparseable report timestamp: {time_utc}")
    sys.exit(1)

age_h = (datetime.now(UTC) - ts.astimezone(UTC)).total_seconds() / 3600.0
if age_h <= max_age_h:
    print(f"[OK] Latest daily report is fresh ({age_h:.1f}h old <= {max_age_h:.0f}h, time_utc={time_utc}).")
    sys.exit(0)

print(f"[WARN] Latest daily report is stale ({age_h:.1f}h old > {max_age_h:.0f}h, time_utc={time_utc}).")
sys.exit(1)
PY
}

wake_space_if_needed

if [[ "$MODE" == "watchdog" ]]; then
  if check_today_daily_present; then
    echo "[DONE] Watchdog verified today's daily run already succeeded."
    exit 0
  fi
  echo "[ACTION] Watchdog detected missing daily run — firing /api/trigger/daily now..."
  fire_trigger "daily"
  exit 0
fi

fire_trigger "$MODE"
echo "[DONE] Mode '${MODE}' completed cleanly."
