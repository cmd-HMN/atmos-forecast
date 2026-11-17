#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if date -u -d "yesterday" +%Y-%m-%d >/dev/null 2>&1; then
    START_DATE=$(date -u -d "yesterday" +%Y-%m-%d)
    END_DATE=$(date -u +%Y-%m-%d)
else
    START_DATE=$(python3 -c "import datetime as d; print((d.datetime.now(d.timezone.utc) - d.timedelta(days=1)).strftime('%Y-%m-%d'))")
    END_DATE=$(python3 -c "import datetime as d; print(d.datetime.now(d.timezone.utc).strftime('%Y-%m-%d'))")
fi

echo "Fetching historical data for previous day (${START_DATE} to ${END_DATE})..."
uv run python -m data history --start "${START_DATE}" --end "${END_DATE}" "$@"
