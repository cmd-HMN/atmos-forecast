set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f .env ]; then
    cat << 'EOF' > .env
CITY=Lahore
LAT=31.558
LON=74.35071
TZ=Asia/Karachi
BASE_OM=https://api.open-meteo.com/v1
AQ_BASE=https://air-quality-api.open-meteo.com/v1
ARCH_BASE=https://archive-api.open-meteo.com/v1
OPEN_METEO_API_KEY=
EOF
fi

if [ -n "${1:-}" ]; then
    START_DATE="$1"
    END_DATE=$(uv run --no-dev python -c "import datetime as d; print((d.date.fromisoformat('${START_DATE}') + d.timedelta(days=1)).isoformat())")
    shift
elif date -u -d "yesterday" +%Y-%m-%d >/dev/null 2>&1; then
    START_DATE=$(date -u -d "yesterday" +%Y-%m-%d)
    END_DATE=$(date -u +%Y-%m-%d)
else
    START_DATE=$(uv run --no-dev python -c "import datetime as d; print((d.datetime.now(d.timezone.utc) - d.timedelta(days=1)).strftime('%Y-%m-%d'))")
    END_DATE=$(uv run --no-dev python -c "import datetime as d; print(d.datetime.now(d.timezone.utc).strftime('%Y-%m-%d'))")
fi

uv run --no-dev python -m data history --start "${START_DATE}" --end "${END_DATE}" "$@"

CITY_SLUG=$(uv run --no-dev python -c "from data.core.config import load_config; from data.storage.paths import _format_name; print(_format_name(load_config()['location']['name']))")
ORIG_FILE="dataset/raw/${CITY_SLUG}_hourly_${START_DATE}_${END_DATE}.csv"
DEST_FILE="dataset/raw/${CITY_SLUG}_hourly_${START_DATE}.csv"

if [ -f "$ORIG_FILE" ]; then
    mv "$ORIG_FILE" "$DEST_FILE"
fi
