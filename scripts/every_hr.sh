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

uv run --no-dev python -m data live "$@"
