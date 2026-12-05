set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f config.yaml ] && [ -f sample.config.yaml ]; then
    cp sample.config.yaml config.yaml
fi

uv run --no-dev python -m data live "$@"

if [ -n "${HOPS:-}" ] || grep -q "^HOPS=." .env 2>/dev/null; then
    uv run --no-dev python -m data push --subdir live
fi
