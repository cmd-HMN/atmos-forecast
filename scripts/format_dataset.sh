set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

uv run --no-dev python scripts/format_dataset.py "$@"

if [ -n "${HOPS:-}" ] || grep -q "^HOPS=." .env 2>/dev/null; then
    uv run --no-dev python -m data push --subdir raw --subdir live
fi
