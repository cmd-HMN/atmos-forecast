#!/usr/bin/env bash
set -euo pipefail

SPACE_URL="${1:-git@hf.co:spaces/cmd-HMN/atmos}"
STAGE_DIR="$(mktemp -d /tmp/atmos-hf-space.XXXXXX)"
trap 'rm -rf "$STAGE_DIR"' EXIT

echo "Staging minimal HuggingFace Space bundle in $STAGE_DIR ..."

cp app.py sample.config.yaml LICENSE "$STAGE_DIR/"
cp sample.config.yaml "$STAGE_DIR/config.yaml"

cat > "$STAGE_DIR/README.md" <<'EOF'
---
title: AgentWeather (atmos) API
emoji: 🌤️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.25.0"
app_file: app.py
pinned: false
license: mit
---

# AgentWeather (atmos) API

Minimal runtime deployment for the AgentWeather FastAPI + LangGraph forecasting service.
EOF

uv export --frozen --no-dev --no-hashes --no-emit-project -q -o "$STAGE_DIR/requirements.txt"

python3 - "$STAGE_DIR" <<'PY'
import shutil
import sys
from pathlib import Path

stage = Path(sys.argv[1])
ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "notebooks", ".ipynb_checkpoints")

for pkg in ("api", "atmos", "common", "data", "eda", "preprocessing", "model", "tools", "agents"):
    shutil.copytree(Path(pkg), stage / pkg, ignore=ignore)

assets_dst = stage / "assets"
for ext in ("*.png", "*.svg"):
    for src in Path("assets").rglob(ext):
        rel = src.relative_to("assets")
        target = assets_dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

reports_dst = stage / "reports"
reports_dst.mkdir(parents=True, exist_ok=True)
for name in ("README.md", "latest_forecast.png"):
    src = Path("reports") / name
    if src.is_file():
        shutil.copy2(src, reports_dst / name)
PY

echo "Staged bundle size:"
du -sh "$STAGE_DIR"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "DRY_RUN=1 set — skipping git push"
  ls -la "$STAGE_DIR"
  exit 0
fi

cd "$STAGE_DIR"
git init -b main
git config user.name "${GIT_AUTHOR_NAME:-cmd-HMN}"
git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"
git add .
git commit -m "deploy: sync minimal atmos runtime to HuggingFace Space"
git remote add space "$SPACE_URL"
git push --force space main
echo "Deployed minimal bundle to HuggingFace Space."
