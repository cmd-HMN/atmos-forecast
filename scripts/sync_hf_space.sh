#!/usr/bin/env bash
set -euo pipefail

SPACE_REPO="${1:-cmd-HMN/atmos}"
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
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# AgentWeather (atmos) API

Minimal runtime deployment for the AgentWeather FastAPI + LangGraph forecasting service.
EOF

cat > "$STAGE_DIR/requirements.txt" <<'EOF'
jinja2
langgraph
lightgbm
lime
matplotlib
numpy
pandas
polars
pyarrow
prophet
python-dotenv
pyyaml
requests
rich
scikit-learn
scipy
seaborn
shap
statsmodels
torch==2.13.0
xgboost
EOF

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
  echo "DRY_RUN=1 set — skipping upload to $SPACE_REPO"
  cat "$STAGE_DIR/README.md"
  echo "--- requirements.txt ---"
  cat "$STAGE_DIR/requirements.txt"
  exit 0
fi

uvx --from huggingface_hub python - "$STAGE_DIR" "$SPACE_REPO" <<'PY'
import os
import sys
from huggingface_hub import HfApi

stage_dir, repo_id = sys.argv[1], sys.argv[2]
token = (os.getenv("HF_TOKEN") or "").strip() or None
api = HfApi(token=token)
api.upload_folder(
    folder_path=stage_dir,
    repo_id=repo_id,
    repo_type="space",
    commit_message="deploy: sync minimal atmos runtime to HuggingFace Space",
    delete_patterns=["*"],
    ignore_patterns=[".git", ".git/*", ".gitattributes"],
)
print(f"Deployed minimal bundle to https://huggingface.co/spaces/{repo_id}")
PY
