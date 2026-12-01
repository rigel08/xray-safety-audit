#!/usr/bin/env bash
# One command: open the audit demo at http://127.0.0.1:7860
# Needs the trained models (bash run_all.sh); the attention check also needs run_lungs.sh.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || { echo "Create .venv and pip install -r requirements.txt first." >&2; exit 1; }
[ -f checkpoints/deploy_bundle.pt ] || "$PY" -m src.bundle
[ -f results/attention.json ] || "$PY" -m src.attention
exec "$PY" -m demo.app
