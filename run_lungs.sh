#!/usr/bin/env bash
# The lungs-only experiment (see docs/PREREGISTRATION.md). Run after run_all.sh.
#   source .venv/bin/activate && pip install -r requirements-lungs.txt && bash run_lungs.sh
set -euo pipefail
cd "$(dirname "$0")"

python -m src.masks --download   # 273 MB segmentation weights (first run), masks and crops
python -m src.lungs_train        # five lungs-only models
python -m src.lungs_eval         # paired comparison with the originals
python -m src.lungs_posthoc      # exploratory checks added after the results
python -m src.attention          # exploratory Grad-CAM attention check (used by the demo)
