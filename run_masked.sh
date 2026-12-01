#!/usr/bin/env bash
# The lung-masked experiment (see docs/PREREGISTRATION_MASKED.md). Run after run_lungs.sh.
set -euo pipefail
cd "$(dirname "$0")"

python -m src.masked          # masked images from the saved masks (no download)
python -m src.masked_train    # five lung-masked models
python -m src.masked_eval     # paired comparisons, greying, outline-only control
