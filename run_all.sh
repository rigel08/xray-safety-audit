#!/usr/bin/env bash
# The whole audit, in order. Finished training runs are skipped on a re-run.
#   source .venv/bin/activate && bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

python -m src.download           # 1.5 GB, checksum-verified
python -m src.data               # external subsets + data summary
python -m src.train              # 5 ensemble members (member 0 is the baseline)
python -m src.predict            # cache every model output
python -m src.evaluate           # steps 1-3: internal, external, calibration
python -m src.uncertainty_eval   # steps 4-5: uncertainty and referral
python -m src.shift_eval         # step 6: shift detection
python -m src.adapt              # step 7: adaptation with N external labels
python -m src.greying            # border and centre greying test
python -m src.bundle             # package the demo API
python -m src.summary            # markdown tables in results/tables.md
