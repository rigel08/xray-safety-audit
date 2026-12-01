# Reproduce

Python 3.11. Run from the repository root.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh                       # downloads about 1.5 GB, trains and evaluates
pip install -r requirements-lungs.txt
bash run_lungs.sh                     # lung-crop experiment; downloads 273 MB of segmentation weights
bash run_masked.sh                    # lung-masked experiment; no further download
python -m pytest -q                   # 25 tests
python notebooks/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/audit.ipynb
```

On an 8 GB Apple M2 (MPS): about 3 minutes to train each original model, about 42 minutes for the
38 adaptation runs, about 80 minutes for the lung masks and about 20 minutes to train each new set
of five. CUDA or CPU are picked automatically if MPS is absent. MPS training is not bit-for-bit
reproducible.

## Prediction API

```bash
python -m src.bundle
uvicorn api.app:app --port 8000       # then open http://localhost:8000/docs
```

`POST /predict` with a PNG or JPEG returns the flag, probabilities, uncertainty, a new-source
warning and referral advice. Its rule refers 20% of internal and 84% of external test images.

## Layout

```
src/config.py                  every fixed choice
src/download.py, data.py       the two sources, checks, duplicate count
src/train.py, predict.py       ensemble training, cached outputs
src/metrics.py, calibration.py thresholds, bootstrap, calibration
src/uncertainty*.py            ensembles, MC dropout, referral
src/ood.py, shift_eval.py      new-source detection
src/adapt.py                   learning from external labels
src/greying.py                 border and centre greying test
src/masks.py, lungs*.py        lung-crop experiment
src/masked*.py                 lung-masked experiment
src/gradcam.py, attention.py   Grad-CAM attention check
api/, demo/                    prediction service and interactive demo
results/                       saved numbers and figures
tests/, notebooks/             unit tests and walkthrough
```
