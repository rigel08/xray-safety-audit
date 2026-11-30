---
title: X-ray Model Safety Audit
emoji: 🩻
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: What breaks when an X-ray model changes hospital
---

# X-ray model safety audit (demo)

> **Research demo. Not a medical device.** Never use it for any decision about a real person, and
> do not upload images that identify anyone.

Five ResNet18 models trained on paediatric chest X-rays (PneumoniaMNIST). The app returns the
ensemble's flag, probability, uncertainty, a "new source" warning and referral advice.

| Ensemble, threshold fixed on internal validation | Same source (624) | Other source (484, NIH) |
|---|---|---|
| ROC-AUC | 0.992 | 0.704 |
| Sensitivity | 0.979 | 0.698 |
| Specificity | 0.940 | 0.612 |

Uncertainty and warnings help only partly. Greying the image border alone drops same-source
specificity from 0.94 to 0.12, so the model's decisions are fragile. These are the original
full-image models: retraining on lung crops, or with everything outside the lungs blanked, did not
show an improvement on the other source.

## Deploying (done by the repository owner)

1. In the main project run `python -m src.build_space`. It copies the needed source files into this
   folder and writes `model.pt` (about 113 MB, half-precision weights).
2. Create a new Gradio Space on huggingface.co.
3. Upload everything in this folder. `model.pt` needs Git LFS, which the web uploader and
   `hf upload <user>/<space> . . --repo-type=space` handle for you.

Data: MedMNIST v2, CC BY 4.0 (Yang et al. 2023; Kermany et al. 2018).
