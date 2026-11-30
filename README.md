# X-ray model safety audit

A pneumonia classifier that looks excellent at its own hospital is moved to another one. This
project measures what breaks, and whether the usual safety tools (calibration, uncertainty,
referral to a radiologist, shift detection, a few local labels) catch it.

> **Not for clinical use.** A research and learning project, not a medical device.

![Same model, same threshold, new hospital](results/figures/site_comparison.png)

## Headline results

Train on children's X-rays from Guangzhou (PneumoniaMNIST). Freeze every rule. Test on NIH X-rays
(ChestMNIST: "pneumonia" vs "no finding", mostly adults).

| Single model, threshold fixed on internal validation | Internal test (624) | External test (484) |
|---|---|---|
| ROC-AUC | 0.991 (0.984 to 0.996) | **0.682** (0.635 to 0.728) |
| Sensitivity | 0.985 (0.972 to 0.995) | **0.731** (0.678 to 0.785) |
| Specificity | 0.923 (0.889 to 0.957) | **0.554** (0.492 to 0.616) |
| Missed pneumonia | 6 of 390 | 65 of 242 |
| Calibration error (ECE) | 0.046 | 0.267 |

95% bootstrap confidence intervals in brackets.

| Question | Answer from this audit |
|---|---|
| Does temperature scaling fitted at home fix calibration elsewhere? | No. Single model ECE 0.267 → 0.254. For the ensemble it got worse (0.252 → 0.260). |
| Is the model less certain at the new site? | Yes. Mean ensemble entropy 0.092 → 0.257. |
| Does that uncertainty find its mistakes there? | Barely. Error-detection AUROC 0.824 internally, **0.561** externally. |
| How much referral restores 0.95 sensitivity? | 194 of 484 cases (40%) for the ensemble's own decisions, read off the curve afterwards. Its specificity on the rest stays poor. |
| Can it tell the images are from somewhere new? | Mostly. Mahalanobis AUROC 0.944, but a **brightness-only control scores 0.936**. |
| Does cropping to the lungs and retraining fix it? | Not shown. Pre-registered external AUC change **+0.008** (-0.009 to +0.025): inconclusive. External sensitivity fell. The crop barely changed most training images. |
| What if everything outside the lungs is blanked instead? | Not shown either. External AUC change **-0.017** (-0.035 to +0.001): inconclusive. Border greying hurt less, centre greying far more, and the mask outline alone predicts the label at home (AUC 0.884). |
| Do local labels fix it? | Partly. Fine-tuning on all 1956 pool labels reaches external AUC 0.768, still far below 0.991. |

Full write-up: [REPORT.md](REPORT.md). Model card: [MODEL_CARD.md](MODEL_CARD.md).

## Data

Both from [MedMNIST v2](https://medmnist.com/), 128 x 128 greyscale, no account needed.

| Set | Source | Images | Pneumonia | Negative | Used for |
|---|---|---:|---:|---:|---|
| Internal train | PneumoniaMNIST | 4,708 | 3,494 | 1,214 | training |
| Internal validation | PneumoniaMNIST | 524 | 389 | 135 | all thresholds and cutoffs |
| Internal test | PneumoniaMNIST | 624 | 390 | 234 | scoring |
| External pool | ChestMNIST train split | 1,956 | 978 | 978 | adaptation only |
| External test | ChestMNIST test split | 484 | 242 | 242 | scoring |

External negatives are images with none of the 14 NIH findings, sampled 1:1 with a fixed seed.

**This external set is a stress test, not a clean replication.** Age group, hospital, country and
labelling all change at once. NIH labels were **text-mined from radiology reports** and are known
to be noisy. 183 of the 242 external pneumonia cases also carry other findings.

![Two hospitals](results/figures/two_hospitals.png)

## Method

| Step | What |
|---|---|
| Model | ImageNet-pretrained ResNet18, channel dropout, two-class output |
| Training | AdamW, lr 1e-4, batch 32, 10 epochs, unweighted cross-entropy, best epoch by validation loss |
| Ensemble | 5 seeds declared in advance; the "single model" is always seed 0 |
| Threshold | Highest score keeping sensitivity ≥ 0.95 on internal validation |
| Calibration | Reliability diagrams, ECE (15 bins), Brier, log loss; temperature scaling fitted on internal validation |
| Uncertainty | 5-model deep ensemble and 30-pass MC dropout; entropy and disagreement |
| Referral | Cutoff that refers the 10% least certain internal validation cases; coverage curves |
| Shift detection | Max softmax, energy, Mahalanobis distance, ensemble disagreement, brightness-only control |
| Adaptation | None, BatchNorm update, recalibration, fine-tuning with 50, 200, 1000 and all 1956 labels |

The external test set was never used to choose a model, threshold or setting. Numbers read off it
afterwards (such as "referrals needed") are labelled as descriptive.

## More results

<p>
<img src="results/figures/roc_internal_vs_external.png" width="100%">
<img src="results/figures/selective_prediction.png" width="100%">
<img src="results/figures/shift_detection.png" width="100%">
<img src="results/figures/adaptation.png" width="100%">
</p>

Every table is in [results/tables.md](results/tables.md), generated from the result files.

## How to run

```bash
cd xray-safety-audit
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh              # downloads 1.5 GB, trains, evaluates everything
python -m pytest -q          # 21 tests
python notebooks/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/audit.ipynb
```

On an 8 GB Apple M2 (MPS): about 3 minutes to train each of the five models, and about 42 minutes
for all 38 adaptation runs. Other jobs were sharing the machine for part of that time. CUDA or CPU
are picked automatically if MPS is absent.

## Shortcut test and the lungs-only experiment

Greying parts of each test image (5-model ensemble, threshold unchanged):

| Greyed region | Internal AUC | Internal specificity | External AUC | External specificity |
|---|---|---|---|---|
| Nothing | 0.992 | 0.940 | 0.704 | 0.612 |
| Border (about half the area) | 0.964 | **0.120** | 0.676 | 0.306 |
| Central square, same area | 0.954 | 0.684 | 0.609 | 0.062 |

Greying the border makes the model call almost every healthy internal image pneumonia, in all five
seeds (specificity 0.04 to 0.14). Greying the centre also does damage, so this shows **fragility to
altered images**. It does not prove the model reads the border.

## Lungs-only experiment (pre-registered)

Every image was cropped to a square around the lungs (pretrained PSPNet), five new models were
trained with the same protocol and seeds, and everything was re-tested. The primary outcome and
decision rule were written first: [PREREGISTRATION.md](PREREGISTRATION.md).

![Lungs-only against original](results/figures/lung_comparison.png)

| 5-model ensemble | Original | Lungs only | Difference (95% CI, paired) |
|---|---|---|---|
| **External AUC (primary)** | 0.704 | 0.712 | **+0.008 (-0.009 to +0.025): inconclusive** |
| External sensitivity | 0.698 | 0.607 | -0.091 (-0.128 to -0.054) |
| External specificity | 0.612 | 0.665 | +0.054 (+0.025 to +0.091) |
| Missed external pneumonia | 73 of 242 | 95 of 242 | |
| Internal AUC | 0.992 | 0.992 | -0.000 (-0.002 to +0.001) |
| External ECE | 0.252 | 0.257 | +0.004 (-0.024 to +0.032) |
| Internal specificity, border greyed | 0.120 | 0.038 | -0.081 (-0.115 to -0.047) |
| Shift detector AUROC | 0.944 | 0.913 | -0.031 (-0.044 to -0.018) |
| Brightness-only control AUROC | 0.936 | 0.873 | -0.062 (-0.080 to -0.046) |

**Read this before drawing a conclusion.** The intervention turned out to be weak where it
mattered. The crop box was the **whole image for 74% of training images** (their lungs already fill
the frame), against 4% of external test images, where the median crop kept 67% of the area. So
this did not remove borders from most training data, and it does **not** show that borders are
harmless. Masks also failed on 11.9% of training images, far more often with pneumonia (15.9%)
than without (0.2%).

Details, mask review and an exploratory follow-up are in [REPORT.md](REPORT.md), section 8c. All
numbers: [results/lungs/tables.md](results/lungs/tables.md). To rerun:
`pip install -r requirements-lungs.txt && bash run_lungs.sh` (downloads 273 MB; on the M2 the
masks took about 78 minutes, training about 20).

## Lung-masked experiment (pre-registered)

Because the crop changed so little, a second experiment set every pixel outside a slightly widened
lung mask to flat grey, then trained five new models. Plan, written before any masked image
existed: [PREREGISTRATION_MASKED.md](PREREGISTRATION_MASKED.md).

![Original, cropped and masked](results/figures/masked_comparison.png)

| 5-model ensemble | Original | Lung masked | Difference (95% CI, paired) |
|---|---|---|---|
| **External AUC (primary)** | 0.704 | 0.686 | **-0.017 (-0.035 to +0.001): inconclusive** |
| External sensitivity | 0.698 | 0.690 | -0.008 (-0.045 to +0.029) |
| External specificity | 0.612 | 0.574 | -0.037 (-0.074 to +0.000) |
| Internal AUC | 0.992 | 0.990 | -0.002 (-0.004 to +0.001) |
| Internal specificity, nothing greyed | 0.940 | 0.923 | -0.017 (-0.034 to -0.004) |
| Internal specificity, border greyed | 0.120 | 0.577 | +0.457 (+0.393 to +0.521) |
| Internal specificity, centre greyed | 0.684 | 0.009 | -0.675 (-0.731 to -0.615) |

**Does specificity still collapse?** By the rule fixed in advance, border collapse is **partly
reduced** (drop 0.35, was 0.82). That is not a cure:

* Only 34% of the internal border region is still visible image after masking, so border greying
  now changes much less.
* One of the five seeds still fell to 0.17.
* Greying the centre, mostly visible lung, took specificity to **0.009**.

**Masking added a cue of its own.** A logistic regression that sees only the mask shape reaches
AUC **0.884** (0.857 to 0.911) on internal test, and 0.551 (0.499 to 0.601) externally. Failed
masks get one standard template, and 556 of the 558 failed training masks are pneumonia cases.

Details: [REPORT.md](REPORT.md) section 8d, [results/masked/tables.md](results/masked/tables.md).
To rerun after the crop experiment: `bash run_masked.sh` (no download; about 25 minutes on the M2).

## Demo for Hugging Face Spaces

`python -m src.build_space` fills `space/` with a CPU Gradio app, its source files and the weights
(114 MB, half precision). Against the full-precision model on all 1,108 test images it changed no
flag and no referral decision, and 2 shift warnings. It was tested locally on macOS; it has **not**
been deployed or tested on Spaces. Upload steps are in [space/README.md](space/README.md).

## Demo API

```bash
python -m src.bundle
uvicorn api.app:app --port 8000      # open http://localhost:8000/docs
```

`POST /predict` with a PNG or JPEG returns the flag, raw and calibrated probability, uncertainty,
a "new hospital" warning, and whether to refer, with reasons. It refers if the ensemble is
uncertain **or** the image looks unfamiliar. On the test sets that rule refers 20% of internal and
**84% of external** images. A `Dockerfile` is included but **has not been built or tested**.

## Limitations

* One external source, with noisy labels and a different case mix. The causes of the drop cannot
  be separated.
* Negatives at the external site are "no finding" only, which is easier than real practice.
* External test is balanced (50% pneumonia). Across all of ChestMNIST it is 1.2%, where the
  ensemble's precision would be about 0.021.
* **8 images appear in both internal training and validation** (exact duplicates in the published
  files). Validation figures may be slightly optimistic; test splits showed no exact duplicates.
* No patient IDs, so the same patient on both sides of a split cannot be ruled out.
* 128 px images. A higher resolution was not tried.
* MPS training is not bit-for-bit reproducible.

## Project structure

```
src/config.py            every fixed choice
src/download.py, data.py the two hospitals, checks, duplicate count
src/model.py, engine.py  network, training, prediction
src/train.py, predict.py ensemble training, cached model outputs
src/metrics.py           thresholds, calibration measures, bootstrap
src/calibration.py       temperature and Platt scaling
src/uncertainty*.py      ensembles, MC dropout, selective prediction
src/ood.py, shift_eval.py shift detectors
src/adapt.py             learning from external labels
src/greying.py           border and centre greying test
src/masks.py, lungs*.py  lung-crop experiment
src/masked*.py           lung-masked experiment
src/auditor.py           decision logic shared by the API and the Space
src/summary.py           result tables
api/, Dockerfile         demo service
space/                   Hugging Face Space version
notebooks/, tests/       walkthrough and unit tests
LEARN.md, INTERVIEW.md   study notes
```

## References

* Yang, J. et al. (2023). MedMNIST v2. *Scientific Data*, 10.
* Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by
  image-based deep learning. *Cell*, 172(5).
* Wang, X. et al. (2017). ChestX-ray8: hospital-scale chest X-ray database and benchmarks. *CVPR*.
* Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect
  pneumonia in chest radiographs. *PLOS Medicine*, 15(11).
* Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
* Lakshminarayanan, B. et al. (2017). Simple and scalable predictive uncertainty estimation using
  deep ensembles. *NeurIPS*.
* Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
* Lee, K. et al. (2018). A simple unified framework for detecting out-of-distribution samples.
  *NeurIPS*.
* Hendrycks, D. and Gimpel, K. (2017). A baseline for detecting misclassified and
  out-of-distribution examples. *ICLR*.
* Liu, W. et al. (2020). Energy-based out-of-distribution detection. *NeurIPS*.
* Li, Y. et al. (2016). Revisiting batch normalization for practical domain adaptation.
  *arXiv:1603.04779*.

Data: MedMNIST v2 (PneumoniaMNIST and ChestMNIST), CC BY 4.0.
