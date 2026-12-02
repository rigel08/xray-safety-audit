# SecondSite: a chest X-ray safety audit

[![tests](https://github.com/rigel08/xray-safety-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/rigel08/xray-safety-audit/actions/workflows/tests.yml)

**[▶ Try it live](https://rigel08.github.io/portfolio-site/demos/secondsite/)**: the 5-model ensemble and its safety checks run in your browser, so no X-ray is uploaded.

**This pneumonia model scored 0.99 AUC at its own hospital and 0.68 on X-rays from elsewhere, and
its safety checks only partly noticed.**

*Can medical AI be trusted?* SecondSite trains a pneumonia classifier on one source, freezes every
rule, moves it to a second source and tests each reason someone might give for still trusting it.

> **Not for clinical use.** A research and learning project, not a medical device.

![Same model, same threshold, new hospital](results/figures/site_comparison.png)

![Demo: an outside-hospital X-ray raises the audit flags; a training-hospital X-ray does not](assets/demo.gif)

## Results

ResNet18 (single model and 5-model ensemble). Trained on children's X-rays from Guangzhou
(PneumoniaMNIST, internal test n = 624); tested unchanged on NIH X-rays, mostly adults
(ChestMNIST, n = 484).

| Check | Finding | Verdict |
|---|---|---|
| Discrimination | Single-model AUC 0.991 → **0.682**; missed pneumonia 6 of 390 → 65 of 242 | Fail |
| Calibration | Expected calibration error 0.046 → **0.267** | Fail |
| Subgroups | External sensitivity **0.475** for pneumonia alone (n = 59), 0.770 with other findings | Concern |
| Uncertainty | Finds errors at AUROC 0.824 at home, **0.561** elsewhere | Fail |
| New-source detection | AUROC 0.944, but a brightness-only control gets **0.936** | Partial |
| Fragility | Greying the image border: home specificity 0.940 → **0.120** | Fail |
| Two pre-registered fixes (lung crop, lung mask) | External AUC change +0.008 and -0.017; both intervals include zero | Inconclusive |
| Local labels | Fine-tuning on 1956 labels: external AUC 0.768 | Partial |

**Verdict: do not move this model to a new site as it is.** Shortcut learning may explain part of
this, but it was not demonstrated.

## Demo

![The demo on a random external example that the model misses](docs/demo.png)

*Labelled pneumonia, not flagged, with two audit warnings. Image: NIH ChestX-ray14 via MedMNIST v2,
CC BY 4.0.*

Pick or upload an X-ray to see the prediction, a Grad-CAM map and the audit flags:

```bash
bash demo.sh
```

First time on a new machine (Python 3.11; downloads about 1.5 GB and trains the models, roughly an
hour on an Apple M2):

```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && bash run_all.sh && bash demo.sh
```

This gives upload mode. The built-in examples and attention check also need the lung masks:
see [Reproduce](docs/REPRODUCE.md).

## How the audit works

* Thresholds, calibration and warning cutoffs are fitted on internal validation data only.
* Five seeds fixed in advance; 95% bootstrap intervals; paired comparisons between models.
* Both fixes were written down, with a decision rule, before their models were trained.

## Limits

* One external source with noisy, text-mined labels; age, equipment and labelling change together.
* The external test set is balanced (50% pneumonia) and was reused for the two follow-up experiments.
* 128 px images; no patient IDs; no clinical validation.

## More

[Full report](docs/REPORT.md) · [Model card](MODEL_CARD.md) · [Result tables](results/tables.md) ·
[Reproduce](docs/REPRODUCE.md) · [Decisions](docs/DECISIONS.md) · Pre-registrations:
[crop](docs/PREREGISTRATION.md), [mask](docs/PREREGISTRATION_MASKED.md)

Data: [MedMNIST v2](https://medmnist.com/) (PneumoniaMNIST, ChestMNIST), CC BY 4.0.
