# Model card: SecondSite paediatric pneumonia flag (5-model ensemble)

> **Research artefact. Not a medical device. Not approved for any clinical use.**

## Overview

| | |
|---|---|
| Task | Flag signs of pneumonia on a frontal chest X-ray (binary) |
| Architecture | Five ImageNet-pretrained ResNet18 models (seeds 0 to 4), probabilities averaged |
| Input | 128 x 128 greyscale, centre square crop and resize. PNG or JPEG, no DICOM |
| Outputs | Flag, probability, calibrated probability, uncertainty, shift warning, referral advice |
| Threshold | Flag if probability ≥ 0.834 (0.95 sensitivity on internal validation) |
| Calibration | Temperature 0.87, fitted on internal validation |
| Referral | Entropy above 0.209, **or** shift score above the 95th percentile of internal validation |
| Built | November 2026, for learning and portfolio use |

## Intended use

* Studying how a classifier behaves under a change of data source.
* Demonstrating how to report calibration, uncertainty and referral.
* The only population it has shown good test performance on: images prepared like PneumoniaMNIST
  (one hospital in Guangzhou, children aged 1 to 5). Even there it has had no clinical validation.

## Must not be used for

* Any diagnosis, triage or treatment decision about a real person.
* Adults, or any hospital, scanner or preprocessing pipeline other than the training source.
* Ruling out disease: a "not flagged" result is not evidence of healthy lungs.
* Detecting tuberculosis, COVID-19, cancer, effusion or anything other than the training label.
* Distinguishing bacterial from viral pneumonia, grading severity, or locating disease.
* Autonomous reading, or reducing radiologist review.
* Trusting its calibrated confidence on images from elsewhere.

## Training data

PneumoniaMNIST (MedMNIST v2, from Kermany et al. 2018): 4,708 training images (3,494 pneumonia),
524 validation. Graded by physicians; no laboratory confirmation. 8 images appear in both training
and validation. No patient identifiers, demographics beyond the published age range, or scanner
details were available, so performance by sex or device **could not be assessed**.

## Evaluation data

* **Internal test:** 624 images from the same source (390 pneumonia).
* **External test:** 484 NIH ChestX-ray14 images via ChestMNIST, mostly adults: 242 labelled
  pneumonia, 242 "no finding". Labels text-mined from reports and noisy. A stress test.

## Performance by site

95% bootstrap intervals in brackets.

| Ensemble | Internal test | External test |
|---|---|---|
| ROC-AUC | 0.992 (0.986–0.997) | 0.704 (0.658–0.747) |
| Sensitivity | 0.979 (0.964–0.992) | 0.698 (0.640–0.752) |
| Specificity | 0.940 (0.910–0.970) | 0.612 (0.550–0.674) |
| PPV | 0.965 (0.948–0.982) | 0.643 (0.603–0.684) |
| NPV | 0.965 (0.941–0.987) | 0.670 (0.624–0.717) |
| Missed pneumonia | 8 of 390 | 73 of 242 |
| False alarms | 14 of 234 | 94 of 242 |

PPV and NPV depend on prevalence. External PPV would be about 0.31 at 20% prevalence and 0.086 at
5%.

| External subgroup (ensemble) | n | Sensitivity |
|---|---|---|
| Pneumonia label only | 59 | 0.475 |
| Pneumonia plus other findings | 183 | 0.770 |

## Calibration

| Ensemble | Internal ECE | External ECE | Internal Brier | External Brier |
|---|---|---|---|---|
| Raw | 0.054 | 0.252 | 0.041 | 0.293 |
| Temperature scaled | 0.054 | 0.260 | 0.041 | 0.299 |

Temperature scaling gave no benefit internally and made external calibration worse. The
"calibrated probability" is **not reliable off-site**.

## Referral behaviour of the packaged rule

| | Internal | External |
|---|---|---|
| Share referred | 19.9% | 83.5% |
| Cases the model keeps | 500 | 80 |
| Missed pneumonia among kept | 1 | 0 (of 42) |
| Specificity among kept | 0.929 | 0.316 |

Measured after the cutoffs were fixed; the combination was not tuned.

## Known failure modes

1. **New source:** large loss of ranking, sensitivity and specificity.
2. **Confident errors:** some external films get probability near 0 or 1 and disagree with the label.
3. **Weak self-knowledge off-site:** error-detection AUROC 0.561.
4. **Silent shift:** 37% of external images raise no shift warning.
5. **Shift warning may reflect brightness:** a brightness-only control separates the sources almost
   as well (AUROC 0.936 against 0.944).
6. **Fragile to altered images:** greying a border covering about half the area drops internal
   specificity from 0.940 to 0.120; greying the centre drops external specificity to 0.062. Which
   image features the model relies on has not been established. Retraining on lung crops (a
   separate set of models, not this one) did not show better external AUC (+0.008, -0.009 to
   +0.025). Blanking everything outside the lungs did not either (-0.017, -0.035 to +0.001), and
   those models fell to 0.009 specificity with the centre greyed.
7. **Pneumonia in isolation** was detected less often than pneumonia with other findings.

8. **Attention is not lung-focused:** a median 46% of the Grad-CAM map fell outside the lungs on
   internal test and 61% externally, close to the share of image area there. An attention flag did
   not separate right from wrong predictions (exploratory, coarse 4 x 4 maps).

## Before anyone considered real use

Prospective local validation with radiologist reference standard, locally chosen threshold and
calibration, subgroup analysis by age, sex and device, testing against disease mimics, input
quality checks, ongoing monitoring, and regulatory approval. None of this has been done.
