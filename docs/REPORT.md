# Does a pneumonia X-ray model survive a change of hospital?

## Summary

A ResNet18 trained on paediatric chest X-rays from one hospital reached ROC-AUC 0.991 on that
hospital's test set. On NIH chest X-rays, with nothing changed, it reached 0.682. At the threshold
set at home, missed pneumonia rose from 6 of 390 to 65 of 242. Calibration collapsed, and
uncertainty rose but became a weak guide to which predictions were wrong. A feature-distance
detector noticed most unfamiliar images, though a brightness-only control did nearly as well. Local
labels repaired sensitivity and calibration but not specificity at that sensitivity. A
pre-registered retraining on lung crops did not show better external ranking (AUC +0.008, 95% CI
-0.009 to +0.025), although the crop turned out to change most training images very little. A second
pre-registered run that blanked everything outside the lungs was also inconclusive (AUC -0.017,
-0.035 to +0.001). Its models still lost almost all specificity when the centre was hidden, and the
mask outline itself predicted the label at the home site.

This is a stress test with several things changing at once. It shows that the model cannot be moved
as it is. It does not say which change is to blame.

## 1. Question

1. How much do discrimination and a fixed operating point degrade at a new site?
2. Are the probabilities still honest, and does recalibration at home help?
3. Is uncertainty higher on wrong and on external predictions?
4. How many cases must go to a radiologist to keep sensitivity at 0.95?
5. Can the system detect that an image is from somewhere new?
6. How many local labels does adaptation need?

## 2. Method

**Data.** PneumoniaMNIST (children aged 1 to 5, Guangzhou) for training (4,708), validation (524)
and internal test (624). ChestMNIST (NIH ChestX-ray14) for a labelled pool (1,956, from its train
split) and an external test set (484, from its test split): all pneumonia-labelled images plus an
equal number with no finding, drawn with a fixed seed. 128 px, because the 224 px ChestMNIST file
needs more memory than the 8 GB laptop could spare.

**Checks.** The pneumonia label column is verified against the dataset's metadata. Every selected
external image was matched back to its source row with no label mismatches. Exact-duplicate hashing
found 8 images shared between internal training and validation, none touching either test set, and
none between external pool and test.

**Model.** ImageNet-pretrained ResNet18 with dropout, 10 epochs, unweighted cross-entropy, five
seeds. Seed 0 is "the single model". Training took 174 to 194 seconds per seed on MPS.

**Protocol.** Thresholds, temperatures and cutoffs come from internal validation only. Main choices
(baseline seed, primary uncertainty score, primary shift detector) were fixed in `src/config.py`
before scoring. Intervals are stratified bootstrap percentiles of the test set; they do not include
training randomness or label error.

## 3. External validation

![ROC curves](../results/figures/roc_internal_vs_external.png)

| | Single, internal | Single, external | Ensemble, internal | Ensemble, external |
|---|---|---|---|---|
| ROC-AUC | 0.991 (0.984–0.996) | 0.682 (0.635–0.728) | 0.992 (0.986–0.997) | 0.704 (0.658–0.747) |
| Sensitivity | 0.985 (0.972–0.995) | 0.731 (0.678–0.785) | 0.979 (0.964–0.992) | 0.698 (0.640–0.752) |
| Specificity | 0.923 (0.889–0.957) | 0.554 (0.492–0.616) | 0.940 (0.910–0.970) | 0.612 (0.550–0.674) |
| Accuracy | 0.962 | 0.643 | 0.965 | 0.655 |

External minus internal for the single model: AUC −0.308 (−0.357 to −0.262), sensitivity −0.253
(−0.313 to −0.196), specificity −0.369 (−0.441 to −0.299).

The ensemble raised external AUC a little but, at its own threshold, caught *fewer* external cases
than the single model. A better ranking does not guarantee a better operating point.

![Score distributions](../results/figures/score_distributions.png)

**Moving the threshold is not enough.** Using external labels after the fact, reaching 0.95
sensitivity would need a threshold where specificity is 0.236 (single) or 0.260 (ensemble). The
ranking itself has degraded.

**Seeds that tie at home differ away.** Across five seeds, internal sensitivity lay between 0.985
and 0.990, external between 0.678 and 0.793, and external specificity between 0.508 and 0.603.
Picking a seed on internal validation says little about which would travel best.

**Subgroups (ensemble).** External pneumonia with no other finding: sensitivity 0.475 (n = 59).
With other findings: 0.770 (n = 183). The model may be responding to abnormality in general more
than to pneumonia. The smaller group is small, so treat the size of the gap with caution.

**Prevalence.** At 50% prevalence external precision is 0.643. At 5% the same sensitivity and
specificity give 0.086, and at the NIH-wide 1.2% they give 0.021.

![Confident mistakes](../results/figures/external_failures.png)

The most confident false alarms are films that look heavily abnormal to a non-radiologist, despite
carrying "no finding". The confident misses look nearly clear. Both fit with label noise in
text-mined labels, with abnormalities outside the 14 categories, or with model error. Telling these
apart needs a radiologist, which this project did not have.

## 4. Calibration

![Reliability](../results/figures/reliability.png)

| Model | Temperature | Internal ECE before → after | External ECE before → after |
|---|---|---|---|
| Single | 1.26 | 0.046 → 0.043 | 0.267 → 0.254 |
| Ensemble | 0.87 | 0.054 → 0.054 | 0.252 → 0.260 |
| MC dropout | 0.82 | 0.052 → 0.052 | 0.251 → 0.280 |

External log loss for the single model was 1.686 against 0.172 internally. For the two averaged
predictors the internally fitted temperature was below 1, so it **sharpened** probabilities that
were already far too confident for the new site. Calibration fitted at home carries no promise
abroad.

## 5. Uncertainty

![Uncertainty](../results/figures/uncertainty_groups.png)

| Score (ensemble) | Mean internal | Mean external | Error detection internal | Error detection external |
|---|---|---|---|---|
| Entropy | 0.092 | 0.257 | 0.824 (0.763–0.881) | 0.561 (0.505–0.616) |
| Disagreement | 0.016 | 0.047 | 0.820 (0.763–0.875) | 0.570 (0.513–0.621) |

Both answers to the question are "yes, but". Uncertainty is higher externally (AUROC 0.756 for
telling the sites apart by entropy) and slightly higher on wrong predictions. Externally, though,
it ranks errors only a little better than chance. MC dropout behaved similarly (0.545).

## 6. Referral to a radiologist

![Selective prediction](../results/figures/selective_prediction.png)

**A rule set in advance** (refer anything more uncertain than the top 10% of internal validation):

| Ensemble entropy | Referred | Sensitivity on kept | Specificity on kept | Accuracy on kept | Model + radiologist sensitivity |
|---|---|---|---|---|---|
| Internal | 97 (15.5%) | 0.997 | 0.934 | 0.979 | 0.997 |
| External | 225 (46.5%) | 0.966 | 0.321 | 0.687 | 0.979 |

The last column assumes the radiologist catches every referred case, which is a best case. Random
referral of the same share would be expected to give about 0.838, so the ranking does help here.

But look at what it keeps. Of 259 external cases the model decided, it flagged 218. Accuracy on
them (0.687) is barely above accuracy on everything (0.655). Sensitivity is "bought" mainly by
keeping confident positives, correct or not. The reason is a mismatch: entropy peaks at a
probability of 0.5, while the flagging threshold is 0.83, so referring high-entropy cases removes
many cases the model would have cleared, which is where the misses are.

**How many referrals are needed?** (read off the curve; descriptive)

| Score | For the model's own decisions to reach 0.95 | For model + radiologist to reach 0.95 |
|---|---|---|
| Single model entropy | 226 (46.7%) | 195 (40.3%) |
| Ensemble entropy | 194 (40.1%) | 154 (31.8%) |
| MC dropout entropy | 200 (41.3%) | 167 (34.5%) |
| Closeness to threshold | 313 (64.7%) | 247 (51.0%) |

Closeness to the threshold was the best error detector at home (0.902), yet needed by far the most
referrals to reach the target away. Choosing the score on internal data would have picked it.

## 7. Detecting the new site

![Shift detectors](../results/figures/shift_detection.png)

| Detector | AUROC | Internal flagged | External flagged | AUROC, batches of 20 |
|---|---|---|---|---|
| Mahalanobis (primary) | 0.944 (0.932–0.956) | 5.3% | 63.4% | 1.000 |
| Brightness only (control) | 0.936 (0.921–0.949) | 3.2% | 50.6% | 0.970 |
| Max softmax | 0.775 | 6.7% | 25.8% | 0.975 |
| Energy | 0.752 | 8.2% | 29.1% | 0.999 |
| Ensemble disagreement | 0.749 | 7.9% | 25.6% | 0.979 |

Three cautions:

1. The control shows that exposure and preprocessing alone nearly separate these two sources. A
   high AUROC here does not show the detector understands anatomy or disease.
2. A warning does not predict an error: external accuracy was 0.651 on flagged and 0.661 on
   unflagged images.
3. At the single-image level 37% of external images pass silently. Monitoring batches is far more
   reliable for noticing a new site.

Combining warning and uncertainty (the API's rule) refers 404 of 484 external images (83.5%) and
124 of 624 internal ones (19.9%). Among the 80 external images kept, no pneumonia was missed (42
cases) but specificity was 0.316. In effect the system says "do not use me here", which is the
right message and also means it saves little work. This combination was measured after the fact.

## 8. Adaptation

![Adaptation](../results/figures/adaptation.png)

| Method | Labels | External AUC | Sensitivity | Specificity | ECE | Runs reaching 0.95 |
|---|---|---|---|---|---|---|
| None | 0 | 0.682 | 0.731 | 0.554 | 0.254 | 0/1 |
| BatchNorm update | 0 | 0.680 | 0.785 | 0.479 | 0.297 | 0/1 |
| Recalibrate | 50 | 0.682 | 0.908 | 0.280 | 0.079 | 3/5 |
| Fine-tune | 50 | 0.704 | 0.933 | 0.228 | 0.086 | 3/5 |
| Recalibrate | 200 | 0.682 | 0.945 | 0.235 | 0.065 | 3/5 |
| Fine-tune | 200 | 0.725 | 0.958 | 0.217 | 0.066 | 3/5 |
| Recalibrate | 1000 | 0.682 | 0.957 | 0.207 | 0.063 | 5/5 |
| Fine-tune | 1000 | 0.762 | 0.950 | 0.247 | 0.086 | 4/5 |
| Recalibrate | 1956 | 0.682 | 0.955 | 0.219 | 0.058 | 3/3 |
| Fine-tune | 1956 | 0.768 | 0.960 | 0.238 | 0.072 | 2/3 |

Means over random labelled subsets (3 training seeds for the last row). "None" uses the internal
temperature.

* **50 labels are unstable.** Recalibrated sensitivity ranged from 0.773 to 0.992 across draws.
* **Recalibration is the dependable first step** for calibration and for hitting the sensitivity
  target, with enough labels. It cannot improve ranking.
* **Fine-tuning improves ranking**, but at a 0.95 sensitivity target specificity stays near 0.2 to
  0.25: most healthy patients would still be flagged. Its calibration was less stable than plain
  recalibration, possibly because the calibration map comes from cross-fitting models rather than
  the final one.
* **One threshold cannot serve both sites.** With the external threshold, internal specificity fell
  from 0.92 to between 0.57 and 0.73 on average. Internal AUC barely moved (means of 0.986 or higher).
* **BatchNorm updating did not help.**

Even with every pool label, external AUC stayed near 0.77. This project did not train a model from
external data alone, so it cannot say how much of the remaining gap is the model and how much is
the difficulty and noise of these labels at 128 px.

## 8b. Shortcut test: greying parts of the image

Half the image area was replaced by neutral grey, either as a border or as a central square, with
each model's threshold unchanged. This repeats a test from an earlier single-source project.

| Ensemble | AUC | Sensitivity | Specificity |
|---|---|---|---|
| Internal, nothing greyed | 0.992 | 0.979 | 0.940 |
| Internal, border greyed | 0.964 | 1.000 | 0.120 |
| Internal, centre greyed | 0.954 | 0.967 | 0.684 |
| External, nothing greyed | 0.704 | 0.698 | 0.612 |
| External, border greyed | 0.676 | 0.876 | 0.306 |
| External, centre greyed | 0.609 | 0.955 | 0.062 |

Internal specificity with the border greyed was 0.038 to 0.141 across the five seeds. Large grey
areas push the models towards "pneumonia", whichever part is hidden, though by different amounts.
Ranking (AUC) survives much better than the operating point. This is evidence that the fixed
threshold is fragile when images change, not proof of a border shortcut: grey blocks are themselves
unlike any training image.

## 8c. Lungs-only retraining

**Question.** If the models lean on things outside the lungs, does cropping to the lungs and
retraining help at the new site? The plan was written before any mask or new model existed
([PREREGISTRATION.md](PREREGISTRATION.md)). It is not a blind test: the original results had been
seen, the external test set is used a second time, and there is no version-control timestamp.

**Method.** torchxrayvision's pretrained PSPNet (code and ChestX-Det repository Apache-2.0; no
separate licence for the weights was found) segmented both lungs. Each image was cropped to the
square around them plus a 5% margin. Failed masks used the median successful training box, which
was the whole image. Training, seeds and selection rules were unchanged; thresholds, temperatures
and cutoffs were refitted on cropped internal validation.

**Mask quality.**

| Set | Failed | Failed, no pneumonia | Failed, pneumonia |
|---|---|---|---|
| Internal train | 558 of 4708 (11.9%) | 0.2% | 15.9% |
| Internal validation | 58 of 524 (11.1%) | 0.0% | 14.9% |
| Internal test | 52 of 624 (8.3%) | 0.4% | 13.1% |
| External test | 13 of 484 (2.7%) | 1.7% | 3.7% |

![Masks on training images](../results/figures/lung_masks_internal_train.png)

On 40 random images per set, reviewed by eye by a non-radiologist (an impression, not a
measurement), about a quarter of the paediatric masks looked clearly incomplete or broken up, many
of which passed the automatic rule. Only a few external ones did. Review figures for all four sets
are in `results/figures/lung_masks_*.png` ([train](../results/figures/lung_masks_internal_train.png), [validation](../results/figures/lung_masks_internal_val.png), [internal test](../results/figures/lung_masks_internal_test.png), [external test](../results/figures/lung_masks_external_test.png)). The segmenter does worse on exactly the images where
the lungs are opaque.

**Primary result: inconclusive.** External ensemble AUC went from 0.704 to 0.712, difference
+0.008 (-0.009 to +0.025).

**Secondary results** (many comparisons, none decides anything):

![Lungs-only against original](../results/figures/lung_comparison.png)

* All five seeds had slightly higher external AUC (by 0.001 to 0.013).
* The operating point moved. External ensemble sensitivity fell from 0.698 to 0.607 (73 to 95
  missed of 242) while specificity rose from 0.612 to 0.665. All five seeds lost sensitivity and
  gained specificity. For a screening tool this is the worse trade.
* Internal AUC was unchanged; internal ECE got worse (0.054 to 0.069). External ECE did not move
  clearly.
* Greying did not become safer. Ensemble internal specificity with the border greyed went from
  0.120 to 0.038, and with the centre greyed from 0.684 to 0.440. Per-seed ranges of the two arms
  overlap (centre: 0.248 to 0.709 originally, 0.167 to 0.611 after), and the intervals cover only
  test sampling, so retraining alone may explain much of this. On cropped external images the
  "border" also contains lung, so that comparison is not like for like.
* Both shift detectors separated the sites less well (features 0.944 to 0.913, brightness 0.936 to
  0.873), and fewer external images raised a warning (63.4% to 54.1%). Part of the old signal came
  from framing. The model became no better, but the warning became weaker.

**How much did the intervention change?** The crop box was the whole image for 74% of training
and 76% of internal test images, but only 4% of external test images (median area kept 67%).
Paediatric films in this dataset are already framed close to the lungs. The experiment therefore
mostly zoomed the external images and gave the models training data much like before. It is a weak
test of the shortcut idea (section 8d tries a stronger one). The framing also differs by class: in training, the whole image was kept
for 58% of images without pneumonia and 80% with it, partly through mask failures, so cropping
could introduce a new cue.

**Exploratory check, added after seeing the results** (`src/lungs_posthoc.py`):

| External, ensemble | AUC | Sensitivity | Specificity |
|---|---|---|---|
| Original models, full images | 0.704 | 0.698 | 0.612 |
| Original models, cropped images | 0.698 | 0.715 | 0.529 |
| Lungs-only models, cropped images | 0.712 | 0.607 | 0.665 |

Cropping at test time alone did not clearly change AUC (-0.005, -0.022 to +0.012) and lowered
specificity. Retraining, compared on the same crops, gave +0.013 (+0.001 to +0.026). That interval
barely excludes zero, was chosen after looking, and does not replace the pre-registered answer.

**Conclusion.** No demonstrated improvement, and no verdict on whether borders are a shortcut. A
stronger test would need an intervention that changes the training images as much as the test
images, for example tighter masks checked by someone qualified, and a fresh external set.

## 8d. Lung-masked retraining

**Why.** The crop in 8c left most training images unchanged. Here every pixel outside the lungs is
removed. Plan: [PREREGISTRATION_MASKED.md](PREREGISTRATION_MASKED.md), written before any masked
image or model existed, but after both earlier analyses had been read. The external test set is
used a third time.

**Method.** The saved masks, widened by 5 pixels; everything outside set to grey 114; no crop.
Failed masks got a template (pixels that are lung in at least half of the good training masks).
Training, seeds, selection and refitting of thresholds were unchanged. No new download.

**What the models saw.** Median visible area was 53% of the image in training and 47% on external
test. Training images without pneumonia kept 55.7%, with pneumonia 52.9%.

Failed masks and the template that replaced them:

![Failed masks](../results/figures/masked_failures.png)

Masks that passed the automatic rule but, to a non-radiologist, have clearly lost lung (hand-picked,
so this shows what can go wrong, not how often):

![Poor masks that passed](../results/figures/masked_poor_passed.png)

On external failures the template can sit over arms, background or a badly positioned film.

**Primary result: inconclusive.** External ensemble AUC 0.704 to 0.686, difference -0.017 (-0.035
to +0.001). The interval only just includes zero, and all five seeds scored lower than their
original counterparts. That leans towards harm without establishing it.

![Original, cropped and masked](../results/figures/masked_comparison.png)

**Greying.** Ensemble specificity, each model at its own threshold:

| Site | Greyed | Original | Lung crop | Lung masked |
|---|---|---|---|---|
| Internal | nothing | 0.940 | 0.927 | 0.923 |
| Internal | border | 0.120 | 0.038 | 0.577 |
| Internal | centre | 0.684 | 0.440 | 0.009 |
| External | nothing | 0.612 | 0.665 | 0.574 |
| External | border | 0.306 | 0.062 | 0.417 |
| External | centre | 0.062 | 0.079 | 0.004 |

* The pre-registered reading for the border is **partly reduced**: drop 0.346 (0.286 to 0.406),
  against 0.821 originally. Seeds gave greyed specificity 0.66, 0.60, 0.17, 0.58 and 0.63.
* The comparison is not like for like. Only 34% of the internal border region (14% externally) is
  visible image in masked inputs, so most of the grey paint lands on pixels already grey.
* The centre region is 78% visible internally, and hiding it removed nearly all specificity.
* So collapse still happens in models that never saw anything outside the widened masks. The
  original collapse is therefore not, by itself, evidence of a border shortcut. One possible reading
  is that a flat patch over lung looks to these models like opacity; this was not tested.

**A new cue.** Logistic regression on the mask shape alone, with no image intensities, reached AUC
0.884 (0.857 to 0.911) on internal test and 0.551 (0.499 to 0.601) on external test. The shape of
the segmentation depends on disease, and the template marks failures that are almost all pneumonia
(556 of 558 in training). A masked model could use this at home and lose it away. Whether these
models do was not tested.

**Other secondary results.** Internal AUC was about unchanged; internal specificity and ECE were
slightly worse. The brightness-only shift control fell from 0.936 to 0.751, expected once the
background is constant, while the feature detector stayed at 0.943. Against the lung-crop models,
masked models had lower external AUC (-0.025, -0.045 to -0.007), a secondary comparison among many.

**Conclusion.** Removing everything outside the lungs did not improve external performance, and did
not make the models robust to hidden image regions. This pipeline cannot say whether better masks
would, because the masks are weakest on diseased paediatric lungs.

## 8e. Where does the model look? (exploratory)

Added after every other result had been seen. Share of the ensemble's Grad-CAM map outside the
lungs (mask widened by 5 pixels; only images whose mask passed). The flag cutoff, 73% outside, is
the 95th percentile of internal validation.

| Set | Scored | Median attention outside lungs | Median image area outside lungs | Flagged | Wrong when flagged / not |
|---|---|---|---|---|---|
| Internal test | 472 of 624 | 45.7% | 41.5% | 8.7% | 4.9% / 4.4% |
| External test | 455 of 484 | 61.4% | 54.4% | 20.9% | 32.6% / 36.1% |

Attention falls outside the lungs about as much as the area there would predict, so it is not
concentrated on lung. It was flagged more often at the new source, but flagged images were not
wrong much more or less often. Grad-CAM here has only 4 x 4 cells, so this is a crude measure.
Images with no positive pneumonia evidence cannot be scored.
[Numbers](../results/attention.md).

## 9. What this means for deploying clinical AI in India

These are reasoned implications from one small experiment on public data from China and the USA.
No Indian data were used.

1. **Validate at every site before use.** A vendor's test score, however high, did not predict
   behaviour on another source. A district hospital with portable machines, different ages and
   different disease mix is a new site.
2. **Budget for local labels.** A few hundred labelled local films bought calibration and, on average,
   a usable sensitivity target; they did not buy specificity. Ask what specificity the workflow can bear.
3. **Set the operating point locally**, and recheck it. A threshold is a property of one
   population's scores.
4. **Do not count on uncertainty to catch errors off-site.** Measure error detection locally before
   promising clinicians that "unsure cases are flagged".
5. **Monitor incoming data in batches** (a new scanner, a software update), and treat an alarm as a
   reason to re-validate, not as a per-patient verdict.
6. **Plan radiologist capacity honestly.** Where radiologists are scarce, a safety rule that refers
   40% to 80% of cases may not be affordable. That is a deployment decision, not a footnote.
7. **Match the question to the population.** Tuberculosis and other lung disease can resemble
   pneumonia on film; this model has never been tested against them.
8. **Regulation and consent** (medical-device approval, data protection) apply before any patient
   use. This project did not study them.

## 10. Limitations and next steps

Limitations: one external source; noisy text-mined labels; "no finding" negatives only; balanced
external sets; 8 train/validation duplicates; no patient IDs; 128 px; five seeds for one
architecture; bootstrap intervals cover test sampling only; the figures were reviewed after scoring,
though no modelling choice was changed afterwards.

The retrainings (8c, 8d) reused the external test set; the crop changed most training images little, and the
masks added an outline cue and lost diseased lung in some images.

Next: a radiologist review of confident errors; a model trained only on external data as a
reference; a second external source, ideally Indian; 224 px; referral scores centred on the actual
threshold, chosen on fresh data; testing against TB and other mimics.

All figures and tables come from `results/`; see [results/tables.md](../results/tables.md) and
[results/lungs/tables.md](../results/lungs/tables.md), [results/masked/tables.md](../results/masked/tables.md).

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
