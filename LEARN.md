# Learn this project

Read the code in this order. Each stop says what to look for, explains any new idea **once**, and
says why each choice was made and what would break if you changed it. At the end are exercises with
the results you should get.

## 0. The one-paragraph version

A model can score 0.99 on a test set from its own hospital and still be unsafe elsewhere, because
that test set shares everything with the training data: patients, scanner, preprocessing, labelling
habits. This project trains on one source, freezes every decision rule, then asks five questions at
a second source: Does it still discriminate? Are its probabilities honest? Does it know when it is
unsure? Can it notice the data are unfamiliar? How many local labels fix it?

## 1. `src/config.py`: decisions before data

Read this first. Every number that could change a result is here and was set before any test set
was scored. If you tune one of these after looking at test results, the test set has become a
validation set and your reported number is optimistic.

| Choice | Why | If you change it |
|---|---|---|
| `IMAGE_SIZE = 128` | ChestMNIST at 224 px needs about 5.6 GB of memory; this Mac has 8 GB | 224 keeps finer detail but needs a bigger machine; results are not comparable with these |
| 1 negative per positive (external) | 50% prevalence is easy to read and close to internal test (62.5%) | Accuracy, PPV and calibration move with prevalence; sensitivity, specificity and AUC do not in expectation |
| `PRIMARY_UNCERTAINTY`, `PRIMARY_SHIFT_SCORE` | Named in advance so the headline is not "whichever won on test" | Picking the winner afterwards overstates how well your method will do next time |

## 2. `src/download.py` and `src/data.py`: the two hospitals

**Distribution shift** means the data you meet differ from the data you trained on. It comes in
kinds, and this project has all of them at once:

* **Covariate shift:** the images look different (mostly adults vs young children, different machines,
  exposure, cropping).
* **Label (prevalence) shift:** the disease is more or less common.
* **Concept shift:** the label itself means something different. Internal labels were graded by
  physicians reading the film; NIH labels were **text-mined** from radiology reports by software, so
  a share of them are wrong, and "pneumonia" often appears alongside other findings.

So a drop at the external site is a **stress test**, not a clean measurement of any one cause.

Things to notice in the code:

* `chest_label_names()` reads the pneumonia column from `medmnist.INFO` and fails loudly if it is
  not the column in the config. A wrong index would silently evaluate a different disease.
* `read_rows()` streams one array out of a zip file, so 1.3 GB never has to sit in memory.
* External **pool** comes from NIH's train split and external **test** from its test split. The
  pool is the only place adaptation may take labels from.
* The duplicate check hashes every image and counts exact repeats across split boundaries. It
  cannot find the same **patient** photographed twice, because the files carry no patient IDs.

| Choice | Why | If you change it |
|---|---|---|
| Negatives are "no finding" only | The task asked is pneumonia vs normal, matching training | Including other diseases as negatives is more realistic and much harder |
| Fixed `DATA_SEED` | The same negatives are drawn every run | Each run would score a slightly different test set |

## 3. `src/model.py`: ResNet18 with three changes

* **Dropout** randomly zeroes parts of the network during training. `Dropout2d` zeroes whole
  channels, because neighbouring pixels in a feature map carry nearly the same information.
* **Two output logits** instead of one. The probabilities are mathematically the same
  (`softmax` of two = `sigmoid` of their difference), but the energy score needs two.
* `features()` exposes the 512 numbers before the last layer, used for shift detection.

**What breaks:** `enable_mc_dropout` exists because `model.train()` would also switch BatchNorm to
training behaviour: each prediction would depend on the other images in its batch, and the stored
statistics would be overwritten.

## 4. `src/engine.py` and `src/train.py`: training

| Choice | Why | If you change it |
|---|---|---|
| Unweighted cross-entropy (Level 1 used `pos_weight`) | Log loss is a **proper scoring rule**: it is minimised by honest probabilities. Weighting shifts every predicted log-odds by about `log(weight)` | With `pos_weight` the probabilities would be calibrated for a different class mix, and temperature scaling could not undo a shift |
| Best epoch by validation **loss** | Validation AUC sits near 0.999, so picking by AUC is close to picking at random | Selecting by AUC may keep a more over-confident epoch |
| Augmentation on the GPU, seeded on the CPU | Fast, and one seed gives the same augmentations everywhere | A horizontal flip would teach the model that hearts can be on either side |
| Seeds 0 to 4, baseline = seed 0 | Declared in advance | Choosing the "best seed" by external score is test-set tuning |

Seeds are fixed, but some GPU kernels on Apple's MPS backend are not bit-for-bit deterministic, so
a re-run can differ in the last decimals or more.

## 5. `src/metrics.py`: how performance is measured

* **Threshold.** `pick_threshold` returns the highest cut-off that still catches 95% of validation
  pneumonia. It is a property of the validation scores, and nothing guarantees it keeps 95% on any
  other data. That is the thing this project tests.
* **Stratified bootstrap.** Resample each class with replacement, recompute the metric, and take
  the middle 95%. Class counts stay fixed because we chose them. The interval covers sampling
  noise in the test set only. It does not cover training randomness (see the five-seed table),
  label errors, or a different hospital.
* **Calibration.** A model is calibrated if, among images it gives 0.8, about 80% have pneumonia.
  Calibration is separate from discrimination: multiplying every log-odds by 10 leaves AUC
  unchanged and ruins calibration.
* **Reliability diagram:** predicted probability (x) against observed frequency (y) in bins. On the
  diagonal is perfect; below it, the model over-states the risk.
* **ECE (expected calibration error):** the average distance from the diagonal, weighted by how
  many images fall in each bin. Here it is computed on P(pneumonia). Weaknesses: it depends on the
  number of bins, it is biased upward on small samples, and a useless model that always predicts
  the base rate scores 0.
* **Brier score:** mean squared error of the probability. It rewards calibration **and**
  discrimination, so it catches what ECE misses. **Log loss** does the same and punishes confident
  mistakes much harder.

## 6. `src/calibration.py`: fixing probabilities after training

* **Temperature scaling:** divide every log-odds by one number `T`, fitted on validation data.
  `T > 1` softens. It cannot change any ranking, so AUC is untouched.
* **Platt scaling:** `a * z + b`. The extra intercept `b` moves all probabilities up or down,
  which is what a change in prevalence needs. `tests/test_core.py` demonstrates a case where
  temperature fails and Platt succeeds.

**What breaks:** a calibration map learned on one distribution has no guarantee on another. If the
validation data are easy and the new data are hard, `T` is too small.

## 7. `src/evaluate.py`: external validation

Follow the order: fit on internal validation, freeze, score both test sets. Then look at:

* `drop_intervals`: the two test sets are different patients, so they are resampled
  independently.
* `descriptive_external_threshold_for_target`: uses external test labels to ask whether a better
  threshold alone would rescue the model. It explains the failure and is never used to decide
  anything.
* The five-seed table. **Underspecification** is when models that look equivalent on internal
  validation behave differently elsewhere, because the training data never forced them to agree.
* **Prevalence:** with fixed sensitivity and specificity, precision (PPV) falls as the disease gets
  rarer. A test set at 50% prevalence flatters PPV compared with real screening.

## 8. `src/uncertainty.py` and `src/uncertainty_eval.py`: knowing what it does not know

* **Aleatoric** uncertainty is ambiguity in the image itself; **epistemic** uncertainty is
  ignorance of the model, in principle reducible with more data.
* **Deep ensemble:** train the same recipe with several seeds and average the probabilities.
  Members land in different solutions and disagree more where the data did not pin them down.
* **MC dropout:** keep dropout on at prediction time and average many passes. One trained model
  instead of five, and usually a weaker spread.
* **Entropy** of the averaged prediction measures total uncertainty. **Mutual information** is that
  entropy minus the average entropy of each member: it is large only when members disagree.
* **Error-detection AUROC:** can the score rank wrong predictions above right ones? 0.5 is useless.
* **Selective prediction:** the model decides the cases it is confident about and refers the rest.
  **Coverage** is the share it decides. Two different "sensitivities" come out of this, and mixing
  them up is a classic mistake:
  * *on kept cases:* how good the model is on what it decided;
  * *system:* assumes the radiologist catches every referred pneumonia. It rises with referral even
    if you refer at random, so always compare with the random-referral line.
* **Deployable vs descriptive.** "Refer 10% of internal validation" is a rule you could set before
  seeing the new hospital. "We needed N referrals to reach 0.95" is read off the answers
  afterwards.

**What breaks:** `confidence_order` breaks ties at random. The external file lists images in an
order related to their class; breaking ties by position would leak labels into the curve.

## 9. `src/ood.py` and `src/shift_eval.py`: noticing a new hospital

An **out-of-distribution (OOD) score** says how unlike the training data an input is. It needs no
labels.

* **Max softmax:** low confidence means unfamiliar. Fails when a network is confidently wrong.
* **Energy:** `-log(e^l0 + e^l1)`, using the size of the logits that softmax throws away.
* **Mahalanobis distance:** how far an image's 512 features are from the nearest class cloud of the
  training data, measured in units of that cloud's spread. **Ledoit-Wolf shrinkage** stabilises the
  512 x 512 covariance estimated from a few thousand images.
* **Control:** the same distance on seven brightness statistics. If this detects the new site well,
  then "shift detection" may be noticing exposure and preprocessing, not anything medical.
* **Warning cutoff:** the 95th percentile on internal validation, so about 5% false alarms on
  familiar data by design. Check how close internal **test** comes to 5%.
* **Batch monitoring:** averaging over many images is far more sensitive than judging one.

A detector tells you an image is **different**, never that the prediction is **wrong**.

## 10. `src/adapt.py`: spending local labels

* **No adaptation:** the baseline.
* **AdaBN:** BatchNorm layers store the mean and variance of training features. Recompute them from
  unlabelled images of the new site. No labels, no gradient steps.
* **Recalibrate only:** keep the weights, refit threshold and Platt on N labels. Cheap and easy to
  validate. Cannot change AUC.
* **Fine-tune:** continue training on N labels with a small learning rate and BatchNorm statistics
  frozen (50 images cannot estimate them).
* **Cross-fitting:** the threshold for a fine-tuned model comes from predictions on images that
  copy did not train on (5 folds). Choosing it on the training images would give a threshold that
  looks perfect and fails.
* **Nested subsets:** each draw's 50 images are inside its 200, so the learning curve changes only
  the number of labels.
* **Forgetting:** every adapted model is also re-scored internally.

## 11. `api/app.py`: from analysis to a service

It returns the flag together with the reasons to distrust it. Referral triggers on uncertainty
**or** a shift warning, because calibrated confidence means nothing on unfamiliar input. All cut-offs
are loaded from a bundle fitted on internal data. It reads PNG or JPEG, not DICOM.

## 12. `tests/test_core.py`

Each test builds synthetic data where the right answer is known (for example: scale the log-odds by
3 and check that temperature scaling returns 3). Run `python -m pytest -q`. If you change the
metrics code, these tell you whether the report can still be trusted.

## 13. What the real run showed (read after predicting)

* Ranking collapsed (AUC 0.991 to 0.682), so no threshold could repair the single model.
* Temperature scaling learned at home did nothing useful away.
* Uncertainty rose at the new site but stopped pointing at the errors (0.824 to 0.561).
* The shift detector worked about as well as a brightness-only control. That is why the control is
  there.
* Labels fixed calibration and sensitivity; specificity stayed poor.

## 14. `src/greying.py` and the lungs-only plan

* **Occlusion by region:** hide part of the input and watch the metrics. Border and centre have
  equal area, which is the control: without it, "hiding the border hurts" cannot be told apart from
  "hiding half of anything hurts". Here both hurt.
* **Read AUC and specificity together.** AUC stayed at 0.964 with the border greyed while
  specificity fell to 0.120: the ranking mostly survived, but every score slid past the threshold.
* **Pre-registration:** write the outcome and decision rule before seeing results
  (`PREREGISTRATION.md`), so you cannot pick the kindest metric afterwards. It also records what
  you had already seen.
* **Why a crop and not a black mask:** a mask's outline changes when diseased lung is missed by the
  segmenter, so the outline itself could reveal the label.
* **Paired bootstrap** (`src/lungs_eval.py`): score both models on the same resampled patients and
  take the difference. The shared "hard patients" cancel, giving a tighter interval than comparing
  two separate intervals.
* **The result** (`results/lungs/tables.md`): external ensemble AUC 0.704 to 0.712, difference
  +0.008 (-0.009 to +0.025). The interval includes zero, so it is **inconclusive**. That is not the
  same as "no effect": it means this data cannot tell a small gain from a small loss.
* **Same AUC, different operating point:** external sensitivity fell 0.698 to 0.607 while
  specificity rose. Always report both beside AUC.
* **Check the dose of an intervention.** The crop kept the whole image for 74% of training images
  but only 4% of external ones. A treatment that barely happens cannot test much. Next time, look at
  how much the training data changes before freezing the plan.
* **A preprocessing step can fail unevenly:** masks failed on 15.9% of pneumonia and 0.2% of other
  training images. Anything that depends on the label can become a new shortcut.
* **Post-hoc analysis** (`src/lungs_posthoc.py`): useful for forming the next question, labelled as
  such, and never allowed to overwrite the pre-registered answer.

### `src/masked.py` and `src/masked_eval.py`: the lung-masked run

* **Dilation** grows a mask by some pixels, so lung edges are not shaved off. The radius was fixed
  before building anything; choosing it from results would be tuning on the test set.
* **Template fallback:** passing failed images through unmasked would have told the model "full
  image means probably pneumonia". The template avoids that, but its fixed shape is still a cue.
* **Control for what your fix introduces:** logistic regression on the mask shape alone scored
  0.884 internally. If a model with no image intensities does that well, the outline leaks the label.
* **An occlusion test needs something to occlude.** After masking, only about a third of the border
  held image, so "less collapse" there was partly automatic. The centre test showed the collapse
  was still there (0.009).
* **Result:** external AUC -0.017 (-0.035 to +0.001), inconclusive. Report it as that, even though
  all five seeds fell.
* **Try it:** change `MASKED_DILATION` in a copy of the project and predict what happens to the
  outline-only AUC before running. Do not report it as a result on this test set.

## 15. Exercises

Save each snippet as `scratch.py` in the project folder and run `python scratch.py` with the venv
active (run the pipeline first). They read cached outputs and finish in seconds. These look at test
results **to teach you**; anything you decided from them could not be reported as a test result
again. Numbers that use the Mac GPU (exercises 3 and 4) may differ slightly in the last digits.

### Exercise 1: move the sensitivity target

Choose thresholds on internal validation for targets 0.90, 0.95 and 0.99.

**Predict first:** Will asking for 0.99 at home give 0.99 away?

```python
from src.metrics import operating_point, pick_threshold
from src.predict import load_predictions, system_log_odds

preds = load_predictions()
z = system_log_odds(preds)["ensemble"]
for target in (0.90, 0.95, 0.99):
    t = pick_threshold(preds["internal_val"]["labels"], z["internal_val"], target)
    for site in ("internal_test", "external_test"):
        r = operating_point(preds[site]["labels"], z[site], t)
        print(f"target {target:.2f}  {site:13s}  sens {r['sensitivity']:.3f}  "
              f"spec {r['specificity']:.3f}  missed {r['fn']}  false alarms {r['fp']}")
```

You should see:

```text
target 0.90  internal_test  sens 0.964  spec 0.957  missed 14  false alarms 10
target 0.90  external_test  sens 0.595  spec 0.678  missed 98  false alarms 78
target 0.95  internal_test  sens 0.979  spec 0.940  missed 8  false alarms 14
target 0.95  external_test  sens 0.698  spec 0.612  missed 73  false alarms 94
target 0.99  internal_test  sens 0.997  spec 0.799  missed 1  false alarms 47
target 0.99  external_test  sens 0.897  spec 0.347  missed 25  false alarms 158
```

Even the 0.99 target gives only 0.897 outside, at a specificity of 0.347. The threshold only slides
along a curve; it cannot improve the curve.

### Exercise 2: how many ensemble members?

Recompute with 1, 2, 3 and 5 members.

**Predict first:** Which improves more with more members: internal AUC, external AUC or external calibration?

```python
from src.metrics import auc, ece, log_odds, sigmoid
from src.predict import load_predictions
from src.uncertainty import binary_entropy, pooled_log_odds

preds = load_predictions()
for k in (1, 2, 3, 5):
    for site in ("internal_test", "external_test"):
        y = preds[site]["labels"]
        z = pooled_log_odds(log_odds(preds[site]["member_logits"][:k]))
        p = sigmoid(z)
        print(f"{k} members  {site:13s}  AUC {auc(y, z):.3f}  ECE {ece(y, p):.3f}  "
              f"mean entropy {binary_entropy(p).mean():.3f}")
```

You should see:

```text
1 members  internal_test  AUC 0.991  ECE 0.046  mean entropy 0.064
1 members  external_test  AUC 0.682  ECE 0.267  mean entropy 0.208
2 members  internal_test  AUC 0.992  ECE 0.050  mean entropy 0.079
2 members  external_test  AUC 0.700  ECE 0.265  mean entropy 0.238
3 members  internal_test  AUC 0.992  ECE 0.055  mean entropy 0.084
3 members  external_test  AUC 0.699  ECE 0.262  mean entropy 0.234
5 members  internal_test  AUC 0.992  ECE 0.054  mean entropy 0.092
5 members  external_test  AUC 0.704  ECE 0.252  mean entropy 0.257
```

Gains are small. Averaging raises entropy, which slightly *worsens* internal ECE and slightly helps
external ECE. Five members cost five times the compute for about 0.02 of external AUC.

### Exercise 3: why not just call `model.train()` for MC dropout?

Score one image next to two different sets of neighbours, with dropout switched off so only BatchNorm differs.

**Predict first:** Can the answer for one patient depend on who else is in the batch?

```python
import torch

from src.data import load_internal
from src.engine import to_input
from src.model import load_model
from src.train import checkpoint_path

images = torch.from_numpy(load_internal("test").images)
batch_a = images[:32]
batch_b = torch.cat([images[:1], images[-31:]])  # same first image, different neighbours
model = load_model(checkpoint_path(0), torch.device("cpu"))
for mode in ("eval", "train"):
    model.train(mode == "train")
    for m in model.modules():  # switch dropout off so that only BatchNorm differs
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            m.eval()
    before = model.stem[1].running_mean.clone()
    with torch.no_grad():
        a, b = model(to_input(batch_a))[0], model(to_input(batch_b))[0]
    za, zb = (a[1] - a[0]).item(), (b[1] - b[0]).item()
    print(f"{mode:5s} mode: log-odds of image 0 = {za:.3f} in batch A, {zb:.3f} in batch B")
    change = (model.stem[1].running_mean - before).abs().max().item()
    print(f"      stored BatchNorm mean changed by {change:.5f}")
```

You should see:

```text
eval  mode: log-odds of image 0 = 6.838 in batch A, 6.838 in batch B
      stored BatchNorm mean changed by 0.00000
train mode: log-odds of image 0 = 6.535 in batch A, 9.374 in batch B
      stored BatchNorm mean changed by 0.07821
```

In train mode it does, and the model's stored statistics are silently overwritten. This is why
`enable_mc_dropout` turns on only the dropout layers.

### Exercise 4: calibrate with a few local labels

Fit temperature and Platt scaling on 50 and 200 external pool images.

**Predict first:** How different will the external temperature be from the internal one (1.26)?

```python
from src.adapt import labelled_subset
from src.calibration import fit_platt, fit_temperature
from src.data import load_external
from src.engine import predict
from src.metrics import ece, log_odds, sigmoid
from src.model import get_device, load_model
from src.predict import load_predictions, system_log_odds
from src.train import checkpoint_path

device = get_device()
model = load_model(checkpoint_path(0), device)
pool = load_external("pool")
preds = load_predictions()
systems = system_log_odds(preds)["baseline"]
y_val, y_test = preds["internal_val"]["labels"], preds["external_test"]["labels"]
z_test = systems["external_test"]
T_int = fit_temperature(y_val, systems["internal_val"])
print(f"no scaling                     ECE {ece(y_test, sigmoid(z_test)):.3f}")
print(f"T fitted internally  (T={T_int:.2f})  ECE {ece(y_test, sigmoid(z_test / T_int)):.3f}")
for n in (50, 200):
    index = labelled_subset(pool.labels, n, draw=0)
    z = log_odds(predict(model, pool.images[index], device)[0])
    T = fit_temperature(pool.labels[index], z)
    a, b = fit_platt(pool.labels[index], z)
    print(f"T from {n:3d} external   (T={T:.2f})  ECE {ece(y_test, sigmoid(z_test / T)):.3f}")
    print(f"Platt from {n:3d} external (a={a:.2f}, b={b:.2f})  "
          f"ECE {ece(y_test, sigmoid(a * z_test + b)):.3f}")
```

You should see:

```text
no scaling                     ECE 0.267
T fitted internally  (T=1.26)  ECE 0.254
T from  50 external   (T=10.64)  ECE 0.073
Platt from  50 external (a=0.14, b=-0.44)  ECE 0.070
T from 200 external   (T=8.48)  ECE 0.076
Platt from 200 external (a=0.15, b=-0.40)  ECE 0.068
```

The new site needs a temperature around 8 to 11: the model's log-odds are far too large there. This
is one random draw; try `draw=1` to `4`. Then ask what a calibrated model with AUC 0.68 is worth:
it is honest, and it mostly says "not sure".

### Exercise 5: how eager should the shift warning be?

Move the warning percentile.

**Predict first:** What do you pay on familiar images to catch more unfamiliar ones?

```python
import numpy as np

from src.predict import load_predictions

preds = load_predictions()
for q in (90, 95, 99):
    cut = np.percentile(preds["internal_val"]["mahalanobis"], q)
    inside = (preds["internal_test"]["mahalanobis"] > cut).mean()
    outside = (preds["external_test"]["mahalanobis"] > cut).mean()
    print(f"percentile {q}: warns on {inside:.1%} of internal test, {outside:.1%} of external test")
```

You should see:

```text
percentile 90: warns on 10.1% of internal test, 81.2% of external test
percentile 95: warns on 5.3% of internal test, 63.4% of external test
percentile 99: warns on 1.4% of internal test, 36.4% of external test
```

Internal false alarms track `100 - percentile` closely, so the calibration of the *warning* held on
internal test. How many external images you catch depends heavily on the choice.
