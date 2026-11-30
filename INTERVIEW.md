# Interview preparation

Say each answer aloud in your own words. If a follow-up would catch you out, reread that file.

### 1. Walk me through the project.

I trained a pneumonia classifier on children's X-rays from one hospital, froze every decision rule,
and tested it on NIH X-rays. AUC went from 0.991 to 0.682 and missed pneumonia from 6 of 390 to 65
of 242. Then I checked whether calibration, uncertainty, referral, shift detection or local labels
would have protected a user. Mostly they helped only partly, and I measured how much.

### 2. Why did performance drop?

I cannot attribute it. Age group, hospital, equipment, preprocessing and the definition of the label
all changed together, and NIH labels are text-mined and noisy. A brightness-only detector separates
the sources with AUROC 0.936, so the images differ even before anatomy. To separate causes I would
need a second site that differs in one thing, such as adults graded by the same radiologists.

### 3. How did you choose the threshold, and why not 0.5?

The highest threshold that keeps sensitivity at 0.95 or more on internal validation, because a miss
costs more than a false alarm. It came out at 0.75 for the single model and 0.83 for the ensemble.
On external data it gave 0.731 sensitivity for the single model. Rescuing 0.95 after the fact would
have meant a specificity of 0.236, so the threshold was not the only problem.

### 4. What is calibration, and what happened to yours?

Among images given probability p, about a fraction p should be positive. Internal ECE was 0.046,
external 0.267. Temperature scaling fitted at home (T = 1.26) moved it only to 0.254. With 200
local labels the fitted temperature was about 8 and ECE about 0.07 on one draw. Limits of ECE: it
depends on binning, and a constant base-rate prediction scores zero, so I report Brier and log loss
too.

### 5. Why can temperature scaling not change AUC, and when does it fail?

Dividing every log-odds by a positive number keeps their order, and AUC depends only on order. It
fails when the new data need a different temperature or an offset, which a change in prevalence
needs. For my ensemble the internal temperature was 0.87, which sharpened probabilities that were
already over-confident externally, so ECE got worse.

### 6. Compare deep ensembles and MC dropout.

An ensemble trains several models from different seeds; MC dropout samples one model with dropout
on. Ensembles cost more training and usually explore more different solutions. Here they were close:
external AUC 0.704 against 0.689, error detection 0.561 against 0.545. One catch: dropout must be on
while BatchNorm stays in evaluation mode, or predictions depend on batch neighbours.

### 7. Does uncertainty make the model safe?

Not by itself. Uncertainty was higher at the new site, but ranked errors at only 0.561 AUROC. The
preset referral rule sent 46.5% of external cases to a radiologist; kept sensitivity was 0.966 but
specificity 0.321. Of 259 kept cases it flagged 218. The cause is that entropy peaks at probability
0.5 while my threshold is 0.83, so referral removed many would-be negatives. I would test a score
centred on the threshold, but on fresh data, because closeness-to-threshold did worse here.

### 8. What is the difference between your two "system sensitivity" numbers?

Sensitivity on kept cases measures the model's own decisions. System sensitivity assumes the
radiologist catches every referred case, so it rises even under random referral: at 46.5% random
referral I would expect about 0.838, against 0.979 observed. It is also a best case, since
radiologists miss things.

### 9. Your shift detector has AUROC 0.944. Impressed?

Less than it sounds. Seven brightness statistics reach 0.936, so much of the signal may be exposure
or processing. Warned and unwarned external images had about the same accuracy (0.651 and 0.661), so
it says "unfamiliar", not "wrong". It is useful for batch monitoring, where AUROC reached 1.000 with
batches of 20.

### 10. How many labels would you ask a new hospital for?

For calibration and the sensitivity target, a few hundred as a start and about a thousand for
stability: with recalibration, 3 of 5 draws reached 0.95 at 200 labels and 5 of 5 at 1000. With 50,
sensitivity ranged from 0.773 to 0.992. Fine-tuning raised AUC to 0.762 at 1000, but specificity
stayed about 0.25, so I would not deploy it. My answer would be that this model is not ready, and
that labels alone had not fixed it.

### 11. Did you check for shortcut learning?

I greyed a border of about half the image and, separately, a central square of equal area. With the
border greyed, internal specificity fell from 0.940 to 0.120 while AUC only went from 0.992 to
0.964. Centre greying hurt too, so I call it fragility, not a proven shortcut. I then
pre-registered a lungs-only retraining. External AUC went from 0.704 to 0.712, difference +0.008
with an interval of -0.009 to +0.025: inconclusive. Sensitivity fell to 0.607 and greying did not
get safer. I also found my crop kept the whole image for 74% of training images, so it was a weak
test, and I cannot say borders are harmless.

**And masking instead of cropping?** I pre-registered a second run that blanked everything outside
a widened lung mask. External AUC changed by -0.017, interval -0.035 to +0.001: inconclusive.
Border-greying specificity rose from 0.12 to 0.58, but only a third of the border still held image,
and greying the centre dropped specificity to 0.009. So the collapse was not solved.

**What new problem did masking create?** The outline. Mask shape alone predicted pneumonia with AUC
0.884 at home and 0.551 away, because segmentation fails more on diseased lungs.

**If asked about the +0.013 you found:** it compares the new and old models on the same crops, and
its interval is +0.001 to +0.026. I added it after seeing the results, so it is a lead to test on
fresh data, not a finding.

**If asked what you would change:** measure how much the intervention alters the training images
first, check mask quality by class, and use an external set I have not already looked at.

### 12. What is pre-registration, and was yours airtight?

Fixing the primary outcome, the intervention and the decision rule before seeing results. Mine is
external AUC of the ensemble, lungs-only minus original, with a paired interval. It is not
airtight: I had already seen the original external results, there is no version-control timestamp,
and the same test set is being reused.

## Follow-ups to be ready for

* **Why unweighted loss when classes are 3:1?** To keep probabilities meaningful; the threshold
  handles the error trade-off.
* **What would you do differently?** Radiologist review of confident errors, a model trained only on
  external data as a reference, a second external site, higher resolution.
* **What do your confidence intervals leave out?** Training randomness, label error, other sites.
* **Any leakage?** 8 identical images across internal train and validation; none touching test.
  Patient overlap cannot be checked.
* **Did you use help?** Be honest: you built it with an AI coding assistant, and you can explain,
  rerun and change it. Make that true by doing the exercises in LEARN.md first.
