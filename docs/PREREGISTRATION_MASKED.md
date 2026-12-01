# Pre-registration: lung-masked inputs

Written 2026-11-30, **before** any masked image was built or any masked model was trained. The same
choices are in `src/config.py`. There is no version control, so only file dates support this.

## What was already known (this is far from a blind test)

* The original models' results, including the greying test, had been seen.
* The lung-crop experiment ([PREREGISTRATION.md](PREREGISTRATION.md)) had been run and read. Its
  primary result was inconclusive, and its crop left 74% of training images unchanged. That is why
  this experiment exists.
* The lung masks had been made and 40 per set had been looked at. About a quarter of the paediatric
  ones looked incomplete to a non-radiologist, and masks failed far more often with pneumonia.
* The external test set is now being used a **third** time.

## Primary outcome

External test ROC-AUC of the 5-model ensemble: **lung-masked minus original**, with a 95% interval
from 2000 paired stratified bootstrap resamples.

| 95% interval of the difference | Conclusion |
|---|---|
| entirely above 0 | lung masking improved external ranking |
| entirely below 0 | lung masking made it worse |
| includes 0 | inconclusive |

## The one intervention

1. The saved PSPNet masks (union of both lungs, 128 px, probability above 0.5). No new
   segmentation and no new download.
2. Dilate by **5 pixels** with a square 11 x 11 window (about 4% of the image width). Chosen now,
   not tuned.
3. Set every pixel outside the dilated mask to the constant grey value **114** (about the ImageNet
   mean, so close to zero after normalisation). No cropping or rescaling.
4. Failed masks (the same rule and flags as before) get a **template mask**: the pixels that are
   lung in at least half of the successful internal training masks, dilated the same way. No image
   is dropped, and no failed image is passed through unmasked.
5. Nothing above changes after seeing images or results.

Training is identical to the original: same split, seeds 0 to 4, epochs, optimiser, augmentation
and selection rule. Thresholds, temperatures and warning cutoffs are refitted on masked internal
validation.

## Key secondary question: does specificity still collapse when greyed?

The earlier border and central-square greying, at each arm's own threshold. For the masked
ensemble on **internal test**, with drop = specificity ungreyed minus specificity with the border
greyed (the original ensemble's drop was 0.82):

| Drop | Reading |
|---|---|
| 0.50 or more | still collapses |
| 0.10 or less | no longer collapses |
| in between | partly reduced |

This test is weaker for masked images: greying a pixel that is already constant changes almost
nothing. The share of each greyed region that is actually visible lung is reported beside the
result.

## Other secondary outcomes (reported, none decides anything)

* Single-model and per-seed AUC, internal AUC, sensitivity, specificity, ECE, shift detection
  (feature and brightness control), centre greying, external greying.
* Lung-masked against lung-cropped, same metrics.
* Share of pixels left visible, by set and class.
* **Outline-only control:** logistic regression (scikit-learn defaults) on the dilated mask alone,
  averaged down to 32 x 32, fitted on internal training data. Its AUC shows how much the mask shape
  by itself predicts the label. This includes the template used for failed masks.
* Mask-failure figures.

## Limits fixed in advance

Masking removes everything outside the lungs but adds a new feature, the outline, which depends on
segmentation quality, and so on disease and age. Poor masks can also hide diseased lung. A change
in results cannot be assigned to one of these. No adaptation experiments are repeated.
