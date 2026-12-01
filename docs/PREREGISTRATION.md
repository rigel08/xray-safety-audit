# Pre-registration: do lungs-only inputs reduce the external drop?

Written 2026-11-30, **before** any lung mask was made or any lungs-only model was trained. The same
choices are in `src/config.py`. There is no version control yet, so only file dates support this.

## What was already known (this is not a blind test)

* The original models' results on both test sets had been seen. The external test set is being
  used a second time, and the idea for this experiment came from those results.
* An earlier single-source project by the same author found that greying the image border
  collapsed specificity in all five seeds.

## Primary outcome

External test ROC-AUC of the 5-model ensemble: **lungs-only minus original**, with a 95% interval
from 2000 paired stratified bootstrap resamples (both arms scored on the same resampled images).

| 95% interval of the difference | Conclusion |
|---|---|
| entirely above 0 | lung cropping improved external ranking |
| entirely below 0 | lung cropping made it worse |
| includes 0 | inconclusive |

## The one intervention

1. A pretrained lung segmentation model (torchxrayvision PSPNet) on each 128 px image, upsampled to
   its input size. Lung = probability above 0.5 for "Left Lung" or "Right Lung".
2. Crop to the square box around both lungs plus a 5% margin, resized to 128 px. Pixels inside the
   box are **not** blacked out. A crop is used rather than a lung-shaped mask because the shape of a
   mask changes with disease (opaque lung is easily missed), which would hand the model a new
   shortcut.
3. A mask **fails** if either lung covers less than 2% of the image, or both together less than 8%
   or more than 70%. A failed image uses the median box of the successful internal training masks,
   so no image is dropped and comparisons stay paired.
4. These rules are not changed after looking at masks or results. Visual review of 40 random masks
   per set only describes quality.

Training is identical to the original: same data split, seeds 0 to 4, epochs, optimiser and
selection rule. Thresholds, temperature and warning cutoffs are refitted on lungs-only internal
validation.

## Secondary outcomes (reported, no single one decides)

Single-model and per-seed external AUC; internal AUC; sensitivity and specificity at each arm's own
internal threshold; ECE with and without temperature scaling; shift-detection AUROC for the feature
detector and the brightness control; specificity and AUC with the border or an equal-area central
square greyed.

## Limits fixed in advance

A change in results could come from removing borders and markers, from the change of scale and
framing, or from segmentation quality differing between children and adults. This design does not
separate them. No adaptation experiments are repeated.
