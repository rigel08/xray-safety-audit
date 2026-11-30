"""Two checks added AFTER the lungs-only results were seen. Not pre-registered: exploratory only.

    python -m src.lungs_posthoc     # -> results/lungs/posthoc.json

1. How much did the crop actually change each set of images?
2. Score the ORIGINAL models on the cropped images (no retraining), to separate the effect of
   cropping at test time from the effect of training on crops.
"""
import json

import numpy as np

from src import config
from src.engine import predict
from src.lungs_eval import arm_scores, paired
from src.lungs_train import load_lungs
from src.masks import LUNG_DIR, RESULTS
from src.metrics import auc, log_odds, operating_point, pick_threshold
from src.model import get_device, load_model
from src.predict import EVAL_SETS, load_eval_sets, load_predictions
from src.train import checkpoint_path
from src.uncertainty import pooled_log_odds

SITES = ("internal_test", "external_test")


def framing() -> dict:
    """Share of images whose crop box was the whole frame, and the median share of area kept."""
    out = {}
    for name in ("internal_train", *EVAL_SETS):
        with np.load(LUNG_DIR / f"{name}.npz") as npz:
            side, labels = npz["boxes"][:, 2], npz["labels"]
        whole = side >= 1.0 - 1e-9
        out[name] = {"images": len(side),
                     "whole_frame_fraction": float(whole.mean()),
                     "whole_frame_negative": float(whole[labels == 0].mean()),
                     "whole_frame_pneumonia": float(whole[labels == 1].mean()),
                     "median_area_kept": float(np.median(side ** 2))}
    return out


def main():
    device = get_device()
    original = load_predictions()
    with np.load(RESULTS / "predictions.npz") as npz:
        lungs = {name: {"member_logits": npz[f"{name}/member_logits"]} for name in EVAL_SETS}
    full = load_eval_sets()
    cropped = {name: load_lungs(name)[0] for name in EVAL_SETS}
    for name in EVAL_SETS:
        assert np.array_equal(load_lungs(name)[1], full[name].labels), "same images, same order"

    members = [load_model(checkpoint_path(s), device) for s in config.ENSEMBLE_SEEDS]
    crossed = {name: {"member_logits": np.stack([predict(m, cropped[name], device)[0]
                                                 for m in members])} for name in EVAL_SETS}

    scores = {"original_on_full": arm_scores(original)["ensemble"],
              "original_on_crops": arm_scores(crossed)["ensemble"],
              "lungs_on_crops": arm_scores(lungs)["ensemble"]}
    y_val = original["internal_val"]["labels"]
    # The original models keep the threshold chosen on their own full-frame validation images.
    thresholds = {k: pick_threshold(y_val, scores[k]["internal_val"], config.TARGET_SENSITIVITY)
                  for k in ("original_on_full", "lungs_on_crops")}
    thresholds["original_on_crops"] = thresholds["original_on_full"]

    results = {"note": "added after seeing the pre-registered results; exploratory",
               "framing": framing(), "ensemble": {}}
    for site in SITES:
        y = original[site]["labels"]

        def statistic(key, metric, site=site, y=y):
            z = scores[key][site]
            if metric == "auc":
                return lambda i: auc(y[i], z[i])
            return lambda i: operating_point(y[i], z[i], thresholds[key])[metric]

        entry = {}
        for metric in ("auc", "sensitivity", "specificity"):
            test_time = paired(y, statistic("original_on_full", metric),
                               statistic("original_on_crops", metric))
            retrain = paired(y, statistic("original_on_crops", metric),
                             statistic("lungs_on_crops", metric))
            entry[metric] = {
                "original_on_full": test_time["original"],
                "original_on_crops": test_time["lungs"],
                "lungs_on_crops": retrain["lungs"],
                "crop_at_test_time": {k: test_time[k] for k in ("difference", "ci95")},
                "then_retraining": {k: retrain[k] for k in ("difference", "ci95")}}
        results["ensemble"][site] = entry
    (RESULTS / "posthoc.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
