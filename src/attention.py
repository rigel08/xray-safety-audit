"""Where do the original models look? Grad-CAM attention outside the lungs.

    python -m src.attention     # -> results/attention.json and a table in results/attention.md

EXPLORATORY: designed after every other result had been seen. Needs the masks from src.masks.
Only images whose lung mask passed the automatic rule are scored. The flag cutoff comes from
internal validation.
"""
import json

import numpy as np

from src import config
from src.gradcam import grad_cam, outside_share
from src.lungs import dilate
from src.masks import LUNG_DIR
from src.metrics import log_odds
from src.model import get_device, load_model
from src.predict import EVAL_SETS, load_eval_sets, load_predictions
from src.train import checkpoint_path
from src.uncertainty import pooled_log_odds

OUTPUT = config.RESULTS_DIR / "attention.json"


def lung_masks(name: str):
    """(dilated lung masks, mask-ok flags) for one set."""
    with np.load(LUNG_DIR / f"{name}.npz") as npz:
        return dilate(npz["masks"].any(axis=1)), npz["ok"]


def main():
    device = get_device()
    models = [load_model(checkpoint_path(s), device) for s in config.ENSEMBLE_SEEDS]
    sets, preds = load_eval_sets(), load_predictions()
    threshold = json.loads((config.RESULTS_DIR / "external_validation.json").read_text()
                           )["systems"]["ensemble"]["threshold_log_odds"]
    results = {"note": "exploratory, designed after the other results were seen",
               "flag_percentile": config.ATTENTION_FLAG_PERCENTILE, "sets": {}}
    cutoff = None
    for name in EVAL_SETS:  # internal_val first: it fixes the cutoff
        masks, ok = lung_masks(name)
        cams = grad_cam(models, sets[name].images, device)
        share = outside_share(cams, masks)
        scored = ok & ~np.isnan(share)
        if cutoff is None:
            cutoff = float(np.percentile(share[scored], config.ATTENTION_FLAG_PERCENTILE))
            results["flag_cutoff"] = cutoff
        labels = sets[name].labels
        z = pooled_log_odds(log_odds(preds[name]["member_logits"]))
        wrong = (z >= threshold) != (labels == 1)
        flagged = scored & (np.nan_to_num(share) > cutoff)
        quiet = scored & ~flagged
        results["sets"][name] = {
            "images": len(labels), "scored": int(scored.sum()),
            "mask_failed": int((~ok).sum()),
            "no_positive_evidence": int((ok & np.isnan(share)).sum()),
            "median_outside_share": float(np.median(share[scored])),
            # What a map spread evenly over the image would score: the area outside the mask.
            "median_outside_area": float(np.median(1 - masks[scored].mean(axis=(1, 2)))),
            "share_above_area": float((share[scored]
                                       > 1 - masks[scored].mean(axis=(1, 2))).mean()),
            "flagged": int(flagged.sum()), "flagged_fraction": float(flagged.sum() / scored.sum()),
            "error_rate_flagged": float(wrong[flagged].mean()) if flagged.any() else None,
            "error_rate_not_flagged": float(wrong[quiet].mean()),
            "wrong_flagged": int(wrong[flagged].sum()),
            "wrong_not_flagged": int(wrong[quiet].sum()), "not_flagged": int(quiet.sum())}
        print(name, json.dumps(results["sets"][name]), flush=True)
    OUTPUT.write_text(json.dumps(results, indent=2))
    rows = [f"| {n} | {r['scored']} of {r['images']} | {r['median_outside_share']:.1%} | "
            f"{r['median_outside_area']:.1%} | {r['flagged']} ({r['flagged_fraction']:.1%}) | "
            f"{'n/a' if r['error_rate_flagged'] is None else format(r['error_rate_flagged'], '.1%')}"
            f" | {r['error_rate_not_flagged']:.1%} |" for n, r in results["sets"].items()]
    (config.RESULTS_DIR / "attention.md").write_text(
        "# Grad-CAM attention outside the lungs (exploratory)\n\n"
        f"Original 5-model ensemble. Flag: outside share above {cutoff:.3f}, the "
        f"{config.ATTENTION_FLAG_PERCENTILE}th percentile of internal validation.\n\n"
        "| Set | Scored (mask passed) | Median attention outside lungs | Median image area "
        "outside lungs | Flagged | Error rate, flagged | Error rate, not flagged |\n"
        "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
