"""Grey out the border, or a central square of the same area, and see what changes.

    python -m src.greying        # the original models  -> results/greying_original.json

The same test as in the earlier single-source project, applied to each model's own input at
128 px. Grey means the ImageNet mean colour (zero after normalisation).
"""
import json

import numpy as np
import torch

from src import config
from src.data import load_external, load_internal
from src.engine import to_input
from src.metrics import auc, log_odds, operating_point, pick_threshold
from src.model import get_device, load_model
from src.train import checkpoint_path
from src.uncertainty import pooled_log_odds

CONDITIONS = ("none", "border", "centre")


def region(condition: str, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Boolean mask, True where pixels are greyed."""
    mask = np.zeros((size, size), dtype=bool)
    if condition == "border":
        mask[:] = True
        mask[config.GREY_BORDER:-config.GREY_BORDER, config.GREY_BORDER:-config.GREY_BORDER] = False
    elif condition == "centre":
        side = int(round(np.sqrt(region("border", size).sum())))
        start = (size - side) // 2
        mask[start:start + side, start:start + side] = True
    elif condition != "none":
        raise ValueError(condition)
    return mask


@torch.no_grad()
def scores_greyed(model, images: np.ndarray, condition: str, device, batch_size: int = 128):
    """Pneumonia log-odds with one region greyed."""
    model.eval()
    mask = torch.from_numpy(region(condition)).to(device)
    out = []
    for start in range(0, len(images), batch_size):
        x = to_input(torch.from_numpy(images[start:start + batch_size]).to(device))
        out.append(model(x.masked_fill(mask, 0.0)).cpu())
    return log_odds(torch.cat(out).numpy())


def run(sets: dict, paths: list, device) -> dict:
    """{set: {condition: (members, N) log-odds}} for the given checkpoints.
    `sets` is {name: (images, labels)}."""
    models = [load_model(p, device) for p in paths]
    return {name: {c: np.stack([scores_greyed(m, images, c, device) for m in models])
                   for c in CONDITIONS} for name, (images, _) in sets.items()}


def summarise(sets: dict, scores: dict) -> dict:
    """Metrics per condition for every member and the ensemble, each at the threshold chosen on
    its own un-greyed internal validation scores."""
    val_labels = sets["internal_val"][1]
    systems = {f"seed_{s}": lambda z, i=i: z[i] for i, s in enumerate(config.ENSEMBLE_SEEDS)}
    systems["ensemble"] = pooled_log_odds
    out = {}
    for system, pick in systems.items():
        threshold = pick_threshold(val_labels, pick(scores["internal_val"]["none"]),
                                   config.TARGET_SENSITIVITY)
        out[system] = {}
        for site in ("internal_test", "external_test"):
            labels = sets[site][1]
            out[system][site] = {}
            for condition in CONDITIONS:
                z = pick(scores[site][condition])
                point = operating_point(labels, z, threshold)
                out[system][site][condition] = {
                    "auc": auc(labels, z), "sensitivity": point["sensitivity"],
                    "specificity": point["specificity"]}
    return out


def original_sets() -> dict:
    splits = {"internal_val": load_internal("val"), "internal_test": load_internal("test"),
              "external_test": load_external("test")}
    return {name: (d.images, d.labels) for name, d in splits.items()}


def main():
    sets = original_sets()
    paths = [checkpoint_path(s) for s in config.ENSEMBLE_SEEDS]
    results = summarise(sets, run(sets, paths, get_device()))
    (config.RESULTS_DIR / "greying_original.json").write_text(json.dumps(results, indent=2))
    for system, sites in results.items():
        for site, conditions in sites.items():
            print(f"{system:9s} {site:13s} " + " | ".join(
                f"{c}: AUC {r['auc']:.3f} sens {r['sensitivity']:.2f} spec {r['specificity']:.2f}"
                for c, r in conditions.items()))


if __name__ == "__main__":
    main()
