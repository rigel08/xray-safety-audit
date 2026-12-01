"""Build the lung-masked images from the masks that src/masks.py already saved.

    python -m src.masked     # -> data/masked/*.npz, results/masked/masks.json, figures

No segmentation model is run and nothing is downloaded. Rules: docs/PREREGISTRATION_MASKED.md.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from src import config, plots
from src.greying import region
from src.lungs import dilate, mask_outside
from src.masks import LUNG_DIR, SETS

MASKED_DIR = config.DATA_DIR / "masked"
RESULTS = config.RESULTS_DIR / "masked"
CLASSES = ((0, "negative"), (1, "pneumonia"))
# Noted by eye as clearly incomplete although the automatic rule passed them (hand-picked).
POOR_BUT_PASSED = {"internal_train": (835, 739, 2184), "internal_val": (308, 60),
                   "internal_test": (369, 47, 275)}


def load_masked(name: str):
    """(masked images, labels, mask-ok flags) for one set."""
    with np.load(MASKED_DIR / f"{name}.npz") as npz:
        return npz["images"], npz["labels"], npz["ok"]


def load_masks(name: str) -> np.ndarray:
    """The final (dilated, template-filled) masks the model inputs were made with."""
    with np.load(MASKED_DIR / f"{name}.npz") as npz:
        return npz["mask"]


def show_pairs(rows, name, title):
    """rows: list of (label, image, raw mask, model input). Two panels per image."""
    per_row = 8
    n_rows = int(np.ceil(len(rows) / per_row))
    fig, axes = plt.subplots(2 * n_rows, per_row, figsize=(13, 3.5 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (label, image, raw, shown) in enumerate(rows):
        top, bottom = axes[2 * (k // per_row), k % per_row], axes[2 * (k // per_row) + 1,
                                                                  k % per_row]
        top.imshow(image, cmap="gray", vmin=0, vmax=255)
        if raw.any():
            top.contour(raw.astype(float), levels=[0.5], colors=["#eb6834"], linewidths=1)
        top.set_title(label, fontsize=7)
        bottom.imshow(shown, cmap="gray", vmin=0, vmax=255)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    plots.save(fig, name)


def main():
    MASKED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    regions = {c: region(c) for c in ("border", "centre")}
    summary = {"dilation": config.MASKED_DILATION, "fill": config.MASKED_FILL, "sets": {}}
    template, failures, poor = None, [], []
    rng = np.random.default_rng(config.DATA_SEED)
    for name, loader in SETS.items():  # internal_train is first: it defines the template
        data = loader()
        with np.load(LUNG_DIR / f"{name}.npz") as npz:
            raw, ok = npz["masks"].any(axis=1), npz["ok"]
        if template is None:
            template = raw[ok].mean(axis=0) >= config.MASKED_TEMPLATE_VOTE
            summary["template_area"] = float(template.mean())
        mask = dilate(np.where(ok[:, None, None], raw, template))
        images = mask_outside(data.images, mask)
        np.savez_compressed(MASKED_DIR / f"{name}.npz", images=images, labels=data.labels,
                            ok=ok, mask=mask)
        visible = mask.mean(axis=(1, 2))
        entry = {"images": len(data), "failed": int((~ok).sum()), "by_class": {}}
        for label, title in CLASSES:
            m = data.labels == label
            entry["by_class"][title] = {
                "images": int(m.sum()), "failed": int((~ok & m).sum()),
                "median_visible": float(np.median(visible[m]))}
        entry["median_visible"] = float(np.median(visible))
        # Share of each greyed region that is real image (so greying it changes something).
        entry["region_visible"] = {c: float(mask[:, r].mean()) for c, r in regions.items()}
        summary["sets"][name] = entry
        bad = np.flatnonzero(~ok)
        for i in np.sort(rng.choice(bad, min(8, len(bad)), replace=False)):
            failures.append((f"{name} #{i}", data.images[i], raw[i], images[i]))
        for i in POOR_BUT_PASSED.get(name, ()):
            assert ok[i], "hand-picked examples must have passed the rule"
            poor.append((f"{name} #{i}", data.images[i], raw[i], images[i]))
        print(f"{name}: median {entry['median_visible']:.1%} of pixels visible, "
              f"{entry['failed']} template masks", flush=True)
    show_pairs(failures, "masked_failures", "Failed masks (random, up to 8 per set): image with "
               "the segmenter's outline (top) and what the model receives (bottom, template mask)")
    show_pairs(poor, "masked_poor_passed", "Hand-picked masks that passed the rule but look "
               "incomplete: image and outline (top), model input (bottom)")
    (RESULTS / "masks.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
