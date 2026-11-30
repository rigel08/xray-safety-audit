"""Lung masks for every image used by the lungs-only experiment, and the cropped images.

    python -m src.masks --download   # once: fetch the segmentation weights (273 MB)
    python -m src.masks              # masks, crops, failure counts, review figures

Needs `pip install -r requirements-lungs.txt`. The model is torchxrayvision's PSPNet trained on
ChestX-Det (code and dataset repository: Apache 2.0). It is never fine-tuned here.
Nothing is downloaded unless --download is given.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from torch.nn import functional as F

from src import config, plots
from src.data import load_external, load_internal
from src.lungs import crop, mask_ok, square_box
from src.model import get_device

WEIGHTS_FILE = "pspnet_chestxray_best_model_4.pth"
SEG_SIZE = 512  # the segmentation model's input size
LUNG_DIR = config.DATA_DIR / "lungs"
RESULTS = config.RESULTS_DIR / "lungs"
# internal_train comes first: its median box is the fallback for failed masks everywhere.
SETS = {"internal_train": lambda: load_internal("train"),
        "internal_val": lambda: load_internal("val"),
        "internal_test": lambda: load_internal("test"),
        "external_test": lambda: load_external("test")}


def weights_path() -> Path:
    import torchxrayvision as xrv
    return Path(xrv.utils.get_cache_dir()).expanduser() / WEIGHTS_FILE


def load_segmenter(device, allow_download: bool):
    import torchxrayvision as xrv
    if not weights_path().is_file() and not allow_download:
        raise SystemExit(f"{weights_path()} is missing (273 MB from the torchxrayvision GitHub "
                         "release). Run `python -m src.masks --download` to fetch it.")
    model = xrv.baseline_models.chestx_det.PSPNet()
    names = model.targets
    return model.to(device).eval(), names.index("Left Lung"), names.index("Right Lung")


@torch.no_grad()
def segment(model, lungs: tuple[int, int], images: np.ndarray, device, batch_size: int = 4):
    """uint8 (N, H, W) -> boolean masks (N, 2, H, W): left lung, right lung."""
    out = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start:start + batch_size]).to(device).float()[:, None]
        big = F.interpolate(batch, size=SEG_SIZE, mode="bilinear", align_corners=False)
        logits = model(big / 255.0 * 2048.0 - 1024.0)  # the range torchxrayvision expects
        probs = torch.sigmoid(logits[:, list(lungs)])
        probs = F.interpolate(probs, size=images.shape[1:], mode="bilinear", align_corners=False)
        out.append((probs > config.LUNG_MASK_THRESHOLD).cpu().numpy())
    return np.concatenate(out)


def review_figure(name, images, masks, boxes, ok):
    rng = np.random.default_rng(config.DATA_SEED)
    picks = rng.choice(len(images), min(config.LUNG_REVIEW_PER_SET, len(images)), replace=False)
    fig, axes = plt.subplots(5, 8, figsize=(13, 8.6))
    for ax in axes.ravel():
        ax.axis("off")
    size = images.shape[1]
    for ax, i in zip(axes.ravel(), picks):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        for side, colour in ((0, "#2a78d6"), (1, "#eb6834")):
            if masks[i, side].any():
                ax.contour(masks[i, side].astype(float), levels=[0.5], colors=[colour],
                           linewidths=1)
        top, left, width = boxes[i] * size
        ax.add_patch(Rectangle((left, top), width, width, fill=False, edgecolor="#1baf7a",
                               linewidth=1.2))
        ax.set_title(f"#{i}" + ("" if ok[i] else "  FAILED"), fontsize=8)
    fig.suptitle(f"{name}: 40 random masks (blue, orange) and crop boxes (green)", fontsize=10)
    fig.tight_layout()
    plots.save(fig, f"lung_masks_{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true", help="allow fetching the weights")
    args = parser.parse_args()
    device = get_device()
    model, left, right = load_segmenter(device, args.download)
    LUNG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary, fallback = {"sets": {}}, None
    for name, loader in SETS.items():
        data = loader()
        saved = LUNG_DIR / f"{name}.npz"
        if saved.exists():  # resume after an interruption: segmentation is the slow part
            with np.load(saved) as npz:
                masks = npz["masks"]
        else:
            masks = segment(model, (left, right), data.images, device)
        ok = np.array([mask_ok(m[0], m[1]) for m in masks])
        boxes = np.zeros((len(data), 3))
        for i in np.flatnonzero(ok):
            boxes[i] = square_box(masks[i, 0] | masks[i, 1])
        if fallback is None:
            fallback = np.median(boxes[ok], axis=0)
            fallback[:2] = np.minimum(fallback[:2], 1 - fallback[2])
            summary["fallback_box"] = fallback.tolist()
        boxes[~ok] = fallback
        cropped = np.stack([crop(image, box) for image, box in zip(data.images, boxes)])
        np.savez_compressed(LUNG_DIR / f"{name}.npz", images=cropped, labels=data.labels,
                            boxes=boxes, ok=ok, masks=masks)
        area = (masks[:, 0] | masks[:, 1]).mean(axis=(1, 2))
        entry = {"images": len(data), "failed": int((~ok).sum()),
                 "failed_fraction": float((~ok).mean()), "by_class": {}}
        for label, title in ((0, "negative"), (1, "pneumonia")):
            m = data.labels == label
            entry["by_class"][title] = {
                "images": int(m.sum()), "failed": int((~ok & m).sum()),
                "failed_fraction": float((~ok & m).sum() / m.sum()),
                "median_lung_area": float(np.median(area[m])),
                "median_box_side": float(np.median(boxes[m & ok, 2]))}
        summary["sets"][name] = entry
        review_figure(name, data.images, masks, boxes, ok)
        print(f"{name}: {entry['failed']} of {len(data)} masks failed "
              f"({entry['failed_fraction']:.1%})", flush=True)
    (RESULTS / "masks.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
