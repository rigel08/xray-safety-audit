"""Train the five lungs-only models with exactly the original recipe.

    python -m src.lungs_train            # skips seeds already trained

The only difference from src/train.py is the input: lung-cropped images from src/masks.py.
"""
import json
import time

import numpy as np
import torch

from src import config
from src.engine import fit, set_seed
from src.masks import LUNG_DIR, RESULTS
from src.model import XrayNet, get_device

CHECKPOINTS = config.CHECKPOINT_DIR / "lungs"


def load_lungs(name: str):
    """(cropped images, labels, mask-ok flags) for one set."""
    with np.load(LUNG_DIR / f"{name}.npz") as npz:
        return npz["images"], npz["labels"], npz["ok"]


def checkpoint_path(seed: int):
    return CHECKPOINTS / f"member_{seed}.pt"


def train_arm(load, checkpoint_path, results_dir, title: str):
    """Train every seed on one kind of input; `load(name)` returns (images, labels, ok)."""
    device = get_device()
    print(f"Device: {device}")
    train, val = load("internal_train"), load("internal_val")
    for seed in config.ENSEMBLE_SEEDS:
        if checkpoint_path(seed).exists():
            print(f"seed {seed}: checkpoint exists, skipping")
            continue
        set_seed(seed)
        model = XrayNet(pretrained=True)

        def log(r):
            print(f"{title} seed {seed} | epoch {r['epoch']:2d} | train {r['train_loss']:.4f} | val "
                  f"{r['val_loss']:.4f} | AUC {r['val_auc']:.4f} | {r['seconds']:.0f}s", flush=True)

        start = time.time()
        history = fit(model, train[0], train[1], device=device, epochs=config.EPOCHS,
                      lr=config.LEARNING_RATE, batch_size=config.BATCH_SIZE,
                      weight_decay=config.WEIGHT_DECAY, seed=seed, val=(val[0], val[1]), log=log)
        best = min(history, key=lambda r: r["val_loss"])
        checkpoint_path(seed).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "seed": seed, "epoch": best["epoch"], "image_size": config.IMAGE_SIZE},
                   checkpoint_path(seed))
        path = results_dir / "training" / f"member_{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": seed, "best_epoch": best["epoch"],
                                    "total_seconds": time.time() - start, "epochs": history},
                                   indent=2))


def main():
    train_arm(load_lungs, checkpoint_path, RESULTS, "lungs")


if __name__ == "__main__":
    main()
