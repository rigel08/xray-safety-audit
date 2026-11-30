"""Step 1: train the ensemble on the internal hospital only.

    python -m src.train                 # all 5 members (skips ones already trained)
    python -m src.train --seeds 0       # just the baseline
    python -m src.train --force         # retrain

Member `seed 0` is the baseline classifier; the other four exist for the deep ensemble. They
differ only in the seed, which controls the new head's initial weights, the batch order, the
augmentations and the dropout masks.
"""
import argparse
import json
import time

import torch

from src import config
from src.data import load_internal
from src.engine import fit, set_seed
from src.model import XrayNet, get_device


def checkpoint_path(seed: int):
    return config.CHECKPOINT_DIR / f"member_{seed}.pt"


def history_path(seed: int):
    return config.RESULTS_DIR / "training" / f"member_{seed}.json"


def train_member(seed: int, device: torch.device):
    train, val = load_internal("train"), load_internal("val")
    set_seed(seed)  # before building the model: the new head is randomly initialised
    model = XrayNet(pretrained=True)

    def log(r):
        saved = "  <- best" if r.get("best_so_far") else ""
        print(f"seed {seed} | epoch {r['epoch']:2d}/{config.EPOCHS} | train loss "
              f"{r['train_loss']:.4f} | val loss {r['val_loss']:.4f} | val AUC "
              f"{r['val_auc']:.4f} | {r['seconds']:.0f}s{saved}", flush=True)

    start = time.time()
    history = fit(model, train.images, train.labels, device=device, epochs=config.EPOCHS,
                  lr=config.LEARNING_RATE, batch_size=config.BATCH_SIZE,
                  weight_decay=config.WEIGHT_DECAY, seed=seed,
                  val=(val.images, val.labels), log=log)
    best = min(history, key=lambda r: r["val_loss"])
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save({"model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "seed": seed, "epoch": best["epoch"], "image_size": config.IMAGE_SIZE},
               checkpoint_path(seed))
    history_path(seed).parent.mkdir(parents=True, exist_ok=True)
    history_path(seed).write_text(json.dumps({
        "seed": seed, "device": device.type, "best_epoch": best["epoch"],
        "total_seconds": time.time() - start, "epochs": history}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.ENSEMBLE_SEEDS))
    parser.add_argument("--force", action="store_true", help="retrain existing checkpoints")
    args = parser.parse_args()
    device = get_device()
    print(f"Device: {device}")
    for seed in args.seeds:
        if checkpoint_path(seed).exists() and not args.force:
            print(f"seed {seed}: checkpoint exists, skipping")
            continue
        train_member(seed, device)


if __name__ == "__main__":
    main()
