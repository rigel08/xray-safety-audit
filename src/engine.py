"""Turning images into model inputs, training, and predicting.

Both datasets fit in memory as 8-bit arrays, so there is no DataLoader: a batch is an index
into a tensor, and augmentation runs on the whole batch on the GPU.
"""
import math
import random
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from src.model import enable_mc_dropout

# The ImageNet statistics the pretrained weights were trained with.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the MPS / CUDA generators used by dropout


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Per-image random rotation (10 deg), shift (5%) and zoom (5%) for a batch in [0, 1].

    Mimics variation in patient positioning. No horizontal flip: it would move the heart to the
    wrong side. Random numbers come from a CPU generator, so a seed gives the same
    augmentations on any device.
    """
    n = x.shape[0]
    u = torch.rand(n, 4, generator=generator) * 2 - 1  # uniform in [-1, 1]
    angle = u[:, 0] * math.radians(10)
    scale = 1 + u[:, 1] * 0.05
    shift_x, shift_y = u[:, 2] * 0.10, u[:, 3] * 0.10  # image coordinates span 2, so 0.10 = 5%
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, shift_x], dim=1),
                         torch.stack([sin, cos, shift_y], dim=1)], dim=1).to(x.device)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def to_input(batch: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """uint8 (B, H, W) -> normalised float (B, 3, H, W). Pass a generator to augment."""
    x = batch.unsqueeze(1).float() / 255.0
    if generator is not None:
        x = augment(x, generator)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


def fit(model: nn.Module, images: np.ndarray, labels: np.ndarray, *, device: torch.device,
        epochs: int, lr: float, batch_size: int, weight_decay: float, seed: int,
        val: tuple[np.ndarray, np.ndarray] | None = None, freeze_batchnorm: bool = False,
        log=None) -> list[dict]:
    """Train in place with plain (unweighted) cross-entropy.

    No class weighting on purpose: log loss rewards honest probabilities, and the cost of a
    missed pneumonia is handled afterwards by the decision threshold.

    With `val`, the weights from the epoch with the lowest validation loss are restored at the
    end; without it, the last epoch is kept.
    """
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)  # shuffling and augmentation
    model.to(device)
    x = torch.from_numpy(images).to(device)
    y = torch.from_numpy(labels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history, best_loss, best_state = [], float("inf"), None

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        if freeze_batchnorm:  # keep the stored statistics; weights still learn
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        total = 0.0
        order = torch.randperm(len(y), generator=generator).to(device)
        for index in order.split(batch_size):
            loss = F.cross_entropy(model(to_input(x[index], generator)), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        record = {"epoch": epoch, "train_loss": total / len(y)}

        if val is not None:
            logits, _ = predict(model, val[0], device)
            val_labels = torch.from_numpy(val[1])
            record["val_loss"] = F.cross_entropy(torch.from_numpy(logits), val_labels).item()
            record["val_auc"] = float(roc_auc_score(val[1], logits[:, 1] - logits[:, 0]))
            if record["val_loss"] < best_loss:
                best_loss, record["best_so_far"] = record["val_loss"], True
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        record["seconds"] = time.time() - start
        history.append(record)
        if log:
            log(record)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return history


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, device: torch.device, batch_size: int = 128):
    """Deterministic prediction. Returns (logits (N, 2), penultimate features (N, 512))."""
    model.eval()
    logits, features = [], []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start:start + batch_size]).to(device)
        f = model.features(to_input(batch))
        features.append(f.cpu())
        logits.append(model.classify(f).cpu())
    return torch.cat(logits).numpy(), torch.cat(features).numpy()


@torch.no_grad()
def predict_mc_dropout(model: nn.Module, images: np.ndarray, device: torch.device,
                       passes: int, seed: int, batch_size: int = 128) -> np.ndarray:
    """`passes` stochastic forward passes with dropout on. Returns logits (passes, N, 2)."""
    set_seed(seed)
    enable_mc_dropout(model)
    all_logits = []
    for _ in range(passes):
        logits = [model(to_input(torch.from_numpy(images[i:i + batch_size]).to(device))).cpu()
                  for i in range(0, len(images), batch_size)]
        all_logits.append(torch.cat(logits))
    model.eval()
    return torch.stack(all_logits).numpy()
