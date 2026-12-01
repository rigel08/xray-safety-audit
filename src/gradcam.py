"""Grad-CAM for the pneumonia log-odds, and how much of it falls outside the lungs.

The network ends in global average pooling and one linear layer, so the gradient of the pneumonia
log-odds with respect to each final feature channel is just that channel's weight difference (up to
a constant). Grad-CAM therefore has a closed form and needs no backward pass. The map is only
4 x 4 cells at 128 px input: it says roughly where, never exactly.
"""
import numpy as np
import torch
from torch.nn import functional as F

from src.engine import to_input


def feature_maps(model, x: torch.Tensor) -> torch.Tensor:
    x = model.stem(x)
    for stage in model.stages:
        x = stage(x)  # evaluation mode: dropout does nothing
    return x


@torch.no_grad()
def grad_cam(models, images: np.ndarray, device, batch_size: int = 64) -> np.ndarray:
    """uint8 (N, H, W) -> (N, H, W) evidence for pneumonia, averaged over the models.

    Each model's positive map is scaled to sum to 1 before averaging. An image with no positive
    evidence in any model gives an all-zero map.
    """
    out = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start:start + batch_size]).to(device)
        x, total = to_input(batch), 0
        for model in models:
            model.eval()
            weights = (model.head.weight[1] - model.head.weight[0]).view(1, -1, 1, 1)
            cam = (feature_maps(model, x) * weights).sum(dim=1, keepdim=True).clamp(min=0)
            cam = F.interpolate(cam, size=images.shape[1:], mode="bilinear", align_corners=False)
            total = total + cam / cam.sum(dim=(2, 3), keepdim=True).clamp(min=1e-12)
        out.append((total[:, 0] / len(models)).cpu().numpy())
    return np.concatenate(out)


def outside_share(cams: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Share of each map lying outside its lung mask; NaN where the map is all zero."""
    total = cams.sum(axis=(1, 2))
    outside = np.where(masks, 0, cams).sum(axis=(1, 2))
    return np.divide(outside, total, out=np.full(len(cams), np.nan), where=total > 0)


def attention_audit(share: float, cutoff: float, mask_available: bool, mask_passed: bool):
    """(status, sentence) for one image. Status: "flag", "clear" or "not checked"."""
    if not mask_available:
        return "not checked", "no lung segmenter is installed, so attention was not checked"
    if not mask_passed:
        return "not checked", "the lung mask failed its quality rule, so attention was not checked"
    if np.isnan(share):
        return "not checked", "Grad-CAM found no positive evidence for pneumonia to locate"
    if share > cutoff:
        return "flag", (f"attention on non-lung region: {share:.0%} of the Grad-CAM map is outside "
                        f"the lungs (flag above {cutoff:.0%})")
    return "clear", (f"{share:.0%} of the Grad-CAM map is outside the lungs "
                     f"(flag above {cutoff:.0%})")
