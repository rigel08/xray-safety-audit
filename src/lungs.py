"""Pure functions for the lungs-only experiment: from a lung mask to a cropped image."""
import numpy as np
from PIL import Image

from src import config


def mask_ok(left: np.ndarray, right: np.ndarray) -> bool:
    """The pre-registered failure rule. `left` and `right` are boolean masks of one image."""
    a, b = left.mean(), right.mean()
    total = (left | right).mean()
    return bool(min(a, b) >= config.LUNG_MIN_ONE_AREA
                and config.LUNG_MIN_TOTAL_AREA <= total <= config.LUNG_MAX_TOTAL_AREA)


def square_box(mask: np.ndarray, margin: float = config.LUNG_BOX_MARGIN) -> np.ndarray:
    """(top, left, side) as fractions of the image: the square around every lung pixel.

    Square, so that resizing does not stretch anatomy. The box is shifted to stay inside the image.
    """
    height, width = mask.shape
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, bottom = rows[0] / height, (rows[-1] + 1) / height
    left, right = cols[0] / width, (cols[-1] + 1) / width
    side = min(max(bottom - top, right - left) * (1 + 2 * margin), 1.0)
    new_top = np.clip((top + bottom - side) / 2, 0.0, 1.0 - side)
    new_left = np.clip((left + right - side) / 2, 0.0, 1.0 - side)
    return np.array([new_top, new_left, side])


def dilate(masks: np.ndarray, radius: int = config.MASKED_DILATION) -> np.ndarray:
    """Grow boolean masks (N, H, W) by `radius` pixels with a square window."""
    padded = np.pad(masks, ((0, 0), (radius, radius), (radius, radius)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * radius + 1,) * 2, axis=(1, 2))
    # Two 1-D passes would be faster; this form is shorter and fast enough in chunks.
    return np.concatenate([windows[i:i + 64].any(axis=(-2, -1))
                           for i in range(0, len(masks), 64)])


def mask_outside(images: np.ndarray, masks: np.ndarray, fill: int = config.MASKED_FILL):
    """Keep pixels inside the mask, set every other pixel to `fill`."""
    return np.where(masks, images, np.uint8(fill))


def crop(image: np.ndarray, box: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Cut the box out of a uint8 image and resize it to size x size."""
    height, width = image.shape
    top, left, side = box
    window = (left * width, top * height, (left + side) * width, (top + side) * height)
    return np.asarray(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR,
                                                    box=window), dtype=np.uint8)
