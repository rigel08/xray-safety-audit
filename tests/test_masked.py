import numpy as np

from src import config
from src.lungs import dilate, mask_outside
from src.masked_eval import collapse_reading, verdict


def test_dilate_grows_a_pixel_into_a_square():
    mask = np.zeros((2, 32, 32), bool)
    mask[0, 16, 16] = True
    mask[1, 0, 0] = True
    out = dilate(mask, radius=3)
    assert out.shape == mask.shape
    assert out[0].sum() == 49 and out[0, 13:20, 13:20].all()
    assert out[1].sum() == 16  # clipped at the corner


def test_dilate_does_not_mix_images_across_chunks():
    mask = np.zeros((70, 16, 16), bool)
    mask[65, 8, 8] = True
    out = dilate(mask, radius=1)
    assert out.sum() == 9 and out[65].sum() == 9


def test_mask_outside_keeps_inside_and_fills_the_rest():
    image = np.arange(64, dtype=np.uint8).reshape(1, 8, 8)
    mask = np.zeros((1, 8, 8), bool)
    mask[0, 2:4, 2:4] = True
    out = mask_outside(image, mask)
    assert out.dtype == np.uint8
    assert np.array_equal(out[mask], image[mask])
    assert (out[~mask] == config.MASKED_FILL).all()


def test_preregistered_readings():
    assert verdict([0.01, 0.05]).startswith("lung masking improved")
    assert verdict([-0.05, -0.01]).endswith("worse")
    assert verdict([-0.01, 0.01]) == "inconclusive"
    assert collapse_reading(0.82) == "still collapses"
    assert collapse_reading(0.05) == "no longer collapses"
    assert collapse_reading(0.3) == "partly reduced"
