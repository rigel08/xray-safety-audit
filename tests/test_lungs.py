import numpy as np

from src import config
from src.greying import region
from src.lungs import crop, mask_ok, square_box


def two_lungs(size=128):
    left, right = np.zeros((size, size), bool), np.zeros((size, size), bool)
    left[30:100, 25:55] = True
    right[30:100, 75:105] = True
    return left, right


def test_mask_rule_accepts_two_lungs_and_rejects_one_or_nothing():
    left, right = two_lungs()
    assert mask_ok(left, right)
    assert not mask_ok(left, np.zeros_like(right))
    assert not mask_ok(np.zeros_like(left), np.zeros_like(right))
    assert not mask_ok(np.ones_like(left), np.ones_like(right))


def test_square_box_contains_the_lungs_and_stays_inside():
    left, right = two_lungs()
    top, x, side = square_box(left | right)
    assert top >= 0 and x >= 0 and top + side <= 1 and x + side <= 1
    assert top <= 30 / 128 and top + side >= 100 / 128
    assert x <= 25 / 128 and x + side >= 105 / 128
    edge = np.zeros((128, 128), bool)
    edge[0:128, 0:10] = True
    top, x, side = square_box(edge)
    assert (top, x, side) == (0.0, 0.0, 1.0)


def test_crop_of_whole_image_changes_nothing():
    image = np.random.default_rng(0).integers(0, 256, (128, 128), dtype=np.uint8)
    assert np.array_equal(crop(image, np.array([0.0, 0.0, 1.0])), image)


def test_crop_picks_the_requested_quarter():
    image = np.zeros((128, 128), np.uint8)
    image[:64, 64:] = 200
    inside = crop(image, np.array([0.0, 0.5, 0.5]))[2:-2, 2:-2]  # edges blend one pixel
    assert inside.min() >= 190


def test_greyed_regions_have_about_equal_area():
    border, centre = region("border"), region("centre")
    assert not region("none").any()
    assert abs(border.mean() - 0.49) < 0.02
    assert abs(border.mean() - centre.mean()) < 0.01
    assert not border[config.IMAGE_SIZE // 2, config.IMAGE_SIZE // 2]
