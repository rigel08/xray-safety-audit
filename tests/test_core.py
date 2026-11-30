"""Checks on the maths the report depends on, using synthetic data with known answers.

    python -m pytest -q
"""
import numpy as np
import pytest

from src.adapt import labelled_subset, stratified_folds
from src.calibration import fit_platt, fit_temperature
from src.metrics import ece, operating_point, pick_threshold, ppv_npv_at_prevalence, sigmoid
from src.ood import Mahalanobis, energy_score, max_softmax_score
from src.uncertainty import (decompose, pooled_log_odds, referrals_needed, selective_curve)

RNG = np.random.default_rng(0)


def calibrated_sample(n=40000, shift=0.0, scale=1.0):
    """Labels drawn from sigmoid(z); the returned score is scale * z + shift."""
    z = RNG.normal(0, 2, n)
    y = (RNG.random(n) < sigmoid(z)).astype(int)
    return y, scale * z + shift


def test_threshold_meets_target_and_is_the_highest_that_does():
    y, z = calibrated_sample(2000)
    t = pick_threshold(y, z, 0.95)
    assert operating_point(y, z, t)["sensitivity"] >= 0.95
    higher = np.nextafter(t, np.inf)
    assert operating_point(y, z, higher)["sensitivity"] < 0.95


def test_threshold_when_target_needs_every_positive():
    y, z = np.array([0, 1, 1, 1]), np.array([5.0, 1.0, 2.0, 3.0])
    assert pick_threshold(y, z, 1.0) == 1.0


def test_ece_is_near_zero_for_calibrated_and_large_for_overconfident():
    y, z = calibrated_sample()
    assert ece(y, sigmoid(z)) < 0.01
    assert ece(y, sigmoid(4 * z)) > 0.08


def test_temperature_recovers_the_over_confidence_factor():
    y, z = calibrated_sample(scale=3.0)
    assert fit_temperature(y, z) == pytest.approx(3.0, rel=0.05)


def test_temperature_cannot_fix_a_shift_but_platt_can():
    y, z = calibrated_sample(shift=2.0)
    t = fit_temperature(y, z)
    a, b = fit_platt(y, z)
    assert b == pytest.approx(-2.0, abs=0.1) and a == pytest.approx(1.0, rel=0.05)
    assert ece(y, sigmoid(a * z + b)) < 0.01 < ece(y, sigmoid(z / t))


def test_prevalence_changes_precision():
    ppv_common, _ = ppv_npv_at_prevalence(0.9, 0.9, 0.5)
    ppv_rare, _ = ppv_npv_at_prevalence(0.9, 0.9, 0.01)
    assert ppv_common == pytest.approx(0.9)
    assert ppv_rare == pytest.approx(0.009 / (0.009 + 0.099))


def test_pooling_equals_log_odds_of_mean_probability_without_overflow():
    z = np.array([[0.0, 2.0, 900.0], [1.0, -2.0, 900.0]])
    p = sigmoid(z[:, :2]).mean(axis=0)
    pooled = pooled_log_odds(z)
    assert pooled[:2] == pytest.approx(np.log(p / (1 - p)))
    assert np.isfinite(pooled).all()


def test_disagreement_is_zero_when_members_agree():
    agree = decompose(np.array([[0.0], [0.0]]))
    differ = decompose(np.array([[6.0], [-6.0]]))
    assert agree["mutual_information"][0] == pytest.approx(0.0)
    assert differ["mutual_information"][0] > 0.6
    assert agree["entropy"][0] == pytest.approx(differ["entropy"][0])  # both average to 0.5


def test_selective_curve_endpoints_and_referrals():
    y = np.array([1] * 50 + [0] * 50)
    flagged = y.astype(bool).copy()
    flagged[:10] = False  # ten misses ...
    uncertainty = np.zeros(100)
    uncertainty[:10] = 1.0  # ... and the model knows it is unsure about exactly those
    curve = selective_curve(y, flagged, uncertainty)
    assert curve["sensitivity"][-1] == pytest.approx(0.8)
    assert curve["accuracy"][-1] == pytest.approx(0.9)
    need = referrals_needed(curve, 0.95)
    assert need["kept_only"]["referred"] == 8  # 40 of 42 kept positives = 0.952
    assert need["system"]["referred"] == 8  # 40 + 8 of 50 = 0.96; with 7 it is 0.94


def test_ties_are_not_resolved_by_file_order():
    y = np.array([1] * 500 + [0] * 500)  # sorted by class, like a naive file listing
    curve = selective_curve(y, np.ones(1000, bool), np.zeros(1000))
    assert abs(curve["accuracy"][199] - 0.5) < 0.1


def test_shift_scores_point_the_right_way():
    confident, unsure = np.array([[-5.0, 5.0]]), np.array([[0.0, 0.1]])
    assert max_softmax_score(unsure) > max_softmax_score(confident)
    assert energy_score(unsure) > energy_score(confident)
    train = RNG.normal(0, 1, (500, 5))
    detector = Mahalanobis().fit(train, RNG.integers(0, 2, 500))
    assert detector.score(train[:100] + 4).mean() > 5 * detector.score(train[:100]).mean()


def test_label_subsets_are_balanced_and_nested():
    labels = np.array([1] * 600 + [0] * 600)
    small, large = labelled_subset(labels, 50, 0), labelled_subset(labels, 200, 0)
    assert labels[small].sum() == 25 and set(small) <= set(large)
    folds = stratified_folds(labels[small], 5, seed=0)
    assert all(labels[small][folds == k].sum() == 5 for k in range(5))
