import numpy as np
import pytest

from eval.metrics import d1_numpy
from eval.uncertainty import auc, ause, oracle, sparsification_curve


@pytest.fixture
def random_pixels():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1, 100, size=2000).astype(np.float32)
    pred = gt + rng.normal(0, 4, size=gt.shape).astype(np.float32)
    return pred, gt


FRACTIONS = np.linspace(0, 0.9, 10)


def test_hand_computed_epe():
    # Errors [1, 2, 3, 4]; scores rank the first two as most uncertain.
    # Removing 50% removes errors 1 and 2, leaving [3, 4]: EPE 3.5.
    gt = np.zeros(4, dtype=np.float32)
    pred = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    curve = sparsification_curve(scores, pred, gt, np.array([0.0, 0.5]))
    assert curve[0] == pytest.approx(2.5)  # nothing removed: mean of all errors
    assert curve[1] == pytest.approx(3.5)


@pytest.mark.parametrize("metric", ["epe", "d1"])
def test_fraction_zero_is_plain_metric(random_pixels, metric):
    pred, gt = random_pixels
    scores = np.random.default_rng(1).random(len(gt))
    curve = sparsification_curve(scores, pred, gt, np.array([0.0]), metric)
    if metric == "epe":
        expected = np.mean(np.abs(pred - gt))
    else:
        outliers, valid = d1_numpy(gt, pred, np.ones_like(gt, dtype=bool))
        expected = outliers / valid
    assert curve[0] == pytest.approx(expected)


def test_oracle_epe_never_increases(random_pixels):
    pred, gt = random_pixels
    curve = oracle(pred, gt, FRACTIONS, "epe")
    assert np.all(np.diff(curve) <= 1e-6)


def test_worst_ranking_never_decreases(random_pixels):
    # Removing the most accurate pixels first makes the remaining error grow.
    pred, gt = random_pixels
    scores = -np.abs(pred - gt)
    curve = sparsification_curve(scores, pred, gt, FRACTIONS, "epe")
    assert np.all(np.diff(curve) >= -1e-6)


@pytest.mark.parametrize("metric", ["epe", "d1"])
def test_oracle_is_a_lower_bound(random_pixels, metric):
    # No ranking can beat the oracle, e.g. random scores or ranking by error.
    pred, gt = random_pixels
    rng = np.random.default_rng(2)
    best = oracle(pred, gt, FRACTIONS, metric)
    for scores in [rng.random(len(gt)), np.abs(pred - gt)]:
        curve = sparsification_curve(scores, pred, gt, FRACTIONS, metric)
        assert np.all(best <= curve + 1e-6)


def test_d1_oracle_beats_sorting_by_error():
    # Pixel 1: error 4 on gt 100 -> not an outlier (4% <= 5%).
    # Pixel 2: error 3.5 on gt 10 -> an outlier.
    # Sorting by error removes pixel 1 first, leaving the outlier (D1 = 1);
    # the D1 oracle removes the outlier first (D1 = 0).
    gt = np.array([100.0, 10.0], dtype=np.float32)
    pred = np.array([104.0, 13.5], dtype=np.float32)
    fractions = np.array([0.5])
    by_error = sparsification_curve(np.abs(pred - gt), pred, gt, fractions, "d1")
    best = oracle(pred, gt, fractions, "d1")
    assert by_error[0] == pytest.approx(1.0)
    assert best[0] == pytest.approx(0.0)


def test_d1_oracle_hand_computed():
    # 4 pixels, 1 outlier. Removing 0: 1/4. Removing 1 (25%): 0/3.
    gt = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
    pred = np.array([20.0, 10.0, 11.0, 12.0], dtype=np.float32)
    curve = oracle(pred, gt, np.array([0.0, 0.25]), "d1")
    assert curve == pytest.approx([0.25, 0.0])


def test_rejects_bad_inputs(random_pixels):
    pred, gt = random_pixels
    scores = np.zeros(len(gt))
    with pytest.raises(ValueError):
        sparsification_curve(scores, pred, gt, FRACTIONS, "EPE")
    with pytest.raises(ValueError):
        sparsification_curve(scores, pred, gt, np.array([1.0]), "epe")
    with pytest.raises(ValueError):
        oracle(pred, gt, FRACTIONS, "bad")


def test_auc_hand_computed():
    fractions = np.array([0.0, 0.5, 1.0])
    # A constant curve of height 2 over width 1: area 2.
    assert auc(np.array([2.0, 2.0, 2.0]), fractions) == pytest.approx(2.0)
    # A line from 2 down to 0 over width 1: a triangle, area 1.
    assert auc(np.array([2.0, 1.0, 0.0]), fractions) == pytest.approx(1.0)


@pytest.mark.parametrize("metric", ["epe", "d1"])
def test_ause_of_oracle_is_zero(random_pixels, metric):
    pred, gt = random_pixels
    best = oracle(pred, gt, FRACTIONS, metric)
    assert ause(best, best, FRACTIONS) == pytest.approx(0.0)


@pytest.mark.parametrize("metric", ["epe", "d1"])
def test_ause_is_non_negative(random_pixels, metric):
    # The oracle is optimal, so any other ranking has AUSE >= 0.
    pred, gt = random_pixels
    best = oracle(pred, gt, FRACTIONS, metric)
    scores = np.random.default_rng(3).random(len(gt))
    curve = sparsification_curve(scores, pred, gt, FRACTIONS, metric)
    assert ause(curve, best, FRACTIONS) >= -1e-6


def test_informative_scores_beat_random(random_pixels):
    # Scores correlated with the error (the error plus noise) should rank
    # better than random scores: a smaller AUSE.
    pred, gt = random_pixels
    rng = np.random.default_rng(4)
    err = np.abs(pred - gt)
    best = oracle(pred, gt, FRACTIONS, "epe")

    noisy = sparsification_curve(err + rng.normal(0, 1, len(err)), pred, gt, FRACTIONS)
    random = sparsification_curve(rng.random(len(err)), pred, gt, FRACTIONS)
    assert ause(noisy, best, FRACTIONS) < ause(random, best, FRACTIONS)
