import numpy as np
import pytest
import torch

from eval.metrics import bad_n, d1, d1_numpy, epe


def test_bad_n_exact_match():
    # Exact match should have no error
    d_gt = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])  # shape (1, 2, 2)
    d_pred = d_gt.clone()
    gt_mask = d_gt != 0.0

    num_bad, num_valid = bad_n(d_gt, d_pred, gt_mask)
    assert num_bad.tolist() == [0]
    assert num_valid.tolist() == [4]


def test_bad_n_strict_threshold():
    # Error = 3.0 should not be counted as a bad match but error > 3.0 should.
    d_gt = torch.tensor([[[9.9, 10.0, 10.1]]])  # shape (1, 1, 3)
    d_pred = torch.tensor([[[13.0, 13.0, 13.0]]])
    gt_mask = d_gt != 0.0

    num_bad, num_valid = bad_n(d_gt, d_pred, gt_mask)

    assert num_bad.tolist() == [1]
    assert num_valid.tolist() == [3]


def test_bad_n_mask():
    # One valid pixel with no error, one INVALID pixel with a huge error.
    # The invalid pixel must count as neither an outlier nor valid.
    d_gt = torch.tensor([[[10.0, 10.0]]])
    d_pred = torch.tensor([[[10.0, 999.0]]])
    gt_mask = torch.tensor([[[True, False]]])

    num_bad, num_valid = bad_n(d_gt, d_pred, gt_mask)

    assert num_bad.tolist() == [0]
    assert num_valid.tolist() == [1]


def test_bad_n_batch_size():
    # Image 0: both pixels exact
    # Image 1: both pixels off by 5.0

    d_gt = torch.tensor([[[10.0, 20.0]], [[30.0, 40.0]]])  # shape (2, 1, 2)
    d_pred = torch.tensor([[[10.0, 20.0]], [[35.0, 45.0]]])
    gt_mask = d_gt != 0.0

    num_bad, num_valid = bad_n(d_gt, d_pred, gt_mask)

    assert num_bad.tolist() == [0, 2]
    assert num_valid.tolist() == [2, 2]


def test_bad_n_abs():
    # Image 0 and 1 have the same ground truths
    # Image 0 = d_gt + (2, 3, 4)
    # Image 1 = d_gt - (2, 3, 4)
    # They should have the same bad matches

    d_gt = torch.tensor([[[10.0, 10.0, 10.0]], [[10.0, 10.0, 10.0]]])  # shape (2, 1, 3)
    d_pred = torch.tensor([[[12.0, 13.0, 14.0]], [[8.0, 7.0, 6.0]]])
    gt_mask = d_gt != 0.0

    num_bad, num_valid = bad_n(d_gt, d_pred, gt_mask)

    assert num_bad.tolist() == [1, 1]
    assert num_valid.tolist() == [3, 3]


@pytest.mark.parametrize(
    "thresh, expected",
    [
        (0.0, [3, 3]),
        (1.0, [3, 3]),
        (2.0, [2, 2]),
        (3.0, [1, 1]),
        (4.0, [0, 0]),
    ],
)
def test_bad_n_variable_thresh(thresh, expected):
    # Check threshold is in fact variable
    d_gt = torch.tensor([[[10.0, 10.0, 10.0]], [[10.0, 10.0, 10.0]]])
    d_pred = torch.tensor([[[12.0, 13.0, 14.0]], [[8.0, 7.0, 6.0]]])
    gt_mask = d_gt != 0.0

    num_bad, num_valid = bad_n(d_gt, d_pred, gt_mask, thresh=thresh)
    assert num_bad.tolist() == expected
    assert num_valid.tolist() == [3, 3]


def test_d1_exact_match():
    # A perfect prediction has no outliers.
    d_gt = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])  # shape (1, 2, 2)
    d_pred = d_gt.clone()
    gt_mask = torch.ones_like(d_gt, dtype=torch.bool)

    num_outliers, num_valid = d1(d_gt, d_pred, gt_mask)

    assert num_outliers.tolist() == [0]
    assert num_valid.tolist() == [4]


def test_d1_edge_case():
    # Pixel 1: gt 100, error 4 -> over 3 px but only 4%: NOT an outlier.
    # Pixel 2: gt 10, error 4 -> over 3 px and 40%: an outlier.
    d_gt = torch.tensor([[[100.0, 10.0]]])  # shape (1, 1, 2)
    d_pred = torch.tensor([[[104.0, 14.0]]])
    gt_mask = torch.ones_like(d_gt, dtype=torch.bool)

    num_outliers, num_valid = d1(d_gt, d_pred, gt_mask)

    assert num_outliers.tolist() == [1]
    assert num_valid.tolist() == [2]


def test_d1_mask():
    # One valid pixel with no error, one INVALID pixel with a huge error.
    # The invalid pixel must count as neither an outlier nor valid.
    d_gt = torch.tensor([[[10.0, 10.0]]])
    d_pred = torch.tensor([[[10.0, 999.0]]])
    gt_mask = torch.tensor([[[True, False]]])

    num_outliers, num_valid = d1(d_gt, d_pred, gt_mask)

    assert num_outliers.tolist() == [0]
    assert num_valid.tolist() == [1]


def test_d1_batch_size():
    # Image 0: both pixels exact (0 outliers).
    # Image 1: both pixels off by 10 with gt 10 (2 outliers).
    d_gt = torch.tensor([[[10.0, 10.0]], [[10.0, 10.0]]])  # shape (2, 1, 2)
    d_pred = torch.tensor([[[10.0, 10.0]], [[20.0, 20.0]]])
    gt_mask = torch.ones_like(d_gt, dtype=torch.bool)

    num_outliers, num_valid = d1(d_gt, d_pred, gt_mask)

    assert num_outliers.shape == (2,)
    assert num_outliers.tolist() == [0, 2]
    assert num_valid.tolist() == [2, 2]


def test_epe_exact_match():
    # A perfect prediction has zero total error.
    d_gt = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])
    d_pred = d_gt.clone()
    gt_mask = d_gt != 0.0

    err_sum, num_valid = epe(d_gt, d_pred, gt_mask)

    assert err_sum.tolist() == [0.0]
    assert num_valid.tolist() == [4]


def test_epe_constant_offset():
    # Every pixel off by exactly 1 -> EPE of exactly 1.
    d_gt = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])
    d_pred = d_gt + 1.0
    gt_mask = d_gt != 0.0

    err_sum, num_valid = epe(d_gt, d_pred, gt_mask)

    assert err_sum.tolist() == [4.0]
    assert (err_sum / num_valid).tolist() == [1.0]


def test_epe_abs():
    # Errors in either direction count the same.
    d_gt = torch.tensor([[[10.0, 10.0]], [[10.0, 10.0]]])
    d_pred = torch.tensor([[[12.0, 13.0]], [[8.0, 7.0]]])
    gt_mask = d_gt != 0.0

    err_sum, _ = epe(d_gt, d_pred, gt_mask)

    assert err_sum.tolist() == [5.0, 5.0]


def test_epe_fractional():
    # Sub-pixel errors are summed exactly, not rounded.
    d_gt = torch.tensor([[[10.0, 10.0]]])
    d_pred = torch.tensor([[[10.25, 9.5]]])
    gt_mask = d_gt != 0.0

    err_sum, _ = epe(d_gt, d_pred, gt_mask)

    assert err_sum.tolist() == [0.75]


def test_epe_mask():
    # A huge error on an invalid pixel must not affect the sum.
    d_gt = torch.tensor([[[10.0, 10.0]]])
    d_pred = torch.tensor([[[11.0, 999.0]]])
    gt_mask = torch.tensor([[[True, False]]])

    err_sum, num_valid = epe(d_gt, d_pred, gt_mask)

    assert err_sum.tolist() == [1.0]
    assert num_valid.tolist() == [1]


def test_epe_batch_size():
    # Image 0: exact. Image 1: both pixels off by 2.
    d_gt = torch.tensor([[[10.0, 20.0]], [[30.0, 40.0]]])
    d_pred = torch.tensor([[[10.0, 20.0]], [[32.0, 42.0]]])
    gt_mask = d_gt != 0.0

    err_sum, num_valid = epe(d_gt, d_pred, gt_mask)

    assert err_sum.shape == (2,)
    assert err_sum.tolist() == [0.0, 4.0]
    assert num_valid.tolist() == [2, 2]


def test_epe_nan_at_invalid_pixel():
    # A nan prediction on an invalid pixel must not poison the sum.
    d_gt = torch.tensor([[[10.0, 10.0]]])
    d_pred = torch.tensor([[[11.0, float("nan")]]])
    gt_mask = torch.tensor([[[True, False]]])

    err_sum, _ = epe(d_gt, d_pred, gt_mask)

    assert err_sum.tolist() == [1.0]


def test_d1_numpy_matches_d1():
    # Same pixels, as a (1, H, W) image for d1 and as flat arrays for d1_numpy.
    rng = np.random.default_rng(0)
    gt = rng.uniform(1, 100, size=(1, 20, 30)).astype(np.float32)
    pred = gt + rng.normal(0, 5, size=gt.shape).astype(np.float32)
    mask = rng.random(gt.shape) > 0.3

    outliers, valid = d1(
        torch.from_numpy(gt), torch.from_numpy(pred), torch.from_numpy(mask)
    )
    np_outliers, np_valid = d1_numpy(gt.ravel(), pred.ravel(), mask.ravel())

    assert np_outliers == outliers.item()
    assert np_valid == valid.item()


def test_d1_numpy_hand_computed():
    # Pixel 1: error 4 on gt 10 -> 4 > 3 and 40% > 5%: outlier.
    # Pixel 2: error 4 on gt 100 -> 4 > 3, but only 4% <= 5%: not an outlier.
    # Pixel 3: error 2 on gt 10 -> 2 <= 3: not an outlier.
    # Pixel 4: error 50, but invalid: ignored.
    gt = np.array([10.0, 100.0, 10.0, 10.0], dtype=np.float32)
    pred = np.array([14.0, 104.0, 12.0, 60.0], dtype=np.float32)
    mask = np.array([True, True, True, False])

    assert d1_numpy(gt, pred, mask) == (1, 3)


def test_d1_numpy_returns_ints():
    gt = np.array([10.0], dtype=np.float32)
    outliers, valid = d1_numpy(gt, gt, np.array([True]))
    assert isinstance(outliers, int) and isinstance(valid, int)
