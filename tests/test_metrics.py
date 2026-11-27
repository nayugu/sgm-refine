import pytest
import torch

from eval.metrics import bad_n, d1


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
