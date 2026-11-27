import torch

from eval.metrics import d1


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
