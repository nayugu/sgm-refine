import numpy as np
import torch

ABS_THRESH = 3.0
REL_THRESH = 0.05
BAD_THRESH = 3.0


def bad_n(d_gt, d_pred, gt_mask, thresh=BAD_THRESH):
    """Count bad matching pixels.

    Args:
        d_gt: (B, H, W) ground truth disparity.
        d_pred: (B, H, W) predicted disparity. d_pred MUST be dense.
        gt_mask: (B, H, W) boolean mask of pixels with ground truth.
        thresh: Disparity error tolerance in pixels, using strict error > threshold inequality.

    Returns:
        (num_bad, num_valid): two (B,) int tensors, the number of bad matching pixels \
        and the number of all pixels with ground truth. Dataset level bad-N is calculated as \
        num_bad.sum() / num_valid.sum().
    """

    err = torch.abs(d_gt - d_pred)
    bad_pixels = (err > thresh) & gt_mask
    num_bad = torch.sum(bad_pixels, dim=(1, 2))
    num_valid = torch.sum(gt_mask, dim=(1, 2))
    return (num_bad, num_valid)


def d1(d_gt, d_pred, gt_mask, abs_thresh=ABS_THRESH, rel_thresh=REL_THRESH):
    """Count D1 outliers per image.

    estimated disparity = prediction with gaps filled in (the original used interpolation)
    for each pixel with a ground truth (a valid pixel) in the image:
        pixel difference = ground truth at pixel - estimated disparity at pixel
        outliers = (|pixel difference| > abs_thresh) AND (|pixel difference/ground truth| > rel_thresh)
    D1 = sum outliers over all images / sum valid pixels over all images

    KITTI 2015 uses abs_thresh = 3.0, and rel_thresh = 0.05, which is what we will use as well.

    Args:
        d_gt: (B, H, W) ground-truth disparity.
        d_pred: (B, H, W) predicted disparity. d_pred MUST have holes filled in.
        gt_mask: (B, H, W) boolean mask marking pixels with a ground truth.
        abs_thresh: Absolute error threshold in pixels.
        rel_thresh: Relative error threshold.


    Returns:
        (num_outliers, num_valid): two (B,) int tensors, the number of outlier \
        pixels and of valid pixels in each image. Dataset-level D1 is \
        num_outliers.sum() / num_valid.sum() over all images.
    """
    err = torch.abs(d_gt - d_pred)
    # At invalid pixels d_gt is 0, so err / d_gt is inf or nan.
    # That's harmless: the & gt_mask excludes those pixels.
    outliers = (err > abs_thresh) & (err / torch.abs(d_gt) > rel_thresh) & gt_mask

    num_outliers = torch.sum(outliers, dim=(1, 2))
    num_valid = torch.sum(gt_mask, dim=(1, 2))
    return (num_outliers, num_valid)


def d1_numpy(d_gt, d_pred, gt_mask, abs_thresh=ABS_THRESH, rel_thresh=REL_THRESH):
    """NumPy wrapper of d1, for flat arrays of pixels (e.g. pooled over scenes).

    Args:
        d_gt: (N,) float NumPy array, ground-truth disparity.
        d_pred: (N,) float NumPy array, predicted disparity.
        gt_mask: (N,) bool NumPy array, True where ground truth is valid.

    Returns:
        (num_outliers, num_valid): ints. See d1.
    """

    def as_image(a):
        return torch.from_numpy(np.ascontiguousarray(a)).reshape(1, 1, -1)

    num_outliers, num_valid = d1(
        as_image(d_gt),
        as_image(d_pred),
        as_image(gt_mask),
        abs_thresh=abs_thresh,
        rel_thresh=rel_thresh,
    )
    return int(num_outliers.item()), int(num_valid.item())


def epe(d_gt, d_pred, gt_mask):
    """Sum absolute disparity errors over valid pixels, per image.

    Args:
        d_gt: (B, H, W) ground truth disparity.
        d_pred: (B, H, W) predicted disparity. d_pred MUST be dense.
        gt_mask: (B, H, W) boolean mask of pixels with ground truth.

    Returns:
        (err_sum, num_valid): (B,) float tensor and (B,) int tensor, \
        the per-image sum of error and number of valid pixels. \
        Dataset-level End-Point Error (EPE) is err_sum.sum() / num_valid.sum() \
        over all images.
    """

    err = torch.abs(d_gt - d_pred)

    err_sum = torch.sum(torch.where(gt_mask, err, 0.0), dim=(1, 2))
    num_valid = torch.sum(gt_mask, dim=(1, 2))
    return (err_sum, num_valid)
