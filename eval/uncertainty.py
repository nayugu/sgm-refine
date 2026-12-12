import numpy as np

from eval.metrics import d1_numpy


def sparsification_curve(scores, pred, gt, fractions, metric="epe"):
    """Metric of the remaining pixels after removing the most uncertain ones.

    Pixels are sorted from most to least uncertain; for each fraction f, the
    most uncertain f of them are removed, and the metric is computed on the rest.

    Args:
        scores: (N,) float NumPy array, uncertainty per pixel (higher = less
            confident).
        pred: (N,) float NumPy array, predicted disparity per pixel, in pixels.
        gt: (N,) float NumPy array, ground-truth disparity per pixel, in pixels.
        fractions: (F,) float NumPy array of fractions to remove, each in
            [0, 1), e.g. np.linspace(0, 0.98, 50).
        metric: "epe" (mean absolute error, in pixels) or "d1" (fraction of
            outliers: error > 3 px and > 5% of gt).

    Returns:
        metric_curve: (F,) float NumPy array: the metric of the remaining pixels at each
        fraction.
    """
    if metric not in ("epe", "d1"):
        raise ValueError(f"Unknown metric: {metric}")
    if np.any(fractions < 0) or np.any(fractions >= 1):
        raise ValueError("Fractions must be in [0, 1).")

    # Sort uncertainty in descending order. I.e. from most uncertain to least uncertain
    order = np.argsort(scores)[::-1]

    sorted_gt = gt[order]
    sorted_pred = pred[order]
    sorted_err = np.abs(pred - gt)[order]

    starts = np.astype(fractions * len(scores), int)

    metric_curve = np.zeros(len(fractions))
    for i, start in enumerate(starts):
        if metric == "epe":
            metric_curve[i] = np.mean(sorted_err[start:])
        else:  # metric == "d1":
            gt_k = sorted_gt[start:]
            pred_k = sorted_pred[start:]
            outliers, valid = d1_numpy(gt_k, pred_k, np.ones_like(gt_k, dtype=bool))
            metric_curve[i] = outliers / valid
    return metric_curve


def oracle(pred, gt, fractions, metric="epe"):
    """Best possible sparsification curve: pixels removed in order of their true error.

    For EPE, that's sorting by absolute error. For D1, the best ordering removes
    the outliers first, so the curve is max(0, O - k) / (N - k).
    """
    if metric == "epe":
        return sparsification_curve(np.abs(pred - gt), pred, gt, fractions, metric)
    if metric == "d1":
        n = len(gt)
        num_outliers, _ = d1_numpy(gt, pred, np.ones_like(gt, dtype=bool))
        removed = (fractions * n).astype(int)
        return np.maximum(0, num_outliers - removed) / (n - removed)
    raise ValueError(f"Unknown metric: {metric}")


def auc(curve, fractions):
    """Area under a sparsification curve (trapezoidal rule). Lower is better.

    Args:
        curve: (F,) float NumPy array, the metric of the remaining pixels at
            each fraction.
        fractions: (F,) float NumPy array, the fractions removed, increasing.

    Returns:
        float: the area under the curve.
    """
    return float(np.trapezoid(curve, fractions))


def ause(curve, oracle_curve, fractions):
    """Area under the sparsification error: AUC(curve) - AUC(oracle_curve).

    Measures how far an uncertainty ranking is from the best possible one.
    Always >= 0 (the oracle is optimal); 0 means a perfect ranking. Lower is
    better.

    Args:
        curve: (F,) float NumPy array, a method's sparsification curve.
        oracle_curve: (F,) float NumPy array, the oracle's curve for the same
            predictions, metric, and fractions.
        fractions: (F,) float NumPy array, the fractions removed, increasing.

    Returns:
        float: the AUSE.
    """
    return auc(curve, fractions) - auc(oracle_curve, fractions)


def lr_score(disp_left, mask_left, disp_right, mask_right):
    """Left-right consistency score per left pixel: |d_L(x) - d_R(x - d_L(x))|.

    Higher means less consistent (less trustworthy). Pixels that can't be
    checked (no left estimate, match outside the image, or no right estimate
    there) get +inf, i.e. maximally uncertain.

    Args:
        disp_left, mask_left: (H, W) left-referenced disparity and validity.
        disp_right, mask_right: (H, W) right-referenced disparity and validity.

    Returns:
        (H, W) float NumPy array of scores.
    """
    h, w = disp_left.shape
    rows = np.arange(h)[:, None]
    x_right = np.rint(np.arange(w)[None, :] - disp_left).astype(int)
    inside = (x_right >= 0) & (x_right < w)
    x_safe = np.clip(x_right, 0, w - 1)

    checkable = mask_left & inside & mask_right[rows, x_safe]
    score = np.full((h, w), np.inf)
    score[checkable] = np.abs(disp_left - disp_right[rows, x_safe])[checkable]
    return score
