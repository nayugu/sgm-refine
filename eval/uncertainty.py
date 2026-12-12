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
