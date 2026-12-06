import torch

LOG_B_MIN = -5.0
LOG_B_MAX = 5.0


def laplacian_nll(refined, log_b, gt, mask, weight=None):
    """Masked Laplacian negative log-likelihood.

    Per pixel: |refined - gt| * exp(-log_b) + log_b, which is minimized when
    b = exp(log_b) equals the absolute error. Averaged over pixels with ground
    truth, or a weighted average if weight is given.

    Args:
        refined: (B, 1, H, W) predicted disparity, in pixels.
        log_b: (B, 1, H, W) log of the Laplacian scale b, in pixels.
        gt: (B, 1, H, W) ground-truth disparity, in pixels.
        mask: (B, 1, H, W) bool, True where ground truth exists.
        weight: Optional (B, 1, H, W) non-negative per-pixel weights, e.g.
            higher near depth boundaries. None weights all pixels equally.

    Returns:
        Scalar tensor: the (weighted) mean loss over valid pixels.
    """

    assert refined.shape == log_b.shape == gt.shape == mask.shape

    log_b = torch.clamp(log_b, LOG_B_MIN, LOG_B_MAX)

    if weight is None:
        weight = torch.ones_like(gt)

    per_pixel = torch.abs(refined - gt) * torch.exp(-log_b) + log_b
    weight = torch.where(mask, weight, 0.0)

    return torch.sum(weight * per_pixel) / torch.clamp(torch.sum(weight), min=1e-8)
