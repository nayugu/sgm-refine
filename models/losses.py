import math

import torch
import torch.nn.functional as F

LOG_B_MIN = -5.0
LOG_B_MAX = 5.0
SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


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


def gaussian_kernel(sigma, device, dtype):
    """Gaussian kernel with peak value 1, for spreading edges into a soft band.

    The kernel is not normalized to sum to 1: its center value is exactly 1,
    so an isolated edge pixel keeps a band value of 1 at its own position.

    Args:
        sigma: Standard deviation, in pixels.
        device: Device for the kernel.
        dtype: Data type for the kernel.

    Returns:
        (1, 1, size, size) tensor, with size = 2 * ceil(3 * sigma) + 1.
    """
    radius = math.ceil(3 * sigma)
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g1 = torch.exp(-0.5 * (x / sigma) ** 2)
    return torch.outer(g1, g1)[None, None]


def boundary_weights(gt, mask, threshold=2.5, sigma=1.5, boundary_weight=2.0):
    """Per-pixel loss weights that emphasize depth boundaries.

    Edges are where the ground-truth disparity jumps by more than `threshold`
    pixels (Sobel response / 4), using only 3x3 windows that are fully valid.
    Edges are spread into a soft band with a Gaussian of standard deviation
    `sigma`: the weight is `boundary_weight` on and right next to edges, and
    falls smoothly to 1 with distance.

    Args:
        gt: (B, 1, H, W) ground-truth disparity, in pixels.
        mask: (B, 1, H, W) bool, True where ground truth exists.
        threshold: Minimum disparity jump, in pixels, to count as an edge.
        sigma: Width of the falloff around edges, in pixels.
        boundary_weight: Weight at edges; 1 far from edges.

    Returns:
        (B, 1, H, W) float weights between 1 and boundary_weight.
    """
    sobel_x = SOBEL_X.to(device=gt.device, dtype=gt.dtype)[None, None]
    sobel_y = sobel_x.transpose(-1, -2)

    # Sobel's response to a step of size d is about 4d, so divide by 4
    # to express the gradient in pixels of disparity.
    gx = F.conv2d(gt, sobel_x, padding=1) / 4
    gy = F.conv2d(gt, sobel_y, padding=1) / 4
    grad = torch.hypot(gx, gy)

    # Only trust gradients whose whole 3x3 window has ground truth;
    # otherwise gaps in the ground truth would look like edges.
    ones = torch.ones(1, 1, 3, 3, device=gt.device, dtype=gt.dtype)
    window_valid = F.conv2d(mask.to(gt.dtype), ones, padding=1) == 9

    edges = (grad > threshold) & window_valid

    # Spread edges into a soft band. Nearby edge pixels add up, so cap at 1.
    kernel = gaussian_kernel(sigma, gt.device, gt.dtype)
    band = F.conv2d(edges.to(gt.dtype), kernel, padding=kernel.shape[-1] // 2)
    band = band.clamp(max=1.0)

    return 1 + (boundary_weight - 1) * band
