import torch

"""
Interpolation: Filling in values with two valid boundaries
Extrapolation: Filling in values with only one valid boundary

for each row:
    counter = 0
    for each column:
        if disparity is valid (in the right direction, i.e. >=0 in original KITTI, but we will use a mask)
            if at least 1 pixel requires interpolation (counter >= 1)
                invalid pixels block spans [u1, u2]
                if u1, u2 are valid numbers, i.e. u1>0, u2<width-1:
                    set all disparities between to the minimum disparity of (u1-1,u2+1)
            reset counter
        else
            increment counter (counts the number of invalid pixels)

    extrapolate to the left
        find first valid pixel from the left
        fill in all pixels to its left with that value
    extrapolate to the right

# Only rows with no valid pixels at all are left, fill with closest row
for each column:
    extrapolate to the top
    extrapolate to the bottom

return (interpolated disparities, mask marking original valid pixels and filled pixels
"""


def interpolate_background(disp, mask):
    """Fill invalid disparities using KITTI's background interpolation.

    Python port of interpolateBackground() from the KITTI 2015 devkit. The inputs are not modified.

    Args:
        disp: (H, W) torch.tensor. Predicted disparities.
        mask: (H, W) torch.tensor. bool tensor of valid pixels.

    Returns:
        (disp, mask): (H, W) float and bool tensors. Interpolated disparities and updated mask, which now includes interpolated pixels.

    Raises:
        ValueError: If pixels cannot be filled.
    """
    H, W = disp.shape
    disp = disp.clone()
    mask = mask.clone()

    for row in range(H):
        invalid = 0

        # Interpolate along rows
        for col in range(W):
            if mask[row, col]:
                if invalid >= 1:
                    start = col - invalid
                    end = col - 1
                    if start > 0 and end < W - 1:
                        d_ipol = torch.min(disp[row, start - 1], disp[row, end + 1])
                        disp[row, start : end + 1] = d_ipol
                        mask[row, start : end + 1] = True

                invalid = 0

            else:
                invalid += 1

        # Extrapolate to the left
        for col in range(W):
            if mask[row, col]:
                disp[row, :col] = disp[row, col]
                mask[row, :col] = True
                break

        # Extrapolate to the right
        for col in reversed(range(W)):
            if mask[row, col]:
                disp[row, col + 1 :] = disp[row, col]
                mask[row, col + 1 :] = True
                break

    # Extrapolate to the top
    for col in range(W):
        for row in range(H):
            if mask[row, col]:
                disp[:row, col] = disp[row, col]
                mask[:row, col] = True
                break

    # Extrapolate to the bottom
    for col in range(W):
        for row in reversed(range(H)):
            if mask[row, col]:
                disp[row + 1 :, col] = disp[row, col]
                mask[row + 1 :, col] = True
                break

    # Check for remaining invalid pixels
    num_unfilled = (~mask).sum()
    if num_unfilled > 0:
        raise ValueError(f"{num_unfilled} pixels could not be filled")

    return (disp, mask)


def vectorized_interpolate_background(disp, mask):
    """Vectorized implementation of interpolateBackground() from the KITTI 2015 devkit.

    Fill invalid disparities using KITTI's background interpolation. The inputs are not modified.

    Args:
        disp: (H, W) torch.tensor. Predicted disparities.
        mask: (H, W) torch.tensor. bool tensor of valid pixels.

    Returns:
        (filled, mask): (H, W) float and bool tensors. Interpolated disparities and updated mask, which now includes interpolated pixels.

    Raises:
        ValueError: If pixels cannot be filled.
    """

    H, W = disp.shape

    # 1. Interpolate and extrapolate along rows

    indices = torch.arange(W).expand((H, W))

    # Identify the indices of valid left and right pixels to contiguous pixels needing filling
    iden_valid_left = torch.where(mask, indices, -1)
    iden_valid_right = torch.where(mask, indices, W)

    # Fill gaps using the nearest valid pixel on the left. Repeat for the right.
    # These are candidates for the INDICES we can use to interpolate.
    #   Pixels needing filling without valid pixels to their left remain -1
    left_valid_idx = torch.cummax(iden_valid_left, dim=1).values

    #   Pixels needing filling without valid pixels to their right remain W
    right_valid_idx = torch.flip(
        torch.cummin(torch.flip(iden_valid_right, dims=[1]), dim=1).values, dims=[1]
    )

    # Retrieve candidate DISPARITIES for interpolation. Clamp to prevent -1 and W from throwing.
    left_valid_disp = torch.gather(disp, 1, left_valid_idx.clamp(0, W - 1))
    right_valid_disp = torch.gather(disp, 1, right_valid_idx.clamp(0, W - 1))

    # Identify pixels with a valid left index or is a valid left index. Repeat for the right.
    has_left = left_valid_idx >= 0
    has_right = right_valid_idx < W

    # If in section with valid left and right, then interpolate, else, extrapolate.
    filled = torch.where(
        has_left & has_right,
        torch.minimum(left_valid_disp, right_valid_disp),
        # Has a valid left pixel, but no right pixel => right edge, so fill with left_valid_disp.
        torch.where(has_left, left_valid_disp, right_valid_disp),
    )

    mask = has_left | has_right

    if mask.all():
        return filled, mask

    # 2. Extrapolate along columns. Mostly symmetric logic to part 1.

    indices = torch.arange(H).unsqueeze(1).expand((H, W))

    iden_valid_up = torch.where(mask, indices, -1)
    iden_valid_down = torch.where(mask, indices, H)

    up_valid_idx = torch.cummax(iden_valid_up, 0).values
    down_valid_idx = torch.flip(
        torch.cummin(torch.flip(iden_valid_down, dims=[0]), 0).values, dims=[0]
    )

    up_valid_disp = torch.gather(filled, 0, up_valid_idx.clamp(0, H - 1))
    down_valid_disp = torch.gather(filled, 0, down_valid_idx.clamp(0, H - 1))

    has_up = up_valid_idx >= 0
    has_down = down_valid_idx < H

    epol_up = has_down & ~has_up
    _ipol = has_down & has_up  # Unused: KITTI doesn't interpolate along columns
    epol_down = has_up & ~has_down

    filled = torch.where(epol_up, down_valid_disp, filled)
    filled = torch.where(epol_down, up_valid_disp, filled)

    mask = epol_up | mask | epol_down

    # 3. Check for remaining invalid pixels
    num_unfilled = (~mask).sum()
    if num_unfilled > 0:
        raise ValueError(f"{num_unfilled} pixels could not be filled")

    return (filled, mask)
