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
