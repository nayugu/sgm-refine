import cv2
import numpy as np

# Raw SGM settings, recorded in notes/lab_notebook.md (2026-11-27).
NUM_DISPARITIES = 128  # Must be divisible by 16
BLOCK_SIZE = 5  # Must be odd
NUM_CHANNELS = 3  # Color images


def padded_stereo(stereo, left, right):
    """Run an OpenCV stereo matcher with left padding to avoid an invalid border.

    OpenCV's SGBM leaves the leftmost numDisparities columns invalid, since
    their candidate matches would fall outside the right image. Padding both
    images on the left by numDisparities columns before matching, then
    cropping the output, gives estimates for those columns too.

    Args:
        stereo: Configured OpenCV stereo matcher, e.g. from cv2.StereoSGBM_create.
        left: (H, W, 3) uint8 NumPy array, the left image.
        right: (H, W, 3) uint8 NumPy array, the right image.

    Returns:
        (disp, mask): NumPy arrays. disp is (H, W) float32 disparity in
        pixels, with invalid pixels set to 0. mask is (H, W) bool, True
        where the matcher produced an estimate.
    """
    numDisparities = stereo.getNumDisparities()
    minDisparity = stereo.getMinDisparity()

    padded_left = np.pad(
        left,
        ((0, 0), (numDisparities, 0), (0, 0)),
        "constant",
        constant_values=0,
    )
    padded_right = np.pad(
        right,
        ((0, 0), (numDisparities, 0), (0, 0)),
        "constant",
        constant_values=0,
    )
    padded_raw = stereo.compute(padded_left, padded_right)
    cropped = padded_raw[:, numDisparities:]
    mask = cropped > ((minDisparity - 1) * 16)
    scaled = cropped.astype("float32") / 16.0
    scaled[~mask] = 0.0
    return (scaled, mask)


def make_raw_sgm(block_size=BLOCK_SIZE, num_disparities=NUM_DISPARITIES):
    """Create OpenCV's SGBM matcher configured as raw SGM.

    Uses the full 8-path aggregation (MODE_HH), closer to Hirschmüller's
    original SGM than OpenCV's 5-path default. All post-processing
    (left-right check, uniqueness check, speckle filter) is turned off.

    Args:
        block_size: Matching window size. Must be odd.
        num_disparities: Disparity search range. Must be a multiple of 16.

    Returns:
        A configured cv2.StereoSGBM matcher.
    """
    return cv2.StereoSGBM_create(  # type: ignore
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * NUM_CHANNELS * block_size**2,
        P2=32 * NUM_CHANNELS * block_size**2,
        disp12MaxDiff=-1,  # -1 = left-right check off
        uniquenessRatio=0,  # 0 = uniqueness check off
        speckleWindowSize=0,  # 0 = speckle filter off
        speckleRange=32,  # Unused while the speckle filter is off
        mode=cv2.STEREO_SGBM_MODE_HH,
    )


def make_postprocessed_sgm(block_size=BLOCK_SIZE, num_disparities=NUM_DISPARITIES):
    """Create OpenCV's SGBM matcher configured as SGM with post-processing.

    Identical to make_raw_sgm() (8-path MODE_HH aggregation, same penalties),
    except that OpenCV's post-processing is turned on:
        - left-right consistency check (disp12MaxDiff)
        - uniqueness check (uniquenessRatio)
        - speckle filter (speckleWindowSize, speckleRange)
    Pixels rejected by these checks are marked invalid. Values are within the
    typical ranges given in OpenCV's StereoSGBM documentation.

    Args:
        block_size: Matching window size. Must be odd.
        num_disparities: Disparity search range. Must be a multiple of 16.

    Returns:
        A configured cv2.StereoSGBM matcher.
    """
    return cv2.StereoSGBM_create(  # type: ignore
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * NUM_CHANNELS * block_size**2,
        P2=32 * NUM_CHANNELS * block_size**2,
        disp12MaxDiff=1,  # Left-right check: max allowed disagreement, in pixels
        uniquenessRatio=10,  # Reject matches less than 10% better than the runner-up
        speckleWindowSize=100,  # Remove connected blobs smaller than 100 pixels...
        speckleRange=2,  # ...whose disparity varies by at most 2 px (scaled by 16 internally)
        mode=cv2.STEREO_SGBM_MODE_HH,
    )


def right_disparity(stereo, left, right):
    """Right-referenced disparity, via the flip trick.

    Flipping both images horizontally and swapping them turns the right image
    into a valid "left" reference: a right pixel at x_r matches the left pixel
    at x_r + d, which after flipping lies d columns to the left, i.e. a
    standard positive disparity. The result is flipped back.

    Args:
        stereo: Configured OpenCV stereo matcher.
        left, right: (H, W, 3) uint8 NumPy arrays, the original left and right images.

    Returns:
        (disp, mask): like padded_stereo, but referenced to the right image.
    """
    disp, mask = padded_stereo(
        stereo,
        np.ascontiguousarray(right[:, ::-1]),
        np.ascontiguousarray(left[:, ::-1]),
    )
    return np.ascontiguousarray(disp[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])
