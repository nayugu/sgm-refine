import cv2
import numpy as np
from PIL import Image


def read_disparity(path):
    """Read a disparity map stored in KITTI's format.

    KITTI stores disparity * 256 as a uint16 PNG, with 0 marking invalid pixels.
    Used for both ground truth and saved predictions.

    Args:
        path: Path to the .png file.

    Returns:
        (disp, valid): (H, W) float32 NumPy array, disparity in pixels, and
        (H, W) bool NumPy array, True where the disparity is valid.
    """
    raw = np.array(Image.open(path))
    valid = raw > 0
    disp = raw.astype(np.float32) / 256.0
    return disp, valid


def save_kitti_disparity(path, disp, mask):
    """Save a disparity map in KITTI's format.

    KITTI stores disparity * 256 as a uint16 PNG, where 0 means invalid. Valid
    disparities below 1/512 px would round to 0 and be read back as invalid, so
    they are stored as 1 (1/256 px) instead.

    Args:
        path: Output .png path.
        disp: (H, W) float32 NumPy array, disparity in pixels.
        mask: (H, W) bool NumPy array, True where disp is valid.

    Raises:
        OSError: If the file could not be written (e.g. its folder doesn't exist).
    """
    # KITTI stores disparity * 256 as uint16, so the maximum is about 255.99.
    encoded = np.round(np.clip(disp, 0, 255.99) * 256.0).astype(np.uint16)
    # A stored 0 means "invalid", so keep valid pixels at least 1.
    encoded[mask] = np.maximum(encoded[mask], 1)
    encoded[~mask] = 0

    if not cv2.imwrite(str(path), encoded):
        raise OSError(f"Could not write {path}")


def load(root, id, occ=True):
    """Load one KITTI 2015 training scene (frame 10).

    Args:
        root: Path to the KITTI training folder.
        id: Scene number, 0 to 199.
        occ: If True, ground truth includes occluded pixels (disp_occ_0).
            If False, non-occluded pixels only (disp_noc_0).

    Returns:
        (left, right, disp, valid): left and right are (H, W, 3) uint8 NumPy
        arrays. disp is (H, W) float32 ground-truth disparity in pixels, and
        valid is (H, W) bool, True where ground truth exists.
    """
    name = f"{id:06d}_10.png"
    folder = "disp_occ_0" if occ else "disp_noc_0"

    left = np.array(Image.open(f"{root}/image_2/{name}"))
    right = np.array(Image.open(f"{root}/image_3/{name}"))
    disp, valid = read_disparity(f"{root}/{folder}/{name}")

    return left, right, disp, valid


def load_occlusion_mask(root, id):
    """Load the occlusion mask for one KITTI 2015 training scene.

    Occluded pixels have ground truth in disp_occ_0 but not in disp_noc_0:
    visible in the left image, hidden in the right.

    Args:
        root: Path to the KITTI training folder.
        id: Scene number, 0 to 199.

    Returns:
        (H, W) bool NumPy array, True where occluded.
    """
    _, occ_valid = read_disparity(f"{root}/disp_occ_0/{id:06d}_10.png")
    _, noc_valid = read_disparity(f"{root}/disp_noc_0/{id:06d}_10.png")
    return occ_valid & ~noc_valid
