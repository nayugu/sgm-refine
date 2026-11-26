import numpy as np
from PIL import Image


def load(root: str, id: int, occ: bool = True):
    """
    Parameters:
    - root: path to dataset
    - id: E.g. 30. Will be converted into 000030 using formatting strings.
    - occ: True: ground truth includes occluded pixels (disp_occ_0); False: non-occluded only (disp_noc_0)

    Returns tuple of:
    - left: int np.array containing left image
    - right: int np.array containing right image
    - disp: float32 np.array containing disparities
    - mask: bool np.array. True where ground truth exists
    """

    folder = "disp_occ_0" if occ else "disp_noc_0"

    full_id = f"{id:06d}"

    left = np.array(Image.open(f"{root}/image_2/{full_id}_10.png"))
    right = np.array(Image.open(f"{root}/image_3/{full_id}_10.png"))
    disp = np.array(Image.open(f"{root}/{folder}/{full_id}_10.png"))
    mask = disp > 0
    disp = disp.astype("float32") / 256

    return (left, right, disp, mask)
