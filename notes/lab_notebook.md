## 2026-11-25

- Set up repo, venv, ruff, pytest.
- Downloaded KITTI 2015 to ../datasets/kitti (data, calib, devkit).
- Read devkit readme. Disparity PNGs: uint16, divide by 256; 0 = invalid.
- Decision: train on occ (includes occluded pixels, which is where
  uncertainty should be high). Evaluate on both occ and noc.
- Idea: occluded pixels = valid in occ but not in noc. Use as an
  occlusion mask to check uncertainty.
- On KITTI, inputs are `image_2/*_10.png` and `image_3/*_10.png`, and labels are `disp_occ_0/*_10.png`.
- Observations on KITTI: Occlusion seems to primarily occur on the left border of the left camera, which the right camera cannot see. Only the car CAD models appear to have dense ground truths. The ground truths only cover roughly the bottom half of the images. Some reflective surfaces lead to gaps in the LiDAR. Some objects are removed from the disparity ground truth, like bikers. 
- Received SSH keys and set up access to Northeastern Research Cluster.


## 2026-11-26

- Set up D1 metric. D1 is a metric for counting
  mistakes. The absolute threshold allows for small mistakes. I.e. a 2 pixel disparity difference
  is very good. The relative threshold reflects % error in depth. In other words, a 5-pixel
  error for a close object is decent, but a 5-pixel error for a far object is terrible.
- Decision. D1 will be batchwise for efficiency. It will also return per-image-counts, because dataset
  level D1 is a result of individual counts and NOT the average of per-image or per-batch D1 rates.
- Decision: follow Google docstring formatting loosely.

## 2026-11-27
- Implemented D1 metric. Used Claude to generate unit tests.
- Implemented bad-N metric, with unit tests.
- Implemented EPE metric. Used Claude to generate unit tests.