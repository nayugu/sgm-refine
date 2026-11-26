## 2026-11-25

- Set up repo, venv, ruff, pytest.
- Downloaded KITTI 2015 to ../datasets/kitti (data, calib, devkit).
- Read devkit readme. Disparity PNGs: uint16, divide by 256; 0 = invalid.
- Decision: train on occ (includes occluded pixels, which is where
  uncertainty should be high). Evaluate on both occ and noc.
- Idea: occluded pixels = valid in occ but not in noc. Use as an
  occlusion mask to check uncertainty.
- Waiting on RC for SSH keys.
- On KITTI, inputs are `image_2/*_10.png` and `image_3/*_10.png`, and labels are `disp_occ_0/*_10.png`.
- Observations on KITTI: Occlusion seems to primarily occur on the left border of the left camera, which the right camera cannot see. Only the car CAD models appear to have dense ground truths. The ground truths only cover roughly the bottom half of the images. Some reflective surfaces lead to gaps in the LiDAR. Some objects are ablated from the disparity ground truth, like bikers. 
- Set up access to Northeastern Research Cluster.