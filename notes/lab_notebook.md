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
- OpenCV 5.1.0
- Created explore_sgm.ipynb. Read through SGM documentation. Padded both images on the left by numDisparities columns before running SGBM, then cropped, to avoid OpenCV's invalid left border. For raw SGM, turned off left-right check, uniqueness check, and speckle filter. Used hyperparameters:
  - minDisparity=`0`,
  - numDisparities=`128`,  
  - blockSize=`5`,  
  - P1=`8 * 3 * 5**2`,
  - P2=`32 * 3 * 5**2`,
  - mode=`cv2.STEREO_SGBM_MODE_HH`
    - This means we use all 8 paths, instead of the preset 5, to more closely match the original paper 
- Visualized SGM's predictions and mistakes. 
  - Observed that SGM makes errors on glass and reflective surfaces. It also makes mistakes on textureless regions; these errors form coherent blobs bounded by textured edges (e.g., rails, lane markings), likely because the smoothness term dominates where the matching cost is uninformative. The other area where it makes mistakes is the left border, which, as we saw in [KITTI](../notebooks/explore_kitti.ipynb), is occluded in the right camera's view. 
- Calculated bad-3, D1, and EPE metrics on all 200 KITTI training scenes, consistent with the leaderboard's OCV-SGBM (10.3% vs. 10.9% D1), which suggests the pipeline is correct. 
  - Metric results
    - bad-3:   10.5%
    - D1:      10.3%
    - EPE:     2.284 px
    - Density: 94.4%
    - SGM time per image: 0.23 s (MacBook CPU)
  - Important to note: these metrics were measured on pixels that both had a ground truth and a prediction by SGM. However, the lightweight CNN this project plans to build yields a dense prediction. Therefore, to be fair, we have to establish a set of pixels that both methods will be measured on. SGM's raw output covers 94.4% of ground-truth pixels. Currently, I am leaning towards measuring against all pixels with ground truth, which means we will have to fill holes in the raw output from SGM. Some options are KITTI's devkit's interpolateBackground() for evaluation and the original 2008 SGM paper's "discontinuity preserving interpolation" for a post-processed SGM baseline.