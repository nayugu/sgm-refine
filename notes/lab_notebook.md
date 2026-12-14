# Lab Notebook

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
  - Padded SGM measured against pixels with ground truth and produced by SGM. I.e. gt_mask & sgm_mask.
  - Metric results
    - bad-3:   10.5%
    - D1:      10.3%
    - EPE:     2.284 px
    - Density: 94.4%
    - SGM time per image: 0.23 s (MacBook CPU)
  - Important to note: these metrics were measured on pixels that both had a ground truth and a prediction by SGM. However, the lightweight CNN this project plans to build yields a dense prediction. Therefore, to be fair, we have to establish a set of pixels that both methods will be measured on. SGM's raw output covers 94.4% of ground-truth pixels. Currently, I am leaning towards measuring against all pixels with ground truth, which means we will have to fill holes in the raw output from SGM. Some options are KITTI's devkit's interpolateBackground() for evaluation and the original 2008 SGM paper's "discontinuity preserving interpolation" for a post-processed SGM baseline.

## 2026-11-28

- Created `configs/kitti_split.json`: train = scenes 0–156 (157 scenes), val = scenes 157–199 (43 scenes). Ranges are inclusive.
  - Boundary chosen from `devkit/mapping/train_mapping.txt` (line i = scene i: date, raw drive, frame; empty line = drive not in public raw data) so that no known raw drive appears in both sets.
  - Train: 26 known drives. Val: 3 known drives (`2011_09_29_drive_0004`: 157–164, `2011_09_29_drive_0071`: 168–169, `2011_10_03_drive_0047`: 199). Shared known drives: none.
  - Caveat: 32 of 43 val scenes have empty mapping lines (165–167, 170–198), so their drives are unknown. Train also has unknown scenes (e.g. 151–154, 156). Leakage between unknown scenes can't be ruled out from the file, but since the file is ordered by date, the unknown val scenes most likely come from the Sept 29 / Oct 3 recordings, separate from the Sept 26 drives that make up most of train.
  - Consequence: val is mostly from different days than train, so it's a fairly strict test (possible lighting/location shift). Keep in mind when interpreting val results.
- Read kitti/devkit/cpp/io_disp.h "interpolateBackground".
- Implemented iterative interpolateBackground()

## 2026-11-30

- Evaluated iterative interpolate_background() ported from KITTI. Results:
  - Interpolate padded SGM and evaluate against pixels with ground truth. I.e. gt_mask.
  - Interpolated Results (Provisional since tests haven't been written yet):
    - bad-3:   13.8%
    - D1:      13.6%
    - EPE:     3.296 px
    - Density: 100.0%
    - SGM time per image: 1.58 s (SGM + interpolation)
  - Observations:
    - Density is 100.0% when evaluated against all samples (by construction), and no ValueError was raised. We also notice the runtime being much longer, likely because interpolation was implemented using nested for loops. Expectedly, all three error metrics increased, since we are now including pixels that SGM did not produce an output for, e.g. reflective surfaces or occluded pixels. It is important to note that this is somewhat different to the leaderboard's OCV-SGBM (13.6% vs. 10.9% D1), which suggests that post-processing may be necessary to accurately replicate the original SGM's results on pixels with ground truth, although this is only one possible explanation.
    - We may also calculate the number of outliers in the pixels filled:
      - Before interpolation: 10.3% of 94.4% were outliers
      - After interpolation: 13.6% of 100% are outliers
      - ( (100% *13.6%) - (94.4%* 10.3%) ) / (100% - 94.4%) = ~0.69
    - So roughly 70% of the filled pixels are outliers.
- Visualized interpolate_background().
- Generated unit tests for interpolate.py using Claude in tests/test_interpolate.py
- Implemented vectorized version of interpolate_background: vectorized_interpolate_background.
  - Extended test_interpolate.py to test the vectorized version using pytest.fixture.
  - Ran the vectorized version on all 200 samples from the training set of KITTI.
    - Vectorized Interpolated Results
      - bad-3:   13.8%
      - D1:      13.6%
      - EPE:     3.296 px
      - Density: 100.0%
      - SGM time per image: 0.24 s
    - Outputs are exactly the same, but far faster. SGM itself takes roughly 0.23 s, which means that iterative interpolation takes 1.58 - 0.23 = 1.35 s, whereas vectorized interpolation takes 0.24 - 0.23 = 0.01 s, over 100x faster!
  - Generated unit test of equivalence between the iterative and vectorized versions using Claude.
- Freezed exploration notebooks (explore_kitti and explore_sgm)
- Refactored codebase: move reusable code from the exploration notebooks into modules. Polished with Claude.
  - Moved load_occlusion_mask() into dataloaders/kitti.py, and split the PNG decoding out of load() into read_disparity(), so ground truth and saved predictions are read the same way.
  - Created stereo/ for stereo matching algorithms (used both as baselines and as the network's input).
    - Moved padded_stereo() into stereo/sgm.py, and added make_raw_sgm(), so the raw SGM settings are defined in one place.
  - Created scripts/run_sgm.py: precomputes raw SGM for KITTI scenes and saves the disparities in KITTI's format (uint16 PNG, disparity × 256, 0 = invalid), along with settings.json (SGM settings and OpenCV version) and timing.json (per-scene SGM time).
  - Created scripts/evaluate.py: scores any method's saved predictions (KITTI-format PNGs) on a chosen split (train / val / all, from configs/kitti_split.json).
    - Fills holes with vectorized interpolate_background() before scoring, then evaluates on all pixels with ground truth, so every method is scored on the same pixels.
    - Dataset-level metrics come from summed counts (KITTI rule). Also saves per-scene results to a CSV, for finding hard scenes (not for averaging).
    - Reports density before filling, since it's 100% by construction after.
    - Timing isn't measured here; it belongs to the method (e.g. run_sgm.py's timing.json).
  - Moved disparity writer into dataloaders/kitti.py
- Created round-trip test for KITTI disparity read/write
- Regression check: ran run_sgm.py + evaluate.py --split all, expecting to reproduce the notebook's results (bad-3 13.8%, D1 13.6%, EPE 3.296 px, density 94.4%).
  - Got bad-3 13.4%, D1 13.2%, EPE 3.026 px, density 94.1%. The density drop ruled out PNG rounding (max 1/256 px) as the cause.
  - Cause: KITTI's format uses a stored 0 for "invalid", so valid SGM disparities below 1/512 px were saved as 0 and read back as holes. Interpolation then filled them, quietly replacing some of SGM's worst errors (disparity 0 where the true disparity is several px) and making the baseline look ~0.4 pts better.
  - Confirmed: scene 1 alone has 4302 valid SGM pixels with disparity < 1/512.
  - Fix: save_kitti_disparity() stores valid pixels as at least 1 (1/256 px). Added a test that valid zero disparities stay valid.
- Observation: raw SGM outputs a disparity of ~0 for thousands of pixels per image. 0 means infinitely far, so outside the sky it's always wrong. To check later: where these pixels are (sky? padded left border? textureless regions?).
- Rerun after fix: bad-3 13.8%, D1 13.6%, EPE 3.296 px, density 94.4%. Matches the notebook exactly; run_sgm.py and evaluate.py verified.
- Fixed configs/kitti_split.json: it stored ranges ([157, 199]), which evaluate.py read as two scene IDs, so the first val run evaluated only 2 scenes. Regenerated it with full ID lists via scripts/make_kitti_split.py.
- Raw SGM on val (43 scenes): bad-3 14.9%, D1 14.6%, EPE 3.685 px, density 93.9% (before filling).
  - About 1 pt worse than on all 200 scenes (D1 13.6%), consistent with val coming mostly from different recording days. Some of the gap may be noise with only 43 scenes.
- Lessons learnt about research in general:
    1. Separate exploring from producing. Jupyter notebooks are great for exploring, but use scripts for actually running things.
    2. Split code by role.
    3. Define each thing in one place to avoid having things getting out of sync.
    4. Save intermediate results.
    5. Make outputs describe themselves. Save the settings you used to generate the predictions next to the predictions.
    6. Be paranoidly careful. Print metrics right then-and-there, run sanity checks, check edge cases, verify against a known answer, etc.
    7. Document your code well.
- Tuned SGM hyperparamters:
  - Added SGM tuning script and made SGM settings configurable.
  - Tuned raw SGM on the train split (block size 3/5/7 × num disparities 128/192). Best by D1: block size 5, 128 disparities (D1 13.3% on train), i.e. the existing settings. Raw SGM val results (D1 14.6%) are final.
  - SGM tuning on the train split (157 scenes):

      | Block size | Num disparities |        D1 |  EPE (px) | Time (s/img) |
      | ---------: | --------------: | --------: | --------: | -----------: |
      |          3 |             128 |     13.8% |     3.261 |         0.23 |
      |          3 |             192 |     13.9% |     3.468 |         0.33 |
      |      **5** |         **128** | **13.3%** | **3.183** |     **0.22** |
      |          5 |             192 |     13.3% |     3.430 |         0.33 |
      |          7 |             128 |     13.5% |     3.235 |         0.23 |
      |          7 |             192 |     13.5% |     3.504 |         0.33 |

    - Chose block size 5, 128 disparities (the existing settings). 192 disparities gives the same D1 but worse EPE and is ~50% slower, likely because the wider search adds wrong candidates for KITTI's mostly small disparities.
  - Saved SGM tuning results to results/ and break D1 ties by speed

## 2026-12-04

- Scene Flow Driving unpacked in /scratch/gu.nat/datasets/sceneflow: frames_finalpass_webp (922M), disparity (17G). Archives deleted after checking.
  - Structure: {15mm, 35mm}*focallength / scene*{forwards, backwards} / {fast, slow} / {left, right}. 8 sequences.
  - 8800 .webp and 8800 .pfm files = 4400 stereo frames × 2 views, matching the page (2 × 2 × (300 + 800)).
  - Notes for later: hold out whole sequences if validating on Scene Flow (consecutive frames are near-duplicates); check disparity ranges for both focal lengths before choosing SGM's range.
- Created and evaluated post-processed SGM:
  - Created builder make_postprocessed_sgm()
  - Evaluated post-processed SGM on KITTI:
    - Scenes:  200 (all)
          bad-3:   12.3%
          D1:      12.1%
          EPE:     2.993 px
          Density: 81.2% (before filling)
    - Scenes:  43 (val)
          bad-3:   13.4%
          D1:      13.1%
          EPE:     3.337 px
          Density: 79.9% (before filling)
  - Comparison to raw SGM:

      |                    | Split | D1    | bad-3 | EPE (px) | Density |
      | -----------------: | ----- | ----- | ----- | -------- | ------- |
      |            Raw SGM | all   | 13.6% | 13.8% | 3.296    | 94.4%   |
      | Post-processed SGM | all   | 12.1% | 12.3% | 2.993    | 81.2%   |
      |            Raw SGM | val   | 14.6% | 14.9% | 3.685    | 93.9%   |
      | Post-processed SGM | val   | 13.1% | 13.4% | 3.337    | 79.9%   |

  - Observations:
    - The density is around 13-14% lower.
    - Post-processing improves D1 by about 1.5% on both splits.
    - Narrows gap with leaderboard (12.1% is closer to 10.9%). Remaining gaps likely come from test vs. training settings and different settings.
    - We may also notice the network this paper proposes needs to beat 13.1% on the validation set to be better than classical post-processing.
  - Installed auto-formatting for markdown files and reformatted lab_notebook.md.

## 2026-12-05

- Compared against lightweight end-to-end stereo networks, using the comparison table in the LightStereo paper (Guo et al., ICRA 2025). EPE is on Scene Flow:

  | Method        | FLOPs (G) | Params (M) | EPE (px) | Time (ms) |
  | ------------- | --------: | ---------: | -------: | --------: |
  | StereoNet     |     85.93 |       0.40 |     1.10 |        20 |
  | HITNet        |     50.23 |       0.42 |     0.55 |        36 |
  | LightStereo-S |     22.71 |       3.44 |     0.73 |        17 |
  | LightStereo-M |     36.36 |       7.64 |     0.62 |        23 |

  - The smallest end-to-end networks (~0.4M params) are only ~4x larger than our planned model (~100k). They also work at 1/4 to 1/16 resolution, while ours runs at full resolution, so ours likely needs more compute than LightStereo-S. Need to check the table's resolution, GPU, and FLOP convention before citing.
- Decision: reframed the contribution as a lightweight add-on for existing SGM pipelines. It improves SGM's accuracy and adds per-pixel uncertainty at modest added cost, without replacing the pipeline. End-to-end networks are reference points, not the target to beat on accuracy.
  - Will measure the improvement over raw and post-processed SGM, uncertainty vs. the left-right check, and the added params, FLOPs, and runtime.
  - Related work should acknowledge lightweight end-to-end networks (HITNet, CoEx, LightStereo).
- Found a close architectural precedent: StereoNet's refinement network (Khamis et al., ECCV 2018). It takes disparity and color, uses 32 channels, and 6 dilated residual blocks (dilations 1, 2, 4, 8, 1, 1), and outputs a disparity residual. StereoDRNet and PCW-Net use similar refiners.
  - Our method is essentially StereoNet-style refinement applied to SGM, plus an uncertainty head.
  - Our receptive field is larger (dilations up to 32), to fix larger SGM failures like textureless regions, not just edges.
- Decided on model sizes:
  - Main model: 32 channels, 11 residual blocks (one dilated conv each), dilations 1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1, ~100k params.
  - Input: SGM disparity (holes set to 0, divided by 128), SGM validity mask, and left RGB (scaled to 0–1).
  - Two heads: a correction (zero-initialized, so the untrained network outputs SGM exactly), and log b for the Laplacian uncertainty.
- Implemented RefineNet (models/refine_net.py): pre-activation residual blocks, 2-channel zero-initialized head (correction, log b).
  - Params: 8 ch = 7,130; 16 ch = 26,930; 32 ch = 104,546.
- Used Claude to generate unit tests for RefineNet.

- Implemented Masked Laplacian negative log-likelihood loss at model/losses.py. Rationale in proposal.
  - Per pixel: |refined - gt| * exp(-log_b) + log_b, which is minimized when
    b = exp(log_b) equals the absolute error. Averaged over pixels with ground
    truth, or a weighted average if weight is given.

  - Clamped log_b at the suggestion of Claude to prevent overflow during exponentiation.
    - Clamp min, max = -5, 5, which maps to a range of roughly 0.007, 148 for b.
  - With weights, divides by the total weight over valid pixels, so weights change the balance between pixels, not the loss's overall scale.
    - Denominator clamped to at least 1e-8, so a crop with no ground truth can't produce nan.
  - Wrote unit tests for Laplacian NLL, of which 6 where written by Claude with instruction.

## 2026-12-06

- Implemented KittiRefineDataset in dataloaders/kitti_refine.py.
  - Generated unit tests with Claude.
  - Returns (x, gt, mask, scene_id). x is 5 channels: SGM disparity / DISP_SCALE (holes = 0), SGM mask, left RGB / 255. DISP_SCALE is imported from the model, so the scaling is defined in one place.
  - Training uses random crops; validation and prediction use full images (crop_size=None).
  - Wrote a small random_crop() instead of using torchvision's, so the input, ground truth, and mask are always cut at the same location, and crops are easy to bias later if needed.
  - Crop size: 256 x 512. Fits KITTI's ~375 x 1242 images, is clearly larger than the ~190 px receptive field, and is a common choice (e.g. PSMNet).
- Implemented scripts/train.py.
  - One folder per run (--run-dir) with config.json, train_log.csv, val_log.csv, and last.pt. A new run refuses to overwrite an existing folder.
  - Training length in iterations, not epochs (one KITTI epoch is only ~20 iterations at batch size 8).
  - --resume continues a run using its saved config.json; only --iters, paths, and --num-workers can change. --init-from starts a new run from a checkpoint's weights (for fine-tuning).
    - (Changed 12-07: --iters can no longer change on resume. A resumed run always trains to the total in its config.json, since extending a cosine-annealed run doesn't work cleanly.)
  - Decision: use the final checkpoint, not the best by validation D1. KITTI val is also where we report results, so selecting by it would be leakage. Validation is for monitoring only.
- Overfitting test (--overfit: train and validate on training scene 0):

  | Iteration |    D1 | EPE (px) |
  | --------: | ----: | -------: |
  |         0 | 19.7% |    5.381 |
  |       999 | 12.1% |    2.149 |
  |      5999 |  6.9% |    1.094 |

  - The loss and error fell steadily, so the pipeline (data, model, loss, optimizer) works, and the network has enough capacity. This shows memorization only, not generalization.
  - The starting D1 (19.7%) is higher than interpolated SGM because the untrained network outputs SGM with holes as 0. Compare against the interpolated SGM baselines.
  - Negative losses are expected: log b < 0 once the predicted uncertainty drops below 1 px.
- Speed test on KITTI (1000 iters, batch 8, crop 256x512, MacBook MPS):
  - 0 workers: 14:40 (~0.88 s/iter). 4 workers: 16:03 (~0.96 s/iter), slower because workers restarted every epoch (before persistent_workers was added).
  - 20k iters would take ~5 h on the Mac; too slow for several runs. Decision: train on the cluster.
- Validation after 1000 iters: D1 14.4% / EPE 2.92 px (0 workers), D1 13.6% / EPE 2.65 px (4 workers), vs. interpolated raw SGM 14.6% / 3.69 px.
  - EPE already beats both SGM baselines; D1 just passed raw SGM.
  - Same seed but different results (workers change the data order): ~1 pt of run-to-run noise. Don't over-read small differences between runs.
- Added elapsed time to train_log.csv, and persistent_workers to both DataLoaders.
- Added runs/ to .gitignore; run folders were already tracked, so removed them from Git with git rm -r --cached runs

Next: cluster setup, boundary weights, Scene Flow pipeline.

## 2026-12-07

- Cluster setup (Explorer): repo cloned to ~/projects/sgm-refine; Python 3.13.5 (only module available) with a venv.
  - The default PyTorch 2.14.1 failed: the GPU driver supports only CUDA 12.3. Installed torch 2.5.1+cu121 instead (Mac uses 2.14.1).
  - courses-gpu partition (24 h limit) works; GPU: Tesla V100-SXM2-32GB.
  - Copied KITTI to cluster scratch (rsync via the xfer node). Ran run_sgm.py on the cluster.
    - Regression check (evaluate.py --split all) matches the Mac exactly: bad-3 13.8%, D1 13.6%, EPE 3.296 px, density 94.4%.
    - SGM time: 0.461 s/image on a 2-core cluster node vs. 0.23 s on the Mac. Runtime comparisons must use the same hardware.
- First full training run (runs/kitti_c32): RefineNet 32 ch, KITTI only, 20k iters, batch 8, lr 1e-3, crop 256x512, no boundary weighting. Cluster: V100, ~0.46 s/iter (~2.5 h).
  - Final checkpoint (iter 19999) on val: D1 9.4%, bad-3 9.7%, EPE 1.70 px.
  - vs. post-processed SGM (13.1% / 3.34 px): D1 -3.7 pts (~28% fewer outliers), EPE about half.
  - Later need to confirm with predict.py + evaluate.py, so all rows of the results table use the same evaluation code.
  - Noticed that it learned quickly and then plateaued, with large fluctuations near the end. This suggests the step sizes were too large to continue optimization.
    - D1 plateaus around 8.3–10% after ~10k iters; val loss stays flat (no clear overfitting). The final checkpoint (9.4%) landed on a high fluctuation.
    - Hence, added a cosine annealing LR scheduler to train.py.
    - Scheduler state is saved in last.pt and restored on resume. Resume now always uses the saved total, since extending a cosine run doesn't work cleanly (to train longer, start a new run).
  - Launched runs/kitti_c32_cos: same settings, with cosine annealing.
- Created new Jupyter notebook to explore Scene Flow:
  - We may observe that the two focal lengths give images of the same shape and dtype, but the 15mm focal length is much more zoomed out.
  - Pillow reads the PFM files correctly, including orientation (checked: the near-leaves mask lines up with the image).
  - No NaNs in the 24 sample disparity maps. The loader will still mask non-finite values, since the dataset page warns they occur.
  - Disparity distributions on samples by percentiles [1, 50, 99]:
    35mm [  1.18628502  44.85857391 264.51272583]
    15mm [  0.53425848  39.54249954 264.51306152]
  - ~27% of pixels exceed SGM's 128-disparity range, all in the near road at the bottom. Found that cropping to the first 384 rows resolves almost all issues. The only exceptions were images with tree branches near the left edge, which would be invisible from the right camera anyway.
  - Decision: use both focal lengths, and all directions and speeds. With the crop, both stay within SGM's range.
  - Scene Flow validation (one held-out sequence) is only for monitoring: all Driving sequences likely share the same virtual town, so it isn't independent (Superseded: split by position along the drive, see below.).
  - Ran padded raw SGM on the samples, with the same config as the KITTI notebook.
      Frames:  24
      bad-3:   25.9%
      D1:      25.3%
      EPE:     7.525 px
  - This is far worse than on KITTI! Probably because almost all pixels have a ground truth, so SGM is graded everywhere, including the fine details and edges that KITTI's sparse ground truth rarely covers. Great news for pretraining!
  - We see that SGM struggles predictably. It errs on predicting the fine details in the trees (particularly around the edges), as well as areas with uniform color, such as the shadowed foreground. The errors form halos around objects, which are precisely SGM's classic edge fattening.
- Polished today's notebook entries with Claude.
- Plan (superseded by planned ablations below):
  - runs/kitti_c32_cos: KITTI only, 20k iters, cosine (the "no pretraining" ablation and fallback).
  - runs/sceneflow_c32: Scene Flow pretraining, 20k iters, lr 1e-3, cosine.
  - runs/sceneflow_kitti_c32: KITTI fine-tuning, 10k iters, lr 2e-4, cosine, --init-from sceneflow_c32 (main result).
  - Next code: Scene Flow loader + dataset class, run_sgm.py Scene Flow mode, boundary weights, predict.py.
- Planned ablations:
  - A (main result): Scene Flow pretraining -> KITTI fine-tuning, with boundary weights.
  - B: same as A, without boundary weights. A vs. B tests boundary weighting.
  - C: KITTI only, without boundary weights (runs/kitti_c32_cos). B vs. C tests pretraining. Also the fallback.
  - Each comparison changes exactly one thing. A and B can run in parallel on courses-gpu.
  - Training budgets differ: C is 20k KITTI iters, while A and B are 20k Scene Flow + 10k KITTI. This is the usual way to compare pretraining; state it in the paper.
  - Boundary weights need to be implemented before Scene Flow pretraining, since A uses them.
  - Dropped due to time, to mention as future work: the dilated-convolution ablation, and the 16-channel model.
- Implemented boundary_weights() in models/losses.py: Sobel edges on the ground truth (only in fully valid 3x3 windows), spread with a peak-normalized Gaussian; weight = 1 + (boundary_weight - 1) * band.
  - The defaults were tuned by eye on the Scene Flow sample (training data), such that the road is not included in the weight map, but there is enough margin around edges to cover SGM's halos. Found that threshold=2.5 px and sigma=1.5 px work well.
  - Foliage gets heavily weighted (many real depth jumps between leaves). Defensible, since SGM's errors concentrate there too, but it means the weighting is partly "foliage weighting."
  - On KITTI, boundaries are only partly detected, since sparse ground truth rarely gives fully valid 3x3 windows at edges.
  - Lowered the boundary weight from 3 to 2, since SGM's errors on Scene Flow are also large away from edges (shadowed road, scanline streaks), and the boundary band already covers much of the image through foliage.
  - Kept the clamp instead of normalizing: summed bands weight edge density (foliage) over edge presence (car outlines), and per-image normalization makes weights depend on image content.
  - train.py: --boundary-weight defaults to 2 (the full method); ablations pass 1. Resumed runs from before this change default to 1.
- runs/kitti_c32_cos (run C) finished: same settings as kitti_c32, plus cosine annealing.
  - Final checkpoint (iter 19999) on val: D1 8.1%, bad-3 8.4%, EPE 1.60 px.
  - Stable: D1 within 8.12–8.27% over the last 4k iters (constant lr: 8.3–10%).
  - vs. post-processed SGM: D1 -5.0 pts (38% fewer outliers), EPE about half.
- Created Scene Flow pipeline:
  - Implemented sceneflow.py and generated unit tests with Claude.
  - Added a Scene Flow mode to run_sgm.py: outputs keep each frame's path relative to frames_finalpass_webp/, as 16-bit PNGs.
  - save_kitti_disparity now raises an error if writing fails (cv2.imwrite fails silently, e.g. if the folder doesn't exist).
  - Local test on the 24 sample frames: ~0.2 s/frame on the Mac.
  - Launched SGM on all 4,400 frames on the cluster (slurm/sgm.sbatch, courses partition).
  - Slurm logs were buffered (Python block-buffers output to files); changed to python -u in job scripts to allow for live printing.
  - Inspected the data: all 8 sequences render the same continuous drive, so a frame's number gives its position along the drive (e.g. 15mm and 35mm frame 0001 had identical disparity statistics). Holding out a whole sequence would leak.
    - Verified sequence lengths on the cluster: fast 300 frames, slow 800.
    - Decision: split by position along the drive (configs/sceneflow_split.json). The last 15% of every sequence is validation, and the 5% before it is dropped as a buffer, so near-duplicate frames at the cutoff don't end up in both sets. Expected: ~3,520 train, ~660 val frames.
  - Implemented SceneFlowRefineDataset (dataloaders/sceneflow_refine.py): same sample format as KITTI, frames passed in from split_frames.
  - Added Scene Flow mode to train.py, with an empty-split check, and --overfit support.
    - make_dataloaders now runs before initialize, so a data error can't leave a half-created run folder.
  - Smoke test on the Mac (--overfit, 20 iters): runs end to end. Starting D1 23.5% matches SGM on Scene Flow (zero-initialized head).
- SGM finished on all 4,400 Scene Flow frames on the cluster (4,400 PNGs in $DATA/sceneflow_sgm_raw).
- Launched Scene Flow pretraining for runs A and B in parallel (courses-gpu, 20k iters, lr 1e-3, cosine):
  - A: runs/sceneflow_c32_bw (boundary_weight 2, the default).
  - B: runs/sceneflow_c32 (--boundary-weight 1).
  - Both got a Tesla P100 (12 GB), not the V100 used for the KITTI runs, so training times aren't comparable across runs. Runtime numbers for the paper should be measured separately, on one machine.
- Queued run D (runs/kitti_c32_cos_crop320) on courses-gpu: same as run C, but crop 320x640 instead of 256x512 (--boundary-weight 1 to match C). Waiting on QOSMaxJobsPerUserLimit (2 running jobs per user); starts automatically when A or B finishes.
  - Tests whether more context per crop helps: with a ~193 px receptive field, only ~16% of pixels in a 256x512 crop see their full context, vs. ~29% at 320x640.
  - If D clearly beats C (well over 1 pt D1), rerun Scene Flow pretraining with 320x640 crops (sceneflow_c32_bw_crop320, sceneflow_c32_crop320). Otherwise keep 256x512 everywhere.
- Scene Flow val D1 stayed flat (~46–47%) for the first 2k iters of pretraining, while on KITTI it had dropped from 16% to 12% by then. Val loss (3.4–7.3) was also far above train loss (~2).
- Used Claude to write scripts/debug_sceneflow.py to check whether the pipeline was broken, or the val stretch was just different. It compares a checkpoint with the untrained network (which returns SGM unchanged, thanks to the zero-initialized head) on 51 evenly spaced train frames and 51 val frames, as full frames.
  - Ran it on a CPU node (sharing partition), since my 2 running jobs fill the courses-gpu limit.
  - Confirmed the split on the full dataset: 3,520 train, 660 val frames, as expected.
  - Results, runs/sceneflow_c32 (run B) at iter 3000:

    | Frames | Model           |    D1 | EPE (px) |
    | ------ | --------------- | ----: | -------: |
    | Train  | untrained (SGM) | 36.6% |    12.85 |
    | Train  | checkpoint      | 35.7% |     6.55 |
    | Val    | untrained (SGM) | 45.2% |    17.15 |
    | Val    | checkpoint      | 43.5% |     9.11 |

  - The pipeline works: EPE roughly halves on both train and val frames, so the improvement transfers to the held-out stretch of the drive.
  - D1 barely moves on either. On dense ground truth, D1 is dominated by fine-detail errors (foliage, thin structures, edge halos), which refinement from SGM + the left image can't resolve. The network fixes large errors (holes, gross outliers), which shows up in EPE, but many pixels stay above the 3 px threshold.
  - The val stretch (end of the drive) is harder for SGM itself: 45% vs. 37% D1 untrained, which explains the higher val numbers.
  - Decision: let both runs finish. Monitor Scene Flow pretraining by EPE, not D1. Whether pretraining helps is decided by KITTI fine-tuning (B vs. C).

- Next: KITTI fine-tuning (10k iters, lr 2e-4, cosine), predict.py, and the paper!
  - A: runs/sceneflow_kitti_c32_bw, --init-from runs/sceneflow_c32_bw/last.pt
  - B: runs/sceneflow_kitti_c32, --init-from runs/sceneflow_c32/last.pt, --boundary-weight 1

## 2026-12-08

- Scene Flow pretraining finished (20k iters, val):
  - A (sceneflow_c32_bw): D1 45.7% -> 38.2%, EPE 18.15 -> 7.45 px.
  - B (sceneflow_c32): D1 45.7% -> 38.4%, EPE 18.15 -> 7.21 px.
  - D1 did improve by ~7.5 pts, mostly in the second half as the lr decayed. A and B are essentially tied, so boundary weighting made no measurable difference on Scene Flow.
- Run D (kitti_c32_cos_crop320) finished: D1 7.61%, bad-3 7.84%, EPE 1.50 px, vs. C's 8.14% / 8.39% / 1.60. Over the last 4k iters, D stayed within 7.58–7.71% and C within 8.12–8.27%, so the ~0.5 pt gain is likely real.
- Decided to run the full pipeline at both crop sizes, and report all of them, so no crop is chosen by looking at KITTI val. (First planned to only fine-tune at 320x640, then switched to 320x640 in both stages, so the main configuration is consistent.)
  - 256x512 pipeline: pretraining sceneflow_c32_bw / sceneflow_c32 (done), fine-tuning sceneflow_kitti_c32_bw / sceneflow_kitti_c32. Compared with C. (Superseded: fine-tuning rerun with the matched recipe, see below.)
  - 320x640 pipeline: pretraining sceneflow_c32_bw_crop320 / sceneflow_c32_crop320, fine-tuning sceneflow_kitti_c32_bw_crop320 / sceneflow_kitti_c32_crop320. Compared with D.
  - Chose 320x640 as the main configuration before seeing the fine-tuning results, since it was hypothesized in advance and D supports it.
  - Stayed at 320x640 rather than larger: it has a matching KITTI-only baseline (D), most of the context benefit (~29% of pixels see their full receptive field), and safe memory/time on the P100. Larger crops are future work.
- Fine-tuning settings: 10k iters, lr 2e-4, cosine, --init-from the matching pretraining run; B-variants keep --boundary-weight 1. (Superseded: matched recipe, see below.)
- Queued everything on courses-gpu (2-job limit): the 256x512 fine-tunes are running; the 320x640 pretraining runs (jobs 12499142, 12499143) wait for a slot; their fine-tunes (12499280, 12499281) start after them via --dependency=afterok.
- The first fine-tunes (10k iters, lr 2e-4) finished:
  - sceneflow_kitti_c32_bw: D1 9.52%, EPE 1.68 px. sceneflow_kitti_c32: D1 9.48%, EPE 1.65 px. Both worse than C (8.14% / 1.60).
  - Iter 0 (pretrained, before fine-tuning) was 32–34% D1, worse than SGM itself: zero-shot transfer from Scene Flow hurts. Fine-tuning recovered quickly (~11.6% by iter 500), but plateaued at ~9.5% from ~6k iters.
  - Likely cause: the recipe, not pretraining. lr 2e-4 is meant to preserve pretrained weights, but these needed to adapt a lot. Both runs plateaued at the same level.
  - Caught this mid-run, before the 320x640 fine-tunes started with the same recipe.
- Decision (made after seeing this result): fine-tune with C's exact KITTI recipe (20k iters, lr 1e-3, cosine), so pretraining vs. no pretraining differs only in the starting weights. Kept the 10k/2e-4 runs as a finding.
  - Cancelled jobs 12499280/12499281, and resubmitted the 320x640 fine-tunes with the matched recipe.
  - Queued the matched 256x512 fine-tunes: sceneflow_kitti_c32_bw_matched and sceneflow_kitti_c32_matched. Moved them to the gpu partition, which has its own job limit.
- 320x640 pretraining finished. sceneflow_c32_bw_crop320: Scene Flow val D1 35.8%, EPE 5.65 px, vs. 38.2% / 7.45 px at 256x512. The larger crop helps much more on Scene Flow (~2.5 pts) than on KITTI-only training (~0.5 pts), consistent with dense ground truth benefiting more from context.
- All matched fine-tunes finished (KITTI val, final checkpoints):

  | Run                                | Pretraining | BW  | Crop    |    D1 | bad-3 | EPE (px) |
  | ---------------------------------- | ----------- | --- | ------- | ----: | ----: | -------: |
  | C (kitti_c32_cos)                  | none        | no  | 256x512 | 8.14% | 8.39% |     1.60 |
  | B (sceneflow_kitti_c32_matched)    | SF          | no  | 256x512 | 8.18% | 8.44% |     1.54 |
  | A (sceneflow_kitti_c32_bw_matched) | SF          | yes | 256x512 | 7.83% | 8.11% |     1.53 |
  | D (kitti_c32_cos_crop320)          | none        | no  | 320x640 | 7.61% | 7.84% |     1.50 |
  | B (sceneflow_kitti_c32_crop320)    | SF          | no  | 320x640 | 7.25% | 7.52% |     1.45 |
  | A (sceneflow_kitti_c32_bw_crop320) | SF          | yes | 320x640 | 7.08% | 7.36% |     1.46 |

  - Main result (A, 320x640): D1 7.08% vs. 13.1% for post-processed SGM, 46% fewer outliers.
  - Boundary weighting helps at both crops (-0.35 pts at 256x512, -0.17 at 320x640): small but consistent.
  - Pretraining helps at 320x640 (-0.36 pts vs. D), but not at 256x512 (tied with C), matching the better 320x640 pretraining on Scene Flow itself.
  - The larger crop helps in every matching pair (~0.5–0.8 pts).
  - Caveat: one run per configuration, so differences of a few tenths of a point are close to run-to-run noise.

## 2026-12-11

- Used Claude to write scripts/predict.py, scripts/benchmark.py, and scripts/export_results.py.
- Predicted and evaluated all 8 KITTI runs with predict.py + evaluate.py (val). All match the training logs (e.g. main run: D1 7.1%, EPE 1.455 px), so the training-time validation and the official evaluation agree. Log in notes/eval_all.log.
- Benchmark (one machine: Intel Xeon E5-2680 v4, 4 cores; Tesla P100), medians over the 43 val scenes:
  - Raw SGM (CPU): 543 ms. Post-processed SGM (CPU): 535 ms.
  - RefineNet: 48.9 ms (GPU), 1333 ms (CPU).
  - Raw SGM + RefineNet (GPU): 592 ms, i.e. the network adds ~9% to SGM on this machine.
  - RefineNet: 104,546 params, 47.9 GMACs (~96 GFLOPs) per 374x1238 image. HITNet is ~50 GFLOPs, so ours needs ~2x the compute (full resolution), with ~4x fewer params.
  - All RefineNet variants share one architecture, so one benchmark covers every row.
- Explorer emergency maintenance announced (capacity halved Saturday evening, Dec 12), so moved everything off the cluster: runs and predictions copied to the Mac with rsync, and each run's config, logs, final metrics, and weights (model.pt, ~0.4 MB) exported into results/ and committed.
- Plan: uncertainty evaluation (sparsification curves and AUSE, network b vs. SGM's left-right check), figures, then writing.
- Implemented eval/uncertainty.py: sparsification_curve, oracle, auc, ause. Unit tests generated with Claude; all 121 tests pass.
  - Added d1_numpy to eval/metrics.py (wraps d1, so D1 is defined in one place). Caught swapped thresholds with a hand-computed test.
  - The D1 oracle can't sort by error (a larger error isn't always an outlier, because of the 5% rule), so it removes outliers first: max(0, O - k) / (N - k).
  - AUSE = AUC(method) - AUC(oracle), always >= 0; lower is better.
- Used Claude to write scripts/eval_uncertainty.py, stereo/sgm.py:right_disparity (flip-and-swap trick), and eval/uncertainty.py:lr_score (|d_L(x) - d_R(x - d_L)|, +inf where uncheckable).
- Uncertainty results, main run, KITTI val (4,161,605 pooled pixels, removal fractions 0–98%, 50 steps):
  ![Sparsification Curves](../results/uncertainty/sceneflow_kitti_c32_bw_crop320/sparsification.png)

  | Ranking                    | AUSE (EPE) | AUSE (D1, %) |
  | -------------------------- | ---------: | -----------: |
  | b (refined)                |      0.220 |         0.40 |
  | Left-right check (refined) |      0.523 |         2.65 |
  | Random (refined)           |      1.132 |         6.66 |
  | Left-right check (SGM)     |      0.883 |         4.62 |

  - b is ~2.4x (EPE) and ~6.6x (D1) closer to the oracle than the left-right check. Removing the 10% least confident pixels by b drops D1 from 7.1% to ~2%; the left-right curve stalls at ~2–3%.
  - Mean b: 9.15 px on occluded pixels vs. 0.83 px on visible ones (~11x), learned without occlusion labels.
  - Sanity check: random-ranking AUCs match the plain metrics x 0.98 (e.g. EPE 1.423 vs. 1.455 x 0.98).
  - Caveat: the left-right score describes SGM, not the refined disparity, so it's partly disadvantaged there; it's still far behind b on SGM's own predictions.
- Decided not to include post-processed SGM: it has no continuous uncertainty, and its main filter is the left-right check thresholded, which the continuous score already covers.
- Next: check calibration (summary.json), figures, writing.

## 2026-12-12

- Launched a width comparison, KITTI only, matching D (320x640 crop, 20k iters, lr 1e-3, cosine, --boundary-weight 1):
  - runs/kitti_c64_cos_crop320 (64 channels, ~4x params), on a V100 (requested with --gres=gpu:v100-sxm2:1 for its 32 GB).
  - runs/kitti_c16_cos_crop320 (16 channels).
  - Together with D (32 channels), tests accuracy vs. size.
  - Both finished on V100s: 64 channels in 3 h 22 min (0.61 s/iter), 16 channels in 59 min (0.18 s/iter).
  - 16 channels, from its training log: D1 8.99%, EPE 1.71 px, vs. D's 7.61% / 1.50. Halving the width costs ~1.4 pts, but it still has ~31% fewer outliers than post-processed SGM with ~27k params.
- Decided against a 64-channel full pipeline at first (~24 h estimated). Reversed after measuring the actual 64-channel speed (~8 h):
  - Pretraining runs/sceneflow_c64_bw_crop320 on the gpu partition (separate job limit). Default 4 data-loading workers; data loading wasn't a bottleneck (0.60 s/iter).
  - Fine-tuning runs/sceneflow_kitti_c64_bw_crop320 on a V100, then predict + evaluate, both chained with --dependency=afterok.
  - Main configuration (320x640, boundary weighting, matched recipe), so it compares directly with the main model and with kitti_c64_cos_crop320.
  - Pretraining was consistently ahead of the 32-channel run on Scene Flow, by ~2.5–3 pts D1 (e.g. 35.7% vs. 38.6% at iter 7500), already matching the 32-channel run's final result.
- Post-processing (predict, evaluate, benchmark at 16/32/64 channels on one V100) chained to the two KITTI-only width runs, via slurm/post_process.sbatch.
- Didn't git pull on the cluster while jobs depended on the repo: each step loads the code when it starts.
- Made the paper figures in notebooks/figures.ipynb (figure code written with Claude): error grid, error vs. uncertainty, sparsification curves, regions and outliers, per-scene scatter, calibration.
  - Unified colors: ours vivid blue (the only saturated color, thicker lines), SGM in warm tones, references in gray.
  - Error grid: methods as rows, scenes as columns, top 35% of each image cropped (no ground truth there), so the panels are large enough to read.
  - Error grid uses the KITTI devkit error colors (error relative to the D1 threshold), so outliers stand out directly. A log-scale inferno made even 1–2 px errors look bad.
  - Added a fifth row: each pixel's D1 outlier status from raw SGM to ours (correct in both, fixed, broken, outlier in both).
  - Shown scenes (170, 177): 72.5% of SGM's outliers fixed, 2.52% of SGM's correct pixels broken, vs. 63.0% and 1.94% pooled over val. Higher than pooled because these scenes have large SGM failures (e.g. the shadowed road in 177).
  - Caveat: dilation (3x3 max) favors the higher status codes, so broken and outlier-in-both look slightly larger than they are.
  - Error vs. uncertainty: b is compared with the local mean error (mean |error| over 9x9 neighborhoods, ground-truth pixels only), on the same log scale. b predicts the expected error, so a single pixel's error is one noisy draw (for a Laplacian, ~37% of pixels exceed their b).
  - Cut the training-curve figure: it didn't answer any of the paper's questions. Its findings (cosine vs. constant lr, the low-lr plateau) go in the text.
- Bug: the left images were shown with swapped channels (a BGR -> RGB flip on images PIL already loads as RGB), visible as blue tail lights. Fixed.
- Used Claude to clean up figures.ipynb: regrouped into setup, results, helpers, tables, and figures; removed unused code.
- Added Table B (ablations): the six runs with matched KITTI training (20k iters, lr 1e-3), at both crops. The low-lr runs are discussed in the text only.
- Added LaTeX export: main_results, ablations, and uncertainty go to paper/tables/ as booktabs tabulars, best value per column in bold, all numbers read from the results. The uncertainty table leaves out SGM + left-right check, since it uses SGM's oracle.
- Results tables, as exported to paper/tables/ (KITTI val):

  | Method             |   D1 (%) | bad-3 (%) | EPE (px) |
  | ------------------ | -------: | --------: | -------: |
  | Raw SGM            |    14.64 |     14.88 |     3.68 |
  | Post-processed SGM |    13.15 |     13.37 |     3.34 |
  | RefineNet (ours)   | **7.08** |  **7.36** | **1.46** |

  | Pretraining | Boundary weighting | Crop    |   D1 (%) | bad-3 (%) | EPE (px) |
  | ----------- | ------------------ | ------- | -------: | --------: | -------: |
  | –           | –                  | 256x512 |     8.13 |      8.38 |     1.60 |
  | ✓           | –                  | 256x512 |     8.17 |      8.44 |     1.54 |
  | ✓           | ✓                  | 256x512 |     7.83 |      8.10 |     1.53 |
  | –           | –                  | 320x640 |     7.60 |      7.84 |     1.50 |
  | ✓           | –                  | 320x640 |     7.24 |      7.51 | **1.45** |
  | ✓           | ✓                  | 320x640 | **7.08** |  **7.36** |     1.46 |

  | Ranking              | AUSE EPE (px) | AUSE D1 (%) |
  | -------------------- | ------------: | ----------: |
  | Predicted *b* (ours) |     **0.219** |    **0.40** |
  | Left-right check     |         0.523 |        2.65 |
  | Random               |         1.131 |        6.66 |

- Low-lr runs (discussed in the text only, not in Table B):

  | Run                               | D1 (%) | bad-3 (%) | EPE (px) |
  | --------------------------------- | -----: | --------: | -------: |
  | `sceneflow_kitti_c32` (low lr)    |   9.48 |      9.70 |     1.65 |
  | `sceneflow_kitti_c32_bw` (low lr) |   9.51 |      9.75 |     1.68 |

  - Both fine-tuned with lr 2e-4 for 10k KITTI iters (256x512 crop), so they plateau well above the matched runs at the same crop (7.83–8.17% D1).
- Density: every RefineNet run is 100% dense. Raw SGM is 93.9% and post-processed SGM 79.9% dense; their holes are filled for evaluation.

- Region analysis (val, pooled):

  | Region   | Raw SGM D1 (%) | RefineNet D1 (%) |
  | -------- | -------------: | ---------------: |
  | Other    |          10.38 |             4.76 |
  | SGM hole |          62.41 |            26.59 |
  | Occluded |          98.71 |            66.63 |

  - RefineNet fixed 63.0% of SGM's outliers, and turned 1.94% of SGM's correct pixels into outliers.
- Limitation, visible in two figures: on car bodies, b is overconfident, and RefineNet breaks some pixels SGM got right. Likely reflective paint?

## 2026-12-13 to 2026-12-14

- Explorer went down for maintenance. The 64-channel fine-tune was cancelled at iter 13,600 of 20k. Its val D1 was already 6.6% at iter 13,500, below the 32-channel main model's 7.08%. No GPUs came back before the deadline, so it was dropped.
- Width comparison (KITTI only, 320x640): 16 ch 8.99%, 32 ch 7.60%, 64 ch ~7.1% D1. Diminishing returns: halving costs ~1.4 pts, doubling gains ~0.5, while params and FLOPs grow ~4x.
- Benchmarks on one machine (Xeon Gold 6132, 4 cores; V100). Raw SGM takes 375 ms on the CPU. LURN adds 15 / 23 / 54 ms on the GPU at 16 / 32 / 64 ch (4% / 6% / 14%), and 280 / 678 / 1745 ms on the CPU.
- Renamed RefineNet to LURN (Lightweight Uncertainty-aware Refinement Network). RefineNet is already an existing segmentation network (Lin et al., CVPR 2017).
- Observations on the uncertainty:
  - b is consistently somewhat overconfident. Below b ≈ 0.3 px, the actual error stops decreasing and stays near 0.4 px, which is also where the EPE sparsification curve plateaus.
  - b outlines object boundaries sharply, but is uniformly low inside compact objects like cars and tree trunks, even where the error is high. On large surfaces like the road, it tracks the error well.
  - LURN broke SGM's correct disparity on a car's side mirror (scene 170), and b did not flag it. Both outputs come from the same features, so they fail together.
- Replaced the regions figure's right panel with a scatter of all ground-truth pixels: 83.7% correct in both, 9.2% fixed, 1.7% broken, 5.4% outlier in both. Consistent with the pooled D1s.
- Read the closest prior work.
  - Detect-Replace-Refine also refines a disparity map from the left image only. It finds residual correction works best when few input pixels are wrong, and replacement works better for large errors. Gains over residual-only on KITTI are modest.
  - CCNN learns confidence from the disparity map alone.
  - RAFT-Stereo reaches 1.96% D1 on KITTI's test set, and ~5.7% bad-3 zero-shot (different evaluation set), vs. LURN's 7.36% bad-3 after fine-tuning.
- Wrote the report in the NeurIPS 2020 template, 8 pages, structured after Vaswani et al.
  - Decision: cut the per-scene and width figures, and the boundary-weights figure's ground-truth panel, to fit 8 pages. No appendix or Broader Impact, since the template allows nothing else after page 8 and the assignment requires exactly five sections.
  - Disclosed OpenCV's SGM, the ported KITTI interpolation, and AI use.
- Added scripts/demo.py. It runs SGM and LURN on two KITTI pairs in demo/, verified against predict.py.
- Submitted the report and the code.
- Created presentation in PowerPoint and submitted as PDF.
