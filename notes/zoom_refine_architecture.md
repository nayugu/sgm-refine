# Uncertainty-zoomed refinement for high-resolution dense prediction

Architecture notes, December 2026. Follow-up to LURN.

Tentative title: **Pay for Errors, Not Pixels: High-Resolution Depth Refinement at Sublinear Cost**

Core premise: match computation to the scale of each error, so cost follows the errors rather
than the image size.

## Summary

Strong depth models run at low resolution; at 2K–4K their outputs are wrong mostly in thin
bands along depth boundaries. Existing high-resolution methods refine every tile (PatchFusion,
PatchRefiner, PRO), or every uncertain pixel (2K Retrofit), so their cost grows with the
number of pixels N. We instead place boxes around uncertain regions and resample each box to
a fixed 32×32 grid, so a single small ViT refines all boxes in one batch at a cost independent
of box size. Since errors lie along boundaries, which are curves, the number of boxes, and
hence the refinement cost, should grow like √N rather than N. Refinement repeats until the
predicted uncertainty falls below a target accuracy, stated in the task's own units.

Three components distinguish this design:

1. **Zoomed boxes.** Each box is resampled to a fixed size, so its cost does not depend on its
   size. This is the source of the √N scaling.
2. **Calibrated uncertainty in task units.** b is in pixels (stereo) or depth units
   (monocular). It decides which regions are boxed, sets a minimum box width in stereo, and
   gives a stopping rule with a direct meaning.
3. **Shared context.** Boxes attend to one another, and each receives global features from
   the scout.

**Main task: high-resolution stereo.** Here b also guarantees that the true match lies inside
the box, and we found no sparse-refinement method for stereo. **Second task: monocular depth
with a frozen foundation model**, to show generality and compare with 2K Retrofit.

## Pipeline

```
depth, uncertainty, boxes, features = Scout(left, right)

repeat:
    keep the boxes whose uncertainty is above the target τ, at most K
    if no boxes remain: stop
    crop each box from left, warped right, depth, and features; resize to 32×32
    correction, uncertainty = ViT(all crops in one batch, boxes attending to each other)
    add the correction to depth inside each box, and update uncertainty there
    find new boxes from the updated uncertainty
```

For monocular depth, the scout takes a single image and there is no warped right image.

## Components

**Scout.** A cheap pass over the whole image that gives an initial estimate, its uncertainty,
boxes, and features.

- Stereo, low resolution (KITTI, feasibility): SGM plus a LURN-sized network that sees the
  left image, the right image warped by d_sgm, the photometric error, d_sgm, and its mask.
- Stereo, high resolution (main): a coarse stereo network at low resolution (shared encoder,
  correlation along rows, a few transformer layers), or an existing stereo model run at
  reduced resolution.
- Monocular: a frozen depth foundation model at its native resolution, plus a small trained
  head for uncertainty, boxes, and features.

**Boxes.** As in FCOS, the scout predicts each location's distance to the box edges, so box
size follows the size of the uncertain region. In stereo, the horizontal extents also have a
floor set by b, so the match lies inside:

- left ≥ 3·b+, right ≥ 3·b- (a residual δ > 0 places the match further left)

Under a Laplace distribution, P(|error| > 3b) = e^-3 ≈ 5%. Boxes are at least 32 px, and
aspect ratios are clamped between 1:4 and 4:1.

**Refiner.** A small ViT: 32×32 crops, 2×2 patches (256 tokens), 4 layers, width 64–128.

- Input: image crop(s) (for stereo, left and right warped by d), d in box units, scout
  features, and the box's stretch factors (sx, sy).
- Output: a residual and a new b, in box units.
- One summary token per box attends across all boxes.
- Paste back each box's central region and blend overlaps; seams must not be visible.

**Stopping.** The target τ is the accuracy wanted. In stereo, with τ = 1 px, every pixel left
unrefined has P(|error| > 3 px) ≤ 5%, matching KITTI's outlier threshold. A maximum number of
iterations bounds latency. This holds only if b is calibrated.

## Scaling argument

Let N be the number of pixels, and suppose errors lie along depth boundaries.

- A low-resolution estimate upsampled to N pixels is blurred across each boundary by a band
  whose width grows like √N. Boundary length also grows like √N, so the uncertain area grows
  like N.
- **Per-tile or per-pixel refinement** costs in proportion to that area: O(N). A fixed
  fraction of pixels is also O(N).
- **Zoomed boxes** cost the same whatever their size. On the first pass, box width tracks
  the band width (√N), so covering a boundary of length √N takes a constant number of boxes.
  Each later pass halves the band, roughly doubling the boxes, until boxes reach native
  resolution: boundary length / 32 px, so O(√N) boxes. The last pass dominates, so the total
  is O(√N).

Going from 2K to 4K multiplies N by 4: per-pixel refinement should cost about 4× more,
zoomed boxes about 2× more.

Caveats:

- This is a model. It must be checked by plotting box count and refiner cost against
  resolution on real images.
- Regions with detail everywhere (foliage, fences) have errors over areas, not curves; both
  approaches are O(N) there.
- Per-pixel steps (upsampling, warping, pasting) remain O(N), but are cheap.
- Constants matter: at 2K, per-pixel refinement may still be cheaper.

## Training

- Loss: Laplace NLL (asymmetric in stereo) on the scout and on each refinement iteration.
- Refiner inputs: ground truth corrupted with Laplace noise of random scale, sometimes with b
  too small, so the refiner learns to recover from overconfidence.
- Unroll a fixed 2–3 iterations; adaptive stopping is for inference only.
- Box targets, if learned: boxes around connected regions of the ground-truth error map.

## Data and baselines

**Training.** UnrealStereo4K (synthetic, 2160×3840, stereo with dense ground truth): used by
PatchFusion, PatchRefiner, and PRO, and usable for both tasks. Scene Flow and KITTI for the
feasibility experiments.

**Zero-shot evaluation.** Middlebury 2014 (23 images, nearly 4K, dense disparity), ETH3D
(6048×4032, LiDAR), Booster (3008×4112, specular and transparent surfaces).

**Baselines.**

- Monocular: 2K Retrofit (2026), PRO (ICCV 2025), PatchRefiner and PatchRefiner V2,
  PatchFusion, BoostingDepth (CVPR 2021); the foundation model alone.
- Stereo: RAFT-Stereo and an efficient variant at full resolution, the same scout with dense
  tiled refinement, HITNet.

## Experiments

1. **Oracle (KITTI, existing data).** Boxes from the ground-truth error map, on saved LURN
   predictions; train only the refiner. Can a 32×32 ViT fix errors when told where they are?
2. **Error structure.** At 2K–4K, are a foundation model's errors concentrated along
   boundaries, and does their band width grow with resolution as assumed?
3. **Scaling.** Box count and refiner cost against resolution, compared with tiled and
   per-pixel refinement. The central experiment.
4. **High-resolution stereo.** Accuracy against compute on Middlebury, ETH3D, UnrealStereo4K.
5. **Monocular depth.** The same, against 2K Retrofit, PRO, and PatchRefiner.

Ablations: zoomed boxes against fixed tiles and against per-pixel refinement, at equal
compute; cross-box attention; ViT vs. CNN refiner; symmetric vs. asymmetric b.

Report: accuracy against compute as τ varies; calibration of b at each iteration; seam
artifacts; fraction of matches inside their box (stereo).

## Related work and positioning

- **Sparse refinement of high-resolution geometry:** 2K Retrofit (2026) refines high-entropy
  pixels on top of a frozen foundation model; its central insight, that errors are sparse,
  is shared. We differ in zoomed boxes (O(√N) rather than O(N)), uncertainty in task units
  with a stopping rule, and stereo.
- **Adaptive patch resolution:** BoostingDepth (CVPR 2021) feeds patches at resolutions
  chosen by edge density, a heuristic; we choose zoom from predicted uncertainty.
- **Tiled refinement:** PatchFusion (CVPR 2024), PatchRefiner (ECCV 2024), PatchRefiner V2
  (2025), PRO (ICCV 2025): refine every tile.
- **Refining uncertain regions only, other tasks:** PointRend (CVPR 2020), background matting
  (CVPR 2021), Mask Transfiner (CVPR 2022).
- **Confidence-adaptive computation for dense prediction:** Confidence Adaptive Anytime
  Pixel-Level Recognition (Liu, Darrell, Shelhamer, 2021). To read: likely per-pixel early
  stopping, O(N).
- **Zooming regions to a fixed size:** HAZN (ECCV 2016), Mask R-CNN (ICCV 2017), UI-Zoomer
  (2026).
- **Uncertainty-adaptive search in stereo:** CFNet (CVPR 2021), UCS-Net (CVPR 2020),
  DeepPruner (ICCV 2019), UGAC (ICCV 2023), BLMT-Stereo (CVPR 2026), URS-Stereo (2026).
- **Stereo and detection:** RAFT-Stereo (3DV 2021), HITNet (CVPR 2021), EFR (2024),
  FCOS (ICCV 2019), DETR (ECCV 2020).

To do: read 2K Retrofit in full (arXiv 2603.19964), and check that it does not use zoomed
crops. Follow citations forward from 2K Retrofit, BoostingDepth, and PointRend.

## Plan

- Target: CVPR 2028 (deadline around November 2027); WACV or BMVC as fallback.
- Approach Prof. Jiang once the oracle and the error-structure experiments look promising.

## Open questions

- Does box width track the error band width, as the scaling argument assumes?
- Is 32×32 enough context for large errors, such as occlusions?
- In monocular depth, b is in depth units, not pixels: is the predicted box extent alone
  enough to set the zoom?
- How many errors are confident, and so never boxed?
