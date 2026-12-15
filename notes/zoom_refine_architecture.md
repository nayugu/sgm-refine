# Uncertainty-zoomed refinement for stereo

Architecture notes, December 2026. Follow-up to LURN.

## Summary

LURN's errors are concentrated: its 20% least confident pixels contain 92% of its outliers.
We propose to refine only those regions, and to re-match there using the right image. A dense
scout cleans up SGM's disparity and predicts its uncertainty b, in pixels. Boxes are placed
around uncertain regions, sized so the true match lies inside. Each box is resampled to
32×32, so one small ViT refines all boxes in a single batch. This repeats until b falls below
a target accuracy everywhere.

Three components distinguish this design:

1. **Zoom set by uncertainty.** b sets each box's minimum width, so one fixed-size refiner
   handles errors of any size.
2. **Detector-style boxes.** As in FCOS, the scout predicts box edges; boxes vary in size and
   shape, and are batched with RoIAlign.
3. **Shared context.** Boxes attend to one another, so no box is refined in isolation.

## Pipeline

```
SGM(left, right) ─► d_sgm
Scout(left, right, d_sgm) ─► d, b, boxes, features

repeat:
    keep boxes with b > τ (at most K)
    if none: stop
    crops ← RoIAlign(left, right warped by d, d, features), each 32×32
    Δ, b  ← ViT(crops), with attention across boxes
    paste Δ, b back into d, b
```

## Components

**Scout.** LURN with the right image added, and box heads. It removes SGM's scattered speckle
densely, which boxes would handle poorly, and leaves large errors (holes, occlusions) to the
refiner.

- Input, 9 channels at full resolution: left (3), right warped by d_sgm (3), photometric
  error |left − warped right| (1), d_sgm (1), valid mask (1).
- Body: LURN's dilated residual stack, initialized from LURN's weights.
- Output: d, an asymmetric uncertainty (b-, b+), box edges and a score at 1/8 resolution,
  and features for the refiner.

**Warping.** x_src = x − d, bilinear. Warp at full resolution before cropping, since the match
lies d pixels to the left. In SGM's holes, warp with the hole-filled d_sgm.

**Boxes.** A residual δ > 0 places the match further left, so the horizontal edges are bounded
by the uncertainty:

- left = 3·b+ + softplus(raw), right = 3·b- + softplus(raw)
- top, bottom = softplus(raw), for context only

Under a Laplace distribution, P(|error| > 3b) = e^-3 ≈ 5%, so a box contains the match about
95% of the time if b is calibrated. Boxes are at least 32 px, and aspect ratios are clamped
between 1:4 and 4:1.

**Refiner.** A small ViT: 32×32 crops, 2×2 patches (256 tokens), 4 layers, width 64–128.

- Input: left crop, right crop warped by d, d in box units, scout features, and the box's
  stretch factors (sx, sy).
- Output: a residual and new b, in box units, converted back to pixels with sx (disparity
  is horizontal).
- One summary token per box attends across all boxes.
- Paste back each box's central region; blend overlaps.

**Stopping.** b is in pixels, so the target τ is the accuracy wanted. With τ = 1 px, every
pixel left unrefined has P(|error| > 3 px) ≤ 5%, matching KITTI's outlier threshold. A
maximum number of iterations (e.g. 4) bounds latency. This holds only if b is calibrated.

**Cost** (estimate, to be measured).

| Part | GMACs (KITTI) |
|---|---|
| Scout | ~49 |
| Refiner, per iteration, 64 boxes | ~5–17 |
| Warps, RoIAlign | < 0.1 |

## Training

- Loss: asymmetric Laplace NLL on the scout and on each refinement iteration.
- Refiner inputs: ground truth corrupted with Laplace noise of random scale, sometimes with b
  too small, so the refiner learns to recover from overconfidence.
- Unroll a fixed 2–3 iterations; adaptive stopping is for inference only.
- Data: Scene Flow pretraining, KITTI fine-tuning, as for LURN.

## Experiments

1. **Oracle.** Boxes from the ground-truth error map, on saved LURN predictions; train only
   the refiner. Can a 32×32 ViT fix errors when told where they are?
2. **Scout.** Does adding the right image improve LURN? D1, EPE, AUSE, per region.
3. **Boxes from b.** Threshold b, no learned boxes. The gap to the oracle is the value of
   better box prediction.
4. **Full model.** Learned boxes, cross-box attention, iteration.

Main ablation: zoomed boxes against a fixed tile grid, at equal compute. Others: cross-box
attention, symmetric vs. asymmetric b, ViT vs. CNN refiner.

Report: accuracy against compute as τ varies; calibration of b at each iteration; fraction of
matches inside their box; comparison with lightweight stereo networks (MobileStereoNet,
HITNet, StereoVAE); zero-shot on Middlebury and ETH3D.

## Later: without SGM

Replace the scout with a coarse matcher: a shared encoder to 1/16 resolution, correlation
along rows (12 bins for a 192 px range), and a few transformer layers. Boxes and refiner are
unchanged. Estimated 15–25 GMACs in total, with no SGM. SGM can still be given as an optional
input. This would show the refiner works with any initial estimate.

## Related work

- **Refining uncertain regions only:** PointRend (CVPR 2020), background matting (CVPR 2021),
  Mask Transfiner (CVPR 2022), 2K Retrofit (2026).
- **Zooming regions to a fixed size:** HAZN (ECCV 2016), Mask R-CNN (ICCV 2017), UI-Zoomer
  (2026).
- **Uncertainty-adaptive search in stereo:** CFNet (CVPR 2021), UCS-Net (CVPR 2020),
  DeepPruner (ICCV 2019), UGAC (ICCV 2023), BLMT-Stereo (CVPR 2026), URS-Stereo (2026).
- **Refining stereo:** StereoNet (ECCV 2018), HITNet (CVPR 2021), StereoVAE (2023),
  EFR (2024).
- **Detection and attention:** FCOS (ICCV 2019), DETR (ECCV 2020), STTR (ICCV 2021).

None combines the three components above for stereo, as far as a quick search shows. Check
citations forward from HAZN, PointRend, and EFR before claiming novelty.

## Open questions

- Is asymmetric b worth it over symmetric b?
- Is the scout's 193 px receptive field, plus cross-box attention, enough global context?
- How many errors are confident, and so never boxed?
