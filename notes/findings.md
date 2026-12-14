# Experiment findings

This document is an *initial* collection of every finding I could think of, drafted before writing the report. Some points were later revised or dropped after checking them against the figures; the final, verified versions are in the report.

- LURN substantially outperforms both raw and post-processed SGM on every metric.
- LURN fixes most of SGM's outliers, while breaking only a small fraction of SGM's correct pixels.
- Classical post-processing mostly *removes* bad pixels rather than fixing them: it improves accuracy only slightly, while discarding a sizable share of pixels that must then be filled in.
- LURN's improvement is consistent across scenes, not driven by a few.
- LURN improves most in SGM's holes and on ordinary pixels.
- Occluded pixels see a large improvement but remain by far the hardest region: their match is invisible in the right image, so their disparity can only be inferred from context, a form of aleatoric uncertainty.
- The uncertainty head recognizes occlusions without occlusion labels: b is far higher on occluded pixels, visible as a consistent high-uncertainty wedge at the left border.
- b ranks errors far better than the left-right check, coming much closer to the oracle.
- The full LURN pipeline (refinement plus b) beats the classical pipeline (SGM plus its left-right check) at every removal fraction.
- b captures the halos from SGM's edge fattening well.
- b is overconfident on fine structures and car bodies: these regions show errors but uniformly low b.
- The sparsification curve for b flattens at large removal fractions while the oracle keeps falling: the remaining errors are ones b can't distinguish, such as those overconfident regions.
- On car bodies, LURN also breaks some pixels SGM got right; likely cause: reflective paint.
- b is interpretable: it's in pixels, and estimates the expected error, rather than an abstract confidence score. (Supported by the calibration plot, if it shows close agreement.)
- Boundary weighting gives a small but consistent gain, at both crop sizes.
- Why boundary weighting's effect is small: SGM's largest errors (occlusions, textureless regions) aren't at depth edges, and on KITTI, sparse ground truth leaves many edges undetected.
- Larger training crops help consistently, in every matching pair.
- Larger crops help much more on Scene Flow than on KITTI, consistent with dense ground truth rewarding context.
- Zero-shot transfer from Scene Flow is worse than SGM itself.
- A standard low-learning-rate fine-tune made pretraining look harmful: it plateaued worse than training from scratch.
- With a full fine-tune, pretraining helps at 320×640 but not at 256×512, matching the much better 320×640 pretraining on Scene Flow itself.
- Lesson: the fine-tuning recipe matters as much as pretraining itself.
- On Scene Flow's dense ground truth, refinement halves EPE but barely moves D1: the remaining errors are fine detail that SGM's output and the left image can't resolve, which motivates giving the network the right image.
- Doubling the width roughly quadruples parameters and computation (quadratic in width), but runtime grows less, since a small network underuses the GPU.
- Halving the width costs noticeable accuracy, yet even the 16-channel network clearly beats post-processed SGM.
- Whether gains plateau from 32 to 64 channels: pending the 64-channel result.
- LURN adds only a small overhead on top of SGM on a GPU; on a CPU, it's slower than SGM itself.
- End-to-end networks remain far more accurate; LURN's value is cheaply improving existing SGM pipelines, with uncertainty.
- Limitations: one run per configuration; the validation split doubles as the test set; runtime compares CPU SGM with a GPU network.

## Organized findings

### Disparity accuracy: Does LURN beat SGM, and where?

- Overarching:
  - LURN substantially outperforms both raw and post-processed SGM on every metric.
  - LURN's improvement is consistent across scenes, not driven by a few.
  - LURN fixes most of SGM's outliers, while breaking only a small fraction of SGM's correct pixels.
  - Comparison: classical post-processing mostly removes bad pixels rather than fixing them: it improves accuracy only slightly, while discarding a sizable share of pixels that must then be filled in.
- LURN improves most in SGM's holes and on ordinary pixels.
- Occluded pixels see a large improvement but remain by far the hardest region: their match is invisible in the right image, so their disparity can only be inferred from context, a form of aleatoric uncertainty.

### Uncertainty b: How well does b predict error?

- b is directly interpretable: it's in pixels, and estimates the expected error, rather than an abstract confidence score. Refer to figure. (This is not something interesting but important to note up front.)
- Overarching:
  - The full LURN pipeline (refinement plus b) beats the classical pipeline (SGM plus its left-right check) at every removal fraction.
  - b ranks errors far better than the left-right check, coming much closer to the oracle.
- Concrete examples that it does what we expect:
  - (Place this near the top to stay as close as possible to the last paragraph from the previous subsection.) The uncertainty head recognizes occlusions without occlusion labels: b is far higher on occluded pixels, visible as a consistent high-uncertainty wedge at the left border.
  - b captures the halos from SGM's edge fattening well.
- Caveats:
  - The sparsification curve for b flattens at large removal fractions while the oracle keeps falling: the remaining errors are ones b can't distinguish, such as the overconfident regions below.
  - b is overconfident on fine structures and car bodies: these regions show errors but uniformly low b.
  - Example: on car bodies, LURN also breaks some pixels SGM got right; likely cause: reflective paint.

### Which design choices matter? (Order matches Methods: model, loss, training.)

- Overarching: every choice helps, but modestly; pretraining helps only with the right fine-tuning recipe.
- Channel width and cost
  - Doubling the width roughly quadruples parameters and computation (quadratic in width), but runtime grows less, since a small network underuses the GPU.
  - Halving the width costs noticeable accuracy, yet even the 16-channel network clearly beats post-processed SGM.
  - Whether gains plateau from 32 to 64 channels: pending.
  - On a GPU, LURN adds only a small overhead on top of SGM's runtime.
- Boundary weighting
  - Boundary weighting gives a small but consistent gain, at both crop sizes.
  - Notably, a likely reason its effect is small: SGM's largest errors (occlusions, textureless regions) aren't at depth edges, and on KITTI, sparse ground truth leaves many edges undetected. (This is a hypothesis.)
- Training: pretraining
  - Zero-shot transfer from Scene Flow is worse than SGM itself.
  - A standard low-learning-rate fine-tune made pretraining look harmful: it plateaued worse than training from scratch.
  - With a full fine-tune, pretraining helps at 320×640 but not at 256×512, matching the much better 320×640 pretraining on Scene Flow itself.
  - Lesson: the fine-tuning recipe matters as much as pretraining itself.
- Training: crop size
  - Larger training crops help consistently, in every matching pair.
  - Larger crops help much more on Scene Flow than on KITTI, consistent with dense ground truth rewarding context.
- Training: learning-rate schedule
  - The cosine annealing LR scheduler was very helpful.

### Conclusion

#### Limitations and future work

- End-to-end networks remain far more accurate; LURN's value is cheaply improving existing SGM pipelines, with uncertainty, at a small GPU overhead.
- On a CPU alone, LURN is slower than SGM itself.
- Specifically, LURN focuses on fixing big errors and is not so good at details.
  - On Scene Flow's dense ground truth, refinement halves EPE but barely moves D1: the remaining errors are fine detail that SGM's output and the left image can't resolve, which motivates giving the network the right image.
  - This is supported by evidence in uncertainty, which appears to focus primarily on finding big mistakes, and doesn't do so well on small ones.
- Other limitations: one run per configuration; the validation split doubles as the test set; runtime compares CPU SGM with a GPU network.
