# Terminology

Create with the help of Claude, meant as a guide for writing the report.

## Stereo basics

| Use                              | Meaning                                                                            | Avoid                                              |
| -------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------- |
| rectified stereo pair            | left and right images aligned so matching pixels share a row                       | "image pair" alone                                 |
| disparity (in pixels)            | horizontal offset between matching pixels; inversely proportional to depth         | "depth," when you mean disparity                   |
| disparity map                    | per-pixel disparity for the reference (left) image                                 | "depth map"                                        |
| semi-global matching (SGM)       | Hirschmüller's method: pixelwise matching cost, aggregated along multiple 1D paths | "SGBM," except when naming OpenCV's implementation |
| matching cost / cost aggregation | SGM's two stages                                                                   | —                                                  |
| invalid pixels                   | pixels where SGM produces no estimate                                              | mixing "holes," "missing," "gaps" (pick one)       |
| left-right consistency check     | discarding or scoring pixels where left- and right-referenced disparities disagree | "LR check," without defining it first              |
| occluded pixels                  | pixels visible in the left image but not the right                                 | "hidden pixels"                                    |

## Method

| Use                                       | Meaning                                                    | Avoid                                            |
| ----------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------ |
| refinement network                        | a network that corrects an existing disparity map          | "post-processor," "denoiser"                     |
| residual correction                       | the network predicts a correction added to SGM's disparity | "delta," "update"                                |
| dilated convolution                       | convolution with spaced kernel taps                        | "atrous," unless defined as a synonym            |
| receptive field                           | the input region that can affect one output pixel          | "context window"                                 |
| pre-activation residual block             | normalization and activation before each convolution       | "res block"                                      |
| zero-initialized output layer             | the untrained network outputs SGM's disparity unchanged    | "starts at SGM," without saying how              |
| heteroscedastic aleatoric uncertainty     | input-dependent noise in the data, predicted per pixel     | "confidence," unless the relationship is defined |
| Laplace (Laplacian) distribution, scale b | the error model; b is the expected absolute error          | "variance" (for a Laplacian it's 2b²)            |
| negative log-likelihood (NLL)             | the training loss                                          | "Laplacian loss," without defining it            |
| boundary weighting                        | higher loss weight near depth discontinuities              | "edge loss"                                      |

## Training

| Use                          | Meaning                                         | Avoid                                                                    |
| ---------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------ |
| pretraining / fine-tuning    | Scene Flow first, then KITTI                    | "transfer learning," unless defined                                      |
| Scene Flow (Driving subset)  | the synthetic dataset used                      | just "Scene Flow" (it also includes FlyingThings3D and Monkaa, not used) |
| synthetic-to-real domain gap | the difference between rendered and real images | "distribution shift," unless defined                                     |
| cosine annealing             | the learning-rate schedule                      | "cosine decay"                                                           |
| random crops                 | training on 320×640 patches                     | mixing "patches" and "crops"                                             |

## Evaluation

| Use                   | Meaning                                                                 | Avoid                                        |
| --------------------- | ----------------------------------------------------------------------- | -------------------------------------------- |
| end-point error (EPE) | mean absolute disparity error, in pixels                                | "average error"                              |
| D1 (KITTI's "D1-all") | fraction of pixels with error > 3 px **and** > 5% of the true disparity | "outlier rate," without the definition       |
| bad-3                 | fraction of pixels with error > 3 px                                    | —                                            |
| outlier               | a pixel counted by D1                                                   | using it loosely for "bad pixel"             |
| density               | fraction of ground-truth pixels with a prediction, before filling       | "coverage"                                   |
| sparse ground truth   | KITTI's laser-scanner disparities cover only some pixels                | —                                            |
| validation split      | the 43 held-out KITTI training scenes                                   | "test set" (KITTI's test server wasn't used) |
| sparsification curve  | the metric of the remaining pixels as the most uncertain are removed    | "error curve"                                |
| oracle                | ranking by true error, the best possible                                | "ideal"                                      |
| AUSE                  | area under the sparsification error: the AUC gap to the oracle          | —                                            |
| calibration           | whether predicted b matches the actual mean error                       | —                                            |
