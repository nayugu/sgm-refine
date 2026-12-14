# Demo images

Two stereo pairs from the KITTI 2015 stereo benchmark (training set, frame 10),
scenes 170 and 177. Both are in our validation split and appear in the paper's
figures.

| File | KITTI source |
| --- | --- |
| `000170_left.png` | `training/image_2/000170_10.png` |
| `000170_right.png` | `training/image_3/000170_10.png` |
| `000177_left.png` | `training/image_2/000177_10.png` |
| `000177_right.png` | `training/image_3/000177_10.png` |

Source: M. Menze and A. Geiger, "Object Scene Flow for Autonomous Vehicles,"
CVPR 2015. <https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo>

The KITTI images are licensed under the Creative Commons
Attribution-NonCommercial-ShareAlike 3.0 License (CC BY-NC-SA 3.0).

`python -m scripts.demo` (run from the repo root) writes its figures to `output/`.
