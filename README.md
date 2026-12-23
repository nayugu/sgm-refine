# LURN: Lightweight Uncertainty-Aware Refinement of Semi-Global Matching

**[Project page](https://nayugu.github.io/projects/lurn/)** · **[Report](paper/report/main.pdf)**

<p align="center">
  <img src="paper/figures/pipeline_vertical.svg" alt="LURN model architecture" width="450">
</p>

## Demo

`scripts/demo.py` runs the trained model on two KITTI 2015 validation stereo
pairs (scenes 170 and 177, included in [demo/](demo/)). No dataset download is needed.

**Installation.** Python 3.10 (tested with 3.10.11). From the repo root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The demo itself needs only `torch`, `numpy`, `opencv-python`, `pillow` and
`matplotlib`; `requirements.txt` pins the exact versions we used, plus
what the notebooks and tests use (Jupyter, pandas, pytest, ruff).

**Run** (from the repo root):

```bash
python -m scripts.demo
```

For each pair it runs raw SGM (OpenCV), builds the network's 5-channel input,
and runs one forward pass of the trained LURN model
(`results/sceneflow_kitti_c32_bw_crop320/model.pt`) on CUDA, Apple MPS or CPU,
whichever is available. It writes one figure per pair to `demo/output/`
(`000170.png`, `000177.png`), with four panels: the left image, the raw SGM
disparity (holes in black), the refined disparity (same color scale), and the
predicted uncertainty b (log scale). It also prints the SGM and network time
per image.

Other images: `python -m scripts.demo --left a_left.png --right a_right.png`
(rectified pairs; the model was trained on KITTI-like scenes). See
`python -m scripts.demo --help` for all options.
