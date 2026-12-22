---
language: en
license: mit
tags:
- robotics
- image-to-video
- video-prediction
- lerobot
- so-101
- cpu
- geometry
datasets:
- mohsinarf/so101_pick_blue_cube_into_tray
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="../../web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic so-101</h1>
<p align="center">Predict a fixed-camera view of a robot arm from one image and its joint targets.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">docs</a> ·
  <a href="https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6">models</a> ·
  <a href="https://github.com/rizamohamedt/kinetic-research">github</a>
</p>

This CPU model projects a black SO-101 arm over a light tabletop and estimates when a blue cube moves. It uses explicit geometry and image warps. There are no learned weights, checkpoint downloads or remote inference calls.

## Run locally

The [Files tab](https://huggingface.co/rizamohamed/kinetic-so101/tree/main) includes the predictor source, [demo script](run.py) and [dependencies](requirements.txt).

From the model folder, use Python 3.12 with the two pinned dependencies.

```sh
python -m pip install -r requirements.txt
python run.py --demo --output demo.npy
```

The demo uses synthetic shapes and 120 example commands. To make a sample request and inspect the predicted array, run the following Python code in the same folder.

```python
import numpy as np
from run import demo_inputs, forecast

first_rgb, actions = demo_inputs()
np.savez("request.npz", first_rgb=first_rgb, actions=actions)
info = forecast(first_rgb, actions, "predicted.npy")
frames = np.load("predicted.npy", mmap_mode="r")
assert frames.shape == (120, 128, 128, 3)
print(info)
```

To forecast from a saved archive, run `python run.py --input request.npz --output predicted.npy`.

| Array | Shape and type | Meaning |
|---|---|---|
| `first_rgb` | 600 × 800 × 3, uint8 | Frame zero in RGB order from a fixed external camera |
| `actions` | T × 6, float32 | Commanded joint positions at 30 Hz, starting at frame zero |
| Output | T × 128 × 128 × 3, uint8 | Forecasts of frames 1 through T in RGB order |

Columns are shoulder pan, shoulder lift, elbow flexion, wrist flexion, wrist roll and gripper position. Use the [source dataset](https://huggingface.co/datasets/mohsinarf/so101_pick_blue_cube_into_tray/tree/1ba30676bf22502233f2ab6be8a6730de8e3ae24) command convention. Pass commands through index N−2 to score a recorded N-frame episode. The output excludes the input image. See [config.json](config.json) for the full schema.

## Evaluation on real recordings

The evaluation used all 40 demonstrations of a single cube-placement task. Episodes 0–5 informed the [development comparisons](../../benchmark/pilots/robot_v2/development_checks.csv). The selected method was frozen before evaluation on episodes 6–39. These are later recordings in the same setup. The dataset publisher labels the entire collection as train.

| Forecast | Development PSNR | Development edge F1 | Later PSNR | Later edge F1 |
|---|---:|---:|---:|---:|
| Repeat the first image | 15.023 dB | 0.6626 | 15.083 dB | 0.6535 |
| Original arm projection | 18.687 dB | 0.7124 | 18.238 dB | 0.6924 |
| Original arm and cube | 18.856 dB | 0.7174 | 18.337 dB | 0.6955 |
| Kinetic SO-101 | **20.893 dB** | **0.7199** | **20.067 dB** | 0.6884 |

On the 34 later episodes, this model reduced pooled RGB mean squared error by **67.5%** against repeating frame zero. Its PSNR improved over all three baselines on every episode. Edge F1 exceeded the static baseline in 28 of 34 later episodes. The original arm-and-cube model retained slightly better mean edge F1 there.

The [score report](../../benchmark/pilots/robot_v2/results/results.json) covers all 12,800 future frames, with 2,046 development and 10,754 later targets. Each frame was area-resized to 128 × 128. PSNR uses an episode's mean RGB squared error. Edge F1 uses grayscale, 3 × 3 Gaussian smoothing and Canny at thresholds 50 and 100 with L2 gradients. Precision and recall each allow one pixel of error per axis. Frame F1 is averaged within each episode. Both reported metrics weight episodes equally.

## How it works and where it fails

The [projector](../../benchmark/pilots/robot_v2/projection.py) receives the initial image and commands sequentially. For frame t it has at most commands through t−1. It delays the commanded motion by three further frames and advances 42% toward each delayed target. It blends sharp and softened silhouette projections, adds a shadow and preserves a fixed arm mount. The [underlying geometry](../../benchmark/pilots/robot_v2/original.py) approximates camera calibration, robot joint positions and the grasped region.

The dataset describes joint angles in degrees. The model applies six heuristic multipliers motivated by approximate joint travel. Neither the conversion nor the camera pose is measured calibration. Color segmentation depends on this specific black arm, pale table, blue cube and larger blue tray. If the initial regions cannot be identified, the CLI repeats the downscaled first image and reports `fallback: true`. No evaluated episode needed this fallback.

The recorded teleoperator commands can encode human feedback. The model cannot choose those commands, verify physical contact or recover hidden surfaces. Its scores measure conditional image forecasts in one camera setup. They do not demonstrate autonomous manipulation or generalization to a new robot.

## Sources

The recordings are from mohsinarf (2026), [SO-ARM101 — Pick Blue Cube into Blue Tray](https://huggingface.co/datasets/mohsinarf/so101_pick_blue_cube_into_tray), Physical AI Studio. The package includes aggregate and episode-level metrics, with no original footage or joint traces. The fixed link transforms were adapted to NumPy and millimetres from the [MuJoCo Menagerie SO-101 model](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101) under the [Apache 2.0 geometry license](../../benchmark/pilots/robot_v2/GEOMETRY-LICENSE.txt).
