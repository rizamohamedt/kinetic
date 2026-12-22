---
language: en
license: mit
pipeline_tag: image-to-video
tags:
- video-prediction
- action-conditioned
- robot-manipulation
- robotics
- so-101
- cpu
- geometry
---

# Kinetic SO-101

Preview a recorded SO-101 joint sequence from one fixed-camera image. Across 34 later cube-placement episodes, the forecast averaged **20.067 dB PSNR** against 15.083 dB for repeating the first image. All recordings used the same camera and tabletop.

![A synthetic black arm moves over a light table with a blue cube and tray](./demo.gif)

The demo feeds 120 example commands to the arm projector. The right panel starts with the first predicted frame. The model takes commands as input and cannot choose actions.

[Source and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/pilots/robot_v2) · [Kinetic collection](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6) · [Kinetic Studio](https://huggingface.co/spaces/rizamohamed/kinetic)

## Run on CPU

Use Python 3.12 in a fresh virtual environment. The demo runs offline once the files and dependencies are installed.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-so101 --exclude "*.zip" --exclude "*.gif" --local-dir kinetic-so101
cd kinetic-so101
python -m pip install -r requirements.txt
python run.py --demo --output demo.npy
python -c "import cv2, numpy as np; cv2.imwrite('strip.png', np.hstack(np.load('demo.npy')[::24])[:, :, ::-1])"
```

Open `strip.png` to compare five frames. The full sequence is in `demo.npy`.

## Supply joint targets

This CPU model uses explicit geometry and image warps to project a black SO-101 arm and estimate when a blue cube moves. It has no learned weights.

Run this example from the same folder to create an input archive and inspect its forecast.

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
