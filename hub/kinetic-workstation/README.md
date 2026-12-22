---
language: en
license: mit
pipeline_tag: image-to-video
tags:
- novel-view-synthesis
- egocentric
- first-person-vision
- camera-pose
- robotics
- cpu
---

# Kinetic Workstation

Preview how a work surface moves through a head-mounted camera’s field of view using one image and gravity-aligned poses. Across 30 EMG-1 clips, Workstation reached **17.750 dB mean frame PSNR** against 17.123 dB for five depth planes. Six clips informed the design.

![A downward-facing camera moves across a synthetic tabletop with an orange disc](./demo.gif)

The synthetic desk demo uses the camera’s orientation to place the work surface. It needs no depth sensor.

[Source and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/pilots/emg_v2) · [Kinetic collection](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6) · [Kinetic Studio](https://huggingface.co/spaces/rizamohamed/kinetic)

## Run on CPU

Use Python 3.12 in a fresh virtual environment. The demo runs offline once the files and dependencies are installed.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-workstation --exclude "*.zip" --exclude "*.gif" --local-dir kinetic-workstation
cd kinetic-workstation
python -m pip install -r requirements.txt
python run.py --demo --output sweep.npy
python -c "import cv2, numpy as np; cv2.imwrite('strip.png', np.hstack(np.load('sweep.npy')[::20])[:, :, ::-1])"
```

Open `strip.png` to compare five frames. The full sequence is in `sweep.npy`.

## Supply a camera path

The [renderer](../../benchmark/pilots/emg_v2/workstation.py) projects pixels onto horizontal surfaces around 50 cm below the initial camera. A raised foreground layer approximates hands and objects near the lower center of the view. It runs on a CPU with no learned weights or depth sensor.

For your own sequence, run `python run.py --input clip.npz --output predicted.npy`. The NumPy archive takes four arrays.

| Key | Shape | Convention |
|---|---|---|
| `first` | 128 × 128 × 3 | Rectified RGB, uint8 |
| `cam` | T × 4 × 4 | Camera to world, metres, **world +Y down** |
| `K` | 3 × 3 | Fixed pinhole intrinsics after resizing to 128 × 128 |
| `time_s` | T | Strictly increasing timestamps in seconds |

Camera axes point right, down and forward. Preserve the direction of gravity when converting poses. A camera looking straight at the table has its optical +Z axis aligned with world +Y. The output is T × 128 × 128 × 3 RGB uint8. Index zero holds the input. Use `np.load("sweep.npy")[1:]` to inspect the predictions.

## Workstation pilot

The [EMG-1 3-channel v1.0.1](https://github.com/encord-team/EMG-1) pilot covers 30 rectified head-left clips from ten station-days. Each clip contributes 80 future images over about 2.67 seconds. The scores cover every pixel of all 2,400 targets and exclude frame zero.

| Method | RGB MSE ↓ | Pooled PSNR ↑ | Mean frame PSNR ↑ |
|---|---:|---:|---:|
| Repeat the input | 3,409.07 | 12.804 dB | 14.312 dB |
| Five depth planes | 1,748.39 | 15.704 dB | 17.123 dB |
| Workstation | **1,558.91** | **16.203 dB** | **17.750 dB** |

Pooled PSNR converts the overall RGB error to dB once. Mean frame PSNR averages individual frame scores. Six clips informed the hand-designed priors. On the 24 clips reserved for the revision, mean frame PSNR reached 17.603 dB against 14.157 dB for repetition. All clips had appeared in a previous baseline evaluation. See the [score breakdown](../../benchmark/pilots/emg_v2/results/summary.json).

The supplied odometry can incorporate later camera observations. The renderer assumes known motion and cannot predict how a person manipulates fabric. Smoothing can lower error while losing detail. Side views, incorrect gravity and unusual desk heights weaken the geometry.

Data credit goes to Vineeth Velmurugan and Encord for EMG-1, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot resized frames and derived numerical scores. This package contains no recordings.
