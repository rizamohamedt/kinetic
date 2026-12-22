---
language: en
license: mit
pipeline_tag: image-to-video
tags:
- novel-view-synthesis
- rgbd
- lidar
- point-cloud
- camera-pose
- robotics
- cpu
---

# Kinetic LiDAR

Reproject a phone photo along a recorded camera path using its aligned depth map. On 800 future frames from ten iPhone sessions, measured depth reached **17.059 dB pooled PSNR**, just 0.174 dB above a fixed plane. Both approaches used the recorded poses.

![On a synthetic checkerboard, a nearby orange disc shifts farther than the background](./demo.gif)

The demo moves the camera sideways. The orange disc is 42 cm from the camera and the grid is 85 cm away.

[Source and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/pilots/phone) · [Kinetic collection](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6) · [Kinetic Studio](https://huggingface.co/spaces/rizamohamed/kinetic)

## Run on CPU

Use Python 3.12 in a fresh virtual environment. The demo runs offline once the files and dependencies are installed.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-lidar --exclude "*.zip" --exclude "*.gif" --local-dir kinetic-lidar
cd kinetic-lidar
python -m pip install -r requirements.txt
python run.py --demo --output sweep.npy
python -c "import cv2, numpy as np; cv2.imwrite('strip.png', np.hstack(np.load('sweep.npy')[::20])[:, :, ::-1])"
```

Open `strip.png` to compare five frames. The full sequence is in `sweep.npy`.

## Supply a camera path

The [CPU renderer](../../benchmark/pilots/phone/project.py) reconstructs a point cloud from the first frame. Each point contributes color to four nearby pixels in each target image. Closer points carry more weight. A soft coverage mask fills gaps with colors from the original image. There are no learned weights.

For your own sequence, run `python run.py --input clip.npz --output predicted.npy`. The NumPy archive takes five arrays.

| Key | Shape | Convention |
|---|---|---|
| `first` | 128 × 128 × 3 | RGB, uint8 |
| `depth` | 128 × 128 | First-frame optical Z in metres, registered to RGB |
| `cam` | T × 4 × 4 | Camera to world, metres |
| `K` | 3 × 3 or T × 3 × 3 | Pinhole intrinsics at 128 × 128 |
| `time_s` | T | Strictly increasing timestamps in seconds |

Camera axes point right, down and forward. For Record3D, multiply each raw camera rotation on the right by `diag(1, -1, -1)` and keep its translation. Invalid depth samples use the median positive finite depth. The output is T × 128 × 128 × 3 RGB uint8 including the input at index zero. Use `np.load("sweep.npy")[1:]` to inspect the predictions.

## Phone pilot

Ten iPhone 12 Pro sessions from [Everyday Manipulation 3D](https://huggingface.co/datasets/CaryxAI/everyday-manipulation-3d-raw) contributed 80 targets each, about 5.3 seconds per clip. The scores include every target pixel and exclude frame zero. Pooled PSNR converts the overall RGB error to dB once. Mean frame PSNR averages individual frame scores.

| Method | RGB MSE ↓ | Pooled PSNR ↑ | Mean frame PSNR ↑ |
|---|---:|---:|---:|
| Repeat the input | 2,922.22 | 13.474 dB | 14.876 dB |
| Fixed 0.75 m plane | 1,332.11 | 16.885 dB | 18.202 dB |
| LiDAR map | **1,279.89** | **17.059 dB** | **18.395 dB** |

The camera path and fixed plane already explain most of the gain. Measured depth adds **0.174 dB** in pooled PSNR over that control. See the [score breakdown](../../benchmark/pilots/phone/results/summary.json).

The pilot used the smallest eligible archives from ten distinct sessions of two wearers in the public `train` split. This favors smaller recordings. ARKit poses can incorporate later camera observations. The renderer assumes a static world. Moving objects and newly visible surfaces can blur or disappear.

Data credit goes to CaryX AI for Everyday Manipulation 3D (raw RGB-D), 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot resized images and depth maps and derived numerical scores. This package contains no recordings.
