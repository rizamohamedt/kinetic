---
language: en
license: mit
tags:
- robotics
- image-to-video
- view-synthesis
- cpu
- geometry
- rgbd
- lidar
datasets:
- CaryxAI/everyday-manipulation-3d-raw
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="../../web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic lidar</h1>
<p align="center">Project a phone photo and its depth map into new camera views.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">docs</a> ·
  <a href="https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6">models</a> ·
  <a href="https://github.com/rizamohamedt/kinetic-research">github</a>
</p>

The [CPU renderer](../../benchmark/pilots/phone/project.py) reconstructs a point cloud from the first frame. Each point contributes color to four nearby pixels in each target image. Closer points carry more weight. A soft coverage mask fills gaps with colors from the original image. There are no learned weights.

## Run locally

The [Files tab](https://huggingface.co/rizamohamed/kinetic-lidar/tree/main) includes the predictor source, [demo script](run.py) and [dependencies](requirements.txt).

Use Python 3.12 in the downloaded folder. The demo moves a camera past a raised tile on a grid. The tile shifts farther than the background because it is closer to the lens.

```sh
python -m pip install -r requirements.txt
python run.py --demo --output sweep.npy
```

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
