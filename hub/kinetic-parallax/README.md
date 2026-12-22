---
language: en
license: mit
tags:
- image-to-video
- novel-view-synthesis
- robotics
- geometry
- cpu
datasets:
- tonyc54/MemoBench
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="../../web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic parallax</h1>
<p align="center">Render a camera sweep from one image and a supplied camera path on a CPU.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">docs</a> ·
  <a href="https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6">models</a> ·
  <a href="https://github.com/rizamohamedt/kinetic-research">github</a>
</p>

Parallax uses two geometric renderers. Real3 smooths handheld camera motion and blends projections across five depth planes. FastSyn uses a ground plane and distant surfaces for synthetic scenes with a vertical Z axis. Both fill unseen regions using colors from the first view. There are no learned weights or training steps.

## Try a sweep

The [Files tab](https://huggingface.co/rizamohamed/kinetic-parallax/tree/main) includes the predictor source, [demo script](run.py) and [dependencies](requirements.txt).

Use Python 3.12 in a writable copy of this folder. The first synthetic run compiles FastSyn with a C++17 compiler that supports Clang or GCC vector types. The handheld renderer uses NumPy and OpenCV.

```sh
python -m pip install -r requirements.txt
python run.py --demo synthetic --output sweep.npy
python run.py --demo handheld --output handheld.npy
```

The demo turns away from a generated calibration pattern and returns to it. To save a contact sheet of the synthetic sweep, run the following in Python.

```python
import cv2
import numpy as np

frames = np.load("sweep.npy", allow_pickle=False)
assert frames.shape == (81, 128, 128, 3)
cv2.imwrite("sweep.png", np.hstack(frames[::20]))
```

## Supply your own camera path

```sh
python run.py --input scene.npz --output predicted.npy
```

| NPZ key | Shape | Meaning |
| --- | --- | --- |
| `first` | 128 × 128 × 3 | Initial uint8 image in OpenCV BGR order |
| `cam` | T × 4 × 4 | Camera-to-world matrices with X right, Y down and Z forward in camera coordinates |
| `K` | T × 3 × 3 | Pinhole intrinsics in pixels of the 128 × 128 image |

The output is a uint8 BGR array of shape T × 128 × 128 × 3, including the initial image. T can range from 1 to 2048. Use `np.savez("scene.npz", first=first, cam=cam, K=K)` to prepare an archive. When resizing images, scale the first and second rows of the intrinsic matrices by the corresponding width and height ratios.

The default route follows the camera conventions of [MemoBench](https://huggingface.co/datasets/tonyc54/MemoBench). If each entry of the first pose is within 0.1 of identity, the clip uses Real3. Other poses use FastSyn. For a different convention, select `--scene handheld` or `--scene outdoor` explicitly. The handheld path assumes translations approximately in meters. FastSyn expects world Z to point up. Its optional `--workers` flag accepts 1 to 6 CPU threads.

## Evaluation

The local evaluation resampled each clip to 81 frames and resized to 128 × 128 before scoring. Each clip contributes equally. SSIM uses grayscale and PSNR uses all three channels. The score includes the supplied image, which receives 1.0 SSIM and 99 dB for an exact match. Revisit PSNR uses separately sampled references for the annotated real return phase.

| Group | Clips | SSIM | PSNR (dB) | Revisit PSNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| All | 360 | 0.55335 | 18.871 | |
| All excluding frame zero | 360 | 0.54777 | 17.869 | |
| All excluding every initial pose and lens match | 360 | 0.50603 | 16.667 | |
| Real | 164 | 0.64611 | 20.103 | 18.963 |
| Real outside development | 152 | 0.63875 | 19.907 | 18.736 |
| Synthetic | 196 | 0.47574 | 17.840 | |
| Repeat the initial image on all clips | 360 | 0.42679 | 17.087 | |

Design choices drew on 12 real and 12 synthetic clips. Earlier methods had already been evaluated across the release. See [aggregate metrics](../../benchmark/research/scores/summary.csv), [per-clip scores](../../benchmark/research/scores/clips.csv) and [pixel hashes and development flags](../../benchmark/research/scores/outputs.csv). In these files the method name `real3` covers the combination of Real3 and FastSyn. The synthetic branch gave identical output hashes to Sprint on all 196 synthetic clips.

## Limits

The complete camera trajectory must be available before rendering. Estimated trajectories can carry information from later frames. The method cannot predict an object's independent motion or recover hidden details. Depth uncertainty can cause double edges and blur. The handheld filter can suppress genuine forward movement. Repeated camera poses can inflate pixel similarity, and the scores depend on image size and sampling. These measurements cover only the pixel metrics in the [MemoBench study](https://arxiv.org/abs/2606.27537). They do not establish object permanence, physical accuracy or robot control performance.
