---
language: en
license: mit
pipeline_tag: image-to-video
tags:
- novel-view-synthesis
- robotics
- computer-vision
- geometry
- cpu
- opencv
- numpy
datasets:
- tonyc54/MemoBench
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/#parallax"><img src="../../web/kinetic.png" width="82" alt="Kinetic"></a>
</p>
<h1 align="center">Kinetic Parallax v2</h1>
<p align="center">Turn one image and a camera path into 81 views on a CPU.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/#parallax">Play the demo</a> ·
  <a href="https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-parallax-v2.zip?download=true">Download ZIP</a> ·
  <a href="https://github.com/rizamohamedt/kinetic/tree/main/benchmark/parallax_v2">Source and tests</a> ·
  <a href="https://rizamohamed.com/kinetic/#comparison">Inspect all 164 real clips</a>
</p>

[![Calibration target and the predicted view at frame 20](../../benchmark/parallax_v2/preview.png)](https://rizamohamed.com/kinetic/#parallax)

The left image is the starting view. The right shows the prediction after the camera turns. Drag the [replay slider](https://rizamohamed.com/kinetic/#parallax) to see where detail softens and what happens on the way back.

## Try it locally

Download and extract the ZIP above, or fetch the individual files with the Hugging Face CLI.

```sh
hf download rizamohamed/kinetic-parallax --exclude "*.zip" --local-dir kinetic-parallax
cd kinetic-parallax
python -m pip install -r requirements.txt
python run.py --demo wide --output wide.mp4
```

Use Python 3.12. The handheld demos need NumPy and OpenCV. They run offline with no GPU, training or checkpoint. Use `--output wide.npy` for exact pixels. The MP4 preview plays at 20 fps and uses lossy compression. The separate `--demo synthetic` route builds FastSyn with a C++17 compiler on its first run.

## Supply a camera path

```sh
python run.py --input scene.npz --scene handheld --output predicted.npy
```

Save the input with `np.savez("scene.npz", first=first, cam=cam, K=K)`.

| Key | Shape | Meaning |
| --- | --- | --- |
| `first` | H × W × 3 | OpenCV BGR uint8, 128 × 128 or 640 × 360 pixels (width × height) |
| `cam` | T × 4 × 4 | OpenCV camera-to-world poses, X right, Y down, Z forward, translation in approximate metres |
| `K` | T × 3 × 3 | Pinhole intrinsics in pixels at the supplied image size |

The output has shape T × H × W × 3 and includes the opening image. T ranges from 1 to 2048. When you resize, scale the first and second rows of K by the width and height ratios. For long sequences, iterate over `parallax_v2.predict(first, cam, K)` to keep only one output at a time.

The default `--scene auto` follows MemoBench camera conventions. It selects handheld if every element of the first pose lies within 0.1 of identity. Other poses select `--scene outdoor`, which expects a Z-up world and a 128 × 128 input. For 640 × 360 use `--scene handheld`.

## Real-video results

Each run uses the same 164 real MemoBench clips and 81 frames per clip. Both inputs and references come from the original videos at the stated size. Each clip has equal weight.

| Size | Method | SSIM ↑ | PSNR (dB) ↑ |
| --- | --- | ---: | ---: |
| 128 × 128 | Parallax v1 | 0.64611 | 20.103 |
| 128 × 128 | **Parallax v2** | **0.64769** | **20.228** |
| 640 × 360 | Repeat first frame | 0.58637 | 17.099 |
| 640 × 360 | Kinetic Pose | 0.68162 | 17.931 |
| 640 × 360 | Parallax v1 enlarged from 128 × 128 | 0.72095 | 18.512 |
| 640 × 360 | **Parallax v2** | **0.73432** | **19.655** |

At 128 × 128, the average SSIM gain over v1 was small. Its paired 95% interval includes zero. Return-view PSNR rose from 18.963 to 19.215 dB. At 640 × 360, v2 improved SSIM on 158 of 164 clips against Pose. Compare rows at the same resolution. The SSIM window covers a different part of the image at each size.

The score includes frame zero. Removing it gives 0.64328 SSIM at 128 × 128 and 0.73100 at 640 × 360. Twelve real clips guided development. Earlier experiments used the full release. The remaining 152 clips scored 0.63993 and 0.72973 respectively. See [scores](../../benchmark/parallax_v2/scores/clips.csv), [summary](../../benchmark/parallax_v2/scores/summary.json), [controls](../../benchmark/parallax_v2/scores/controls.csv) and [output hashes](../../benchmark/parallax_v2/scores/outputs.csv).

## Where it fails

The full camera path must be available in advance. The renderer projects the opening image across five depths. The wide mode adds detail from the original image where the projection is reliable. A small colorful object at the top edge can fade even if it belongs there. Disocclusions may look blurred. The model cannot reconstruct unseen surfaces or infer an independent action. Image similarity does not measure grasp success or policy learning.

[Robot simulation in Kinetic Studio](https://huggingface.co/spaces/rizamohamed/kinetic) · [Robot recordings](https://huggingface.co/datasets/rizamohamed/kinetic-episodes) · [Kinetic documentation](https://rizamohamed.com/kinetic/docs/#models)
