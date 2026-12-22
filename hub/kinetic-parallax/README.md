---
language: en
license: mit
pipeline_tag: image-to-video
tags:
- novel-view-synthesis
- camera-pose
- computer-vision
- geometry
- robotics
- cpu
- opencv
---

# Kinetic Parallax v2

[**Turn a photo into a four-second camera sweep in Colab**](https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/benchmark/parallax_v2/try_parallax.ipynb)

Run all cells on CPU to try the chart below, or choose **Upload** to use one of your own photos. Pick left or right, then save the 640 × 360 MP4. The notebook center-crops to 16:9. It uses a preset camera path and keeps objects still. Edges can blur where the photo has no information.

Render a handheld camera move from one image and a known path. On 164 real MemoBench clips at 640 × 360, Parallax reached **0.73100 SSIM** across the 80 frames after the input. Twelve clips guided development.

![A wide calibration chart stays fixed on the left as the camera turns and returns on the right](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/demo.gif)

The wide demo uses a synthetic calibration chart. Watch the small lettering soften during the turn or [scrub through the frames](https://rizamohamed.com/kinetic/#parallax).

[Inspect the 164 clips](https://rizamohamed.com/kinetic/#comparison) · [Source and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/parallax_v2) · [Kinetic collection](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6)

## Parallax Detail at 640 × 360

[Download Parallax Detail](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-detail.zip?download=true) · [Scores and reproduction](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/detail)

On all 164 real MemoBench clips, Detail reached **0.73532 SSIM** and **19.693 dB** at native 640 × 360. At the same size, v2 scored 0.73432 and repeating the input scored 0.58637. Detail scored 0.73201 excluding the input frame. We selected settings on 12 clips. On the other 152, SSIM rose from 0.72973 to 0.73069. Compare scores at the same resolution.

Extract the Detail archive, install NumPy and OpenCV, then run `python demo.py` to generate a camera sweep. The v2 command below still runs the original model.

## Parallax Pulse at 128 × 128

[Download Pulse and the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-pulse.zip?download=true) · [Training and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/parallax_pulse) · [Paired scores](https://github.com/rizamohamedt/kinetic/blob/main/benchmark/parallax_pulse/scores.csv)

Pulse reached **0.66897 SSIM** on the same 84 real MemoBench clips excluded from fitting, up from 0.66645 for Fusion. It improved 55 of 84 clips. The 81-frame score includes the supplied image. On just the 80 predicted frames, SSIM rose from 0.66228 to **0.66483**. Earlier experiments evaluated these clips, and scenes may overlap.

Pulse estimates camera drift across several time windows and blends detail from seven depth projections. Extract the ZIP, install NumPy and OpenCV and run `python demo.py` to render pulse.mp4. Use `benchmark.parallax_pulse.model.predict` with a single 128 × 128 BGR image, camera path and intrinsics.

## Parallax Fusion at 128 × 128

[Download Fusion and the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-fusion.zip?download=true) · [Training and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/parallax_fusion) · [Paired scores](https://github.com/rizamohamedt/kinetic/blob/main/benchmark/parallax_fusion/scores.csv)

Fusion combines camera corrections with a learned blend of image details at different depths. On the same 84 real MemoBench clips excluded from fitting, SSIM rose from 0.66049 for Align to **0.66645**. Fusion improved 56 clips. Excluding the supplied image, it scored 0.66228. Earlier experiments evaluated these clips, and scenes may overlap.

Extract the ZIP, install NumPy and OpenCV and run `python demo.py` to render fusion.mp4. Supply your own 128 × 128 BGR image, camera path and intrinsics to `benchmark.parallax_fusion.model.predict`.

## Parallax Align at 128 × 128

[Download Align and the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-align.zip?download=true) · [Training, scores and cross-validation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/parallax_align)

Align learns to correct camera drift from 19,833 frame pairs. On 84 real MemoBench clips outside fitting, SSIM improved from 0.65081 for Motion to **0.66049**. Align improved 61 of those clips. The full mean of **0.67172 includes 80 training clips**. Excluding the input frame gives 0.66761 across all 164 clips. These figures describe an experiment within MemoBench.

Extract the ZIP, install NumPy and OpenCV and run `python demo.py` to render align.mp4. The model takes a single 128 × 128 BGR image, the full camera path and intrinsics.

## Experimental Parallax Motion at 128 × 128

[Download Motion and the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-motion.zip?download=true) · [Training and clip scores](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/parallax_motion)

Motion combines two estimates of camera translation. Across 164 real MemoBench clips it scored 0.64905 SSIM, including 44 clips used for fitting. On the other 120, Motion scored 0.64647 versus 0.64622 for Adaptive. The 95% interval for the difference includes zero. Extract the archive and run `python demo.py` with NumPy and OpenCV installed.

## Optional detail model for 128 × 128

[Download the CPU model and scores](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-adaptive.zip?download=true) · [Training and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark/adaptive)

The 163-parameter model adjusts fine detail using camera motion and local contrast. Across 164 real MemoBench clips, SSIM rose from 0.64769 to 0.64813. Twelve clips were used for fitting. On the other 152, SSIM rose from 0.63993 to 0.64035 and PSNR fell from 19.999 to 19.950 dB. The default package below retains v2.

## Run on CPU

Use Python 3.12. If you already extracted the [offline ZIP](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-parallax-v2.zip?download=true), start at the requirements step inside that folder.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-parallax --exclude "*.zip" --exclude "*.gif" --local-dir kinetic-parallax
cd kinetic-parallax
python -m pip install -r requirements.txt
python run.py --demo wide --output wide.mp4
```

Open `wide.mp4` for the 81-frame turn at 20 fps. For exact BGR pixels, use `--output wide.npy` to skip lossy compression. The handheld and wide demos run offline using NumPy and OpenCV, with no learned weights. The separate `--demo synthetic` route builds FastSyn with a C++17 compiler on its first run.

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

Each run uses the same 164 real [MemoBench](https://huggingface.co/datasets/tonyc54/MemoBench) clips and 81 frames per clip. Both inputs and references come from the original videos at the stated size. Each clip has equal weight.

| Size | Method | SSIM ↑ | PSNR (dB) ↑ |
| --- | --- | ---: | ---: |
| 128 × 128 | Parallax v1 | 0.64611 | 20.103 |
| 128 × 128 | **Parallax v2** | **0.64769** | **20.228** |
| 640 × 360 | Repeat first frame | 0.58637 | 17.099 |
| 640 × 360 | Kinetic Pose | 0.68162 | 17.931 |
| 640 × 360 | Parallax v1 enlarged from 128 × 128 | 0.72095 | 18.512 |
| 640 × 360 | **Parallax v2** | **0.73432** | **19.655** |

At 128 × 128, the average SSIM gain over v1 was small. Its paired 95% interval includes zero. Return-view PSNR rose from 18.963 to 19.215 dB. At 640 × 360, v2 improved SSIM on 158 of 164 clips against Pose. Compare rows at the same resolution. The SSIM window covers a different part of the image at each size.

The score includes frame zero. Removing it gives 0.64328 SSIM at 128 × 128 and 0.73100 at 640 × 360. Twelve real clips guided development. Earlier experiments used the full release. The remaining 152 clips scored 0.63993 and 0.72973 respectively. See [scores](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/clips.csv), [summary](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/summary.json), [controls](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/controls.csv) and [output hashes](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/outputs.csv).

## Where it fails

The full camera path must be available in advance. The renderer projects the opening image across five depths. The wide mode adds detail from the original image where the projection is reliable. A small colorful object at the top edge can fade even if it belongs there. Disocclusions may look blurred. The model cannot reconstruct unseen surfaces or infer an independent action. Image similarity does not measure grasp success or policy learning.

[Robot simulation in Kinetic Studio](https://huggingface.co/spaces/rizamohamed/kinetic) · [Robot recordings](https://huggingface.co/datasets/rizamohamed/kinetic-episodes) · [Kinetic documentation](https://rizamohamed.com/kinetic/docs/#models)
