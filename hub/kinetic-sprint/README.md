---
language: en
license: mit
tags:
- robotics
- image-to-video
- view-synthesis
- cpu
- geometry
datasets:
- tonyc54/MemoBench
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="../../web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic sprint</h1>
<p align="center">Render new views from a single image using a multithreaded CPU renderer.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">docs</a> ·
  <a href="https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6">models</a> ·
  <a href="https://github.com/rizamohamedt/kinetic-research">github</a>
</p>

This analytic model uses a shallow stack of depth hypotheses for handheld motion and an outdoor renderer for z-up synthetic motion. There are no learned weights. It does not predict actions, independent scene changes or the camera trajectory.

## Run locally

The [Files tab](https://huggingface.co/rizamohamed/kinetic-sprint/tree/main) includes the predictor source, [demo script](run.py) and [dependencies](requirements.txt).

Use Python 3.12 and a C++17 compiler with Clang or GCC vector support. In the downloaded folder, run the demo.

```sh
python -m pip install -r requirements.txt
python run.py --demo --output sweep.npy
```

The first run compiles two local CPU libraries. The demo generates a calibration pattern. Supply a NumPy archive with keys `first` (128 × 128 × 3 BGR uint8), `cam` (T × 4 × 4 camera-to-world) and `K` (T × 3 × 3 intrinsics in square pixel coordinates). The output uses BGR order and includes frame zero. The initial pose identifies the path family under MemoBench conventions. An initial transform within 0.1 per entry of the identity selects handheld mode. Use `--scene handheld` or `--scene outdoor` to override.

For your own archive, run `python run.py --input my_clip.npz --output predicted.npy`.

## Evaluation

[MemoBench](https://huggingface.co/datasets/tonyc54/MemoBench) contains 164 real and 196 synthetic clips. At 128 × 128 with 81 samples per clip, the mean grayscale SSIM was 0.55220 and mean frame PSNR was 18.862 dB. Excluding the shared initial frame gives 0.54661 and 17.861 dB. Repetition of frame zero gave 0.42679 and 17.087 dB including the input. Real return PSNR was 18.824 dB. A development subset of 24 clips informed design choices. See [all reductions](../../benchmark/scores/summary.csv), [output hashes](../../benchmark/scores/sprint_sha256.csv) and [timing record](../../benchmark/scores/speed.json).

Six render workers on an Apple M5 Pro produced a median 40,299 frames/s with preloaded inputs, excluding media I/O, metrics and display. This number describes the renderer. The recorded real trajectories can contain information from future frames. Hidden content is approximated from existing colors. Check performance on your own camera convention, depth range and scene before use.
