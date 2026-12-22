---
language: en
license: mit
pipeline_tag: image-to-video
tags:
- novel-view-synthesis
- computer-vision
- camera-pose
- robotics
- cpu
- cpp
---

# Kinetic Sprint

Render batches of 128 × 128 views from a single image and a camera path. With inputs in memory, six CPU workers on an Apple M5 Pro reached a median of **40,299 frames/s** over five passes. This timing excludes loading, scoring and display.

![A multicolor synthetic grid shifts sideways and returns to its starting position](./demo.gif)

The demo sweeps a camera across a synthetic grid and back. Compare the color transitions with the original on the left.

[Source and evaluation](https://github.com/rizamohamedt/kinetic/tree/main/benchmark) · [Kinetic collection](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6) · [Kinetic Studio](https://huggingface.co/spaces/rizamohamed/kinetic)

## Run on CPU

Use Python 3.12 and a C++17 compiler with Clang or GCC vector support.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-sprint --exclude "*.zip" --exclude "*.gif" --local-dir kinetic-sprint
cd kinetic-sprint
python -m pip install -r requirements.txt
python run.py --demo --output sweep.npy
python -c "import cv2, numpy as np; cv2.imwrite('strip.png', np.hstack(np.load('sweep.npy')[::20]))"
```

Open `strip.png` to compare five frames. The full sequence is in `sweep.npy`.

This analytic model uses a shallow stack of depth hypotheses for handheld motion and an outdoor renderer for z-up synthetic motion. There are no learned weights. It does not predict actions, independent scene changes or the camera trajectory.

## Supply a camera path

The first run compiles two local CPU libraries. Supply a NumPy archive with keys `first` (128 × 128 × 3 BGR uint8), `cam` (T × 4 × 4 camera-to-world) and `K` (T × 3 × 3 intrinsics in square pixel coordinates). The output uses BGR order and includes frame zero. The initial pose identifies the path family under MemoBench conventions. An initial transform within 0.1 per entry of the identity selects handheld mode. Use `--scene handheld` or `--scene outdoor` to override.

For your own archive, run `python run.py --input my_clip.npz --output predicted.npy`.

## Evaluation

[MemoBench](https://huggingface.co/datasets/tonyc54/MemoBench) contains 164 real and 196 synthetic clips. At 128 × 128 with 81 samples per clip, the mean grayscale SSIM was 0.55220 and mean frame PSNR was 18.862 dB. Excluding the shared initial frame gives 0.54661 and 17.861 dB. Repetition of frame zero gave 0.42679 and 17.087 dB including the input. Real return PSNR was 18.824 dB. A development subset of 24 clips informed design choices. See [all reductions](../../benchmark/scores/summary.csv), [output hashes](../../benchmark/scores/sprint_sha256.csv) and [timing record](../../benchmark/scores/speed.json).

The timing test processed one clip at a time. Each pass covered all 29,160 frames including the input frames, or 28,800 new views. Counting only new views gives a median of 39,801 frames/s. The recorded real trajectories can contain information from future frames. Hidden content is approximated from existing colors. Check performance on your own camera convention, depth range and scene before use.
