# Kinetic Parallax v2

[Run the model](https://huggingface.co/rizamohamed/kinetic-parallax) · [Scrub the camera sweep](https://rizamohamed.com/kinetic/#parallax) · [Compare individual clips](https://rizamohamed.com/kinetic/#comparison)

Parallax predicts a moving view from one BGR image, pixel intrinsics and the full OpenCV camera-to-world path. The handheld renderer uses NumPy and OpenCV on a CPU. It has no learned weights.

![Opening calibration image on the left and predicted frame 20 on the right](preview.png)

## What changed

Small errors in the first camera pose can shift the entire clip. The [renderer](parallax_v2.py) blends stable opening poses, extrapolates when the camera is already moving, and damps noisy roll. It estimates five possible depths. A small, colorful region touching the top of the frame may be a hand or tool. Parallax gradually blends that region with an estimate of the background. This can also fade a fixed object.

The 640 × 360 route uses a native widescreen first frame. It renders the broad motion at 128 × 128 and projects a separate band of detail from the original image. As translation, rotation and velocity grow, the detail loses weight. The method can blur texture, suppress real motion or miss changes to an object outside the camera view.

## Results on 164 real MemoBench clips

Each clip contributes the mean of 81 frame scores, including the supplied image. Both sizes use the same video indices. The first image and reference frames are area-resized directly from the original videos at each test size. The 11 × 11 SSIM window covers different parts of the image at different resolutions. Compare methods within a size.

| Input → scoring size | Method | SSIM | PSNR (dB) |
| --- | --- | ---: | ---: |
| 128 × 128 | Repeat input | 0.47186 | 17.635 |
| 128 × 128 | Parallax v1 | 0.64611 | 20.103 |
| 128 × 128 | **Parallax v2** | **0.64769** | **20.228** |
| 640 × 360 | Repeat input | 0.58637 | 17.099 |
| 640 × 360 | Kinetic Pose | 0.68162 | 17.931 |
| 128 × 128 → 640 × 360 | Parallax v1 enlarged | 0.72095 | 18.512 |
| 640 × 360 | V2 coarse output enlarged | 0.72442 | 19.475 |
| 640 × 360 | **Parallax v2** | **0.73432** | **19.655** |

The square SSIM difference from v1 was +0.00158. Its paired 95% bootstrap interval [−0.00008, +0.00327] includes zero. Square return-view PSNR increased from 18.963 to 19.215 dB, a gain of 0.252 dB [+0.101, +0.413]. At 640 × 360, SSIM improved over the [earlier Pose renderer](../wide/README.md) on 158 clips, with an average change of +0.05270 [+0.04711, +0.05832]. The enlarged v1 control is closer to the current model. Its predictions, including its input frame, were linearly enlarged for scoring. The coarse control uses the wide input at frame zero and enlarges the 8-bit coarse output on subsequent frames.

Without the opening frame, v2 scores 0.64328 SSIM at 128 × 128 and 0.73100 at 640 × 360. Across the 152 real clips outside development, the full scores were 0.63993 and 0.72973 respectively. Combining the new square results with the unchanged 196 FastSyn predictions gives **0.55407 SSIM and 18.928 dB** across all 360 clips. This evaluation covers pixel similarity. It cannot establish whether a robot grasps an object or a policy generalizes.

## Protocol and limits

The renderer receives the camera sequence in advance. The dataset's estimated poses may contain information from later frames. No later RGB frames, depth, visibility labels, clip IDs or scores enter the predictor. SSIM uses grayscale. PSNR uses BGR and assigns 99 dB to a perfect match. The return test compares the final square predictions against [separately sampled frames](../revisit.py) from the annotated return phase.

The original 12 real development clips follow the deterministic order in [download.py](../download.py). Earlier methods and several variants were measured on all 164 real clips. The other 152 give a separate breakdown, with no claim of a blind test. A blur and exposure variant scored 0.64602 square SSIM. A sharper unit-depth blend reached 0.64766 and slightly reduced return PSNR compared with the retained version. The report samples 20,000 paired sets of whole clips with replacement. Shared scenes and model selection are outside the intervals.

## Reproduce

Use Python 3.12 and run from the repository root. The raw evaluation checks the benchmark file hashes. It reads the first view at both sizes directly from each source video.

```sh
python -m pip install -r benchmark/requirements.txt
python benchmark/parallax_v2/test_parallax_v2.py
python benchmark/download.py --part Real --raw .derived/raw
python benchmark/parallax_v2/evaluate.py --raw .derived/raw --out .derived/v2
python benchmark/parallax_v2/controls.py --raw .derived/raw --out .derived/v2/controls.csv
diff -qr benchmark/parallax_v2/scores .derived/v2
```

The optional cache arguments are for trusted local arrays. Video decoders and numerical libraries can produce small pixel differences across platforms. The regression tests recompute the tables from the saved frame scores without downloading any footage.

[Frame scores](scores/frames.csv) · [Clip scores](scores/clips.csv) · [Pixel hashes](scores/outputs.csv) · [Controls](scores/controls.csv) · [Paired intervals](scores/summary.json) · [V1 archive](../research/README.md)
