# MemoBench at 128 × 128

This kit compares a first-image renderer called **Sprint** with eight other untrained controls and two optional controls that use pretrained depth. It includes all 164 real and 196 synthetic clips in the public split. Each method generates 81 outputs per clip. No training, fine-tuning or policy learning is involved.

The published reference lists 0.544 full-video SSIM and 15.24 dB full-video PSNR for 360 clips at 81 frames. Its 128 × 128 specification refers to the speed measurement. It does not specify how frames were sized for scoring. Its weights, per-clip outputs, exact input tensors and timing hardware are unavailable here. The published numbers provide reference values. There is no paired per-clip test against The external reference. The [MemoBench paper](https://arxiv.org/abs/2606.27537) also describes tests of perception, prompts and persistence beyond these two image metrics.

## Results on the full set

| Method | SSIM | PSNR | SSIM without frame 0 | PSNR without frame 0 |
| --- | ---: | ---: | ---: | ---: |
| Repeat first image | 0.42679 | 17.087 dB | 0.41963 | 16.063 dB |
| Sprint v1 | 0.54474 | 18.741 dB | 0.53905 | 17.738 dB |
| Sprint | 0.55220 | 18.862 dB | 0.54661 | 17.861 dB |
| Five planes | 0.55277 | 18.867 dB | 0.54718 | 17.865 dB |

Sprint improved both metrics over the local static control on **340/360** clips, including all 164 real clips. **209/360** clips exceeded both of the reference’s published full-set averages. Per-clip predictions from the company were unavailable. Removing every match to the starting camera, including 2,422 recurrences beyond the opening frames, drops Sprint to 0.50487 and 16.658 dB. That is a different set of frames.

On the real split, Sprint scored 0.64359 full-video SSIM and 18.824 dB return PSNR. The external reference reports 0.668 and 16.27 dB. The two static controls also differ, with 0.47187 and 15.923 dB here against their 0.605 and 15.59 dB. Scoring the same Sprint output after enlargement to 640 × 360 changed real SSIM to 0.71889. Preprocessing alone can reverse the comparison.

On the Apple M5 Pro with six CPU workers inside one clip, Sprint produced **40,299 output frames/s** (39,801 future frames/s). The median pass averaged 2.010 ms for 81 output frames. This is 2,687× the published 15 fps number under different conditions. The ratio measures the speed of a static-scene renderer. It gives no multiplier for image fidelity, physics or robotics performance.

## Inspect the evidence offline

Run this in the extracted directory using unoptimized Python 3.12. The assertions check all per-frame reductions, split counts and timing medians. This requires only the standard library. Raw video and network access are unnecessary.

```sh
python3.12 verify.py
```

| File | Contents |
| --- | --- |
| [scores/summary.csv](scores/summary.csv) | Native 128 × 128, all eleven methods and four splits |
| [scores/clips.csv](scores/clips.csv) | One row per clip with source lengths, frame counts and split membership |
| [scores/frame_metrics.csv](scores/frame_metrics.csv) | All 29,160 reference comparisons per method at 128 × 128 |
| [scores/display_summary.csv](scores/display_summary.csv) | How scores change when the same 128 outputs are enlarged to 640 × 360 |
| [scores/display_frames.csv](scores/display_frames.csv) | Per-frame values for four methods in that size check |
| [scores/speed.json](scores/speed.json) | Machine, compiler, timed passes, medians and throughput ratios |
| [scores/sprint_sha256.csv](scores/sprint_sha256.csv) | SHA-256 of each complete 81 × 128 × 128 × 3 Sprint output, in contiguous BGR order |

Treat identifiers as strings to preserve leading zeros. `frozen` means repeating the input image. `_without_first` removes the shared reference frame, leaving 28,800 future comparisons. `_moving` excludes the initial view and all later matches to the initial camera and intrinsics at absolute tolerance 0.00001 per entry. It can include a stationary camera at another location. `_revisit_psnr` is calculated only on the real return phase. The separate pilots under [pilots](pilots) have their own data and scoring rules.

## Reproduce from the original data

Use macOS or Linux, curl, Python 3.12, and a C++17 compiler with Clang or GCC vector extensions. The following commands use [uv](https://docs.astral.sh/uv/). A Python virtual environment and pip work too. The main experiment needs about 50 GB of storage for the public files plus space for the environment and outputs. The source archive contains manifests and numerical scores. No video corpus or network weights are bundled.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python build.py
python download.py --part all --workers 6
python evaluate.py --save-inputs --workers 3 --out output
python speed.py --inputs output/inputs --out output/speed.json
python display.py --workers 3 --out output
```

The downloader checks SHA-256, resumes partial transfers where supported and reuses verified files. The evaluator checks the manifest again. A missing file stops a full evaluation. For a quick sample on just two clips, run these commands after building.

```sh
python render_clip.py 021 --method sprint --download --raw sample
python render_clip.py Barnyard_001 --method sprint --download --raw sample
python evaluate.py --raw sample --available --out sample-results
```

For input to your own program, `methods.sprint(first, cam, K, workers=6)` takes an 8-bit BGR still of shape [128,128,3], camera-to-world transforms [T,4,4] and intrinsic matrices [T,3,3]. It returns an in-memory array [T,128,128,3]. The real/synthetic switch assumes the camera coordinate conventions of this release.

## Information supplied to the predictor

The [public dataset](https://huggingface.co/datasets/tonyc54/MemoBench/tree/fcdb9d2138c4152c76a84b9a57b4106b47f89e7b) provides the initial image and a prescribed camera trajectory. The [input protocol](https://github.com/MemoBench-Team/MemoBench#inference-protocol) allows these for view synthesis. The real camera tracks are MapAnything estimates derived from recorded video. Providing them in advance gives the renderer information about future viewpoints. This experiment does not forecast the camera. It contains no test of arbitrary text instructions or predicting the actions of other agents.

The real images are decoded from the released MP4s and synthetic RGB images from each included frames.tar. Camera and RGB indices are sampled independently across their actual source lengths, using rounded uniform positions and including both endpoints. Each full 1920 × 1080 frame is area-resized to 128 × 128 with OpenCV. The image fills the square without padding, and each axis of the intrinsic matrix is scaled accordingly. Predictions use neither future RGB nor dataset depth maps, prompts, visibility times, filenames or scores. Only the scorer uses later reference images and return annotations.

| Method | Inputs and behavior |
| --- | --- |
| frozen | Repeat the opening frame at every time. |
| thumbnail | After the opening frame, repeat a 16 × 9 copy enlarged by bilinear interpolation. |
| rapid | Project one approximate surface and use an image pyramid to fill uncertain regions. |
| geometry | Combine multiple depths with the supplied camera path and estimate unseen colors from the first image. |
| calibrated | Reduce startup drift and small motion in handheld paths. For synthetic views, estimate the ground, distant surfaces and an attached foreground from a rotation pivot. |
| rapid_calibrated | Apply the handheld correction to Rapid. |
| sprint_v1 | Use the original handheld correction, three inverse depths and a C++ implementation of the synthetic ground, backdrop and pivot approximation. |
| sprint | Refine handheld stabilization using apparent image displacement and a pivot estimate. Extend edge colors into narrow unseen regions, then use coarser colors for larger motion. |
| five_plane | Use the same path correction and a slower five-plane handheld renderer with a low-contrast background prior. |
| depth | Use a fixed Depth Anything V2 estimate of the opening image and forward project it at three possible scales. |
| foreground_depth | Use the fixed estimate to identify nearby synthetic foreground. On real footage this is identical to calibrated. |

Sprint, Sprint v1 and five_plane produce identical synthetic frames. Their differences are confined to handheld recordings. Sprint assumes a brief pause at the beginning of a handheld recording. It estimates an alternate initial transform using the lowest apparent center shift among the next five supplied poses, prior to denoising. The shift assumes unit depth. It also uses a rotation pivot to reduce the effect of unreliable forward motion. A quick start can invalidate this assumption. The synthetic branch assumes a vertical world axis and a common range of camera heights. Its near-camera mask can retain unrelated parts of a scene. Both branches can smear textures or miss moving objects.

Rules were compared by hand on the first 12 real and 12 synthetic examples in the manifest order produced by download.py (fixed shuffle seed 1217). The `outside_development` rows exclude those 24. The whole dataset was used for previous experiments and aggregate checks. All results are exploratory. No per-clip choices use the measured scores.

## Scoring

The two functions in [metrics.py](metrics.py) come from the [official reference implementation](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/automated/metrics/reference_fidelity.py) under its [MIT license](MemoBench-LICENSE.md). SSIM uses grayscale and an 11 × 11 Gaussian window with standard deviation 1.5. PSNR uses three-channel 8-bit MSE and returns 99 dB for an exact match. The shared opening image therefore earns 1.0 SSIM and 99 dB.

As in the [frame evaluator](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/run_eval.py#L692-L721) and [leaderboard](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/leaderboard/leaderboard.py#L228-L233), the script averages frames, rounds each clip to four decimal places, and weights clips equally. This differs from converting a single pooled MSE to dB. Real revisit targets use the supplied [return boundaries](https://huggingface.co/datasets/tonyc54/MemoBench/blob/fcdb9d2138c4152c76a84b9a57b4106b47f89e7b/Real/Real_ExitReenter.xlsx), bundled as phases.xlsx. The phase is resampled separately and compared to the corresponding suffix of the same predictions. Codec versions and floating-point differences can produce small numerical changes.

The separate display test enlarges 128 × 128 outputs to 640 × 360 with linear interpolation, then compares them with independently resized 640 × 360 reference frames. This also affects the opening image. The change in sampling and the effective width of the SSIM window can substantially change image scores without changing the information available to a predictor.

## CPU timing

The timing driver preloads only the initial images, paths and calibration. The main measurement, `one_clip`, calls Sprint once for each complete 81-frame trajectory with at most six workers inside the call. This includes camera correction, allocating the output, creating render threads and writing every pixel. It omits downloading, video decoding, scoring, file output, video encoding, robotics simulation and any display. The output measure counts all 81 frames. The alternative `median_future_fps` counts only 80 during the same elapsed time. Neither quantity measures autonomous control-loop latency.

One warm-up pass precedes five measured passes over the full set. Before timing, the driver compares every byte of serial and six-worker Sprint output. The optional argument `--receipts scores/sprint_sha256.csv` additionally checks each clip against this machine’s output. Different compilers, CPUs and image decoders can affect exact pixel digests. The other entries in `timings` are single-worker or six-concurrent-clip runs. The ratio to the reference’s 15 fps uses different programs and hardware. It measures throughput alone. Compiler output size excludes the interpreter and runtime libraries.

## Optional inference with existing weights

Only the final two rows of the main table need a pretrained model. To include both, use the pinned [Indoor](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) and [Outdoor](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf) Small checkpoints listed in estimate_depth.py. The script enlarges the initial 128-square image for depth inference and reduces the estimate back to 128 × 128. No gradients or training run. Install the extra dependencies in the environment above and use a fresh output path.

```sh
uv pip install --python .venv/bin/python -r requirements-depth.txt
python estimate_depth.py depth
python evaluate.py --depth depth --out output-plus --workers 1
```

## Video previews

The optional local film report contains a side-by-side video for each clip. The Git repository ships the score explorer alone and does not redistribute the clip library. It plays the 81 uniformly sampled frames at 15 fps for review. This constant rate is independent of the recorded time span, source frame rate and timed CPU throughput. All scores use 8-bit arrays before encoding. To regenerate the MP4s after downloading the data, install FFmpeg with libx264 and run `python movie.py`. The left side shows the [original reference](https://huggingface.co/datasets/tonyc54/MemoBench) reduced to 128 × 128. The right side shows the Sprint output.

## Recheck from the prepared 128 × 128 cache

A compact cache can be supplied separately. Its `data` and `returns` directories hold the area-resized frames, pose matrices, intrinsics and return targets. The portable archive omits the cache. From the `benchmark` directory, install the base requirements and compile as above, then run the following to reproduce every Sprint pixel hash and metric from the smaller cache on the same machine.

```sh
python replay_cache.py --cache /path/to/cache
python speed.py --inputs /path/to/cache/inputs --out output/speed.json --receipts scores/sprint_sha256.csv
```

A new operating system, compiler, CPU or library version can change exact hashes. The full run from raw files above is independent of this cache.
