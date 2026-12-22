# Predicting workstation video from one image and recorded camera motion

The revised renderer reached **17.75 dB mean frame PSNR** on [Encord EMG-1 3-channel v1.0.1](https://github.com/encord-team/EMG-1). It reduced pooled RGB mean squared error by **54.3%** relative to repeating the input. It uses the first RGB image, recorded camera motion and a fixed geometric description of a desk and work area. There is no trained predictor.

## Results across the original 30 clips

| Predictor | RGB MSE ↓ | Pooled PSNR ↑ | Mean frame PSNR ↑ | Clips beating static |
|---|---:|---:|---:|---:|
| Static | 3,409.07 | 12.804 dB | 14.312 dB | — |
| Blur | 2,865.90 | 13.558 dB | 15.160 dB | 29/30 |
| Rotation | 2,344.02 | 14.431 dB | 15.870 dB | 28/30 |
| Original five planes | 1,748.39 | 15.704 dB | 17.123 dB | 30/30 |
| Horizontal table | 1,749.56 | 15.702 dB | 17.380 dB | 30/30 |
| Revised workstation | **1,558.91** | **16.203 dB** | **17.750 dB** | **30/30** |

The revised method improved 27 of 30 clips against the original five-plane predictor, reducing pooled error by a further 10.8%. The simpler horizontal table control alone gave nearly identical pooled error to the original method. The full revision changes several assumptions together. This test cannot isolate their individual contributions.

## Development and reserve

Two whole station-days were set aside for development of the revision, `egox-009/20261005` and `egox-011/20260929`. Six clips were used to compare hand-specified alternatives for surface height, perspective, newly visible regions, exposure and foreground uncertainty. The same fixed predictor was then evaluated on all clips. The other 24 clips were reserved for this revision. All 30 had appeared in the original evaluation. Equipment can recur across station-days.

| Subset | Clips | Mean frame PSNR, static → revised | Mean frame gain | Pooled PSNR, static → revised | Pooled gain |
|---|---:|---:|---:|---:|---:|
| Development | 6 | 14.932 → 18.338 | +3.406 | 12.657 → 16.744 | +4.087 |
| Reserve | 24 | 14.157 → 17.603 | +3.446 | 12.842 → 16.077 | +3.235 |
| All | 30 | 14.312 → 17.750 | +3.438 | 12.804 → 16.203 | +3.398 |

All figures in the second table are dB except counts. Gains use unrounded values. The all-clip station-day bootstrap interval for the pooled gain was 3.09 to 3.77 dB. On the reserve it was 3.05 to 3.46 dB. Both intervals are descriptive.

The published reference reports 14.16 dB for a repeated first frame and 17.51 dB for its model on EMG-1, a gain of 3.35 dB. The mean frame scores and gains in both the full and reserve rows here exceed those numerical references. The reserve pooled gain falls short of 3.35 dB. The vendor does not give clip IDs, windows, horizon, camera stream, conditioning inputs, resize details or PSNR averaging rule for EMG-1. Its speed note mentions 128 × 128. These differences prevent a direct ranking.

## Protocol

- **Selection.** From the [public clip index](https://github.com/encord-team/EMG-1/blob/main/index/3ch-ego/clips.csv) take the primary `test` rows with duration strictly above 250 seconds. For each of the 10 station-days sort by clip ID and take the first, upper median and final row. This covers 30 recordings and five equipment stations. Task categories in the metadata are unverified vendor annotations. They have no role in selection or prediction.
- **Horizon.** Take the first 81 consecutive rectified head-left H.264 messages of each recording, nominally 30 Hz. Decode the first message separately and resize to 128 × 128 RGB24 with FFmpeg's `area` filter, stretching the full 1920 × 1200 frame. Exclude the conditioning image from all metrics. The next 80 targets span about 2.67 seconds, with 2,400 scored images in total.
- **Available observations.** All methods receive the first RGB image and elapsed times. The four reprojection methods also receive the rectified projection matrix, static optical transform and the provided camera pose at each query. The odometry is estimated and could incorporate camera observations at the target time. The geometric task assumes known motion. A deployment forecaster without motion estimates has less information.
- **Clock alignment.** Use MCAP recorder log time. Convert the camera-link pose to optical coordinates with the supplied static transform and adjust intrinsics to preserve pixel centres after resizing. If a matching odometry sample is absent, hold the last available pose. If logging starts before tracking, assume zero relative motion up to the first available pose. Per-frame pose age and initial offsets are recorded. An initial 100 ms cutoff would have blocked a selected clip. The final evaluation keeps every frame and flags gaps above that threshold.
- **Isolation.** All predictions are computed before decoding the targets. The first image must decode identically on its own and in the complete sequence. No depth, EMG, wrist streams, target RGB, task labels or cross-clip state enter the predictor. No weights were optimized. No method is selected per clip.

### Baselines

| Method | Inputs beyond first RGB and elapsed time | Prediction |
|---|---|---|
| Static | None | Repeat the first frame. |
| Blur | None | Apply Gaussian diffusion with standard deviation 2√t pixels at time t seconds. |
| Rotation | Intrinsics and rotation | Reproject the same blurred image as a scene at infinity. |
| Five planes | Intrinsics, rotation and translation | Average inverse warps at inverse depths 0, 1, 2, 3 and 4 per metre with weights 1, 4, 6, 4 and 1 divided by 16. |
| Horizontal table | Intrinsics and poses | Intersect rays with horizontal surfaces at 30, 40, 50, 60 and 70 cm below the source camera, using the same binomial weights and √t smoothing. |
| Revised workstation | Intrinsics and poses | Mix a tabletop with a raised foreground and account for uncertain motion and exposure. |

### How the revision works

The odometry world's positive y axis is assumed to point down. For each target pixel, rotate its ray into the original optical coordinates and intersect it with candidate horizontal planes. A ray above the horizon uses the distant rotation-only limit. The prior centers the tabletop 50 cm below the initial camera. Around the lower center of the image a broad region of likely activity shifts some weight to surfaces 10 cm higher. Both distributions have 10 cm standard deviation. These distances are assumptions and may be wrong for standing work, raised machines or a different camera mounting.

Where no source pixel is available, blend a smoothed projection of the original edge with the input's coarse color distribution. Increase smoothing with elapsed time and camera turn. Allow more spatial uncertainty around the work area and retain coarse wearer-relative color near the bottom of the view. Partly compensate mean brightness changes using the first image and predicted view. All weights and equations appear in `workstation.py`.

This model cannot predict an independent hand action or recover genuinely unseen texture. Smoothing can lower squared error even when detail disappears. High PSNR alone says little about action understanding.

Across 2,430 input and target timestamps, 20 used a previous pose and six preceded the first pose by up to 33.45 ms. Two gaps in one clip exceeded 100 ms, reaching 133.31 ms. Omitting that clip gives +3.455 dB of pooled gain on 29 clips. Restricting to the 15 clips with exact timestamps throughout gives +3.696 dB. These are sensitivity checks. The main result retains every frame.

### Scoring

Pixel MSE is the mean squared error over RGB channels and all 128 × 128 pixels on a 0–255 scale. The primary score pools equal-size future frames before conversion to dB, using `10 log10(255² / mean MSE)`. The error ratio and dB gain use the same pooled errors. Mean frame PSNR and mean clip PSNR are also reported because averaging logarithms gives a different result.

The paired bootstrap resamples whole station-days within each reported subset with replacement 10,000 times (NumPy seed 2026). Its 2.5th and 97.5th percentiles describe variation in pooled gain when these days are resampled. With only five stations, repeated equipment, and a deterministic early-window sample, this interval is descriptive. It cannot quantify a population-wide advantage. Starting at clip boundaries can overrepresent pauses and camera startup effects.

## Verify the numbers offline

Run `python3 verify_scores.py` from this directory to recalculate the main metrics from the bundled frame errors using only the Python standard library. This verifies the arithmetic, both subsets, and a SHA-256 digest of the original 2,400 rows of timing data and four control errors. Testing the predictions themselves requires the recording ranges.

## Reproduce

Use Python 3.12 with `curl`, `zstd` and `ffmpeg` on PATH. Tested with curl 8.7.1, zstd 1.5.7 and FFmpeg 9.0.2. Codec and resize versions can change decoded pixel values. The included input RGB hashes help detect differences.

From this directory run

```sh
python3.12 -m venv ../emg-env
../emg-env/bin/python -m pip install -r requirements.txt
../emg-env/bin/python test_pilot.py
../emg-env/bin/python fetch.py --cache ../emg-cache
../emg-env/bin/python evaluate.py --cache ../emg-cache --results ../emg-rerun
```

The downloader needs no account. It verifies the index SHA-256 and requests five ETag-checked byte ranges per recording following [Encord's raw recording instructions](https://github.com/encord-team/EMG-1/blob/main/docs/3ch-ego-v1.0.1/raw/README.md). Those ranges total 321,223,026 bytes plus the small release index. Each is compared to a local SHA-256 digest, and each decoded MCAP chunk is checked against its recorded CRC when present. These are partial reads. They do not verify the full multi-gigabyte recordings. The local cache contains camera video that may show people. Keep it private and separate from this kit. The evaluation then runs offline.

- `fetch.py` and `ranges.csv` define the deterministic subset, byte intervals, ETags and SHA-256 digests.
- `mcap_subset.py` reads this release's [MCAP records](https://mcap.dev/spec), ROS 2 messages and [Foxglove compressed video](https://docs.foxglove.dev/docs/sdk/schemas/compressed-video).
- `baselines.py` preserves the original four predictors. `workstation.py` adds the horizontal table and revised workstation methods. `split.py` defines the development days. `evaluate.py` scores them and computes the paired bootstrap.
- `results/summary.json`, `results/clips.csv` and `results/frame_mse.csv` contain aggregate, per-clip and per-frame numbers. No video, imagery or sensor streams are included.

## Data credit

EMG-1 3-channel dataset, Vineeth Velmurugan, Encord, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copyright 2026 Encord. See the [release terms](https://github.com/encord-team/EMG-1/blob/main/docs/3ch-ego-v1.0.1/TERMS.md). Selected clip identifiers, annotations and ETags come from the release index. The range manifest, rescaled image hashes and prediction errors are derived for this pilot.
