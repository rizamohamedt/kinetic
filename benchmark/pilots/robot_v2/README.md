# Forecasting the SO-101 on all 40 real demonstrations

The revised projection scored **20.89 dB on the six development episodes** and **20.07 dB on the 34 later episodes**. It improved PSNR on every episode over all three baselines. On the later episodes it cut pooled RGB error by 67.5% against repeating the initial image. Edge F1 was higher than the static baseline in 28 of 34 episodes, but the original cube projection retained slightly better mean edge F1.

| Forecast | 0–5 PSNR, dB | 0–5 edge F1 | 6–39 PSNR, dB | 6–39 edge F1 | All PSNR, dB | All edge F1 |
|---|---:|---:|---:|---:|---:|---:|
| Repeat frame zero | 15.023 | 0.6626 | 15.083 | 0.6535 | 15.074 | 0.6549 |
| Original arm | 18.687 | 0.7124 | 18.238 | 0.6924 | 18.305 | 0.6954 |
| Original arm + cube | 18.856 | 0.7174 | 18.337 | 0.6955 | 18.415 | 0.6988 |
| Revised arm + cube | 20.893 | 0.7199 | 20.067 | 0.6884 | 20.191 | 0.6931 |

## Inputs and limits

The source is mohsinarf (2026), [SO-ARM101 — Pick Blue Cube into Blue Tray](https://huggingface.co/datasets/mohsinarf/so101_pick_blue_cube_into_tray/tree/1ba30676bf22502233f2ab6be8a6730de8e3ae24), Physical AI Studio, Apache 2.0. The dataset labels all 40 episodes as train. All show the same real robot, camera and task. The local split tests generalization to later recordings in this setup. It cannot establish performance on other tasks or hardware.

At frame t each forecast receives only the first external RGB image and recorded commands through t−1. No measured robot states or later images enter the predictor. Each episode's forecasts are computed before scoring its targets. Supplied commands can reflect the teleoperator's visual feedback. This study tests conditional image prediction, with no autonomous control.

No model was trained. The [development comparisons](development_checks.csv) used aggregate scores on episodes 0–5 to choose geometric and timing assumptions. The selected setting is row 11 of 12. It kept sharper edges at a small PSNR cost. The method and evaluation were fixed before scoring episodes 6–39.

## Method

The [original model](original.py) projects commanded arm landmarks and warps the initial arm texture onto an estimated table. Its optional cube rule moves a blue region when the gripper closes nearby and releases it when the gripper opens. The [revision](projection.py) adds a fixed mount, a soft shadow and a mixture of 45% sharp and 55% uncertain foreground. It delays commands by three frames and moves 42% toward each delayed target per step. The camera and color rules are specific to this scene.

The dataset card describes degrees. The revision applies heuristic multipliers of 1.10, 1.00, 0.96, 0.95, 1.60 and 1.00 to the six channels, motivated by approximate joint ranges in the [SO-101 model](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101). Neither this conversion nor the camera is calibrated. The new method cannot verify real contact or infer the contents of hidden regions. See the [geometry license](GEOMETRY-LICENSE.txt).

## Scoring

All 12,800 frames after the 40 initial images count. FFmpeg decodes RGB at 800 × 600 and OpenCV area-resizes the full view to 128 × 128. The warp uses an intermediate 256 × 256 grid. Each episode's PSNR is −10 log₁₀ of mean squared error over all future RGB samples scaled to 0–1. The headline scores average episodes equally.

For edge F1, convert RGB to grayscale, use a 3 × 3 Gaussian blur, then Canny at thresholds 50 and 100 with aperture 3 and L2 gradients. Precision counts the fraction of predicted edge pixels with a reference edge within one pixel in each axis. Recall reverses the images. The harmonic mean gives frame F1, averaged over each episode. Two empty maps score 1 and a single empty map scores 0. Multiple pixels may match the same neighbor.

The footage, timing, preprocessing and edge metric differ or remain unverified against the published reference. A larger number here cannot establish a head-to-head win.

## Reproduce

Use Python 3.12, curl and FFmpeg with AV1 support. The [manifest](dataset.json) pins 133,384,775 bytes of public data by size and SHA-256. Video and command data stay in the local cache.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_revised
.venv/bin/python benchmark.py --download --cache ../so101-cache --out ../recheck
```

Omit `--download` to reuse the cache. The tests verify causality, frame accounting, scores and exact parity with the original six-episode pilot. Decoder and OpenCV versions can change rounding. The [machine results](results/results.json) record versions, hashes and summaries. The [per-frame table](results/frames.csv) contains errors and edge F1 for each method.

## Joint response

Run `python telemetry.py /path/to/cache` from this directory with the footage dependencies to regenerate [the episode scores](telemetry.csv). The script reads recorded actions, states and video. It never sends commands to a robot.

On episodes 0–5, we selected a delay of 0–6 samples and a response gain of 0.10–1.00 per joint by minimizing mean absolute error. Predictions start at the first command and move a fraction of the remaining distance toward the delayed command at each step. Recorded states serve as targets only.

On episodes 6–39 (10,754 future frames), mean absolute error in dataset units was 2.325 for direct commands, 1.905 for a fixed three-sample delay and 0.42 gain, and 1.838 after fitting. Each episode has equal weight. The fitted response improved on the fixed response in all 34 episodes.

The existing video predictor runs independently of that calibration. Its grayscale SSIM averaged 0.81600 versus 0.77207 for repeating the first image, winning on 33 episodes. Both scores exclude the input frame. This test measures offline prediction on one collection.
