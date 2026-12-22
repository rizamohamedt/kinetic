# Six real robot videos, one initial image per episode

Projecting the commanded SO-101 arm motion improved mean episode PSNR by **3.664 dB** and edge F1 by **0.0498** over repeating the first frame. Both scores improved on all six episodes. This tests video prediction on recorded teleoperation. It does not test whether a robot can choose the commands or pick up the cube autonomously.

| Forecast | Mean episode PSNR, dB | Mean episode edge F1 | Pooled RGB MSE |
|---|---:|---:|---:|
| Repeat the initial image | 15.023 | 0.6626 | 0.031559 |
| Project the arm, keep the cube fixed | 18.687 | 0.7124 | 0.013567 |
| Project the arm and estimate cube transport | 18.856 | 0.7174 | 0.013060 |

The primary arm projection reduced pooled squared pixel error by 57.0%. It still lost to the frozen image on **101 of 2,046 frames** for pixel error and **374** for edge F1. In a separate exploratory [timing check](results/delay.json), delaying the arm commands one second reduced scores to 16.243 dB and 0.6655. Correct timing helped in this scene.

| Episode | Frames scored | Repeat dB | Arm dB | Arm + cube dB | Repeat F1 | Arm F1 | Arm + cube F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 311 | 15.133 | 18.956 | 19.177 | 0.6680 | 0.7178 | 0.7188 |
| 1 | 386 | 15.053 | 18.464 | 18.675 | 0.6300 | 0.6970 | 0.7075 |
| 2 | 353 | 14.797 | 18.521 | 18.636 | 0.6487 | 0.7204 | 0.7255 |
| 3 | 385 | 14.793 | 18.739 | 18.818 | 0.6568 | 0.6936 | 0.7008 |
| 4 | 322 | 15.341 | 18.806 | 19.040 | 0.6857 | 0.7273 | 0.7339 |
| 5 | 289 | 15.022 | 18.635 | 18.789 | 0.6862 | 0.7181 | 0.7180 |

[Per-frame scores](results/frames.csv) and [individual and aggregate results with input and output hashes](results/results.json) are included.

## Sample and inputs

The source is mohsinarf (2026), [SO-ARM101 — Pick Blue Cube into Blue Tray](https://huggingface.co/datasets/mohsinarf/so101_pick_blue_cube_into_tray/tree/1ba30676bf22502233f2ab6be8a6730de8e3ae24), Physical AI Studio, Apache 2.0. The sample was fixed to episodes 0 through 5 in order before scoring. It uses every frame after the first from the external camera at 30 Hz. The dataset labels all 40 episodes as train. No model was trained and this is a single setup with a single task.

The [forecast](projection.py) receives only the first 800 × 600 RGB image and then one recorded target joint vector per step. For frame t it has commands 0 through t−1. The first command anchors the initial pose. Subsequent poses take 70% of the remaining commanded change per step. These teleoperator commands can reflect the operator's visual feedback during the real demonstration. The test supplies the controls at each step and evaluates the resulting image forecast. The [loader](footage.py) checks episode offsets and frame indices and reads no measured robot states. The [scorer](benchmark.py) computes the complete forecast before consuming that episode's target images.

## Assumptions

The geometry comes from the [MuJoCo Menagerie SO-101 model](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101). The implementation converts the fixed joint transforms to millimetres and computes the elbow, wrist, grasp reference and wrist camera positions in NumPy. See the [geometry license](GEOMETRY-LICENSE.txt).

The camera has no supplied external calibration. The initial views informed the black-arm and blue-object segmentation rules and approximate camera geometry. The model assumes a 910-pixel focal length, 340 mm initial wrist depth and 32° tilt from vertical. It locates the wrist from the initial silhouette, projects the change in joint positions, and warps the initial arm texture between those landmarks. It fills exposed areas with an estimated table color. It softens the arm boundary as displacement increases. These heuristics depend on this viewpoint, color scheme and layout.

The additional cube variant treats the smaller blue region as the cube. When the smoothed gripper command falls to 20° or below and its projected grasp point is within 100 native pixels of the cube, it carries the cube by the change in projected grasp position. At 30° or above it drops the cube at the estimated pickup height. This single-grasp rule cannot verify contact, slipping, successful placement, or unseen surfaces. Both variants can benefit from a mostly stationary background. The six examples offer no evidence of transfer to other cameras or tasks.

## Scoring

FFmpeg decodes AV1 in presentation order to RGB24. OpenCV area-resizes the entire image to 128 × 128 without cropping. The warp uses an intermediate 256 × 256 grid. Pixel MSE averages squared differences across all three channels and all pixels on a 0–1 scale. Each episode's PSNR is −10 log₁₀ of its mean frame MSE. The main table averages episode PSNR and episode edge F1 equally. Pooled MSE weights every future frame equally.

Edge F1 uses RGB-to-gray, a 3 × 3 Gaussian blur and Canny with thresholds 50 and 100, aperture 3 and L2 gradients. Precision counts the fraction of predicted edge pixels with a reference edge in their 3 × 3 neighborhood. Recall reverses the images. F1 is their harmonic mean. Multiple pixels can match the same neighbor. Two empty maps score 1, one empty map scores 0. Scores are averaged over frames within each episode.

This is an independent local protocol. The footage, episode lengths, preprocessing and edge metric have not been matched to the published reference. The scores cannot establish a head-to-head win or reproduce their reported result.

## Reproduce

Use Python 3.12, curl and FFmpeg with AV1 decoding. The [manifest](dataset.json) pins seven source files by SHA-256 and size, totaling 21,843,624 bytes. The kit includes no original footage, joint sequences or measured states. Keep the cache private.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v test_benchmark
.venv/bin/python benchmark.py --download --cache ../so101-cache --out ../so101-check
.venv/bin/python delay_check.py --cache ../so101-cache --out ../so101-check
```

The last two commands write results to a separate folder. Reuse the cache offline by omitting `--download`. A clean second fetch and run on the tested setup reproduced the main JSON and CSV byte for byte. FFmpeg builds and OpenCV implementations can change pixel rounding and resulting hashes. The checked versions are in [results.json](results/results.json).
