# A first-frame iPhone LiDAR test

How much can a geometric renderer recover from a single RGB image, its depth map and the camera path? This pilot predicts 80 future images in each of ten iPhone 12 Pro recordings. It uses no learned predictor, fitting or access to subsequent RGB or depth frames during prediction.

## Results

**The first-frame depth projection reduced pooled RGB error by 56.2% against a static frame.** PSNR increased by 3.59 dB on the 800 future images. The result improved all ten clips. Leaving out each session in turn gave gains from 3.30 to 3.71 dB.

| Predictor | RGB MSE ↓ | Pooled PSNR ↑ | Mean frame PSNR ↑ | Pooled gain |
|---|---:|---:|---:|---:|
| Static | 2,922.22 | 13.47 dB | 14.88 dB | — |
| Blur | 2,399.33 | 14.33 dB | 15.70 dB | +0.86 dB |
| Rotation | 1,673.79 | 15.89 dB | 17.34 dB | +2.42 dB |
| Fixed plane | 1,332.11 | 16.89 dB | 18.20 dB | +3.41 dB |
| Median plane | 1,303.53 | 16.98 dB | 18.31 dB | +3.51 dB |
| LiDAR map | 1,279.89 | 17.06 dB | 18.39 dB | +3.59 dB |

**Most of the improvement was possible without sensor depth.** The fixed plane, using the same recorded camera motion and smoothing, reached 16.89 dB. Substituting the measured depth map added 0.17 dB overall and reduced error in nine of ten clips. Against the median-depth plane the map added 0.08 dB and reduced error in eight clips. The gains use unrounded values.

The 80 target images span 5.33 to 5.37 seconds per session. A flat surface approximation can work well for these views, while a moving object or a previously hidden region still presents a problem. This pilot measures RGB error, which can reward a blurrier image even when no motion is modeled.

The published reference gives 13.82 dB for a repeated first frame and 15.88 dB for its model on phone recordings with sensor depth, a gain of 2.06 dB. Its page does not identify the phone dataset, clips, horizon, supplied observations, resize method or aggregation rule. This experiment uses independent recordings. Its scores cannot establish either system's rank on the other's test.

## Sample

The source is [CaryX AI's Everyday Manipulation 3D (raw RGB-D)](https://huggingface.co/datasets/CaryxAI/everyday-manipulation-3d-raw), revision `a285cd1249fe9762085713a1c796ab68b1810ac2`. It contains Record3D captures from chest-mounted iPhones with LiDAR depth, estimated ARKit poses, camera intrinsics and timestamps. The publisher reports consent for public release and removal of audio.

- Start from the public index. Require at least 81 frames and negative flags for detected faces, other people, and screens or documents. Of 1,513 clips, 1,411 qualified.
- Sort by archive byte count with clip ID as tie-breaker. Take the first ten distinct recording sessions, one clip each. No contents or prediction errors influence selection. This favors smaller and slower captures.
- The selected sessions cover two wearers, seven portrait and three landscape captures, all at about 15 Hz. The source labels six tasks. Those labels and privacy flags come from automated screening and may be wrong. The pilot uses the publisher's available data split, labeled `train`. It trains no component. This small convenience sample does not represent the full release.

## Protocol

Use frames 0–80 in capture order. Each JPEG is resized in full to 128 × 128 RGB using OpenCV area interpolation, with no crop or border. Resize the first LiDAR map to the same grid by averaging positive finite depth values in metres. Use the within-frame depth median where the resulting support is empty. Read each image's intrinsics in RGB pixel units and rescale focal lengths and principal points consistently with resizing.

The recorded xyzw quaternion and translation give the camera-to-world transform. Convert from the [Record3D convention](https://raw.githubusercontent.com/nerfstudio-project/nerfstudio/main/nerfstudio/process_data/record3d_utils.py) to a pinhole camera with positive z forward and positive y down by flipping the local y and z axes. The renderer uses each target timestamp and camera metadata. The ARKit estimates may incorporate information from the phone camera at those times. This is a known-camera-motion benchmark. It does not measure autonomous prediction of the trajectory.

### Controls

| Method | Information beyond first RGB and time | Operation |
|---|---|---|
| Static | None | Repeat frame zero. |
| Blur | None | Smooth the first frame. |
| Rotation | Intrinsics and rotation | Rotate initial viewing rays, ignoring camera translation. |
| Fixed plane | Intrinsics and full poses | Assume a uniform 0.75 m depth. |
| Median plane | Same, plus one sensor-derived number | Use median initial depth for every pixel. |
| LiDAR map | Same, plus spatially varying sensor depth | Project the measured initial RGB-D point cloud. |

For the last four methods, project onto each target camera. Each sample contributes to the four surrounding pixels in proportion to bilinear weights. Among overlapping samples, weight nearer ones more heavily by inverse depth. A smoothed coverage mask blends uncovered regions into a mixture of the first image's mean color and a 16-pixel Gaussian blur. All nonstatic methods apply Gaussian smoothing with standard deviation 1.5√t pixels at elapsed time t seconds. Each prediction uses a static scene assumption. Hands, manipulated objects, lighting changes and newly uncovered surfaces can all cause substantial errors.

### Scoring

Generate all 80 predictions before reading any target image. Exclude frame zero. Score every target pixel, including holes, using 8-bit RGB mean squared error. The primary PSNR pools all errors before taking `10 log10(255² / MSE)`. Also report the arithmetic means of per-frame and per-clip PSNR. The range obtained by leaving out one clip at a time describes sensitivity to these ten clips. It is not a confidence interval. Clips from the same wearer can share motion patterns.

## Reproduce

To verify the score arithmetic from `results/frame_mse.csv` with no download or third-party packages, run `python3 verify_scores.py` from this directory.

For full regeneration, use Python 3.12 and curl. The macOS reader uses the native Apple Compression library. Other platforms use `pyliblzfse`, which may require a C compiler. Both decoders returned identical first-frame depth bytes on all ten files in the macOS test.

```sh
python3.12 -m venv ../phone-env
../phone-env/bin/python -m pip install -r requirements.txt
../phone-env/bin/python test_project.py
../phone-env/bin/python fetch.py --cache ../phone-cache
../phone-env/bin/python evaluate.py --cache ../phone-cache --results ../phone-rerun
```

The ten public archives total 278,873,793 bytes plus a small index. The fetcher checks the pinned index digest and every archive against its published Git LFS SHA-256 in `manifest.csv`. Keep the cache private and outside the kit. Evaluation runs offline. This kit contains numerical errors, summary statistics, file references and code. It includes no captured images or sensor streams.

## Credit

CaryX AI. [Everyday Manipulation 3D (raw RGB-D)](https://huggingface.co/datasets/CaryxAI/everyday-manipulation-3d-raw). 2026. Copyright 2026 CaryX AI. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [source license](https://huggingface.co/datasets/CaryxAI/everyday-manipulation-3d-raw/blob/main/LICENSE). The manifest retains selected metadata. The evaluation resizes frames, projects the initial depth map and derives scores and checksums.
