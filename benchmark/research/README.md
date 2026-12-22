# Kinetic Parallax · Real3 and FastSyn

**Real3 scored 0.64611 SSIM and 18.963 dB revisit PSNR across all 164 real clips.** Its strongest gain over Sprint came on the return to the original scene. It falls short of 0.668 real SSIM at 128 × 128. Over the 152 real clips outside development, the gain over Sprint was 0.00231 SSIM and 0.136 dB revisit PSNR.

| Clips | Count | SSIM | PSNR (dB) | Revisit PSNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| All | 360 | 0.55335 | 18.871 | |
| Real | 164 | 0.64611 | 20.103 | 18.963 |
| Real development | 12 | 0.73929 | 22.583 | 21.846 |
| Real outside development | 152 | 0.63875 | 19.907 | 18.736 |
| Synthetic | 196 | 0.47574 | 17.840 | |

The first 12 real and first 12 synthetic clips in the deterministic order from [download.py](../download.py) are marked as development clips. The remaining 336 give a separate comparison. Earlier methods had already been measured across the release. The real predictor was fixed before this full run. Every synthetic prediction matches Sprint byte for byte.

## What the method sees

Each clip supplies the opening image and the full camera trajectory in advance. An initial camera-to-world matrix within 0.1 of identity in each element selects Real3. Other trajectories use the unchanged FastSyn renderer for a world with the vertical axis along Z. The choice depends only on the supplied camera convention. Clip names, later images, return times and scores are unavailable to both predictors.

Real3 estimates an initial hold, dampens small camera jumps and approximates forward motion during a handheld turn. It projects the image onto five planes, blends their contributions and uses local colors where the camera exposes new areas. Camera velocity drives a short exposure approximation. After a large turn, the projected center receives a small correction from the estimated background illumination.

The method has no learned weights. It can suppress genuine forward motion or smear fine details. It cannot recover hidden objects or predict independent motion. The results cover pixel similarity under the [local 128 × 128 protocol](../README.md).

## Check the evidence

Run these commands in this directory. The offline verifier needs only Python 3.12 and the parent score files.

```sh
python3.12 -B verify_scores.py
```

[Frame scores](scores/frame_metrics.csv) cover 29,160 outputs. [Output hashes](scores/outputs.csv) record SHA-256 over contiguous uint8 BGR predictions. The verifier checks clip and frame alignment, all synthetic hashes against Sprint, return phase membership, [clip means](scores/clips.csv) and [split means](scores/summary.csv). It compares against [the parent scores](../scores/frame_metrics.csv) after prediction. Regeneration is necessary to check the real image hashes against rendered pixels.

SSIM uses grayscale images and an 11 × 11 Gaussian window. PSNR uses all three channels and returns 99 dB for exact matches. Each clip contributes its mean with equal weight, without rounding intermediate results. The main score includes the observed frame. Excluding it gives 0.54777 SSIM and 17.869 dB across 360 clips. Excluding all frames where both pose and intrinsics match the initial values within 1e-5 gives 0.50603 SSIM and 16.667 dB. Revisit PSNR compares the final real predictions with independently sampled references from [revisit.py](../revisit.py).

## Reproduce the run

Use Python 3.12 and a C++17 compiler such as Clang or GCC. The script builds FastSyn in a temporary directory. The two workers each run one clip at a time. Different floating point or decoding implementations may change individual pixels and fail the exact hash check.

```sh
python3.12 -m pip install -r ../requirements.txt
python3.12 -B -m unittest -v test_real3 test_score
python3.12 -B score.py --cache path/to/cache --out recomputed
python3.12 -B verify_scores.py --scores recomputed
python3.12 -B paired.py --scores recomputed
diff -qr scores recomputed
```

A prepared cache contains `data/<clip>.npz` with `rgb` stored as uint8 BGR [81,128,128,3], `cam` [81,4,4] and `K` [81,3,3]. Each real clip also needs `returns/<clip>.npy` with its independently sampled return images. The recorded run used this cache route.

To start from raw data instead, follow the [parent download instructions](../README.md). The raw path verifies the release file hashes, uses [prepare.py](../prepare.py) to sample and resize the RGB frames and camera data, and reads the annotated return phase separately.

```sh
python3.12 -B score.py --raw ../raw --out raw-check
python3.12 -B verify_scores.py --scores raw-check
```

## Paired comparisons

Parallax beat the static control on both full-video metrics in **339 of 360 clips**. It tied Sprint on all 196 synthetic clips. Its advantage over Sprint on the real clips was small, and the full-video PSNR interval includes zero.

| Clips and control | Mean SSIM gain [95% interval] | Mean PSNR gain in dB [95% interval] | Wins on both |
| --- | ---: | ---: | ---: |
| All vs static | +0.12656 [0.12009, 0.13312] | +1.784 [1.668, 1.899] | 339/360 |
| Real vs static | +0.17425 [0.16433, 0.18426] | +2.468 [2.289, 2.650] | 163/164 |
| Synthetic vs static | +0.08666 [0.07839, 0.09518] | +1.211 [1.062, 1.361] | 176/196 |
| All vs Sprint | +0.00115 [0.00059, 0.00169] | +0.009 [−0.006, 0.022] | 88/360 |
| Real vs Sprint | +0.00252 [0.00130, 0.00372] | +0.019 [−0.013, 0.048] | 88/164 |
| Real outside development vs Sprint | +0.00231 [0.00103, 0.00354] | +0.014 [−0.019, 0.045] | 80/152 |

Real revisit PSNR improved over static by 3.041 dB [2.743, 3.337] with 160 wins. Against Sprint, the improvement was 0.140 dB [0.102, 0.179] with 118 wins. Outside development, Parallax won 108 of 152 real revisits over Sprint, averaging +0.136 dB [0.096, 0.177].

[The script](paired.py) pairs scores within each clip and treats clips as independent. Each of 50,000 bootstrap draws samples clips with replacement within the real and synthetic groups, keeping group sizes fixed. The intervals are the 2.5th and 97.5th percentiles for each comparison. They describe variation under clip resampling and omit uncertainty from design choices, shared scenes and testing multiple metrics. The [full results](scores/paired.json) include wins, ties and losses per metric, with separate estimates for all 336 clips outside development.

Run `python3.12 -B paired.py --check` to reproduce the analysis from the clip table using NumPy. Omit `--check` to write the results.
