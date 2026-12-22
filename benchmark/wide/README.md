# A training-free test on all 360 MemoBench clips

The published reference reports 0.544 full-video SSIM and 15.24 dB full-video PSNR at 81 frames. This test uses the same clip count and sequence length, with 640 × 360 pixels. The external reference gives 128 × 128 for its speed measurement and leaves the scoring resolution and specific inputs unclear. Compare the scores with that uncertainty in mind.

## Results

| Split | Method | PSNR | SSIM | PSNR, last 80 | SSIM, last 80 |
|---|---|---:|---:|---:|---:|
| all (360) | frozen | 16.41354 | 0.50142 | 15.38121 | 0.49519 |
| all (360) | blur | 16.21394 | 0.53629 | 15.17912 | 0.53049 |
| all (360) | thumbnail | 16.08013 | 0.54418 | 15.04363 | 0.53848 |
| all (360) | rotate | 16.64201 | 0.54718 | 15.61254 | 0.54151 |
| all (360) | bands | 16.85998 | 0.55267 | 15.83323 | 0.54708 |
| all (360) | pose | 17.52941 | 0.58407 | 16.51103 | 0.57887 |
| real (164) | frozen | 17.09923 | 0.58637 | 16.07547 | 0.58120 |
| real (164) | blur | 17.07816 | 0.64366 | 16.05414 | 0.63920 |
| real (164) | thumbnail | 16.96575 | 0.66596 | 15.94032 | 0.66178 |
| real (164) | rotate | 17.62627 | 0.66297 | 16.60910 | 0.65876 |
| real (164) | bands | 17.93099 | 0.68162 | 16.91763 | 0.67764 |
| real (164) | pose | 17.93099 | 0.68162 | 16.91763 | 0.67764 |
| synthetic (196) | frozen | 15.83980 | 0.43034 | 14.80029 | 0.42323 |
| synthetic (196) | blur | 15.49082 | 0.44645 | 14.44695 | 0.43953 |
| synthetic (196) | thumbnail | 15.33910 | 0.44228 | 14.29334 | 0.43531 |
| synthetic (196) | rotate | 15.81845 | 0.45029 | 14.77868 | 0.44341 |
| synthetic (196) | bands | 15.96383 | 0.44477 | 14.92587 | 0.43782 |
| synthetic (196) | pose | 17.19339 | 0.50245 | 16.17081 | 0.49623 |

The last two columns drop the copied starting frame from each prediction. That frame earns 99 dB and 1.0 SSIM. All methods use the same frames and resolution. The figures here use only the two pixel metrics, so they give no ranking for the full MemoBench suite.

- **frozen** repeats the starting frame.
- **blur** keeps the starting frame, then repeats a Gaussian-blurred copy with a standard deviation of 5 pixels.
- **thumbnail** keeps the starting frame, then shrinks it to 16 × 9 with area averaging, enlarges it to 640 × 360 using bilinear interpolation and repeats the result for all 80 remaining frames. This extra comparison tests whether a single still image can score well without camera data.
- **rotate** uses the 5-pixel Gaussian-blurred copy with a camera rotation warp, filling unobserved areas with the initial image's mean color.
- **bands** uses the same rotation. It fills unobserved areas with a vertical profile of average row colors, smoothed vertically and mixed with the full-frame average. As the camera moves away from its original position, this method increases blur and gives the profile more weight. The same rules apply to all clips.
- **pose** adds one rule to bands. When the camera pose and intrinsics both match the first frame within an absolute tolerance of 0.00001 per entry, reuse the sharp first frame. The rule only reads the supplied camera matrices. This exploratory variant was added after inspecting some clips where the camera paused. No parameters were fitted. The original four methods are shown in full.

There were 2,422 additional matches to the first pose across 88 synthetic clips, beyond the 360 opening frames. As a separate sensitivity check, dropping all 2,782 matching views and averaging the remaining frames per clip gives 0.5395 SSIM and 15.40 dB for the pose method. This changes the evaluation set, so the reference’s full-video numbers no longer apply. The zero-based starting pose indices appear in scores/starting_pose.csv. These use the exact camera test in predict.py. The verifier also checks that the pose result matches frozen on those frames and bands everywhere else.

The three camera methods use the intrinsics and trajectory supplied by the [dataset](https://huggingface.co/datasets/tonyc54/MemoBench/tree/fcdb9d2138c4152c76a84b9a57b4106b47f89e7b). The [input protocol](https://github.com/MemoBench-Team/MemoBench#inference-protocol) permits these for view synthesis. Real camera trajectories are precomputed MapAnything estimates provided by the benchmark. The predictors themselves require no weights or model training. They never read later RGB frames, depth images, text prompts or visibility annotations. The scorer uses later RGB frames as references.

The rotation transform maps a destination pixel back to the first camera with K₀ R₀ᵀ Rₜ Kₜ⁻¹. Rays that point behind the source camera are excluded. The method cannot model object motion, infer depth, or recover objects outside the first view. It can still score well because both metrics average over the full frame.

## Check the arithmetic without downloading data

Python 3.12 is sufficient. Run the following from this directory.

```sh
python3.12 verify.py
```

The scores directory includes the full precision frame scores for each method, 360 clip results and the aggregate table. The verifier checks clip membership, frame counts and all means. Each clip has 81 frames numbered 0 to 80. The last 80 exclude frame 0.

## Reproduce the test from the source data

Use Python 3.12 with curl on macOS or Linux. This requires about 50 GB of data transfer and space for all the input files. The downloader verifies SHA-256 checksums. Running it again reuses verified inputs. The first two commands set up a local environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download.py
.venv/bin/python evaluate.py --out repeat
```

For a quick two-clip check, the following commands fetch two examples and save their predictions as PNGs. They also score all six methods for those clips.

```sh
.venv/bin/python render_clip.py 021 --download --raw sample
.venv/bin/python render_clip.py Barnyard_001 --download --raw sample
.venv/bin/python evaluate.py --available --raw sample --out sample-results
```

The default method is pose. Use `--method frozen`, `--method blur`, `--method thumbnail`, `--method rotate` or `--method bands` with render_clip.py to see the alternatives.

## Scoring details

The input for real videos is the first frame decoded from the released MP4. Synthetic clips use the first RGB JPEG. All 164 real entries and the 196 synthetic archives marked for inclusion are counted once. Each sequence uses uniformly sampled integer indices, with endpoints included. The camera and color sequences are sampled independently using their actual lengths. In some synthetic archives these lengths differ. The script uses the original 1920 × 1080 frames and OpenCV INTER_AREA downsampling to 640 × 360. The [official evaluator](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/run_eval.py#L692-L721) scores at the submitted resolution, subject to its default long-side cap of 640 pixels.

The [official PSNR and SSIM functions](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/evaluation/automated/metrics/reference_fidelity.py) are included in metrics.py with the original MIT license. PSNR uses all three color channels. SSIM uses grayscale and an 11 × 11 Gaussian window. Each metric is averaged over frames per clip and rounded to four decimals. The [leaderboard aggregation](https://github.com/MemoBench-Team/MemoBench/blob/f4edb0c4f9f1820bac837ee30d4957811cf275ff/leaderboard/leaderboard.py#L228-L233) then weights clips equally. The implementation uses sequential decoding instead of repeatedly seeking in the MP4. Decoders on other systems may differ slightly.

For interpretation, see the [MemoBench paper](https://arxiv.org/html/2606.27537v6#S4) and [metric definitions](https://github.com/MemoBench-Team/MemoBench/blob/main/docs/metrics-reference.md). The image comparisons in the interactive report use JPEG previews. The scores use uncompressed prediction arrays.
