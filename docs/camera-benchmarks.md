# Camera models and benchmarks

[Project](../README.md) · [Choose a model](#models) · [Parallax v2](#parallax-v2) · [V1 archive](#parallax-v1-archive) · [Pilots](#every-reported-real-world-and-memory-test) · [Throughput](#cpu-throughput) · [Metrics](#camera-geometry-and-scoring)

## Models

For learned wheel and jaw control, use the separate [Kinetic RL release](https://huggingface.co/rizamohamed/kinetic-rl). Each camera predictor below receives one image plus motion or commands.

[**Model downloads**](https://rizamohamed.com/kinetic/docs/#models) · [Build all five locally](../hub/README.md) · [Python and HTTP](api.md) · [OpenAPI 3.1](../web/openapi.json)

| Model | Additional input beyond the first image | Prediction | Evaluation |
|---|---|---|---|
| [Parallax](https://huggingface.co/rizamohamed/kinetic-parallax) | Camera poses and intrinsics | Five depth hypotheses for handheld paths, ground and background for synthetic paths | [v2 results](../benchmark/parallax_v2/README.md) |
| [Sprint](https://huggingface.co/rizamohamed/kinetic-sprint) | Camera poses and intrinsics | Multithreaded C++ view synthesis | [Timing and scores](../benchmark/README.md) |
| [Workstation](https://huggingface.co/rizamohamed/kinetic-workstation) | Gravity-aligned odometry, intrinsics and times | Desk, raised work area and uncertain foreground | [30 EMG-1 recordings](../benchmark/pilots/emg_v2/README.md) |
| [LiDAR](https://huggingface.co/rizamohamed/kinetic-lidar) | Registered initial depth, poses, intrinsics and times | Depth-tested RGB-D reprojection | [10 iPhone sessions](../benchmark/pilots/phone/README.md) |
| [SO-101](https://huggingface.co/rizamohamed/kinetic-so101) | Joint commands through the preceding step | Projected robot and carried cube in a fixed view | [40 robot episodes](../benchmark/pilots/robot_v2/README.md) |

The five predictors use geometry and run without learned weights. Each package includes source, configuration, a synthetic demo, numerical evidence and a SHA-256 manifest. To try the wide Parallax path with [uv](https://docs.astral.sh/uv/), run these commands from the repository root.

```sh
uvx --from huggingface_hub hf download rizamohamed/kinetic-parallax --exclude "*.zip" --exclude "*.gif" --local-dir .derived/parallax
cd .derived/parallax
uv run --python 3.12 --with-requirements requirements.txt run.py --demo wide --output wide.mp4
```

## Benchmarks

The [v2 evaluation](../benchmark/parallax_v2/README.md) combines the new handheld renderer with the unchanged synthetic branch. Across 360 clips at 128 × 128, the mean was **0.55407 SSIM and 18.928 dB**. Relative to v1 on the 164 real clips, v2 improved square SSIM on 95 clips and return PSNR on 97. The 95% interval for the square SSIM change includes zero.

### Parallax v2

[Scrub the turn](https://rizamohamed.com/kinetic/#parallax) · [Explore all 164 clips](https://rizamohamed.com/kinetic/#comparison) · [Run and score v2](../benchmark/parallax_v2/README.md#reproduce)

[![Calibration target on the left and a predicted view at frame 20 on the right](../benchmark/parallax_v2/preview.png)](https://rizamohamed.com/kinetic/#parallax)

All rows below use the same 164 real handheld clips. The full score includes the source image. A higher resolution changes the part of the scene covered by the 11-pixel SSIM window, so compare methods within each row.

| Scoring size | Repeat input | Comparison | Parallax v2 | v2 excluding the input |
|---|---:|---:|---:|---:|
| 128 × 128 | 0.47186 | 0.64611 (Parallax v1) | **0.64769** | 0.64328 |
| 640 × 360 | 0.58637 | 0.68162 (Kinetic Pose) | **0.73432** | 0.73100 |

At 640 × 360, v2 improved SSIM over Pose on 158 of 164 clips. Enlarging v1 predictions gave 0.72095. Twelve real clips informed v2 development. The remaining 152 scored 0.72973 at 640 × 360 including frame zero. Earlier work used the full release. The recorded camera paths may contain information from later views.

[Per-frame scores](../benchmark/parallax_v2/scores/frames.csv) · [Per-clip scores](../benchmark/parallax_v2/scores/clips.csv) · [Paired intervals](../benchmark/parallax_v2/scores/summary.json) · [Controls](../benchmark/parallax_v2/scores/controls.csv)

### Parallax v1 archive

**Parallax v1 reached 0.55335 SSIM and 18.871 dB at 128 × 128 over all 360 MemoBench clips.** On the 164 real clips, v1 scored 0.64611 SSIM.

[Every frame](../benchmark/research/scores/frame_metrics.csv) · [Every clip](../benchmark/research/scores/clips.csv) · [Split reductions](../benchmark/research/scores/summary.csv) · [Pixel hashes](../benchmark/research/scores/outputs.csv) · [Paired analysis](../benchmark/research/scores/paired.json)

![360 paired SSIM and PSNR points against the static frame, with real clips in blue and synthetic in orange](media/paired.svg)

Each point is one video. Points above the diagonal improved on repeating frame zero. Parallax improved **both metrics on 339 clips**. Fourteen split the two metrics and seven lost both. In particular, `Barnyard_004` lost 0.07261 SSIM and 2.544 dB. Sprint improved both on 340 clips. Sprint won one more paired trial despite a lower average.

### Does the new geometry help?

[Explore the paired deltas](https://rizamohamed.com/kinetic/#vision) · [Audit code](../tools/paired_audit.py) · [Bootstrap intervals](https://rizamohamed.com/kinetic/data/paired.json)

Five planes led the eleven earlier controls by mean SSIM and PSNR on this benchmark. Against it, Parallax improved both measures on 76 clips, tied both on 196, lost both on 52 and split the metrics on 36. The fixed control was selected using all 360 paths. The table uses 20,000 paired resamples of whole clips. Distinct paths can share a scene.

| Parallax minus Five planes | SSIM change [95% interval] | PSNR change in dB [95% interval] |
|---|---:|---:|
| All 360 | +0.000584 [+0.000023, +0.001142] | +0.00397 [−0.00426, +0.01218] |
| Outside development, 336 | +0.000481 [−0.000107, +0.001055] | +0.00312 [−0.00518, +0.01127] |

Both intervals include zero outside development. The evidence for a gain over a frozen image is much stronger than the evidence for a gain over Five planes.

In a separate [Tabletop experiment](../benchmark/tabletop/README.md), we changed the lower surface, top-edge occlusion and rolling-shutter approximation. Across all 164 real clips, return PSNR rose from 18.963 to 19.127 dB. Full-video SSIM fell to 0.64501 and PSNR to 20.063 dB. The return gain was 0.120 dB outside development, with a 95% interval from −0.051 to +0.294 dB.

### Complete MemoBench comparison

The local 128 × 128 runs share 360 sequences of 81 frames each. See the [original comparison table](https://arxiv.org/abs/2606.27537) for its own tasks, clip lengths and resolutions. These Kinetic results use the local protocol.

| Method | SSIM | PSNR (dB) | SSIM excluding input | PSNR excluding input (dB) |
|---|---:|---:|---:|---:|
| Repeat the input | 0.42679 | 17.087 | 0.41963 | 16.063 |
| Kinetic Sprint | 0.55220 | 18.862 | 0.54661 | 17.861 |
| Kinetic Parallax v1 | 0.55335 | 18.871 | 0.54777 | 17.869 |
| Kinetic Parallax v2 | **0.55407** | **18.928** | **0.54850** | **17.927** |

### Every reported real-world and memory test

Each row pairs a local control with a method evaluated on the same targets. PSNR is in dB. The camera, arm and scene-memory tests use different observations and scoring rules.

| Experiment | Control → method | What the test measures |
|---|---:|---|
| Stera-10M household PSNR | **Unmeasured** | [Access and split limits](../benchmark/pilots/stera/README.md). |
| EMG-1 workstation PSNR | 14.312 → **17.750** | [30 clips, 2,400 future frames](../benchmark/pilots/emg_v2/README.md). Mean frame PSNR. Pooled scores are 12.804 → 16.203. |
| Phone with depth PSNR | 13.47 → **17.06** | [10 recordings, 800 future frames](../benchmark/pilots/phone/README.md). Pooled PSNR. A fixed plane already gives 16.89. |
| Real MemoBench SSIM | 0.47186 → **0.64769** | [164 real clips, v2](../benchmark/parallax_v2/scores/summary.json), square scoring. |
| Real MemoBench return PSNR | 15.923 → **19.215** | [3,777 return targets](../benchmark/revisit.py), separately sampled over annotated phases and scored against the prediction suffix. |
| Real robot PSNR, six runs | 15.023 → **20.893** | [SO-101 development episodes 0–5](../benchmark/pilots/robot_v2/README.md). The 34 later episodes gave 15.083 → 20.067. |
| Robot edge agreement | 0.6626 → **0.7199** | Local Canny F1 with one-pixel tolerance on the six development episodes. The other 34 gave 0.6535 → 0.6884. |
| Simulated camera return | 17.80 → **26.29**, 7.07× | [96 paired views from 24 scenes](../memory_lab/README.md). Whole-frame pooled MSE, with the object moved in half the trials. |

**What transferred?** For the workstation revision, 24 reserved clips scored 14.157 → 17.603 by mean frame PSNR and 12.842 → 16.077 by pooled PSNR. On all 40 SO-101 recordings, the new model improved PSNR over every prior control in every episode, reaching 20.191 dB over 12,800 future frames. Edge F1 averaged 0.6931, below the earlier cube projection at 0.6988. The real recordings informed design checks and evaluation. The five analytic predictors run without learned weights.

### Where the Parallax v1 average comes from

| Parallax scope | Clips | SSIM | PSNR | Return PSNR |
|---|---:|---:|---:|---:|
| All frames | 360 | 0.55335 | 18.871 | — |
| Excluding each first image | 360 | 0.54777 | 17.869 | — |
| Excluding every match to the initial camera and lens | 360 | 0.50603 | 16.667 | — |
| Outside the 24 development clips | 336 | 0.54927 | 18.747 | — |
| Real | 164 | 0.64611 | 20.103 | 18.963 |
| Real outside development | 152 | 0.63875 | 19.907 | 18.736 |
| Synthetic | 196 | 0.47574 | 17.840 | — |

All **29,160 frames** are included in the first row. Of the 360 clips, 211 exceed both fixed cutoffs used by the [recorded-data check](../tools/check.py), 0.544 SSIM and 15.24 dB. The 339 paired wins above use each clip’s own static control. Earlier experiments had evaluated this release. The 336-clip row excludes the examples used to choose the present rules, so treat it as an exploratory check.

**Uncertainty.** The [paired bootstrap](../benchmark/research/paired.py) resamples complete clips 50,000 times, preserving the real and synthetic counts. Against static, Parallax gained 0.12656 SSIM with a 95% interval of [0.12009, 0.13312] and 1.784 dB with [1.668, 1.899]. Against Sprint, all 196 synthetic outputs are byte-identical. On the real split, SSIM gained 0.00252 [0.00130, 0.00372] and revisit PSNR gained 0.140 dB [0.102, 0.179]. The full real PSNR gain of 0.019 dB has an interval of [−0.013, 0.048]. These intervals describe variation within this corpus.

### Ablations at 128 × 128

| Model or control | SSIM | PSNR | SSIM, future only | PSNR, future only |
|---|---:|---:|---:|---:|
| Repeat the input | 0.42679 | 17.087 | 0.41963 | 16.063 |
| Repeat a thumbnail | 0.39610 | 16.435 | 0.38855 | 15.402 |
| Rapid | 0.49306 | 18.072 | 0.48673 | 17.061 |
| Geometry | 0.50758 | 18.327 | 0.50143 | 17.318 |
| Calibrated | 0.54432 | 18.700 | 0.53862 | 17.697 |
| Calibrated Rapid | 0.52494 | 18.647 | 0.51900 | 17.643 |
| Sprint v1 | 0.54474 | 18.741 | 0.53905 | 17.738 |
| Sprint | 0.55220 | 18.862 | 0.54661 | 17.861 |
| Five planes | 0.55277 | 18.867 | 0.54718 | 17.865 |
| Frozen depth network | 0.50340 | 18.248 | 0.49720 | 17.238 |
| Frozen foreground depth | 0.54615 | 18.733 | 0.54048 | 17.730 |
| **Parallax v1** | **0.55335** | **18.871** | **0.54777** | **17.869** |

[Original 11 methods](../benchmark/scores/summary.csv) round each clip to four decimals before reducing. [Parallax v1](../benchmark/research/scores/summary.csv) keeps full precision. Both optional depth controls use existing Depth Anything V2 weights on the first image. All five camera predictors run without learned weights.

### Resolution sensitivity

| Experiment | Full SSIM | Full PSNR | Real SSIM | Real return PSNR |
|---|---:|---:|---:|---:|
| [Sprint at 128 × 128](../benchmark/scores/summary.csv) | 0.55220 | 18.862 | 0.64359 | 18.824 |
| [Same Sprint frames enlarged to 640 × 360](../benchmark/scores/display_summary.csv) | 0.59743 | 16.967 | 0.71889 | 18.418 |
| [Separate native 640 × 360 pose renderer](../benchmark/wide/README.md) | 0.58407 | 17.529 | 0.68162 | — |

The middle row uses an enlarged output and separately resized references. A fixed 11-pixel SSIM window spans a different part of the scene. Upsampling changes the score even when the predicted information stays the same. Pixel scores are weak evidence of whether a model understands an action.

### CPU throughput

| Measurement | Kinetic Sprint |
|---|---|
| Hardware | Apple M5 Pro, six render workers on one clip at a time |
| Image size | 128 × 128 |
| Throughput | **40,299 outputs/s**, 39,801 future frames/s |
| Time | **2.010 ms per 81-frame call**, 24.815 µs per output amortized |
| Model size | Zero learned parameters. The two compiled kernels occupy 105,264 bytes, excluding Python, libraries and source. |
| Execution | Offline after setup. No hardware operation or utilization counters were measured. |

[Five timed passes](../benchmark/scores/speed.json) follow one warm-up over 360 preloaded inputs. The median throughput excludes decoding, compression, physics, display and network costs. It measures rendering throughput without estimating time to first image or relative model quality.

[Timing harness](../benchmark/speed.py) · [Per-clip worker pool](../benchmark/workers.h)

### Matching evaluation protocols

A valid view-synthesis comparison needs identical sequence IDs, pose scale, crops and paths. For a streaming simulator, also match observations, controls, horizon, buffering and hardware. For a sensor workload, match the number and type of cameras, annotation passes, scene complexity and I/O.

[MemoBench protocol](https://arxiv.org/html/2606.27537v1#S4.T2) · [GEN3C view synthesis](https://research.nvidia.com/labs/toronto-ai/GEN3C/paper.pdf) · [Cosmos simulation](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf) · [Isaac Sim sensor workloads](https://docs.isaacsim.omniverse.nvidia.com/latest/reference_material/benchmarks.html)

## Camera geometry and scoring

[Camera model](geometry.md) · [Robot dynamics](dynamics.md)

The predictor sees one source image, the prescribed future camera-to-world poses and intrinsics. Real camera poses were estimated from the recordings, so future viewpoint information is available. The scorer alone reads later RGB values and the annotated return interval. This is the camera-conditioned task in the [MemoBench protocol](https://github.com/MemoBench-Team/MemoBench#inference-protocol). It does not test whether a policy can choose those poses or follow arbitrary language prompts.

A plane $n^\top X=d$ in the source camera coordinates gives the target-to-source mapping below. For $X_s=R X_t+t$ and target ray $r=K_t^{-1}\tilde p_t$,

$$
\lambda=\frac{d-n^\top t}{n^\top Rr},
\qquad \tilde p_s\sim K_s(\lambda Rr+t).
$$

Parallax blends multiple depth hypotheses. It estimates the initial hold and smooths small pose outliers. A synthetic path uses a vertical world axis and a separate ground-plane approximation. Reprojection cannot reveal the true texture of a previously hidden surface. [Derive the maps and inspect the assumptions](geometry.md)

For 8-bit RGB and $N$ scalar channel samples, the per-frame pixel measures use

$$
E=\frac{1}{N}\sum_i(\hat I_i-I_i)^2,
\qquad \mathrm{PSNR}=10\log_{10}\frac{255^2}{E}.
$$

Exact matches receive 99 dB. Grayscale SSIM uses an 11 × 11 Gaussian with $\sigma=1.5$, $C_1=(0.01\cdot255)^2$ and $C_2=(0.03\cdot255)^2$.

$$
\mathrm{SSIM}(x,y)=
\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}
{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}.
$$

The [metric code](../benchmark/metrics.py) adds a small denominator epsilon. Averaging PSNR across frames weights logarithms of errors. Converting a pooled MSE instead weights the squared errors first. A gain of $\Delta$ dB corresponds to an error ratio of $10^{\Delta/10}$ for the same aggregation, with exact-match caps handled separately. This explains why the two EMG-1 reductions give different conclusions.
