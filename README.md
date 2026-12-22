<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="web/kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic</h1>
<p align="center">Run robot policies in MuJoCo and predict camera views on a CPU.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed-kinetic.static.hf.space/rl/index.html">live rover</a> ·
  <a href="#benchmarks">benchmarks</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">docs</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/#models">models</a>
</p>

<p align="center">
  <a href="https://rizamohamed-kinetic.static.hf.space/rl/index.html"><img src="rl/hairpin.gif" width="820" alt="Rover hairpin replay. The learned policy parks in 4.10 seconds. The original script misses the deadline."></a>
</p>

## Kinetic RL

[**Run the rover in your browser**](https://rizamohamed-kinetic.static.hf.space/rl/index.html) · [**Open in Colab**](https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/rl/try_kinetic.ipynb) · [**Hugging Face**](https://huggingface.co/rizamohamed/kinetic-rl) · [All models](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6)

Move the dock or change the starting angle. Three controllers get the same six seconds to park. In the [300 held-out routes](robots_lab/rover_rl/README.md), learned and tuned control both passed every trial. The learned rover parked 0.21 s sooner on average at a higher peak speed.

The selected [gripper policy](control_lab/grip_rl/README.md) completed all 300 new transfers. It used **20.2% less mean pad force** than a load-aware rule with the same success rate. Both experiments use simulator state.

To run the hairpin above, start in a fresh Python 3.12 environment.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-rl --exclude "*.zip" --exclude "*.gif" --exclude "*.ipynb" --local-dir kinetic-rl
cd kinetic-rl
python -m pip install -r rl/requirements.txt
python -m rl.run --task hairpin --seed 820000
```

[All eight task options](rl/README.md) · [Offline CPU bundle](https://huggingface.co/rizamohamed/kinetic-rl/resolve/main/kinetic-rl.zip?download=true) · [Interactive results](https://rizamohamed.com/kinetic/#rl)

## Parallax v2

Predict a camera sweep from one image and a supplied path. On 164 real MemoBench clips, the new widescreen mode scored **0.73432 SSIM at 640 × 360**, compared with 0.68162 for Kinetic Pose. At 128 × 128 the change was smaller, from 0.64611 to 0.64769.

[**Play the demo**](https://rizamohamed.com/kinetic/#parallax) · [**Hugging Face**](https://huggingface.co/rizamohamed/kinetic-parallax) · [**Download ZIP**](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-parallax-v2.zip?download=true) · [Code and per-clip evidence](benchmark/parallax_v2/README.md)

## One motion, two outcomes

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="web/replay.png" width="850" alt="Open the interactive replay of a Panda arm lifting a red mug over a bowl"></a>
</p>

[Open the replay](https://rizamohamed.com/kinetic/) and switch from **Grasp** to **Fingers open** at 4.20 seconds. The left fingertip load drops from 7.57 N to zero. The arm follows the same path, but the mug stays on the table.

At the end, the mug positions differ by **31 cm**. The two videos still score **26.83 dB** against each other. Kinetic records poses and contact forces alongside RGB and depth so you can see where the two runs diverge.

[Physics and control](#physics-and-control) · [Camera geometry](#camera-geometry-and-scoring) · [Memory](#memory-under-intervention) · [API](docs/api.md) · [Reproduce](#reproduce)

## First run

In [Studio](https://rizamohamed-kinetic.static.hf.space/), set mass to 380 g, friction to 0.12 and seed to 7. Choose **Checks → Compare grips**. Only Firm and Precision complete the transfer.

### Desktop Studio

```sh
git clone https://github.com/rizamohamedt/kinetic.git
cd kinetic
make setup
make studio
```

Use [uv](https://docs.astral.sh/uv/), Python 3.12, Make and a C++17 compiler. The full studio needs a MuJoCo graphics context and a WebGL 2 browser. On macOS, `bash Launch.command` handles setup and launch together. For a headless machine, run `make quick` after setup to evaluate the task without cameras. [Setup and troubleshooting](STUDIO.md)

<details>
<summary>Studio controls and data export</summary>

![Kinetic Studio displaying a Panda transferring a mug with live force traces, contact maps and synchronized playback](docs/media/studio.png)

1. Choose **Checks → Compare grips** to run all three controllers from the same initial state.
2. Choose **Hold gripper open** to save a counterfactual. Scrub to the lift and switch between the wrist camera, depth and labels.
3. Open **Export** to save HDF5 or a LeRobot v3 dataset. Keep failures for diagnosis or export successful demonstrations only.
4. Open **Local CPU → Parallax** to inspect all 360 camera paths, filter by split and download the selected scores.

</details>

Kinetic runs locally after installation. Studio’s scripted controllers use known simulator state. The camera predictors use geometry and supplied camera or robot motion. The separately trained [RL policies](rl/README.md) run from the command line.

### Recordings

[Download the 12 episodes](https://huggingface.co/datasets/rizamohamed/kinetic-episodes) · [Schema and reader](https://rizamohamed.com/kinetic/docs/#formats) · [Replay checks](https://huggingface.co/datasets/rizamohamed/kinetic-episodes/blob/main/summary.json)

<details>
<summary>Preview the twelve recordings</summary>

![Twelve recorded scenes, including the paired mug attempts, the SO-101, a rover and a biped](docs/media/episodes.png)

</details>

The recordings contain **2,297 samples at 20 Hz** over 114.25 simulated seconds. Eleven attempts pass. The failed grasp shares the same initial conditions and arm commands as its successful pair. Pooled RGB PSNR over frames 1–168 is 26.83 dB at 320 × 240 and 27.00 dB in the 160 × 120 Panda release. Both leave the mug centers 310 mm apart. [Recompute either score](https://rizamohamed.com/kinetic/docs/#video).

<details>
<summary>Compare browser and desktop capabilities</summary>

| Capability | Browser | Desktop |
|---|---|---|
| Panda physics | MuJoCo WebAssembly, 1,000 seeds, batches of 1–3 | Native MuJoCo, 12 episodes per Studio batch |
| Other robots | Three recorded tests | New SO-101, rover and biped simulations |
| Camera streams | Preview sheets and original HDF5 recordings | Render fresh RGB, depth, labels and wrist RGB |
| Single-photo motion | Plane or depth layers, local GIF and PNGs | Parallax, Five planes, Sprint and Rapid |
| Storage | Last 12 runs in memory, JSON download | HDF5, LeRobot v3, Python SDK and local HTTP API |

Seven paired browser and native trials matched on all success checks. The largest observed differences were 0.275 mm in object coordinates and 2.43 N in fingertip force. Inspect the [physical model](wasm/README.md) and [paired tests](wasm/test.mjs) before treating a browser trajectory as a native replay.

</details>

## Models

[**Model downloads**](https://rizamohamed.com/kinetic/docs/#models) · [Build all five locally](hub/README.md) · [Python and HTTP](docs/api.md) · [OpenAPI 3.1](web/openapi.json)

| Model | Additional input beyond the first image | Prediction | Evaluation |
|---|---|---|---|
| [Parallax](https://huggingface.co/rizamohamed/kinetic-parallax) | Camera poses and intrinsics | Five depth hypotheses for handheld paths, ground and background for synthetic paths | [v2 results](benchmark/parallax_v2/README.md) |
| [Sprint](https://huggingface.co/rizamohamed/kinetic-sprint) | Camera poses and intrinsics | Multithreaded C++ view synthesis | [Timing and scores](benchmark/README.md) |
| [Workstation](https://huggingface.co/rizamohamed/kinetic-workstation) | Gravity-aligned odometry, intrinsics and times | Desk, raised work area and uncertain foreground | [30 EMG-1 recordings](benchmark/pilots/emg_v2/README.md) |
| [LiDAR](https://huggingface.co/rizamohamed/kinetic-lidar) | Registered initial depth, poses, intrinsics and times | Depth-tested RGB-D reprojection | [10 iPhone sessions](benchmark/pilots/phone/README.md) |
| [SO-101](https://huggingface.co/rizamohamed/kinetic-so101) | Joint commands through the preceding step | Projected robot and carried cube in a fixed view | [40 robot episodes](benchmark/pilots/robot_v2/README.md) |

These are executable analytic models. Each ships with source, configuration, a synthetic demo, numerical evidence and a SHA-256 manifest. There is no checkpoint to load or inference service to call. Run any of them independently, for example

```sh
uvx --from huggingface_hub hf download rizamohamed/kinetic-parallax --exclude "*.zip" --local-dir .derived/parallax
cd .derived/parallax
uv run --python 3.12 --with-requirements requirements.txt run.py --demo wide --output wide.mp4
```

## Benchmarks

The [v2 evaluation](benchmark/parallax_v2/README.md) combines the new handheld renderer with the unchanged synthetic branch. Across 360 clips at 128 × 128, the mean was **0.55407 SSIM and 18.928 dB**. On the 164 real clips, v2 improved square SSIM on 95 clips and return PSNR on 97. The 95% interval for the square SSIM change includes zero.

[Syntheta reports](https://www.synthetaai.com/benchmarks.html) 0.668 real SSIM. Its static baseline is 0.605. Kinetic scored 0.47186 for the static baseline at 128 × 128 and 0.58637 at 640 × 360. The published speed test specifies a resolution, but the accuracy comparison lacks the input details needed for a direct ranking.

### Parallax v1 archive

**Parallax v1 reached 0.55335 SSIM and 18.871 dB at 128 × 128 over all 360 MemoBench clips.** Both averages exceed the external targets of 0.544 and 15.24 dB. On the real split our SSIM was **0.64611**, below 0.668. The reference specifies 128 × 128 for speed. Its accuracy resolution, exact conditioning and per-clip outputs are unavailable here. A comparison of published averages cannot establish who won an individual clip.

[Every frame](benchmark/research/scores/frame_metrics.csv) · [Every clip](benchmark/research/scores/clips.csv) · [Split reductions](benchmark/research/scores/summary.csv) · [Pixel hashes](benchmark/research/scores/outputs.csv) · [Paired analysis](benchmark/research/scores/paired.json)

![360 paired SSIM and PSNR points against the static frame, with real clips in blue and synthetic in orange](docs/media/paired.svg)

Each point is one video. Points above the diagonal improved on repeating frame zero. Parallax improved **both metrics on 339 clips**. Fourteen split the two metrics and seven lost both. In particular, `Barnyard_004` lost 0.07261 SSIM and 2.544 dB. Sprint improved both on 340 clips. There is a difference between the best average and the most wins.

### Does the new geometry help?

[Explore the paired deltas](https://rizamohamed.com/kinetic/#vision) · [Audit code](tools/paired_audit.py) · [Bootstrap intervals](https://rizamohamed.com/kinetic/data/paired.json)

Five planes led the eleven earlier controls by mean SSIM and PSNR on this benchmark. Against it, Parallax improved both measures on 76 clips, tied both on 196, lost both on 52 and split the metrics on 36. The fixed control was selected using all 360 paths. The table uses 20,000 paired resamples of whole clips. Distinct paths can share a scene.

| Parallax minus Five planes | SSIM change [95% interval] | PSNR change in dB [95% interval] |
|---|---:|---:|
| All 360 | +0.000584 [+0.000023, +0.001142] | +0.00397 [−0.00426, +0.01218] |
| Outside development, 336 | +0.000481 [−0.000107, +0.001055] | +0.00312 [−0.00518, +0.01127] |

Both intervals include zero outside development. The evidence for a gain over a frozen image is much stronger than the evidence for a gain over Five planes.

In a separate [Tabletop experiment](benchmark/tabletop/README.md), we changed the lower surface, top-edge occlusion and rolling-shutter approximation. Across all 164 real clips, return PSNR rose from 18.963 to 19.127 dB. Full-video SSIM fell to 0.64501 and PSNR to 20.063 dB. The return gain was 0.120 dB outside development, with a 95% interval from −0.051 to +0.294 dB.

### Complete MemoBench comparison

The rank columns show the original eleven-way comparison, with the external reference included. The comparison models come from [MemoBench, Table 2](https://arxiv.org/abs/2606.27537). The paper covers different clip lengths, resolutions and tasks. The Kinetic rows are local measurements and have no official rank.

| Method | SSIM ↑ | PSNR ↑ dB | Published SSIM rank | Published PSNR rank |
|---|---:|---:|---:|---:|
| **Kinetic Parallax v2** | **0.55407** | **18.928** | — | — |
| **Kinetic Parallax v1** | **0.55335** | **18.871** | — | — |
| Kinetic Sprint | 0.55220 | 18.862 | — | — |
| External reference | 0.544 | 15.24 | 1 | 2 |
| Stable Virtual Camera | 0.523 | 15.36 | 2 | 1 |
| LingBot-World | 0.490 | 14.41 | 3 | 3 |
| CogVideoX | 0.480 | 12.07 | 4 | 11 |
| HunyuanWorldPlay | 0.471 | 14.35 | 5 | 4 |
| Wan2.2 | 0.469 | 13.76 | 6 | 5 |
| LTX-Video | 0.455 | 13.42 | 7 | 7 |
| FantasyWorld | 0.427 | 13.23 | 8 | 8 |
| HunyuanGameCraft | 0.388 | 12.81 | 9 | 9 |
| Open-SoRA | 0.384 | 12.54 | 10 | 10 |
| Matrix-Game 2.0 | 0.376 | 13.49 | 11 | 6 |

### Every reported real-world and memory test

The middle column transcribes the **control → method** measurement from the published comparison. The next column pairs a local control with the method evaluated on the same local targets. PSNR is in dB. Only MemoBench has a confirmed shared clip collection. The other rows document separate experiments.

| Experiment | Published | Local | What the local test measures |
|---|---:|---:|---|
| Stera-10M household PSNR | 12.37 → 16.60 | **Unmeasured** | [Access and split limits](benchmark/pilots/stera/README.md). The 4.23 dB gap implies a 2.65× error ratio under pooled scoring. |
| EMG-1 workstation PSNR | 14.16 → 17.51 | 14.312 → **17.750** | [30 clips, 2,400 future frames](benchmark/pilots/emg_v2/README.md). Mean frame PSNR. Pooled scores are 12.804 → 16.203. |
| Phone with depth PSNR | 13.82 → 15.88 | 13.47 → **17.06** | [10 recordings, 800 future frames](benchmark/pilots/phone/README.md). Pooled PSNR. A fixed plane already gives 16.89. |
| Real MemoBench SSIM | 0.605 → 0.668 | 0.47186 → **0.64769** | [164 real clips, v2](benchmark/parallax_v2/scores/summary.json), square scoring. The static scores differ substantially. |
| Real MemoBench return PSNR | 15.59 → 16.27 | 15.923 → **19.215** | [3,777 return targets](benchmark/revisit.py), separately sampled over annotated phases and scored against the prediction suffix. |
| Real robot PSNR, six runs | 18.54 → 20.46 | 15.023 → **20.893** | [SO-101 development episodes 0–5](benchmark/pilots/robot_v2/README.md). The 34 later episodes gave 15.083 → 20.067. |
| Robot edge agreement | 0.451 → 0.517 | 0.6626 → **0.7199** | Local Canny F1 with one-pixel tolerance on the six development episodes. The other 34 gave 0.6535 → 0.6884. The published edge rule is unspecified. |
| Simulated camera return | 21.8 → 29.2, 5.5× | 17.80 → **26.29**, 7.07× | [96 paired views from 24 scenes](memory_lab/README.md). Whole-frame pooled MSE, with the object moved in half the trials. |

**What transferred?** For the workstation revision, 24 reserved clips scored 14.157 → 17.603 by mean frame PSNR and 12.842 → 16.077 by pooled PSNR. On all 40 SO-101 recordings, the new model improved PSNR over every prior control in every episode, reaching 20.191 dB over 12,800 future frames. Edge F1 averaged 0.6931, below the earlier cube projection at 0.6988. The real recordings informed design checks and evaluation. No real or simulated frames entered a training run. The external reference describes a predictor trained on simulation only.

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

All **29,160 frames** are included in the first row. Of the 360 clips, 211 exceed both published aggregate thresholds. That count uses two fixed numbers. The 339 paired wins above use each clip’s own static control. Earlier experiments had evaluated this release. The 336-clip row excludes the examples used to choose the present rules, so treat it as an exploratory check.

**Uncertainty.** The [paired bootstrap](benchmark/research/paired.py) resamples complete clips 50,000 times, preserving the real and synthetic counts. Against static, Parallax gained 0.12656 SSIM with a 95% interval of [0.12009, 0.13312] and 1.784 dB with [1.668, 1.899]. Against Sprint, all 196 synthetic outputs are byte-identical. On the real split, SSIM gained 0.00252 [0.00130, 0.00372] and revisit PSNR gained 0.140 dB [0.102, 0.179]. The full real PSNR gain of 0.019 dB has an interval of [−0.013, 0.048]. These intervals describe variation within this corpus.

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
| **Parallax** | **0.55335** | **18.871** | **0.54777** | **17.869** |

[Original 11 methods](benchmark/scores/summary.csv) round each clip to four decimals before reducing. [Parallax](benchmark/research/scores/summary.csv) keeps full precision. Both optional depth controls use existing Depth Anything V2 weights on the first image. All five camera predictors run without learned weights.

### Resolution sensitivity

| Experiment | Full SSIM | Full PSNR | Real SSIM | Real return PSNR |
|---|---:|---:|---:|---:|
| [Sprint at 128 × 128](benchmark/scores/summary.csv) | 0.55220 | 18.862 | 0.64359 | 18.824 |
| [Same Sprint frames enlarged to 640 × 360](benchmark/scores/display_summary.csv) | 0.59743 | 16.967 | 0.71889 | 18.418 |
| [Separate native 640 × 360 pose renderer](benchmark/wide/README.md) | 0.58407 | 17.529 | 0.68162 | — |

The middle row uses an enlarged output and separately resized references. A fixed 11-pixel SSIM window spans a different part of the scene. This alone moves a real score across 0.668. The static repeat also exceeds 15.24 dB in the native square protocol. Pixel scores are weak evidence of whether a model understands an action.

### CPU throughput

| Measurement | External reference | Kinetic Sprint measured |
|---|---|---|
| Hardware | Laptop CPU, six threads | Apple M5 Pro, six render workers inside one clip |
| Image size | 128 × 128 | 128 × 128 |
| Throughput | 15 fps | **40,299 outputs/s**, 39,801 future frames/s |
| Time | 65 ms per frame | **2.010 ms per 81-frame call**, 24.815 µs per output amortized |
| Model size | 12.7 MB | Zero learned parameters. The two compiled kernels occupy 105,264 bytes, excluding Python, libraries and source. |
| Operations | 5.5 billion per frame | No hardware operation count measured |
| Roofline | 59% of peak overall, 93% on main layers, compute limited | No matching hardware-counter study. The utilization claims remain unverified. |
| Offline | Yes | Yes, after setup |

[Five timed passes](benchmark/scores/speed.json) follow one warm-up over 360 preloaded inputs. The median render throughput is 2,687× the quoted 15 fps. The comparison changes the algorithm, machine and batching. It excludes decoding, compression, physics, display and network costs. It says nothing about time to first image or relative model quality. [Timing harness](benchmark/speed.py) · [Per-clip worker pool](benchmark/workers.h)

### What can we compare with NVIDIA?

The [MemoBench paper](https://arxiv.org/html/2606.27537v1#S4.T2) has no Cosmos row. These other evaluations are useful for designing a matched test. Their metrics belong to different datasets and workloads.

| System | Published test | What a matched run requires |
|---|---|---|
| [GEN3C, Table 1](https://research.nvidia.com/labs/toronto-ai/GEN3C/paper.pdf) | 19.88 dB and 0.78 SSIM on RealEstate10K, 18.66 dB and 0.67 on Tanks and Temples | Identical sequence IDs, pose scale, evaluation crops and camera paths |
| [Cosmos simulation, Tables 3–5](https://research.nvidia.com/labs/cosmos-lab/cosmos-simulation/technical-report.pdf) | Streaming generation in eight-frame chunks, 640 × 352, on a GB300 | Same observations, control signals, horizon, buffering and hardware |
| [Isaac Sim sensor benchmarks](https://docs.isaacsim.omniverse.nvidia.com/latest/reference_material/benchmarks.html) | Multiple 1280 × 720 cameras, with different annotators and scene complexity | Match sensor count, outputs, scene complexity, rendering fidelity and I/O |

## Physics and control

The simulator answers a different question from the image predictors. Given the initial geometry, mass, friction, robot state and intended action, will the robot actually finish the transfer? A MuJoCo solver integrates the controls through contact. A successful trajectory must pass all seven checks. No scripted attachment moves the object.

```python
import kinetic
from trials import config

# Reproduce the heavy grasp that slipped during the first stress test.
scene = config(424, True)
for name, score in kinetic.compare(scene).items():
    print(name, score["success"], round(1000 * score["goal_error"], 2), "mm")
```

| Paired suite | Conditions | Standard · 8.4 s | Firm · 11.2 s | Precision · 14.3 s |
|---|---|---:|---:|---:|
| [Nominal](control_lab/results/precision/standard.csv) | 40–140 g, μ 0.8–1.8 | 1,000 | 1,000 | 1,000 |
| [Stress A](control_lab/results/precision/stress.csv) | 180–450 g, μ 0.1–0.65 | 789 | 999 | 1,000 |
| [Stress B](control_lab/results/precision/stress2.csv) | Same ranges, different seeds | 775 | 998 | 1,000 |
| [Fresh stress](control_lab/results/precision/fresh.csv) | Seeds 300001–301000 | 793 | 998 | **1,000** |
| Fresh median XY error | All attempts, mm | 0.625 | **0.334** | 0.550 |

Each row contains 1,000 initial configurations per controller. The first two rows reuse layout seeds. Earlier failures in both stress blocks informed Precision. The final block was run after fixing the controller. All **12,000** physics rollouts keep the failures and use the same success test. Precision trades 3.1 seconds against Firm and has a higher median error on fresh stress. Even 1,000/1,000 only puts the two-sided Wilson 95% lower bound near 99.62% under independent Bernoulli sampling. These measurements apply to simulated scenes.

<details>
<summary><strong>Why seed 100425 slipped</strong> · grasp force, timing and actuator saturation</summary>

For symmetric pads with coefficient of friction $\mu$, a vertical lift with acceleration $a_z$ needs normal load per pad approximately

$$
N_{\min}=\frac{m(g+a_z)}{2\mu}.
$$

The planner uses $s(u)=10u^3-15u^4+6u^5$ for a displacement of height $h$ over time $T$. Its peak positive acceleration is $(10/\sqrt{3})h/T^2$. The ideal demand for seed 100425 fell from 24.03 N to 22.53 N to 21.96 N as the lift slowed.

Precision increases the finger position gain from 850 to 1,000 N/m and damping from 17 to 25 N·s/m. Lift, transfer and lowering each take 2.6 seconds. Both jaw actuators retain their ±22 N limits.

$$
F = \operatorname{clip}\left(k_p(q^\star-q)-k_v\dot q,-22,22\right).
$$

The force bound applies to the actuator. Contact impulses can give larger measured pad loads. The approximation ignores slip dynamics, off-center loads and contact compliance. [Derivation and numerical example](docs/dynamics.md) · [Grasp plan](control_lab/grip.py) · [Actuator definitions](studio_engine/world.py)

</details>

<details>
<summary><strong>Seven acceptance checks</strong> · what qualifies as a demonstration</summary>

1. Both fingers simultaneously register more than 0.2 N.
2. The object rises over 60 mm with bilateral contact for at least 0.15 s at the default sampling rate.
3. Its footprint clears the goal walls and height error is under 3 mm.
4. Final tilt is below 10°.
5. The final grip opens beyond the object width by 4 mm and contact falls below 0.05 N for the final quarter second.
6. The object remains supported by the goal over the same tail.
7. Final speed is below 15 mm/s and tail displacement stays under 2 mm.

[Executable acceptance function](studio_engine/engine.py) · [Matched trials](control_lab/precision.py) · [Summary](control_lab/results/precision/summary.json)

</details>

### Robot coverage

| System | Controller and instrumentation | Evidence |
|---|---|---|
| Franka Panda | Seven arm joints, two finger slides, pose IK, two cameras and two 16 × 16 tactile grids | [Placement sweeps](control_lab/results/precision/summary.json) |
| SO-101 | Damped IK, spring travel and force on two switches in sequence | 100/100 |
| Differential rover | Three waypoints with obstacle clearance, dock error and final velocity checks | 100/100, maximum dock error 1.45 cm |
| Simplified biped | Two fixed-foot reaches under a push with measured torso tilt, foot slip and support | 100/100, maximum tilt 0.91° |
| Imported robot | Self-contained GLB or primitive URDF preview in the browser | Visual inspection only |

The three secondary experiments use [300 recorded trials](robots_lab/tests/seed-sweep.csv) with [separate task criteria](robots_lab/README.md). A simulated SO-101 switch press and a real SO-101 video forecast are two distinct evaluations. The biped stands in place. Imported meshes do not acquire a controller automatically.

## Memory under intervention

![Simulated revisits of an unchanged room and a moved mug](memory_lab/results/revisit.png)

Store colored points in world coordinates using the camera calibration and optical-axis depth $z$. At a new pose, keep the nearest projected point on each ray and fill any gaps from observed colors.

$$
X_w=R_i(z K_i^{-1}\tilde p)+t_i,\qquad
\tilde p_j\sim K_jR_j^\top(X_w-t_j).
$$

| Query | Last RGB-D view | Retain earlier views | MSE ratio |
|---|---:|---:|---:|
| Scene unchanged, 48 views | 17.83 dB | 30.37 dB | 17.96× |
| Object moved, 48 views | 17.77 dB | 24.23 dB | 4.43× |
| Pooled, 96 views | 17.80 dB | 26.29 dB | 7.07× |

**The kitchen looked more accurate while the mug was in the wrong place.** On the union of the old and new mug masks, stale memory increased squared error from 5,460 to 11,500. Shifting the remembered points by the planned translation cut it to 938 on 48 successful views, a 12.26× reduction. On 48 failed-grasp views, trusting the intended motion raised error from 84 to 4,512. A contact gate recovered the original 84. The gate sees recorded pad feedback, so it is a state update after the action.

[Revisit experiment](memory_lab/README.md) · [Action intervention](memory_lab/action_test.py) · [Per-trial measurements](memory_lab/action/trials.csv) · [Feedback results](memory_lab/action/summary.json)

## Camera geometry and scoring

[Camera model](docs/geometry.md) · [Robot dynamics](docs/dynamics.md)

The predictor sees one source image, the prescribed future camera-to-world poses and intrinsics. Real camera poses were estimated from the recordings, so future viewpoint information is available. The scorer alone reads later RGB values and the annotated return interval. This is the camera-conditioned task in the [MemoBench protocol](https://github.com/MemoBench-Team/MemoBench#inference-protocol). It does not test whether a policy can choose those poses or follow arbitrary language prompts.

A plane $n^\top X=d$ in the source camera coordinates gives the target-to-source mapping below. For $X_s=R X_t+t$ and target ray $r=K_t^{-1}\tilde p_t$,

$$
\lambda=\frac{d-n^\top t}{n^\top Rr},
\qquad \tilde p_s\sim K_s(\lambda Rr+t).
$$

Parallax blends multiple depth hypotheses. It estimates the initial hold and smooths small pose outliers. A synthetic path uses a vertical world axis and a separate ground-plane approximation. Reprojection cannot reveal the true texture of a previously hidden surface. [Derive the maps and inspect the assumptions](docs/geometry.md)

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

The [metric code](benchmark/metrics.py) adds a small denominator epsilon. Averaging PSNR across frames weights logarithms of errors. Converting a pooled MSE instead weights the squared errors first. A gain of $\Delta$ dB corresponds to an error ratio of $10^{\Delta/10}$ for the same aggregation, with exact-match caps handled separately. This explains why the two EMG-1 reductions give different conclusions.

## Data and integration

```sh
.runtime/bin/python batch.py --prompt "Place the blue block in a tray in a lab" \
  --grip precision --count 4 --seed 20 --output runs/cubes --lerobot --successful-only
.runtime/bin/python -m robots_lab generate mobile --seed 7 --out runs/rover.h5
.runtime/bin/python -m robots_lab verify runs/rover.h5
```

For the default Panda episode, $T=169$ samples cover 8.4 seconds at 20 Hz including both endpoints. Dynamics integrate at 600 Hz. Firm records 225 samples and Precision records 287. The renderer can be disabled for physics sweeps.

| HDF5 stream | Shape | Contract |
|---|---|---|
| `rgb`, `wrist_rgb` | T × H × W × 3 | RGB8, fixed and wrist cameras |
| `depth`, `segmentation` | T × H × W | Float32 axial depth in metres, uint8 instance labels |
| `qpos`, `qvel`, `action` | T × 9 | Seven arm joints in radians and two slides in metres, velocities per second, next command target |
| `tcp`, `objects`, `links` | T × 7 or T × N × 7 | Position and XYZW quaternion in world coordinates |
| `force`, `tactile`, `pressure_kpa` | T × 2 or T × 2 × 16 × 16 | Normal force in newtons and uniform-cell pressure estimate in kPa |
| `sim_qpos`, `sim_qvel`, `sim_ctrl` | T × state width | Float64 simulator replay data |

At each pad the grid sum recovers the measured normal load. With 306 mm² of nominal contact area, $P_{\text{kPa}}=1000F_{\text{N}}/(306/256)$. These virtual cells have no hardware calibration. Depth precision can vary with the OpenGL driver. An episode with images can use 50–70 MB or more for longer motions.

[HDF5 schema](studio_engine/README.md) · [LeRobot v3 mapping and loader](lerobot_agent/README.md) · [Task grammar](prompt.py) · [HTTP reference](docs/api.md)

### Local API

Use the port printed by `server.py`. The server binds to IPv4 loopback. This comparison returns three complete checklists without writing a dataset.

```sh
curl -s http://127.0.0.1:8791/api/v1/compare \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Move the red mug into a white bowl","mass":0.42,"friction":0.15,"seed":7}'
```

| Method | Endpoint | Return value |
|---|---|---|
| GET | `/api/v1/health` | Version and native kernel availability |
| GET | `/api/v1/benchmarks` | Per-clip scores, split flags and controller results |
| GET | `/api/v1/fresh.csv` | Paired fresh stress trials |
| POST | `/api/v1/compare` | Three physical rollouts on a shared initial scene |
| POST | `/api/v1/predict` | PNG sequence and camera metadata in a ZIP |
| POST | `/api/start` | Asynchronous recording, replay, robot or photo job |

## Product coverage

Use this table to decide which experiments the studio can support before collecting a dataset.

| Capability | What runs here | Boundary |
|---|---|---|
| Room and furniture generation | Kitchen, lab and warehouse layouts, props, lights and colors | Three procedural environments with a common tabletop |
| Task generation | Mug, cylinder or block to bowl, bin, tray or pedestal, 12 colors, direction, mass and friction | One pick and place per instruction. Check parser output for unsupported details. |
| Demonstrations | Seeded batches with per-check validation, successful-only export and failure inspection | Scripted controllers with simulator state. The separate RL experiments run in simulation only. |
| Touch | Bilateral contact, per-cell pressure, force history and feedback experiments | Solver-derived normal loads. No physical sensor or shear measurement. |
| Prediction | Camera-conditioned image models, action-conditioned SO-101 video and replay of full simulator state | Each uses different inputs. No general-purpose text-to-video predictor. |
| Dataset formats | HDF5 for all robots and LeRobot v3 for Panda | Calibration and full state live in HDF5. The export maps a documented subset. |
| Warehouse and humanoid use | Pick and place, rover navigation, biped balance and reaching | No articulated shelf fleet, cloth folding, door opening, walking or real-world safety validation. |
| Offline execution | Local physics, rendering, API and scoring | First install and fresh dataset acquisition require access to their respective sources. |

## Reproduce

```sh
make setup          # Python environment and CPU kernels
make quick          # one headless Panda task
make test           # physics, API, input isolation and pilot regressions
make verify         # reduce recorded evidence without downloading footage
make models         # build and exercise all five standalone packages
make stress         # 12,000 physical rollouts into rerun/precision
make web            # optional frontend rebuild with Node and npm
```

A complete image rerun needs approximately 50 GB for the public media plus working space. Keep the raw files outside Git. Use `curl` and the pinned [dataset revision](https://huggingface.co/datasets/tonyc54/MemoBench/tree/fcdb9d2138c4152c76a84b9a57b4106b47f89e7b).

```sh
source .runtime/bin/activate
cd benchmark
python download.py --part all --workers 6
python evaluate.py --save-inputs --workers 3 --out output
python speed.py --inputs output/inputs --out output/speed.json
python display.py --workers 3 --out output
python research/score.py --raw raw --out output/parallax
python research/verify_scores.py --scores output/parallax
python research/paired.py --scores output/parallax
```

The two optional pretrained-depth controls have [separate instructions](benchmark/README.md). A compact cached rerun reproduced every Sprint pixel hash and all 29,160 frame comparisons. Two independent passes through the prepared Parallax cache produced byte-identical score files. The Parallax raw-data adapter has a mocked decoding regression test. The stored Parallax scores came from decoded inputs prepared during the original full evaluation.

| Directory | Start here |
|---|---|
| [studio_engine](studio_engine/README.md) | Rigid-body dynamics, cameras, contacts, acceptance checks and replay |
| [control_lab](control_lab/README.md) | Fixed-controller studies and failure analysis |
| [memory_lab](memory_lab/README.md) | Persistent RGB-D maps and action interventions |
| [robots_lab](robots_lab/README.md) | Alternate mechanisms, commands and measurements |
| [benchmark](benchmark/README.md) | Manifests, exact scores, optional controls, raw evaluation and timings |
| [benchmark/research](benchmark/research/README.md) | Parallax experiments, all frame rows, hashes and statistical tests |
| [hub](hub/README.md) | Standalone model recipes, signatures and verification |
| [websrc](websrc) | Three.js studio and documentation source |

## Contributing

A useful contribution starts with a reproducible failure. Include the clip ID or scene seed, input contract and the command that reproduces it. [Contributor guide](CONTRIBUTING.md) · [Report an issue](https://github.com/rizamohamedt/kinetic/issues) · [Security](SECURITY.md)

Original code is available under the [MIT license](LICENSE). Robot assets, upstream metrics, fonts and other third-party components retain their own [notices and terms](THIRD_PARTY.md). Cite the original datasets and [MemoBench](https://arxiv.org/abs/2606.27537) when reporting results.
