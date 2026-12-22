<h1 align="center">Kinetic</h1>
<p align="center"><strong>Run robot policies in MuJoCo, inspect grasp forces and predict camera views on a CPU.</strong></p>
<p align="center">
  <a href="https://rizamohamed-kinetic.static.hf.space/rl/index.html"><strong>Drive the rover</strong></a> ·
  <a href="https://rizamohamed.com/kinetic/">Open the player</a> ·
  <a href="https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/rl/try_kinetic.ipynb">Run policies in Colab</a> ·
  <a href="https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/benchmark/parallax_v2/try_parallax.ipynb">Animate a photo</a> ·
  <a href="https://huggingface.co/rizamohamed/kinetic-rl">Hugging Face</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">Docs</a>
</p>

<p align="center">
  <a href="https://rizamohamed.com/kinetic/#rl"><img src="rl/hairpin.gif" width="800" alt="Hairpin route 820000 in MuJoCo. The original controller misses the deadline and the learned rover parks in 4.10 seconds."></a>
</p>

**Six seconds to park.** The rover has to pass two markers, clear the column and turn back. On this route the learned policy parks in **4.10 s**. The original script runs out of time. [Switch to the tuned script](https://rizamohamed.com/kinetic/#rl) and it parks in 4.40 s.

## Why did a damaged screw pass inspection?

[Run Trio in Colab](https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/diagnosis/aursad/try_trio.ipynb) · [Get the model on Hugging Face](https://huggingface.co/rizamohamed/kinetic-trio) · [Download the offline kit](https://huggingface.co/rizamohamed/kinetic-trio/resolve/main/kinetic-trio.zip?download=true) · [Compare results](diagnosis/aursad/README.md)

Plot torque and force on four UR3e training recordings. The first shows a damaged screw that Trio calls normal. Inspect the evidence behind that decision and compare it with the cutoff. On 376 separate evaluation cycles, Trio combined Knot, Kernel and Phase to identify **63/106 faults with four false alarms**, including only 3/34 damaged screws.

## Diagnose a screwdriving cycle on your CPU

[Download Kinetic Temporal (624 KiB)](https://huggingface.co/rizamohamed/kinetic-temporal/resolve/main/kinetic-temporal.zip?download=true) · [Hugging Face model card](https://huggingface.co/rizamohamed/kinetic-temporal) · [All 376 predictions](diagnosis/aursad/temporal.csv)

Run the four training examples from Hugging Face in a Python 3.12 environment.

```sh
python -m pip install numpy huggingface_hub
hf download rizamohamed/kinetic-temporal config.json model.npz run.py example.npy --local-dir kinetic-temporal
python kinetic-temporal/run.py
```

For the offline kit, unzip it and run `python run.py` with NumPy installed. Pass a 100 Hz recording with `python run.py cycle.npy`. Temporal identified **47/49 missing screws**, 13/23 extra parts and 3/34 damaged screws. It raised seven alarms on 270 normal cycles. The experimental model misses most damaged screws.

### Knot · a neural detector for screw damage

[Try Knot on Hugging Face](https://huggingface.co/rizamohamed/kinetic-knot) · [Download the CPU kit](https://huggingface.co/rizamohamed/kinetic-knot/resolve/main/kinetic-knot.zip?download=true) · [Compare diagnoses](diagnosis/aursad/README.md)

Knot correctly diagnosed **62/106 faults with five false alarms** on the same cycles. Only 3/34 damaged screws cleared the damage threshold. The first bundled example shows a missed diagnosis.

## Diagnose a missed pickup

[Replay the failure](https://rizamohamed.com/kinetic/#diagnosis) · [Run locally and inspect the benchmarks](diagnosis/README.md)

A 600 ms delay in joint 2 makes the Panda miss its pickup. Compare 16 explanations, then replay the corrected commands with the delay still active. Across 192 simulated delays, Kinetic and Alibi each identified all 192 from the same candidate traces. Kinetic’s compensation recovered 26 failed placements on the original layouts and 22 on a second set.

[Robot log benchmark](diagnosis/README.md#real-robot-recordings) · [Results on the site](https://rizamohamed.com/kinetic/#robot-logs)

Kinetic Servo predicted joint positions with lower error than Alibi 0.3.1 on **70/70 real robot recordings**. It did so using just the fit window of each episode and again with prior calibration. Both modes were tested on the same two datasets as the previous release. [Compare every episode](diagnosis/servo.csv).

[Physical assembly faults](diagnosis/aursad/README.md) · [Fusion predictions](diagnosis/aursad/fusion.csv) · [Kernel predictions](diagnosis/aursad/kernel.csv) · [Transfer predictions](diagnosis/aursad/transfer.csv)

On 376 held-out UR3e cycles, Kernel named **88/106 faults with nine false alarms**. Fusion combined Phase and Transfer with torque patterns learned from 34,082 external records. It named 85 faults, one fewer than Transfer, with the same nine false alarms. Phase named 91 with 17 false alarms. Our aligned Alibi adapter named 65 with 91 false alarms.

## First run

Already have [uv](https://docs.astral.sh/uv/) and a checkout? Run the example from the repository root with one command.

```sh
uv run --python 3.12 --with-requirements rl/requirements.txt python -m rl.run --task hairpin --seed 820000
```

<details>
<summary>Start from a clean checkout with Python and pip</summary>


Recreate the hairpin with Python 3.12 on macOS or Linux. The checkout includes the trained coefficients, robot meshes and test routes. The simulation runs without a display or GPU.

```sh
git clone --depth 1 https://github.com/rizamohamedt/kinetic.git
cd kinetic
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r rl/requirements.txt
python -m rl.run --task hairpin --seed 820000
```

</details>

Look for `"success": true` and a final `goal_error_cm` near **0.22**. To change the route, try `--task backwards` or [move the dock in your browser](https://rizamohamed-kinetic.static.hf.space/rl/index.html).

<details>
<summary>Run a Panda transfer and inspect the force trace</summary>

```sh
python -m rl.run --task mug_to_bowl --trace mug.npz
python -c "import numpy as np; print(np.load('mug.npz')['force'].max(axis=0))"
```

The second command prints the peak force in newtons for each pad. Use a new trace filename for each run. [All eight task options](rl/README.md) · [Notebook](rl/try_kinetic.ipynb)

</details>

<a name="benchmarks"></a>
## Kinetic RL

Both policies learned from episode rewards and act at 20 Hz using simulator state. Each faced three held-out conditions with 100 matched layouts per condition.

[**Rover steering**](robots_lab/rover_rl/README.md) · All three training runs passed **300/300** routes. Tuning the original script on validation routes raised its score from 215 to 300. Compared with that script, the selected policy parked 0.21 s sooner on average. It reached higher peak speeds and averaged 0.52 cm less clearance at the closest point.

[**Panda grip**](control_lab/grip_rl/README.md) · The selected policy and a load-aware rule both passed **300/300** transfers. On the same arm trajectory, the learned policy used **20.2% less force** during transport, averaging 7.69 N per pad against 9.64 N. The other two training runs passed 264 and 265 transfers.

The rover follows supplied waypoints. The gripper adjusts the jaws while a scripted planner moves the arm. These results cover simulation within each task family.

[**Download the policies**](https://huggingface.co/rizamohamed/kinetic-rl) · [Compare all six conditions](https://rizamohamed.com/kinetic/#rl) · [Train and evaluate](docs/reproduce.md#rover-and-gripper)

## Three experiments you can reproduce

| Question | Measured result | Evidence |
|---|---|---|
| [Can a rover learn from demonstrations?](robots_lab/rover_il/README.md) | Raw and filtered imitation policies both passed 200/200 new hairpins. Median dock error was 12.56 mm and 9.97 mm. Filtering also changed the mix of teachers. | [1,200 paired runs](robots_lab/rover_il/results/trials.csv) |
| [Can a grip failure be predicted before motion?](control_lab/risk/README.md) | Given simulated mass and friction, a force check caught 202 of 203 failures. It missed the only Firm failure. | [Predictions](control_lab/risk/results/predictions.csv) · [Outcomes](control_lab/risk/results/outcomes.csv) |
| [What happens between video frames?](docs/tactile.md) | The 100 Hz recorder measured 3.63 N on the left pad at 2.21 s. Interpolating the 20 Hz readings gives 1.01 N. | [Inspect both pads](https://rizamohamed.com/kinetic/#tactile) |

Run `make check-policies` with uv and Make to rerun the policy, contact and risk tests. These are CPU simulations. [See which features run in the browser, on desktop and on recorded data.](docs/studio-and-data.md#product-coverage)

## Real video and simulation

[Parallax Detail](benchmark/detail/README.md) scored **0.73532 SSIM** at 640 × 360 across all 164 real MemoBench clips, up from 0.73432 at the same size. Excluding the supplied frame gives 0.73201. [Download the CPU renderer](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-detail.zip?download=true).

[Run the G1 standing test](robots_lab/g1/README.md) or [export articulated furniture](studio_engine/catalogue/README.md). The furniture generator makes 2,880 sizes across four designs.

[Parallax Pulse](benchmark/parallax_pulse) reaches **0.66897 SSIM at 128 × 128** on 84 real MemoBench clips excluded from fitting. It improves 55 of 84 clips over Fusion. Scoring only the 80 predicted frames gives 0.66483. [Download Pulse](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-pulse.zip?download=true) · [Paired scores](benchmark/parallax_pulse/scores.csv)

[Parallax Fusion](benchmark/parallax_fusion) raises **128 × 128 SSIM from 0.66049 to 0.66645** on the same 84 real MemoBench clips excluded from fitting. It improves 56 clips and scores 0.66228 when the supplied first frame is excluded. [Download Fusion](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-fusion.zip?download=true) · [Per-clip scores](benchmark/parallax_fusion/scores.csv)

[Parallax Align](benchmark/parallax_align/README.md) improves **128 × 128 SSIM from 0.65081 to 0.66049** on 84 real MemoBench clips outside fitting. The 164-clip mean of 0.67172 includes 80 training clips. [Download the CPU demo](https://huggingface.co/rizamohamed/kinetic-parallax/resolve/main/kinetic-align.zip?download=true).

[Parallax Motion at 128 × 128](benchmark/parallax_motion/README.md) scored 0.64905 SSIM across 164 real clips including 44 used for fitting. On the other 120 clips the difference from Adaptive was inconclusive.

## Cloth and real recordings

[Rotate the sheet and switch paths](https://rizamohamed.com/kinetic/#cloth) to see where the near edge lands. With the rear corners fixed and both front corners already held, the longer path passed [50 of 50 simulated settings](cloth_lab/README.md). The shorter path passed five.

- [Real camera motion](benchmark/adaptive/README.md) · An optional detail model improved square SSIM from 0.63993 to 0.64035 on 152 clips outside fitting. PSNR fell by 0.049 dB.
- [Recorded SO-101 actions](benchmark/pilots/robot_v2/README.md#joint-response) · Calibrating each joint reduced mean absolute error on all 34 evaluation episodes.

## Interactive replays

| <a name="one-motion-two-outcomes"></a>[One motion, two outcomes](https://rizamohamed.com/kinetic/) | <a name="parallax-v2"></a>[Parallax v2](https://rizamohamed.com/kinetic/#parallax) |
|---|---|
| [![Mesh and shaded views of the same Panda carrying a mug](docs/media/player.png)](https://rizamohamed.com/kinetic/) | [![Calibration target and predicted view during a camera turn](benchmark/parallax_v2/preview.png)](https://rizamohamed.com/kinetic/#parallax) |
| At **4.20 s**, switch from **Grasp** to **Fingers open**. Left pad force drops from 7.57 N to zero. The mug ends up 31 cm away from its successful placement. [Inspect the recordings](docs/studio-and-data.md#recordings). | Given one image and a known camera path, Parallax scored **0.73100 SSIM** at 640 × 360 on 164 real MemoBench clips, excluding the input frame. Twelve clips guided development. [Compare clips](https://rizamohamed.com/kinetic/#comparison) · [Run Parallax](https://huggingface.co/rizamohamed/kinetic-parallax) |

## Guides

- <a name="desktop-studio"></a><a name="product-coverage"></a>**Studio** · [Try it online](https://huggingface.co/spaces/rizamohamed/kinetic) · [Install locally](STUDIO.md) · [Browser and desktop features](docs/studio-and-data.md#product-coverage)
- <a name="recordings"></a><a name="data-and-integration"></a><a name="local-api"></a>**Data** · [12 recorded episodes](https://huggingface.co/datasets/rizamohamed/kinetic-episodes) · [HDF5 and LeRobot](docs/studio-and-data.md#data-and-integration) · [Python and HTTP](docs/api.md)
- <a name="physics-and-control"></a><a name="robot-coverage"></a><a name="memory-under-intervention"></a>**Robots** · [Grasp checks](docs/control-and-memory.md#physics-and-control) · [Robot coverage](docs/control-and-memory.md#robot-coverage) · [Scene memory](docs/control-and-memory.md#memory-under-intervention)
- <a name="models"></a><a name="camera-geometry-and-scoring"></a>**Models** · [Hugging Face collection](https://huggingface.co/collections/rizamohamed/kinetic) · [RL controllers](rl/README.md) · [Five camera predictors](docs/camera-benchmarks.md#models) · [Geometry and scoring](docs/camera-benchmarks.md#camera-geometry-and-scoring)
- <a name="complete-memobench-comparison"></a><a name="every-reported-real-world-and-memory-test"></a><a name="resolution-sensitivity"></a><a name="cpu-throughput"></a><a name="what-can-we-compare-with-nvidia"></a>**Camera benchmarks** · [MemoBench](docs/camera-benchmarks.md#complete-memobench-comparison) · [Real recordings](docs/camera-benchmarks.md#every-reported-real-world-and-memory-test) · [Resolution](docs/camera-benchmarks.md#resolution-sensitivity) · [Timing](docs/camera-benchmarks.md#cpu-throughput) · [Protocols](docs/camera-benchmarks.md#matching-evaluation-protocols)
- <a name="parallax-v1-archive"></a><a name="does-the-new-geometry-help"></a><a name="where-the-parallax-v1-average-comes-from"></a><a name="ablations-at-128--128"></a>**Parallax v1** · [Archive](docs/camera-benchmarks.md#parallax-v1-archive) · [Paired tests](docs/camera-benchmarks.md#does-the-new-geometry-help) · [Splits](docs/camera-benchmarks.md#where-the-parallax-v1-average-comes-from) · [Ablations](docs/camera-benchmarks.md#ablations-at-128--128)
- <a name="reproduce"></a>**Reproduce** · [Run the checks](docs/reproduce.md) · [Source map](docs/reproduce.md#source-map) · [Documentation](docs/README.md)

## Contributing

Include a scene seed or clip ID, the input format and a command that reproduces the issue. [Contributor guide](CONTRIBUTING.md) · [Report an issue](https://github.com/rizamohamedt/kinetic/issues) · [Security](SECURITY.md)

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md). Cite the original datasets and [MemoBench](https://arxiv.org/abs/2606.27537) when reporting benchmark results.
