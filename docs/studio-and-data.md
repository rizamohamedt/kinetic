# Studio and robot recordings

[Project](../README.md) · [Desktop setup](#desktop-studio) · [Recordings](#recordings) · [HDF5 and LeRobot](#data-and-integration) · [Local API](#local-api) · [Coverage](#product-coverage)

## One motion, two outcomes

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="media/player.png" width="850" alt="Open the interactive replay of a Panda arm lifting a red mug over a bowl"></a>
</p>

[Open the replay](https://rizamohamed.com/kinetic/) and drag the divider to compare the triangle mesh with the rendered robot. Switch from **Grasp** to **Fingers open** at 4.20 seconds. The left fingertip load drops from 7.57 N to zero. The arm follows the same path, but the mug stays on the table.

At the end, the mug positions differ by **31 cm**. The two videos still score **26.83 dB** against each other. Kinetic records poses and contact forces alongside RGB and depth so you can see where the two runs diverge.

[Physics and control](control-and-memory.md#physics-and-control) · [Camera geometry](camera-benchmarks.md#camera-geometry-and-scoring) · [Memory](control-and-memory.md#memory-under-intervention) · [API](api.md) · [Reproduce](reproduce.md)

## First run

In [Studio](https://rizamohamed-kinetic.static.hf.space/), set mass to 380 g, friction to 0.12 and seed to 7. Choose **Checks → Compare grips**. Only Firm and Precision complete the transfer.

### Desktop Studio

```sh
git clone https://github.com/rizamohamedt/kinetic.git
cd kinetic
make setup
make studio
```

Use [uv](https://docs.astral.sh/uv/), Python 3.12, Make and a C++17 compiler. The full studio needs a MuJoCo graphics context and a WebGL 2 browser. On macOS, `bash Launch.command` handles setup and launch together. For a headless machine, run `make quick` after setup to evaluate the task without cameras. [Setup and troubleshooting](../STUDIO.md)

<details>
<summary>Studio controls and data export</summary>

![Kinetic Studio displaying a Panda transferring a mug with live force traces, contact maps and synchronized playback](media/studio.png)

1. Choose **Checks → Compare grips** to run all three controllers from the same initial state.
2. Choose **Hold gripper open** to save a counterfactual. Scrub to the lift and switch between the wrist camera, depth and labels.
3. Open **Export** to save HDF5 or a LeRobot v3 dataset. Keep failures for diagnosis or export successful demonstrations only.
4. Open **Local CPU → Parallax** to inspect all 360 camera paths, filter by split and download the selected scores.

</details>

Kinetic runs locally after installation. Studio’s scripted controllers use known simulator state. The camera predictors use geometry and supplied camera or robot motion. Run both [learned policies](../rl/README.md) from the command line. The [browser rover](https://rizamohamed-kinetic.static.hf.space/rl/index.html) also runs a fresh MuJoCo simulation. Change the initial heading or move the dock, then compare the learned controller with the original and tuned scripts.

### Recordings

[Download the 12 episodes](https://huggingface.co/datasets/rizamohamed/kinetic-episodes) · [Schema and reader](https://rizamohamed.com/kinetic/docs/#formats) · [Replay checks](https://huggingface.co/datasets/rizamohamed/kinetic-episodes/blob/main/summary.json)

<details>
<summary>Preview the twelve recordings</summary>

![Twelve recorded scenes, including the paired mug attempts, the SO-101, a rover and a biped](media/episodes.png)

</details>

The recordings contain **2,297 samples at 20 Hz** over 114.25 simulated seconds. Eleven attempts pass. The failed grasp shares the same initial conditions and arm commands as its successful pair. Pooled RGB PSNR over frames 1–168 is 26.83 dB at 320 × 240 and 27.00 dB in the 160 × 120 Panda release. Both leave the mug centers 310 mm apart. [Recompute either score](https://rizamohamed.com/kinetic/docs/#video).

<details>
<summary>Compare browser and desktop capabilities</summary>

| Capability | Browser | Desktop |
|---|---|---|
| Panda physics | MuJoCo WebAssembly, 1,000 seeds, batches of 1–3 | Native MuJoCo, 12 episodes per Studio batch |
| Other robots | [Live rover simulation](https://rizamohamed-kinetic.static.hf.space/rl/index.html) and three recorded robot tests | New SO-101, rover and biped simulations |
| Camera streams | Preview sheets and original HDF5 recordings | Render fresh RGB, depth, labels and wrist RGB |
| Single-photo motion | Plane or depth layers, local GIF and PNGs | Parallax, Five planes, Sprint and Rapid |
| Storage | Last 12 runs in memory, JSON download | HDF5, LeRobot v3, Python SDK and local HTTP API |

Seven paired browser and native trials matched on all success checks. The largest observed differences were 0.275 mm in object coordinates and 2.43 N in fingertip force. Inspect the [physical model](../wasm/README.md) and [paired tests](../wasm/test.mjs) before treating a browser trajectory as a native replay.

</details>

## Data and integration

Run from the repository root after `make setup`. Recording camera streams requires a MuJoCo graphics context. Choose unused paths for new episodes.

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

[HDF5 schema](../studio_engine/README.md) · [LeRobot v3 mapping and loader](../lerobot_agent/README.md) · [Task grammar](../prompt.py) · [HTTP reference](api.md)

### Local API

Start `make studio` and use the port printed by `server.py`. The server binds to IPv4 loopback. This comparison returns three complete checklists without writing a dataset.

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
