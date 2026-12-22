# Tabletop physics and forward prediction

The engine moves a seven-joint Franka Panda with two actuated finger slides in MuJoCo. A deterministic planner uses the known object and goal positions. It solves inverse kinematics for a downward-facing tool, then sends interpolated joint targets to torque-limited position servos. MuJoCo steps the arm, contacts and free bodies at approximately 600 Hz. The default 20 Hz recording has 169 samples from 0 to 8.4 seconds.

## Run a trial

Run these commands from the parent directory of `studio_engine` in a Python 3.12 environment with the dependencies in [requirements.txt](requirements.txt). Physics-only trials require no graphics context. Camera exports need a working offscreen OpenGL backend. On macOS, invoke the renderer from the main thread or a dedicated worker process.

```python
from studio_engine import describe, simulate

config = dict(seed=0, object="mug", color="red", goal="bowl",
              goal_color="white", distractors=2, wrist=True)
print(describe(config))
print(simulate(config, "demo.h5"))
print(simulate({**config, "friction": 0.01}, None, render=False))
```

Use `render=False` with an output path to keep all physical measurements without camera streams. Passing `None` as the path skips the file and returns summary statistics. Each failed manipulation still has measured outcomes and a list of failed checks.

The supported objects are a mug, block and cylinder. The arm can place the object in a bowl, tray or bin, or stack it on a fixed pedestal. Supply a `direction` of `left_to_right` or `right_to_left`. Optional parameters include `mass` in kg, the sliding coefficient `friction` at the fingertips, `variation` between 0 and 1 for seeded position and camera jitter, and 0 to 4 `distractors`. The [scene definition](scene.py) lists accepted colours, dimensions and defaults.

## Change the room or stack a block

The `room` setting selects a kitchen with an oak surface, a lab with a dark green gridded mat, or a warehouse with a steel workbench and striped edges. Shelves, cartons and instruments sit outside the manipulation area. These visual changes affect the camera inputs while keeping the physical task and controller identical for a matched seed.

The `pedestal` goal is a fixed 132 × 132 mm platform, 72 mm high. The planner raises the release point to match the platform, and the success checks measure whether the object remains upright on the top surface after the gripper retreats. All three object types fit. The support stays fixed throughout the episode.

```python
from studio_engine import simulate

for room in ("kitchen", "lab", "warehouse"):
    trial = dict(room=room, seed=12, object="block", goal="pedestal", wrist=True)
    print(simulate(trial, f"stack-{room}.h5"))
```

## Test a counterfactual

```bash
python -m studio_engine.predict demo.h5 replay.h5
python -m studio_engine.predict demo.h5 open.h5 --keep-open
```

Both runs use the known scene, camera model, friction, mass, initial generalized positions and velocities, and the planned joint targets. Each command is interpolated over the simulation substeps. The forecast starts from one fully observed state, including hidden body poses. It advances dynamics without reading future measured states, contacts, images or depths. Phase labels are copied as annotations. Scoring runs separately after the forecast is saved. Use `--no-score` to skip reading future observations even during evaluation, and `--no-render` to skip image output.

The counterfactual preserves the seven arm commands while commanding a constant 78 mm opening. Differences from the observed trajectory measure the effect of changing that input. The original trajectory cannot establish counterfactual accuracy. An exact replay checks numerical consistency under shared physics and initial conditions. It says nothing about transfer to a physical arm or visual inference from a single RGB image.

```python
from studio_engine.predict import predict, compare

summary = predict("demo.h5", "open.h5", keep_open=True)
errors = compare("demo.h5", "open.h5")
print(summary["success"], summary["max_lift"], errors)
```

For the default seed-0 example above, the normal grasp lifted the mug by 146 mm and left it 0.7 mm from the bowl centre. In the open-gripper run, the mug stayed on the table, 310 mm from the goal. On the 168 future frames at 320 × 240, the measurements were as follows.

| Compared with the original recording | Object position RMSE | RGB RMSE, 8-bit | Global RGB PSNR | Depth RMSE |
|---|---:|---:|---:|---:|
| Same commands | 0 mm | 0.00 | Exact match | 0 mm |
| Gripper held open | 227.7 mm | 11.61 | 26.83 dB | 20.9 mm |
| First frame repeated | 227.7 mm | 30.07 | 18.57 dB | 228.2 mm |

The open-gripper run still reproduced most of the scene and arm motion. It achieved much lower image error than the frozen image while failing to lift the mug. This is a local diagnostic on one simulated scene. It does not use external benchmark data.

Global PSNR is `10 log10(255² / MSE)` over all future RGB values. For zero MSE the JSON result sets `rgb_exact` to true and `rgb_psnr_db` to null. The position metric is the root mean square of Euclidean distances between object centres. Depth is optical-axis distance. Camera results can vary slightly across graphics drivers.

## What counts as success

All checks must pass at the recorded sample rate.

- Normal contact on each finger must exceed 0.2 N with the object at least 60 mm above its initial height for about 150 ms continuously.
- The conservative horizontal footprint must fit within the vessel opening or pedestal top. The centre height must be within 3 mm of the expected resting height on that surface and the final tilt below 10°.
- The target must remain in contact with the goal and below 0.05 N of finger force for the last quarter second. The jaws must end at least 4 mm wider than the object.
- Final linear speed must be below 15 mm/s, with less than 2 mm of drift over that last quarter second.

## HDF5 fields

`scene`, `config` and `summary` are JSON attributes. Forecasts add a `prediction` attribute. World axes are right-handed with +Z up and the table surface at Z = 0. Poses are `[x, y, z, qx, qy, qz, qw]` in metres. The low-level `sim_*` fields retain MuJoCo's native state order, which uses WXYZ for free-joint quaternions.

| Field | Shape | Meaning |
|---|---|---|
| `time`, `phase` | T | Seconds and phase IDs with names in `scene.phases` |
| `qpos`, `qvel` | T × 9 | Seven joint angles followed by two jaw translations, and corresponding velocities |
| `action` | T × 9 | Endpoint of the next control interval in radians and metres. The last command holds |
| `tcp`, `target_tcp` | T × 7, T × 3 | Actual tool-centre pose and desired position |
| `links`, `objects` | T × 11 × 7, T × N × 7 | Poses in the order of `scene.links` and `scene.objects` |
| `force`, `tactile` | T × 2, T × 2 × 16 × 16 | Target normal loads and per-cell normal loads in N, left then right |
| `pressure_kpa` | T × 2 × 16 × 16 | Mean normal pressure in each nominal pad cell. Force in N divided by 306/256 mm² and multiplied by 1,000. |
| `goal_contact` | T | Target in contact with the goal at that sample |
| `rgb`, `depth`, `segmentation` | T × H × W × 3, T × H × W, T × H × W | RGB8, metric float32 depth, uint8 body IDs |
| `wrist_pose`, `wrist_rgb` | T × 7, T × H × W × 3 | Optional wrist camera pose and RGB8 |
| `sim_qpos`, `sim_qvel`, `sim_ctrl` | T × nq, T × nv, T × 9 | Full float64 state and commands for replay |

Camera matrices use OpenCV axes with +X right, +Y down and +Z forward. The fixed camera extrinsics are in `scene.camera.camera_to_world`. The wrist pose is world-relative. Its mounting transform is `scene.wrist_camera.camera_to_hand`. On macOS the offscreen renderer may warn that clip-control depth precision is limited. The camera regression test checks recovered table height against the calibrated plane.

## Assumptions and limits

The planner knows the starting layout and follows scripted phases. The fingers hold objects by simulated contact and friction without a weld, teleport, attach operation or rescue step. The mug and bowl use segmented walls. The mug has a physical handle with simplified shell inertia. The selected goal is fixed. The room beyond the tabletop is visual scenery. The tactile map spreads sampled MuJoCo normal contact forces over the pad with a normalized Gaussian kernel. Each map sums to its finger load. These simulated forces have no calibration against a physical tactile sensor. Peak loads are maxima over the recorded samples.

## Tests

```bash
python -m unittest studio_engine.test_engine -v
STUDIO_TEST_RGB=1 python -m unittest studio_engine.test_engine -v
```

Tests cover all twelve object and goal combinations, low-friction slip, force conservation, wrist transforms, robot link names and prediction from a stripped file that has no future observations. The optional graphics tests check camera calibration, RGB-D replay, the open-gripper intervention and identical dynamics across all three rooms.

[Model provenance and licenses](NOTICES.md)
