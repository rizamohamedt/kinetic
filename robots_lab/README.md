# Three robot experiments

For the learned rover controller, see [Kinetic RL](rover_rl/README.md). The experiments below use the original scripted controllers.

Run these commands in the directory containing `robots_lab`. Python 3.12, NumPy 2.5.5, MuJoCo 4.2.0 and h5py 3.16.0 were used for the included results. Image capture needs a working OpenGL context. The physics checks can run without one.

```sh
python -m robots_lab generate arm --seed 7 --out arm.h5
python -m robots_lab generate mobile --seed 7 --out rover.h5
python -m robots_lab generate humanoid --seed 7 --out biped.h5
python -m robots_lab verify arm.h5
python -m robots_lab sweep --first 10001 --count 100 --csv results.csv
```

The Python API is `robots_lab.generate(kind, seed, path)`. It writes one HDF5 episode, replacing the requested file, and returns a dictionary of measurements and checks. `robots_lab.verify(path)` recomputes the seeded reference, replays the recorded actuator commands and checks the state, calibration, task criteria and basic image integrity. It allows for differences in pixel rendering across drivers. A failed task can still have an accurate, verifiable recording.

## Tasks and limits

Each controller uses simulator state. The camera streams are observations for downstream experiments. All controls act through MuJoCo actuators. Results apply to these three scripted tasks and their seeded ranges in simulation. No controller was trained or tested on hardware.

| Robot | Control experiment | Acceptance test |
| --- | --- | --- |
| SO-101 | Damped inverse kinematics guides the fixed jaw down onto two spring-loaded switches. The seed changes both button positions. | Each switch travels at least 10 mm under over 0.5 N of jaw contact, orange before teal. Both stay within 2 mm of rest for the last five samples. |
| Differential rover | Two wheel velocity servos follow three waypoints. The route, obstacle and starting heading vary. The chassis moves freely on tires and low-friction skids. | Cross each marker within 9 cm, keep 3 cm clearance using a conservative 20.5 cm vehicle radius, park within 4 cm and remain below 3 cm/s over the final six samples. |
| Balancing biped | A floating torso and 16 actuators reach two optical targets. Ankle commands respond to measured torso tilt. A horizontal push lasts 0.15 seconds. Targets and push vary by seed. | Keep the palm within 3 cm during the final eight samples of each hold. Tilt stays below 6° and sole drift below 2 cm. Each foot must bear more than 1 N at every sample after the initial 0.25 seconds. The target rings are visual markers with no collision response. |

The rover and biped use simplified rigid bodies. The rover uses known waypoints and column coordinates. The biped stands in place. The SO-101 uses a simulated jaw and spring contact model. Forces are solver estimates.

## Episode layout

MuJoCo integrates at 500 Hz. Measurements are sampled at 20 Hz. Distances use metres and times use seconds. The root attributes `scene`, `config` and `summary` store JSON, including joint indices, actuator order, task phases and per-episode checks.

| Dataset | Meaning |
| --- | --- |
| `time`, `phase`, `qpos`, `qvel` | Sample times, phase indices and full simulator state in MuJoCo order. Free-body orientations use WXYZ quaternions. |
| `ctrl`, `action`, `actuator_force` | Applied control at the sample, requested endpoint for the next 25 physics steps, and actuator torque in N m. The arm and biped ramp positions in radians. The rover holds wheel velocities in rad/s. The final action repeats the last applied control. |
| `disturbance` | Torso force and torque in world coordinates for the next interval. This has six columns and is zero outside the biped push. |
| `target`, `achieved`, `error` | Planned position, measured position and Euclidean distance. The arm tracks its moving jaw-tip reference. The rover tracks the active ground waypoint. The biped tracks the active ring center. |
| `rgb`, `robot_rgb`, `depth` | External and onboard 320 × 240 RGB plus external float32 optical-axis depth. The onboard views are wrist, forward and head cameras. Depth precision depends on the graphics driver, and the far clip value can denote sky. |
| `camera_to_world`, `intrinsics` | Per-frame 4 × 4 transforms and fixed 3 × 3 calibration, external camera first. OpenCV axes point right, down and forward. The first pixel center is (0, 0). |
| `model/xml`, `model/assets` | Self-contained MJCF and any referenced meshes. The arm also includes its model license. |

The arm records `button_travel` and `button_force` in orange, teal order. The rover adds `waypoint_error`, `clearance`, `heading` and `speed`. The biped adds `com`, `tilt_deg`, `foot_pos` and `foot_force` in left, right order for both foot arrays.

## Recorded tests

[All 300 physics trials](tests/seed-sweep.csv) use seeds 10001 through 10100 once per robot. Each task passed its checks in 100 of 100 runs. The rover ended at most 1.45 cm from the dock and the biped reached at most 0.91° of tilt. These trials exercise control and contact dynamics without rendering. For seed 7, replaying the saved commands from each of the three camera recordings reproduced the complete state trajectory with zero maximum absolute difference in joint positions and velocities on the tested setup.

## Model license

The [SO-101 MJCF and STL files](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101) come from MuJoCo Menagerie under its [Apache 2.0 license](so101/LICENSE). The bundled files are unmodified. At runtime the scene adds the switches, work surface, lighting and external camera and changes timestep and solver settings.
