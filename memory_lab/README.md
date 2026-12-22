# What does a camera revisit score measure?

Open [the offline viewer](viewer.html) to switch between a static scene and a robot moving a mug while the camera is away. The four controls all use the same point projection, depth test and hole filling. The only change is which RGB-D observations they retain.

![Revisit comparison for the first seed](results/revisit.png)

The renderer reproduced a static scene using earlier observations. After an unseen pick and place, it still drew the object at its old location. Across the 48 post-action comparisons, retaining earlier views reduced whole-image MSE by 77%. **Inside the union of the old and new object silhouettes, MSE rose from 5,460 to 11,500.** A score dominated by the kitchen can improve while the manipulation target gets worse.

## Measured results

| Outcome | Comparisons | Last view PSNR | Memory PSNR | Last-view MSE ÷ memory MSE |
| --- | ---: | ---: | ---: | ---: |
| Nothing moved | 48 | 17.83 dB | 30.37 dB | 17.96× |
| After pick and place | 48 | 17.77 dB | 24.23 dB | 4.43× |
| Equally weighted outcomes | 96 | 17.80 dB | 26.29 dB | 7.07× |

These are 24 distinct seeded scenes. Each scene supplies two camera paths and two possible outcomes. The 96 comparisons share those scenes and observations. Full-image MSE averages squared differences across all 8-bit RGB channels, pixels and trials. The table converts **pooled** MSE to PSNR with `10 log10(255² / MSE)`. The [summary](results/summary.json) also reports the arithmetic mean of per-trial PSNRs. For masked scores each eligible pixel receives equal weight.

## What each control sees

| Renderer | Observations | Pooled full-image MSE |
| --- | --- | ---: |
| `latest` | Last off-axis RGB-D view | 1,079.54 |
| `recent4` | Four off-axis RGB-D views, including the last | 1,082.18 |
| `one_prior` | Third earlier tabletop view alone | 173.55 |
| `memory` | Three earlier tabletop views and the last off-axis view | 152.63 |

A single earlier tabletop view accounts for much of the gain. The same four-view budget spent on nearby off-axis views adds little. The camera turn matters too. Across both outcomes the last-view to memory error ratio was 5.33× at 25° and 8.79× at 45°.

## Protocol

1. Seeds 1200–1223 vary object, color, direction, receptacle, distractors, positions and camera in the supplied [Franka Panda kitchen](../studio_engine/README.md). All 24 actual MuJoCo rollouts passed the engine’s grasp, transport, release and settling checks. Every scene is included.
2. Each camera renders at 320 × 240 with a 42° vertical field of view. Earlier camera centers are 9.7–13.2 cm away from the requested viewpoint. The camera then looks away from the source object. Two paths end at 25° and 45° yaw relative to the query with a 5.0 cm position offset. The object was absent from all 48 last-view segmentation masks. [Extrinsics and intrinsics](results/cameras.json) use right, down, forward axes in metres.
3. Each [predictor](reprojection.py) receives past RGB images, optical-axis depth, source calibrations and the requested camera calibration. It backprojects samples to world coordinates and splats them into the new view with bilinear weights. A per-pixel depth buffer rejects distant samples. A coarse-to-fine color pyramid fills empty areas. No learned weights, model APIs, object IDs, robot actions or target observations enter prediction.
4. The [runner](run.py) computes all predictions before rendering the query. One query uses the initial state. The other uses the final state after an unobserved 8.4-second physical rollout. The arm returns near home after the move. Both outcomes score **the same prediction**. No action cue distinguishes the two.
5. For scoring, a query point is visible when it projects within the source image and agrees with source depth within 1% or 5 mm, whichever is greater. Mean support was 29.4% from the last view and 98.9% with memory. This check estimates geometric support. It can count two different objects at almost the same depth. `covered_fraction` instead measures raw splat coverage before filling holes.
6. In the [trial CSV](results/trials.csv), `object` covers the queried object's silhouette, `object_union` combines both possible silhouettes, and `changed` marks pixels differing by at least 16 in any RGB channel between the two target renders. This last mask may include shadows and minor arm motion. The first scene's images and RGB-D inputs are saved for both turns. The lower row in the figure enlarges a common 218 × 97 crop by 2× using nearest-neighbor sampling.

## Scope

This is a separate calibrated simulation. Its 7.07× result cannot verify the reference's unpublished revisit setup or be ranked against MemoBench. The predictor gets simulator depth, accurate camera poses and earlier views close to the requested pose. The camera turns, scene composition and relative frequency of unobserved motion materially affect the ratio. This experiment isolates static geometry reuse and does not test action-conditioned dynamics, autonomous robot control or noisy sensors.

## Reproduce

Run from the directory containing `memory_lab/` in Python 3.12. The first two commands replay the saved views and verify the reported scores without installing the simulator.

```sh
python -m pip install numpy==2.5.5 Pillow==13.0.0
python -m memory_lab.verify
```

For the full run keep `studio_engine/` beside `memory_lab/`. Choose a new output directory. Run rendering on the main thread with a working offscreen OpenGL backend.

```sh
python -m pip install -r memory_lab/requirements.txt
python -m memory_lab.run --out rerun
python -m memory_lab.verify --results rerun
python -m memory_lab.figure --results rerun
```

Each `inputs.npz` contains seven RGB-D observations, seven source poses, intrinsics and a query camera pose. The verifier independently regenerates the four controls from those inputs and checks them against the saved images. It also recomputes group errors from the CSV. The run used MuJoCo 4.2.0 on macOS. The driver warned that hardware clip control was unavailable, which can limit depth precision. Other OpenGL implementations can produce small pixel differences.

The [MuJoCo camera convention](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera) and [Python renderer](https://mujoco.readthedocs.io/en/stable/python.html) define the observation pipeline. See the supplied [model and software notices](../studio_engine/NOTICES.md) for the Panda assets. [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) provides image I/O and resampling.

## Can a gripper command repair the stale map?

[Switch the grip in the viewer](viewer.html#touch) to see a separate experiment. It uses the same 24 layouts, two turns, four RGB-D observations and the original Panda controller. The camera is still looking away during the maneuver. The standard trial uses an 80 g object with a friction coefficient of 1.5. Its paired stress trial uses 420 g and 0.15. This fixed stress condition is more severe than most of the 1,000 randomized trials.

The [command forecast](transport.py) finds the first and last instants with the commanded half-opening under 30 mm. It shifts the nearby cloud of points along that displacement, allowing 3 mm for release. It selects points at a height of 1.5–105 mm and within 62 mm of the commanded grasp axis. It receives the trajectory of the tool center and jaws before execution. It gets no mass, friction, object pose labels or observations from the future. It assumes one upright transfer without rotation. The scene uses a known horizontal table at z = 0.

A separate **feedback** estimate uses the forces recorded during the action. It suppresses the move if both pads show more than 0.5 N simultaneously for less than 75% of high transport samples. This is a map update after execution. The two other estimates are produced before the physics rollout. Segmentation enters only the scoring step.

| Condition | Successful placements | Memory MSE | With commands | With commands and touch |
| --- | ---: | ---: | ---: | ---: |
| Standard | 24/24 | 11,500.33 | 938.24 | 938.24 |
| Heavy and slippery | 0/24 | 84.22 | 4,512.10 | 84.22 |

The table pools squared errors over the union of the old and actual final silhouettes. That area changes with the outcome. Compare columns within a row. The command forecast improved all 48 standard views. It wrongly assumed a transfer in all 48 slippery views. Force feedback recovered the original static prediction on these failed lifts. A late slip, a partial transport, an unobserved collision or faulty sensing could break both rules. No real robot was used in this experiment.

The [individual trials](action/trials.csv) and [group means](action/summary.json) include full-image PSNR as well. To check the saved examples and rerun from the main Kinetic directory, use the studio environment.

```sh
python -m memory_lab.check_action
python -m memory_lab.action_test --out action-rerun
```
