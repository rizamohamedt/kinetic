# Robot control and scene memory

[Project](../README.md) · [Learned policies](#learned-policies) · [Grasp checks](#physics-and-control) · [Other robots](#robot-coverage) · [Scene memory](#memory-under-intervention)

## Learned policies

The two [Kinetic RL controllers](../rl/README.md) act every 50 ms from simulator state. Their training task, observations and success criteria differ. Each study selects a checkpoint using the training task’s validation layouts and tests three changes on 100 new layouts each.

| Policy | Learned behavior | What remains scripted | Records |
|---|---|---|---|
| [Differential rover](../robots_lab/rover_rl/README.md) | Wheel targets from distance, bearing and velocities | Route order and final brake | [Episodes](../robots_lab/rover_rl/results/episodes.csv) · [Speed controls](../robots_lab/rover_rl/results/sensitivity.csv) |
| [Panda gripper](../control_lab/grip_rl/README.md) | Jaw targets from estimated load and slip | Arm trajectory and timing | [Episodes and controls](../control_lab/grip_rl/results/benchmark.csv) |

[Change the rover route](https://rizamohamed-kinetic.static.hf.space/rl/index.html) · [Compare all six test conditions](https://rizamohamed.com/kinetic/#rl) · [Rerun the policies](reproduce.md#rover-and-gripper)

## Physics and control

Can the same gripper carry a heavier object? MuJoCo computes contacts from the initial geometry, mass, friction, robot state and controls. The pads must support the object through the lift. A successful trajectory must pass all seven checks.

The sweeps below use three scripted controllers. Run this example from the repository root after [setting up Studio](studio-and-data.md#desktop-studio) and activating `.runtime`.

```python
import kinetic
from trials import config

# Reproduce the heavy grasp that slipped during the first stress test.
scene = config(424, True)
for name, score in kinetic.compare(scene).items():
    print(name, score["success"], round(1000 * score["goal_error"], 2), "mm")
```

On seed 424, Standard and Firm both miss the target by about 275 mm. Precision passes all seven checks with 0.76 mm of final error. The table counts successes over complete suites.

| Paired suite | Conditions | Standard · 8.4 s | Firm · 11.2 s | Precision · 14.3 s |
|---|---|---:|---:|---:|
| [Nominal](../control_lab/results/precision/standard.csv) | 40–140 g, μ 0.8–1.8 | 1,000 | 1,000 | 1,000 |
| [Stress A](../control_lab/results/precision/stress.csv) | 180–450 g, μ 0.1–0.65 | 789 | 999 | 1,000 |
| [Stress B](../control_lab/results/precision/stress2.csv) | Same ranges, different seeds | 775 | 998 | 1,000 |
| [Fresh stress](../control_lab/results/precision/fresh.csv) | Seeds 300001–301000 | 793 | 998 | **1,000** |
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

The force bound applies to the actuator. Contact impulses can give larger measured pad loads. The approximation ignores slip dynamics, off-center loads and contact compliance. [Derivation and numerical example](dynamics.md) · [Grasp plan](../control_lab/grip.py) · [Actuator definitions](../studio_engine/world.py)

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

[Executable acceptance function](../studio_engine/engine.py) · [Matched trials](../control_lab/precision.py) · [Summary](../control_lab/results/precision/summary.json)

</details>

### Robot coverage

| System | Controller and instrumentation | Evidence |
|---|---|---|
| Franka Panda | Seven arm joints, two finger slides, pose IK, two cameras and two 16 × 16 tactile grids | [Placement sweeps](../control_lab/results/precision/summary.json) |
| SO-101 | Damped IK, spring travel and force on two switches in sequence | 100/100 |
| Differential rover | Three waypoints with obstacle clearance, dock error and final velocity checks | 100/100, maximum dock error 1.45 cm |
| Simplified biped | Two fixed-foot reaches under a push with measured torso tilt, foot slip and support | 100/100, maximum tilt 0.91° |
| Imported robot | Self-contained GLB or primitive URDF preview in the browser | Visual inspection only |

The three secondary experiments use [300 recorded trials](../robots_lab/tests/seed-sweep.csv) with [separate task criteria](../robots_lab/README.md). A simulated SO-101 switch press and a real SO-101 video forecast are two distinct evaluations. The biped stands in place. Imported meshes do not acquire a controller automatically.

## Memory under intervention

![Simulated revisits of an unchanged room and a moved mug](../memory_lab/results/revisit.png)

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

[Revisit experiment](../memory_lab/README.md) · [Action intervention](../memory_lab/action_test.py) · [Per-trial measurements](../memory_lab/action/trials.csv) · [Feedback results](../memory_lab/action/summary.json)
