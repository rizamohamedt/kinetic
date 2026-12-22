# Kinetic rover · closed-loop reinforcement learning

On 300 held-out MuJoCo routes, the learned wheel policy and a tuned feedback controller both parked successfully **300 times**. The original Kinetic controller parked **215 times**. All 85 additional successes came from hairpins, where the original controller ran out of time to stop.

| Route | First seed | Initial policy | Original | Learned | Capped learned¹ | Tuned feedback¹ |
|---|---:|---:|---:|---:|---:|---:|
| Hairpin | 820000 | 0 | 15 | 100 | 77 | 100 |
| Cross-lane | 830000 | 0 | 100 | 100 | 100 | 100 |
| Facing backwards | 840000 | 0 | 100 | 100 | 100 | 100 |
| **Unseen routes** | | **0/300** | **215/300** | **300/300** | **277/300** | **300/300** |
| Standard, new seeds | 810000 | 0 | 100 | 100 | 100 | 100 |

Each route uses 100 consecutive seeds, paired across policies. All three training runs passed the same 300 unseen routes. The difference from the original was +28.3 percentage points (95% paired bootstrap interval +26.0 to +30.7, 10,000 resamples stratified by route). This interval describes variation across simulated layouts within these three conditions.

¹ **Speed matters.** Both comparison columns on the right were added after the main evaluation. All controllers share the ±12 rad/s wheel limit. Applying the original 0.61 m/s and 3.1 rad/s command caps to the frozen policy cost 23 successes. Separately, the best of [24 feedback settings](results/sweep.csv) by standard validation return tied the learned policy. Its speed and yaw limits were 0.90 m/s and 5.0 rad/s, with distance and bearing gains of 6 and 8.

| On the 300 unseen routes | Learned | Tuned feedback |
|---|---:|---:|
| Mean time to park | 3.615 s | 3.822 s |
| Median final dock error | 0.204 cm | 0.995 cm |
| Mean peak speed | 0.915 m/s | 0.851 m/s |
| Mean RMS wheel command | 8.286 rad/s | 7.858 rad/s |
| Mean minimum clearance | 15.33 cm | 15.85 cm |

The learned policy parked sooner and closer to the target, with more aggressive commands and slightly less clearance. These are in-simulation results for state-based waypoint tracking. The benchmark does not evaluate visual navigation, independent planning, hardware transfer or another company's policy.

## Protocol

The standard task routes a differential-drive rover around one column via two markers to a dock near (0.84, 0) m. Each held-out condition changes one part of the route.

- Hairpins put the dock back at x = −0.84 m, 0.46–0.65 m off center on the passing side.
- Cross-lane routes put the dock at x = 0.84 m, 0.38–0.61 m off center on the opposite side.
- Backwards starts use yaw π ± 0.25 radians, retaining the standard dock.

The [original evaluator](../mobile.py) requires both markers within 9 cm, at least 3 cm clearance, braking with final dock error below 4 cm, and chassis speed below 3 cm/s for the last six samples. Episodes last 6 s at 20 Hz with 500 Hz physics. Parking time starts at the first sample from which braking and low speed persist to the end.

The [policy](policy.py) learns eight coefficients over distance, relative bearing, forward velocity and yaw rate. It uses simulator state. Both controllers share waypoint ordering, marker transitions at 8.4 cm and a brake latch at 1.5 cm. [Augmented random search](train.py) maximizes episodic return for progress, early parking, success and accuracy, with penalties for low clearance and command changes.

Each run uses 80 updates, 10 paired perturbations and 3 new standard layouts per update. The five highest scoring pairs drive each update. Three independent initializations and perturbation streams share training seeds 710000–710239 for 4,800 rollouts per run. Selection uses only mean return on 24 standard validation seeds 790000–790023 every five updates, including initialization. [Run 99 at update 60](results/run99/checkpoint.json) won. The initial policy is its untrained starting point.

## Reproduce

Run from the repository root with Python 3.12. To evaluate the included weights and regenerate the first-seed replays, run the following commands.

```sh
python -m pip install numpy==2.5.5 mujoco==4.2.0
python -m unittest robots_lab.rover_rl.test_rover -v
python -m robots_lab.rover_rl.benchmark --out /tmp/rover-eval
python -m robots_lab.rover_rl.sensitivity --out /tmp/rover-eval
python -m robots_lab.rover_rl.replay --out /tmp/rover-eval/replay.json
```

To retrain and score fresh checkpoints, run these commands in order.

```sh
out=/tmp/rover-retrained
for seed in 97 98 99
do
  python -m robots_lab.rover_rl.train --seed "$seed" --out "$out/run$seed"
done
python -m robots_lab.rover_rl.benchmark --models "$out" --out "$out"
python -m robots_lab.rover_rl.sensitivity --models "$out" --out "$out"
python -m robots_lab.rover_rl.replay --models "$out" --out "$out/replay.json"
```

[Paired episodes](results/episodes.csv) · [Summary](results/summary.json) · [Speed controls](results/sensitivity.csv) · [First-seed replays](results/replay.json) · [Training logs](results/)
