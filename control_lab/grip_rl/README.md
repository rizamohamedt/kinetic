# Kinetic grip policy

How much force does a gripper need to keep an object from slipping? A four-parameter policy adjusts both Panda jaws every 50 ms while the seven arm joints follow Kinetic’s Firm trajectory. It completed **300 of 300** held-out transfers, matching Firm, Precision and a load-aware analytic rule. Its mean force per pad was **7.69 N**, 20.2% below the analytic rule and 62.2% below Firm.

## Held-out tasks

Each cell counts successful transfers using the same 100 scenarios per row. The final row checks new layouts of the training task and stays outside the three-task aggregate.

| Transfer | First seed | Standard | Firm | Precision | Analytic | Learned |
|---|---:|---:|---:|---:|---:|---:|
| Mug to bowl | 820000 | 84 | 100 | 100 | 100 | 100 |
| Raised pedestal | 830000 | 85 | 100 | 100 | 100 | 100 |
| Reverse to bin, heavy and slippery | 840000 | 0 | 100 | 100 | 100 | 100 |
| **Three new tasks** | | **169/300** | **300/300** | **300/300** | **300/300** | **300/300** |
| Tray, new layouts | 810000 | 93 | 100 | 100 | 100 | 100 |

Standard takes 8.4 s and Precision takes 14.3 s with different actuator settings. Firm, the analytic rule and the learned policy use the same 11.2 s arm commands. The analytic rule requests 1 N plus 1.3 times the same noisy support estimate supplied to the policy, capped at 20.4 N.

| On 300 shared successes | Mean force per pad | 95% interval for learned minus reference |
|---|---:|---:|
| Selected policy | 7.687 N | — |
| Analytic | 9.638 N | −2.12 to −1.79 N |
| Firm | 20.362 N | −13.29 to −12.06 N |
| Precision | 21.992 N | −14.90 to −13.69 N |

Force is the mean across pads and 20 Hz contact samples during lift, transfer and lowering, then across episodes. The intervals use 10,000 paired bootstrap draws of successful episodes shared by both controllers. They describe sampling variation on this mixture of simulated scenes. They exclude uncertainty across training runs. A lower sampled mean does not establish lower impact peaks, damage risk or safe forces on hardware.

**Training variation matters.** The three runs passed 300, 264 and 265 of 300 respectively. The reverse transfers account for 34 of the second run’s misses and 33 of the third’s. The zero-weight starting policy passed 128. Setting both slip coefficients of the selected policy to zero without retraining reduced success to 46.

## How the policy works

The [environment](env.py) gives the controller an estimate of the support force per pad, computed as mass × 9.81 / (2 × friction) with a uniform ±20% multiplicative error. It also supplies vertical slip relative to the tool center since the start of lift and its change in the preceding 50 ms. This requires privileged simulator state and known object width. The controller never receives test labels or future states.

The [weights](results/policy.json) multiply a bias, estimated load divided by 8 N, slip divided by 2 mm and the slip change divided by 1 mm. Both slip features are clipped to [0, 2]. The nominal preload is 4 N plus 4 N times the weighted sum, clipped to [0.8, 20.4] N. It sets a position target using a nominal 850 N/m stiffness. Jaw motion is limited to 50 mm/s. The dynamics run at 600 Hz.

Each [training run](train.py) performs 32 updates with six Gaussian search directions per update. Each direction compares positive and negative perturbations on four fresh, matched scenes. That gives 1,536 training episodes per run and 4,608 total. The return adds 1 for success and 0.12 for a sustained airborne grasp. It subtracts 0.34 times the mean pad force divided by 20.4 N and 0.06 times the sampled peak divided by 22 N, capping each ratio at 1.5. No demonstration labels enter the updates.

Training and validation move blocks or cylinders left to right onto a tray with 0–3 distractors. Mass is uniform from 80 to 430 g and friction is log-uniform from 0.13 to 1.2. Layout and physical parameters use separate random streams. Training starts at seed 410000 + 3000 × run number, using 768 layouts per run. Validation uses 710000–710047 at initialization and every eight updates. Run 11 at step 32 had the highest validation return. The frozen policy was then evaluated on four disjoint seed ranges. The reverse condition also changes mass to 240–430 g and friction to uniform 0.105–0.18.

The [native Kinetic evaluator](../../studio_engine/engine.py) requires two-sided contact, a sustained lift, placement inside the destination, upright orientation, release, support and settling. A drop or a miss fails even if the gripper uses very little force.

## Reproduce

Run from the repository root using Python 3.12. Use fresh output directories.

```sh
python -m pip install -r rl/requirements.txt
python -m rl.run --task reverse_low_friction --seed 840000
python -m unittest control_lab.grip_rl.test_grip -v
python -m control_lab.grip_rl.benchmark --out grip-eval --workers 6
python -m control_lab.grip_rl.train --out grip-new --workers 6
python -m control_lab.grip_rl.benchmark --policy grip-new/policy.json --out grip-new --workers 6
```

The [benchmark CSV](results/benchmark.csv) has 3,600 simulation records plus 400 aliases labeled `rl` for the selected run. Count that run only once. The recorded SHA-256 hashes cover the raw command arrays on the reference machine. Floating-point differences across platforms can change them. The [tests](test_grip.py) compare the reference policies with Studio, replay closed-loop actions through the native engine and recompute the [summary and intervals](results/summary.json).
