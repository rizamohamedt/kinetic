# Does filtering rover demonstrations improve parking?

All three behavior clones passed **200 of 200** new MuJoCo hairpins. The clone trained on successful runs finished closer to the dock than the full-data clone on 162 layouts. Its median final error was 9.97 mm, compared with 12.56 mm for the full-data clone. **Filtering did not improve the pass rate.**

| Controller | Demonstrations | Applied training actions | Passes | Median final miss (m) | Mean peak speed (m/s) |
|---|---:|---:|---:|---:|---:|
| Fixed open-loop replay | 1 | 120 replayed | 0/200 | 0.536812 | 0.859 |
| Clone, all demonstrations | 200 | 20,064 | 200/200 | 0.012562 | 0.787 |
| Clone, passing demonstrations | 110 | 9,424 | 200/200 | 0.009967 | 0.841 |
| Clone, random subset | 110 | 11,155 | 200/200 | 0.012277 | 0.768 |
| Original script | — | — | 22/200 | 0.013496 | 0.613 |
| Tuned script | — | — | 200/200 | 0.009429 | 0.857 |

Every method ran on each of the same 200 layouts. Miss is the final horizontal distance from the rover center to the dock center, including failures. Peak speed is the maximum measured chassis speed per run, averaged across runs. The original script failed the stop check on 178 layouts, even though its median miss was small.

## Protocol

1. Generate a pair of demonstrations for each training layout, seeds 910000–910099. Use the [original controller](../mobile.py) and the [tuned script](../rover_rl/sensitivity.py) selected in the earlier [standard-route sweep](../rover_rl/results/sweep.csv). Both use their existing settings. Hairpins were chosen because the original controller was already known to struggle with the deadline.
2. Keep every demonstration for the first clone. For the second, keep only whole demonstrations that pass all four existing checks. For the third, sample the same number of whole demonstrations uniformly without replacement, using NumPy seed 930000. Every clone omits commands after the brake latch engages and the unused final command.
3. Fit the same 32-nearest-neighbor regressor to each collection of observation and wheel-command pairs. The two inputs are distance to the active waypoint in units of 0.25 m and absolute bearing error in radians. Mirror the wheels on negative bearings during training and inference. Average both wheel targets over the nearest examples, splitting tied votes at the boundary equally.
4. Freeze the clones before running seeds 920000–920199. At 20 Hz each clone reads the current simulated state and commands its wheels for the next interval. All feedback controllers use the same marker sequencing and brake latch. Open-loop replay applies the tuned script’s 120 wheel commands from training seed 910000 unchanged, scoring its path afterward. No held-out outcomes enter training or filtering.

Each six-second route turns back around a column. The [evaluator](../mobile.py) requires both markers within 9 cm in order, at least 3 cm of clearance, entry into the brake phase within 1.5 cm of the dock, final error below 4 cm and speed below 3 cm/s for the last six samples.

## Limits

Passing demonstrations include **100 tuned and 10 original** runs. The random subset includes 52 tuned and 58 original runs. Filtering changes the teacher mix, action count and resulting speed. These results cannot isolate the effect of the checks from those changes. The random subset is one draw, and replay uses just one demonstration.

This local study uses fresh layouts of a single simulated route family and known waypoint positions. It evaluates neither visual navigation nor hardware. The filter is a deterministic task score. There is no human review or learned risk estimator.

## Reproduce offline

Run from the repository root with Python 3.12, NumPy 2.5.5 and MuJoCo 4.2.0 installed. No model download or renderer is needed.

```sh
python -m robots_lab.rover_il.study --out /tmp/kinetic-rover-il
python -m unittest robots_lab.rover_il.test_study -v
```

[Training demonstrations](results/demonstrations.csv) include each episode’s checks, number of active commands and random selection flag. [Held-out trials](results/trials.csv) contain all 1,200 evaluations. [Summary](results/summary.json) gives unrounded scores. The script regenerates the demonstrations and fits the clones in memory.
