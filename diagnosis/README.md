# Kinetic failure replay

[Open the interactive replay](https://rizamohamed.com/kinetic/#diagnosis) · [Panda trials](results.csv) · [Signal trials](signals.csv) · [Friction trials](slip.csv)

A Panda misses a pickup. Joint 2 first deviates at 150 ms. Only a 600 ms command delay matches both windows. Kinetic advances those commands and repeats the placement with the same delay still active. The corrected plan passes on the original layout and on a second layout.

## Run the demo

From the repository root, use Python 3.12 in a clean environment. No GPU, hardware connection or external service is required.

```sh
python -m pip install -r diagnosis/requirements.txt
python -m diagnosis demo --out replay
python -m diagnosis demo --seed 750002 --verify-seed 760002 --fault "Jaws 450 ms" --out jaws
```

Open index.html in the new output directory. Choose a sensor, scrub the traces, filter by passing candidates and select Compensated to inspect the correction. The report.json file records the onset search, fit and tail errors, per-channel errors and trial outcomes. Use a fresh output path for each run. The offline player embeds telemetry, so review it before sharing.

## What the benchmarks show

### Command delays in MuJoCo

Kinetic and [Alibi 0.3.1](https://github.com/isabella-sciences/alibi/releases/tag/v0.3.1) **tied on the shared comparison**. Each identified 192 of 192 injected delays, left 12 off-grid delays unresolved and accepted all 12 clean controls. Both located the same onset or absence of onset on all 216 traces.

[The harness](bench.py) passes identical simulated telemetry, nominal trajectories, scales and 16 candidate predictions to Kinetic and Alibi’s engine.compare. Kinetic generated the rollouts for both. This compares detection and scoring given a common model. We evaluated automatic correction only in Kinetic.

- Seeds 750001–750012 each cover joints 1, 2, 4 and the jaws at delays of 150, 300, 450 and 600 ms. The off-grid case is a 250 ms joint 1 delay. Each rollout starts from the same saved positions and velocities on its layout.
- At 20 Hz, the 12 channels measure joint angles, jaw positions, object height and pad loads. Scales are 0.001 rad, 0.25 mm and 0.25 N. Independent Gaussian measurement noise has standard deviation 0.2 times each scale.
- Both engines require three consecutive samples above four scales on any channel. Kinetic bisects a cumulative record of sustained excursions. Starting at onset, the first 60% ranks predictions by normalized RMS. Fit and remaining-window RMS must each be at most two, and fit must be below 80% of nominal. Kinetic abstains on ties, multiple passing explanations, short tails or a failed top fit.
- The input is a known offline trajectory. Advancing the affected commands by the estimated delay recovered **26 of 26** missed placements. All 166 previously successful transfers still passed. The same chosen correction on layouts 760001–760012 recovered **22 of 22** misses with 170 retained successes. Each layout hosts several injections, so these are repeated trials on 12 layouts per group. The injected delay is constant and remains active during verification.

### Recording-only comparison

[The signal benchmark](signals.py) gives both default tracking screens the same synthetic two-channel sinusoids at 100 Hz, scales of 0.01 and Gaussian noise of standard deviation 0.002. Each of 32 seeds contributes one example per row. A match requires a unique compatible family.

| Input | Kinetic | Alibi tracking |
|---|---:|---:|
| 80 ms delay | 32/32 | 32/32 |
| 40 ms first-order lag | 22/32 | 22/32 |
| +0.08 bias | 29/32 | 0/32 |
| 0.85 gain | 32/32 | 0/32 |
| Clean, no alarm | 32/32 | 32/32 |
| Linear drift, unresolved | 32/32 | 32/32 |

Alibi’s default tracking screen tests shifts and first-order response. Kinetic adds six bias and six gain settings. The injected values are on Kinetic’s grid. This comparison measures that extra coverage. Both tools returned ambiguous for ten lag traces. Kinetic returned ambiguous on three bias traces. Neither established a cause for drift.

### Friction loss

[The grip sweep](slip.py) tests 350 g objects on 12 layouts (770001–770012) with eight friction coefficients from 0.10 to 0.65 against a nominal coefficient of 1.0. Standard grip failed 36 of 96 placements. Just three failures had one compatible friction value. The other 33 admitted several. Three successful trials also had ambiguous deviations.

After inspecting the ambiguity, we added a rule that tries [Firm grip](../control_lab) on every compatible coefficient and proceeds only if all pass. It recovered **36 of 36** failed placements and **36 of 36** corresponding failures on layouts 780001–780012. It left successful trials alone. This is a development experiment. Firm grip changes both preload and timing, and adds 2.8 simulated seconds. The demo does not infer a unique friction value from a successful correction.

## Inspect your own data

```sh
python -m diagnosis trace.csv --reference target --observed position --scale 0.01 --out csv-report
python -m diagnosis arm.mcap --topic /servo --reference target --observed position --scale 0.01 --out log-report
python -m diagnosis data.parquet --episode 7 --scale 0.01 --out episode-report
python -m diagnosis tabletop.h5 --scale .001 .001 .001 .001 .001 .001 .001 .00025 .00025 --out joint-report
python -m diagnosis target.mp4 --video measured.mp4 --scale 2 --out video-report
python -m diagnosis log.json --model arm.xml --scale .001 --out model-report
```

- CSV and JSON take rows with timestamp in seconds and paired scalar or vector fields. Use JSON arrays for CSV vector cells. Defaults are action and observation.state. Supply one positive scale or one per observed channel. Compare aligned signals in matching units.
- MCAP uses JSON messages on one topic and log times. When a mismatch occurs, open marker.mcap beside the original in Foxglove and inspect /kinetic/diagnosis. Logging delay can mimic command latency.
- LeRobot Parquet uses episode_index and timestamp within one file. Kinetic tabletop-1.0 HDF5 uses synchronous sim_ctrl and qpos. These screens can detect normal servo lag as well as unexpected tracking errors.
- Videos need identical dimensions, length and constant frame rate with a single bright green marker of at least 12 pixels. The two channels are pixel coordinates.
- With a trusted local MuJoCo XML model, supply control vectors and observed qpos from the default initial state. Commands are held over each interval, which must span whole simulation steps. Kinetic replays delays of one to sixteen samples. The Panda-specific fix is limited to the simulated demo. Generic logs receive ranked explanations only.
- Run `python -m diagnosis.agent` as a local stdio MCP server. Its inspect_motion tool takes seconds, reference and observed matrices (one row per sample), and scale. It accepts inline data only and has no file or actuator tools.

## Reproduce the measurements

```sh
python -m unittest diagnosis.test_diagnosis
python -m pip install alibi-robotics==0.3.1
python -m diagnosis.bench panda-check.csv
python -m diagnosis.signals signals-check.csv
python -m diagnosis.slip slip-check.csv
```

All results here come from simulation or generated signals. The tail check uses the same recording. Only the intervention trials add a second layout. Model mismatch, varying delay and simultaneous faults can invalidate a proposed explanation. No hardware recovery or general advantage over Alibi has been established.
