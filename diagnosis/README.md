# Kinetic failure replay

[Open the interactive replay](https://rizamohamed.com/kinetic/#diagnosis) · [Panda trials](results.csv) · [Signal trials](signals.csv) · [Friction trials](slip.csv)

A Panda misses a pickup. Joint 2 first deviates at 150 ms. Only a 600 ms command delay matches both windows. Kinetic advances those commands and repeats the placement with the same delay still active. The corrected plan passes on the original layout and on a second layout.

[Physical fault benchmark on 376 held-out UR3e screwdriving cycles](aursad/README.md)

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

### Original recording-only comparison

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

## Lag detection

[Per-trace decisions](lag.csv) · [Tracking code](tracking.py) · [Benchmark](lag.py)

Kinetic identified the **40 ms lag in 32/32** original synthetic trials using a residual check. Both engines ranked lag first 32 times. The original absolute error criteria still admit several candidates in ten trials, leaving **22/32 unique matches for both**. We used the original cases for development.

The difference is visible in the errors left after prediction. An incorrect time constant can follow the overall motion while leaving a series of errors in the same direction. Kinetic refines the best first-order time constant within one grid step on the fit window only. It then checks the scaled residuals on each window separately. For each originally passing candidate, it divides twice the sum of adjacent residual products by the sum of both adjacent residual energies. A candidate survives if the absolute ratio is below 0.5 and normalized RMS stays at most two in each window. Each window needs at least 30 samples. Only the original fit leader can be selected, and it must be the sole survivor. This assumes approximately independent sensor noise. Real servo errors may be correlated.

The CLI and MCP tool preserve the original status and winner. The extra result appears as `screened`. A separate `preferred` field reports an ambiguous fit leader whose RMS is less than half every alternative’s in both windows. Neither field triggers automatic correction. The CSV's kinetic_choice column combines the strict winner and this preference. Use the screened column for the numbers below.

| Synthetic set | Kinetic residual screen | Alibi 0.3.1 unique match | Both ranked correct family first |
|---|---:|---:|---:|
| Original 40 ms lag | 32/32 | 22/32 | 32/32 |
| Development, varying lag | 100/100 | 32/100 | 100/100 |
| Confirmation, varying lag | 100/100 | 23/100 | 100/100 |
| Confirmation, pure delay | 100/100 | 88/100 | 100/100 |

We used seeds 46500–46599 for development and 46600–46699 for confirmation. Each seed produced a two-frequency command, a first-order lag uniformly sampled from 22–74 ms, a separate integer delay and a clean control at 100 Hz. Gaussian noise had standard deviation 0.003. Neither tool flagged any of the 100 confirmation controls. Median absolute error in Kinetic’s fitted lag was **0.024 ms** on those 100 lag trials. These generated traces match the first-order model by construction. The table compares decision rules, including abstentions. Alibi also ranked the correct family first on every confirmation delay and lag.

## Real robot recordings

[Scores for all 70 episodes](servo.csv) · [Interactive comparison](https://rizamohamed.com/kinetic/#robot-logs) · [Predictor](servo.py) · [Benchmark](servo_bench.py)

Kinetic Servo had lower joint prediction error than Alibi 0.3.1 on **70 of 70 episodes** in both modes. Single episode uses no prior recordings at inference. Combined also uses the first ten recordings from the same dataset. The comparison uses Alibi’s default tracking screen.

| Median episode RMSE ↓ | Alibi | Single episode | Combined | Episodes |
|---|---:|---:|---:|---:|
| [Pick and place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) | 1.316 | 0.539 | 0.438 | 40 |
| [Blue cube](https://huggingface.co/datasets/mohsinarf/so101_pick_blue_cube_into_tray/tree/1ba30676bf22502233f2ab6be8a6730de8e3ae24) | 2.879 | 0.831 | 0.508 | 30 |

Blue cube episode 17 was the earlier model’s only loss. On the same 89 scored samples, Alibi scored 1.855, the earlier calibrated model 2.210, single episode 0.946 and combined 0.499.

### What each predictor sees

We used episodes 0–9 from each dataset to develop the method and choose settings, including position bandwidths. Episodes 10–49 and 10–39 are the same evaluation episodes used in the previous study. We knew the previous scores before this experiment. These results describe two familiar recording pipelines.

Both tools receive the same six channels at 30 Hz. Alibi detects the first sustained mismatch and ranks candidate responses on the next 60% of samples after onset. Servo uses the identical interval to estimate a common delay from five arm joints. It estimates the tracking error near each requested pose, blends three nearby delays and treats a stalled gripper as a possible contact until the commands reopen it. Command history before onset is available. Single episode does not load calibration states. Combined adds a bounded correction from the earlier calibrated model.

We withhold the last 40% of measured states after onset. Each prediction uses commands through that sample only. We compute the root mean square error across all six axes and scored samples per episode and report the median separately in each dataset’s units. Alibi is scored on its best fit even when it abstains from diagnosis. The evaluation covers **6,426 timestamps**. Neither dataset provides ground truth for physical fault attribution.

[Verification](verify_servo.py) reloads the raw data by frame index, blanks observations before onset, truncates future commands halfway through the forecast and checks the resulting predictions and scores. The harness checks all splits and Alibi scores against the previous release.

### Run Servo

Use the dependencies in the reproduction section below. The first command fetches only the requested Parquet shard and selects one episode. Open index.html and choose Single episode or Combined to see the predictions in the scored window.

```sh
python -m diagnosis benchmark --single cube --episode 17 --out single-replay
python -m diagnosis benchmark --calibrate cube --episode 17 --out combined-replay
python -m diagnosis.servo_bench .derived/robotlogs servo-check.csv
python -m diagnosis.verify_servo .derived/robotlogs
```

For a compatible recording, pass a command matrix and the observed prefix to `diagnosis.servo.predict(commands, fit_states, start=onset)`. Use the same channel order, units and frame rate. The function returns predictions only for the rows after the supplied prefix. The CLI’s generic tracking and the Panda intervention gate are unchanged.

### Previous tracking comparison

[Episode scores](real.csv) · [Evaluation code](real.py) · [Calibration model](calibration.py) · [Source hashes](parquet.sha256)

We used two 30 Hz datasets from [Alibi’s alignment study](https://github.com/isabella-sciences/alibi/blob/main/docs/study.md). For each dataset, episodes 0–9 supplied calibration and development data. We scored all remaining episodes. The metric is median episode RMSE across the six recorded joint channels in each dataset’s logged units, lower is better.

| Dataset | Scored episodes | Alibi | Kinetic default | Delay + offset | Kinetic calibrated | Lower than Alibi |
|---|---:|---:|---:|---:|---:|---:|
| [Pick and place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) | 10–49 | 1.316 | 1.316 | 1.118 | **0.482** | 40/40 |
| [Blue cube](https://huggingface.co/datasets/mohsinarf/so101_pick_blue_cube_into_tray/tree/1ba30676bf22502233f2ab6be8a6730de8e3ae24) | 10–39 | 2.879 | 2.879 | 2.689 | **0.592** | 29/30 |

**Without calibration the two engines tied** to within 0.0000001 on every episode. Alibi and Kinetic used identical data, scale two on each axis and the same onset and split. We scored the fit leader on the last 40% after onset even when the diagnosis was ambiguous or unresolved. All 40 pick-and-place cases were ambiguous and all 30 cube cases unresolved under the original rules. The logs lack verified physical fault labels. Prediction error cannot establish transport latency, cause or success on hardware.

**With calibration** Kinetic had 10 extra prior episodes per recording pipeline. It estimates a common shift from zero to eight samples on those episodes. For each joint it looks up the 32 most similar command histories and averages their tracking errors using inverse squared distance with a 0.25 stabilizer. Predictions use only command history and calibration recordings. The delay-plus-offset baseline uses the same calibration set with a fixed per-axis correction. Kinetic had lower error than Alibi on 69 of 70 episodes. On cube episode 17, Alibi scored 1.855 and calibrated Kinetic scored 2.210. Scores use 3,380 pick-and-place and 3,046 cube tail samples. Recordings within each pipeline are related. Avoid pooling units across datasets.

Run from the repository root after installing the dependencies below. The real-log command downloads only pinned Parquet files and checks their hashes. Select Prior only in the replay to inspect the exception.

```sh
python -m diagnosis.lag lag-check.csv
python -m diagnosis.real .derived/robotlogs real-check.csv
python -m diagnosis benchmark --calibrate cube --episode 17 --out cube-replay
```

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

The Panda and friction trials are simulations. The lag tests use generated signals. Real-log tests score prediction only. The tail check uses the same recording. Only the intervention trials add a second layout. Model mismatch, varying delay and simultaneous faults can invalidate a proposed explanation. No hardware recovery or general advantage over Alibi has been established.
