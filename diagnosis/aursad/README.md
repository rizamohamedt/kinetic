# Physical fault diagnosis on a UR3e

## Trio · Knot, Kernel and Phase

**Trio named 63 of 106 faults and raised four false alarms on 270 normal cycles.** Compared with Knot, Trio identified one more extra part and raised one fewer false alarm. Both correctly diagnosed only three damaged screws. The target of at least 92 correct diagnoses with at most three false alarms remains open.

[Run four recordings in Colab](https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/diagnosis/aursad/try_trio.ipynb) · [Hugging Face](https://huggingface.co/rizamohamed/kinetic-trio) · [Download the CPU kit](https://huggingface.co/rizamohamed/kinetic-trio/resolve/main/kinetic-trio.zip?download=true) · [All predictions](trio.csv) · [Confusion matrices](trio.json)

| Fault | Trio | Knot | Kernel | Phase | Trio false alarms |
|---|---:|---:|---:|---:|---:|
| Damaged screw | 3/34 | 3/34 | 23/34 | 26/34 | 0 |
| Extra part | 12/23 | 11/23 | 16/23 | 16/23 | 2 |
| Missing screw | 48/49 | 48/49 | 49/49 | 49/49 | 2 |
| Correct diagnoses | 63/106 | 62/106 | 88/106 | 91/106 | 4 |

Trio flagged 64 faulty cycles. It called one damaged screw missing and returned normal on 30 others. The [threshold audit](verify.py) finds an upper bound of 76 correct diagnoses at three alarms when the rankings and evidence scores stay fixed. This retrospective limit applies only to Trio on these cycles.

### How the ensemble decides

[Trio](trio.py) ranks faults with 50% Kernel, 30% Phase and 20% Knot. Kernel itself contains 75% Phase votes. The extra-part check isolates Kernel’s support vector machines by subtracting that Phase contribution. For damage, Trio adds a quarter of each of the Kernel and Phase damage-minus-normal scores to Knot’s neural margin. Missing screws use Knot’s vote and the Phase margin.

We compared rules and calibrated cutoffs with five folds of the same 1,103 training cycles. Each component predicted cycles outside its own fitting fold. Under a budget of nine alarms on 803 normal training cycles, the selected rule named 21/97 damaged screws, 49/62 extra parts and 141/141 missing screws. Those 211/300 diagnoses informed model selection. The 376 evaluation cycles are the same ones used in earlier comparisons.

The [NumPy exporter](export_trio.py) checks the complete ensemble against all 376 labels predicted by the training implementation and their ranking scores. The [verifier](verify.py) also reconstructs the combined scores from the published Knot, Kernel and Phase files.

## Knot · separate neural branches for damage and parts

**Knot correctly diagnosed 62 of 106 faults with five false alarms on 270 normal cycles.** Temporal diagnosed one more fault and raised two more alarms. The goal of 92 diagnoses with at most three alarms remains open.

[Download the NumPy kit](https://huggingface.co/rizamohamed/kinetic-knot/resolve/main/kinetic-knot.zip?download=true) · [Hugging Face](https://huggingface.co/rizamohamed/kinetic-knot) · [Predictions](knot.csv) · [Confusion matrices](knot.json) · [Model](knot_model.py)

| Actual fault | Ranked first among faults | Correct after threshold | Normal cycles given this diagnosis |
|---|---:|---:|---:|
| Damaged screw | 32/34 | 3/34 | 0 |
| Extra part | 13/23 | 11/23 | 3 |
| Missing screw | 49/49 | 48/49 | 2 |

The first column of counts ignores the normal class. On 29 damaged screws, damage ranked ahead of both other faults but the model returned normal. Overall, 30 damaged screws were called normal and one was called missing. With the same rankings and evidence scores, adjusting only the cutoffs could give at most 71 correct diagnoses at three alarms on these cycles. [The audit](verify.py) calculates that retrospective bound without choosing new thresholds.

### How Knot works

[Training code](knot.py) fits two branches on the same 1,103 training cycles and 14-channel input windows. The damage branch sees 46 measurements of relative timing, threshold crossings and peak loads. The second branch sees 74 measurements including local torque, axial force and wrist moment around engagement, tightening and release. Each branch expands measurements over 12 piecewise linear intervals defined by training quantiles. We average the logits from three 64-unit networks per branch. The damage branch trains for 10 epochs and the other for 36.

Each fault gets a score relative to normal from its branch. We rank the three fault candidates with the existing Phase multipliers and require the winner to clear its own cutoff. Five stratified folds guided architecture selection and cutoff calibration. The final rule named 195/300 training faults with 9/803 false alarms out of fold. We froze it before scoring the same 376 evaluation cycles used in earlier experiments. This repeated benchmark cannot establish generalization to another robot.

### Run Knot separately

From this directory with Python 3.12 and the source shards cached by the benchmark below, run

```sh
python3.12 -m venv /tmp/kinetic-knot
/tmp/kinetic-knot/bin/python -m pip install -r requirements-knot.txt
/tmp/kinetic-knot/bin/python knot.py /tmp/aur-data
/tmp/kinetic-knot/bin/python export_knot.py /tmp/aur-data /tmp/knot-kit
/tmp/kinetic-knot/bin/python /tmp/knot-kit/run.py
```

The [exporter](export_knot.py) checks every held-out score and label against the CSV. The first training example in the kit shows a damaged screw that Knot misses.

## Temporal forecast errors

**Temporal named 63 of 106 faults and raised seven false alarms on 270 normal cycles.** It flagged 64 faulty cycles, including one damaged screw classified as missing. Kernel named 88 faults with nine alarms. No evaluated model reached 92 correct diagnoses at three alarms or fewer.

[Download the CPU kit](https://huggingface.co/rizamohamed/kinetic-temporal/resolve/main/kinetic-temporal.zip?download=true) · [Hugging Face instructions](https://huggingface.co/rizamohamed/kinetic-temporal) · [Predictions](temporal.csv) · [Confusion matrices](temporal.json)

| Temporal diagnosis | Correct | Normal cycles given this diagnosis |
|---|---:|---:|
| Damaged screw | 3/34 | 1 |
| Extra part | 13/23 | 4 |
| Missing screw | 47/49 | 2 |

The [forecast model](temporal_model.py) learns normal behavior from 803 healthy training cycles. It uses nine lags of all 14 sensor channels to predict tool effort, axial force, wrist moment and motor current 10, 50 and 170 ms ahead. We summarize the errors around engagement, tightening and release. The [classifier](temporal.py) combines those features with timing and load measurements in a 180-tree forest. This is offline diagnosis of a complete cycle.

We refit both stages inside each of five training folds. We selected the classifier and three thresholds using only the 1,103 training cycles, maximizing correct diagnoses with at most nine false alarms on 803 normal cycles, roughly the requested alarm rate. This gave 184/300 correct diagnoses and nine alarms in training folds. The frozen rule generalized poorly to damaged screws on the same 376 evaluation cycles used for earlier models.

[Verification](verify.py) puts the retrospective ceiling at 73 correct diagnoses with at most three false alarms when only the thresholds can change. This bound applies to these fixed scores on this split. The [NumPy export](export_temporal.py) reproduces every held-out label and vote. The four bundled examples come from training.

## Fusion comparison

**Fusion correctly named 85 of 106 faults and raised nine false alarms on 270 normal cycles.** Combining Phase and Transfer with a larger external torque dictionary missed the goal of at least 92 correct diagnoses and at most three false alarms. Kernel still names three more faults at the same alarm count.

| Fusion diagnosis | Correct | Normal cycles given this diagnosis |
|---|---:|---:|
| Damaged screw | 20/34 | 3 |
| Extra part | 16/23 | 4 |
| Missing screw | 49/49 | 2 |

Fusion flagged 89 faulty cycles and gave four of them the wrong fault name. See the [376 predictions and scores](fusion.csv), [confusion matrices](fusion.json) and [model](fusion.py).

### Where the models agree

Phase and Transfer both raised alarms on the same eight normal cycles. At least one of them gave the correct diagnosis on 93 faulty cycles. Even a perfect selector choosing between their two final labels on each cycle would therefore raise at least eight alarms. Fusion combines scores before making a decision. With its rankings and evidence scores fixed, changing only its three thresholds could give at most 66 correct diagnoses within the three-alarm budget on this split. [Verification code](verify.py) computes these retrospective limits. They do not apply to new scoring models.

### Training and evaluation

We used all six archives from West and Deuse’s [Industrial screw driving dataset collection](https://doi.org/10.5281/zenodo.15393134) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The 34,082 records include the 1,700 runs already used by Transfer. After resampling torque traces and removing repeated window signatures, we used 400,584 windows from 33,382 distinct signatures to learn [16 filters](filters.csv) with minibatch k-means. See the [dictionary builder](dictionary.py) and [archive checksums](industrial.sha256).

We trained a ridge classifier on the filter responses. Phase contributes half the ranking score, Transfer and the new classifier a quarter each. Each fault has a separate confirmation score. We used five-fold predictions on the 1,103 training cycles to choose cutoffs retaining 67 damaged screws, 55 extra parts and 141 missing screws. This gave 263/300 correct diagnoses with 32/803 false alarms in training folds.

We froze the rule before scoring it on the same 376 AURSAD cycles used in earlier comparisons. This is a reused benchmark. [Masking the test labels](check_blind.py) left the predictions unchanged.

## Transfer comparison

**Transfer identified 17 of 23 extra parts, 20 of 34 damaged screws and 49 of 49 missing screws.** The same fixed rule produced 86 correct diagnoses and nine false alarms. Kernel still identifies two more faults at the same alarm count. None of the settings reached 92 correct diagnoses with three or fewer false alarms.

| Same 376 cycles | Transfer | Kernel | Phase |
|---|---:|---:|---:|
| Correct damaged screw | 20/34 | 23/34 | 26/34 |
| Correct extra part | 17/23 | 16/23 | 16/23 |
| Correct missing screw | 49/49 | 49/49 | 49/49 |
| Fault type correct | 86/106 | 88/106 | 91/106 |
| Any fault flagged | 89/106 | 91/106 | 96/106 |
| Extra-part false alarms | 4/270 | 5/270 | 12/270 |
| All false alarms | 9/270 | 9/270 | 17/270 |
| Overall correct | 347/376 | 349/376 | 344/376 |
| Macro F1 | 0.842 | 0.852 | 0.831 |

[All Transfer decisions and scores](transfer.csv) · [Matrices and cutoffs](transfer.json) · [Training and evaluation](transfer.py)

## Learning from a second screwdriving station

We used scenario S03 from Nikolai West and Jochen Deuse’s [Industrial screw driving dataset collection](https://doi.org/10.5281/zenodo.15393134), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The station drives screws into plastic components. Its torque traces differ in timing and scale from the UR3e recordings. The script verifies the archive checksum, resamples each torque trace to 512 points and learns two sets of temporal filters.

* Six principal components capture common patterns across all 1,700 external runs.
* Eight filters contrast torque variation in 150 washer and 150 deformed-thread runs with 500 controls. These 800 runs are a subset of the 1,700.

We applied the filters at three time scales to AURSAD torque, axial force and wrist moment. A kernel ridge classifier learned the target labels from 1,103 AURSAD training cycles. Each fold fit its own feature transforms. The external station supplied no UR3e labels.

We combined 40% ridge scores and 60% Kernel scores to rank the fault candidates with the Phase multipliers. The final check for damaged screws and extra parts used 80% ridge and 20% Kernel. For damaged screws we subtracted the normal score, and for extra parts we subtracted half the normal score. Missing screws used the Kernel score. A cycle returns normal if the proposed fault misses its cutoff.

Five-fold training predictions guided model selection. We selected the highest cutoffs retaining 67 damaged screws, 54 extra parts and 141 missing screws. In development that gave 262/300 correct with 33/803 false alarms. The improvement did not carry over to the reused test split. The [masked check](check_blind.py) repeats training after replacing every nontraining AURSAD label with normal. The [score audit](verify.py) reconstructs all decisions and bounds threshold-only changes. With Transfer’s rankings and scores fixed, changing only the cutoffs could yield at most 65 correct at three false alarms on this holdout. This retrospective limit applies only to these scores.

## Envelope comparison

**Envelope correctly named 88 of 106 faults with 10 false alarms on 270 normal cycles.** It matched the kernel model’s diagnosis count and raised one more false alarm. The kernel model remains the better choice on those two measures. No model here exceeded 91 correct diagnoses while holding false alarms to three or fewer.

| Same 376 cycles | Envelope | Kernel | Phase |
|---|---:|---:|---:|
| Damaged screws correct | 24/34 | 23/34 | 26/34 |
| Extra parts correct | 15/23 | 16/23 | 16/23 |
| Missing screws correct | 49/49 | 49/49 | 49/49 |
| Fault type correct | 88/106 | 88/106 | 91/106 |
| Extra-part false alarms | 4/270 | 5/270 | 12/270 |
| All false alarms | 10/270 | 9/270 | 17/270 |
| Overall correct | 348/376 | 349/376 | 344/376 |
| Macro F1 | 0.847 | 0.852 | 0.831 |

[Decisions and evidence by cycle](envelope.csv) · [Validation and test matrices](envelope.json) · [Model](envelope.py)

## What limits performance at three false alarms?

With Envelope’s fixed candidate labels and evidence scores, changing only its three acceptance thresholds can yield **at most 71 correct diagnoses** at three or fewer false alarms on this holdout. This is a retrospective upper bound for these scores. It does not limit other models or estimate performance on a new robot.

The [verification script](verify.py) counts normal cycles that proposed the same fault and scored at least as high as each correct candidate. A threshold that accepts that candidate must also accept those normal cycles. This gives the following per-class upper bounds.

| False alarms allowed for that class | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| Damaged screw | 7 | 9 | 22 | 24 |
| Extra part | 12 | 12 | 12 | 15 |
| Missing screw | 14 | 37 | 49 | 49 |

The three classes share one budget. The largest sum is 22 + 12 + 37 = 71. This audit runs after prediction and never feeds back into training or threshold selection.

## One rule across all cycles

Envelope compares moving averages and fluctuations in torque, axial force and wrist moment around contact, peak torque and release. It also follows load oscillations across wrench channels during fastening. Two new support-vector models compare these patterns with the training cycles. The event model contributes 10% to fault ranking alongside 80% from Phase and 10% from the original support-vector scores. We keep the Phase ranking multipliers.

Each cycle gets one proposed fault. A damaged screw requires enough support relative to half the normal score. Extra parts use a separate score combining Phase, the original support-vector model and the new fastening model with weights of 30%, 40% and 30%. Missing screws use the Phase vote. If the chosen fault fails its check the cycle is classified as normal. The CSV includes both the ranking votes and all three check scores.

Five-fold predictions on the 1,103 training cycles guided feature and weight selection. We chose the highest cutoffs retaining 67 damaged screws, 54 extra parts and 141 missing screws in those folds. Correct fault labels rose from 258 to 262 in development and false alarms fell from 37 to 36. Those gains did not carry over to the reused 376-cycle holdout. The masked-label check repeats fitting with all nontraining labels replaced by normal and compares every decision and score.

## Kernel and Phase

**The kernel model cleared seven of the 12 extra-part false alarms** without losing any of the 16 correct extra-part diagnoses. Across all fault types it made nine false alarms and named 88 faults. Phase still leads on correct fault diagnoses. Neither model exceeds 91 with three or fewer false alarms.

| Same 376 cycles | Kernel model | Phase |
|---|---:|---:|
| Correct damaged screw | 23/34 | 26/34 |
| Correct extra part | 16/23 | 16/23 |
| Correct missing screw | 49/49 | 49/49 |
| Fault type correct | 88/106 | 91/106 |
| Any fault flagged | 91/106 | 96/106 |
| Extra-part false alarms | 5/270 | 12/270 |
| All false alarms | 9/270 | 17/270 |
| Overall correct | 349/376 | 344/376 |
| Macro F1 | 0.852 | 0.831 |

[Per-cycle decisions and scores](kernel.csv) · [Validation and test matrices](kernel.json) · [Model](kernel.py)

Thirteen predictions changed. Eight normal cycles stopped triggering alerts. Five damaged screws were classified as normal, including three that Phase had correctly named and two it had called extra parts. The remaining nine false alarms included five extra parts, two damaged screws and two missing screws.

## How the kernel model works

Four support-vector classifiers each compare one label against the others. Their shared kernel averages four radial basis functions over contact timing, short windows across the cycle, frequency and load statistics, and windows centered on contact, peak torque and release. Each fold fits quantile transforms on its own training rows. Softmax transforms the four decision values into relative scores. These scores contribute 25% of the final vote and the existing Phase forests contribute 75%.

One rule applies to every episode. Rank the three fault classes with the Phase multipliers. For extra parts, require an absolute score floor so a weak normal vote alone cannot trigger an alert. For the other two faults, require a minimum margin over normal. Otherwise return normal. The scores are uncalibrated.

The five-fold training predictions determined the highest cutoffs retaining 66 damaged screws, 51 extra parts and 141 missing screws across 300 faults. Training-fold false alarms fell from 50 to 37 across 803 normal cycles. Model selection used those folds, so the validation numbers are development results. The 376-cycle test set is the same published holdout used in previous iterations. Its labels were excluded from fitting and threshold selection. A masked rerun reproduced all test scores and decisions.

## Phase and the previous blend

**91 of 106 faults correctly named, with 17 false alarms on 270 normal cycles.** Adding the timing of load oscillations identified one additional extra part. The three-alarm target remains open.

| Same 376 cycles | Phase | Previous blend |
|---|---:|---:|
| Damaged screw | 26/34 | 26/34 |
| Extra part | 16/23 | 15/23 |
| Missing screw | 49/49 | 49/49 |
| Fault type correct | 91/106 | 90/106 |
| Any fault flagged | 96/106 | 94/106 |
| False alarms | 17/270 | 17/270 |
| Overall correct | 344/376 | 343/376 |
| Macro F1 | 0.831 | 0.826 |

[Predictions and class votes](phase.csv) · [Confusion matrices and margins](phase.json) · [Classifier](phase.py)

Six predictions changed. Phase caught one previously missed extra part and flagged one damaged screw as an extra part. Two previous false alarms cleared and two new ones appeared. Of the 17 false alarms, 12 were extra-part predictions, three were damaged screws and two were missing screws. This small gain on a reused holdout needs independent confirmation.

## One decision rule for every cycle

Phase tracks oscillations near 5.75 Hz in tool torque, axial force and wrist moment. It measures how the signal phase changes between first load, peak torque and release. The estimates describe sensor cycles and do not directly measure screw rotations. A third random forest combines these features with timing and local measurements around those events. Its class votes contribute half the total. Contact and the previous timing forest each contribute a quarter.

For each cycle, rank damaged screw, extra part and missing screw using vote multipliers of 1.25, 1.5 and 1.5 respectively. Compare the top fault's unweighted vote share minus the normal share with its fixed margin. Below that margin, return normal. The same rule yields both the diagnosis count and the false alarms.

Model and margin selection used only five-fold predictions on the 1,103 training cycles. We chose the highest margins retaining at least the previous 65 damaged and 141 missing diagnoses and increasing extra parts from 50 to 51. That reduced training-fold false alarms from 69 to 50. The reduction did not carry over to the test set. The [masked-label check](check_blind.py) retrains with all nontraining labels replaced by normal and checks every test vote and prediction. The [verification script](verify.py) reconstructs decisions from the published votes and margins.

## Earlier operating points

The two-model blend correctly named **90 of 106 faults**, four more than Contact alone. It raised **17 false alarms on 270 normal cycles**, down from 19. The strict settings cut that to two, but each named just 57 faults. No single setting improved on 86 and kept false alarms at three or fewer.

| Setting | Damaged /34 | Extra /23 | Missing /49 | Named /106 | False alarms /270 | Correct /376 |
|---|---:|---:|---:|---:|---:|---:|
| Blend | 26 | 15 | 49 | 90 | 17 | 343 |
| Extra-part priority | 22 | 16 | 49 | 87 | 17 | 340 |
| Balanced | 22 | 12 | 49 | 83 | 11 | 342 |
| Strict | 0 | 8 | 49 | 57 | 2 | 325 |
| Strict blend | 1 | 8 | 48 | 57 | 2 | 325 |
| Previous Contact | 26 | 12 | 48 | 86 | 19 | 337 |
| Alibi aligned adapter | 14 | 4 | 47 | 65 | 91 | 244 |

[Five predictions per episode](seating.csv) · [Thresholds, validation and test matrices](seating.json) · [Run the comparison](seating.py)

## Measuring contact duration

A second random forest uses 55 measurements of torque and axial load, including the time from the first load threshold crossing to peak torque. We smooth axial load over seven samples and use the first and last points above 12 as the contact boundaries. Both forests use the same torque-aligned windows. The blend averages their class probabilities before weighting the votes.

Weights in damaged, extra, missing and normal order were (0.9, 1, 1.5, 1) for balanced, (0.9, 1.6, 1.5, 1) for extra-part priority and (1.25, 1.5, 1.5, 1) for the blend. Strict modes use unweighted scores. A fault must rank first and clear its class cutoff or the prediction becomes normal. We selected cutoffs to maximize exact fault diagnoses with at most six false alarms across 803 normal training cycles using five-fold out-of-fold predictions. Those validation scores informed selection.

We reused the published test split. After evaluating the single forest, we also tested the blend. Training, vote choices and threshold fitting used only the 1,103 training cycles. The table reports all five settings on the same holdout. A separate robot or collection would be needed for independent confirmation. Masking all nontraining labels reproduced every prediction.

## Previous Contact benchmark

Kinetic Contact correctly named **86 of 106 faults** on the same 376 held-out cycles, up from 49. It made 19 false alarms on 270 normal cycles, up from 3. With the same alignment, the Alibi template adapter named 65 faults and made 91 false alarms.

| Outcome | Kinetic Contact | Alibi adapter, aligned | Previous Kinetic | Previous adapter |
|---|---:|---:|---:|---:|
| Correct overall | 337/376 | 244/376 | 316/376 | 164/376 |
| Macro F1 | 0.790 | 0.483 | 0.503 | 0.340 |
| Fault type correct | 86/106 | 65/106 | 49/106 | 49/106 |
| Damaged screw | 26/34 | 14/34 | 0/34 | 6/34 |
| Extra part | 12/23 | 4/23 | 2/23 | 3/23 |
| Missing screw | 48/49 | 47/49 | 47/49 | 40/49 |
| Any fault flagged | 91/106 | 92/106 | 50/106 | 88/106 |
| False alarms | 19/270 | 91/270 | 3/270 | 155/270 |

[Predictions](contact.csv) · [Confusion matrices](contact.json) · [Classifier](contact.py) · [Split](split.csv)

## Why timing matters

The original approach stretched each complete cycle to the same length. Contact preserves 100 Hz timing. It takes a 1,000-sample window starting 50 samples before the first change in tool effort, repeating edge values where necessary. A constant signal uses the start of the trace. Both methods receive the same aligned windows. Kinetic uses two tool signals and the third Cartesian force component to measure peak timing, pauses, threshold crossings and changes in load. The Alibi adapter uses all 14 original channels with the same ranking rule as before. It flagged one more faulty cycle, counting incorrect diagnoses as alerts.

The split file is pinned by SHA-256. Only the 1,103 training cycles supplied labels for fitting, template construction and model selection. Five stratified folds without shuffling guided the choice of a balanced 200-tree random forest and a 1.25 multiplier on damaged-screw and extra-part votes. Training-fold validation gave 0.818 pooled macro F1. Correct damaged-screw counts varied from 4 to 18 per fold (19 or 20 examples each). The prior benchmark informed which faults to target, so this is a repeat evaluation on a known holdout. It does not measure transfer to another robot.

The [masked-label check](check_blind.py) replaces every nontraining label with Normal, refits both methods and compares every prediction and Alibi status with the published CSV. All 376 matched. No controller outcome flags or episode identifiers enter the features.

## Original comparison with normalized cycle lengths

Kinetic got **316 of 376** held-out screwdriving cycles right (84.0%). An Alibi 0.3.1 template adapter got **164** (43.6%). The difference came entirely from recognizing normal cycles. **Both named 49 of 106 faults correctly.** The adapter flagged more faults, including some it misclassified.

| Outcome | Kinetic | Alibi adapter | Nearest template |
|---|---:|---:|---:|
| Correct overall | 316/376 | 164/376 | 162/376 |
| Macro F1 | 0.503 | 0.340 | 0.332 |
| False alarms on normal cycles | 3/270 | 155/270 | 144/270 |
| Any fault flagged on faulty cycles | 50/106 | 88/106 | 87/106 |
| Damaged screw correctly named | 0/34 | 6/34 | 0/34 |
| Extra part correctly named | 2/23 | 3/23 | 5/23 |
| Missing screw correctly named | 47/49 | 40/49 | 31/49 |

Always guessing normal scores 270/376. Kinetic missed every damaged screw as a specific diagnosis. These are complete cycles on one setup with known fault types. The test does not establish online detection, transfer to a new robot or diagnosis of internal robot failures.

[Every prediction](predictions.csv) · [All 2,045 source assignments](split.csv) · [Confusion matrices](results.json) (truth in rows, predictions in columns)

### Original inputs and adapter rules

Both use the same labeled training cycles and 14 sensor channels. We interpolate each cycle to 256 positions in sample order using two tool channels, six wrench components and six currents. No process flags, commands, IDs, explicit duration or timestamps enter either predictor. Timing can still affect signal shape.

* Kinetic fits 300 balanced Extra Trees on the mean, spread, extremes and mean absolute change in 1, 4 and 16 windows across each cycle.
* We supply [Alibi](https://github.com/isabella-sciences/alibi) with a median normal trace and one median trace per fault, all from training. Each channel uses the normal training RMS deviation from its template. The action placeholder is unused. Alibi’s engine.compare uses its default onset and acceptance settings. Our adapter chooses the branch with the lowest fit error over the first 60% after onset if it beats normal, otherwise it returns normal. This forces one label even for ambiguous or unresolved rankings. It gives a task-specific comparison with a supervised classifier. Alibi does not ship this AURSAD classifier.
* Alibi’s own onset detector triggered on **97/106 faults and 242/270 normal cycles**. An onset is a deviation, not a diagnosis. The CSV preserves the original status and alert separately.
* The nearest-template control uses the same scaled templates over the full cycle without an onset gate.

## Leakage checks

The first split failed the duplicate check before training. We joined shard fragments by episode and grouped identical 256 × 14 inputs by SHA-256 before splitting. Among 2,045 labeled cycles we removed 423 redundant copies and both members of 61 pairs with conflicting labels. Only one unambiguous damaged-thread trace remained, too few to train and test separately. We also excluded 2,049 unlabeled supplementary cycles.

Within each remaining class we sort by numeric episode ID, retain the earliest copy of each trace and reserve the last quarter rounded up. Five preceding cycles per class form a gap. This leaves 1,103 training, 20 gap and 376 test cycles. This split controls exact duplicates. It cannot rule out shared parts, sessions or related traces. Episode order within a class does not establish a global chronological split.

## Reproduce

From this directory with Python 3.12, allow about 3 GB for the input cache. The script verifies the [shard checksums](sha256.txt), fits on training data and regenerates the CSV and JSON files.

```sh
python3.12 -m venv /tmp/kinetic-aur
/tmp/kinetic-aur/bin/python -m pip install -r requirements-knot.txt
/tmp/kinetic-aur/bin/python benchmark.py /tmp/aur-data
/tmp/kinetic-aur/bin/python contact.py /tmp/aur-data
/tmp/kinetic-aur/bin/python seating.py /tmp/aur-data
/tmp/kinetic-aur/bin/python phase.py /tmp/aur-data
/tmp/kinetic-aur/bin/python kernel.py /tmp/aur-data
/tmp/kinetic-aur/bin/python envelope.py /tmp/aur-data
/tmp/kinetic-aur/bin/python transfer.py /tmp/aur-data
# Optional rebuild of filters.csv from the six external archives
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /tmp/kinetic-aur/bin/python dictionary.py /tmp/aur-data
/tmp/kinetic-aur/bin/python fusion.py /tmp/aur-data
/tmp/kinetic-aur/bin/python temporal.py /tmp/aur-data
/tmp/kinetic-aur/bin/python export_temporal.py /tmp/aur-data /tmp/kinetic-temporal
/tmp/kinetic-aur/bin/python /tmp/kinetic-temporal/run.py
/tmp/kinetic-aur/bin/python knot.py /tmp/aur-data
/tmp/kinetic-aur/bin/python trio.py /tmp/aur-data
/tmp/kinetic-aur/bin/python export_trio.py /tmp/aur-data /tmp/trio-kit
/tmp/kinetic-aur/bin/python /tmp/trio-kit/run.py
/tmp/kinetic-aur/bin/python verify.py
/tmp/kinetic-aur/bin/python check_blind.py /tmp/aur-data
```

Błażej Leporowski, Daniella Tola, Casper Hansen and Alexandros Iosifidis recorded [AURSAD](https://doi.org/10.5281/zenodo.4559556) at 100 Hz with a UR3e and OnRobot screwdriver. We used the [FactoryNet conversion](https://huggingface.co/datasets/Forgis/FactoryNet/tree/3bea3cfc10545d898604f93170108576fd46d518/data). The [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) source labels appear here with split assignments and derived predictions.
