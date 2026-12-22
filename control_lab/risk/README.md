# Can a grip failure be flagged before the arm moves?

A simple force estimate flagged **202 of 203 failures** before execution. All 202 came from Standard. It missed the only failed Firm grasp. Choosing the first unflagged grip plan passed 999 of 1,000 layouts, matching the success count of always using Firm while cutting mean planned motion time from 11.20 to 8.97 seconds.

## Predicting failure

We ran all three plans on each fresh layout, including the plans the rule would have held back. Of those 3,000 simulated placements, 203 failed (6.77%). A hold predicts failure.

| Rule | True holds | False holds | Missed failures | Correct passes | Accuracy | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Allow all (majority) | 0 | 0 | 203 | 2,797 | 93.23% | 0% | — |
| Hold all | 203 | 2,797 | 0 | 0 | 6.77% | 100% | 6.77% |
| Estimated support force | 202 | 0 | 1 | 2,797 | 99.97% | 99.51% | 100% |

The screen held 6.73% of all candidate plans. Among the remaining 2,798, one failed. The 95% bootstrap interval for pooled recall was 98.44–100%. There were no observed false holds, so resampling cannot estimate how often new false holds might occur.

## Choosing one plan per layout

The routing rule checks Standard, Firm and Precision in that order and uses the first unflagged plan. It chooses before execution. It does not attempt a second grasp after observing a failure.

| Rule | Placements completed | Mean planned time |
|---|---:|---:|
| Standard only | 798/1,000 | 8.40 s |
| Firm only | 999/1,000 | 11.20 s |
| Precision only | 1,000/1,000 | 14.30 s |
| First unflagged plan | 999/1,000 | 8.97 s |

Routing retained 798 Standard picks and assigned the other 202 to Firm. It recovered 201 failures without losing a Standard success. Times are simulated trajectory durations. Simply declining all 202 flagged Standard picks would leave 798 successful attempts and **202 unserved layouts**.

**The miss.** In layout `1400121`, a 421.2 g cylinder with friction 0.1035 required an estimated 19.96 N per pad. The screen held Standard and allowed Firm, whose cutoff was 20.27 N. Firm left the object 354 mm from the bin center in the horizontal plane. Precision placed it within 0.71 mm of the center on the same layout. The rule never chose Precision in this test.

[Decisions before simulation](results/predictions.csv) · [All outcomes, including failures](results/outcomes.csv) · [Counts, intervals and every error](results/summary.json)

## How the screen works

Two opposing pads supporting a stationary object require an estimated normal load per pad of

$$
L = \frac{9.81m}{2\mu}.
$$

The only inputs are the selected plan, the simulated mass $m$ in kilograms and the simulated friction coefficient $\mu$. A plan is held if $L$ reaches its fitted cutoff. The rule ignores acceleration, geometry and contact compliance. It receives no seed, future contact, motion, final pose or rollout score.

Each [stress layout](../../trials.py) supplies one paired trial of Standard, Firm and Precision. The generator varies objects, destinations, directions, distractors and positions. Mass spans 180–450 g and friction spans 0.10–0.65. A positive label means a failed placement under the [seven simulator checks](../../docs/control-and-memory.md#physics-and-control). These include grasp, lift, release and settling.

| Stage | Layout seeds | Use |
|---|---|---|
| Training | 100001–101000 and 200001–201000 | Fit cutoffs on [stress A](../results/precision/stress.csv) and [stress B](../results/precision/stress2.csv) |
| Validation | 300001–301000 | Choose one miss cost on the [third block](../results/precision/fresh.csv) |
| Test | 1400001–1401000 | Freeze all 3,000 decisions, then run every alternative in MuJoCo |

Only stress trials enter training. We excluded the separate nominal trials that reuse the first stress block’s seeds. The training sweep considers each observed load as a cutoff, plus the option of allowing everything. It minimizes false holds plus a fixed cost per missed failure, breaking ties toward fewer holds. The four costs 1, 2, 5 and 10 gave identical validation F2 scores of 0.99043 across the three plans. The first cost won the tie. [The fitted model](results/model.json) holds Standard from 7.164 N and Firm from 20.270 N, rounded here for display. Precision had no training failures and always passes this screen. No threshold was refit after validation.

## What the numbers cover

Training contained 436 Standard failures, three Firm failures and zero Precision failures. The selected rule has little evidence for the two stronger grips. Exact simulator mass and friction are privileged inputs. The results apply to this simulator and stress distribution. They do not establish reliable operation with estimated properties, deformable objects or hardware.

The intervals resample all three plans together for each of 1,000 layouts with 5,000 paired bootstrap draws. They describe sampling variation conditional on this fitted model. They exclude changes to training data or physics. Undefined rates are recorded as null.

## Reproduce

Run from the repository root in a Python 3.12 environment. The first check refits the screen, verifies every saved decision, recomputes the report and replays two layouts, including the missed Firm failure. The full study requires a new output directory.

```sh
python -m pip install -r rl/requirements.txt
python -m unittest control_lab.risk.test_risk -v
python -m control_lab.risk.study --workers 4 --out rerun/risk
python -m control_lab.risk.report --results rerun/risk > rerun/risk/summary.json
```
