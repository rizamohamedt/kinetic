# Capture Panda contact at 100 Hz

The [recorder](../tools/tactile_capture.py) saves the usual headless Panda episode and an extra pair of 16 × 16 contact maps every 10 ms of simulated time. The default transfer lasts 8.4 seconds. Including time zero gives **841 tactile samples** and **169 controller frames**.

Run from the repository root with Python 3.12 and a fresh output path. The lightweight [policy requirements](../rl/requirements.txt) include all three dependencies.

```sh
python -m pip install -r rl/requirements.txt
python -m tools.tactile_capture --seed 0 --out runs/touch.h5
```

Use `--grip firm` or `--grip precision` for the other scripted grips. The normal Studio export and the published recordings keep their original sampling rates. This command runs without cameras.

## Read one contact

At 2.21 s in the standard seed 0 transfer, the left pad measured about **3.63 N**. Linear interpolation of the two surrounding 20 Hz readings would give about **1.01 N**. The new sample captures the rapid change as the fingers close.

```python
import h5py
import numpy as np

with h5py.File("runs/touch.h5") as h:
    touch = h["tactile_100hz"]
    print(touch["time"][221], touch["force"][221])
    grid = touch["tactile"][:]
    sums = grid.sum(axis=(2, 3), dtype=np.float64)
    np.testing.assert_allclose(sums, touch["force"][:], rtol=1e-5, atol=1e-7)
```

The [ordinary episode fields](studio-and-data.md#data-and-integration) remain at the Studio rate. The additional `tactile_100hz` group has its own clock.

| Field | Shape | Meaning |
|---|---|---|
| `step` | N | Integer physics step, starting at zero |
| `time` | N | MuJoCo time in seconds |
| `force` | N × 2 | Target contact normal load in newtons, left then right |
| `tactile` | N × 2 × 16 × 16 | Normal load in newtons per cell per pad |

## Timing and limits

The [Studio engine](../studio_engine/engine.py) first runs the unmodified grip. The recorder then replays the exact control targets from the initial state in MuJoCo. At 600 Hz it samples every sixth physics step. Between controller frames it evaluates contacts on a copy of the current simulator state so the extra solves cannot change subsequent motion. Only the original command targets undergo interpolation.

The recorder checks position and velocity against every controller frame, compares both maps and pad forces at shared timestamps, and checks every grid sum before saving. The output location must support hard links. The recorder leaves existing files untouched.

Changing `--fps` changes the Studio command schedule. A 30 Hz controller still yields a 100 Hz contact stream, with a shared timestamp every 100 ms. If a rollout ends between tactile samples, the last sample precedes the endpoint. Rates such as 17 Hz produce a 595 Hz physics clock and are rejected because the sample spacing would be uneven.

These grids distribute simulated contact loads spatially. They omit shear, physical sensor noise and elastomer deformation. Brief force peaks between 10 ms samples can be missed. The sample rate describes the simulation clock, independent of wall time.

Run the [regression tests](../tests/test_tactile_capture.py) with `python -m unittest discover -s tests -p test_tactile_capture.py -v`.
