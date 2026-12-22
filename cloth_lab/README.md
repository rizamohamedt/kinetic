# Two-grip cloth folding

[Rotate and scrub the fold](https://rizamohamed.com/kinetic/#cloth) · [All 100 simulations](folds.csv) · [Solver](fold.cpp)

Two attachments lift the near corners of a 468 × 324 mm sheet. The rear corners stay clamped. How far should the grips travel before release?

| Travel as a fraction of sheet length | Passed | Median hem RMS error | Largest observed edge extension |
|---|---:|---:|---:|
| 80% | 5/50 | 60.34 mm | 43.5% |
| 98% | 50/50 | 6.46 mm | 18.3% |

Each pair shares lift height (120 or 155 mm), table friction (0.25, 0.4, 0.55, 0.7 or 0.85) and a bend compliance setting (0.00006, 0.0001, 0.0002, 0.0006 or 0.002). These are 50 deterministic combinations selected for this exercise. The longer motion deliberately brings the edge closer to its target. Neither success rate estimates performance on new fabrics.

## Physics and checks

The standalone CPU solver steps a 40 × 28 grid at 180 Hz under gravity. It uses extended position-based distance constraints for stretch, diagonal shear and a two-edge bending approximation. Each step applies 22 alternating projection sweeps, with friction at the support plane and spatially hashed sphere contacts between non-neighboring particles. The grip path follows a smoothstep in time and a sinusoidal lift. Each moving grip holds four edge particles until 2 s. The simulation continues until 3 s.

The target folds the near half onto the far half, with 11 mm between layers. The test checks all 40 points on the free hem and all 1,120 points on the sheet against that target. Both root mean square distances must be at most 45 mm, with maximum final particle speed below 50 mm/s. The replay rounds positions to millimeters at 20 Hz. Scores use unrounded coordinates.

**Scope.** Equal particle weights and normalized compliances have no fabric calibration. The sheet can stretch substantially, particularly near the grips. Vertex contacts can miss triangle intersections. The grips are prescribed attachments. There is no acquisition, slip at the fingers, force feedback, robot trajectory planning or hardware validation. These scores are specific to this local test.

## Run

Use Python 3.12 and a C++17 compiler named `c++` from the project root. Choose a fresh directory. Tests also require NumPy.

```sh
python cloth_lab/run.py rerun/folds --workers 4
python -m unittest cloth_lab.test_fold
```

Each trajectory text file contains 61 snapshots of XYZ in millimeters, row-major with the near hem first. The CSV includes every trial and diagnostic. Small differences can arise across compilers.
