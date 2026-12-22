# Reproduce the experiments

[Project](../README.md) · [Rover and gripper](#rover-and-gripper) · [Studio](#studio-and-verification) · [Camera benchmarks](#camera-datasets-and-archived-results) · [Source map](#source-map)

Run the commands from the repository root. Start with [the lightweight setup](../README.md#first-run) for policy evaluation. The desktop experiments have a separate environment.

## Rover and gripper

The following commands use the included checkpoints. They rerun the paired simulations, including training-task controls, without downloading any footage. Choose fresh output directories.

```sh
python -m unittest robots_lab.rover_rl.test_rover control_lab.grip_rl.test_grip
python -m robots_lab.rover_rl.benchmark --out rerun/rover
python -m robots_lab.rover_rl.sensitivity --out rerun/rover
python -m control_lab.grip_rl.benchmark --out rerun/gripper --workers 4
```

Compare the new CSVs with the [rover records](../robots_lab/rover_rl/results) and [gripper records](../control_lab/grip_rl/results). For training seeds, policy selection and retraining commands, see the [rover protocol](../robots_lab/rover_rl/README.md#reproduce) and [gripper protocol](../control_lab/grip_rl/README.md#reproduce).

## Studio and verification

```sh
make setup          # Python environment and CPU kernels
make quick          # one headless Panda task
make test           # physics, API, input isolation and pilot regressions
make verify         # reduce recorded evidence without downloading footage
make models         # build and exercise all five standalone packages
make stress         # 12,000 MuJoCo rollouts into rerun/precision
make web            # optional frontend rebuild with Node and npm
```

## Camera datasets and archived results

For the current Parallax v2 real-video test, use the [v2 instructions](../benchmark/parallax_v2/README.md#reproduce). The commands below rerun Sprint and the original Parallax benchmark.

A complete image rerun needs approximately 50 GB for the public media plus working space. Keep the raw files outside Git. Use `curl` and the pinned [dataset revision](https://huggingface.co/datasets/tonyc54/MemoBench/tree/fcdb9d2138c4152c76a84b9a57b4106b47f89e7b).

```sh
source .runtime/bin/activate
cd benchmark
python download.py --part all --workers 6
python evaluate.py --save-inputs --workers 3 --out output
python speed.py --inputs output/inputs --out output/speed.json
python display.py --workers 3 --out output
python research/score.py --raw raw --out output/parallax
python research/verify_scores.py --scores output/parallax
python research/paired.py --scores output/parallax
```

The two optional pretrained-depth controls have [separate instructions](../benchmark/README.md). A compact cached rerun reproduced every Sprint pixel hash and all 29,160 frame comparisons. Two independent passes through the prepared Parallax cache produced byte-identical score files. The Parallax raw-data adapter has a mocked decoding regression test. The stored Parallax scores came from decoded inputs prepared during the original full evaluation.

## Source map

| Directory | Start here |
|---|---|
| [rl](../rl/README.md) | CPU launch commands, browser simulation and Colab notebook |
| [studio_engine](../studio_engine/README.md) | Rigid-body dynamics, cameras, contacts, acceptance checks and replay |
| [control_lab](../control_lab/README.md) | Fixed-controller studies and failure analysis |
| [memory_lab](../memory_lab/README.md) | Persistent RGB-D maps and action interventions |
| [robots_lab](../robots_lab/README.md) | Alternate mechanisms, commands and measurements |
| [benchmark](../benchmark/README.md) | Manifests, exact scores, optional controls, raw evaluation and timings |
| [benchmark/research](../benchmark/research/README.md) | Parallax experiments, all frame rows, hashes and statistical tests |
| [hub](../hub/README.md) | Standalone model recipes, signatures and verification |
| [websrc](../websrc) | Three.js studio and documentation source |
