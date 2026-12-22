# Kinetic guides

[Project](../README.md) · [Interactive player](https://rizamohamed.com/kinetic/) · [Browser Studio](https://huggingface.co/spaces/rizamohamed/kinetic) · [Model collection](https://huggingface.co/collections/rizamohamed/kinetic)

## Run an experiment

| I want to… | Start here | Inspect the result |
|---|---|---|
| Change the rover’s route | [Browser simulation](https://rizamohamed-kinetic.static.hf.space/rl/index.html) | [Parking times, speed and clearance](../robots_lab/rover_rl/README.md) |
| Measure how hard the Panda grips | [Run the policies](../rl/README.md) | [Force and slip controls](../control_lab/grip_rl/README.md) |
| Compare a lift with a failed grasp | [Replay the paired episodes](studio-and-data.md#one-motion-two-outcomes) | [Seven acceptance checks](control-and-memory.md#physics-and-control) |
| Record a dataset | [Desktop setup](../STUDIO.md) | [HDF5 and LeRobot fields](studio-and-data.md#data-and-integration) |
| Predict a camera move | [Choose a predictor](camera-benchmarks.md#models) | [Camera benchmark results](camera-benchmarks.md#benchmarks) |
| Test what happens when an object moves out of view | [Scene memory](control-and-memory.md#memory-under-intervention) | [Contact feedback trials](../memory_lab/README.md) |

## What runs where

| Tool | Runs on | Limits |
|---|---|---|
| [3D replay and visual tour](https://rizamohamed.com/kinetic/) | Desktop or phone browser | Recorded poses with orbit controls and a draggable mesh comparison. WebGL 2 enables the 3D view. |
| [Live rover](https://rizamohamed-kinetic.static.hf.space/rl/index.html) | Browser with WebAssembly | Recomputes simulated control under changed conditions. The policy gets waypoint errors directly. |
| [Policy checks](../Makefile) | Python 3.12 on a CPU | Run `make check-policies` with uv. Tests cover simulated rollouts and recorded results. |
| [Grip screening](../control_lab/risk/README.md) | CPU | Uses the known mass and friction of a rigid object. |
| [Imitation learning](../robots_lab/rover_il/README.md) | CPU | Rebuilds the demonstrations and learner for a single route family. |
| [100 Hz touch recorder](tactile.md) | CPU with a local filesystem supporting hard links | Extra headless MuJoCo integration. The normal Studio recording keeps its original sample rate. |

## Reference

- [Python and HTTP API](api.md) covers local commands, examples and input contracts. [OpenAPI schema](../web/openapi.json)
- [Dynamics](dynamics.md) explains grip forces, contact measurements and transfer checks.
- [Camera geometry](geometry.md) derives the reprojection and scoring rules.
- [Reproduction guide](reproduce.md) lists commands, dataset requirements and the [source map](reproduce.md#source-map).
