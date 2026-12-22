# Kinetic RL

[**Compare the rover runs**](https://rizamohamed.com/kinetic/#rl) · [**Download the CPU bundle**](https://huggingface.co/rizamohamed/kinetic-rl/resolve/main/kinetic-rl.zip?download=true) · [Hugging Face](https://huggingface.co/rizamohamed/kinetic-rl) · [GitHub](https://github.com/rizamohamedt/kinetic/tree/main/rl)

Two small feedback policies learn from MuJoCo episode rewards. One steers a differential-drive rover. The other adjusts a Panda gripper as an object starts to slip. Both run at 20 Hz on a CPU.

## Run a policy

Unzip the bundle or clone Kinetic. In the project root, use Python 3.12 and a fresh virtual environment.

```sh
python -m pip install -r rl/requirements.txt
python -m rl.run --task hairpin --seed 820000
python -m rl.run --task mug_to_bowl --trace mug.npz
python -m unittest robots_lab.rover_rl.test_rover control_lab.grip_rl.test_grip
```

Each command runs the physics from the specified starting state. Omit the seed to use the first benchmark layout. A trace saves the actual trajectory and commands to a new file. For example, inspect the two pad forces over the transfer with `numpy.load("mug.npz")["force"]`.

| Policy | Training task with new layouts | Held-out conditions |
|---|---|---|
| Rover | `standard` | `hairpin`, `cross_lane`, `backwards` |
| Gripper | `new_layout` | `mug_to_bowl`, `raised_delivery`, `reverse_low_friction` |

## Results on new tasks

Each policy faced 100 layouts per held-out condition. All controllers for a given task used identical scenes. Checkpoint selection used only validation returns on the training task. The new layouts of that same task are reported separately.

**Rover.** All three training runs passed 300/300 routes. The original controller passed 215/300. Its 85 failures were all on hairpins. In follow-up tests, tuning the script on validation routes brought it to 300/300 and imposing the original speed and turn limits on the learned controller reduced it to 277/300. Against the tuned script, the selected policy parked 0.207 seconds sooner on average, with higher mean peak speed and 0.52 cm less mean minimum clearance.

**Gripper.** The selected run passed 300/300 transfers, tying Firm, Precision and a load-aware analytic rule. The other two trained policies passed 264 and 265. The selected policy averaged 7.69 N per pad during transport, compared with 9.64 N for the analytic rule and 20.36 N for Firm. All three used the same 11.2 s arm plan. The faster 8.4 s Standard controller passed 169/300.

| Experiment | Protocol and retraining | Selected weights | Per-episode data |
|---|---|---|---|
| Rover | [Augmented random search](https://github.com/rizamohamedt/kinetic/tree/main/robots_lab/rover_rl) | [8 coefficients](https://github.com/rizamohamedt/kinetic/blob/main/robots_lab/rover_rl/results/run99/checkpoint.json) | [Main](https://github.com/rizamohamedt/kinetic/blob/main/robots_lab/rover_rl/results/episodes.csv) · [Speed controls](https://github.com/rizamohamedt/kinetic/blob/main/robots_lab/rover_rl/results/sensitivity.csv) |
| Gripper | [Paired policy search](https://github.com/rizamohamedt/kinetic/tree/main/control_lab/grip_rl) | [4 coefficients](https://github.com/rizamohamedt/kinetic/blob/main/control_lab/grip_rl/results/policy.json) | [Main and ablations](https://github.com/rizamohamedt/kinetic/blob/main/control_lab/grip_rl/results/benchmark.csv) |

## Scope

Both policies use privileged simulator state. The rover receives waypoint errors and velocities, with scripted sequencing and braking. The gripper uses a noisy load estimate, object width and measured slip. A scripted planner moves the arm. These tests cover changes within two task families. They do not establish visual navigation, general manipulation, real-world performance or safety on hardware.

The standalone archive contains the headless simulator subset, collision meshes, training logs, frozen parameters, evaluation scripts and test records. It excludes the graphics and Studio dependencies. Kinetic code is MIT licensed. The Panda model and meshes carry the [upstream Apache 2.0 license](https://github.com/rizamohamedt/kinetic/blob/main/studio_engine/panda/LICENSE). See the [model notices](https://github.com/rizamohamedt/kinetic/blob/main/studio_engine/NOTICES.md).
