# Kinetic RL

[**Drive the rover**](https://rizamohamed-kinetic.static.hf.space/rl/index.html) · [**Open in Colab**](https://colab.research.google.com/github/rizamohamedt/kinetic/blob/main/rl/try_kinetic.ipynb) · [Benchmarks](https://rizamohamed.com/kinetic/#rl) · [GitHub](https://github.com/rizamohamedt/kinetic)

Can a rover turn back, clear a column and park in six seconds? On this hairpin, a policy with eight learned coefficients parked in **4.10 s**. The original script missed the deadline. A tuned script parked in 4.40 s.

[![First held-out hairpin, seed 820000, with the original script and the learned policy in MuJoCo](https://huggingface.co/rizamohamed/kinetic-rl/resolve/main/hairpin.gif)](https://rizamohamed-kinetic.static.hf.space/rl/index.html)

[Move the dock or change the starting angle](https://rizamohamed-kinetic.static.hf.space/rl/index.html) and run all three controllers in your browser. The second policy controls a Panda gripper. It adjusts the jaws when an object slips. Both policies run on a CPU at 20 Hz.

## Run the same route locally

Start in a fresh Python 3.12 environment. The Hugging Face CLI downloads the source, trained coefficients, collision meshes and trial records.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-rl --exclude "*.zip" --exclude "*.gif" --exclude "*.ipynb" --local-dir kinetic-rl
cd kinetic-rl
python -m pip install -r rl/requirements.txt
python -m rl.run --task hairpin --seed 820000
```

Look for `"success": true` and a final position about 0.22 cm from the dock center. To try the gripper, run the commands below in the same directory.

```sh
python -m rl.run --task mug_to_bowl --trace mug.npz
python -m unittest robots_lab.rover_rl.test_rover control_lab.grip_rl.test_grip
```

The Hub package uses the two parameter vectors in [config.json](https://huggingface.co/rizamohamed/kinetic-rl/blob/main/config.json). The GitHub checkout reads the validation-selected checkpoints when that file is absent. Already using the [offline 1.0 ZIP](https://huggingface.co/rizamohamed/kinetic-rl/resolve/main/kinetic-rl.zip?download=true) or a source checkout? Start at the requirements step in the extracted root.

Each command runs the physics from the specified starting state. Omit the seed to use the first benchmark layout. A trace saves the actual trajectory and commands to a new file. For example, inspect the two pad forces over the transfer with `numpy.load("mug.npz")["force"]`.

| Policy | Training task with new layouts | Held-out conditions |
|---|---|---|
| Rover | `standard` | `hairpin`, `cross_lane`, `backwards` |
| Gripper | `new_layout` | `mug_to_bowl`, `raised_delivery`, `reverse_low_friction` |

## Results on new tasks

Each policy faced 100 layouts per held-out condition. All controllers for a given task used identical scenes. Checkpoint selection used only validation returns on the training task. The new layouts of that same task are reported separately.

All three **rover** training runs passed 300/300 routes. The original controller passed 215/300. Its 85 failures were all on hairpins. In follow-up tests, tuning the script on validation routes brought it to 300/300 and imposing the original speed and turn limits on the learned controller reduced it to 277/300. Against the tuned script, the selected policy parked 0.207 seconds sooner on average, with higher mean peak speed and 0.52 cm less mean minimum clearance.

The selected **gripper** run passed 300/300 transfers, tying Firm, Precision and a load-aware analytic rule. The other two trained policies passed 264 and 265. The selected policy averaged 7.69 N per pad during transport, compared with 9.64 N for the analytic rule and 20.36 N for Firm. All three used the same 11.2 s arm plan. The faster 8.4 s Standard controller passed 169/300.

| Experiment | Protocol and retraining | Selected weights | Per-episode data |
|---|---|---|---|
| Rover | [Augmented random search](https://github.com/rizamohamedt/kinetic/tree/main/robots_lab/rover_rl) | [8 coefficients](https://github.com/rizamohamedt/kinetic/blob/main/robots_lab/rover_rl/results/run99/checkpoint.json) | [Main](https://github.com/rizamohamedt/kinetic/blob/main/robots_lab/rover_rl/results/episodes.csv) · [Speed controls](https://github.com/rizamohamedt/kinetic/blob/main/robots_lab/rover_rl/results/sensitivity.csv) |
| Gripper | [Paired policy search](https://github.com/rizamohamedt/kinetic/tree/main/control_lab/grip_rl) | [4 coefficients](https://github.com/rizamohamedt/kinetic/blob/main/control_lab/grip_rl/results/policy.json) | [Main and ablations](https://github.com/rizamohamedt/kinetic/blob/main/control_lab/grip_rl/results/benchmark.csv) |

## Scope

Both policies use privileged simulator state. The rover receives waypoint errors and velocities, with scripted sequencing and braking. The gripper uses a noisy load estimate, object width and measured slip. A scripted planner moves the arm. These tests cover changes within two task families. They do not establish visual navigation, general manipulation, real-world performance or safety on hardware.

The standalone archive contains the headless simulator subset, collision meshes, training logs, frozen parameters, evaluation scripts and test records. It excludes the graphics and Studio dependencies. Kinetic code is MIT licensed. The Panda model and meshes carry the [upstream Apache 2.0 license](https://github.com/rizamohamedt/kinetic/blob/main/studio_engine/panda/LICENSE). See the [model notices](https://github.com/rizamohamedt/kinetic/blob/main/studio_engine/NOTICES.md).

[Download the trained policies](https://huggingface.co/rizamohamed/kinetic-rl) · [View the notebook on GitHub](https://github.com/rizamohamedt/kinetic/blob/main/rl/try_kinetic.ipynb) · [Explore all Kinetic models](https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6)
