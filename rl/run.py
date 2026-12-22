"""Run one Kinetic policy in MuJoCo. Print the task checks and optionally save the trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from control_lab.grip_rl import env as grip
from robots_lab import mobile
from robots_lab.rover_rl import benchmark
from robots_lab.rover_rl import policy as rover

ROOT = Path(__file__).resolve().parents[1]
TASKS = {**rover.TEST, **grip.TESTS}


def run(task, seed, trace=None):
    if task in rover.TEST:
        policies, label = benchmark.load(benchmark.HERE / "results")
        model, meta = rover.scene(seed, task)
        data = rover.rollout(model, meta, policies[label])
        result = mobile.evaluate(data)
        arrays = {
            key: data[key]
            for key in ("achieved", "target", "action", "speed", "phase", "clearance")
        }
    else:
        checkpoint = json.loads(
            (ROOT / "control_lab/grip_rl/results/policy.json").read_text()
        )["selected"]
        label = "grip" + str(checkpoint["seed"])
        env = grip.setup(task, seed, "rl")
        result, trajectory, arrays = grip.rollout(
            env, "rl", checkpoint["weights"], record=True
        )
        arrays.update(command=trajectory[0], target=trajectory[1], phase=trajectory[2])
    if trace is not None:
        with Path(trace).open("xb") as file:
            np.savez_compressed(file, task=task, seed=seed, policy=label, **arrays)
    return {"task": task, "seed": seed, "policy": label, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument(
        "--seed", type=int, help="Defaults to the first evaluation seed for this task."
    )
    parser.add_argument("--trace", type=Path, help="Write a new 20 Hz NPZ recording.")
    args = parser.parse_args()
    seed = TASKS[args.task] if args.seed is None else args.seed
    print(json.dumps(run(args.task, seed, args.trace), indent=2, allow_nan=False))
