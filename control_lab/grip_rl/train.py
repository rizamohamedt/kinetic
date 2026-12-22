"""Paired parameter-space policy search for symmetric Panda jaw control."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .env import TRAIN, VALID, rollout, setup


def episode(job):
    task, seed, policies = job
    env = setup(task, seed, "rl")
    return [
        [r["reward"], int(r["success"]), r["mean_pad_n"]]
        for r in (rollout(env, "rl", p) for p in policies)
    ]


def train(pool, seed, out, steps=32):
    rng = np.random.default_rng(seed)
    w = np.zeros(4)
    rows = []
    history = []
    best = -np.inf
    for step in range(steps + 1):
        if step % 8 == 0 or step == steps:
            vals = np.array(
                list(
                    pool.map(
                        episode, [("validation", VALID + i, [w]) for i in range(48)]
                    )
                )
            )[:, 0]
            reward, success, load = vals.mean(axis=0)
            item = {
                "seed": seed,
                "iteration": step,
                "weights": w.tolist(),
                "reward": reward,
                "success": success,
                "mean_pad_n": load,
            }
            history.append(item)
            if reward > best:
                best = reward
                checkpoint = item
            print(
                seed,
                step,
                "validation",
                round(success, 3),
                round(load, 2),
                round(reward, 3),
                w.round(3),
                flush=True,
            )
            (out / f"validation-{seed}.json").write_text(
                json.dumps(history, indent=2) + "\n"
            )
        if step == steps:
            break
        # Antithetic explorations get identical starting conditions in each pair.
        # Average six directional estimates over four fresh scenarios per update.
        std = 0.38 - 0.28 * step / max(1, steps - 1)
        dirs = rng.normal(size=(6, 4))
        jobs = []
        for j, d in enumerate(dirs):
            for k in range(4):
                env_seed = TRAIN + seed * 3000 + step * 24 + j * 4 + k
                jobs.append(("train", env_seed, [w + std * d, w - std * d]))
        metrics = np.array(list(pool.map(episode, jobs))).reshape(6, 4, 2, 3)
        for j, d in enumerate(dirs):
            for k in range(4):
                for sign, vals in zip((1, -1), metrics[j, k]):
                    rows.append(
                        [
                            step,
                            j,
                            jobs[4 * j + k][1],
                            sign,
                            *vals,
                            *(w + sign * std * d),
                        ]
                    )
        returns = metrics[:, :, :, 0].mean(axis=1)
        gradient = ((returns[:, 0] - returns[:, 1]) @ dirs) / 6
        norm = np.linalg.norm(gradient)
        if norm > 1e-10:
            w += (0.32 - 0.235 * step / max(1, steps - 1)) * gradient / norm
        with (out / f"train-{seed}.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "iteration",
                    "direction",
                    "seed",
                    "sign",
                    "reward",
                    "success",
                    "mean_pad_n",
                    "bias",
                    "load",
                    "slip",
                    "rate",
                ]
            )
            writer.writerows(rows)
    return checkpoint


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        selected = [train(pool, seed, args.out) for seed in (11, 22, 33)]
    (args.out / "policy.json").write_text(
        json.dumps(
            {
                "policy": "kinetic-grip-v1",
                "selected": max(selected, key=lambda r: r["reward"]),
                "runs": selected,
            },
            indent=2,
        )
        + "\n"
    )
