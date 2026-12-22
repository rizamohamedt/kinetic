"""Train via antithetic augmented random search on MuJoCo rollout rewards."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import mobile
from . import policy as p


def evaluate(job):
    seed, weights = job
    model, meta = p.scene(seed)
    ret = []
    for w in weights:
        buf = p.rollout(model, meta, w)
        ret.append((p.episode_return(buf), int(mobile.evaluate(buf)["success"])))
    return ret


def train(out, workers=4, seed=97, steps=80):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.10, p.SIZE)
    initial = theta.copy()
    best = -np.inf
    size = 10
    stream = 3
    with (
        ProcessPoolExecutor(workers) as pool,
        (out / "training.csv").open("w", newline="") as f,
    ):
        log = csv.writer(f, lineterminator="\n")
        log.writerow(
            (
                "update",
                "train_episodes",
                "validation_return",
                "validation_successes",
                "validation_count",
                "selected",
            )
        )
        for step in range(steps + 1):
            if step % 5 == 0:
                scores = np.array(
                    list(
                        pool.map(
                            evaluate,
                            [(p.VALID + i, [theta.tolist()]) for i in range(24)],
                        )
                    )
                )[:, 0]
                avg = float(scores[:, 0].mean())
                log.writerow(
                    [
                        step,
                        step * 2 * size * stream,
                        avg,
                        int(scores[:, 1].sum()),
                        24,
                        int(avg > best),
                    ]
                )
                f.flush()
                if avg > best:
                    best = avg
                    result = {
                        "update": step,
                        "weights": theta.tolist(),
                        "initial": initial.tolist(),
                        "seed": seed,
                        "steps": steps,
                        "training_episodes": steps * 2 * size * stream,
                        "validation_return": avg,
                    }
                    (out / "checkpoint.json").write_text(
                        json.dumps(result, indent=2) + "\n"
                    )
                print(
                    step,
                    round(avg, 3),
                    int(scores[:, 1].sum()),
                    np.round(theta, 3),
                    flush=True,
                )
            if step == steps:
                break
            sigma = 0.24 * (0.025 / 0.24) ** (step / steps)
            rate = 0.11 * (0.014 / 0.11) ** (step / steps)
            noise = rng.standard_normal((size, p.SIZE))
            # All directions use the same three training scenes in this update.
            jobs = [
                (
                    p.TRAIN + step * stream + i,
                    [(theta + sigma * v).tolist(), (theta - sigma * v).tolist()],
                )
                for v in noise
                for i in range(stream)
            ]
            values = (
                np.array(list(pool.map(evaluate, jobs)))
                .reshape(size, stream, 2, 2)[:, :, :, 0]
                .mean(1)
            )
            elite = np.argsort(-values.max(1))[:5]
            spread = values[elite].std()
            if spread > 1e-10:
                diff = (values[elite, 0] - values[elite, 1])[:, None]
                theta += rate * np.mean(diff * noise[elite], axis=0) / spread


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=97)
    args = parser.parse_args()
    train(args.out, args.workers, args.seed)
