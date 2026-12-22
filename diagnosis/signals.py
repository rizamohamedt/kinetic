"""Compare native tracking screens on synthetic two-channel position logs."""

import csv
import sys

import numpy as np

from .core import alternatives, diagnose


def cases():
    from alibi_robotics.engine import Trace, tracking

    t = np.arange(160) / 100
    for seed in range(32):
        rng = np.random.default_rng(39000 + seed)
        ref = np.sin(t[:, None] * rng.uniform(3, 10, 2) + rng.uniform(-2, 2, 2))
        noise = rng.normal(0, 0.002, ref.shape)
        lag = np.empty_like(ref)
        lag[0] = ref[0]
        for j in range(1, len(t)):
            lag[j] = ref[j - 1] + np.exp(-0.25) * (lag[j - 1] - ref[j - 1])
        for name, y in [
            ("clean", ref),
            ("delay", ref[np.maximum(0, np.arange(len(t)) - 8)]),
            ("lag", lag),
            ("bias", ref + 0.08),
            ("gain", ref * 0.85),
            ("drift", ref + t[:, None] * 0.25),
        ]:
            obs = y + noise
            r = diagnose(t, ref, obs, 0.01, dict(alternatives(t, ref, 0.01)))
            a, _ = tracking(Trace(t, ref, obs, "synthetic"), [0.01, 0.01])

            def family(status, best):
                if status == "within tolerance":
                    return "clean"
                if status != "compatible":
                    return status
                return {"Time shift": "delay", "First order": "lag"}.get(
                    best, best.split()[0]
                )

            yield [
                39000 + seed,
                name,
                family(r["status"], r["winner"]),
                family(
                    a["status"], a["branches"][0]["family"] if a["branches"] else None
                ),
                r["start"],
                a["index"],
            ]


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed", "case", "kinetic", "alibi", "onset", "alibi_onset"])
        w.writerows(cases())
