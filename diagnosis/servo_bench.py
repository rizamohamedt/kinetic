"""Compare the same episodes and scoring windows with the published baseline."""

import csv
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .real import SETS, episodes
from .servo import predict


def compare(folder):
    from alibi_robotics.engine import Trace, tracking

    if version("alibi-robotics") != "0.3.1":
        raise RuntimeError("Use alibi-robotics 0.3.1")
    with Path(__file__).with_name("real.csv").open() as stream:
        prior = {(r["dataset"], int(r["episode"])): r for r in csv.DictReader(stream)}
    for name in SETS:
        calibration = []
        for i, t, x, y in episodes(folder, name):
            if i < 10:
                calibration.append((x, y))
                continue
            baseline = prior.pop((name, i))
            report, arr = tracking(Trace(t, x, y, name), [2.0] * 6)
            start = report["index"]
            cut = report["split"]
            if (
                int(baseline["onset"]),
                int(baseline["split"]),
                int(baseline["samples"]),
            ) != (start, cut, len(x)):
                raise ValueError("Scoring windows changed")
            prefix = y[:cut].copy()
            single = predict(x, prefix, start)
            combined = predict(x, prefix, start, calibration=calibration)
            truth = y[cut:]

            def error(a, target=truth):
                if a.shape != target.shape or not np.isfinite(a).all():
                    raise ValueError("Invalid prediction")
                return float(np.sqrt(np.mean((a - target) ** 2)))

            alibi = error(arr["best"][cut:])
            if not np.isclose(alibi, float(baseline["alibi"]), atol=1e-7, rtol=0):
                raise ValueError("Alibi score mismatch")
            yield {
                "dataset": name,
                "episode": i,
                "onset": start,
                "split": cut,
                "tail": len(truth),
                "alibi": alibi,
                "kinetic_prior": float(baseline["kinetic_calibrated"]),
                "single": error(single),
                "combined": error(combined),
            }
    if prior:
        raise ValueError("Missing episodes")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    data = list(compare(folder))
    with Path(sys.argv[2]).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    for name in SETS:
        group = [row for row in data if row["dataset"] == name]
        for model in ["alibi", "kinetic_prior", "single", "combined"]:
            v = np.array([row[model] for row in group])
            ref = np.array([row["alibi"] for row in group])
            print(name, model, len(group), np.median(v), v.mean(), sum(v < ref - 1e-7))
