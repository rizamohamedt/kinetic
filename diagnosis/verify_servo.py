"""Check per-episode scores from the Parquet rows without reading the fit-excluded states into the predictor."""

import csv
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .servo import predict


def verify(folder):
    with Path(__file__).with_name("servo.csv").open() as f:
        expected = {(r["dataset"], int(r["episode"])): r for r in csv.DictReader(f)}
    if len(expected) != 70:
        raise ValueError("Expected 70 scored episodes")
    for name in ["pick", "cube"]:
        train = []
        for p in sorted(folder.glob(name + "*.parquet")):
            table = pq.read_table(p)
            for i in sorted(set(table["episode_index"].to_pylist())):
                data = table.filter(pq_filter(table, i)).sort_by(
                    [("frame_index", "ascending")]
                )
                x = np.array(data["action"].to_pylist(), float)
                y = np.array(data["observation.state"].to_pylist(), float)
                if i < 10:
                    train.append((x, y))
                    continue
                r = expected.pop((name, i))
                start = int(r["onset"])
                cut = start + int(0.6 * (len(x) - start))
                if len(train) != 10 or cut != int(r["split"]):
                    raise ValueError("Split differs")
                prefix = np.zeros_like(y[:cut])
                prefix[start:] = y[start:cut]
                for key, prior in [("single", None), ("combined", train)]:
                    pred = predict(x, prefix, start, calibration=prior)
                    n = len(pred) // 2
                    early = predict(x[: cut + n], prefix, start, calibration=prior)
                    np.testing.assert_allclose(pred[:n], early, rtol=1e-9, atol=1e-9)
                    mse = np.linalg.norm(pred - y[cut:]) / np.sqrt(pred.size)
                    np.testing.assert_allclose(mse, float(r[key]), rtol=1e-9, atol=1e-9)
    if expected:
        raise ValueError("Missing files")
    print("Matched both predictors on all 70 episodes")


def pq_filter(table, i):
    import pyarrow.compute as pc

    return pc.equal(table["episode_index"], i)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
