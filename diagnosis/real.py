"""Two pinned LeRobot datasets. Report predictions on disjoint episode tails."""

import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

from .calibration import fit_delay, predict
from .recordings import load
from .tracking import tracking

SETS = {
    "pick": (
        "lerobot/svla_so101_pickplace",
        "f641879e22172be7e8161d5e6c1503c2d2feb657",
        [49],
    ),
    "cube": (
        "mohsinarf/so101_pick_blue_cube_into_tray",
        "1ba30676bf22502233f2ab6be8a6730de8e3ae24",
        [0, 5, 7, 11, 15, 39],
    ),
}


def episodes(folder, name, *, only=None):
    repo, rev, ends = SETS[name]
    hashes = dict(
        line.split()[::-1]
        for line in Path(__file__).with_name("parquet.sha256").read_text().splitlines()
    )
    start = 0
    for part, last in enumerate(ends):
        if only is not None and not start <= only <= last:
            start = last + 1
            continue
        filename = (name if len(ends) == 1 else name + str(part)) + ".parquet"
        p = folder / filename
        if not p.exists():
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/data/chunk-000/file-{part:03d}.parquet"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != hashes[filename]:
                raise ValueError(filename)
            p.write_bytes(data)
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[filename]:
            raise ValueError(filename)
        for episode in range(start, last + 1):
            if only is not None and episode != only:
                continue
            t, x, y, _ = load(p, episode=episode)
            yield episode, t - t[0], x, y
        start = last + 1


def compare(folder, name):
    from alibi_robotics.engine import Trace
    from alibi_robotics.engine import tracking as alibi

    train = []
    seen = set()
    for i, t, x, y in episodes(folder, name):
        digest = hashlib.sha256(x.tobytes()).digest()
        if digest in seen:
            raise ValueError("Repeated command sequence")
        seen.add(digest)
        if i < 10:
            train.append((x, y))
            continue
        pred = predict(train, x)
        delay = fit_delay(train)
        base = x[np.maximum(0, np.arange(len(x)) - delay)]
        offset = np.mean(
            [np.mean(b[8:] - a[8 - delay : len(a) - delay], axis=0) for a, b in train],
            axis=0,
        )
        k, grid = tracking(t, x, y, 2.0)
        a, arrays = alibi(Trace(t, x, y, name), [2.0] * 6)
        cut = a["split"]
        if (a["index"], cut) != (k["start"], k["split"]) or cut is None:
            raise ValueError((name, i, "no matched split"))

        def rms(z, cut=cut, y=y):
            return float(np.sqrt(np.mean((z[cut:] - y[cut:]) ** 2)))

        best = k["branches"][0]["name"]
        assert np.isclose(rms(arrays["best"]), 2 * a["branches"][0]["test"])
        yield {
            "dataset": name,
            "episode": i,
            "samples": len(t),
            "onset": a["index"],
            "split": cut,
            "tail": len(t) - cut,
            "kinetic_status": k["status"],
            "alibi_status": a["status"],
            "kinetic_fit_choice": best,
            "alibi_fit_choice": a["branches"][0]["family"]
            + " "
            + a["branches"][0]["label"],
            "alibi": rms(arrays["best"]),
            "kinetic_default": rms(grid[best]),
            "calibration_delay": delay,
            "delay_offset": rms(base + offset),
            "kinetic_calibrated": rms(pred),
        }


if __name__ == "__main__":
    from importlib.metadata import version

    if version("alibi-robotics") != "0.3.1":
        raise RuntimeError("Use alibi-robotics 0.3.1")
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in SETS:
        batch = list(compare(folder, name))
        for key in ("alibi", "kinetic_default", "delay_offset", "kinetic_calibrated"):
            v = np.array([r[key] for r in batch])
            ref = np.array([r["alibi"] for r in batch])
            print(
                name,
                key,
                len(v),
                np.median(v),
                np.mean(v),
                sum(v < ref - 1e-7),
                sum(np.isclose(v, ref, atol=1e-7, rtol=0)),
                flush=True,
            )
        rows.extend(batch)
    with Path(sys.argv[2]).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
