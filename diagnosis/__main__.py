"""Local diagnosis CLI."""

import argparse
import json
from pathlib import Path

import numpy as np

from .core import check
from .recordings import load, marker, paired_video
from .tracking import tracking


def demo(seed, fault, verify_seed):
    from .panda import GRID, NAMES, SCALE, Panda

    if seed == verify_seed:
        raise ValueError("Choose another verification layout")
    sim = Panda(seed)
    raw, ok = sim.run(GRID[fault])
    obs = raw + np.random.default_rng(seed).normal(size=raw.shape) * SCALE * 0.2
    grid = sim.grid()
    report = sim.inspect(obs, grid)
    report.update(seed=seed, original=ok, nominal=sim.ok)
    if report["winner"]:
        fix = GRID[report["winner"]]
        corrected, success = sim.run(GRID[fault], fix)
        grid["Compensated"] = corrected
        other = Panda(verify_seed)
        _, before = other.run(GRID[fault])
        _, after = other.run(GRID[fault], fix)
        report.update(
            repaired=success,
            verify_seed=verify_seed,
            verify_before=before,
            verify_after=after,
            verify_nominal=other.ok,
        )
    return sim.t, sim.ref, obs, NAMES, grid, report


def export(out, t, ref, obs, names, grid, report, stamps=None):
    report["channels"] = names
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if stamps and report["start"] is not None:
        marker(out / "marker.mcap", stamps[report["start"]], report)
    # Keep all candidates but bound the size of the preview for long recordings.
    preview = np.unique(
        np.r_[
            np.linspace(0, len(t) - 1, min(1000, len(t)), dtype=int),
            report["start"] or 0,
            report["split"] or 0,
        ]
    )

    def series(a):
        return np.asarray(a)[preview].T.tolist()

    data = {
        "report": report,
        "splitTime": float(t[report["split"]]) if report["split"] is not None else None,
        "t": t[preview].tolist(),
        "names": names,
        "ref": series(ref),
        "obs": series(obs),
        "grid": {k: series(a) for k, a in grid.items()},
    }
    for label in report.get("tail_rmse", {}):
        n = int((preview < report["split"]).sum())
        for channel in data["grid"][label]:
            channel[:n] = [None] * n
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("player.html").read_text()
    (out / "index.html").write_text(template.replace("__TRACE__", payload))
    print(
        out / "index.html",
        report["status"],
        report["winner"] or report.get("preferred"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="demo or paired log")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=750001)
    p.add_argument("--verify-seed", type=int, default=760001)
    p.add_argument("--fault", default="J2 600 ms")
    p.add_argument("--topic")
    p.add_argument("--episode", type=int)
    p.add_argument("--reference", default="action")
    p.add_argument("--observed", default="observation.state")
    p.add_argument("--scale", nargs="+", type=float)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--single", choices=["pick", "cube"])
    mode.add_argument("--calibrate", choices=["pick", "cube"])
    p.add_argument("--cache", type=Path, default=Path(".derived/robotlogs"))
    mode.add_argument("--model", type=Path)
    mode.add_argument("--video", type=Path)
    a = p.parse_args()
    if a.calibrate or a.single:
        from .calibration import predict as prior
        from .real import episodes
        from .servo import predict

        dataset = a.single or a.calibrate
        if a.episode is None or a.episode < 10 or a.source != "benchmark":
            p.error(
                "Use benchmark --single or --calibrate pick|cube with --episode >= 10"
            )
        a.cache.mkdir(parents=True, exist_ok=True)
        train = []
        for i, t, x, y in episodes(
            a.cache, dataset, only=a.episode if a.single else None
        ):
            if i < 10:
                train.append((x, y))
            if i != a.episode:
                continue
            r, grid = tracking(t, x, y, 2.0)
            cut = r["split"]
            if cut is None:
                p.error("No scoring window")
            predictions = {"Single episode": predict(x, y[:cut], r["start"])}
            if a.calibrate:
                grid["Calibrated"] = prior(train, x)
                predictions["Combined"] = predict(
                    x, y[:cut], r["start"], calibration=train
                )
            r.update(dataset=dataset, episode=i, tail_rmse={})
            for label, values in predictions.items():
                r["tail_rmse"][label] = float(np.sqrt(np.mean((values - y[cut:]) ** 2)))
                # Show the forecast only over the scored interval.
                grid[label] = np.vstack([np.zeros_like(y[:cut]), values])
            export(a.out, t, x, y, [f"Axis {j}" for j in range(x.shape[1])], grid, r)
            return
        p.error("Unknown episode")
    if a.source == "demo":
        export(a.out, *demo(a.seed, a.fault, a.verify_seed))
        return
    if not a.scale:
        p.error("Supply positive --scale in measurement units")
    t, x, y, stamps = (
        paired_video(Path(a.source), a.video)
        if a.video
        else load(Path(a.source), a.reference, a.observed, a.topic, a.episode)
    )
    if a.model:
        from .custom import analyze

        x, grid, r = analyze(a.model, t, x, y, a.scale)
        t, x, y, _ = check(t, x, y, a.scale)
    else:
        t, x, y, _ = check(t, x, y, a.scale)
        r, grid = tracking(t, x, y, a.scale)
    names = [f"Axis {i}" for i in range(x.shape[1])]
    if Path(a.source).suffix.lower() in {".h5", ".hdf5"} and not a.model:
        from .panda import NAMES

        names = NAMES[:9]
    export(a.out, t, x, y, names, grid, r, stamps)


if __name__ == "__main__":
    main()
