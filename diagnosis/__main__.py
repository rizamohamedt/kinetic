"""Local diagnosis CLI."""

import argparse
import json
from pathlib import Path

import numpy as np

from .core import alternatives, check, diagnose
from .recordings import load, marker, paired_video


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
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("player.html").read_text()
    (out / "index.html").write_text(template.replace("__TRACE__", payload))
    print(out / "index.html", report["status"], report["winner"])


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
    mode.add_argument("--model", type=Path)
    mode.add_argument("--video", type=Path)
    a = p.parse_args()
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
        grid = dict(alternatives(t, x, a.scale))
        r = diagnose(t, x, y, a.scale, grid)
    names = [f"Axis {i}" for i in range(x.shape[1])]
    if Path(a.source).suffix.lower() in {".h5", ".hdf5"} and not a.model:
        from .panda import NAMES

        names = NAMES[:9]
    export(a.out, t, x, y, names, grid, r, stamps)


if __name__ == "__main__":
    main()
