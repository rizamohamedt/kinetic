"""Tracking screens for paired signals, separate from the intervention gate."""

import numpy as np

from .core import alternatives, check, diagnose


def response(t, x, tau):
    out = x.copy()
    for i, k in enumerate(np.exp(-np.diff(t) / tau)):
        out[i + 1] = x[i] + (out[i] - x[i]) * k
    return out


def refine(t, x, y, s, start, cut, tau):
    """Search only within the best lag bin using the fit prefix."""
    dt = float(np.median(np.diff(t)))
    lo, hi = max(0.25 * dt, tau - 0.5 * dt), tau + 0.5 * dt

    def loss(k):
        delta = response(t[:cut], x[:cut], k)[start:] - y[start:cut]
        return np.mean((delta / s) ** 2)

    for _ in range(18):
        step = (hi - lo) / 3
        if loss(lo + step) < loss(hi - step):
            hi -= step
        else:
            lo += step
    return (hi + lo) / 2


def persistence(err):
    """Pooled lag-one residual product, normalized by energy. Zero is white-noise-like."""
    return float(
        2
        * np.sum(err[1:] * err[:-1])
        / max(1e-20, np.sum(err[1:] ** 2) + np.sum(err[:-1] ** 2))
    )


def tracking(t, x, y, s):
    t, x, y, s = check(t, x, y, s)
    grid = dict(alternatives(t, x, s))
    report = diagnose(t, x, y, s, grid)
    report.update(preferred=None, lag_seconds=None, screened=None)
    rows = report["branches"]
    if not rows:
        return report, grid
    best = rows[0]
    if best["name"].startswith("lag "):
        tau = refine(
            t, x, y, s, report["start"], report["split"], float(best["name"][4:-1])
        )
        report["lag_seconds"] = tau
    # Extra diagnostic for signals with approximately independent measurement noise.
    # Only the fit leader may be refined. No replacement winner on the tail.
    start, cut = report["start"], report["split"]
    if min(cut - start, len(t) - cut) >= 30:
        survivors = []
        for row in rows:
            if not row["passed"]:
                continue
            arr = grid[row["name"]]
            if row is best and report["lag_seconds"] is not None:
                arr = response(t, x, report["lag_seconds"])
            err = (arr - y) / s
            windows = (err[start:cut], err[cut:])
            row["persistence"] = [persistence(v) for v in windows]
            if all(
                abs(c) < 0.5 and np.mean(v**2) <= report["gate"] ** 2
                for c, v in zip(row["persistence"], windows, strict=True)
            ):
                survivors.append(row["name"])
        if survivors == [best["name"]]:
            report["screened"] = best["name"]
    # Only descriptive. Leave every original passing hypothesis and winner intact.
    if (
        report["status"] == "ambiguous"
        and best["passed"]
        and all(
            2 * best[k] + 1e-10 < min(r[k] for r in rows[1:]) for k in ("fit", "tail")
        )
    ):
        report["preferred"] = best["name"]
    return report, grid
