"""Diagnose aligned signals. Predictions are generated without the measured trace."""

import numpy as np


def check(t, ref, obs, scale):
    t, ref, obs, scale = (np.asarray(v, float) for v in (t, ref, obs, scale))
    if ref.ndim == 1:
        ref = ref[:, None]
    if obs.ndim == 1:
        obs = obs[:, None]
    if (
        ref.ndim != 2
        or ref.shape != obs.shape
        or t.shape != (len(ref),)
        or len(t) < 2
        or not ref.shape[1]
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected equal channels and strictly increasing times")
    scale = np.broadcast_to(scale, (ref.shape[1],))
    if not all(np.isfinite(v).all() for v in [t, ref, obs, scale]) or np.any(
        scale <= 0
    ):
        raise ValueError("Use finite readings and positive channel scales")
    return t, ref, obs, scale


def diagnose(t, ref, obs, scale, candidates, *, threshold=4.0, sustain=3, gate=2.0):
    t, ref, obs, scale = check(t, ref, obs, scale)
    if (
        not isinstance(sustain, int)
        or sustain < 1
        or min(threshold, gate) <= 0
        or not np.isfinite([threshold, gate]).all()
    ):
        raise ValueError("Invalid detection settings")
    delta = np.abs(obs - ref) / scale
    # Number of consecutive threshold violations ending at each sample.
    indices = np.arange(len(t))
    lengths = indices - np.maximum.accumulate(
        np.where(delta.max(1) <= threshold, indices, -1)
    )
    envelope = np.maximum.accumulate(lengths)
    lo, hi = 0, len(t)
    probes = []
    while lo < hi:
        mid = (lo + hi) // 2
        seen = bool(envelope[mid] >= sustain)
        probes.append({"through": mid, "detected": seen})
        if seen:
            hi = mid
        else:
            lo = mid + 1
    end = lo
    report = {
        "status": "clean",
        "probes": probes,
        "scale": scale.tolist(),
        "samples": len(t),
        "threshold": threshold,
        "sustain": sustain,
        "gate": gate,
        "start": None,
        "seconds": None,
        "channel": None,
        "split": None,
        "winner": None,
        "branches": [],
    }
    if end == len(t):
        return report
    i = end + 1 - sustain
    report.update(start=i, seconds=float(t[i]), channel=int(delta[i].argmax()))
    if len(t) - i < 10:
        report.update(status="short")
        return report
    cut = i + int(0.6 * (len(t) - i))

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    baseline = rms(delta[i:cut])
    report.update(split=cut, baseline=baseline)
    for name, a in candidates.items():
        a = np.asarray(a, float)
        if a.ndim == 1:
            a = a[:, None]
        if a.shape != ref.shape or not np.isfinite(a).all():
            raise ValueError("Invalid candidate")
        err = (a - obs) / scale
        fit, tail = rms(err[i:cut]), rms(err[cut:])
        report["branches"].append(
            {
                "name": name,
                "fit": fit,
                "tail": tail,
                "passed": fit <= gate and tail <= gate and fit < 0.8 * baseline,
                "channel_rms": np.sqrt(np.mean((a[cut:] - obs[cut:]) ** 2, 0)).tolist(),
            }
        )
    rows = report["branches"]
    rows.sort(key=lambda x: x["fit"])
    count = sum(r["passed"] for r in rows)
    # Never promote a runner-up on tail evidence.
    if count > 1:
        report["status"] = "ambiguous"
    elif count == 1 and rows[0]["passed"]:
        report.update(status="compatible", winner=rows[0]["name"])
    else:
        report["status"] = "unresolved"
    return report


def alternatives(t, x, scale):
    t, x, _, scale = check(t, x, x, scale)
    dt = np.median(np.diff(t))
    for j in range(1, 17):
        yield (
            f"delay {j * dt:.6g}s",
            np.column_stack([np.interp(t - j * dt, t, col) for col in x.T]),
        )
        filtered = x.copy()
        for i, step in enumerate(np.diff(t)):
            filtered[i + 1] = x[i] + (filtered[i] - x[i]) * np.exp(
                -step / (dt * j * 0.5)
            )
        yield f"lag {dt * j * 0.5:.6g}s", filtered
    for k in [-12, -8, -6, 6, 8, 12]:
        yield f"bias {k} scales", x + k * scale
    for g in [0.7, 0.85, 0.95, 1.05, 1.15, 1.3]:
        yield f"gain {g}", x * g
