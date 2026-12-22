"""SO arm tracking from a fit window and a stream of six-axis position commands."""

from __future__ import annotations

import numpy as np

# Position bandwidths in logged units for pan, lift, elbow, wrist flex and roll.
WIDTH = np.array([2.0, 8.0, 1.6, 2.0, 1.0])


def _shift(x, d):
    return x[np.maximum(0, np.arange(len(x)) - d)]


def _delay(x, y, start):
    # Ignore jaw contact and bound the influence of an individual stalled servo.
    losses = []
    for d in range(12):
        err = _shift(x[: len(y), :5], d)[start:] - y[start:, :5]
        losses.append(np.minimum(np.abs(err - np.median(err, axis=0)), 3).mean())
    return int(np.argmin(losses))


def _jaw(z, y):
    # Carry a stationary blocked opening forward until the command releases it.
    cut = len(y)
    bound = (
        y[-1]
        if np.max(z[cut - 3 : cut]) < y[-1] - 1 and np.ptp(y[-3:]) < 1.5
        else -np.inf
    )
    out = z.copy()
    out[cut - 1] = y[-1]
    for i in range(cut, len(z)):
        if z[i] > bound + 1:
            bound = -np.inf
        out[i] = out[i - 1] + np.clip(max(bound, z[i]) - out[i - 1], -4, 4)
    return out


def _branch(x, y, start, d):
    z = _shift(x, d)
    cut = len(y)
    out = z.copy()
    errors = (y[start:, :5] - z[start:cut, :5]).clip(-4, 4)
    for first in range(cut, len(z), 128):
        sl = slice(first, first + 128)
        delta = z[sl, None, :5] - z[None, start:cut, :5]
        pose = ((delta / 40) ** 2).sum(axis=2, keepdims=True)
        weights = 1 / (1 + pose + (delta / WIDTH) ** 2)
        out[sl, :5] += (weights * errors).sum(axis=1) / (1 + weights.sum(axis=1))
    out[:, 5] = _jaw(z[:, 5], y[:, 5])
    return out


def predict(commands, fit_states, start=0, *, calibration=None):
    """Return only future rows. The only observed states supplied are the fit prefix.

    Input rows before start provide command history and are excluded from fitting.
    Use five arm channels and a jaw channel in SO log units at 30 Hz.
    """
    x = np.asarray(commands, float)
    y = np.asarray(fit_states, float)
    if (
        x.ndim != 2
        or x.shape[1] != 6
        or y.ndim != 2
        or y.shape[1] != 6
        or not 0 <= start <= len(y) - 12
        or len(y) >= len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(
            "Expected finite six-axis commands and at least 12 fit rows before the tail"
        )
    d = _delay(x, y, start)
    out = sum(
        w * _branch(x, y, start, max(d + j, 0))
        for j, w in [(-1, 0.14), (0, 0.72), (1, 0.14)]
    )[len(y) :]
    if calibration is not None:
        from .calibration import predict as prior

        estimate = prior(calibration, x)[len(y) :]
        # Bound the pull of other episodes, especially when the jaws touch an object.
        limit = np.array([2.0] * 5 + [1.0])
        out += 0.85 * np.clip(estimate - out, -limit, limit)
    return out
