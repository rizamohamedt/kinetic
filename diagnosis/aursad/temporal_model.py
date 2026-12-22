"""Normal-cycle forecasts and event-aligned error features for 100 Hz UR3e windows."""

import numpy as np

LAGS = (0, 1, 3, 6, 9, 13, 17, 26, 35)
AHEAD = (1, 5, 17)
T = np.arange(40, 850)
SENSORS = [1, 4, 7, 13]


def history(u, t):
    current = u[:, t]
    return np.concatenate(
        [
            np.ones((*current.shape[:2], 1)),
            current**2,
            current * current[:, :, [1]],
            *[u[:, t - d] for d in LAGS],
        ],
        axis=2,
    )


def learn(x):
    mu = x.mean((0, 1))
    scale = np.maximum(x.std((0, 1)), 1e-6)
    gram = rhs = 0
    for i in range(0, len(x), 32):
        u = np.clip((x[i : i + 32] - mu) / scale, -8, 8)
        t = T[::4]
        h = history(u, t)
        y = np.concatenate([u[:, t + d][:, :, SENSORS] for d in AHEAD], axis=2)
        a = h.reshape(-1, h.shape[2])
        gram = gram + a.T @ a
        rhs = rhs + a.T @ y.reshape(len(a), -1)
    return mu, scale, np.linalg.solve(gram + 10 * np.eye(len(gram)), rhs)


def features(x, params):
    mu, scale, w = params
    u = np.clip((x - mu) / scale, -8, 8)
    pred = history(u, T) @ w
    actual = np.concatenate([u[:, T + d][:, :, SENSORS] for d in AHEAD], axis=2)
    err = actual - pred
    force = x[:, :, 4]
    torque = x[:, :, 1]
    active = np.array([np.convolve(f, np.ones(7) / 7, mode="same") > 12 for f in force])
    on = active.argmax(1)
    off = 999 - active[:, ::-1].argmax(1)
    peak = torque.argmax(1)
    hard = (torque > 0.28).argmax(1)
    parts = []
    for anchor, a, b in [
        (on, -20, 55),
        (on, 55, 340),
        (hard, -75, 10),
        (peak, -20, 30),
        (off, -40, 25),
    ]:
        idx = np.clip(anchor[:, None] + np.arange(a, b) - T[0], 0, len(T) - 1)
        r = err[np.arange(len(x))[:, None], idx]
        parts.extend([r.mean(1), r.std(1), np.max(abs(r), 1)])
    return np.column_stack(parts)


def residuals(x, params):
    return np.vstack([features(x[i : i + 32], params) for i in range(0, len(x), 32)])
