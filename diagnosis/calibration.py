import numpy as np


def design(x, delay):
    idx = np.arange(len(x))
    history = x[
        np.maximum(0, idx[:, None] - np.array([1, 2, 3, 4, 5, 6, 7, 9, 12, 18, 27]))
    ]
    base = x[np.maximum(0, idx - delay)]
    feats = np.concatenate([history - base[:, None], base[:, None] / 7], 1)
    return base, feats


def predict(train, x):
    x = np.asarray(x, float)
    train = [(np.asarray(a, float), np.asarray(b, float)) for a, b in train]
    if not train or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Need finite command data and calibration episodes")
    for a, b in train:
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[1] != x.shape[1]
            or len(a) < 33
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("Invalid calibration episode")
    delay = fit_delay(train)
    b, f = design(x, delay)
    X = []
    Y = []
    for v, y in train:
        z, d = design(v, delay)
        X.append(d)
        Y.append(y - z)
    d = np.concatenate(X)
    err = np.concatenate(Y)
    out = b.copy()
    for j in range(x.shape[1]):

        def vec(u, j=j):
            return np.column_stack([u[:, :, j], u[:, -1, :] * 0.25])

        p, q = vec(f), vec(d)
        for start in range(0, len(p), 128):
            batch = p[start : start + 128]
            dist = (
                (batch * batch).sum(1)[:, None]
                + (q * q).sum(1)[None, :]
                - 2 * batch @ q.T
            ).clip(0)
            ids = dist.argpartition(32, axis=1)[:, :32]
            weights = 1 / (np.take_along_axis(dist, ids, 1) + 0.25)
            out[start : start + 128, j] += (weights * err[ids, j]).sum(1) / weights.sum(
                1
            )
    return out


def fit_delay(train):
    """Estimate a common integer alignment from the calibration recordings."""
    scores = []
    for x, y in train:
        scores.append([np.mean((x[8 - d : len(x) - d] - y[8:]) ** 2) for d in range(9)])
    return int(np.mean(scores, 0).argmin())
