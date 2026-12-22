import numpy as np


def profile(z):
    v, f, m = z[:, 1], z[:, 4], z[:, 7]
    smooth = np.convolve(f, np.ones(7) / 7, mode="same")
    on = (smooth > 12).argmax()
    peak = v.argmax()
    off = 999 - (smooth[::-1] > 12).argmax()
    end = 999 - (np.diff(v)[::-1] != 0).argmax()
    out = [
        on,
        peak,
        off,
        end,
        off - on,
        peak - on,
        off - peak,
        end - peak,
        end - on,
        end - off,
        v.max(),
        z[:, 0].max(),
        f.max(),
        v.max() - z[:, 0].max(),
    ]
    for thresh in [0.15, 0.25, 0.32, 0.4]:
        ix = np.flatnonzero(v > thresh)
        first, last = (ix[0], ix[-1]) if ix.size else (0, 0)
        out.extend([first - on, last - on, off - last, peak - first, len(ix)])
    for thresh in [5, 16, 22, 26]:
        ix = np.flatnonzero(smooth > thresh)
        a, b = (ix[0], ix[-1]) if ix.size else (0, 0)
        out.extend([peak - a, b - a, b - peak, len(ix)])
    for a, b in [
        (on - 20, on + 40),
        (on + 45, on + 335),
        (peak - 50, peak),
        (peak, peak + 36),
        (off - 50, off + 15),
    ]:
        for signal in (f, v, m):
            u = signal[np.clip(np.arange(a, b), 0, 999)]
            out.extend([u.mean(), u.std(), np.ptp(u), np.abs(np.diff(u)).mean()])
    return out


def expand(x, knots):
    return (
        np.clip(
            (x[:, :, None] - knots[:-1].T) / np.maximum(np.diff(knots, axis=0).T, 1e-6),
            0,
            1,
        )
        .astype("f")
        .reshape(len(x), -1)
    )


def infer(x, params):
    scores = []
    for i in range(2):
        knots, w, b, v, c = [
            params[f"{key}{i}"] for key in ("knots", "w", "b", "v", "c")
        ]
        features = expand(x[:, params[f"index{i}"]], knots).astype(float) - 0.5
        out = np.tanh(features @ w + b) @ v + c
        logits = out.mean(0)
        scores.append(logits[:, :3] - logits[:, 3:])
    margins = np.round(np.column_stack((scores[0][:, 0], scores[1][:, 1:])), 6)
    p = np.exp(np.column_stack((margins, np.zeros(len(x)))))
    return np.round(p / p.sum(1, keepdims=True), 10), margins
