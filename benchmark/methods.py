"""Predictors share one interface. z is optional frozen first-image depth."""

import advanced, forecast, rapid, handheld, fastsyn, real_plus

BASE = [
    "frozen",
    "thumbnail",
    "rapid",
    "geometry",
    "calibrated",
    "rapid_calibrated",
    "sprint_v1",
    "sprint",
    "five_plane",
]
METHODS = BASE + ["depth", "foreground_depth"]


def sprint(start, cam, K, workers=1):
    return (fastsyn if forecast.is_sim(cam) else handheld).predict(
        start, cam, K, workers=workers
    )


def predictions(start, cam, K, z=None):
    base = forecast.predictions(start, cam, K, z)
    calibrated = advanced.predict(start, cam, K)
    light = advanced.fast(start, cam, K)
    fast = sprint(start, cam, K)
    if forecast.is_sim(cam):
        previous = fast
        refined = iter(fast)
    else:
        previous = handheld.predict(start, cam, K, refined=False)
        refined = real_plus.predict(start, cam, K)
    if z is not None:
        extra = advanced.predict(start, cam, K, z)
    for j, (control, detail) in enumerate(zip(base, calibrated, strict=True)):
        row = (*control[:4], detail, light[j], previous[j], fast[j], next(refined))
        if z is not None:
            row += (control[4], next(extra))
        yield row
