"""Calibrated first-view variants. No access to future RGB or ground-truth depth."""

import numpy as np
import calibrate, orbit, forecast, rapid


def fast(start, cam, K):
    if not forecast.is_sim(cam):
        cam = calibrate.corrected_path(cam)
        cam = np.linalg.inv(cam[0]) @ cam
    return rapid.predict(start, cam, K)


def predict(start, cam, K, z=None):
    if forecast.is_sim(cam):
        return orbit.predict(start, cam, K, z)
    return calibrate.predict(start, cam, K)
