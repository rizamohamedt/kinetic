"""Public Python API. Arrays are RGB and all physical units are SI unless noted."""
from pathlib import Path
import numpy as np

from prompt import EXAMPLE, parse
from studio_engine import simulate
from studio_engine.scene import normalize

VERSION = "0.2.0"
GRIPS = ("standard", "firm", "precision")


def record(prompt=EXAMPLE, *, output=None, **settings):
    """Run a Panda task. Use a new HDF5 path for a full recording, omit it for physics."""
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    return simulate(parse(prompt, settings), output, render=output is not None)


def compare(config):
    """Run all plans on exactly one initial scene without writing any files."""
    c = normalize(config)
    return {plan: simulate(dict(c, grip=plan), None, render=False) for plan in GRIPS}


def validate_camera(cam, K):
    cam = np.asarray(cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if cam.ndim != 3 or cam.shape[1:] != (4, 4) or not 1 <= len(cam) <= 81:
        raise ValueError("c2w must have shape [T,4,4], T in 1..81")
    if K.shape != (len(cam), 3, 3):
        raise ValueError("K must have shape [T,3,3]")
    if not (np.isfinite(K).all() and np.isfinite(cam).all()):
        raise ValueError("Camera values must be finite")
    R = cam[:, :3, :3]
    if not (np.allclose(cam[:, 3], [0, 0, 0, 1], atol=1e-6) and
            np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=1e-3)
            and (np.linalg.det(R) > 0).all() and np.max(np.abs(cam[:, :3, 3])) <= 10000):
        raise ValueError("Invalid rigid transform")
    f = K[:, (0, 1), (0, 1)]
    if not (np.allclose(K[:, 2], [0, 0, 1], atol=1e-6)
            and np.allclose(K[:, (0, 1), (1, 0)], 0, atol=1e-6)
            and np.min(f) >= 1 and np.max(np.abs(K)) <= 10000):
        raise ValueError("Use positive pinhole focal lengths and zero skew")
    return cam, K


def predict(first, c2w, K, *, model="parallax", scene="auto", workers=6):
    """Predict 1–81 frames from a single 128-square RGB image and a complete path."""
    if first.shape != (128, 128, 3) or first.dtype != np.uint8:
        raise ValueError("Expected a 128 × 128 uint8 RGB array")
    if scene not in ("auto", "handheld", "outdoor") or model not in ("sprint", "parallax"):
        raise ValueError("Unknown scene or model")
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Use 1–6 workers")
    cam, K = validate_camera(c2w, K)
    bgr = first[:, :, ::-1].copy()
    if scene == "auto":
        scene = "handheld" if np.allclose(cam[0], np.eye(4), rtol=0, atol=0.1) else "outdoor"
    if scene == "outdoor":
        from benchmark import fastsyn
        frames = fastsyn.predict(bgr, cam, K, workers=workers)
    elif model == "sprint":
        from benchmark import handheld
        frames = handheld.predict(bgr, cam, K, workers=workers)
    else:
        from benchmark.research import real3
        frames = np.stack(list(real3.predict(bgr, cam, K)))
    return frames[:, :, :, ::-1].copy()
