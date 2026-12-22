"""CPU-only first-view predictor. Run up to six render workers per clip."""

import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE / "libhandheld.so"


def compile_library():
    subprocess.run(
        [
            "c++",
            "-O3",
            "-pthread",
            "-std=c++17",
            "-ffp-contract=fast",
            "-shared",
            "-fPIC",
            str(HERE / "handheld.cpp"),
            "-o",
            str(LIB),
        ],
        check=True,
    )


if __name__ == "__main__":
    compile_library()
else:
    _render = ct.CDLL(str(LIB)).handheld
    _render.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p, ct.c_int]
    _render.restype = None
    _stable = ct.CDLL(str(LIB)).stabilized
    _stable.argtypes = _render.argtypes
    _stable.restype = None


def predict(start, cam, K, workers=1, refined=True):
    if __package__:
        from . import calibrate, real_plus
    else:
        import calibrate, real_plus
    cam = (real_plus if refined else calibrate).corrected_path(cam)
    frame = np.ascontiguousarray(start, np.uint8)
    cam = np.ascontiguousarray(cam, np.float64)
    K = np.ascontiguousarray(K, np.float64)
    n = len(cam)
    if (
        frame.shape != (128, 128, 3)
        or cam.shape != (n, 4, 4)
        or K.shape != (n, 3, 3)
        or n < 1
    ):
        raise ValueError("Expected BGR[128,128,3], camera[T,4,4], K[T,3,3]")
    if not (
        np.isfinite(cam).all()
        and np.isfinite(K).all()
        and (K[:, 0, 0] > 0).all()
        and (K[:, 1, 1] > 0).all()
    ):
        raise ValueError("Invalid cameras")
    dst = np.empty((n, 128, 128, 3), np.uint8)
    fn = _stable if refined else _render
    fn(frame.ctypes.data, cam.ctypes.data, K.ctypes.data, n, dst.ctypes.data, workers)
    return dst
