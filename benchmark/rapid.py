"""CPU-only first-view predictor. The C++ implementation uses a single thread."""

import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE / "librapid.so"


def compile_library():
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-ffp-contract=fast",
            "-shared",
            "-fPIC",
            str(HERE / "rapid.cpp"),
            "-o",
            str(LIB),
        ],
        check=True,
    )


if __name__ == "__main__":
    compile_library()
else:
    _render = ct.CDLL(str(LIB)).rapid
    _render.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p]
    _render.restype = None


def predict(start, cam, K):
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
    _render(frame.ctypes.data, cam.ctypes.data, K.ctypes.data, n, dst.ctypes.data)
    return dst
