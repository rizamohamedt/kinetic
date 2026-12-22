"""Compile with python fastsyn.py, then call predict(start, cam, K)."""

import ctypes as ct
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE / "libfastsyn.so"


def compile_library():
    """Build the CPU library with Clang or GCC."""
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-pthread",
            "-std=c++17",
            "-ffp-contract=fast",
            "-fPIC",
            "-shared",
            str(HERE / "fastsyn.cpp"),
            "-o",
            str(LIB),
        ],
        check=True,
    )


if __name__ == "__main__":
    compile_library()
else:
    _render = ct.CDLL(str(LIB)).fastsyn
    _render.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p, ct.c_int]
    _render.restype = None


def predict(start, cam, K, workers=1):
    """Return one uint8 BGR frame per z-up OpenCV camera-to-world matrix."""
    image = np.ascontiguousarray(start, dtype=np.uint8)
    poses = np.ascontiguousarray(cam, dtype=np.float64)
    intrinsics = np.ascontiguousarray(K, dtype=np.float64)
    n = len(poses)
    if (
        image.shape != (128, 128, 3)
        or poses.shape != (n, 4, 4)
        or intrinsics.shape != (n, 3, 3)
        or n < 1
    ):
        raise ValueError("Expected BGR[128,128,3], camera[T,4,4], K[T,3,3]")
    if (
        not np.isfinite(poses).all()
        or not np.isfinite(intrinsics).all()
        or (intrinsics[:, 0, 0] <= 0).any()
        or (intrinsics[:, 1, 1] <= 0).any()
    ):
        raise ValueError("Invalid cameras")
    output = np.empty((n, 128, 128, 3), dtype=np.uint8)
    _render(
        image.ctypes.data,
        poses.ctypes.data,
        intrinsics.ctypes.data,
        n,
        output.ctypes.data,
        workers,
    )
    return output
