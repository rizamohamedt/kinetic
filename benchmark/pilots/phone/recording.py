"""Small reader for CaryX AI's iPhone Record3D archives."""

import ctypes
import ctypes.util
import json
import sys
import zipfile

import cv2
import numpy as np

SIDE = 128
FRAMES = 81


def decompress(payload, size):
    """Use Apple's native Compression API on macOS or pyliblzfse elsewhere."""
    if sys.platform == "darwin":
        library = ctypes.CDLL(ctypes.util.find_library("compression"))
        decode = library.compression_decode_buffer
        decode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        decode.restype = ctypes.c_size_t
        buf = ctypes.create_string_buffer(size + 1)
        n = decode(
            buf, size + 1, payload, len(payload), None, 0x801
        )  # COMPRESSION_LZFSE
        out = buf.raw[:n]
    else:
        import liblzfse

        out = liblzfse.decompress(payload)
    if len(out) != size:
        raise ValueError("Unexpected decompressed depth length")
    return out


def camera(q):
    """Record3D xyzw quaternion and translation to optical camera-to-world."""
    qx, qy, qz, qw, x, y, z = q
    mag = qx * qx + qy * qy + qz * qz + qw * qw
    if not 0.99 < mag < 1.01 or not np.isfinite(q).all():
        raise ValueError("Invalid camera pose")
    cross = np.array([[0.0, -qz, qy], [qz, 0.0, -qx], [-qy, qx, 0.0]])
    rotation = np.eye(3) + (2 / mag) * (qw * cross + cross @ cross)
    c2w = np.eye(4)
    # Record3D convention +x right, +y up, view along -z.
    # Pinhole calculations below use +x right, +y down, +z forward.
    c2w[:3, :3] = rotation @ np.diag([1, -1, -1])
    c2w[:3, 3] = x, y, z
    return c2w


def rgb(bundle, j):
    src = np.frombuffer(bundle.read(f"rgbd/{j}.jpg"), np.uint8)
    bgr = cv2.imdecode(src, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("Invalid input JPEG")
    frame = cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def scene(path):
    """Read the first RGB-D pair plus camera metadata. No subsequent images."""
    with zipfile.ZipFile(path) as bundle:
        m = json.loads(bundle.read("metadata"))
        first = rgb(bundle, 0)
        dw, dh = m["dw"], m["dh"]
        packet = bundle.read("rgbd/0.depth")
        raw = decompress(packet, dw * dh * 4)
        depth = np.frombuffer(raw, dtype="<f4").reshape(dh, dw)
    if m["cameraType"] != 1 or len(m["poses"]) < FRAMES:
        raise ValueError("Expected at least 81 LiDAR camera poses")
    # Preserve the full field of view. Area-average valid first-frame
    # metric depths on the same 128-square grid as RGB.
    valid = np.isfinite(depth) & (depth > 0)

    def resize(x):
        return cv2.resize(
            x.astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA
        )

    support = resize(valid)
    depth = resize(np.where(valid, depth, 0)) / np.maximum(support, 1e-8)
    depth[support == 0] = np.nan
    poses = np.stack([camera(q) for q in m["poses"][:FRAMES]])
    timestamps = np.asarray(m["frameTimestamps"][:FRAMES], np.float64)
    if len(timestamps) != FRAMES or not np.all(np.diff(timestamps) > 0):
        raise ValueError("Invalid frame timestamps")
    sx, sy = SIDE / m["w"], SIDE / m["h"]
    resize_K = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    K = np.array(
        [
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]
            for fx, fy, cx, cy in m["perFrameIntrinsicCoeffs"][:FRAMES]
        ]
    )
    if len(K) != FRAMES or not np.allclose(
        K[0], np.array(m["K"]).reshape(3, 3).T, atol=0.1
    ):
        raise ValueError("Unexpected Record3D intrinsics")
    return first, depth, poses, resize_K @ K, timestamps - timestamps[0]
