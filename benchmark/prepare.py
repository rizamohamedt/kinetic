"""Load the MemoBench RGB inputs and camera paths. Never read depth maps."""

import io
import tarfile

import cv2
import numpy as np

cv2.setNumThreads(1)
W, H, T = 128, 128, 81


def sample(n):
    return [round(i * (n - 1) / (T - 1)) for i in range(T)]


def down(img):
    if img is None or img.shape != (1080, 1920, 3):
        raise ValueError(
            f"Unexpected input frame shape {None if img is None else img.shape}"
        )
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def read_syn(path):
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()

        def array(name):
            (f,) = [m for m in members if m.name.split("/")[-1] == name + ".npy"]
            return np.load(
                io.BytesIO(archive.extractfile(f).read()), allow_pickle=False
            )

        poses = array("poses")
        intr = array("intrinsics")
        files = sorted(
            (
                m
                for m in members
                if m.isfile()
                and any(x.startswith("rgb") for x in m.name.lower().split("/")[:-1])
                and m.name.lower().endswith((".jpg", ".jpeg", ".png"))
            ),
            key=lambda m: m.name,
        )
        n = len(files)
        if n < T:
            raise ValueError((path, n, "RGB images"))

        def decode(i):
            b = np.frombuffer(archive.extractfile(files[i]).read(), dtype=np.uint8)
            return down(cv2.imdecode(b, cv2.IMREAD_COLOR))

        frames = np.stack([decode(i) for i in sample(n)])
    return frames, poses, intr, n


def read_real(path):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
        poses = d["cam_c2w"]
        intr = d["intrinsic"]
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(sample(n))
    frames = []
    try:
        for i in range(n):
            if not cap.grab():
                raise ValueError((path, i))
            if i in wanted:
                ok, a = cap.retrieve()
                if not ok:
                    raise ValueError((path, i))
                frames.append(down(a))
    finally:
        cap.release()
    return np.stack(frames), poses, intr, n


def load(path, camera_size=None):
    frames, poses, intr, n = (
        read_syn(path) if path.suffix == ".tar" else read_real(path)
    )
    if intr.shape == (3, 3):
        K = np.tile(intr, (T, 1, 1))
    else:
        if intr.shape == (4,):
            intr = intr[None, :]
        if intr.ndim != 2 or intr.shape[1] != 4:
            raise ValueError(intr.shape)
        fx, fy, cx, cy = intr[sample(len(intr))].T
        K = np.tile(np.eye(3), (T, 1, 1))
        K[:, 0, 0] = fx
        K[:, 1, 1] = fy
        K[:, 0, 2] = cx
        K[:, 1, 2] = cy
    cw, ch = camera_size or (W, H)
    K = np.diag([cw / 1920.0, ch / 1080.0, 1.0]) @ K
    cam = poses[sample(len(poses))].astype(np.float64)
    assert cam.shape == (T, 4, 4) and frames.shape == (T, H, W, 3)
    assert np.isfinite(cam).all() and np.isfinite(K).all()
    return {
        "rgb": frames,
        "cam": cam,
        "K": K,
        "n": np.array(n),
        "nc": np.array(len(poses)),
    }
