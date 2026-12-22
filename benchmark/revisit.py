"""Separate ground truth sampling for the real MemoBench reappearance phase."""

import hashlib, json
from pathlib import Path
import numpy as np
import cv2
import openpyxl
import prepare

here = Path(__file__).resolve().parent
book = here / "phases.xlsx"
assert (
    hashlib.sha256(book.read_bytes()).hexdigest()
    == json.loads((here / "checksums.json").read_text())["phases.xlsx"]
)
wb = openpyxl.load_workbook(book, read_only=True, data_only=True)
BOUNDS = {f"{int(i):03}": (int(h), int(r)) for i, h, r in list(wb.active.values)[1:]}
wb.close()
assert len(BOUNDS) == 164


def load(f):
    h0, r0 = BOUNDS[f.stem]
    video = cv2.VideoCapture(str(f), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not video.isOpened():
        video = cv2.VideoCapture(str(f))
    n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    h = max(2, min(round(h0 / n * 81), 77))
    r = max(h + 2, min(round(r0 / n * 81), 80))
    count = 81 - r
    source = [round(r0 + i * (n - 1 - r0) / max(1, count - 1)) for i in range(count)]
    data = {}
    try:
        for i in range(n):
            if not video.grab():
                raise ValueError(f)
            if i in source:
                ok, x = video.retrieve()
                if not ok:
                    raise ValueError(f)
                data[i] = prepare.down(x)
    finally:
        video.release()
    return np.stack([data[i] for i in source])
