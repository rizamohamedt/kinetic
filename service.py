"""HTTP adapters for the local versioned endpoints. No storage paths in requests."""
from __future__ import annotations

import base64
import csv
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from threading import BoundedSemaphore
from zipfile import ZipFile

import numpy as np
from PIL import Image

import kinetic

ROOT = Path(__file__).resolve().parent
SLOTS = BoundedSemaphore(2)
SETTINGS = {"seed", "mass", "friction", "distractors", "variation", "direction", "room"}
PREDICT = {"image", "c2w", "K", "model", "scene", "workers"}


def validation(req, accepted, required):
    if not isinstance(req, dict) or set(req) - accepted or required - set(req):
        raise ValueError("Check request fields in /openapi.json")


def compare(req):
    validation(req, SETTINGS | {"prompt"}, {"prompt"})
    config = kinetic.parse(req["prompt"], req)
    config.pop("grip", None)
    return {"config": config, "plans": kinetic.compare(config)}


def forecast(req):
    validation(req, PREDICT, {"image", "c2w", "K"})
    data = base64.b64decode(req["image"], validate=True)
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as im:
        if im.size != (128, 128):
            raise ValueError("Use a calibrated 128 × 128 PNG or JPEG")
        first = np.array(im.convert("RGB"))
    settings = dict(model=req.get("model", "parallax"), scene=req.get("scene", "auto"),
                    workers=req.get("workers", 6))
    frames = kinetic.predict(first, req["c2w"], req["K"], **settings)
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        archive.writestr("camera.json", json.dumps({"c2w": req["c2w"], "K": req["K"],
                         "frames": len(frames), **settings}, allow_nan=False))
        for i, frame in enumerate(frames):
            with archive.open(f"frames/{i:05d}.png", "w") as file:
                Image.fromarray(frame).save(file, format="PNG")
    return out.getvalue()


@lru_cache(maxsize=1)
def evidence():
    table = ROOT / "benchmark" / "research" / "scores"
    with (table / "clips.csv").open() as f:
        clips = [{"clip": r["clip"], "split": r["split"], "development": bool(int(r["development"])),
                  **{k: float(v) if v else None for k, v in r.items()
                     if k.startswith(("real3_", "frozen_", "sprint_", "five_plane_"))}}
                 for r in csv.DictReader(f)]
    return {"clips": clips, "grips": json.loads(
        (ROOT / "control_lab/results/precision/summary.json").read_text()),
        "films": (ROOT / "web/films.html").is_file()}
