"""Aligned, paired streams. MCAP timestamps remain integer nanoseconds until subtraction."""

import csv
import json

import numpy as np

from .core import check


def load(
    path, reference="action", observed="observation.state", topic=None, episode=None
):
    suffix = path.suffix.lower()
    stamps = None
    if suffix in {".h5", ".hdf5"}:
        import h5py

        with h5py.File(path, "r") as h:
            if h.attrs.get("schema") != "tabletop-1.0":
                raise ValueError("Expected a Kinetic tabletop episode")
            return (*check(h["time"][:], h["sim_ctrl"][:], h["qpos"][:], 1)[:3], None)
    if suffix == ".mcap":
        from mcap.reader import make_reader

        if not topic:
            raise ValueError("Select a single JSON topic")
        rows = []
        stamps = []
        with path.open("rb") as f:
            for _, channel, msg in make_reader(f).iter_messages(topics=[topic]):
                if channel.message_encoding != "json":
                    raise ValueError("Expected JSON messages")
                rows.append(json.loads(msg.data))
                stamps.append(msg.log_time)
    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        if episode is None:
            raise ValueError("Select a LeRobot episode")
        rows = pq.read_table(
            path,
            columns=["timestamp", reference, observed],
            filters=[("episode_index", "=", episode)],
        ).to_pylist()
        rows.sort(key=lambda r: r["timestamp"])
    elif suffix == ".json":
        rows = json.loads(path.read_text())
    elif suffix == ".csv":
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError("Use CSV, JSON rows, MCAP or Parquet")
    if len(rows) < 2:
        raise ValueError("Need two or more samples")

    def field(key):
        return np.asarray(
            [json.loads(r[key]) if isinstance(r[key], str) else r[key] for r in rows],
            float,
        )

    t = (
        field("timestamp")
        if stamps is None
        else np.array([s - stamps[0] for s in stamps]) / 1e9
    )
    return (*check(t, field(reference), field(observed), 1)[:3], stamps)


def marker(path, ns, report):
    from mcap.writer import Writer

    sec, nsec = divmod(ns, 10**9)
    payload = {
        "timestamp": {"sec": sec, "nsec": nsec},
        "level": 3,
        "name": "Kinetic",
        "message": f"Mismatch on channel {report['channel']} ({report['status']})",
        "file": "",
        "line": 0,
    }
    schema = {
        "type": "object",
        "properties": {
            k: {"type": "integer" if isinstance(v, int) else "string"}
            for k, v in payload.items()
        },
    }
    schema["properties"]["timestamp"] = {
        "type": "object",
        "properties": {k: {"type": "integer"} for k in ["sec", "nsec"]},
    }
    with path.open("xb") as f:
        writer = Writer(f)
        writer.start()
        sid = writer.register_schema(
            "foxglove.Log", "jsonschema", json.dumps(schema).encode()
        )
        channel = writer.register_channel("/kinetic/diagnosis", "json", sid)
        writer.add_message(channel, ns, json.dumps(payload).encode(), ns)
        writer.finish()


def paired_video(first, second):
    """Track a single bright green marker on a contrasting background."""
    import cv2

    def track(path):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        points = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_shape = frame.shape
                mask = cv2.inRange(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                    (40, 110, 100),
                    (85, 255, 255),
                )
                _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
                selected = centers[1:][stats[1:, 4] >= 12]
                if len(selected) != 1:
                    raise ValueError(
                        f"Expected one green marker in frame {len(points)}"
                    )
                points.append(selected[0])
        finally:
            cap.release()
        if len(points) < 2 or fps <= 0:
            raise ValueError("Unreadable video")
        return fps, frame_shape, points

    f, shape, a = track(first)
    g, other, b = track(second)
    if shape != other or f != g or len(a) != len(b):
        raise ValueError("Match resolution, frame rate and length")
    return np.arange(len(a)) / f, np.array(a), np.array(b), None
