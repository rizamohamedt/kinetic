"""Minimal reader for Encord EMG-1 3-channel v1.0.1 head-camera streams.

Handles this release's indexed zstd MCAP, protobuf CompressedVideo, ROS 2
little-endian CameraInfo, TFMessage and Odometry. Rejects other encodings.
"""

import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

TOPICS = {
    "video": "/ego/zed_head/left/image_compressed",
    "info": "/ego/zed_head/left/camera_info",
    "odom": "/ego/zed_head/odom",
    "tf": "/tf_static",
}
HEAD = "zed_head_camera_link"
LEFT = "zed_head_left_camera_optical_frame"
FRAMES = 81
SIDE = 128


def records(raw):
    pos = 0
    while pos < len(raw):
        op, n = struct.unpack_from("<BQ", raw, pos)
        pos += 9
        if pos + n > len(raw):
            raise ValueError("Truncated MCAP record")
        yield op, raw[pos : pos + n]
        pos += n


def ranges(tail, total):
    """Derive the first indexed chunk of each required topic from the footer."""
    op, n, start, _, _, magic = struct.unpack("<BQQQI8s", tail[-37:])
    if (op, n, magic) != (2, 20, b"\x89MCAP0\r\n"):
        raise ValueError("Unexpected MCAP footer")
    at = start - (total - len(tail))
    if at < 0:
        raise ValueError("MCAP summary exceeds fetched suffix")
    topics, result = {}, {}
    for op, data in records(tail[at:-37]):
        if op == 4:
            cid, _, n = struct.unpack_from("<HHI", data)
            topics[cid] = data[8 : 8 + n].decode()
        elif op == 8:
            t0, _, offset, length, n = struct.unpack_from("<QQQQI", data)
            for cid, _ in struct.iter_unpack("<HQ", data[36 : 36 + n]):
                for name, topic in TOPICS.items():
                    if topics[cid] == topic:
                        candidate = (t0, offset, offset + length, cid)
                        if name not in result or candidate < result[name]:
                            result[name] = candidate
    return {name: result[name][1:] for name in TOPICS}


def messages(file, cid):
    (item,) = records(Path(file).read_bytes())
    op, data = item
    size, check = struct.unpack_from("<QI", data, 16)
    if op != 6 or data[28:36] != b"\x04\x00\x00\x00zstd" or size > 20_000_000:
        raise ValueError("Unsupported chunk encoding or size")
    if struct.unpack_from("<Q", data, 36)[0] != len(data) - 44:
        raise ValueError("Incorrect compressed length")
    raw = subprocess.run(
        ["zstd", "-qdc"], input=data[44:], stdout=subprocess.PIPE, check=True
    ).stdout
    if len(raw) != size or (check and zlib.crc32(raw) != check):
        raise ValueError("Chunk CRC or length mismatch")
    for op, body in records(raw):
        if op == 5:
            channel, _, logtime, _ = struct.unpack_from("<HIQQ", body)
            if channel == cid:
                yield logtime, body[22:]


class CDR:
    """Little-endian CDR aligned relative to end of encapsulation header."""

    def __init__(self, buf):
        if buf[:2] != b"\x00\x01":
            raise ValueError("Unexpected CDR byte order")
        self.buf, self.pos = buf[4:], 0

    def take(self, fmt):
        align = struct.calcsize("<" + fmt[-1])
        self.pos += -self.pos % align
        items = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return items

    def string(self):
        (n,) = self.take("I")
        self.pos += n
        return self.buf[self.pos - n : self.pos - 1].decode()

    def header(self):
        self.take("iI")  # header stamp may slip. Match on MCAP log_time.
        return self.string()


def pose(values):
    x, y, z, qx, qy, qz, qw = values
    p = np.eye(4)
    p[:3, 3] = [x, y, z]
    v = np.array([qx, qy, qz])
    cross = np.array([[0, -qz, qy], [qz, 0, -qx], [-qy, qx, 0]])
    norm = v @ v + qw * qw
    if not 0.99 < norm < 1.01 or not np.isfinite(p).all():
        raise ValueError("Invalid pose")
    p[:3, :3] += (2 / norm) * (qw * cross + cross @ cross)
    return p


def optical_offset(items):
    for _, data in items:
        stream = CDR(data)
        (count,) = stream.take("I")
        for _ in range(count):
            src, dst = stream.header(), stream.string()
            values = stream.take("7d")
            if (src, dst) == (HEAD, LEFT):
                return pose(values)
    raise ValueError("Missing static head-to-left transform")


def intrinsics(buf):
    msg = CDR(buf)
    if msg.header() != LEFT:
        raise ValueError("Wrong camera info")
    h, w = msg.take("II")
    msg.string()
    (n,) = msg.take("I")
    msg.take(f"{n}d")
    msg.take("9d")  # K for raw frames
    msg.take("9d")  # rectification matrix
    proj = np.array(msg.take("12d")).reshape(3, 4)
    # Projection matrix P is for the rectified stream. Preserve pixel centres.
    sx, sy = SIDE / w, SIDE / h
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return resize @ proj[:, :3]


def packet(raw):
    """Read byte fields of this release's foxglove.CompressedVideo."""
    pos, fields = 0, {}

    def uint():
        nonlocal pos
        val = 0
        for shift in range(0, 64, 7):
            byte = raw[pos]
            pos += 1
            val |= (byte & 127) << shift
            if byte < 128:
                return val
        raise ValueError("Oversized varint")

    while pos < len(raw):
        key = uint()
        if key % 8 != 2:
            raise ValueError("Unexpected protobuf wire type")
        length = uint()
        fields[key >> 3] = raw[pos : pos + length]
        pos += length
    if fields.get(4) != b"h264" or fields.get(2) != LEFT.encode():
        raise ValueError("Expected left H.264 video")
    return fields[3]


def decode(packets):
    """One RGB image per H.264 message. Area resize directly in FFmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-f",
        "h264",
        "-i",
        "pipe:0",
        "-vf",
        f"scale={SIDE}:{SIDE}:flags=area",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    rgb = subprocess.run(
        cmd, input=b"".join(packets), check=True, stdout=subprocess.PIPE
    ).stdout
    return np.frombuffer(rgb, np.uint8).reshape(len(packets), SIDE, SIDE, 3)


def observations(files):
    """Return input RGB, prescribed poses, intrinsics, times, held-out packets."""

    def read(name):
        return messages(*files[name])

    K = intrinsics(next(read("info"))[1])
    optical = optical_offset(read("tf"))
    times, packets = [], []
    for ts, msg in read("video"):
        times.append(ts)
        packets.append(packet(msg))
        if len(times) == FRAMES:
            break
    if len(times) != FRAMES or min(np.diff(times)) <= 0:
        raise ValueError("Expected 81 consecutive ordered video messages")
    logs, path = [], []
    # Exact or most recent available pose. If a tracking sample is missing,
    # hold its predecessor. The scorer flags pose ages over 100 ms.
    for ts, buf in read("odom"):
        if ts > times[-1]:
            break
        msg = CDR(buf)
        if (msg.header(), msg.string()) != ("odom", HEAD):
            raise ValueError("Unexpected odometry frames")
        logs.append(ts)
        path.append(pose(msg.take("7d")) @ optical)
    if not logs or (np.diff(logs) < 0).any():
        raise ValueError("Invalid odometry timeline")
    ts = np.array(times)
    indices = np.searchsorted(logs, ts, side="right") - 1
    # Some recordings begin before tracking starts. In that short interval
    # assume no motion relative to the first available camera pose.
    indices = np.maximum(0, indices)
    lag = ts - np.asarray(logs)[indices]
    initial = decode(packets[:1])[0]
    return initial, np.stack(path)[indices], K, ts, lag, packets
