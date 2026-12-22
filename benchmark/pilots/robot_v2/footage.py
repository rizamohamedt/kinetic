"""Public pinned LeRobot v3 data, retrieved without sign-in. No learned features."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.parse import quote
import numpy as np
import pyarrow.parquet as pq

MANIFEST = json.loads(Path(__file__).with_name('dataset.json').read_text())
REPO = 'https://huggingface.co/datasets/' + MANIFEST['id']
BASE = REPO + '/resolve/' + MANIFEST['revision'] + '/'
CAM = 'observation.images.fixed camera'
PREFIX = 'videos/' + CAM + '/'
JOINTS = [f'{joint}.pos' for joint in (
    'shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')]


def verify(path, expected):
    if path.stat().st_size != expected['bytes']:
        raise ValueError(f'Unexpected file size for {path}')
    if sha256(path.read_bytes()).hexdigest() != expected['sha256']:
        raise ValueError(f'Unexpected digest for {path}')


def fetch(root, download):
    for name, expected in MANIFEST['files'].items():
        path = root / name
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + '.partial')
            try:
                subprocess.run(['curl', '-q', '-fsSL', '--retry', '2',
                                '--proto', '=https', '--limit-rate', '970k',
                                '--max-filesize', str(expected['bytes']), '-o', str(temp),
                                BASE + quote(name)], check=True)
                verify(temp, expected)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        verify(path, expected)


def require(cond, message):
    if not cond:
        raise ValueError(message)


def groups(root):
    """Yield each fixed-camera file and the exact matching command sequences."""
    info = json.loads((root / 'meta/info.json').read_text())
    require(info['fps'] == 30 and info['features'][CAM]['shape'] == [600, 800, 3],
            'Unrecognized camera specification')
    require(info['features']['action']['names'] == JOINTS, 'Unexpected command schema')
    id_cursor = global_cursor = 0
    for file_number in range(6):
        suffix = f'chunk-000/file-{file_number:03d}'
        index = root / f'meta/episodes/{suffix}.parquet'
        rows = pq.read_table(index, columns=[
            'episode_index', 'length', 'dataset_from_index', 'dataset_to_index',
            'data/chunk_index', 'data/file_index', PREFIX + 'chunk_index',
            PREFIX + 'file_index', PREFIX + 'from_timestamp', PREFIX + 'to_timestamp'
        ]).to_pylist()
        # Do not load observation.state, stats, or any other features.
        data = pq.read_table(root / f'data/{suffix}.parquet',
                             columns=['episode_index', 'index', 'frame_index', 'action'])
        cursor, episodes = 0, []
        for row in rows:
            i, length = row['episode_index'], row['length']
            require((i, row['data/file_index'], row[PREFIX + 'file_index']) ==
                    (id_cursor, file_number, file_number), 'Unexpected episode or file')
            require(row['data/chunk_index'] == row[PREFIX + 'chunk_index'] == 0,
                    'Inconsistent chunk')
            require((row['dataset_from_index'], row['dataset_to_index']) ==
                    (global_cursor, global_cursor + length), 'Inconsistent dataset offsets')
            for name, frame in [('from_timestamp', cursor), ('to_timestamp', cursor + length)]:
                require(abs(30 * row[PREFIX + name] - frame) < 1e-5, 'Video offset mismatch')
            subset = data.slice(cursor, length)
            require(subset['index'].to_pylist() == list(range(global_cursor, global_cursor + length))
                    and subset['frame_index'].to_pylist() == list(range(length))
                    and subset['episode_index'].to_pylist() == [i] * length,
                    'Command ordering mismatch')
            actions = np.array(subset['action'].to_pylist(), dtype='<f4')
            require(actions.shape == (length, 6) and np.isfinite(actions).all(),
                    'Invalid commands')
            episodes.append((i, actions))
            cursor += length
            global_cursor += length
            id_cursor += 1
        require(cursor == len(data), 'Unassigned command rows')
        yield root / f'{PREFIX}{suffix}.mp4', episodes
    require(id_cursor == 40 and global_cursor == 12840, 'Unexpected sample')


@contextmanager
def video(path):
    """Read native RGB24 in presentation order. Require an exact frame count."""
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
           '-i', str(path), '-map', '0:v:0', '-fps_mode', 'passthrough',
           '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        def read_frame():
            raw = p.stdout.read(600 * 800 * 3)
            require(len(raw) == 600 * 800 * 3, 'Incomplete RGB image')
            return np.frombuffer(raw, np.uint8).reshape(600, 800, 3)
        try:
            yield read_frame
            require(not p.stdout.read(1), 'Surplus video frames')
            require(p.wait() == 0, 'Video decoding failed')
        finally:
            if p.poll() is None:
                p.kill()
