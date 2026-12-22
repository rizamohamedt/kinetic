"""Rebuild the 16 torque filters from six external industrial datasets."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits


def patches(paths):
    seen = set()
    bank = []
    for path in paths:
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith(".json"):
                    continue
                d = json.loads(z.read(name))
                raw = np.asarray(
                    [
                        v
                        for s in d["tightening steps"]
                        for v in s.get("graph", {}).get("torque values", [])
                    ],
                    dtype="<f8",
                )
                key = sha256(raw.tobytes()).digest()
                if (
                    len(raw) < 17
                    or not np.isfinite(raw).all()
                    or raw.std() == 0
                    or key in seen
                ):
                    continue
                seen.add(key)
                t = np.interp(np.linspace(0, 1, 512), np.linspace(0, 1, len(raw)), raw)
                # Retain early, middle, late and highest-variance torque changes.
                for step in [1, 3, 7]:
                    x = np.lib.stride_tricks.sliding_window_view(t[::step], 13)
                    w = x[
                        [len(x) // 6, len(x) // 2, 5 * len(x) // 6, x.std(1).argmax()]
                    ]
                    centered = w - w.mean(1, keepdims=True)
                    bank.append(
                        centered / np.maximum(w.std(1, keepdims=True), 0.01 * t.std())
                    )
    return np.vstack(bank)


def train_basis(data):
    clf = MiniBatchKMeans(
        n_clusters=16, random_state=42, n_init=3, batch_size=2048, max_iter=80
    )
    return clf.fit(data).cluster_centers_.T


ROOT = Path(__file__).parent


def read_archive(folder, item):
    name, digest, count = item.split()
    path = folder / ("assembly.zip" if name.startswith("s03") else name)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve("https://zenodo.org/records/15393134/files/" + name, tmp)
        if sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        tmp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(path)
    a = patches([path])
    if len(a) != 12 * int(count):
        raise ValueError("Unexpected patch count")
    return a


def rebuild(folder):
    folder.mkdir(parents=True, exist_ok=True)
    items = (ROOT / "industrial.sha256").read_text().splitlines()
    blocks = [read_archive(folder, item) for item in items]
    chunks = np.vstack(blocks).reshape(-1, 156)
    _, first = np.unique(chunks, axis=0, return_index=True)
    data = chunks[np.sort(first)].reshape(-1, 13)
    if (len(chunks), len(first)) != (34082, 33382):
        raise ValueError("Unexpected number of unique signatures")
    with threadpool_limits(limits=1):
        return train_basis(data)


if __name__ == "__main__":
    built = rebuild(Path(sys.argv[1]))
    np.testing.assert_allclose(
        built, np.loadtxt(ROOT / "filters.csv", delimiter=","), rtol=1e-6, atol=1e-8
    )
    print("Reproduced filters from 33,382 unique signatures.")
