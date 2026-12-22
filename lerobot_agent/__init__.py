"""Local LeRobot v3 image dataset export for Franka Panda HDF5 rollouts."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, PngImagePlugin, TiffImagePlugin  # noqa: F401

_RGB = "observation.images.front"
_DEPTH = "observation.images.front_depth"
_WRIST = "observation.images.wrist"
_TACTILE = "observation.tactile"
_DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + [
    "panda_finger_joint1",
    "panda_finger_joint2",
]
_POSE = ["x", "y", "z", "qx", "qy", "qz", "qw"]
_QUANTILES = (1, 10, 50, 90, 99)


def _features(height, width, wrist):
    def vector(names):
        return {"dtype": "float32", "shape": [len(names)], "names": names}

    def image(channels):
        ft = {
            "dtype": "image",
            "shape": [height, width, channels],
            "names": ["height", "width", "channels"],
        }
        if channels == 1:
            ft["info"] = {"is_depth_map": True, "depth_unit": "m"}
        return ft

    result = {
        "observation.state": vector(_JOINTS),
        "action": vector(_JOINTS),
        "observation.velocity": vector(_JOINTS),
        "observation.tcp": vector(_POSE),
        "observation.object_pose": vector(_POSE),
        "observation.goal_pose": vector(_POSE),
        "observation.force": vector(["left", "right"]),
        _TACTILE: {
            "dtype": "float32",
            "shape": [2, 16, 16],
            "names": ["finger", "row", "column"],
        },
        _RGB: image(3),
        _DEPTH: image(1),
    }
    if wrist:
        result[_WRIST] = image(3)
    for name, dtype in [
        ("timestamp", "float32"),
        ("frame_index", "int64"),
        ("episode_index", "int64"),
        ("index", "int64"),
        ("task_index", "int64"),
        ("phase_index", "int64"),
        ("next.done", "bool"),
        ("next.success", "bool"),
    ]:
        result[name] = {"dtype": dtype, "shape": [1], "names": None}
    return result


def _numeric(frame, count, episode, offset, task, success):
    objects = frame["objects"]
    if objects.ndim != 3 or objects.shape[1] < 2:
        raise ValueError("Expected a target object and a goal in objects")
    idx = np.arange(count, dtype=np.int64)
    done = idx == count - 1
    return {
        "observation.state": frame["qpos"][:],
        "action": frame["action"][:],
        "observation.velocity": frame["qvel"][:],
        "observation.tcp": frame["tcp"][:],
        "observation.object_pose": objects[:, 0, :],
        "observation.goal_pose": objects[:, 1, :],
        "observation.force": frame["force"][:],
        _TACTILE: frame["tactile"][:],
        "timestamp": frame["time"][:],
        "frame_index": idx,
        "episode_index": np.full(count, episode),
        "index": idx + offset,
        "task_index": np.full(count, task),
        "phase_index": frame["phase"][:],
        "next.done": done,
        "next.success": done & success,
    }


def _stats(data, count):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    out = {
        "count": np.array([count]),
        "min": data.min(0),
        "max": data.max(0),
        "mean": data.mean(0),
        "std": data.std(0),
    }
    pct = np.percentile(data, _QUANTILES, axis=0)
    out.update({f"q{q:02}": p for q, p in zip(_QUANTILES, pct, strict=True)})
    return out


def _aggregate(episodes):
    """Pool variances and weight the episode quantiles by frame count."""
    result = {}
    for key in episodes[0]:
        all_stats = [ep[key] for ep in episodes]
        counts = np.array([s["count"][0] for s in all_stats])
        mean = np.average([s["mean"] for s in all_stats], weights=counts, axis=0)
        variances = [s["std"] ** 2 + (s["mean"] - mean) ** 2 for s in all_stats]
        out = {
            "count": np.array([counts.sum()]),
            "min": np.minimum.reduce([s["min"] for s in all_stats]),
            "max": np.maximum.reduce([s["max"] for s in all_stats]),
            "mean": mean,
            "std": np.sqrt(np.average(variances, weights=counts, axis=0)),
        }
        for q in _QUANTILES:
            name = f"q{q:02}"
            out[name] = np.average([s[name] for s in all_stats], weights=counts, axis=0)
        result[key] = {name: val.tolist() for name, val in out.items()}
    return result


def _images(dataset, is_rgb, count, height, width):
    """Store RGB losslessly as PNG and metric float32 depth as TIFF."""
    expected = (count, height, width, 3) if is_rgb else (count, height, width)
    if dataset.shape != expected or dataset.dtype != np.dtype(
        "uint8" if is_rgb else "float32"
    ):
        raise ValueError(f"Unexpected shape or dtype for {dataset.name}")
    encoded, samples = [], []
    # Image normalization uses a grid of at most 64 x 64 pixels on every frame.
    dy, dx = (height + 63) // 64, (width + 63) // 64
    for im in dataset:
        if not is_rgb and not np.isfinite(im).all():
            raise ValueError("Depth contains non-finite values")
        samples.append(
            im[dy // 2 :: dy, dx // 2 :: dx].copy().reshape(-1, 3 if is_rgb else 1)
        )
        buf = io.BytesIO()
        if is_rgb:
            Image.fromarray(im).save(buf, format="PNG", compress_level=1)
        else:
            Image.fromarray(im).save(
                buf, format="TIFF", compression="tiff_adobe_deflate"
            )
        encoded.append(buf.getvalue())
    values = np.concatenate(samples).astype(np.float32)
    if is_rgb:
        values /= 255.0
    stats = _stats(values[:, :, None, None], count)
    array = pa.StructArray.from_arrays(
        [pa.array(encoded, type=pa.binary()), pa.nulls(count, type=pa.string())],
        names=["bytes", "path"],
    )
    return array, stats


def _episode_table(frame, features, count, episode, offset, task, success, fps):
    rows = _numeric(frame, count, episode, offset, task, success)
    if not np.allclose(rows["timestamp"], np.arange(count) / fps, atol=1e-4, rtol=0):
        raise ValueError(
            "Timestamps must start at zero and advance at the configured fps"
        )
    stats, columns, hf, fields = {}, [], {}, []
    for name, ft in features.items():
        shape, dtype = tuple(ft["shape"]), ft["dtype"]
        if dtype == "image":
            data = frame[{_RGB: "rgb", _DEPTH: "depth", _WRIST: "wrist_rgb"}[name]]
            col, stats[name] = _images(data, name != _DEPTH, count, shape[0], shape[1])
            hf[name] = {"_type": "Image"}
            fields.append(pa.field(name, col.type))
        else:
            value = np.asarray(rows[name], dtype=dtype)
            expected = (count,) if shape == (1,) else (count, *shape)
            if value.shape != expected or not np.isfinite(value).all():
                raise ValueError(
                    f"Invalid values or shape for {name}, expected {expected}"
                )
            stats[name] = _stats(value, count)
            col = pa.array(value.ravel())
            scalar = {"dtype": dtype, "_type": "Value"}
            extra = None
            if shape == (1,):
                hf[name] = scalar
            elif len(shape) == 1:
                col = pa.FixedSizeListArray.from_arrays(col, shape[0])
                hf[name] = {"_type": "List", "length": shape[0], "feature": scalar}
            else:
                # Match the nested lists and Arrow type used by datasets.Array3D.
                for size in reversed(shape):
                    offsets = pa.array(np.arange(0, len(col) + 1, size, dtype=np.int32))
                    col = pa.ListArray.from_arrays(offsets, col)
                hf[name] = {"_type": "Array3D", "shape": list(shape), "dtype": dtype}
                extra = {
                    b"ARROW:extension:name": b"datasets.features.features.Array3DExtensionType",
                    b"ARROW:extension:metadata": json.dumps([shape, dtype]).encode(),
                }
            fields.append(pa.field(name, col.type, metadata=extra))
        columns.append(col)
    metadata = {b"huggingface": json.dumps({"info": {"features": hf}}).encode()}
    return pa.Table.from_arrays(
        columns, schema=pa.schema(fields, metadata=metadata)
    ), stats


def _tasks_table(tasks):
    """LeRobot reads a DataFrame indexed by task text. Write the index via Arrow."""
    fields = [("task_index", "int64", "int64"), ("task", "unicode", "object")]
    meta = {
        "index_columns": ["task"],
        "column_indexes": [],
        "columns": [
            {
                "name": n,
                "field_name": n,
                "pandas_type": p,
                "numpy_type": t,
                "metadata": None,
            }
            for n, p, t in fields
        ],
    }
    table = pa.table({"task_index": list(tasks.values()), "task": list(tasks)})
    return table.replace_schema_metadata({b"pandas": json.dumps(meta).encode()})


def _write(paths, root):
    wrist = True
    for path in paths:
        with h5py.File(path, "r") as h:
            if "wrist_rgb" not in h:
                wrist = False
                break
    tasks, episodes, stats = {}, [], []
    writer, shard, size, offset = None, 0, 0, 0
    features, fps = None, 0
    try:
        for i, path in enumerate(paths):
            with h5py.File(path, "r") as frame:
                cfg = json.loads(frame.attrs["config"])
                summary = json.loads(frame.attrs["summary"])
                scene = json.loads(frame.attrs["scene"])
                count, height, width, channels = frame["rgb"].shape
                if count <= 0 or channels != 3:
                    raise ValueError(
                        f"{path} has no RGB frames or unsupported channels"
                    )
                if features is None:
                    fps = int(cfg["fps"])
                    features = _features(height, width, wrist)
                if fps <= 0 or fps != cfg["fps"]:
                    raise ValueError("All episodes must share a positive integer fps")
                prompt = cfg.get("prompt", "")
                derived = not prompt.strip()
                if derived:
                    prompt = (
                        f"Place the {cfg['color']} {cfg['object']} "
                        f"in the {cfg['goal_color']} {cfg['goal']}."
                    )
                task = tasks.setdefault(prompt, len(tasks))
                success = summary["success"]
                if not isinstance(success, bool):
                    raise TypeError("Expected a boolean success flag")
                table, ep_stats = _episode_table(
                    frame, features, count, i, offset, task, success, fps
                )
            if writer is not None and size + table.nbytes > 100_000_000:
                writer.close()
                writer, size, shard = None, 0, shard + 1
            chunk, file = divmod(shard, 1000)
            if writer is None:
                destination = root / _DATA.format(chunk_index=chunk, file_index=file)
                destination.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(
                    destination, table.schema, compression="zstd", use_dictionary=False
                )
            writer.write_table(table, row_group_size=count)
            size += table.nbytes
            del table
            entry = {
                "episode_index": i,
                "tasks": [prompt],
                "derived_task": derived,
                "length": count,
                "data/chunk_index": chunk,
                "data/file_index": file,
                "dataset_from_index": offset,
                "dataset_to_index": offset + count,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "success": success,
                "seed": cfg.get("seed"),
                "phases": scene.get("phases", []),
            }
            for name, values in ep_stats.items():
                for stat, array in values.items():
                    entry[f"stats/{name}/{stat}"] = array.tolist()
            episodes.append(entry)
            stats.append(ep_stats)
            offset += count
    finally:
        if writer is not None:
            writer.close()
    folder = root / "meta" / "episodes" / "chunk-000"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(episodes), folder / "file-000.parquet", compression="zstd"
    )
    pq.write_table(_tasks_table(tasks), root / "meta" / "tasks.parquet")
    info = {
        "codebase_version": "v3.0",
        "robot_type": "franka_panda",
        "fps": fps,
        "total_episodes": len(episodes),
        "total_frames": offset,
        "total_tasks": len(tasks),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": _DATA,
        "video_path": None,
        "features": features,
    }
    for name, value in (("stats", _aggregate(stats)), ("info", info)):
        (root / "meta" / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def export(paths, directory):
    """Export HDF5 rollouts in order to a new or empty local directory. Return its Path."""
    paths = list(map(Path, paths))
    if not paths:
        raise ValueError("Supply at least one HDF5 episode")
    target = Path(directory)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".lerobot-") as tmp:
        root = Path(tmp) / "dataset"
        _write(paths, root)
        if target.exists():
            target.rmdir()  # Fails safely if another process has since populated it.
        root.rename(target)
    return target
