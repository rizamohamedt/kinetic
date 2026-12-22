"""Offline round trip using generated HDF5 fixtures. Run python test_export.py --official."""

import argparse
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lerobot_agent import export


def fixture(path, n, seed, prompt, success):
    rng = np.random.default_rng(seed)
    h, w = 32, 48
    with h5py.File(path, "w") as f:
        f.attrs["scene"] = json.dumps({"phases": ["approach", "grasp", "release"]})
        f.attrs["config"] = json.dumps({"fps": 20, "seed": seed, "prompt": prompt})
        f.attrs["summary"] = json.dumps({"success": success, "frames": n})
        f["time"] = np.arange(n, dtype=np.float32) / 20
        for key in ["qpos", "qvel", "action"]:
            f[key] = rng.random((n, 9), dtype=np.float32)
        for key, shape in [
            ("tcp", (n, 7)),
            ("links", (n, 11, 7)),
            ("objects", (n, 2 + seed % 3, 7)),
        ]:
            poses = rng.random(shape, dtype=np.float32)
            poses[..., 3:] /= np.linalg.norm(poses[..., 3:], axis=-1, keepdims=True)
            f[key] = poses
        f["force"] = rng.random((n, 2), dtype=np.float32)
        f["tactile"] = rng.random((n, 2, 16, 16), dtype=np.float32)
        f["phase"] = np.arange(n, dtype=np.uint8) % 3
        f["rgb"] = rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8)
        f["depth"] = rng.random((n, h, w), dtype=np.float32)
        f["segmentation"] = rng.integers(0, 6, (n, h, w), dtype=np.uint8)


def test_export():
    _run(False)


def _run(official):
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        root = Path(tmp)
        paths = [root / f"{i}.h5" for i in range(3)]
        fixture(paths[0], 7, 11, "Pick up the red block", True)
        fixture(paths[1], 9, 12, "Pick up the blue cube", False)
        fixture(paths[2], 8, 13, "Pick up the red block", True)
        target = root / "examples"
        target.mkdir()
        assert export(paths, target) == target
        info = json.loads((target / "meta" / "info.json").read_text())
        assert info["total_frames"] == 24 and info["total_tasks"] == 2
        stats = json.loads((target / "meta" / "stats.json").read_text())
        episodes = pq.read_table(
            next((target / "meta/episodes").glob("*/*.parquet"))
        ).to_pylist()
        assert [x["dataset_from_index"] for x in episodes] == [0, 7, 16]
        assert [x["dataset_to_index"] for x in episodes] == [7, 16, 24]
        assert [x["success"] for x in episodes] == [True, False, True]
        data = pq.read_table(next((target / "data").glob("*/*.parquet")))
        assert data.num_rows == 24
        np.testing.assert_allclose(
            stats["action"]["mean"], np.mean(data["action"].to_pylist(), axis=0)
        )
        np.testing.assert_allclose(
            stats["action"]["std"], np.std(data["action"].to_pylist(), axis=0)
        )
        with h5py.File(paths[1]) as f:
            row = data.slice(9, 1).to_pylist()[0]
            np.testing.assert_array_equal(row["action"], f["action"][2])
            np.testing.assert_array_equal(row["observation.tactile"], f["tactile"][2])
            for name, key in [("front", "rgb"), ("front_depth", "depth")]:
                arr = Image.open(io.BytesIO(row["observation.images." + name]["bytes"]))
                np.testing.assert_array_equal(np.asarray(arr), f[key][2])
        try:
            export(paths, target)
        except FileExistsError:
            pass
        else:
            raise AssertionError("nonempty destination was overwritten")
        print("Local export checks passed")
        if not official:
            return
        os.environ.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HOME=str(root / "hf"),
        )
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(
            "local/panda", root=target, depth_output_unit="m", video_backend="pyav"
        )
        assert len(ds) == 24 and ds.num_episodes == 3
        offsets = [0, 7, 16]
        for i, path in enumerate(paths):
            with h5py.File(path) as f:
                for j in range(len(f["time"])):
                    frame = ds[offsets[i] + j]
                    assert frame["task"] == json.loads(f.attrs["config"])["prompt"]
                    assert frame["frame_index"].item() == j
                    assert frame["episode_index"].item() == i
                    assert frame["next.done"].item() == (j == len(f["time"]) - 1)
                    assert frame["next.success"].item() == (
                        i != 1 and j == len(f["time"]) - 1
                    )
                    np.testing.assert_array_equal(
                        frame["observation.state"].numpy(), f["qpos"][j]
                    )
                    np.testing.assert_array_equal(
                        frame["action"].numpy(), f["action"][j]
                    )
                    np.testing.assert_array_equal(
                        frame["observation.tactile"].numpy(), f["tactile"][j]
                    )
                    np.testing.assert_array_equal(
                        frame["observation.object_pose"].numpy(), f["objects"][j, 0]
                    )
                    np.testing.assert_array_equal(
                        frame["observation.goal_pose"].numpy(), f["objects"][j, 1]
                    )
                    np.testing.assert_array_equal(
                        frame["observation.images.front_depth"].numpy()[0],
                        f["depth"][j],
                    )
                    np.testing.assert_allclose(
                        frame["observation.images.front"].numpy().transpose(1, 2, 0),
                        f["rgb"][j].astype(np.float32) / 255.0,
                    )
        window = LeRobotDataset(
            "local/panda",
            root=target,
            video_backend="pyav",
            episodes=[1],
            delta_timestamps={"action": [0.0, 0.05]},
        )
        assert len(window) == 9 and tuple(window[0]["action"].shape) == (2, 9)
        assert window[8]["action_is_pad"].tolist() == [False, True]
        with h5py.File(paths[1]) as f:
            np.testing.assert_allclose(
                window[0]["observation.images.front_depth"].numpy()[0],
                f["depth"][0] * 1000.0,
            )
        print("Official LeRobot offline round trip passed, 24 frames and 3 episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", action="store_true")
    _run(parser.parse_args().official)
