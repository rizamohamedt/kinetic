"""Build or replay-check the local Kinetic Episodes release. No network access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import chdir
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".derived" / "episodes"
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import robots_lab
from studio_engine import DEFAULTS, simulate
from studio_engine.predict import predict

# Eight tabletop scenes. Episode 01 repeats 00 with just the jaw commands changed.
# Seed, grip, room, object, destination, distractor count, reverse, mass (kg), friction.
SCENES = (
    (0, "standard", "kitchen", "red mug", "white bowl", 2, False, 0.08, 1.5),
    (11, "firm", "lab", "blue block", "yellow pedestal", 1, True, 0.12, 0.9),
    (23, "precision", "warehouse", "orange cylinder", "gray bin", 4, False, 0.10, 1.2),
    (37, "standard", "lab", "yellow cylinder", "teal tray", 0, True, 0.06, 1.4),
    (41, "precision", "kitchen", "purple block", "white bowl", 3, True, 0.13, 1.0),
    (53, "firm", "warehouse", "teal mug", "orange tray", 2, False, 0.14, 1.1),
    (67, "standard", "warehouse", "green block", "blue bin", 4, False, 0.07, 1.5),
    (79, "precision", "lab", "pink mug", "black pedestal", 1, True, 0.08, 1.2),
)
ROBOTS = {"arm": ("so101", 101), "mobile": ("rover", 211), "humanoid": ("biped", 307)}


def recipes():
    for i, (seed, grip, room, obj, dest, count, reverse, mass, friction) in enumerate(
        SCENES
    ):
        color, item = obj.split()
        goal_color, goal = dest.split()
        prep = "on" if goal == "pedestal" else "in"
        prompt = f"Place the {obj} {prep} the {dest}."
        cfg = dict(
            DEFAULTS,
            seed=seed,
            grip=grip,
            room=room,
            object=item,
            color=color,
            goal=goal,
            goal_color=goal_color,
            distractors=count,
            mass=mass,
            friction=friction,
            wrist=True,
            width=160,
            height=120,
            fps=20,
            prompt=prompt,
            direction="right_to_left" if reverse else "left_to_right",
        )
        yield f"{i + int(i > 0):02d}-panda-{grip}-{seed}.h5", "panda", cfg
        if i == 0:
            yield "01-panda-open-0.h5", "open", cfg
    for i, (kind, (name, seed)) in enumerate(ROBOTS.items(), start=9):
        yield f"{i:02d}-{name}-{seed}.h5", kind, {"seed": seed, "kind": kind}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def render(root):
    data = root / "data"
    data.mkdir(parents=True)
    for name, kind, cfg in recipes():
        path = data / name
        print(f"Rendering {name}", flush=True)
        if kind == "panda":
            result = simulate(cfg, path)
        elif kind == "open":
            result = predict(data / "00-panda-standard-0.h5", path, keep_open=True)
        else:
            result = robots_lab.generate(kind, cfg["seed"], path)
        require(result["success"] == (kind != "open"), f"Unexpected outcome for {name}")
        print(
            f"  {result['frames']} frames, {path.stat().st_size / 1e6:.1f} MB, {result['reason']}",
            flush=True,
        )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_metadata(h):
    """Inspect saved attributes and variable-length text, including embedded scene XML."""

    def inspect(name, obj):
        texts = [str(value) for value in obj.attrs.values()]
        if isinstance(obj, h5py.Dataset) and h5py.check_string_dtype(obj.dtype):
            texts.append(str(obj.asstr()[()]))
        for text in texts:
            for marker in (
                str(ROOT),
                str(Path.home()),
                "/Users/",
                "/home/",
                "/private/",
                "file://",
                "\\Users\\",
                "Bearer ",
                "PRIVATE KEY",
                "hf_",
                "ghp_",
            ):
                require(
                    marker not in text,
                    f"Unexpected local or private metadata in {name}",
                )

    inspect("/", h)
    h.visititems(inspect)


def check_images(h, frames, panda):
    height, width = (120, 160) if panda else (240, 320)
    shape = frames, height, width
    for key in ("rgb", "wrist_rgb" if panda else "robot_rgb"):
        a = h[key]
        require(a.shape == (*shape, 3) and a.dtype == np.uint8, f"Invalid {key}")
        require(not np.array_equal(a[0], a[frames // 2]), f"Static {key}")
        for offset in range(0, frames, 16):
            block = a[offset : offset + 16]
            require((np.ptp(block, axis=(1, 2, 3)) > 0).all(), f"Blank {key} frame")
    z = h["depth"]
    require(z.shape == shape and z.dtype == np.float32, "Invalid depth layout")
    for offset in range(0, frames, 16):
        block = z[offset : offset + 16]
        require(np.isfinite(block).all() and block.min() > 0, "Invalid depth")
    if panda:
        seg = h["segmentation"][:]
        labels = json.loads(h.attrs["scene"])["segments"]
        require(
            seg.shape == shape and set(np.unique(seg)) <= set(labels.values()),
            "Bad labels",
        )
        require(
            {2, 3, 4} <= set(np.unique(seg[0])),
            "Expected a robot, object and destination",
        )
    return width, height


def check_panda(path, h, cfg, sandbox):
    """Replan from the seed and independently replay the stored commands."""
    summary = json.loads(h.attrs["summary"])
    require(json.loads(h.attrs["config"]) == cfg, "Panda configuration changed")
    plan, replay = sandbox / "plan.h5", sandbox / "replay.h5"
    simulate(cfg, plan, render=False)
    opened = "prediction" in h.attrs
    with h5py.File(plan, "r") as reference:
        ctrl = reference["sim_ctrl"][:]
        if opened:
            require(
                json.loads(h.attrs["prediction"])["mode"] == "keep_open",
                "Wrong intervention",
            )
            ctrl[:, 7:] = 0.039
        np.testing.assert_allclose(h["sim_ctrl"][:], ctrl, atol=1e-9, rtol=0)
        for field in ("sim_qpos", "sim_qvel"):
            np.testing.assert_allclose(
                h[field][0], reference[field][0], atol=1e-9, rtol=0
            )
        for attr in ("scene", "config"):
            require(
                json.loads(h.attrs[attr]) == json.loads(reference.attrs[attr]),
                f"Bad {attr}",
            )
        np.testing.assert_array_equal(h["phase"][:], reference["phase"][:])
    result = predict(path, replay, render=False)
    for key in ("checks", "success", "frames", "seed", "reason"):
        require(result[key] == summary[key], f"Unexpected Panda {key}")
    for key in ("peak_force", "max_lift", "goal_error", "duration", "final_speed"):
        np.testing.assert_allclose(summary[key], result[key], atol=1e-6, rtol=1e-6)
    with h5py.File(replay, "r") as ref:
        for key in (
            "time",
            "sim_qpos",
            "sim_qvel",
            "qpos",
            "qvel",
            "objects",
            "links",
            "tcp",
            "wrist_pose",
            "action",
            "phase",
            "goal_contact",
            "force",
            "tactile",
        ):
            np.testing.assert_allclose(
                h[key][:],
                ref[key][:],
                atol=1e-6,
                rtol=1e-6,
                equal_nan=False,
                err_msg=key,
            )
        dq = float(np.abs(h["sim_qpos"][:] - ref["sim_qpos"][:]).max())
        dv = float(np.abs(h["sim_qvel"][:] - ref["sim_qvel"][:]).max())
    touch = h["tactile"][:]
    require(
        touch.shape == (result["frames"], 2, 16, 16) and touch.min() >= 0,
        "Invalid tactile",
    )
    np.testing.assert_allclose(
        touch.sum(axis=(2, 3)), h["force"][:], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        touch * (256000.0 / (17 * 18)), h["pressure_kpa"][:], atol=1e-5
    )
    return {"max_qpos_delta": dq, "max_qvel_delta": dv}


def check_pair(data):
    with (
        h5py.File(data / "00-panda-standard-0.h5", "r") as a,
        h5py.File(data / "01-panda-open-0.h5", "r") as b,
    ):
        for key in (
            "sim_qpos",
            "sim_qvel",
            "rgb",
            "wrist_rgb",
            "depth",
            "segmentation",
        ):
            np.testing.assert_array_equal(a[key][0], b[key][0])
        np.testing.assert_array_equal(a["sim_ctrl"][:, :7], b["sim_ctrl"][:, :7])
        np.testing.assert_array_equal(a["phase"][:], b["phase"][:])
        require(
            (b["sim_ctrl"][:, 7:] == 0.039).all() and a["sim_ctrl"][:, 7:].min() < 0.03,
            "Expected an open-jaw negative matched to a grasp",
        )
        require(
            a["force"][:].max() > 0.2 and not b["force"][:].any(),
            "Unexpected contact pair",
        )


def check(root, sandbox):
    rows, reports = [], {}
    data = root / "data"
    require(
        {p.name for p in data.iterdir()} == {p[0] for p in recipes()},
        "Unexpected data files",
    )
    check_pair(data)
    for name, kind, cfg in recipes():
        panda = kind in ("panda", "open")
        path = data / name
        with h5py.File(path, "r") as h:
            check_metadata(h)
            config = json.loads(h.attrs["config"])
            s = json.loads(h.attrs["summary"])
            require(s["seed"] == cfg["seed"] == config["seed"], "Incorrect seed")
            require(
                s["success"] == (kind != "open") == all(s["checks"].values()),
                "Bad outcome",
            )
            require(
                ("prediction" in h.attrs) == (kind == "open"), "Wrong recording mode"
            )
            require(s["fps"] == 20, "Expected 20 Hz")
            n = s["frames"]
            np.testing.assert_allclose(h["time"][:], np.arange(n) / 20, atol=1e-6)
            w, height = check_images(h, n, panda)
            if panda:
                result = check_panda(path, h, cfg, sandbox)
            else:
                require(config["kind"] == kind, "Robot mismatch")
                result = robots_lab.verify(path)
            row = {
                "episode_id": len(rows),
                "robot": "Panda" if panda else s["robot"],
                "seed": cfg["seed"],
                "task": config["prompt"],
                "room": cfg.get("room", ""),
                "controller": "keep_open" if kind == "open" else cfg.get("grip", kind),
                "success": s["success"],
                "reason": s["reason"],
                "frames": n,
                "duration_s": s["duration"],
                "fps": s["fps"],
                "width": w,
                "height": height,
                "actions": h["action"].shape[1],
                "tactile": panda,
                "schema": h.attrs["schema"],
                "file": f"data/{name}",
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            rows.append(row)
            reports[name] = {
                "outcome": s,
                "verification": {
                    "passed": True,
                    "max_qpos_delta": result["max_qpos_delta"],
                    "max_qvel_delta": result["max_qvel_delta"],
                },
            }
        print(f"Verified {name}  success={s['success']}", flush=True)
    return rows, reports


def contact_sheet(root, rows):
    """One recorded RGB frame per episode, in index order. No outside assets."""
    board = np.full((3 * 240 + 8, 4 * 320 + 12, 3), 249, np.uint8)
    for row in rows:
        with h5py.File(root / row["file"], "r") as h:
            if row["tactile"]:
                ids = np.flatnonzero(h["phase"][:] == 4)
                tile = h["rgb"][ids[len(ids) // 2]].repeat(2, axis=0).repeat(2, axis=1)
            else:
                tile = h["rgb"][row["frames"] // 2]
            i, j = divmod(row["episode_id"], 4)
            board[i * 244 : i * 244 + 240, j * 324 : j * 324 + 320] = tile
    Image.fromarray(board).save(root / "preview.png")


NOTICE = """# Robot asset notices

Kinetic's original code and accompanying documentation use the [MIT license](LICENSE).
Keep both upstream Apache 2.0 license texts and this notice with the recordings.

## Franka Emika Panda

[MuJoCo Menagerie, Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda)
derives from the Franka ROS model. [Bundled terms](licenses/Panda-APACHE-2.0.txt).
Kinetic uses the original model and meshes and changes the in-memory scene to add
a tool center, replace the pads, tune the servos, compensate gravity and control
the two fingers separately. These episodes include rendered views and recorded
measurements. The Panda meshes remain in the source project.

## SO-101

[MuJoCo Menagerie, RobotStudio SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101)
provides the MJCF and meshes under [Apache 2.0](licenses/SO101-APACHE-2.0.txt).
Episode 09 embeds the unmodified STL assets, their licensing terms and a modified
scene description. The scene adds two spring-loaded switches, the work surface,
lights and an external camera, and adjusts integration and solver settings.

The rover and biped use procedural geometry. The simulator and Python libraries
are installed separately. The package contains no recorded hardware or human data.
"""

LOADER = '''"""Open one local episode with h5py. Use the returned file as a context manager."""
from pathlib import Path
import csv
import hashlib
import json

import h5py

ROOT = Path(__file__).resolve().parent


def episode(index, verify=True):
    """Open the numbered HDF5 episode, checking its SHA-256 digest by default."""
    with (ROOT / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = {int(r["episode_id"]): r for r in csv.DictReader(stream)}
    row = rows[index]
    path = ROOT / row["file"]
    if path.parent != ROOT / "data" or path.suffix != ".h5":
        raise ValueError("Invalid episode filename")
    if verify:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("Episode checksum mismatch")
    return h5py.File(path, "r")


if __name__ == "__main__":
    for i in range(12):
        with episode(i) as h:
            s = json.loads(h.attrs["summary"])
            label = "pass" if s["success"] else "fail"
            print(f"{i:02d}  seed {s['seed']:3d}  {s['frames']:3d} frames  {label}")
'''


def card(rows, reports):
    lines = []
    for row in rows:
        controller = row["controller"].replace("_", " ")
        label = "Pass" if row["success"] else "**Fail**"
        name = row["file"].split("/")[-1]
        lines.append(
            f"| [{row['episode_id']:02d}]({row['file']}) | {row['robot']} | {row['seed']} "
            f"| {row['room'] or '—'} | {controller} | {row['task']} "
            f"| {reports[name]['outcome']['frames']} | {label} |"
        )
    table = "\n".join(lines)
    success = reports["00-panda-standard-0.h5"]["outcome"]
    negative = reports["01-panda-open-0.h5"]["outcome"]
    frames = sum(row["frames"] for row in rows)
    seconds = sum(row["duration_s"] for row in rows)
    size = sum(row["bytes"] for row in rows) / 1e6
    return f"""---
pretty_name: Kinetic Episodes
language:
- en
license:
- mit
- apache-2.0
task_categories:
- robotics
size_categories:
- n<1K
tags:
- robotics
- simulation
- mujoco
- rgbd
- tactile
- manipulation
configs:
- config_name: default
  data_files:
  - split: examples
    path: summary.csv
---

<p align="center">
  <a href="https://rizamohamed.com/kinetic/"><img src="kinetic.png" width="94" alt="Kinetic"></a>
</p>
<h1 align="center">kinetic episodes</h1>
<p align="center">Compare a successful grasp with a failed one, sample by sample.</p>
<p align="center">
  <a href="https://rizamohamed.com/kinetic/">website</a> ·
  <a href="https://huggingface.co/spaces/rizamohamed/kinetic">studio</a> ·
  <a href="https://rizamohamed.com/kinetic/docs/">docs</a> ·
  <a href="https://huggingface.co/collections/rizamohamed/kinetic-6b24057713635b33e9981ee6">models</a> ·
  <a href="https://github.com/rizamohamedt/kinetic">github</a>
</p>

[**Read two episodes**](#read-the-matched-pair) · [Replay the grasp](https://rizamohamed.com/kinetic/) · [Run the trained gripper](https://huggingface.co/rizamohamed/kinetic-rl)

The first two recordings start from the same physical state and use identical arm commands. In episode 00 the Panda lifts the red mug {1000 * success["max_lift"]:.0f} mm. In episode 01 the gripper holds each jaw target 39 mm from the centerline, leaving a 78 mm opening. The fingers register no contact and the mug stays {1000 * negative["goal_error"]:.0f} mm from the bowl center.

![Twelve simulation frames in episode order, from the two red mug trials to the biped reaching for a target](preview.png)

Each tile shows the middle of the transfer phase for the Panda or the middle sample for the other robots. The Panda pixels are doubled for display.

## Recordings

The {size:.1f} MB of HDF5 files contain **{frames:,} samples at 20 Hz** across {seconds:.2f} seconds. Each includes an external RGB-D stream, a second RGB camera on the robot, actuator commands, measured state, phase labels and a task outcome. Nine Panda recordings add segmentation, forces and two 16 × 16 tactile maps per sample.

| HDF5 | Robot | Seed | Room | Controller | Task | Samples | Result |
|---|---|---:|---|---|---|---:|---|
{table}

The Hub preview indexes [one CSV row per episode](summary.csv) in the `examples` split. Use the corresponding HDF5 file for synchronized observations. The two seed-0 episodes share a scene. Keep them together if you partition the collection.

## Read the matched pair

With Python 3.12, download just two HDF5 files, the loader and the index. All other episodes can be read independently.

```sh
python -m pip install -U huggingface_hub
hf download rizamohamed/kinetic-episodes \\
  load.py summary.csv data/00-panda-standard-0.h5 data/01-panda-open-0.h5 \\
  --repo-type dataset --local-dir episodes
cd episodes
python -m pip install h5py
```

[The loader](load.py) checks the file digest before opening it with h5py. It reads individual samples lazily.

```python
import json
from load import episode

for i in (0, 1):
    with episode(i) as h:
        result = json.loads(h.attrs["summary"])
        j = len(h["time"]) // 2
        rgb, z = h["rgb"][j], h["depth"][j]
        left, right = h["tactile"][j].sum(axis=(1, 2))
        print(i, result["success"], result["max_lift"], left, right)
```

To read a file directly, use `with h5py.File(path, "r") as h`. The JSON root attributes `config`, `scene` and `summary` give the seed, task, calibration or actuator conventions and measured outcome. Episode 01 keeps the original planner configuration. Its `prediction` attribute and the index identify the intervention.

## Sensor and action conventions

| Field | Interpretation |
|---|---|
| `rgb`, `depth` | External RGB uint8 and optical-axis depth in metres, float32. Sizes are 160 × 120 for Panda and 320 × 240 for the other robots. Array order is time, height, width, then RGB channels where present. |
| `time`, `phase` | Seconds since start and integer phase index. Decode phase names from `phase.attrs["names"]`. |
| `qpos`, `qvel`, `action` | Measured joint state and the command endpoint for the next 50 ms. The final action holds the last target. Action dimensions differ by robot. |
| Panda `wrist_rgb`, `segmentation` | Wrist view and external instance IDs. The scene stores the two cameras' intrinsics. `wrist_pose`, `tcp`, `objects` and `links` use world XYZ followed by XYZW quaternions. |
| Panda `sim_ctrl`, `sim_qpos`, `sim_qvel` | Full-precision commands and simulator states. Seven joint angles in radians and two finger targets in metres ramp over 30 physics steps. |
| Panda `tactile`, `force`, `pressure_kpa` | Left and right normal loads on the target in newtons. Each pad spreads its solver contacts over a grid. Summing a grid recovers the finger load. Pressure divides by nominal cell area. |
| Other robots `robot_rgb`, `camera_to_world`, `intrinsics` | Onboard camera plus optical calibration in external, onboard order. Camera axes point right, down and forward. Free-body states use MuJoCo WXYZ quaternions. |
| Other robots `ctrl`, `disturbance` | Applied controls and external wrench. Arm and biped position targets ramp over 25 physics steps. Rover wheel velocity targets hold. Episode 11 records the torso push. |

## Verification and limits

All twelve recordings passed replay and stream checks. Eleven passed the task criteria. The Panda must grasp, lift, place, release and settle the object. The other controllers press two switches, park after clearing an obstacle, or reach two targets while balancing. [Per-task checks](summary.json) include the failed criteria and maximum absolute position and velocity replay errors.

These are selected scripted demonstrations using privileged simulator state. They cannot estimate a policy's success rate on unseen tasks. Contact maps are synthesized from solver forces. Depth precision depends on the graphics backend, and the far clip plane can represent the background. Replay checks use the same simulator and do not validate real hardware.

The [Files tab](https://huggingface.co/datasets/rizamohamed/kinetic-episodes/tree/main) includes all twelve recordings, the [Python loader](load.py), the [episode index](summary.csv) and the [replay report](summary.json). After downloading the full dataset, run `python load.py` in its root folder to check each recording against its SHA-256 digest and print the saved outcomes. This command reads the recordings without rerunning the simulator. The [manifest](manifest.json) lists the SHA-256 digests of all packaged files except itself.

## Licenses

Kinetic's original code and accompanying documentation use the [MIT license](LICENSE). The Panda and SO-101 model assets retain their [Apache 2.0 terms and notices](NOTICE.md). The SO-101 episode contains the corresponding meshes and modified scene. Keep both asset notices with copies.
"""


def hashes(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "manifest.json"
    }


def write_json(path, value):
    path.write_text(
        json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def check_manifest(root):
    actual = hashes(root)
    require(
        actual == json.loads((root / "manifest.json").read_text()),
        "Package checksum mismatch",
    )
    return actual


def package(root, rows, reports):
    (root / "licenses").mkdir(exist_ok=True)
    for src, target in (
        ("studio_engine/panda/LICENSE", "licenses/Panda-APACHE-2.0.txt"),
        ("robots_lab/so101/LICENSE", "licenses/SO101-APACHE-2.0.txt"),
        ("LICENSE", "LICENSE"),
        ("web/kinetic.png", "kinetic.png"),
    ):
        shutil.copyfile(ROOT / src, root / target)
    (root / "NOTICE.md").write_text(NOTICE, encoding="utf-8")
    (root / "load.py").write_text(LOADER, encoding="utf-8")
    (root / "README.md").write_text(card(rows, reports), encoding="utf-8")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        root / "summary.json",
        {
            "episodes": len(rows),
            "verified": len(reports),
            "successes": sum(r["success"] for r in rows),
            "frames": sum(r["frames"] for r in rows),
            "duration_s": round(sum(r["duration_s"] for r in rows), 2),
            "hdf5_bytes": sum(r["bytes"] for r in rows),
            "recordings": reports,
        },
    )
    contact_sheet(root, rows)
    write_json(root / "manifest.json", hashes(root))
    check_manifest(root)


def verify_index(root, rows):
    with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    require(saved == [{k: str(v) for k, v in r.items()} for r in rows], "Index changed")
    info = json.loads((root / "summary.json").read_text())
    require(info["episodes"] == len(rows) == info["verified"], "Invalid episode count")
    require(
        info["successes"] == sum(row["success"] for row in rows), "Invalid task count"
    )
    for row in rows:
        ref = info["recordings"][Path(row["file"]).name]
        with h5py.File(root / row["file"], "r") as h:
            require(
                ref["outcome"] == json.loads(h.attrs["summary"]), "Outcome mismatch"
            )


def refresh_card(root):
    """Recreate the card from a verified local release without rendering or replay."""
    manifest = check_manifest(root)
    with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("episode_id", "frames", "bytes"):
            row[key] = int(row[key])
        row["duration_s"] = float(row["duration_s"])
        require(row["success"] in {"True", "False"}, "Invalid success label")
        row["success"] = row["success"] == "True"
    verify_index(root, rows)
    reports = json.loads((root / "summary.json").read_text())["recordings"]
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        readme = stage / "README.md"
        readme.write_text(card(rows, reports), encoding="utf-8")
        mark = stage / "kinetic.png"
        shutil.copyfile(ROOT / "web/kinetic.png", mark)
        manifest[mark.name] = digest(mark)
        manifest["README.md"] = digest(readme)
        write_json(stage / "manifest.json", manifest)
        mark.replace(root / mark.name)
        readme.replace(root / "README.md")
        (stage / "manifest.json").replace(root / "manifest.json")
    check_manifest(root)
    return manifest["README.md"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="Check an existing local build"
    )
    mode.add_argument(
        "--card-only", action="store_true",
        help="Refresh the card, logo and their manifest digests from the existing release",
    )
    args = parser.parse_args()
    if args.card_only:
        if not (OUT / "manifest.json").is_file():
            parser.error("No packaged episodes found for --card-only.")
        print("Verified package and refreshed README.md, SHA-256", refresh_card(OUT))
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        sandbox = Path(tmp)
        # Keep graphics-driver logs and replay scratch files out of the release.
        with chdir(sandbox):
            if args.verify:
                check_manifest(OUT)
                rows, _ = check(OUT, sandbox)
                verify_index(OUT, rows)
            else:
                if OUT.exists():
                    parser.error(
                        "A local release exists. Use --verify or move it before rebuilding."
                    )
                root = sandbox / "release"
                render(root)
                rows, reports = check(root, sandbox)
                package(root, rows, reports)
                verify_index(root, rows)
                root.rename(OUT)
    print(
        f"{len(rows)} recordings verified, {sum(r['success'] for r in rows)} task successes."
    )


if __name__ == "__main__":
    main()
