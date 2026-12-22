"""Regression tests for tabletop dynamics and the forward-prediction experiment."""

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from . import LINKS, describe, simulate
from .predict import compare, predict


class EpisodeChecks(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="tabletop-test-")
        self.dir = Path(self.work.name)
        self.addCleanup(self.work.cleanup)

    def test_pick_types_and_goals(self):
        for j, kind in enumerate(("mug", "block", "cylinder")):
            for i, goal in enumerate(("tray", "bin", "bowl")):
                c = {
                    "seed": j * 3 + i,
                    "object": kind,
                    "goal": goal,
                    "variation": 1,
                    "distractors": (i + j) * 2 % 5,
                    "mass": 0.07 + 0.04 * j,
                    "friction": 0.65 + 0.25 * i,
                    "direction": "right_to_left" if (i + j) % 2 else "left_to_right",
                }
                with self.subTest(config=c):
                    result = simulate(c, None, render=False)
                    self.assertTrue(result["success"], result)
                    self.assertGreater(result["max_lift"], 0.1)
                    self.assertLess(result["goal_error"], 0.01)
                    self.assertGreater(min(result["peak_forces"]), 2.0)

    def test_stack_on_fixed_pedestal(self):
        for i, kind in enumerate(("block", "mug", "cylinder")):
            c = {"object": kind, "goal": "pedestal", "seed": 143 + i, "variation": 1.0}
            path = self.dir / f"{kind}.h5"
            s = simulate(c, path, render=False)
            self.assertTrue(s["success"], s)
            with h5py.File(path) as h:
                scene = json.loads(h.attrs["scene"])
                item, goal = scene["objects"][:2]
                self.assertTrue(np.all(h["goal_contact"][-5:]))
                top = goal["pose"][2] + goal["size"][2] / 2
                bottom = h["objects"][-1, 0, 2] - item["size"][2] / 2
                self.assertAlmostEqual(float(top), float(bottom), delta=0.001)
                np.testing.assert_array_equal(h["objects"][0, 1], h["objects"][-1, 1])
        opened = self.dir / "open.h5"
        failed = predict(self.dir / "block.h5", opened, keep_open=True, render=False)
        self.assertFalse(failed["success"])
        self.assertFalse(failed["checks"]["supported"])

    def test_low_friction_slip(self):
        s = simulate({"mass": 0.08, "friction": 0.01}, None, render=False)
        self.assertTrue(s["checks"]["bilateral_grasp"])
        self.assertFalse(s["success"])
        self.assertLess(s["max_lift"], 0.005)
        self.assertGreater(s["goal_error"], 0.2)

    def test_sensor_contract(self):
        episode = self.dir / "demo.h5"
        s = simulate({"wrist": True}, episode, render=False)
        self.assertTrue(s["success"])
        with h5py.File(episode, "r") as h:
            scene = json.loads(h.attrs["scene"])
            self.assertEqual(scene["links"], LINKS)
            self.assertEqual(h["links"].shape, (s["frames"], len(LINKS), 7))
            self.assertEqual(h["tactile"].shape, (s["frames"], 2, 16, 16))
            np.testing.assert_allclose(h["tactile"][:].sum(axis=(2, 3)), h["force"][:], rtol=1e-5)
            np.testing.assert_allclose(h["action"][:-1], h["sim_ctrl"][1:], atol=1e-6)
            np.testing.assert_allclose(h["force"][-4:], 0.0)
            np.testing.assert_allclose(np.diff(h["time"][:]), 1 / s["fps"], atol=1e-6)
            for k in ("links", "objects", "tcp", "wrist_pose"):
                np.testing.assert_allclose(np.linalg.norm(h[k][..., 3:], axis=-1), 1, atol=1e-6)
            for k in (0, 55, 79, -1):
                hand = h["links"][k, 8]
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, hand[[6, 3, 4, 5]].astype(float))
                wT = np.eye(4)
                wT[:3, :3] = rot.reshape(3, 3)
                wT[:3, 3] = hand[:3]
                wrist = h["wrist_pose"][k]
                expected = wT @ np.asarray(scene["wrist_camera"]["camera_to_hand"])
                mj.mju_quat2Mat(rot, wrist[[6, 3, 4, 5]].astype(float))
                np.testing.assert_allclose(rot.reshape(3, 3), expected[:3, :3], atol=1e-6)
                np.testing.assert_allclose(wrist[:3], expected[:3, 3], atol=1e-6)

    def test_forward_only_from_initial_state_and_plan(self):
        orig, reduced, replay, opened = [
            self.dir / name for name in ("source.h5", "plan.h5", "replay.h5", "open.h5")
        ]
        simulate({}, orig, render=False)
        # The input to predict has no future observations of any kind.
        with h5py.File(orig, "r") as h, h5py.File(reduced, "w") as dst:
            dst.attrs["config"] = h.attrs["config"]
            for key in ("sim_qpos", "sim_qvel"):
                dst[key] = h[key][:1]
            for key in ("sim_ctrl", "phase"):
                dst[key] = h[key][:]
        a = predict(reduced, replay, render=False)
        b = predict(reduced, opened, render=False, keep_open=True)
        self.assertTrue(a["success"])
        self.assertFalse(b["success"])
        self.assertEqual(b["peak_force"], 0.0)
        self.assertLess(b["max_lift"], 0.001)
        self.assertGreater(b["goal_error"], 0.20)
        with (
            h5py.File(orig, "r") as src,
            h5py.File(replay, "r") as replica,
            h5py.File(opened, "r") as alt,
        ):
            for k in ("objects", "sim_qpos", "sim_qvel", "force", "tactile", "links", "action"):
                np.testing.assert_array_equal(src[k][:], replica[k][:])
            np.testing.assert_array_equal(src["sim_ctrl"][:, :7], alt["sim_ctrl"][:, :7])
            np.testing.assert_allclose(alt["sim_ctrl"][:, 7:], 0.039)
        r = compare(orig, replay)
        self.assertLess(r["forecast"]["object_rmse_m"], 1e-7)
        self.assertGreater(r["frozen"]["object_rmse_m"], 0.1)
        self.assertEqual(r["frames_scored"], a["frames"] - 1)
        self.assertEqual(compare(orig, opened)["interpretation"], "counterfactual divergence")

    def test_scene_reproducibility_and_limits(self):
        self.assertEqual(describe({"seed": 12}), describe({"seed": 12}))
        self.assertNotEqual(describe({"seed": 12}), describe({"seed": 13}))
        self.assertEqual(describe({}), describe({"room": "kitchen"}))
        for c in (
            {"mass": -1},
            {"friction": 0},
            {"goal": "box"},
            {"object": "drone"},
            {"fps": 0},
            {"room": "unknown"},
        ):
            with self.assertRaises(ValueError):
                describe(c)

    def test_glb_link_names(self):
        from .robot_glb import export_robot_glb

        path = export_robot_glb(self.dir / "test.glb")
        with path.open("rb") as f:
            magic, version, size, n, chunk = struct.unpack("<4sIII4s", f.read(20))
            self.assertEqual((magic, version, chunk), (b"glTF", 2, b"JSON"))
            self.assertEqual(size, path.stat().st_size)
            doc = json.loads(f.read(n))
            self.assertEqual([n["name"] for n in doc["nodes"]], LINKS)
            self.assertTrue(all(m["primitives"] for m in doc["meshes"]))

    @unittest.skipUnless(
        os.getenv("STUDIO_TEST_RGB") == "1", "Set STUDIO_TEST_RGB=1 to exercise OpenGL"
    )
    def test_room_dressing_preserves_physics(self):
        c = {"width": 160, "height": 120, "wrist": True, "fps": 10}
        ref = self.dir / "base.h5"
        simulate(c, ref)
        with h5py.File(ref) as orig:
            for room in ("kitchen", "lab", "warehouse"):
                path = self.dir / f"{room}.h5"
                simulate({**c, "room": room}, path)
                with h5py.File(path) as alt:
                    self.assertEqual(orig.attrs["summary"], alt.attrs["summary"])
                    for name in orig:
                        if room == "kitchen" or name not in (
                            "rgb",
                            "wrist_rgb",
                            "depth",
                            "segmentation",
                        ):
                            np.testing.assert_array_equal(orig[name][:], alt[name][:])
                    if room != "kitchen":
                        for field in ("rgb", "wrist_rgb"):
                            diff = np.abs(orig[field][0].astype(float) - alt[field][0])
                            self.assertGreater(np.mean(diff), 10.0)

    @unittest.skipUnless(
        os.getenv("STUDIO_TEST_RGB") == "1", "Set STUDIO_TEST_RGB=1 to exercise OpenGL"
    )
    def test_rgb_depth_replay_and_ablation(self):
        orig, replay, opened = [self.dir / name for name in ("source.h5", "replay.h5", "open.h5")]
        c = {"width": 192, "height": 144, "wrist": True, "fps": 10}
        simulate(c, orig)
        predict(orig, replay)
        predict(orig, opened, keep_open=True)
        with h5py.File(orig) as h:
            scene = json.loads(h.attrs["scene"])
            self.assertEqual(h["wrist_rgb"].shape, h["rgb"].shape)
            self.assertTrue(np.isfinite(h["depth"][0]).all())
            self.assertTrue({1, 2, 3, 4}.issubset(np.unique(h["segmentation"][0])))
            # Backproject visible table pixels through the exported calibration.
            # Exclude table side walls and sub-pixel edges.
            cam = scene["camera"]
            yy, xx = np.mgrid[: c["height"], : c["width"]]
            dirs = np.stack((xx, yy, np.ones_like(xx)), axis=-1) @ np.linalg.inv(cam["intrinsics"]).T
            c2w = np.asarray(cam["camera_to_world"])
            world_z = (dirs @ c2w[:3, :3].T)[:, :, 2] * h["depth"][0] + c2w[2, 3]
            table = world_z[h["segmentation"][0] == 1]
            self.assertLess(np.quantile(abs(table), 0.90), 0.001)
        replay_score = compare(orig, replay)
        open_score = compare(orig, opened)
        self.assertLess(replay_score["forecast"]["rgb_rmse_8bit"], 0.1)
        self.assertLess(replay_score["forecast"]["depth_rmse_m"], 1e-4)
        self.assertGreater(open_score["forecast"]["rgb_psnr_db"], open_score["frozen"]["rgb_psnr_db"])


if __name__ == "__main__":
    unittest.main()
