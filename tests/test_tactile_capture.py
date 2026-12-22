"""End-to-end checks for the optional 100 Hz simulator contact stream."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from studio_engine import simulate
from studio_engine.world import build
from tools.tactile_capture import GROUP, capture


class TactileTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "touch.h5"

    def check_clock_and_force(self, episode):
        stream = episode[GROUP]
        config = json.loads(episode.attrs["config"])
        frame_steps = 600 // config["fps"]
        expected = np.arange(0, (len(episode["time"]) - 1) * frame_steps + 1, 6)
        self.assertEqual(stream.attrs["controller_hz"], config["fps"])
        self.assertEqual(stream.attrs["physics_hz"], 600)
        self.assertEqual(stream.attrs["sample_hz"], 100)
        self.assertEqual(stream.attrs["stride_steps"], 6)
        np.testing.assert_array_equal(stream["step"][:], expected)
        np.testing.assert_allclose(
            stream["time"][:], expected / 600, rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(np.diff(stream["time"][:]), 0.01, rtol=0, atol=1e-12)
        grids = stream["tactile"][:]
        forces = stream["force"][:]
        self.assertEqual(grids.shape, (len(expected), 2, 16, 16))
        self.assertEqual(forces.shape, (len(expected), 2))
        self.assertTrue((grids >= 0).all())
        self.assertTrue((forces.max(axis=0) > 1.0).all())
        np.testing.assert_allclose(
            grids.sum((2, 3), dtype=np.float64), forces, rtol=1e-5, atol=1e-7
        )
        shared = expected % frame_steps == 0
        rows = expected[shared] // frame_steps
        np.testing.assert_array_equal(forces[shared], episode["force"][:][rows])
        np.testing.assert_array_equal(grids[shared], episode["tactile"][:][rows])

    def test_unchanged_standard_episode_and_true_substep_load(self):
        plain = self.path.with_name("plain.h5")
        simulate({}, plain, render=False)
        report = capture({}, self.path)
        self.assertEqual((report["samples"], report["controller_frames"]), (841, 169))
        self.assertTrue(report["success"])
        with h5py.File(plain) as reference, h5py.File(self.path) as episode:
            self.assertEqual(set(episode), set(reference) | {GROUP})
            self.assertEqual(episode.attrs["summary"], reference.attrs["summary"])
            for key in reference:
                np.testing.assert_array_equal(
                    episode[key][:], reference[key][:], err_msg=key
                )
            self.check_clock_and_force(episode)

            # At 2.21 s, the jaws have just made contact. Independently step
            # to the exact state and sum the raw MuJoCo normal components.
            scene = json.loads(reference.attrs["scene"])
            config = json.loads(reference.attrs["config"])
            model, nsub = build(config, scene, render=False)
            data = mj.MjData(model)
            commands = reference["sim_ctrl"][:]
            data.qpos[:9] = commands[0]
            data.ctrl[:] = commands[0]
            mj.mj_forward(model, data)
            for step in range(1, 1327):
                frame, k = divmod(step - 1, nsub)
                delta = (commands[frame + 1] - commands[frame]) / nsub
                data.ctrl[:] = commands[frame] + (k + 1) * delta
                mj.mj_step(model, data)
                if step % nsub == 0:
                    mj.mj_forward(model, data)
            mj.mj_forward(model, data)
            self.assertAlmostEqual(data.time, 2.21)
            target = model.body("object").id
            raw = np.zeros(2)
            wrench = np.empty(6)
            for i, contact in enumerate(data.contact):
                pair = set(model.geom_bodyid[contact.geom])
                for j, pad in enumerate(("left_finger", "right_finger")):
                    if pair == {target, model.body(pad).id}:
                        mj.mj_contactForce(model, data, i, wrench)
                        raw[j] += max(0, wrench[0])
            recorded = episode[GROUP]["force"][221]
            np.testing.assert_allclose(recorded, raw, rtol=1e-5)
            linear = 0.8 * reference["force"][44] + 0.2 * reference["force"][45]
            self.assertTrue((np.abs(recorded - linear) > 0.1).all())

    def test_non_aligned_controller_rate(self):
        report = capture({"fps": 30, "grip": "firm"}, self.path)
        self.assertEqual(report["samples"], 1117)
        with h5py.File(self.path) as episode:
            self.check_clock_and_force(episode)
            # 11.166... s does not land on a 100 Hz tick.
            self.assertLess(episode[GROUP]["time"][-1], report["duration_s"])

    def test_reject_inexact_rate_and_preserve_existing_files(self):
        with self.assertRaisesRegex(ValueError, "100 Hz"):
            capture({"fps": 17}, self.path)
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            capture({}, self.path)
        self.assertEqual(self.path.read_bytes(), b"existing")
