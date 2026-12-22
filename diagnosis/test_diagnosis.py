import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .core import diagnose
from .recordings import load, marker, paired_video


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.t = np.arange(40)
        self.x = np.zeros(40)
        self.y = self.x.copy()
        self.y[6:13] = 8

    def test_recovers(self):
        report = diagnose(self.t, self.x, self.y, 1, {"delay": self.y})
        self.assertEqual((report["start"], report["winner"]), (6, "delay"))
        self.assertLessEqual(len(report["probes"]), 6)
        self.assertEqual(
            diagnose(self.t, self.x, self.y, 1, {"a": self.y, "b": self.y})["status"],
            "ambiguous",
        )
        self.assertEqual(
            diagnose(self.t, self.x, self.y, 1, {})["status"], "unresolved"
        )

    def test_reject_tail(self):
        late = self.y.copy()
        late[-12:] = 15
        self.assertEqual(
            diagnose(
                self.t, self.x, self.y, 1, {"drift": late, "runner": self.y + 0.2}
            )["status"],
            "unresolved",
        )
        self.assertEqual(
            diagnose(self.t, self.x, np.roll(self.y, 29), 1, {})["status"], "short"
        )
        self.assertEqual(diagnose(self.t, self.x, self.x, 1, {})["status"], "clean")
        for t, y, s in [
            (self.x, self.y, 1),
            (self.t, self.y, 0),
            (self.t, self.x + np.nan, 1),
        ]:
            with self.assertRaises(ValueError):
                diagnose(t, self.x, y, s, {})

    def test_mcap(self):
        from mcap.reader import make_reader
        from mcap.writer import Writer

        source = self.root / "input.mcap"
        target = self.root / "event.mcap"
        with source.open("wb") as f:
            w = Writer(f)
            w.start()
            channel = w.register_channel("/paired", "json", 0)
            for i, v in enumerate(self.y):
                stamp = 1700000000000000007 + i * 10000000
                w.add_message(
                    channel, stamp, json.dumps({"x": 0, "y": v}).encode(), stamp
                )
            w.finish()
        t, x, y, ns = load(source, "x", "y", "/paired")
        report = diagnose(t, x, y, 1, {})
        marker(target, ns[report["start"]], report)
        with target.open("rb") as f:
            [(schema, ch, msg)] = list(make_reader(f).iter_messages())
            self.assertEqual(schema.name, "foxglove.Log")
            self.assertEqual(ch.topic, "/kinetic/diagnosis")
            self.assertEqual(msg.log_time, 1700000000060000007)

    def test_files(self):
        import h5py
        import pyarrow as pa
        import pyarrow.parquet as pq

        p = self.root / "sample.h5"
        with h5py.File(p, "w") as f:
            f.attrs["schema"] = "tabletop-1.0"
            f["time"] = self.t
            f["sim_ctrl"] = self.x
            f["qpos"] = self.y
        rows = [
            {"timestamp": i, "x": 0, "y": v, "episode_index": 1}
            for i, v in enumerate(self.y)
        ]
        p.with_suffix(".json").write_text(json.dumps(rows))
        p.with_suffix(".csv").write_text(
            "timestamp,x,y\n" + "".join(f"{i},0,{v}\n" for i, v in enumerate(self.y))
        )
        pq.write_table(pa.Table.from_pylist(rows[::-1]), p.with_suffix(".parquet"))
        for ext in (".parquet", ".json", ".csv", ".h5"):
            t, x, y, _ = load(p.with_suffix(ext), "x", "y", episode=1)
            self.assertEqual(diagnose(t, x, y, 1, {})["start"], 6)

    def test_video(self):
        import cv2

        path = self.root / "marker.avi"
        v = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 64))
        for i in range(10):
            a = np.zeros((64, 64, 3), np.uint8)
            cv2.circle(a, (i + 15, 20), 6, (0, 255, 0), -1)
            v.write(a)
        v.release()
        t, x, y, _ = paired_video(path, path)
        self.assertEqual(diagnose(t, x, y, 1, {})["status"], "clean")
        self.assertGreater(x[-1, 0] - x[0, 0], 7)

    def test_custom(self):
        from .custom import analyze

        path = self.root / "servo.xml"
        path.write_text(
            '<mujoco><worldbody><body><joint name="j"/><geom type="sphere" size=".1"/></body></worldbody><actuator><position joint="j" kp="30"/></actuator></mujoco>'
        )
        u = np.sin(self.t * 0.2)
        _, grid, _ = analyze(path, self.t * 0.02, u, self.x, 0.001)
        _, _, report = analyze(path, self.t * 0.02, u, grid["delay 3 samples"], 0.001)
        self.assertEqual(report["winner"], "delay 3 samples")

    def test_agent(self):
        from .agent import inspect_motion

        xs = self.x[:, None].tolist()
        self.assertEqual(
            inspect_motion(self.t.tolist(), xs, xs, [1])["status"], "clean"
        )


class TrackingTests(unittest.TestCase):
    def test_lag(self):
        from .signals import waveforms
        from .tracking import tracking

        cases = []
        for seed, label, t, x, y in waveforms():
            if label != "lag":
                continue
            report, _ = tracking(t, x, y, 0.01)
            cases.append(report)
            self.assertEqual(report["winner"] or report["preferred"], "lag 0.04s")
            self.assertEqual(report["screened"], "lag 0.04s")
            self.assertLess(abs(report["lag_seconds"] - 0.04), 0.001)
        self.assertEqual(len(cases), 32)
        self.assertEqual(sum(c["winner"] is not None for c in cases), 22)

    def test_no_tail_fit(self):
        from .tracking import response, tracking

        t = np.arange(200) * 0.01
        x = np.sin(t[:, None] * 6)
        y = response(t, x, 0.038)
        a, _ = tracking(t, x, y, 0.01)
        y[a["split"] :] += 2
        b, _ = tracking(t, x, y, 0.01)
        self.assertEqual(a["lag_seconds"], b["lag_seconds"])
        self.assertIsNone(b["preferred"])
        self.assertIsNone(b["winner"])

    def test_calibration(self):
        from .calibration import predict

        rng = np.random.default_rng(440)
        x = rng.normal(size=(100, 2))
        pairs = [(x.copy(), x + 0.5)]
        a = predict(pairs, x)
        np.testing.assert_allclose(a, x + 0.5)
        x[60:] += 4
        np.testing.assert_allclose(predict(pairs, x)[:60], a[:60])
        with self.assertRaises(ValueError):
            predict([], x)


class ServoTests(unittest.TestCase):
    def test_prefix(self):
        from .servo import predict

        rng = np.random.default_rng(1234)
        commands = rng.normal(size=(150, 6)).cumsum(0)
        states = commands[np.maximum(0, np.arange(90) - 4)]
        altered = states.copy()
        altered[:10] = 100
        for calibration in [None, [(commands[:90], states)]]:
            pred = predict(commands, states, 10, calibration=calibration)
            self.assertEqual(pred.shape, (60, 6))
            np.testing.assert_allclose(
                pred[:20], predict(commands[:110], altered, 10, calibration=calibration)
            )

    def test_invalid(self):
        from .servo import predict

        with self.assertRaises(ValueError):
            predict(np.zeros((16, 5)), np.zeros((12, 5)))
        with self.assertRaises(ValueError):
            predict(np.zeros((16, 6)), np.zeros((16, 6)))

    def test_contact_release(self):
        from .servo import _jaw

        x = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 12.0, 12.0, 1.0])
        y = np.full(4, 6.0)
        np.testing.assert_allclose(_jaw(x, y)[4:], [6, 10, 12, 8])
