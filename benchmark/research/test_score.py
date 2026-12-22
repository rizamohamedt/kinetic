"""Small input-boundary tests for the two scoring paths."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import score
from test_real3 import scene


class ScoreTests(unittest.TestCase):
    def test_routing_uses_initial_pose_only(self):
        start, cam, K = scene()
        renderer = Mock()
        with patch.object(score.real3, "predict", return_value=[start]) as real:
            score.predict(start, cam, K, renderer)
            real.assert_called_once_with(start, cam, K)
            renderer.predict.assert_not_called()
            cam[:, 2, 3] += 1
            score.predict(start, cam, K, renderer)
            renderer.predict.assert_called_once_with(start, cam, K, workers=1)
            self.assertEqual(real.call_count, 1)

    def test_raw_loader_and_checksums(self):
        import revisit

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            video = folder / "001.mp4"
            camera = video.with_suffix(".npz")
            video.write_bytes(b"video")
            camera.write_bytes(b"camera")
            item = (video.name, "", score.digest(video))
            checks = {camera.name: score.digest(camera)}
            packet = dict(zip(("rgb", "cam", "K"), scene()))
            with (
                patch.object(score.prepare, "load", return_value=packet) as load,
                patch.object(revisit, "load", return_value=1) as returns,
            ):
                result = score.load(None, folder, item, checks)
                self.assertIs(result[0], packet["rgb"])
                self.assertEqual(result[-1], 1)
                load.assert_called_once_with(video)
                returns.assert_called_once_with(video)
                camera.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "camera file digest"):
                    score.load(None, folder, item, checks)
                video.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "raw file digest"):
                    score.load(None, folder, item, checks)

    def test_return_targets_and_first_frame(self):
        image, cam, K = scene()
        truth = np.broadcast_to(image, (81, *image.shape)).copy()
        truth[1:] = 0
        ret = np.stack([image, np.zeros_like(image)])
        with (
            patch.object(score, "load", return_value=(truth, cam, K, ret)),
            patch.object(
                score,
                "predict",
                return_value=np.broadcast_to(image, truth.shape).copy(),
            ) as render,
        ):
            _, _, rows = score.score(("001.mp4", "", ""), None, None, None, {})
            source = render.call_args.args[0]
            self.assertEqual(source.shape, (128, 128, 3))
            self.assertFalse(np.shares_memory(source, truth))
            np.testing.assert_array_equal(source, image)
            self.assertTrue(all(r[-1] == "" for r in rows[:-2]))
            self.assertEqual(rows[-2][-1], 99.0)
            self.assertLess(rows[-1][-1], 99.0)
            self.assertEqual(rows[-1][-1], rows[-1][-2])


if __name__ == "__main__":
    unittest.main()
