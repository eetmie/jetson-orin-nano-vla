"""tools/extract_frames.py: LeRobot video frames for `--obs frames:DIR`."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from bench.obs import make_obs
from tools import extract_frames


def make_video_dataset(root: Path, frames: int = 10) -> Path:
    """A minimal LeRobot v2.x layout: meta/info.json + one episode mp4."""
    import cv2

    camera = "observation.images.cam"
    video = root / "videos" / "chunk-000" / camera / "episode_000000.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    if not writer.isOpened():
        raise unittest.SkipTest("OpenCV cannot write mp4v on this machine")
    for i in range(frames):
        writer.write(np.full((24, 32, 3), i * 20, dtype=np.uint8))
    writer.release()
    (root / "meta").mkdir()
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v2.1",
        "fps": 10,
        "total_episodes": 1,
        "chunks_size": 1000,
        "features": {
            camera: {"dtype": "video", "shape": [3, 24, 32]},
            "observation.state": {"dtype": "float32", "shape": [6]},
        },
    }))
    return root


class ExtractFramesTests(unittest.TestCase):
    def test_selected_indices(self):
        self.assertEqual(extract_frames.selected_indices(10, 1, 2, 3), [1, 3, 5])
        self.assertEqual(extract_frames.selected_indices(5, 0, 1, None), [0, 1, 2, 3, 4])

    def test_camera_defaults_to_observation_images(self):
        info = {"features": {
            "observation.state": {"dtype": "float32"},
            "observation.images.top": {"dtype": "video"},
            "observation.images.wrist": {"dtype": "image"},
        }}
        self.assertEqual(extract_frames.choose_camera(info, None)[0],
                         "observation.images.top")
        self.assertEqual(extract_frames.choose_camera(info, "observation.images.wrist")[0],
                         "observation.images.wrist")
        with self.assertRaises(SystemExit):
            extract_frames.choose_camera(info, "observation.images.missing")

    def test_extracts_strided_frames_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_video_dataset(Path(directory) / "dataset")
            out = Path(directory) / "frames"
            with redirect_stdout(io.StringIO()):
                code = extract_frames.main([
                    str(dataset), "--out", str(out),
                    "--start", "1", "--stride", "2", "--limit", "3",
                ])
            self.assertEqual(code, 0)
            frames = sorted(p.name for p in out.iterdir() if p.suffix == ".png")
            self.assertEqual(frames, ["frame_000000.png", "frame_000001.png", "frame_000002.png"])
            manifest = json.loads((out / "frames.json").read_text())
            self.assertEqual(manifest["camera"], "observation.images.cam")
            self.assertEqual(manifest["feature_dtype"], "video")
            self.assertEqual(manifest["episode"], 0)
            self.assertEqual(manifest["stride"], 2)
            self.assertEqual([f["source_frame"] for f in manifest["frames"]], [1, 3, 5])

            # The directory is directly usable by the benchmark's observation source.
            obs = make_obs(f"frames:{out}", "pick", chunk_size=2, state_dim=3,
                           seed=7, n_views=1)
            observation = obs[0]
            self.assertEqual(observation.images[0].shape, (24, 32, 3))
            self.assertEqual(len(obs.files), 3)
            self.assertEqual(obs.describe()["n_files"], 3)

    def test_refuses_existing_frames_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = make_video_dataset(Path(directory) / "dataset")
            out = Path(directory) / "frames"
            with redirect_stdout(io.StringIO()):
                extract_frames.main([str(dataset), "--out", str(out), "--limit", "1"])
            with self.assertRaises(SystemExit) as raised:
                extract_frames.main([str(dataset), "--out", str(out), "--limit", "1"])
            self.assertIn("--overwrite", str(raised.exception))
            with redirect_stdout(io.StringIO()):
                extract_frames.main([str(dataset), "--out", str(out),
                                     "--limit", "2", "--overwrite"])
            frames = sorted(p.name for p in out.iterdir() if p.suffix == ".png")
            self.assertEqual(frames, ["frame_000000.png", "frame_000001.png"])

    def test_missing_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit) as raised:
                extract_frames.main([directory, "--out", str(Path(directory) / "out")])
            self.assertIn("meta/info.json", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
