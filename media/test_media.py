"""Offline tests. No model or card access."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from .__main__ import encode, parse_args, video_hashes


class MediaTests(unittest.TestCase):
    def test_invalid_inputs(self):
        for extra in (["--width", "127"], ["--frames", "33"], ["--fps", "0"],
                      ["--device", "cpu", "--cache-mb", "24"]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(["video", "--output", "new.mp4", "--prompt", "sky", *extra])

    def test_mp4_and_png(self):
        frames = [Image.new("RGB", (72, 80), c) for c in ("red", "green", "blue")]
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / "test.mp4"
            encode(frames, video, 5)
            self.assertEqual(len(set(video_hashes(video, (72, 80), 5))), 3)
            with self.assertRaises(RuntimeError):
                encode([frames[0]] * 3, Path(d) / "static.mp4", 5)
            image = Path(d) / "test.png"
            encode([frames[0]], image, None)
            with self.assertRaises(FileExistsError):
                encode([frames[1]], image, None)
            with Image.open(image) as img:
                self.assertEqual(img.getpixel((0, 0)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
