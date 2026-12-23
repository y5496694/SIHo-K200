"""CPU-only tests. The optional model check reads headers and a tiny head sample."""
import io
import struct
import tempfile
import unittest
from pathlib import Path

import requantize as q
import numpy as np


class Requantize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = q.load()

    def test_known_scale(self):
        # All ql, qh bits clear -> each Q6_K integer is -32.
        # With d = 1/256 and scales = 1, the exact result is -1/8.
        raw = bytes(192) + bytes([1] * 16) + struct.pack("<e", 1 / 256)
        out, x, y = q.requantize(self.lib, raw)
        self.assertEqual(out.tobytes(), (struct.pack("<e", 1 / 64) + bytes(16)) * 8)
        np.testing.assert_array_equal(x, np.full(256, -1 / 8))
        np.testing.assert_array_equal(x, y)

    def test_random_block_packing(self):
        raw = np.random.default_rng(0).integers(0, 256, (7, 210), dtype=np.uint8)
        raw[:, -2:] = list(struct.pack("<e", 1 / 8192))
        out, x, y = q.requantize(self.lib, raw.tobytes())
        # Independently unpack Q6_K bit planes and signed group scales.
        low = raw[:, :128].reshape(-1, 64)
        low = np.concatenate([low & 15, low >> 4], axis=1)
        high = raw[:, 128:192].reshape(-1, 32)
        high = np.concatenate([(high >> n) & 3 for n in (0, 2, 4, 6)], axis=1)
        levels = ((high << 4) | low).astype(np.float32).reshape(-1, 16, 16) - 32
        scales = raw[:, 192:208].view(np.int8)
        np.testing.assert_array_equal(x, (levels * scales[:, :, None] / 8192).ravel())
        # Low and high nibbles of Q4_0 correspond to consecutive half-blocks.
        packed = out.reshape(-1, 18)
        d = packed[:, :2].copy().view("<f2").astype(np.float32)
        nib = packed[:, 2:]
        vals = np.concatenate([nib & 15, nib >> 4], axis=1).astype(np.float32)
        np.testing.assert_array_equal(y, ((vals - 8) * d).ravel())
        self.assertLess(np.linalg.norm(x - y) / np.linalg.norm(x), 0.2)

    def test_reject_bad_input(self):
        for bad in (bytes(209), bytes(208) + struct.pack("<e", float("nan"))):
            with self.assertRaises(ValueError):
                q.requantize(self.lib, bad)
        with self.assertRaises(ValueError):
            q.convert_head(self.lib, io.BytesIO(bytes(q.OLD_ROW - 1)), io.BytesIO(), rows=1)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=q.HERE) as folder:
            dst = Path(folder) / "model"
            dst.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                q.convert(self.lib, dst, dst)
            self.assertEqual(dst.read_bytes(), b"keep")

    @unittest.skipUnless(q.SOURCE.exists() and q.DEST.exists(), "requires local GGUF pair")
    def test_model(self):
        header = q.header(self.lib, q.SOURCE, True)
        self.assertEqual(header, q.header(self.lib, q.DEST, False))
        with q.SOURCE.open("rb") as a, q.DEST.open("rb") as b:
            for row in (0, q.ROWS // 2, q.ROWS - 1):
                a.seek(len(header) + row * q.OLD_ROW)
                b.seek(len(header) + row * q.NEW_ROW)
                expected, _, _ = q.requantize(self.lib, a.read(q.OLD_ROW))
                self.assertEqual(expected.tobytes(), b.read(q.NEW_ROW))


if __name__ == "__main__":
    unittest.main()
