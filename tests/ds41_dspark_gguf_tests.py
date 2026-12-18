"""Byte-level DSpark conversion checks without checkpoint assets."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ds41_dspark_gguf import Q8, encode, mxfp4


class DSparkConversion(unittest.TestCase):
    def test_mxfp4_column_order(self):
        codes = np.arange(64, dtype="u1").reshape(2, 32)
        scales = np.array([[122, 123], [124, 125]], dtype="u1")
        blocks = mxfp4(codes, scales)
        np.testing.assert_array_equal(blocks[:, 0], scales.ravel())
        decoded = np.concatenate((blocks[:, 1:] & 15, blocks[:, 1:] >> 4), axis=1)
        expected = np.stack((codes & 15, codes >> 4), axis=-1)
        np.testing.assert_array_equal(decoded, expected.reshape(-1, 32))

    def test_q8_tiles_and_zero(self):
        codes = np.zeros((288, 64), dtype="u1")
        codes[:, :4] = [0x38, 0xB8, 0x30, 0xB0]  # 1, -1, 0.5, -0.5
        scales = np.full((9, 2), 127, dtype="u1")
        scales[-1, 0] = 128
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture"
            path.write_bytes(codes.tobytes() + scales.tobytes())
            tensors = {
                "x.weight": (path, 0, codes.size, "F8_E4M3", codes.shape),
                "x.scale": (path, codes.size, scales.size, "F8_E8M0", scales.shape),
            }
            out = io.BytesIO()
            encode(out, tensors, "x.weight", Q8)
        blocks = np.frombuffer(out.getvalue(), dtype=[("d", "<f2"), ("q", "i1", 32)]).reshape(288, 2)
        np.testing.assert_array_equal(blocks["q"][0, 0, :4], [127, -127, 64, -64])
        np.testing.assert_array_equal(blocks["d"][:256, 0], np.float16(1 / 127))
        np.testing.assert_array_equal(blocks["d"][256:, 0], np.float16(2 / 127))
        self.assertFalse(blocks["q"][:, 1].any())
        self.assertFalse(blocks["d"][:, 1].any())

    def test_reject_invalid_scale_grid(self):
        with self.assertRaises(ValueError):
            mxfp4(np.zeros((2, 16), "u1"), np.zeros((1, 2), "u1"))


if __name__ == "__main__":
    unittest.main()
