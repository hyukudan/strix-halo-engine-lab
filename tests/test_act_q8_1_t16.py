"""CPU float32 model of the packed T16 epilogue in act_q8_1.cuh."""
import numpy as np


def test_packed_t16():
    rng = np.random.default_rng(32)
    lanes = np.arange(32)
    x = rng.integers(0, 2**32, (4096, 32, 16), dtype=np.uint32).view(np.float32)
    x[0] = -0.0
    x[1] = np.resize(np.array([1e20, 1, -1e20, -1], np.float32), (32, 1))
    x[2] = np.inf
    x[2, 16:] = -np.inf
    with np.errstate(invalid="ignore", over="ignore"):
        serial = packed = x
        for offset in (16, 8, 4, 2, 1):
            serial = serial + serial[:, lanes ^ offset]
        for offset in (16, 8, 4, 2):
            lo, hi = np.split(packed, 2, axis=2)
            upper = (lanes[:, None] & offset) != 0
            peer = np.where(upper, lo, hi)[:, lanes ^ offset]
            packed = np.where(upper, peer + hi, lo + peer)
        result = (packed + packed[:, lanes ^ 1])[:, ::2, 0]
    np.testing.assert_array_equal(result.view(np.uint32), serial[:, 0].view(np.uint32))


if __name__ == "__main__":
    test_packed_t16()
    print("PASS: 65536 bitwise T16 sums")
