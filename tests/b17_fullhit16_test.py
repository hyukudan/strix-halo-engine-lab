"""CPU oracle for B17 full-hit slot admission, accumulation and packed stores."""
import ctypes
import ctypes.util
import os
import random
import struct
import unittest


libm = ctypes.CDLL("ucrtbase" if os.name == "nt" else ctypes.util.find_library("m"))
fmaf = libm.fmaf
fmaf.argtypes = [ctypes.c_float] * 3
fmaf.restype = ctypes.c_float


def fp32(x):
    return ctypes.c_float(x).value


def serial(a):
    for offset in (16, 8, 4, 2, 1):
        a = [fp32(a[i] + a[i + offset]) for i in range(offset)]
    return a[0]


def packed(sums):
    # Simulate the outgoing shuffle operand in each lane before updating any lane.
    for offset in (16, 8, 4, 2):
        half = offset // 2
        outgoing = [a[:half] if i & offset else a[half:] for i, a in enumerate(sums)]
        sums = [[fp32(outgoing[i ^ offset][t] + a[t + half]) if i & offset
                 else fp32(a[t] + outgoing[i ^ offset][t]) for t in range(half)]
                for i, a in enumerate(sums)]
    return [fp32(sums[i][0] + sums[i + 1][0]) for i in range(0, 32, 2)]


def table(ids, k):
    if ids.count(1) != 16:
        return None
    slots = [next((j for j in range(t*k, (t+1)*k) if ids[j] == 1), None) for t in range(16)]
    return None if None in slots else slots


class FullHit16(unittest.TestCase):
    def test_partial(self):
        self.assertIsNone(table([1, 0] * 15 + [0, 0], 2))
        self.assertIsNone(table([1, 0] * 14 + [1, 1, 0, 0], 2))
        self.assertIsNone(table([1, 0] * 15 + [1, 1], 2))

    def test_projection(self):
        rng = random.Random(0xB1716)
        for k in (1, 3, 8, 16):
            ids = [0] * (16*k)
            for t in range(16):
                ids[t*k + (k-1 if t == 15 else rng.randrange(k))] = 1
            slots = table(ids, k)
            mask = sum(hit << i for i, hit in enumerate(ids))
            for up in (True, False):
                expected, actual, tile = {}, {}, []
                for r in range(8):
                    # Model decoded dot integers and the product of B17/Q8 scales.
                    data = [[(fp32(rng.uniform(0.01, 2) * 2**rng.randrange(-16, 12)),
                              rng.randint(-48000, 48000)) for _ in range(96)]
                            for _ in ids]

                    def dot(row, lane):
                        acc = 0.0
                        for b in range(lane, 96, 32):
                            acc = fmaf(*data[row][b], acc)
                        return acc

                    bits = mask
                    while bits:
                        s = (bits & -bits).bit_length() - 1
                        bits &= bits - 1
                        v = serial([dot(s // k if up else s, i) for i in range(32)])
                        expected[s, r] = struct.pack("f", v)
                    tile.append(packed([[dot(t if up else slots[t], i) for t in range(16)]
                                        for i in range(32)]))
                for tid in range(128):
                    t, r = divmod(tid, 8)
                    actual[slots[t], r] = struct.pack("f", tile[r][t])
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
