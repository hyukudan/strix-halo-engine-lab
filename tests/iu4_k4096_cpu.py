"""CPU model of the Wave32 K=4096 IU4 down projection and its incumbent."""
import numpy as np

from iu4_retile_cpu import reference


def direct(x, packed, scales, waves, order=(16, 8, 4, 2, 1)):
    rows = len(packed)
    out = np.empty(rows, np.float32)
    lane = np.arange(32)
    if waves == 8:
        tid = np.arange(256)
        tile = np.empty((4, 32, 32), np.float32)
        for c in range(4):
            tile[:, (tid % 8) * 4 + c, tid // 8] = x.reshape(4, 256, 4)[:, :, c]
    for base in range(0, rows, waves):
        codes = packed[base:base + waves]
        sc = scales[base:base + waves].reshape(len(codes), 2, 32)
        acc = np.zeros((len(codes), 32), np.float32)
        current = codes[:, lane]
        for step in range(4):
            words = current.copy().view("<u4")
            if step < 3:
                current = codes[:, lane + 32 * (step + 1)]
            src = lane // 2 + 16 * (step % 2)
            d = sc[:, step // 2, src].astype(np.float64)
            values = tile[step].T if waves == 8 else x[0, lane + 32 * step]
            a = values.reshape(32, 4, 2, 4).astype(np.float64)
            g = np.zeros_like(acc)
            for i in range(4):
                n = (words[..., i, None] >> (4 * np.arange(8))) & 15
                w = ((n ^ 8) - 8).reshape(len(codes), 32, 2, 4)
                products = w * a[:, i]
                dot = products[..., 3].astype(np.float32)
                for j in (2, 1, 0):
                    dot = (products[..., j] + dot).astype(np.float32)
                g += dot[..., 0] + dot[..., 1]
            acc = (d * g + acc).astype(np.float32)
        for mask in order:
            acc += acc[:, lane ^ mask]
        out[base:base + waves] = acc[:, 0]
    return out.view(np.uint32)


def test_k4096():
    rng = np.random.default_rng(4096)
    for rows in (1, 7, 8, 17, 3072):
        x = rng.standard_normal((1, 128, 16, 2)).astype(np.float32)
        packed = rng.integers(256, size=(rows, 128, 16), dtype=np.uint8)
        scales = rng.uniform(0.001, 0.3, (rows, 64)).astype(np.float16)
        expected = reference(x, packed, scales)[0].view(np.uint32)
        for waves in (2, 8):
            np.testing.assert_array_equal(direct(x, packed, scales, waves), expected)
        if rows == 17:
            assert np.any(direct(x, packed, scales, 2, (1, 2, 4, 8, 16)) != expected)


if __name__ == "__main__":
    test_k4096()
    print("K4096 CPU bit parity passed for 2 and 8 waves")
