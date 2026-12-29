"""CPU schedule model for the sparse IU4 G64 Wave32 specialization."""
import numpy as np

from iu4_retile_cpu import reference, reduce_warp


def sparse(x, packed, scales):
    tile = np.empty((16, 8, 32), np.float32)
    live = np.empty((16, 32), bool)
    for i, block in enumerate(x.reshape(512, 8)):
        slot = (i // 128) * 4 + i % 4
        lane = (i // 4) % 32
        tile[slot, :, lane] = block
        live[slot, lane] = np.any(block != 0)

    words = packed.view("<u4")
    acc = np.zeros((len(packed), 32), np.float32)
    for step in range(4):
        g = np.zeros_like(acc)
        for j in range(4):
            slot = step * 4 + j
            lanes = np.flatnonzero(live[slot])
            bits = words[:, step * 32 + lanes, j]
            n = (bits[..., None] >> (4 * np.arange(8))) & 15
            products = ((n ^ 8) - 8) * tile[slot].T[lanes].astype(np.float64)
            pair = products.reshape(len(packed), len(lanes), 2, 4)
            dot = pair[..., 3].astype(np.float32)
            for k in (2, 1, 0):
                dot = (pair[..., k] + dot).astype(np.float32)
            g[:, lanes] += dot[..., 0] + dot[..., 1]
        scale = scales[:, step * 16 + np.arange(32) // 2].astype(np.float64)
        acc = (scale * g + acc).astype(np.float32)
    return reduce_warp(acc), live.sum()


def test_sparse_k4096():
    rng = np.random.default_rng(1344)
    packed = rng.integers(256, size=(17, 128, 16), dtype=np.uint8)
    scales = rng.uniform(0.001, 0.3, (17, 64)).astype(np.float16)
    for percent in (0, 50, 80, 100):
        zeros = round(4096 * percent / 100)
        for scattered in (False, True):
            x = rng.uniform(0.001, 4, 4096).astype(np.float32) ** 2
            x[:zeros] = 0
            x[:zeros:2] = -0.0
            if scattered:
                rng.shuffle(x)
            actual, loads = sparse(x, packed, scales)
            assert loads == np.any(x.reshape(-1, 8) != 0, axis=1).sum()
            expected = reference(x.reshape(1, 128, 16, 2), packed, scales)[0]
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


if __name__ == "__main__":
    test_sparse_k4096()
    print("Sparse K4096 CPU bit parity passed at 0%, 50%, 80%, 100% zeros")
