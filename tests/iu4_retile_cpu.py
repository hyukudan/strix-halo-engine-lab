"""CPU schedule parity for the IU4 half2 dense and paired CUDA paths."""
import numpy as np


def reduce_warp(lanes):
    for step in (16, 8, 4, 2, 1):
        lanes = lanes + lanes[..., np.arange(32) ^ step]
    return lanes[..., 0]


def reference(x, packed, scales):
    # Independent signed-nibble decode and full-K traversal, one projection.
    codes = np.stack((packed & 15, packed >> 4), axis=-1).astype(np.int16)
    weights = np.where(codes >= 8, codes - 16, codes).astype(np.float64)
    acc = np.zeros((len(x), *packed.shape[:2], 2), np.float16)
    for q in range(16):
        acc = (acc + weights[:, :, q] * x[:, None, :, q]).astype(np.float16)
    dot = acc.astype(np.float32).sum(axis=-1)
    lanes = np.zeros((*dot.shape[:2], 32), np.float32)
    for j in range(dot.shape[-1]):
        lanes[..., j % 32] = (lanes[..., j % 32] +
                              scales[:, j // 2].astype(np.float64) * dot[..., j])
    return reduce_warp(lanes)


def retile(x, projections):
    bm, blocks = x.shape[:2]
    nr = 2 if bm == 1 else 1
    rows = sum(len(w) for w, _ in projections)
    out = np.full((bm, rows), np.nan, np.float32)
    for base in range(0, rows, nr):
        lanes = np.zeros((bm, nr, 32), np.float32)
        for start in range(0, blocks, 64):
            count = min(64, blocks - start)
            shared = np.full((bm, 64 * 17, 2), np.nan, np.float16)
            t = np.arange(count * 16)
            shared[:, t + t // 16] = x[:, start:start + count].reshape(bm, -1, 2)
            for offset in range(0, count, 32):
                jj = np.arange(offset, min(count, offset + 32))
                for i in range(min(nr, rows - base)):
                    r = base + i
                    second = r >= len(projections[0][0])
                    w, s = projections[int(second)]
                    if second:
                        r -= len(projections[0][0])
                    idx = r * blocks + start + jj
                    u = w.reshape(-1, 16)[idx].astype(np.uint16) ^ 0x88
                    bits = (0x64006400 | (u.astype(np.uint32) & 15) |
                            ((u.astype(np.uint32) & 240) << 12))
                    weights = bits.view(np.float16).reshape(len(jj), 16, 2) - 1032.
                    acc = np.zeros((bm, len(jj), 2), np.float16)
                    for q in range(16):
                        a = shared[:, jj * 17 + q].astype(np.float64)
                        acc = (acc + weights[:, q] * a).astype(np.float16)
                    f = acc.astype(np.float32)
                    d = s.ravel()[idx // 2].astype(np.float64)
                    lanes[:, i, :len(jj)] += d * (f[..., 0] + f[..., 1])
        out[:, base:base + nr] = reduce_warp(lanes)[:, :rows - base]
    return out


def test_parity():
    rng = np.random.default_rng(104)
    for bm in (1, 4):
        for k in (64, 1024, 2112, 3072, 6144):
            for sizes in ((9,), (3, 6)):
                x = rng.standard_normal((bm, k // 32, 16, 2)).astype(np.float16)
                projections = [
                    (rng.integers(256, size=(r, k // 32, 16), dtype=np.uint8),
                     rng.uniform(0.001, 0.3, (r, k // 64)).astype(np.float16))
                    for r in sizes
                ]
                expected = np.concatenate([reference(x, *p) for p in projections], axis=1)
                actual = retile(x, projections)
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


if __name__ == "__main__":
    test_parity()
    print("IU4 CPU schedule parity passed (20 cases)")
