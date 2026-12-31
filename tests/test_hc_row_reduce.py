"""CPU schedule parity for the 3072-wide float4 HC readout after lane mixing."""
import numpy as np


def incumbent_sum(x):
    # Only lane zero survives each descending XOR tree.
    def fold(v):
        for d in (16, 8, 4, 2, 1):
            v = v[..., :d] + v[..., d:]
        return v[..., 0]

    ss = np.zeros((*x.shape[:-1], 256), np.float32)
    for base in (0, 1024, 2048):
        for component in (3, 2, 1, 0):
            v = x[..., base + component:base + 1024:4].astype(np.float64)
            ss = (v * v + ss).astype(np.float32)
    partial = fold(ss.reshape(*ss.shape[:-1], 8, 32))
    return fold(np.pad(partial, ((0, 0), (0, 0), (0, 24))))


def one_barrier_sum(x):
    def xor32(v):
        for d in (16, 8, 4, 2, 1):
            v = v + v[..., np.arange(32) ^ d]
        return v[..., 0]

    # Stream and row axes stay independent through both reductions.
    vectors = x.reshape(*x.shape[:-1], 3, 8, 32, 4)
    ss = np.zeros((*x.shape[:-1], 8, 32), np.float32)
    for i in range(3):
        for v in np.moveaxis(vectors[..., i, :, :, ::-1], -1, 0):
            ss = (v.astype(np.float64) ** 2 + ss).astype(np.float32)
    scratch = xor32(ss)
    waves = np.zeros_like(ss)
    waves[..., :8] = scratch[..., None, :]
    return xor32(waves)


def test_hc_row_reduce():
    rng = np.random.default_rng(1151)
    gain = rng.standard_normal((2, 1, 3072), dtype=np.float32)
    for rows in (1, 7, 16, 4096):
        for start in range(0, rows, 64):
            n = min(64, rows - start)
            x = rng.standard_normal((2, n, 3072), dtype=np.float32)
            x[0, 0, ::17] = -0.0
            x[1, 0] = 0.0
            ref = incumbent_sum(x)
            got = one_barrier_sum(x)
            assert got.tobytes() == np.repeat(ref[..., None], 8, axis=-1).tobytes()
            for pair in (False, True):
                def output(sums):
                    count = 2 if pair else 1
                    inv = 1 / np.sqrt(sums[:count, :, None] / 3072 + np.float32(1e-5))
                    if pair:
                        return x * inv * gain
                    return x[:1] * gain[:1] * inv

                expected = output(ref)
                actual = output(got[..., 0])
                assert actual.tobytes() == expected.tobytes()
                if not pair:
                    assert actual.astype(np.float16).tobytes() == expected.astype(np.float16).tobytes()
        print(f"T={rows} single and paired CPU parity passed")


def test_mixer_pair_gain_first():
    # A mixer-only layer used to store its three updated lanes before
    # the next layer applied the two independent read vectors.
    rng = np.random.default_rng(151)
    lanes = rng.standard_normal((3, 17, 3072), dtype=np.float32)
    weights = rng.standard_normal((2, 3), dtype=np.float32)
    gain = rng.standard_normal((2, 1, 3072), dtype=np.float32)

    def read(v):
        return np.stack([a * v[0] + b * v[1] + c * v[2] for a, b, c in weights])

    ref = read(lanes.copy())
    got = read(lanes.reshape(3, 17, 3, 256, 4)).reshape(ref.shape)
    partials = one_barrier_sum(got)
    inv = 1 / np.sqrt(incumbent_sum(ref)[..., None] / 3072 + np.float32(1e-5))
    # Two barriers broadcast wave zero's result to the whole block.
    fused_inv = 1 / np.sqrt(partials[..., :1] / 3072 + np.float32(1e-5))
    expected = (ref * gain * inv).tobytes()
    assert (got * gain * fused_inv).tobytes() == expected
    assert (got * fused_inv * gain).tobytes() != expected


if __name__ == "__main__":
    test_mixer_pair_gain_first()
    test_hc_row_reduce()
