"""Two causal positions. Read expert planes directly from shards, independently of the pack."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np

exe, index, planar = sys.argv[1:4]
mtp = sys.argv[4:] == ["--mtp"]
gpu = mtp or sys.argv[4:] == ["--fp8"]
index = Path(index)
mapping = json.loads(index.read_text())["weight_map"]
headers = {}


def tensor(key, row=None):
    path = index.parent / mapping[key]
    with path.open("rb") as f:
        if path not in headers:
            n = int.from_bytes(f.read(8), "little")
            headers[path] = 8 + n, json.loads(f.read(n))
        base, header = headers[path]
        spec = header[key]
        start, end = spec["data_offsets"]
        shape = spec["shape"]
        if row is not None:
            size = (end - start) // shape[0]
            start += row * size
            end = start + size
            shape = shape[1:]
        f.seek(base + start)
        raw = f.read(end - start)
    dtype = spec["dtype"]
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
    return np.frombuffer(raw, "u1" if dtype == "U8" else "<f4").reshape(shape)


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def rms(x, gain):
    return gain * x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def read(lanes, name):
    return softmax(tensor(name + ".read_logit")) @ lanes


def write(lanes, name, y):
    p = name + ".writer."
    keep = 1 - .1 * sigmoid(-tensor(p + "discount.retention_logit"))
    return keep[:, None] * lanes + sigmoid(tensor(p + "write_logit"))[:, None] * y


history = {}
state = np.zeros((40, 128, 64), np.float32)


def layer0(token):
    a = "layers.0.attention"
    lanes = np.tile(tensor("tok_embeddings.weight", token), (3, 1))
    x = rms(read(lanes, a+"_connection.reader"), tensor(a+"_norm.weight"))

    def proj(name):
        return tensor(a+"."+name+".weight") @ x

    def conv(name):
        taps = tensor(a+"."+name+"_conv1d.weight")
        buf = history.setdefault(name, np.zeros_like(taps))
        buf[:, :-1] = buf[:, 1:]
        buf[:, -1] = proj("w"+name)
        y = (taps*buf).sum(axis=1)
        return y*sigmoid(y)

    def unit(y):
        return y / np.sqrt((y*y).sum(axis=-1, keepdims=True)+1e-5)

    q = unit(conv("q").reshape(40, 128))
    k = unit(conv("k").reshape(40, 3, 128))
    v = conv("v").reshape(40, 3, 64)
    beta = sigmoid(proj("w_beta").reshape(40, 3))
    dt = np.logaddexp(0, proj("w_decay")+tensor(a+".decay.dt_bias"))
    decay = -np.exp(tensor(a+".decay.A_log"))*dt
    state[:] *= np.exp(np.maximum(-20, decay))[:, None, None]
    for j in range(3):
        key = k[:, j, :, None]
        err = v[:, j] - (state*key).sum(axis=1)
        state[:] += key * (err * beta[:, j, None])[:, None, :]
    y = (q[:, :, None]*state).sum(axis=1)/np.float32(128**.5)
    gate = proj("wo_gate")
    y = rms(y, tensor(a+".o_norm.weight").reshape(40, 64)).ravel()*gate*sigmoid(gate)
    return write(lanes, a+"_connection", tensor(a+".wo.weight") @ y)


def project(matrix, x):
    if not mtp:
        return matrix @ x
    # Deep recurrent draft rows amplify platform-specific BLAS summation error.
    # Accumulate the oracle dot products in double and round each projection to FP32.
    return np.einsum("ij,j->i", matrix, x, dtype=np.float64).astype(np.float32)


def expert(key, x):
    packed = tensor(key)
    scale = tensor(key+"_scale").astype(np.int32) - 127
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*scale.shape, 32)
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    y = np.ldexp(np.r_[lut, -lut][codes], scale[:, :, None])
    return project(y.reshape(len(packed), -1), x)


def activate(x):
    return (16*np.tanh(np.maximum(x, 0)/16))**2


keys, values = [], []


def cache(x):
    if not gpu:
        return x
    # Finite E4M3, RNE, subnormal step 2^-9.
    x = np.clip(x, -448, 448)
    step = np.ldexp(np.ones_like(x), np.maximum(-9, np.frexp(np.abs(x))[1]-4))
    return np.rint(x/step)*step


def layer5(lanes):
    p = "layers.5."

    def w(name):
        return tensor(p+name+".weight")

    shortcut = rms(read(lanes, p+"shortcut_moe_reader"), w("shortcut_moe_pre_norm"))
    x = rms(read(lanes, p+"attention_connection.reader"), w("attention_norm"))
    q = (w("attention.wq") @ x).reshape(32, 256)
    keys.append(cache(w("attention.wk") @ x))
    values.append(cache(w("attention.wv") @ x))
    # Both positions fit within the sparse budget, so dense causal MQA is exact here.
    heads = softmax(q @ np.stack(keys).T / 16) @ np.stack(values)
    lanes = write(lanes, p+"attention_connection", w("attention.wo") @ heads.ravel())
    x = rms(read(lanes, p+"ffn_connection.reader"), w("ffn_norm"))
    return write(lanes, p+"ffn_connection", moe(p, x, shortcut))


def moe(p, x, shortcut=0):
    def w(name):
        return tensor(p+name+".weight")

    logits = project(w("gate"), x) + tensor(p+"router_biases")
    ids = np.argsort(-logits, kind="stable")[:10]
    print("router", ids)
    weights = sigmoid(logits[ids])
    z = rms(project(w("routed_expert_down_proj"), x), w("routed_expert_norm"))
    mixed = np.zeros_like(z)
    for i, weight in zip(ids, weights/weights.sum()):
        name = f"{p}experts.{i}."
        hidden = activate(expert(name+"w1.weight", z))
        mixed += 3.16*weight*expert(name+"w2.weight", hidden)
    shared = project(w("shared_experts.w2"), activate(project(w("shared_experts.w1"), x)))
    y = project(w("routed_expert_up_proj"), mixed) + shared + shortcut
    return y


def mtp_rows():
    # Bound LM selection to 64 real rows so the fixture can be sliced.
    p = "mtp_layers.0."
    token = 35909
    h = tensor("tok_embeddings.weight", 1)
    lm = np.stack([tensor("output.weight", i) for i in range(64)])
    for _ in range(3):
        e = rms(tensor("tok_embeddings.weight", token), tensor("mtp_norm_e.weight"))
        u = rms(h, tensor("mtp_norm_h.weight"))
        mixed = project(tensor("mtp_linear.weight"), np.concatenate([e, u]))
        x = rms(mixed, tensor(p+"attention_norm.weight"))
        q = project(tensor(p+"attention.wq.weight"), x).reshape(32, 256)
        keys.append(cache(project(tensor(p+"attention.wk.weight"), x)))
        values.append(cache(project(tensor(p+"attention.wv.weight"), x)))
        attn = softmax(q @ np.stack(keys).T / 16) @ np.stack(values)
        mixed += project(tensor(p+"attention.wo.weight"), attn.ravel())
        mixed += moe(p, rms(mixed, tensor(p+"ffn_norm.weight")))
        h = rms(mixed, tensor("mtp_norm.weight"))
        token = int(np.argmax(project(lm, h)))
        yield h, token


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"forward.bin"
    command = [exe, index, planar, path]
    if gpu:
        command = [exe, "--model", index.parent, "--probe", path]
        if planar != "-":
            command.extend(["--experts-dir", Path(planar).parent])
    if mtp:
        command[3] = "--mtp-probe"
    subprocess.run(command, check=True)
    if mtp:
        rows = np.fromfile(path, "<f4").reshape(3, 5633)
        for actual, (expected, token) in zip(rows, mtp_rows(), strict=True):
            err = np.abs(actual[:-1]-expected).max()
            print("draft", token, "max_abs", err)
            if actual[-1] != token or not err < 1e-4:
                raise AssertionError("MTP row or selection mismatch")
        sys.exit(0)
    actual = np.fromfile(path, "<f4").reshape(2, 2, 3, 5632)
for step, token in enumerate([1, 35909]):
    lanes = layer0(token)
    for block, expected in enumerate([lanes, layer5(lanes)]):
        got = actual[step, block]
        if not (np.isfinite(got).all() and np.isfinite(expected).all()):
            raise AssertionError("nonfinite reference output")
        delta = np.abs(got-expected)
        rel = np.linalg.norm(delta)/np.linalg.norm(expected)
        print(token, block, "max_abs", delta.max(), "relative_l2", rel)
        if not rel < 1e-5:
            raise AssertionError("relative L2 exceeds tolerance")
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
