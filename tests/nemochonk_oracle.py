"""Read the original shards independently of the expert pack.

For a short --target-only --trace FILE run, pass --trace INDEX FILE ID [ID ...]
including BOS and all prompt IDs. Use --forward instead of --trace to
create a standalone NumPy trace for the same IDs. Recompute each slot from its captured input
to isolate local errors even after an earlier mismatch. Check first logits.
"""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np

exe, index, planar = sys.argv[1:4]
standalone = exe == "--forward"
trace = standalone or exe == "--trace"
mtp = sys.argv[4:] == ["--mtp"]
gpu = trace or mtp or sys.argv[4:] == ["--fp8"]
index = Path(index)
mapping = json.loads(index.read_text())["weight_map"]
headers = {}


weights = {}


def tensor(key, row=None):
    if trace and row is None and ".experts." not in key:
        if key not in weights:
            weights[key] = load_tensor(key)
        return weights[key]
    return load_tensor(key, row)


def load_tensor(key, row=None, count=1):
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
            end = start + size * count
            shape = shape[1:] if count == 1 else [count, *shape[1:]]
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
    return sigmoid(tensor(name + ".read_logit")) @ lanes


def write(lanes, name, y):
    p = name + ".writer."
    keep = 1 - .1 * sigmoid(-tensor(p + "discount.retention_logit"))
    return keep[:, None] * lanes + 2 * sigmoid(tensor(p + "write_logit"))[:, None] * y


history = {}
state = np.zeros((40, 128, 64), np.float32)


def gdp(lanes, p):
    a = p + "attention"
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
        return y / np.sqrt((y*y).sum(axis=-1, keepdims=True)+1e-6)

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
    y = rms(y * (gate*sigmoid(gate)).reshape(40, 64), tensor(a+".o_norm.weight").reshape(40, 64)).ravel()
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
    if not gpu or mtp:
        return x
    # Finite E4M3, RNE, subnormal step 2^-9.
    x = x.reshape(-1, 128)
    peak = np.max(np.abs(x), axis=1, keepdims=True)
    scale = np.exp2(np.ceil(np.log2(np.maximum(peak/448, np.finfo(np.float32).tiny))))
    x = np.clip(x/scale, -448, 448)
    step = np.ldexp(np.ones_like(x), np.maximum(-9, np.frexp(np.abs(x))[1]-4))
    return (np.rint(x/step)*step*scale).ravel()


def mqa(lanes, p):

    def w(name):
        return tensor(p+name+".weight")

    x = rms(read(lanes, p+"attention_connection.reader"), w("attention_norm"))
    q = (w("attention.wq") @ x).reshape(32, 256)
    keys.append(cache(w("attention.wk") @ x))
    values.append(cache(w("attention.wv") @ x))
    # Both positions fit within the sparse budget, so dense causal MQA is exact here.
    heads = softmax(q @ np.stack(keys).T / 16) @ np.stack(values)
    return write(lanes, p+"attention_connection", w("attention.wo") @ heads.ravel())


def ffn(lanes, p, before=None):
    def w(name):
        return tensor(p+name+".weight")

    x = rms(read(lanes, p+"ffn_connection.reader"), w("ffn_norm"))
    if before is None:
        update = w("ffn.ffn.w2") @ activate(w("ffn.ffn.w1") @ x)
    else:
        shortcut = rms(read(before, p+"shortcut_moe_reader"), w("shortcut_moe_pre_norm"))
        update = moe(p, x, shortcut)
    return write(lanes, p+"ffn_connection", update)


def moe(p, x, shortcut=None):
    def w(name):
        return tensor(p+name+".weight")

    routed = x if shortcut is None else shortcut
    logits = project(w("gate"), routed)
    ids = np.argsort(-(logits + tensor(p+"router_biases")), kind="stable")[:10]
    print("router", ids)
    weights = sigmoid(logits[ids])
    z = project(w("routed_expert_down_proj"), routed)
    mixed = np.zeros_like(z)
    for i, weight in zip(ids, weights/weights.sum()):
        name = f"{p}experts.{i}."
        hidden = activate(expert(name+"w1.weight", z))
        mixed += 3.16*weight*expert(name+"w2.weight", hidden)
    shared = project(w("shared_experts.w2"), activate(project(w("shared_experts.w1"), x)))
    y = project(w("routed_expert_up_proj"), rms(mixed, w("routed_expert_norm"))) + shared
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


def diagnose(path, ids):
    pattern = json.loads((index.parent/"params.json").read_text())["hybrid_layer_pattern"]
    if not 1 <= len(ids) <= 2048:
        raise ValueError("dense causal oracle requires 1..2048 prompt tokens")
    dim = 5632
    width = (len(pattern)*3 + 1)*dim
    size = len(ids)*width+262144
    rows = np.empty(size, "<f4") if standalone else np.fromfile(path, "<f4", count=size)
    if rows.size != size:
        raise ValueError("incomplete prompt trace")
    prompt = rows[:len(ids)*width].reshape(len(ids), width)
    slots = prompt[:, :-dim].reshape(len(ids), len(pattern), 3, dim)
    logits = rows[len(ids)*width:]
    failures = []

    def check(label, actual, expected):
        if standalone:
            actual[:] = expected
            print(label, "rms", np.sqrt(np.mean(expected**2)), flush=True)
            if not np.isfinite(expected).all():
                raise ValueError(label)
            return
        rel = np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-20)
        print(label, "relative_l2", rel, "max_abs", np.max(np.abs(actual-expected)), flush=True)
        if not rel < 1e-4:
            failures.append(label)

    initial = [np.tile(tensor("tok_embeddings.weight", i), (3, 1)) for i in ids]
    for i, kind in enumerate(pattern):
        weights.clear()
        history.clear()
        state.fill(0)
        keys.clear()
        values.clear()
        p = f"layers.{i - (kind == 'E')}."
        for t in range(len(ids)):
            x = slots[t, i-1] if i else initial[t]
            if kind == "M":
                y = gdp(x, p)
            elif kind == "*":
                y = mqa(x, p)
            elif kind in "-E":
                y = ffn(x, p, slots[t, i-2] if kind == "E" else None)
            else:
                raise ValueError(kind)
            check((i, kind, t), slots[t, i], y)
    weights.clear()
    for t, lanes in enumerate(slots[:, -1]):
        h = rms(read(lanes, "wide_residual_readout"), tensor("norm.weight"))
        check(("readout", t), prompt[t, -dim:], h)
    expected = np.concatenate([load_tensor("output.weight", r, 4096) @ prompt[-1, -dim:]
                               for r in range(0, 262144, 4096)])
    check("output", logits, expected)
    if standalone:
        with open(path, "xb") as f:
            rows.tofile(f)
    vocab = json.loads((index.parent/"tekken.json").read_text(encoding="utf8"))["vocab"]
    probs = softmax(logits.astype(np.float64))
    print("entropy_nats", -np.sum(probs*np.log(np.maximum(probs, 1e-300))))
    for i in np.argsort(-logits)[:5]:
        print(i, base64.b64decode(vocab[i-1000]["token_bytes"]) if i >= 1000 else "special", probs[i])
    if failures:
        raise AssertionError(f"first mismatch {failures[0]}, total {len(failures)}")


if trace:
    diagnose(planar, list(map(int, sys.argv[4:])))
    sys.exit(0)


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
    lanes = gdp(np.tile(tensor("tok_embeddings.weight", token), (3, 1)), "layers.0.")
    p = "layers.5."
    for block, expected in enumerate([lanes, ffn(mqa(lanes, p), p, lanes)]):
        got = actual[step, block]
        if not (np.isfinite(got).all() and np.isfinite(expected).all()):
            raise AssertionError("nonfinite reference output")
        delta = np.abs(got-expected)
        rel = np.linalg.norm(delta)/np.linalg.norm(expected)
        print(token, block, "max_abs", delta.max(), "relative_l2", rel)
        if not rel < 1e-5:
            raise AssertionError("relative L2 exceeds tolerance")
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
