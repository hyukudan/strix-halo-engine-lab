#!/usr/bin/env python3
"""Build a DS41 1214 HIP batch target from local safetensors and a checked routed pack.

Requires numpy and tokenizers. DSpark and vision are separate models. Only routed
banks are elided. Dense/shared and fallback head use the target's Q8_0 contract.
Use --dry-run to inspect. The converter reads the v3 directory and trailer,
not the full checkpoint or pack digests. For untrusted inputs, first run
strix-rot-lut-pack-build --inspect PACK --weights CHECKPOINT --threads N.
Loading requires STRIX_HYBRID_ROT_LUT_PACK, STRIX_HYBRID_ROT_LUT_CHECKPOINT
and STRIX_HYBRID_ROT_LUT_ROUTED=auto with a tier that admits the pack.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

F32, F16, Q8, Q2, IQ2, I8 = 0, 1, 8, 10, 16, 24
U32, FLOAT, BOOL, STRING, ARRAY, U64 = 4, 6, 7, 8, 9, 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def metadata(root, config, checkpoint, identity):
    from tokenizers import Tokenizer, Regex, normalizers

    c = config["text_config"]
    fields = []

    def put(key, kind, value):
        def scalar(t, v):
            if t == STRING:
                return string(v)
            return struct.pack({BOOL: "<?", FLOAT: "<f", U32: "<I", U64: "<Q"}[t], v)
        if isinstance(value, list):
            payload = struct.pack("<IQ", kind, len(value)) + b"".join(scalar(kind, v) for v in value)
            kind = ARRAY
        else:
            payload = scalar(kind, value)
        fields.append(string(key) + struct.pack("<I", kind) + payload)

    put("general.architecture", STRING, "deepseek41")
    put("deepseek41.config", STRING, json.dumps(config, separators=(",", ":")))
    put("deepseek41.slim.checkpoint", STRING, checkpoint)
    put("deepseek41.slim.pack", STRING, identity)
    for k, v in c.items():
        if k == "compress_ratios":
            v = v[:c["num_hidden_layers"]]
        if k == "rope_scaling":
            for name, val in v.items():
                if name != "rope_type":
                    put("deepseek41.rope_scaling." + name, FLOAT, val)
        elif k in ("rms_norm_eps", "hc_eps", "swiglu_limit", "routed_scaling_factor"):
            put("deepseek41." + k, FLOAT, v)
        elif type(v) in (str, bool, int, list):
            put("deepseek41." + k, {str: STRING, bool: BOOL}.get(type(v), U32), v)

    path = root / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    raw = json.loads(path.read_text(encoding="utf8"))
    special = {x["id"] for x in raw["added_tokens"] if x["special"]}
    tokens = [tok.id_to_token(i) for i in range(c["vocab_size"])]
    require(all(tokens), "incomplete tokenizer")
    put("tokenizer.ggml.model", STRING, "gpt2")
    put("tokenizer.ggml.pre", STRING, "deepseek-v3")
    put("tokenizer.ggml.tokens", STRING, tokens)
    put("tokenizer.ggml.token_type", U32, [3 if i in special else 1 for i in range(len(tokens))])
    put("tokenizer.ggml.merges", STRING, raw["model"]["merges"])
    for key in ("bos_token_id", "eos_token_id"):
        put("tokenizer.ggml." + key, U32, config[key])

    # DeepSeek-V4.1 checkpoint inference/engram.py normalization and PCG64 seed contract.
    n = normalizers
    normalize = n.Sequence([n.NFKC(), n.NFD(), n.StripAccents(), n.Lowercase(),
                            n.Replace(Regex(r"[ \t\r\n]+"), " "), n.Replace(Regex("^ $"), "\ue000"),
                            n.Strip(), n.Replace("\ue000", " ")])
    ids, mapping = {}, []
    for i, token in enumerate(tokens):
        text = tok.decode([i], skip_special_tokens=False)
        key = token if "\ufffd" in text else normalize.normalize_str(text) or text
        mapping.append(ids.setdefault(key, len(ids)))
    require(len(ids) == c["engram_compressed_vocab_size"], f"Engram vocabulary size {len(ids)}")
    primes, multipliers = [], []
    p = c["engram_vocab_size"]
    for layer, rows in zip(c["engram_layer_ids"], c["engram_num_embeddings"], strict=True):
        count = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"]
        for _ in range(count):
            while any(p % d == 0 for d in range(2, math.isqrt(p) + 1)):
                p += 1
            primes.append(p)
            p += 1
        require(sum(primes[-count:]) == rows, "Engram bucket count")
        rng = np.random.default_rng(10007 * layer)
        values = rng.integers(0, (2**63 - 1) // len(ids) // 2, c["engram_max_ngram_size"], dtype=np.int64)
        multipliers.extend((2 * values + 1).tolist())
    for key, value in dict(layer_ids=c["engram_layer_ids"], rows=c["engram_num_embeddings"],
                           token_map=mapping, compressed_vocab_size=len(ids), pad_id=c["engram_pad_token_id"],
                           primes=primes, multipliers=multipliers).items():
        put("deepseek41.engram." + key, U64 if key == "multipliers" else U32, value)
    put("deepseek41.engram.encoding", STRING, "e4m3_e8m0_32_row264")
    return fields


def sources(root, prefix=""):
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    index = {k: v for k, v in index.items() if k.startswith(prefix)}
    tensors = {}
    for filename in sorted(set(index.values())):
        path = (root / filename).resolve()
        require(path.parent == root.resolve(), "invalid shard path")
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            require(size <= 128 << 20, "oversized header")
            header = json.loads(f.read(size))
        length = path.stat().st_size
        for name, t in header.items():
            if name == "__metadata__" or not name.startswith(prefix):
                continue
            require(index.get(name) == filename, name)
            start, end = t["data_offsets"]
            require(0 <= start < end <= length - size - 8, name)
            tensors[name] = path, 8 + size + start, end - start, t["dtype"], tuple(t["shape"])
    require(tensors.keys() == index.keys(), "missing tensors")
    return tensors


def read_pack(path, c, tensors):
    expected = {}
    h, width = c["hidden_size"], c["moe_intermediate_size"]
    for layer in range(c["num_hidden_layers"]):
        for expert in range(c["n_routed_experts"]):
            for w in (1, 2, 3):
                name = f"layers.{layer}.ffn.experts.{expert}.w{w}.weight"
                expected[name] = (h, width) if w == 2 else (width, h)
    with path.open("rb") as f:
        version, count = f.readline(128).split()
        require(version == b"strix-lowbit-pack/v3" and int(count) <= len(tensors), "invalid pack")
        key, checkpoint = f.readline(128).decode().split()
        require(key == "checkpoint" and len(bytes.fromhex(checkpoint)) == 32, "invalid checkpoint")
        end = path.stat().st_size - 32
        widths = {}
        for _ in range(int(count)):
            row = f.readline(8192).decode().split()
            require(len(row) == 16 and row[0] == "tensor" and row[1] in tensors, "invalid entry")
            require(int(row[6]) + int(row[7]) <= end, "truncated pack")
            if row[12] == "routed-expert":
                require(expected.pop(row[1], None) == tuple(map(int, row[4:6])), row[1])
                require(row[2] in ("strix.rot_lut275_h64", "strix.rot_lut325_h64", "strix.rot_lut225_h64"), row[2])
                layer = row[1].split(".")[1]
                bank = layer, row[1].endswith(".w2.weight")
                require(widths.setdefault(bank, row[2]) == row[2], f"mixed bank widths in layer {layer}")
        require(not expected, f"{len(expected)} missing experts")
        f.seek(end)
        return checkpoint, f.read(32).hex()


def layout(c):
    yield "token_embd.weight", "embed.weight", F16
    yield "output_norm.weight", "norm.weight", F32
    yield "output.weight", "head.weight", Q8
    for i in range(c["num_hidden_layers"]):
        pairs = [
            ("attn_sinks.weight", "attn.attn_sink", F32),
            ("attn_q_a_norm.weight", "attn.q_norm.weight", F32),
            ("attn_kv_a_norm.weight", "attn.kv_norm.weight", F32),
            ("ffn_gate_inp.weight", "ffn.gate.weight", F32),
            ("exp_probs_b.bias", "ffn.gate.bias", F32),
            ("exp_probs_b_vl.bias", "ffn.gate.bias_vl", F32),
        ]
        for site in ("attn", "ffn"):
            pairs.append((site + "_norm.weight", site + "_norm.weight", F32))
            for part in ("fn", "base", "scale"):
                name = f"hc_{site}_{part}"
                pairs.append((name + ".weight", name, F16 if part == "fn" else F32))
        for dest, src in zip(("q_a", "q_b", "kv", "output_a", "output_b"), ("q_a", "q_b", "kv", "o_a", "o_b")):
            pairs.append((f"attn_{dest}.weight", f"attn.w{src}.weight", Q8))
        for w, part in enumerate(("gate", "down", "up"), 1):
            pairs.append((f"ffn_{part}_shexp.weight", f"ffn.shared_experts.w{w}.weight", Q8))
            pairs.append((f"ffn_{part}_exps.weight", None, Q2 if w == 2 else IQ2))
        if i in c["engram_layer_ids"]:
            pairs.extend([("engram_q_norm.weight", "engram.q_weight", F32),
                          ("engram_k_norm.weight", "engram.k_weight", F32),
                          ("engram_kv.weight", "engram.wkv.weight", F16),
                          ("engram_embd.weight", "engram.embed.weight", I8)])
        if i in c["kv_source_layer_ids"]:
            pairs.extend([("attn_compressor_kv.weight", "attn.compressor.wkv.weight", F16),
                          ("attn_compressor_norm.weight", "attn.compressor.norm.weight", F32),
                          ("indexer.attn_k.weight", "attn.indexer.wk.weight", F16),
                          ("indexer.k_norm.weight", "attn.indexer.k_norm.weight", F32)])
            if c["compress_ratios"][i] > 1:
                pairs.append(("attn_compressor_gate.weight", "attn.compressor.wgate.weight", F16))
        if i in c["index_source_layer_ids"]:
            pairs.extend([("indexer.attn_q_b.weight", "attn.indexer.wq_b.weight", F16),
                          ("indexer.proj.weight", "attn.indexer.weights_proj.weight", F16)])
        for name, src, kind in pairs:
            yield f"blk.{i}.{name}", f"layers.{i}.{src}" if src else None, kind



def source_view(t):
    path, offset, size, dtype, shape = t
    fmt = {"I8": "u1", "F32": "<f4", "BF16": "<u2", "F8_E4M3": "u1", "F8_E8M0": "u1"}[dtype]
    require(math.prod(shape) * np.dtype(fmt).itemsize == size, f"invalid size at {offset}")
    return np.memmap(path, fmt, mode="r", offset=offset, shape=shape)


def encode(out, tensors, src, kind):
    if src is None:
        out.write(bytes(66 if kind == IQ2 else 84))
        return
    x = source_view(tensors[src])
    dtype = tensors[src][3]
    if dtype == "F8_E4M3":
        scale_name = src.removesuffix("weight") + "scale"
        scales = source_view(tensors[scale_name])
        require(tensors[scale_name][3] == "F8_E8M0", scale_name)
        if kind == I8:
            require(scales.shape == (len(x), 8) and x.shape[1] == 256, src)
            for i in range(0, len(x), 131072):
                out.write(np.concatenate((x[i:i+131072], scales[i:i+131072]), axis=1))
            return
        require(scales.shape == (len(x) // 32, x.shape[1] // 32), src)
        code = np.arange(256)
        exponent = (code >> 3) & 15
        lut = np.ldexp((code % 8 + 8 * (exponent != 0)).astype(np.float32), np.maximum(exponent, 1) - 10)
        lut[128:] *= -1
        lut[[127, 255]] = np.nan
    for i in range(0, len(x), 1024):
        a = x[i:i+1024]
        if dtype == "BF16":
            a = (a.astype("<u4") << 16).view("<f4")
        elif dtype == "F8_E4M3":
            e = scales[i//32:(i+1024)//32].astype(np.int32)
            require(np.all(e != 255), src)
            a = np.ldexp(lut[a].reshape(len(a)//32, 32, -1, 32), e[:, None, :, None] - 127)
        else:
            require(dtype == "F32", src)
        if kind == Q8:
            a = a.reshape(-1, 32)
            d = np.max(np.abs(a), axis=1) / 127
            q = a / np.where(d == 0, 1, d)[:, None]
            require(np.isfinite(d.astype("<f2")).all(), src)
            codes = np.copysign(np.floor(np.abs(q) + 0.5), q).astype("i1")
            out.write(np.column_stack((d.astype("<f2").view("u1").reshape(-1, 2), codes.view("u1"))))
        else:
            a = a.astype("<f4" if kind == F32 else "<f2", copy=False)
            require(np.isfinite(a).all(), src)
            out.write(np.ascontiguousarray(a))


def build(root, pack, output, dry_run):
    config = json.loads((root / "config.json").read_bytes())
    c = config["text_config"]
    require((c["num_hidden_layers"], c["n_routed_experts"], c["hidden_size"]) == (40, 384, 5120), "expected DS41 Flash")
    tensors = sources(root)
    checkpoint, identity = read_pack(pack, c, tensors)
    fields = metadata(root, config, checkpoint, identity)
    entries, jobs, pos = [], [], 0
    for name, src, kind in layout(c):
        if src is None:
            shape, size = (256, 1, 1), 66 if kind == IQ2 else 84
        else:
            shape = tensors[src][4][::-1]
            if kind == I8:
                shape = (264, shape[1])
            size = math.prod(shape) * {F32: 4, F16: 2, Q8: 34, I8: 1}[kind] // (32 if kind == Q8 else 1)
        pos += -pos % 32
        entries.append(string(name) + struct.pack("<I" + "Q"*len(shape) + "IQ", len(shape), *shape, kind, pos))
        jobs.append((src, kind, pos, size))
        pos += size
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields)) + b"".join(fields + entries)
    header += bytes(-len(header) % 32)
    print(f"{len(entries)} tensors, {(len(header)+pos)/2**30:.3f} GiB, checkpoint {checkpoint}, pack {identity}", flush=True)
    print("HIP batch only. Routed banks require the matching overlay. Digests read from pack, not recomputed.")
    if dry_run:
        return
    require(not output.exists(), f"output exists: {output}")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(header)
            for src, kind, offset, size in jobs:
                out.write(bytes(len(header) + offset - out.tell()))
                encode(out, tensors, src, kind)
                require(out.tell() == len(header) + offset + size, str(src))
            out.close()
            os.link(tmp, output)
        finally:
            out.close()
            tmp.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build(args.checkpoint, args.pack, args.out or args.checkpoint.with_name(args.checkpoint.name + "-slim-base.gguf"),
          args.dry_run)
