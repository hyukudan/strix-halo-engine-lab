"""Convert DeepSeek V4.1 Flash MTP shards to a standalone DSpark GGUF (NumPy)."""
import argparse
import json
import math
from pathlib import Path
from struct import pack
from tempfile import NamedTemporaryFile

import numpy as np

from ds41_slim_base_gguf import F16, F32, Q8, encode, source_view, sources, string

MXFP4 = 39


def metadata(config, revision):
    fields = {
        "general.architecture": pack("<I", 8) + string("deepseek41-dspark"),
        # The paired slim file uses the 1214 filename contract. The download
        # commit is provenance, distinct from the runtime's release identifier.
        "dspark.source_revision": pack("<I", 8) + string(revision),
    }
    for key in ("block_size", "markov_rank", "noise_token_id", "n_routed_experts", "num_experts_per_tok"):
        fields["dspark." + key] = pack("<II", 4, config["dspark_" + key])
    ids = config["dspark_target_layer_ids"]
    fields["dspark.target_layer_ids"] = pack("<IIQ", 9, 4, len(ids)) + pack(f"<{len(ids)}I", *ids)
    return fields


def mxfp4(codes, scales):
    # HF packs adjacent columns. GGUF pairs column j with j+16.
    rows, width = codes.shape
    if width % 16 or scales.shape != (rows, width // 16):
        raise ValueError("invalid MXFP4 scale grid")
    pairs = codes.reshape(-1, 16)
    blocks = np.empty((len(pairs), 17), "u1")
    blocks[:, 0] = scales.ravel()
    lo, hi = pairs[:, :8], pairs[:, 8:]
    blocks[:, 1::2] = (lo & 15) | (hi << 4)
    blocks[:, 2::2] = (lo >> 4) | (hi & 240)
    return blocks


def layout(config):
    for stage in range(config["num_nextn_predict_layers"]):
        p = f"mtp.{stage}."
        dense = {"attn.wq_a": "attn_q_a", "attn.wq_b": "attn_q_b", "attn.wkv": "attn_kv",
                 "attn.wo_a": "attn_output_a", "attn.wo_b": "attn_output_b"}
        floats = {"attn.attn_sink": "attn_sinks.weight", "ffn.gate.bias": "exp_probs_b.bias",
                  "ffn.gate.bias_vl": "exp_probs_b_vl.bias"}
        bf = {"attn.q_norm.weight": "attn_q_a_norm.weight", "attn.kv_norm.weight": "attn_kv_a_norm.weight",
              "ffn.gate.weight": "ffn_gate_inp.weight"}
        if stage == 0:
            dense["main_proj"] = "main_proj"
            bf["main_norm.weight"] = "main_norm.weight"
        if stage == config["num_nextn_predict_layers"] - 1:
            for name in ("norm.weight", "confidence_head.proj.weight", "markov_head.embed.weight", "markov_head.head.weight"):
                bf[name] = name
        for site in ("attn", "ffn"):
            bf[site + "_norm.weight"] = site + "_norm.weight"
            for key in ("base", "fn", "scale"):
                name = f"hc_{site}_{key}"
                floats[name] = name + ".weight"
        for name, dest in {**floats, **bf}.items():
            half = name.startswith("markov_head.") or name.endswith("_fn")
            yield p + dest, [p + name], F16 if half else F32

        count = config["dspark_n_routed_experts"]
        for w, role in (("w1", "gate"), ("w2", "down"), ("w3", "up")):
            dense["ffn.shared_experts." + w] = f"ffn_{role}_shexp"
            experts = [f"{p}ffn.experts.{i}.{w}.weight" for i in range(count)]
            yield p + f"ffn_{role}_exps.weight", experts, MXFP4
        for name, dest in dense.items():
            yield p + dest + ".weight", [p + name + ".weight"], Q8


def convert(root, output):
    config = json.loads((root / "config.json").read_bytes())["text_config"]
    tensors = sources(root, "mtp.")
    files = {t[0].name for t in tensors.values()} | {"config.json", "model.safetensors.index.json"}
    cache = root / ".cache/huggingface/download"
    revisions = {(cache / (name + ".metadata")).read_text().splitlines()[0]
                 for name in files if (cache / (name + ".metadata")).exists()}
    if len(revisions) > 1:
        raise ValueError("inconsistent checkpoint revisions")
    fields = metadata(config, revisions.pop() if revisions else "unknown")
    allowed = {MXFP4: ("I8",), Q8: ("F8_E4M3",), F16: ("BF16", "F32"), F32: ("BF16", "F32")}
    pending = set(tensors)
    entries, jobs = [], []
    offset = 0
    for name, inputs, kind in layout(config):
        shape = tensors[inputs[0]][4]
        for src in inputs:
            pending.remove(src)
            dtype = tensors[src][3]
            if tensors[src][4] != shape or dtype not in allowed[kind]:
                raise ValueError(src)
            if kind in (MXFP4, Q8):
                scale = src.removesuffix("weight") + "scale"
                pending.remove(scale)
                if tensors[scale][3] != "F8_E8M0":
                    raise ValueError(scale)
        if kind == MXFP4:
            shape = (len(inputs), shape[0], shape[1] * 2)
        size = math.prod(shape) * {F32: 4, F16: 2, Q8: 34, MXFP4: 17}[kind] // (32 if kind in (Q8, MXFP4) else 1)
        offset += -offset % 32
        entries.append(string(name) + pack("<I", len(shape)) + pack(f"<{len(shape)}Q", *reversed(shape))
                       + pack("<IQ", kind, offset))
        jobs.append((inputs, kind, offset, size))
        offset += size
    if pending:
        raise ValueError(f"unused inputs: {sorted(pending)[:5]}")
    header = pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields))
    header += b"".join(string(k) + v for k, v in fields.items()) + b"".join(entries)
    header += bytes(-len(header) % 32)
    with NamedTemporaryFile(dir=output.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as f:
            f.write(header)
            for inputs, kind, offset, size in jobs:
                f.write(bytes(-f.tell() % 32))
                for src in inputs:
                    if kind == MXFP4:
                        scale = src.removesuffix("weight") + "scale"
                        f.write(mxfp4(source_view(tensors[src]), source_view(tensors[scale])))
                    else:
                        encode(f, tensors, src, kind)
                if f.tell() != len(header) + offset + size:
                    raise ValueError(f"invalid payload size for {inputs[0]}")
        temp.replace(output)
        print(f"{len(tensors)} inputs -> {len(entries)} tensors, {output.stat().st_size} bytes")
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
