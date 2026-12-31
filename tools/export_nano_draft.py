"""Export a Nano Draft checkpoint and verify the bundle from disk.

python tools/export_nano_draft.py --checkpoint draft_v3.pt --format fp8 --heldout heldout.pt

V1 starts with <8sII (magic, version, JSON byte count), then UTF-8 manifest
and zero padding. All offsets are absolute. The .json is an identical copy
of the embedded manifest. Verification uses FP32 arithmetic after unpacking.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

import torch

from eval_nano_drafter import metrics
from train_nano_multistep_draft import Draft, anchor_counts

HEADER = struct.Struct("<8sII")
MAGIC = b"NANODRFT"
ALIGN = 256
LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def model_for(config):
    with torch.device("meta"):
        return Draft(*(config[k] for k in ("teacher_dim", "width", "vocab", "layers")))


def layout(config, fmt):
    info = dict(version=1, format=fmt, config=config, alignment=ALIGN,
                byte_order="little", order="C", output_weight="embedding.weight",
                gru_gates=["reset", "update", "new"], tensors={})
    offset = 4096
    for name, t in model_for(config).state_dict().items():
        entry = dict(shape=list(t.shape))
        info["tensors"][name] = entry
        if t.ndim == 1:
            dtype, size = "float32", t.numel() * 4
        elif fmt == "fp16":
            dtype, size = "float16", t.numel() * 2
        elif fmt == "fp8":
            dtype, size = "float8_e4m3fn", t.numel()
            entry.update(scale_offset=offset, scale_dtype="float32",
                         scale_nbytes=4*t.size(0), scale_rule="multiply_per_row")
            offset += entry["scale_nbytes"]
            offset = math.ceil(offset / ALIGN) * ALIGN
        elif fmt == "mxfp4":
            dtype = "mxfp4"
            size = t.size(0) * math.ceil(t.size(1)/32) * 17
            entry.update(block="E8M0 then 16 E2M1 bytes, low i high i+16",
                         block_elements=32, row_padding="zero")
        else:
            raise ValueError(fmt)
        entry.update(offset=offset, nbytes=size, dtype=dtype)
        offset += size
        offset = math.ceil(offset / ALIGN) * ALIGN
    info["file_bytes"] = offset
    return info


def pack_mx(x):
    x = torch.nn.functional.pad(x, (0, -x.size(1) % 32)).reshape(-1, 32)
    peak = x.abs().amax(1, keepdim=True)
    exponent = (peak.log2().floor() - 2).clamp(-127, 127)
    y = (x.abs() / exponent.exp2()).clamp_max(6)
    levels = x.new_tensor(LEVELS)
    mid = (levels[:-1] + levels[1:]) / 2
    code = torch.bucketize(y, mid)
    tie = y == torch.cat((mid, x.new_tensor([math.inf])))[code]
    code += (code % 2 == 1) & tie
    code = code.byte() | (x.signbit().byte() << 3)
    return torch.cat(((exponent + 127).byte(), code[:, :16] | (code[:, 16:] << 4)), 1)


def write_bundle(path, info, state, device):
    manifest = json.dumps(info, indent=2).encode()
    if HEADER.size + len(manifest) > 4096:
        raise ValueError("manifest exceeds v1 header capacity")
    with path.open("wb") as f:
        f.write(HEADER.pack(MAGIC, 1, len(manifest)))
        f.write(manifest)
        for name, e in info["tensors"].items():
            x = state[name].to(device).contiguous()
            if not torch.isfinite(x).all():
                raise ValueError(name)
            if e["dtype"] == "float8_e4m3fn":
                scale = (x.abs().amax(1, keepdim=True) / 448).clamp_min(torch.finfo(x.dtype).tiny)
                f.seek(e["scale_offset"])
                scale.cpu().numpy().tofile(f)
                x = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            elif e["dtype"] == "float16":
                x = x.half()
                if not torch.isfinite(x).all():
                    raise ValueError("FP16 overflow in " + name)
            f.seek(e["offset"])
            for part in x.split(max(1, 4194304 // x.size(-1))):
                payload = pack_mx(part) if e["dtype"] == "mxfp4" else part
                payload.view(torch.uint8).cpu().numpy().tofile(f)
            if f.tell() != e["offset"] + e["nbytes"]:
                raise ValueError("incorrect payload length for " + name)
        f.truncate(info["file_bytes"])
    path.with_suffix(".json").write_bytes(manifest)


def unpack(raw, e):
    start = e["offset"]
    x = raw[start:start + e["nbytes"]]
    if e["dtype"] == "mxfp4":
        blocks = x.reshape(-1, 17)
        parts = []
        for b in blocks.split(131072):
            scale = (b[:, :1].float() - 127).exp2()
            code = torch.cat((b[:, 1:] & 15, b[:, 1:] >> 4), 1)
            values = torch.tensor(LEVELS, device=x.device)[(code & 7).long()]
            parts.append(torch.where(code < 8, values, -values) * scale)
        rows, cols = e["shape"]
        return torch.cat(parts).reshape(rows, -1)[:, :cols].contiguous()
    out = x.view(getattr(torch, e["dtype"])).reshape(e["shape"]).float()
    if "scale_offset" in e:
        start = e["scale_offset"]
        scale = raw[start:start + e["scale_nbytes"]].view(torch.float32)
        if not (scale > 0).all():
            raise ValueError("invalid row scales")
        out.mul_(scale[:, None])
    return out


def reload_bundle(path, device):
    with path.open("rb") as f:
        magic, version, length = HEADER.unpack(f.read(HEADER.size))
        if (magic, version) != (MAGIC, 1) or length > 4096 - HEADER.size:
            raise ValueError("invalid header")
        manifest = f.read(length)
    info = json.loads(manifest)
    if (manifest != path.with_suffix(".json").read_bytes()
            or info != layout(info["config"], info["format"])
            or path.stat().st_size != info["file_bytes"]):
        raise ValueError("manifest or file size mismatch")
    raw = torch.from_file(str(path), size=info["file_bytes"], dtype=torch.uint8).to(device)
    model = model_for(info["config"])
    model.load_state_dict({k: unpack(raw, e) for k, e in info["tensors"].items()}, assign=True)
    return model.eval()


def compare(ref, test, data, cfg, device):
    depth, k = cfg["depth"], cfg["top_k"]
    counts = anchor_counts(data["tokens"], depth, cfg["eos"], cfg["pad"])
    total = torch.zeros(2, depth, 3, device=device, dtype=torch.float64)
    matches = torch.zeros(depth, device=device, dtype=torch.long)
    divergence = 0.
    for row, n in enumerate(counts.tolist()):
        for a in torch.arange(n).split(64) if n else ():
            pos = a[:, None] + torch.arange(depth)
            taps = data["hidden"][row, a].float().to(device)
            inputs = data["tokens"][row, pos].long().to(device)
            ids = data["top_ids"][row, pos, :k].long().to(device)
            scores = data["top_logits"][row, pos, :k].to(device)
            p, q = ref(taps, inputs), test(taps, inputs)
            matches += (p.argmax(-1) == q.argmax(-1)).sum(0)
            for i, logits in enumerate((p, q)):
                total[i] += metrics(logits, ids, scores, k).sum(0)
            lp = p.log_softmax(-1)
            divergence += (lp.exp() * (lp - q.log_softmax(-1))).sum(dtype=torch.float64)
    count = int(counts.sum())
    if not count:
        raise ValueError("no complete anchors")
    means = total.cpu() / count
    print(f"anchors={count} matches={matches.tolist()} top1_vs_fp32={matches.sum().item()}/{count*depth}")
    for label, m in zip(("fp32", "bundle"), means):
        alpha = m[:, 0]
        ec = 1 + alpha.cumprod(0).sum()
        print(f"{label} teacher_top1={alpha.tolist()} E[C]={ec:.9f} KL_top{k}={m[:,1].mean():.9f}")
    delta = (means[1,:,1] - means[0,:,1]).mean()
    print(f"delta_KL={delta:+.9f} KL_fp32_to_bundle={divergence/(count*depth):.9f}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--format", choices=("fp16", "fp8", "mxfp4"), required=True)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if sys.byteorder != "little":
        parser.error("requires a little-endian host")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if ck["config"].get("residual_target"):
        parser.error("V1 bundles cannot represent --residual-target")
    cfg = {key: ck["config"][key] for key in
           ("teacher_dim", "width", "vocab", "layers", "depth", "top_k", "eos", "pad", "taps")}
    ref = model_for(cfg)
    ref.load_state_dict(ck["model"], assign=True)
    if any(t.dtype != torch.float32 for t in ref.parameters()):
        raise ValueError("expected FP32 checkpoint")
    path = args.checkpoint.with_name(f"{args.checkpoint.stem}_{args.format}.bin")
    write_bundle(path, layout(cfg, args.format), ck["model"], args.device)
    test = reload_bundle(path, args.device)
    ref = ref.eval().to(args.device)
    errors = []
    for name, t in ref.state_dict().items():
        diff = (t - test.get_parameter(name)).abs().max().item()
        if not math.isfinite(diff) or (t.ndim == 1 and diff):
            raise ValueError("invalid reconstruction of " + name)
        errors.append(diff)
    print(f"{path} bytes={path.stat().st_size} device={args.device} tensors={len(errors)} "
          f"max_abs_error={max(errors):.9g} vectors_exact=True")
    if args.heldout:
        data = torch.load(args.heldout, map_location="cpu", weights_only=True)
        compare(ref, test, data, cfg, args.device)


if __name__ == "__main__":
    main()
