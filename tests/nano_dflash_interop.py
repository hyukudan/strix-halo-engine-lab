"""Run from the repo root with python -B tests/nano_dflash_interop.py <test executable>."""
import json
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.train_draft_dflash import DFlashBlockDrafter, export


def unpack(data, entry):
    shape = entry["shape"]
    dtype = entry["dtype"]
    if dtype != "mxfp4":
        return torch.frombuffer(data, dtype=getattr(torch, dtype)).reshape(shape).float()
    groups = torch.frombuffer(data, dtype=torch.uint8).reshape(-1, 17)
    codes = torch.cat((groups[:, 1:] & 15, groups[:, 1:] >> 4), dim=1)
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    values = levels[(codes & 7).long()] * torch.where(codes < 8, 1., -1.)
    values = torch.ldexp(values, groups[:, :1].int() - 127)
    return values.reshape(shape[0], -1)[:, :shape[1]]


def sealed(manifest):
    manifest["header_sha256"] = "0" * 64
    raw = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()
    header = (struct.pack("<8sII", b"NANODRFT", 2, len(raw)) + raw).ljust(8192, b"\0")
    return header.replace(b"0" * 64, hashlib.sha256(header).hexdigest().encode(), 1)


@torch.no_grad()
def fixture(root, block, fmt, rank):
    a = SimpleNamespace(teacher_dim=11, vocab=37, hidden=40, n_layers=2,
                        block_size=block, rank=rank)
    model = DFlashBlockDrafter(11, 37, 40, 2, block, rank or None).eval()
    for param in model.parameters():
        if param.ndim == 1:
            param.uniform_(.6, 1.4)
    path = root / f"{block}-{fmt}-{rank}"
    export(path, model.state_dict(), a, fmt)
    data = bytearray(path.read_bytes())
    manifest = json.loads(data[16:16 + struct.unpack_from("<I", data, 12)[0]])
    for name, param in model.named_parameters():
        entry = manifest["tensors"][name]
        start = entry["offset"]
        param.copy_(unpack(data[start:start + entry["nbytes"]], entry))
    taps = torch.randn(2, 3, 11)
    logits = model(taps, torch.tensor([0, 36]))
    path.with_suffix(".ref").write_bytes(taps.numpy().tobytes() + logits.numpy().tobytes())
    if (block, fmt, rank) == (4, "fp16", 19):
        a.live_align = True
        export(root / "live", model.state_dict(), a, fmt)
        window = torch.tensor([[0, 36, 1, 2, 3], [36, 0, 1, 2, 3]])
        live = model(taps, window, live_align=True)
        (root / "live.ref").write_bytes(live.argmax(-1).int().numpy().tobytes())
        for label, arch, flag in (("legacy-live", "DFlashBlockDrafter", True),
                                  ("live-legacy", "DFlashBlockDrafterLA", False)):
            bad = dict(manifest, arch_id=arch, live_align=flag)
            (root / ("bad-" + label)).write_bytes(sealed(bad) + data[8192:])
        for key, value in dict(arch_id="Gru1536L2Factorized512", block_size=5, width=41,
                               layers=0, vocab=38, vocab_rank=4294967295, teacher_dim=0,
                               heads=4, version=1, magic="BADMAGIC").items():
            (root / ("bad-" + key)).write_bytes(sealed(dict(manifest, **{key: value})) + data[8192:])
        manifest["tensors"]["slots"]["offset"] += 256
        (root / "bad-offset").write_bytes(sealed(manifest) + data[8192:])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        for k in (4, 8):
            for fmt in ("fp16", "mxfp4"):
                for rank in (0, 19):
                    fixture(Path(tmp), k, fmt, rank)
        subprocess.run([sys.argv[1], tmp], check=True)
