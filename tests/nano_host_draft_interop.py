"""CPU oracle. Arguments: nano_host_draft_tests capture.pt V2.fp16 DFlash.fp16 DFlash.mxfp4."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from nano_dflash_interop import DFlashBlockDrafter, unpack


@torch.no_grad()
def proposals(path, taps, tokens, block):
    with path.open("rb") as f:
        header = f.read(8192)
        m = json.loads(header[16:16 + struct.unpack_from("<I", header, 12)[0]])
        weights = {}
        for name, entry in m["tensors"].items():
            f.seek(entry["offset"])
            weights[name] = unpack(bytearray(f.read(entry["nbytes"])), entry)
    if block:
        with torch.device("meta"):
            model = DFlashBlockDrafter()
        model.load_state_dict(weights, assign=True)
        return model.eval()(taps, tokens[:4]).argmax(-1)

    def norm(x, name):
        return F.rms_norm(x, (x.size(-1),), weights[name + ".weight"])

    mixed = taps * torch.tensor(m["tap_mix"])[:, None]
    anchor = norm(F.linear(norm(mixed.flatten(1), "fuse.0"), weights["fuse.1.weight"]), "fuse.2")
    decoder = torch.nn.GRU(512, 1536, 2, batch_first=True)
    decoder.load_state_dict({k.removeprefix("decoder."): v for k, v in weights.items()
                             if k.startswith("decoder.")})
    embedding = weights["embedding.weight"]
    _, state = decoder(embedding[tokens[:4], None], anchor[None].repeat(2, 1, 1))
    pending = tokens[1:5]
    ids = []
    for _ in range(4):
        out, state = decoder(embedding[pending, None], state)
        features = F.linear(norm(out[:, 0] + anchor, "norm"), weights["project.weight"])
        pending = F.linear(features, embedding).argmax(-1)
        ids.append(pending)
    return torch.stack(ids, dim=1)


if __name__ == "__main__":
    exe, capture, gru, fp16, mxfp4 = sys.argv[1:]
    torch.set_num_threads(4)
    data = torch.load(capture, map_location="cpu", mmap=True, weights_only=True)
    taps = data["hidden"][0, :4].float()
    tokens = data["tokens"][0, :5].long()
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "oracle.bin"
        for kind, bundle in (("gru", gru), ("dflash", fp16), ("dflash", mxfp4)):
            block = kind == "dflash"
            ids = proposals(Path(bundle), taps, tokens, block)
            with fixture.open("wb") as f:
                for i in range(4):
                    f.write(taps[i].contiguous().numpy().tobytes())
                    f.write(struct.pack("<6I", tokens[i], tokens[i if block else i+1], *ids[i]))
            subprocess.run([exe, "--oracle", kind, bundle, fixture], check=True)
            print(Path(bundle).name, "16/16 greedy IDs matched")
