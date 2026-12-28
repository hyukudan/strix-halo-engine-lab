"""Sparse, full-shape checkpoint. Exercise all slots, two correct drafts and a correction."""
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


def sparse(stream):
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
        returned = ctypes.c_ulong()
        # FSCTL_SET_SPARSE. Fail closed before extending a large file on Windows.
        if not ctypes.windll.kernel32.DeviceIoControl(
                handle, 0x900C4, None, 0, None, 0, ctypes.byref(returned), None):
            raise ctypes.WinError()


def checkpoint(root, schema):
    header = {}
    pos = 0
    for name, (dtype, shape) in schema.items():
        size = math.prod(shape)*{"BF16": 2, "F32": 4, "U8": 1}[dtype]
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[pos, pos+size])
        pos += size
    raw = json.dumps(header).encode()
    raw += b" "*(-len(raw) % 8)
    with (root/"rows.safetensors").open("xb") as f:
        sparse(f)
        f.write(struct.pack("<Q", len(raw))+raw)
        base = f.tell()
        f.seek(base+pos-1)
        f.write(b"\0")

        def one(name, row=0, col=0):
            t = header[name]
            offset = row*t["shape"][-1]+col
            assert offset < math.prod(t["shape"]) and t["dtype"] == "BF16"
            f.seek(base+t["data_offsets"][0]+2*offset)
            f.write(struct.pack("<H", 0x3f80))

        # Zero sublayers leave a positive diagonal residual. A one-hot embedding
        # and a shifted LM head give an analytic greedy sequence.
        for j, token in enumerate([35909, 1000, 1001, 1002]):
            one("tok_embeddings.weight", token, j)
            one("output.weight", 1000+j, j)
            for key in ["norm", "mtp_norm_e", "mtp_norm"]:
                one(key+".weight", 0, j)
            # Last draft predicts 1000 instead of 1003.
            one("mtp_linear.weight", j if j < 3 else 0, j)
    index = dict(metadata=dict(total_size=pos), weight_map={k: "rows.safetensors" for k in header})
    (root/"consolidated.safetensors.index.json").write_text(json.dumps(index))


def language_shapes(path):
    if path.is_file():
        return json.loads(path.read_text())
    # Extract the fixture schema from original safetensors headers without
    # loading tensor bodies. A pre-extracted schema works on a smaller host.
    shapes = {}
    for shard in path.glob("*.safetensors"):
        with shard.open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        for key, tensor in header.items():
            if not key.startswith(("layers.", "mtp_", "tok_embeddings.", "output.",
                                   "wide_residual_readout.", "norm.")):
                continue
            if ".experts." in key and int(key.split(".experts.")[1].split(".")[0]) >= 10:
                continue
            shapes[key] = tensor["dtype"], tensor["shape"]
    return shapes


def model(root, assets, shapes):
    # Schema maps each language tensor name to [wire dtype, extents]. Only experts
    # 0..9 are needed because the zero router breaks ties by ascending ID.
    for name in ["params.json", "tekken.json"]:
        shutil.copyfile(Path(assets)/name, root/name)
    checkpoint(root, language_shapes(Path(shapes)))


if __name__ == "__main__":
    exe, assets, shapes = sys.argv[1:]
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        model(root, assets, shapes)
        for mode in [[], ["--target-only"]]:
            run = subprocess.run([exe, "--model", root, "--prompt", "hello", "--tokens", "4",
                                  "--ram-total-gib", "3", "--vram-total-gib", "2", *mode],
                                 capture_output=True)
            print(mode, run.returncode, run.stderr, flush=True)
            if run.returncode or run.stderr.split() != [b"1000", b"1001", b"1002", b"1003"]:
                raise AssertionError("greedy token mismatch")
