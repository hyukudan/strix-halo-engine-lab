"""Build blocks from logical codes and compare the entire derived GGUF."""
from pathlib import Path
from struct import pack, unpack
import subprocess
import sys
import tempfile


def bf16(x):
    hi, lo = divmod(unpack("<I", pack("<f", x))[0], 65536)
    return pack("<H", hi + (lo > 32768 or (lo == 32768 and hi % 2)))


def block(kind, seed):
    data = bytearray({12: 144, 13: 176, 14: 210}[kind])
    expected = bytearray()
    d = -0.125 if seed else 0.03125
    if kind == 14:
        data[208:] = pack("<e", d)
        for i in range(256):
            scale = (i // 16 * 37 + seed) % 256 - 128
            data[192 + i // 16] = scale & 255
            code = (i * 13 + i // 32 + seed) % 64
            half, within = divmod(i, 128)
            data[64 * half + within % 64] |= (code % 16) << (4 * (within // 64))
            data[128 + 32 * half + i % 32] |= (code // 16) << (2 * (within // 32))
            expected += bf16(d * scale * (code - 32))
    else:
        data[:4] = pack("<ee", d, 0.015625)
        for group in range(8):
            scale, minimum = (group * 19 + 17) % 64, (group * 7 + 4) % 64
            if group < 4:
                data[4 + group], data[8 + group] = scale, minimum
            else:
                data[group] |= (scale // 16) << 6
                data[4 + group] |= (minimum // 16) << 6
                data[8 + group] = scale % 16 + 16 * (minimum % 16)
            for lane in range(32):
                code = (lane * 7 + group + seed) % (16 if kind == 12 else 32)
                if kind == 13:
                    data[16 + lane] |= (code // 16) << group
                data[len(data) - 128 + group // 2 * 32 + lane] |= (code % 16) << (4 * (group % 2))
                expected += bf16(d * scale * code - 0.015625 * minimum)
    return data, expected


def string(s):
    return pack("<Q", len(s)) + s


def aligned(b):
    return b + bytes(-len(b) % 64)


def image(converted):
    meta = string(b"general.architecture") + pack("<I", 8) + string(b"qwen35")
    meta += string(b"general.alignment") + pack("<II", 4, 64)
    meta += string(b"tokenizer.ggml.tokens") + pack("<IIQ", 9, 8, 2) + string(b"a") + string(b"b")
    meta += string(b"general.file_type") + pack("<II", 4, 32 if converted else 15)
    if converted:
        meta += string(b"qwen35.nextn_predict_layers") + pack("<II", 4, 0)
    header = pack("<4sIQQ", b"GGUF", 3, 5, 4 + converted) + meta
    payload = b""
    for kind in (12, 0, 13, 8, 14):
        if kind == 0:
            dims, data = (3,), pack("<fff", -0.0, 1.5, -2.0)
        elif kind == 8:
            dims, data = (32, 1), pack("<e", 0.5) + bytes(range(32))
        else:
            repeats = 1024 if kind == 12 else 1
            dims = (256, repeats + 1)
            data = block(kind, 0)[converted] * repeats + block(kind, 1)[converted]
        header += string(f"tensor{kind}".encode()) + pack("<I", len(dims))
        header += b"".join(pack("<Q", n) for n in dims)
        header += pack("<IQ", 30 if converted and kind >= 12 else kind, len(payload))
        payload += aligned(data)
    return aligned(header) + payload


with tempfile.TemporaryDirectory() as root:
    src, dst = Path(root) / "in.gguf", Path(root) / "out.gguf"
    src.write_bytes(image(False))
    subprocess.run([sys.argv[1], src, dst], check=True)
    if dst.read_bytes() != image(True):
        raise AssertionError("GGUF directory, metadata, padding or tensor bits differ")
