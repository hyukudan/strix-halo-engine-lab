"""Exercise resident, host and disk routes with a sparse full-width expert bank.

--ep2 adds rank-local shards, --graphs checks replayed launches and --pair runs
two rank processes joined over a loopback TCP link."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

unit = 11698176
with tempfile.TemporaryDirectory() as tmp:
    desc = Path(tmp) / "desc.json"
    bank = Path(str(desc) + ".bin")
    with bank.open("wb") as file:
        if os.name == "nt":
            import ctypes
            import msvcrt
            returned = ctypes.c_ulong()
            if not ctypes.windll.kernel32.DeviceIoControl(
                ctypes.c_void_p(msvcrt.get_osfhandle(file.fileno())), 0x900C4,
                None, 0, None, 0, ctypes.byref(returned), None
            ):
                raise OSError("FSCTL_SET_SPARSE")
        file.truncate(512 * unit)
        groups = unit // 34
        for j in range(10):
            file.seek((511 - 55 * j) * unit)
            for matrix in range(2):
                file.write(bytes((i * 19 + j + matrix) % 256 for i in range(256)) * (groups // 16))
                file.write(bytes([116 + (j + matrix) % 3]) * groups)
    part = dict(name="expert", source=0, format="x-nemochonk-mxfp4-e8m0",
                offset=0, stride=unit, bytes=unit)
    n_layers = 4 if "--epoch-scale" in sys.argv else 1
    desc.write_text(json.dumps({
        "schema": "strix-stream/desc-v1", "engine": "nemochonk", "unit_align": 256,
        "sources": [dict(path=bank.as_posix(), align=4096)],
        "layers": [dict(index=l, kind="moe", n_units=512, top_k=10, parts=[part]) for l in range(n_layers)],
    }), encoding="utf-8")
    if "--ep2" in sys.argv:
        with bank.open("rb") as src:
            for rank in range(2):
                shard = Path(str(bank) + str(rank))
                with shard.open("wb") as dst:
                    dst.truncate(256 * unit)
                    for j in range(10):
                        index = 511 - 55 * j
                        if index // 256 == rank:
                            src.seek(index * unit)
                            dst.seek(index % 256 * unit)
                            dst.write(src.read(unit))
                local = json.loads(desc.read_text())
                local["sources"][0]["path"] = shard.as_posix()
                local["layers"][0]["n_units"] = 256
                Path(str(desc) + str(rank)).write_text(json.dumps(local))
    if "--pair" in sys.argv:
        # Rank 0 listens on a free loopback port and rank 1 connects to it.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        specs = [f"tcp-listen:{port}", f"tcp-connect:127.0.0.1:{port}"]
        ranks = [subprocess.Popen([sys.argv[1], "pair", desc, str(rank), specs[rank]]) for rank in range(2)]
        codes = [rank.wait(timeout=600) for rank in ranks]
        if any(codes):
            raise SystemExit(f"EP2 ranks exited {codes}")
    else:
        ops = {
            "--graphs": "graphs",
            "--sweep": "sweep-tiers",
            "--exclusive": "exclusive-tiers",
            "--epoch-scale": "epoch-scale",
            "--pr3": "pr3-seed-prior",
        }
        op = next((ops[flag] for flag in ops if flag in sys.argv), "tiers")
        subprocess.run([sys.argv[1], op, desc], check=True)
