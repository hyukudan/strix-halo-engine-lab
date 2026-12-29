"""Run from the repository root with the built DLL path."""
import ctypes
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from integrations.comfyui_magi2 import nodes


def graph(index):
    model, = nodes.Loader().run(96, 128, 1024, 8, index)
    cond, = nodes.Conditioning().run(model, "fixture")
    sample, = nodes.Sampler().run(cond, 12)
    report = json.loads(nodes.Decode().run(sample)["result"][0])
    assert report["media_generated"] is False and report["requested_steps"] == 12
    return report


with tempfile.TemporaryDirectory() as directory:
    nodes.DLL = Path(directory) / "missing.dll"
    assert graph("")["mode"] == "dry_run"
    nodes.DLL = Path(sys.argv[1]).resolve(strict=True)
    index = Path(directory) / "index.json"
    index.write_text(json.dumps({"metadata": {"total_size": 1},
                                 "weight_map": {"w": "part.safetensors"}}))
    result = graph(str(index))
    assert result["indexed_tensors"] == 1
    assert result["plan"]["requests_per_step"] == 147456
    lib = nodes.bind(nodes.DLL)
    assert not lib.magi2_create(str(index.with_suffix(".missing")))
    stream = lib.magi2_create(None)
    assert stream
    try:
        assert lib.magi2_stats(stream) is None
        budget = nodes.Budget(96 << 30, 128 << 30, 8 << 30, 16 << 30, 1 << 30, 8, 1)
        assert lib.magi2_plan(stream, ctypes.byref(budget)) == 0
        stats = json.loads(lib.magi2_stats(stream))["plan"]
        assert stats["device_slots"] == 46997 and stats["ssd_bytes_per_step"] == 1769472
        budget.top_k = 0
        assert lib.magi2_plan(stream, ctypes.byref(budget)) != 0
        assert lib.magi2_stats(stream) is None
    finally:
        lib.magi2_destroy(stream)
    print("PASS MAGI-2 ctypes and four-node CPU smoke")
