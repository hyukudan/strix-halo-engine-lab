"""CPU planning only. No ComfyUI or accelerator imports at registration."""
import ctypes as ct
import json
from pathlib import Path

DLL = Path(__file__).with_name("magi2_tierstream_capi.dll")


class Budget(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in (
        "free_vram", "free_ram", "workspace", "host_reserve", "pinned_limit",
        "top_k", "ssd_misses",
    )]


def bind(path):
    lib = ct.CDLL(str(path))
    handle = ct.c_void_p
    lib.magi2_create.argtypes = [ct.c_wchar_p]
    lib.magi2_create.restype = handle
    lib.magi2_plan.argtypes = [handle, ct.POINTER(Budget)]
    lib.magi2_plan.restype = ct.c_int
    lib.magi2_stats.argtypes = [handle]
    lib.magi2_stats.restype = ct.c_char_p
    lib.magi2_destroy.argtypes = [handle]
    lib.magi2_destroy.restype = None
    return lib


def plan(index_path, budget):
    if not DLL.exists():
        return {"mode": "dry_run", "reason": "DLL missing", "plan": None}
    lib = bind(DLL)
    stream = lib.magi2_create(index_path or None)
    if not stream:
        raise RuntimeError("MAGI-2 creation failed. Check the optional index path and JSON.")
    try:
        if lib.magi2_plan(stream, ct.byref(budget)):
            raise RuntimeError("MAGI-2 planning failed. Check memory budgets and routing width.")
        return json.loads(lib.magi2_stats(stream))
    finally:
        lib.magi2_destroy(stream)


class Node:
    CATEGORY = "MAGI-2"
    FUNCTION = "run"


class Loader(Node):
    RETURN_TYPES = ("MAGI2_PLAN",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "free_vram_gib": ("INT", {"min": 1, "max": 65536}),
            "free_ram_gib": ("INT", {"min": 1, "max": 65536}),
            "pinned_mib": ("INT", {"min": 0, "max": 67108864}),
            "top_k": ("INT", {"min": 1, "max": 256, "default": 8}),
        }, "optional": {"index_path": ("STRING", {"default": ""})}}

    def run(self, free_vram_gib, free_ram_gib, pinned_mib, top_k, index_path=""):
        budget = Budget(free_vram_gib << 30, free_ram_gib << 30, 0, 0,
                        pinned_mib << 20, top_k, 0)
        return (plan(index_path, budget),)


class Conditioning(Node):
    RETURN_TYPES = ("MAGI2_CONDITIONING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MAGI2_PLAN",),
                             "prompt": ("STRING", {"multiline": True})}}

    def run(self, model, prompt):
        return ((model, prompt),)


class Sampler(Node):
    RETURN_TYPES = ("MAGI2_SAMPLE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("MAGI2_CONDITIONING",),
                             "steps": ("INT", {"min": 1, "max": 10000})}}

    def run(self, conditioning, steps):
        model, prompt = conditioning
        return ({**model, "prompt_chars": len(prompt), "requested_steps": steps},)


class Decode(Node):
    RETURN_TYPES = ("STRING",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sample": ("MAGI2_SAMPLE",)}}

    def run(self, sample):
        report = json.dumps({**sample, "media_generated": False}, indent=2)
        return {"ui": {"text": [report]}, "result": (report,)}


NODE_CLASS_MAPPINGS = {
    "Magi2Loader": Loader, "Magi2Conditioning": Conditioning,
    "Magi2Sampler": Sampler, "Magi2VideoAudioDecode": Decode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Magi2Loader": "MAGI-2 Loader", "Magi2Conditioning": "MAGI-2 Conditioning",
    "Magi2Sampler": "MAGI-2 Sampler", "Magi2VideoAudioDecode": "MAGI-2 VideoAudio Decode",
}
