# MAGI-2 ComfyUI planning scaffold

Copy this directory into ComfyUI's `custom_nodes` and restart ComfyUI.
Connect MAGI-2 Loader → Conditioning → Sampler → VideoAudio Decode.
The output is a JSON string. With no adjacent DLL the graph reports
`dry_run` and skips index access. A present DLL that fails to load or
rejects input raises an error.

## Windows x64 build

From the repository root in an x64 MSVC developer command prompt, run

```bat
mkdir build-comfy
cd build-comfy
cl /nologo /LD /EHsc /W4 /WX /std:c++20 /permissive- /I..\include ..\src\models\magi2\magi2_tierstream_capi.cpp
cd ..
python -B tests/magi2_comfy_smoke.py build-comfy\magi2_tierstream_capi.dll
```

Copy the DLL next to the installed `nodes.py` and restart. Use 64-bit Python.
For a synthetic example enter 96 GiB free VRAM, 128 GiB free RAM, 1024 MiB
pinned limit and top-k 8. Enter usable budgets after workspace and host
reserves. The node passes zero additional reserves and zero assumed misses.
The cold SSD field gives the payload if every request misses.

The loader optionally parses a local safetensors index JSON for the tensor
count. Planning uses synthetic projection shapes from the CPU tests.
The native handle owns cache metadata and an idle Windows async reader
until the loader copies the report and destroys the handle. No shard reads,
checkpoint validation, GPU allocation or inference occur. Conditioning and
sampling pass request metadata through the graph. Decode reports the prompt
length and requested steps without returning prompt text or producing media.
