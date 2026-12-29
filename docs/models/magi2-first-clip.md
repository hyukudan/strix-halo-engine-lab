# First MAGI-2 clip on Windows

Use PowerShell 7.2+, CUDA builds of `strix-magi2-prompt-export` and
`strix-magi2-t2v`, and FFmpeg with libx264 and FFprobe. Put executables
on PATH or in `-BinDir`. The first conversion also needs `gguf_kquant_to_bf16`.
The launcher needs no Python. Run from the repository root.

```powershell
pwsh -File ./scripts/run_magi2_t2v.ps1 -BinDir ./build/Release `
  -ModelDir ./assets/MAGI-2-NVFP4 -Encoder ./assets/text-kquant.gguf `
  -Vae ./assets/turbovaed.safetensors -WorkDir ./clips `
  -Device 1 -Prompt $env:VIDEO_PROMPT
```

Set `VIDEO_PROMPT` to your text first. Verify CUDA ordinal 1 maps to the
intended GPU in this shell. Both CUDA programs receive the same positive
ordinal. Defaults are 512x512, 17 frames, 16 steps and 25 fps, silent.
Use multiples of 16 for `-Width` and `-Height` and 4n+1 for `-Frames` (minimum 5).

Point `-ModelDir` at the read-only directory containing
`model.safetensors.index.json` and its sibling shards. If `magi2.json`
exists, the runner reads that layout directly. Otherwise the launcher
writes native defaults and a copy of the index in a fresh run directory.
The loader requires sibling filenames, so each shard gets a file symlink.
Enable Windows Developer Mode or use an account with symlink permission.
Link failure stops staging. Shard payloads are never copied.

The VAE defaults to `turbovaed.safetensors` in the model directory. A sole
GGUF there is detected as the conversion input. An existing
`<WorkDir>/encoder-bf16.gguf` takes precedence over `-Encoder`. Use a separate
writable work directory outside the model store for each encoder.

The launcher checks runner help on stdout for each W11-40 option and
passes advertised options individually (`--cache-vram-gib auto`,
`--cache-ram-gib auto`, `--io-threads 8`, `--stats`). Older builds warn
for each omission and retain their own defaults.

The printed run directory holds prompt features, raw RGB, `clip.mp4` and
`frames.txt`. Wait for the verified message. FFprobe checks dimensions,
decoded count and rate. FFmpeg checks every decoded frame for luma
percentile spread (P90 minus P10 at least 2) and every adjacent pair for
mean absolute luma change of at least 0.1. Static or dark scenes can fail
these smoke checks. They do not establish model fidelity.
