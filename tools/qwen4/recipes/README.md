# Qwen4 target weight recipes

Use a BF16 release directory with the Qwen4 converter. The recipe ID appears in the conversion
receipt. The target file is selected explicitly when launching the engine.

| Recipe | Pack ID | Target storage |
| --- | --- | --- |
| [q8hc.json](q8hc.json) | `qwen4-strix-q8hc-v1` | Q8_0 experts, dense weights, indexer and PLE. BF16 hyper-connection matrices. FAST qualification pending. |
| [g5.json](g5.json) | `qwen4-udplus-g5-q5ple-v1` | Existing G5 TURBO storage. Q5_K gate/up, copied Q5_K or Q6_K down, Q5_1 PLE table. |
| [g5-q8ple.json](g5-q8ple.json) | `qwen4-udplus-g5-q8ple-v1` | G5 with the PLE table stored Q8_0. Same TURBO class as G5. Gate v2 is not run on this table. |

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4-strix-q8hc-v1.gguf \
  --recipe tools/qwen4/recipes/q8hc.json --receipt qwen4-strix-q8hc-v1.json
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf \
  --recipe tools/qwen4/recipes/g5.json --recipe-source G5_BASE.gguf --receipt g5.json
```

`G5_BASE.gguf` is the split-layout GGUF used as the basis of G5. The recipe regenerates gate/up
from the release in blocks 0–23 and copies the original Q5_K gate/up in subsequent blocks. It
copies all down tensors, preserving their per-block formats and quantized bytes. The converter
checks source tensor names, shapes, permitted formats and file extents before writing.

Version 1 requires one format for each tensor class. `dense` covers attention, GDN and shared
experts. `embedding_head`, `hc` (block mixers), `hc_output`, `indexer`, `ple_proj`,
`expert_gate_up` and `expert_down` cover the other matrix classes. `ple_table` covers the n-gram
lookup table. `aux` is F32 for norms, router, convolution and state parameters. An expert class
may declare accepted `copy` formats. Add `format` and a zero-based `copy_from_block` to quantize
the earlier blocks from BF16. Gate and up share a rule so their storage types agree.

An existing pack needs no second conversion to change its PLE table. `--repack-ple` copies every
other byte and stores the table from the BF16 values of a reference file of the same checkpoint.
The result equals the bytes of the matching recipe.

```sh
python3 tools/qwen4/convert.py --repack-ple qwen4fix4-g5.gguf qwen4fix4-g5-q8ple.gguf   --ple-type q8_0 --ple-source QWEN4_BF16.gguf --ple-stats --jobs 16 --receipt g5-q8ple.json
```

The converter compares sampled rows of the BF16 source, stored in the pack's current table type,
with the pack's own rows before writing. `--ple-stats` adds the storage error of the written table
against BF16 to the receipt, for the whole table and for each n-gram head.

Use `--plan-only` for preflight sizing. Recipes specify the entire target. Use the existing
`--pack` and its overrides for individual experiments. When requested with `--mtp-out`, the
converter emits the standard Q8_0 drafter sidecar alongside the recipe target.
