# Vision tower adapters

Image input is built once in shared code. A model family contributes one *adapter*: a small class that states
what is specific to its tower and runs nothing itself.

| Layer | Shared home | What the adapter supplies |
|---|---|---|
| Decode, resize, normalise, patchify | `include/strix/vision/{image,preprocess}.hpp` | resize rule, resampler, mean and standard deviation, patch size and row order |
| Weights | `include/strix/vision/gguf_weights.hpp` (`GgufWeights`, any GGUF tower) | tensor names (`bind`) |
| Tower | `include/strix/vision/encoder.hpp` (`ReferenceEncoder` on the host, `Encoder` on HIP); `include/strix/vision/encoder_cuda.hpp` (`CudaEncoder` on CUDA, arithmetic `vision-cuda-f32-v1`); step order in `src/vision/encoder_plan.hpp` | `EncoderConfig` |
| Projector | `DenseOps::linear` of the backend in use | which rows are merged, which linears run, the special rows |
| Rows in the prompt | `include/strix/session/embed_rows.hpp` | `SpanLayout`: one role and position per row, the token id the rows count as |
| Cache | `include/strix/vision/embed_cache.hpp` | `identity()` |

The interface is `strix::vision::VisionAdapter` (`include/strix/vision/adapter.hpp`). Shared code names no family.

## CUDA tensor attention

Set `STRIX_CUDA_VISION_FLASH=1` before startup to try shared bidirectional flash
on the CUDA tensor path. Full-core builds accept aligned D64 and D128 heads.
Other shapes and standalone tower builds retain compensated cuBLAS attention.
Unset the switch or set it to `0` (default) and restart to restore cuBLAS.
The scalar tower is unchanged.

This FAST candidate rounds operands to BF16 and uses FP32 online softmax.
It reuses the existing scratch reservation without writing a score matrix.
Low-contrast tile fidelity, the quality gate and workload timing remain pending.

## Writing an adapter

1. **Validate the file.** A strict validator in the family's model source (metadata keys and types, value ranges,
   exact tensor inventory), as `deepseek41::validate_vision` does. Admission by digest stays where the family
   already pins its files.
2. **`config()`**: fill `EncoderConfig` from the validated metadata. Check `vision::hip_supported(config)`.
   A checkpoint that norms the embedded rows (patch embedding plus position addend) before the first block, such
   as a `ln_pre`, sets `embed_norm` and binds `embed_norm_w` / `embed_norm_b`; the HIP runner applies it with the
   same norm kernel as the blocks, in place, and the host reference after the addend. A tower that norms each
   head's q and k over the head dimension before the rotary step sets `qk_norm` and binds `q_norm_w` / `k_norm_w`
   (`[head_dim]`, shared by the heads); the host reference and the HIP runner implement it (one wave per head
   vector, in place after the qkv linear), `cuda_supported` refuses it.
3. **`bind()`**: map tensor names to `EncoderWeights` through a `WeightSource` (`GgufWeights` for GGUF files,
   `LookupWeights` over a `weight::TensorLookup` for safetensors: each tensor read once to owned FP32). `GgufWeights` returns a tensor
   with GGUF dimensions `(d0, ..., dn)` as the matrix `[dn][d0 * ... * d(n-1)]`, which is the source framework's
   `[out][in...]` weight; a flattened convolution weight therefore has features in (channel, frame, y, x) order,
   the order `vision::patchify` emits. Open the file with a `vision::HostBudget`: the file length is checked
   against `max_bytes` (and against `exact_bytes`, the pinned length, when the family pins its file) before a byte
   is allocated, then the bounded header is validated, then the bytes are read.
4. **`patches()`**: `ResizePolicy::target`, `vision::resize`, `vision::normalize`, `vision::patchify`, then the
   patch coordinates. Refuse an image the rule cannot represent with `std::invalid_argument`. Call
   `vision::check_grid_axes` before the resample: a patch coordinate is 16 bits, so an axis is at most 65,536
   patches whatever the token limit allows.
5. **`project()`**: receives the tower output and the grid it came from. Build the projector input (merge,
   unshuffle, pool), call `dense.linear` for every linear so the host reference and the device share the graph,
   and write the rows in span order, special rows included. The grid is a caller's argument: start with
   `vision::checked_merged_grid(grid, merge, max_tokens)` (64-bit products, positive axes, `rows` equal to the
   product, the token limit) and size every buffer from its result. `layout()` does the same.
6. **`layout()`**: the same span as roles and positions. Row count and order must equal what `project()` writes.
7. **`device_options()`** (optional): a policy bit of the device arithmetic the tower needs, found by the gate.
8. **`identity()`**: the weights digest plus everything that changes the rows. Cached rows and prefix entries
   are keyed by it, so a changed parameter can never reuse old rows. State a float parameter by its bit
   pattern, not by a rounded decimal, and refuse a non-finite one.
9. **Tests**: a host test on a small synthetic tower with the real tensor names (projector against a direct
   computation, layout, resize table, cache key, refusal of malformed grids and files), and a gate on the real
   file. Gates compare tensors with `vision::abs_diff` (`include/strix/vision/compare.hpp`): a NaN or an infinity
   on either side is a failure, it never disappears in a maximum.

A family that needs something the interface does not carry extends the shared interface; it does not work around
it inside the adapter.

The cache key ends with `EncoderBackend::arithmetic()`. For the HIP runner that string states every option that
changes its rows (`Encoder::effective_arithmetic(const EncoderOptions&)`): the attention terms, split activations
(`-split-v1`), the key order (`-keys-v1`), the device projector (`-project-device-f64-v1`) and the packed-cell
device projector (`-packed-v1`). The device projector suffix is present only when the device chain runs: a family
with a packed-cell projector sets `EncoderOptions::packed_cell_projector`, and without `-packed-v1` its string is the
one of the host projector graph. Two runners built with options that give other bits never share a key; the strings
of the option sets without split activations are the ones recorded before.

### Single-axis image prefixes

The DS41 and GLM paired servers use `vision::image_cache_key` for image turns.
Each image contributes keys derived from its projected BF16 rows, width, vocabulary
token and row indices. Local handles may differ across ranks. Later images leave
earlier keys intact. DS41 restores dead image tokens for Engram and uses device
prefill for a suffix containing new images. Device verification of warm and cold
tokens, logits and KV state remains pending.

DS41 includes projector scratch, pinned inputs, the retained file, the row cache
and splice growth in rank-specific sizing. The follower budgets its frame ledger.
For deployment and pair selection, supply the vision file on each candidate so
both planners can read its header. Only the serving lead loads the tower.

### Forms of the HIP runner

`EncoderForms` (`include/strix/vision/encoder.hpp`) reads the switches once per process.
The first five forms in the table default to on. Set any of them to 0 before startup
to disable it. The remaining forms default to off. Explicit `EncoderForms{}`
selects the reference schedule for comparisons. The schedule forms keep the same arithmetic identity. Run
`strix-vision-encoder-hip-tests --forms-gate` on a device to compare hidden rows, taps and projector linears
byte for byte. It also checks the two separate arithmetic identities against the reference gate.
`strix-vision-schedule-hip-tests` exercises the shared K16 panel layouts, grouped projection tiles,
multi-wave attention, FP32 row reduction and inverse temporal patch mapping on synthetic data.
`--bench` on that test times paired schedules only after comparing their output bytes and guard regions.

| Switch | Form | Rows |
|---|---|---|
| `STRIX_VISION_HILO=1` | split activations in one GEMM pass (`f16_dense_tall` hi/lo chains, unblocked merge) instead of two passes and a remainder kernel | same bits by construction |
| `STRIX_VISION_MLP_PAIR=1` | SwiGLU in the store of the first MLP GEMM (pair store); needs `mlp_width % 16 == 0` and, with split activations, `STRIX_VISION_HILO=1` | same bits by construction |
| `STRIX_VISION_NORM_WAVE=1` | norm kernel with the row in registers and wave-shuffle reductions (widths up to 2048) | same bits by construction |
| `STRIX_VISION_COLUMN_FAST=1` | GEMM grid with the column blocks of a row block dispatched together | same bits (same kernel body) |
| `STRIX_VISION_PACK_TILED=1` | transpose V in local memory and store vectors of eight adjacent slots, including the low term when requested | same slot order and rounding |
| `STRIX_VISION_STAGE_F16=1` | non-split GELU-tanh towers with the fused linear epilogue store the existing FP16 GEMM operands at normalization, attention compaction and the first MLP store | same FP32 expressions, FP16 cast and ascending products |
| `STRIX_VISION_KEY_RANGE=1` | attention reads the keys in storage order (the dense flash fixed key range), K and V^T stored once instead of twice | other bits, identity `-keys-v1` |
| `STRIX_VISION_PROJECT_PACKED=1` | packed-cell merge projector as a device chain on resident hidden rows (Qwen4, Inkling 2 axial) | other bits (device FP64 activation), identity `-packed-v1` |

The staged projections use the column-first grid of the shared 64-column input
tiles. In a short final MLP chunk their physical row pitch stays at the planned
chunk size. The output of the last normalization and all residuals stay FP32.
For a complete synthetic tower, run `strix-vision-encoder-hip-tests --schedule-bytes
128 1 FILE` with each schedule in a fresh process. Compare all hidden bytes.
For a Qwen4 projector use the HIP gate's `--device-hidden FILE` and
`--device-rows FILE` outputs to compare both stages on the same image.

For the opt-in two-term attention with head width 72 or 80, eight waves share a staged
key/value tile. Each lane prefetches at most one 16-byte piece per plane. A wave keeps
its 16 consecutive queries, key mask and ascending key-tile sequence. The one-term
schedule and two-term width 64 retain four waves.

`STRIX_VISION_WARMUP` (default 1) runs one grey image through the tower when a server prepares it at start
(`vision::prepare_backend`; DeepSeek V4.1 and the Qwen HIP HTTP server); `0` keeps the preparation of the projector
panels and the workspace and skips the image. `STRIX_VISION_PROJECT_DEVICE=0` runs the merge projector as the host
graph over the runner's linears.

## DeepSeek V4.1

`src/deepseek41/vision_adapter.{hpp,cpp}`, validator `deepseek41::validate_vision`, host test
`deepseek41-vision`, gate tool `strix-deepseek41-vision-gate` with the reference dumps of
`tools/vision/ds41_ref.py`.

Read from the file: 32 blocks, width 1024, 16 heads, RMSNorm (weight only, epsilon 1e-6), fused `wqkv` and `wo`
with bias, gated SwiGLU 2816 without bias, 2D rotary positions with base 10000, patch 14, a final norm, a 3x3
merge into `aligner.w1` (9216 to 5120) and `aligner.w2` (5120 to 5120), three learned rows (`image_start`,
`image_newline`, `image_end`), at most 1024 image rows, at least 295936 pixels, image token id 129264.

Measured on the tensors: the patch weight is laid out (channel, y, x) (neighbouring weights correlate along
those axes and not along the alternative); the aligner input is channel-major, index `c * 9 + slot` (the column
norms follow a 3 x 3 pattern in the slot and are flat otherwise).

**Not stated by the file.** These come from the reference implementation that ships inside the checkpoint
(`inference/image_processor.py`, `inference/vision.py`, at the revision named by the file's
`general.source.url` and `general.source.revision`); `tools/vision/ds41_ref.py upstream` runs that code on the
vision tensors and `compare` measures our rows against it. Each is a field of `deepseek41::VisionRecipe` or a
rule of the adapter, and part of the adapter identity:

| Parameter | Value | Status against the reference code |
|---|---|---|
| Canvas size | an image under 295936 pixels is scaled up (`int()` of each side); each side is rounded up to a multiple of 14, not of 42; a canvas whose span would exceed 1024 rows is shrunk to the largest one that fits; an extreme aspect ratio collapses to one column or one row of cells | was wrong (both sides to multiples of 42, aspect not kept), corrected |
| Placement | the image keeps its aspect ratio inside the canvas (`ImageOps.pad`): bicubic with antialias, centred, margin grey 127, sizes and offsets rounded half to even | was wrong (stretched to the canvas), corrected |
| Mean, standard deviation | 0.5, 0.5 per channel, as `(v / 255 - 0.5) / 0.5` with a true division | confirmed; the reciprocal form differed in the last place |
| Pixel precision | the normalised pixels are rounded to BF16 before the patch embedding | was missing, corrected |
| Row limit | the whole span (image rows, row ends, start, end) is at most 1024 rows | was wrong (1024 image rows), corrected |
| Partial cells | a grid that is not a multiple of 3 is completed with zero rows on the right and at the bottom before the aligner | was missing, corrected |
| SwiGLU halves | first half of `mlp.w1` is the gate | confirmed |
| Rotary layout | row angles then column angles, 16 frequencies per axis, pairs `(i, i + 32)` | confirmed |
| Aligner activation | GELU (exact, erf) | confirmed |
| Slot order in a 3 x 3 cell | `c * 9 + dy * 3 + dx` (`unfold` on channel, y, x) | confirmed |
| Span | start, each grid row followed by the row end (also the last), end; 1D positions | confirmed |

The reference rounds every linear to BF16; the adapter's FP32 reference rows are compared with the reference code
run in FP32, and its own BF16 run measures what that arithmetic alone moves (see the status table). The
transformers package has no model code for this family: the checkpoint's own files are the reference.

Image input for this family is still not advertised by any service: the judge of the device arithmetic on images
with flat areas (per-row minimum or a language-model gate) is an open decision, see the status table.

### Gate

```
python3 tools/vision/ds41_ref.py images --out REF
python3 tools/vision/ds41_ref.py preprocess --out REF
python3 tools/vision/ds41_ref.py encode --out REF --model VISION.gguf
python3 tools/vision/ds41_ref.py upstream --out REF --model-dir CHECKPOINT [--dtype bf16] [--patches ours]
python3 tools/vision/ds41_ref.py compare --out REF --a "" --b upstream
strix-deepseek41-vision-gate --model VISION.gguf --ref REF --backend host --only rings_graph
strix-deepseek41-vision-gate-hip --model VISION.gguf --ref REF --backend hip
```

Dump comparison retains the recorded span count, including recipes without a final newline. New dumps
write per-case `.layout.json` files with merge factor, recipe and feature widths. Legacy untagged dumps
without that metadata retain the default merge factor of three; regenerate non-default dumps before comparison.
`compare` reports compared/skipped tensor counts. `--strict --max-rel-l2 LIMIT` requires nonempty,
complete coverage, recorded feature widths, finite numerical results within that limit and exact special rows
(the default limit is zero). This checks dump agreement; source and weight provenance still need independent
verification, particularly when assembling a dump set with `--only`.

`encode` is an independent FP32 implementation in numpy, not the upstream code: it proves the wiring of the
shared tower and of the adapter, and it is the FP32 reference the device arithmetic (`vision-f16-v1`, class
FAST) is judged against. Thresholds: preprocessing max difference 1e-6 on the patch tensor; host backend
cosine at least 0.99999 per row; device backend mean cosine at least 0.9995, minimum 0.998, relative L2 at most
2 %; the special rows bit-equal to the file.

### Gate status on the pinned file

| Check | Result |
|---|---|
| Admission and strict validation | pass (266 tensors) |
| Preprocessing against Pillow, 6 images | patch tensor bit-equal |
| Host FP32 tower + adapter against the numpy implementation | cosine 1.000000, relative L2 0.00000 (rows differ only by their BF16 storage) |
| Device arithmetic `vision-f16-v1`, 7 images | single FP16 operands: 4 pass, 3 fail the row minimum; split activations: 1 of the 5 run fails it |
| Device arithmetic `vision-f16-attn2-v1` (opt-in: split activations + two-term attention), 7 images | **pass**: row minimum at least 0.999800, mean at least 0.999997, relative L2 at most 0.2 % |
| Reference processor (checkpoint code), 6 images | patch tensor bit-equal (maximum difference 0), same grids, including grids with partial cells |
| Reference model in FP32, 7 images, same patches | tower and rows cosine 1.000000, row minimum at least 0.999994, relative L2 at most 0.0002; special rows bit-equal |
| Reference processor + model in FP32 against `preprocess` + `encode`, 6 images | rows cosine 1.000000, row minimum at least 0.999999, relative L2 at most 0.0001 |
| Reference model in its own BF16 arithmetic against its FP32 run, 7 images | row minimum 0.69 to 0.997, relative L2 2.4 % to 18 %: no image meets the device thresholds |

The device failures are on images with large flat areas (a smooth gradient, an upscaled 16 x 16 image, smooth
rings): the mean cosine stays at or above 0.998 while single rows fall far below it (row minimum 0.925, 0.996 and
0.978). `--diagnose` of the gate tool compares the residual stream after selected blocks with the host reference:

- Through block 11 the error is small and uniform, but already 30 times larger without split activations
  (relative L2 0.013 against 0.0003): on a flat patch the linears subtract large, nearly equal terms, so the
  rounding of a single FP16 operand is a large fraction of the result.
- Between blocks 12 and 15 the tower forms a few rows of very large norm (about 1000 against a median of 7).
  Which rows those become is decided by small differences between nearly identical patches, so the rounding
  error flips the choice: 69 of 1521 rows leave the reference at block 15 without split activations, 1 with them.

The error is therefore clustered in rows, input dependent and a precision effect, not a wiring fault. The adapter
requests split activations (`device_options()`); with them the gradient and the upscaled image pass and the rings
image misses the minimum on one row (0.9969; mean 0.99999, relative L2 0.3 %). With the two-term attention
below, the device arithmetic passes the gate on all seven images.

### Tower attention precision (two-term operands)

With split activations one row still failed: row 40 of the upscaled 16 x 16 checkerboard (cosine 0.9958 against
the 0.998 minimum). That row comes from a high-norm outlier token (norm 0.80 against a median 0.16), and its error is
the single FP16 rounding of the attention operands. A host model of the device rounding (`--rounding attention:QKVP`
of the gate tool, FP16 terms per operand Q, K, V, P) attributes it: rounding Q alone gives 0.9893, K alone 0.99999,
V alone 0.99996, P alone 0.999998. The rounding of the outlier's query, amplified by the softmax, carries the error.

With `STRIX_VISION_ATTN_TERMS=2` the tower attention carries Q, K, V and P as two FP16 terms (hi + lo, lo = the FP16 rounding of
the remainder; the shared mechanism `tile::to_operand2` that the key-split sparse core already uses). Every product
runs as hi.hi + hi.lo + lo.hi, at three times the attention WMMA. The gain is conditioned on format and range, not a
fixed figure: per FP16 operand the error goes from max(2^-11 |x|, 2^-25) to max(2^-22 |x|, 2^-25), so per product
from about 2^-10 |ab| to about 3 x 2^-22 |ab| while the remainders are normal FP16 (|x| above about 2^-3); smaller
values keep the 2^-25 absolute floor and below 2^-14 two terms equal one. The FP32 WMMA chain adds about 2^-24 per
step relative to the sum of |a_i b_i|, so a score with cancellation keeps a large relative error in both forms.
`src/attn_core/two_term_model.hpp` holds the bounds and a host model of the three products in the core's order
(gate `--rounding order1|order2`); the operand-only model (`--rounding attention:QKVP`) stays as the diagnostic. Host model with two terms: row 40 at 0.999998; device: 0.999800, and all seven images pass at the unchanged
threshold.

| Switch | Value | Rows | Cost on the minimum image (1,550 patches, steady) |
|---|---|---|---|
| `STRIX_VISION_ATTN_TERMS=2` (opt-in) | two-term attention, arithmetic `vision-f16-attn2-v1` | encoder gate passes; the preprocessing re-check fails, so not the default yet | attention core 23 -> 48 ms; encode about 207 -> 236 ms |
| `STRIX_VISION_ATTN_TERMS` unset or `1` (default) | one-term attention, arithmetic `vision-f16-v1`: faster, lower precision | byte-equal to the previous rows | as before |

The value is resolved once (`vision::attention_terms_from_env`) and is the default of every `EncoderOptions`, so the
server, the command-line tools and the memory plan see the same value; any other value is rejected. The two-term
form holds the lo terms of K and V^T on the device (2 x key slots x heads x head dim x 2 bytes, 12 MiB at 1,550
patches). The arithmetic name is part of the image cache key, so rows cached under one form are never served for the
other. Other vision adapters on the shared encoder get the same default.

Measured tower time on one node (warm, no per-layer synchronisation): 111 ms for 1,521 patches (the minimum
image), 388 ms for 3,888, 1,907 ms for 9,216 (the token cap); about 2.1 x, 1.8 x and 1.4 x that with split
activations. The aligner adds 22 to 83 ms.

## GLM-5.3 Flash

`src/glm/vision/glm_vision.{hpp,cpp}`, validator `glm::validate_vision`, host tests `glm5-vision` and
`glm5-embed-splice`, host tool `strix-glm5-vision`, device tool `strix-glm5-vision-hip` (HIP builds), gate inputs
`tools/vision/glm5_ref.py`.

The tower ships as a separate GGUF projector file (`general.architecture = clip`, `clip.projector_type = glm5v`),
stored as FP32, FP16 or BF16; a quantized file is refused. Its serve binding takes an `EncoderBackend` from the
shared tower rule (`include/strix/vision/tower_backend.hpp`, `choose_tower` / `make_tower_backend`): the shared FP32
host reference (`ReferenceEncoder`, arithmetic `vision-ref-f32`, on the CPU) under the exact profile (the default),
`--profile quality`, `--baseline`, `STRIX_VISION_CPU=1`, a build without the HIP runner or a shape the runner does
not take; the shared HIP runner (`vision::Encoder` through `include/strix/vision/hip_tower.hpp`, which implements the
per-head q/k norm this tower needs) under `--profile fast` and `turbo`. The CUDA tower refuses q/k norm, so a CUDA
build keeps the host reference.

The projector's merge, norm and activations are host steps of the adapter; only its five linears reach the backend
(`DenseOps::linear`, panels prepared at start by `prepare_backend`). The adapter states that in `device_options()`
(`EncoderOptions::host_projector`), so the runner's identity for this family is `vision-f16-v1` (`-attn2`, `-split`,
`-keys` as selected) and never carries a device projector suffix. The device tower is class FAST: its rows are not
bitwise the reference rows, they key their own embed cache entries, and no device receipt exists for this family yet
(gate status below).

| Stage | Shared component | Model-specific code |
|---|---|---|
| Decode PNG / JPEG | `vision::decode` | none |
| Canvas and resample | `vision::resize` (bicubic, antialias) | the canvas rule (`VisionAdapter::target`), image at the top left on black |
| Normalise, patchify | `vision::normalize_div255`, `vision::patchify` (2 frames, 2x2 block order) | mean and standard deviation from the file |
| Patch embedding | tower linear over the flattened patch | the two patch kernels joined as one `[width][channel][frame][y][x]` weight |
| Blocks | `ReferenceEncoder`: RMSNorm, attention with per-head q/k norm (`EncoderConfig::qk_norm`) and 2D rotary positions, clamped SwiGLU (`swiglu_limit`) | tensor names; q, k and v joined when the file stores them apart; `[gate \| up]` joined; zero rows for a bias a block lacks |
| Rotary angles | `VisionAdapter::positions` hook | the FP32 product chain `pos * s * s ...` per axis |
| Projector | `DenseOps::linear` for its five linears, `vision::activate` (GELU) | 2x2 merge layout, LayerNorm, clamped SwiGLU |
| Span | `vision::span_embed_rows`, `session::EmbedRows` | image rows only; begin and end markers are vocabulary tokens |
| Rows to the engine | `session::EmbedSplice`, `session::enqueue_embed_splice`, embed rows file | `Engine::set_embed_rows`, row ownership under sequence-parallel prefill, the drafter's next-row embedding |
| Serving | `vision::ApiMediaBridge`, `vision::EmbedCache`, virtual ids and `session::resolve_embed_run`, `pair::EmbedFrame` | `--vision`, the frame after a prefill chunk's tokens in the GLM control channel (`kPrefillEmbeds`) |

Files under the model directory and why they are not shared: `src/glm/vision/glm_vision.{hpp,cpp}` (the file
contract, tensor names and projector of this family), `src/glm/engine/glm_embed_splice.hpp` (which rows a rank of
the GLM pair embeds, a property of its prefill schedule, and the drafter's row shift),
`src/glm/serve/glm_serve_vision.hpp` (the stack of this family's adapter and the binding of the shared frame and
resolver to the GLM control channel). Shared pieces this work adds: `EncoderConfig::qk_norm`, the embed rows file,
`ApiMediaOptions::part_prefix` / `part_suffix` (template text around an item's placeholder).

Read from the file: block count, width, head count, MLP width, projection width, patch size, merge size (2 when
absent), the pixel bounds of the canvas, the norm epsilon, the SwiGLU clamp, mean and standard deviation, and from
the tensor inventory: fused or separate q/k/v, which biases exist, a `v.pre_ln` / `v.post_ln` norm, the merge
width and the projector MLP width. The validator refuses an unknown tensor, a missing one, a shape that differs
and a file whose MLP activation is not SiLU.

**Not stated by the file.** Each is a field of `glm::VisionRecipe` or a rule of the adapter, part of the adapter
identity, and taken from the reference implementation of this file format:

| Parameter | Value |
|---|---|
| Canvas | each side rounded up to a multiple of patch x merge; under the minimum area the image is scaled up by `sqrt(min / area)` (sides rounded up) first; over the maximum, the largest content height whose aligned canvas fits, the width following the aspect ratio (an aspect ratio no canvas holds collapses to one cell) |
| Placement | the image is scaled to fit the canvas, never up once it has the minimum area, sizes rounded down; top left; margin black; an image already of that size is not resampled |
| Resampler | bicubic with antialias (the separable 8-bit resampler of `vision::resize`) |
| Pixels | `(v / 255 - mean) / std` in FP32 with a true division |
| Patch rows | 2x2 block order: block row, block column, then row and column inside the block |
| Rotary positions | base 10000, `head_dim / 4` frequencies per axis, row angles then column angles, pairs `(i, i + head_dim / 2)` |
| Projector | merge feature `c * 4 + dy * 2 + dx`; linear without bias; LayerNorm epsilon 1e-5; GELU (exact, erf); SwiGLU with the tower's clamp |
| Span | image rows only, 1D positions; the prompt carries `<\|begin_of_image\|>` (154830) and `<\|end_of_image\|>` (154831) as tokens and one `<\|image\|>` (154854) per row |

### Gate

```
python3 tools/vision/glm5_ref.py synth --out REF      # synthetic files (needs the gguf Python package)
python3 tools/vision/glm5_ref.py images --out REF
strix-glm5-vision encode FILE.gguf REF/NAME.png OUT.rows --f32 REF/NAME.f32 --patches REF/NAME.patches
python3 tools/vision/glm5_ref.py compare REF/NAME.f32 OTHER.f32 --min-cos 0.9999 --max-rel-l2 1e-2
```

The device tower against the host reference, on a HIP build with a GPU (the two `--f32` files of one image):

```
strix-glm5-vision     encode FILE.gguf IMAGE.png HOST.rows --f32 HOST.f32
strix-glm5-vision-hip encode FILE.gguf IMAGE.png DEV.rows  --f32 DEV.f32
python3 tools/vision/glm5_ref.py compare HOST.f32 DEV.f32 --min-cos 0.9999 --max-rel-l2 1e-2
```

`--reference-f16-conv` is a diagnostic arm: the reference implementation of the file format rounds the inputs of its
two convolution-shaped linears (patch embedding, 2x2 merge) to FP16; the arm models that, as another recipe with
another identity. The default keeps every operand FP32.

### Gate status

No GLM-5.3 Flash projector file was available where this was written: the checks below ran on four synthetic files
(`synth`: separate and fused q/k/v, with and without biases, with `v.pre_ln` / `v.post_ln`, FP32 and FP16
storage) and the eight images of `images`, on one x86 host, CPU only.

| Check | Result |
|---|---|
| Strict validation of files written by the format's own writer | pass |
| Host tests (`glm5-vision`): projector against a direct FP64 computation, fused equals separate bit for bit, canvas table, patch order and padding, refusals | pass |
| Tower placement rule and GLM binding on a host build (`glm5-serve-vision`: rule order, fallback with reason, factory and lazy-load hooks, plan, identity without projector suffix) | written with the binding; not yet run on this tree |
| Device tower for this family (`strix-glm5-vision-hip` against the host reference; the q/k norm case of `strix-vision-encoder-hip-tests`; served image answers under `--profile fast`) | not run: no device receipt, no timing, no memory or contention receipt |
| The real projector file | pending on this build (qualification with a real projector on the command line and the server) |
| Server host half (`glm5-serve-vision`): file to bridge to interned rows, embed frame lead to follower, both ranks' chunk resolution | pass: identical tokens and row bytes on both ranks for chunks that cut a span; an image's rows travel once |
| Pair protocol on a fake engine (`strix-glm5-serve-cpu-tests --image-only`): whole prompt, chunks beside a decoding request, MTP, prefill units | pass: the same tokens in every arm, equal call logs on both ranks, a prefix hit on an extended turn with `session_id` |
| Device splice into the GLM prefill (`Engine::set_embed_rows` in `prefill` and `prefill_mtp`, `--embed-rows`, `apps/glm_serve_main.cpp`) | compiles for gfx1151; #1281 maintainer reports a two-node HTTP smoke with the synthetic test projector and matching greedy and fixed-seed sampled text token IDs; native logits/state comparison, CLI image and multi-chunk device qualification remain pending |
| Language model answers on images | pending on the integrated build: the synthetic projector smoke does not establish image correctness; earlier real-projector results are not qualification of this build |

## Inkling 2

`src/inkling2/inkling2_vision.{hpp,cpp}`, validator `inkling2::parse_vision_spec` (the checkpoint's `config.json`
`vision_config`), tensor schema `inkling2::vision_tensor_specs` (the `model.visual.*` tensors of the one safetensors
file, the language-model tensors as the ignored namespace), host test `inkling2-vision`, gate tool
`strix-inkling2-vision-gate` (`-hip` with the HIP tower) with the reference dumps of `tools/vision/inkling2_vision_ref.py`.
Weights come through `LookupWeights`.

Read from the file: 23 blocks, width 1024, 16 heads (head dimension 64), LayerNorm with bias (epsilon 1e-5), q, k, v
and out linears with bias, GELU (exact) MLP 4096 with bias, LayerScale after attention and after the MLP, a LayerNorm
of the embedded rows before block 0 (`embed_norm`), no final norm, patch 20 without patch bias, a learned 32 x 32
position table, a class token with its own position embedding, a 2 x 2 merge into `proj_in` (4096 to 4096) and
`proj_out` (4096 to 2304), both without bias. Image rows replace the embedding-table lookup for the placeholder
token 200054 and pass through the language model's `embed_norm` in CPU and device prefill.

The default image identity is `inkling2-vision-v1` under every profile. It uses per-channel normalization, zero RGB
padding, raster patches, a trailing class row and learned positions. The recipe is the row `inkling2-vision-recipe`
of the Inkling 2 Mini profile table (`include/strix/profiles/inkling2_mini.hpp`), resolved with the other rows by the
resolver the CLI and the server share. The row applies only to a request with image input: a text-only run (and the
HTTP server, which currently accepts text) starts, resolves and fingerprints exactly as with the row unset, whatever
the setting. For an image request, `STRIX_INKLING2_VISION_RECIPE=axial@1` selects the candidate under
`--profile fast` or `turbo` only, and every other profile, including `exact`, refuses that request before the tower
runs until a qualified column carries the value. The candidate has identity `inkling2-vision-axial@1` and can change
the prompt length above the token cap.
An image run prints `image identity <id>` on stderr; with the candidate it also prints
`image profile inkling2-vision-recipe=axial@1 qualification <...>`, which stamps it unqualified.

The reference is the model's own definition (`Inkling2VisionModel`, `Inkling2ImageProcessor` in the transformers
package, Apache-2.0); `tools/vision/inkling2_vision_ref.py` runs it in FP32 on the checkpoint's vision tensors and
writes the pixels, the tower output and the image rows per image. The candidate recipe uses the following rules:

| Parameter | Value |
|---|---|
| Canvas | no resize; each side padded at the right / bottom to a multiple of 40 (patch x merge) with -1 on the 0-255 scale; one token per 40 x 40 cell. An image over the token limit (default 4096) is scaled down, aspect kept (the reference has no limit) |
| Normalisation | (v - 127.5) / 127.5 in FP32, padding included |
| Alpha | blended over a grey 8-pixel checkerboard (204 / 153), `AlphaPolicy::checkerboard` |
| Patch features | (y, x, channel) order of the 20 x 20 patch |
| Patch order | cell row, cell column, then dy, dx inside the cell (the four patches of a token are consecutive) |
| Class token | in front of the patches, attended with them, dropped before the merge |
| Learned positions | the 32 x 32 table resampled bilinearly with align_corners=False (border taps clamped) |
| Rotary positions | axial, base 10000, 16 frequencies per axis, width angles then height angles on adjacent channel pairs; patch (y, x) at (y + 1, x + 1), the class token at (0, 0) |
| Merge | slot-major: feature `slot * 1024 + c`, slot = dy * 2 + dx |
| Projector activation | GELU (exact, erf) |

Mapping onto the shared tower, without a tower change: the class token is patch row 0 with zero pixels (the patch
linear has no bias, so its embedding is exactly zero) and the class embedding plus its position embedding as that
row's position addend (`positions()`); LayerScale is folded into the out and second MLP linears and their biases in
FP32 (`EncoderWeights::owned`) before a backend builds its panels; q, k and v are concatenated into `qkv`.
The shared projector receives the leading row offset and the packed-cell order.

### Gate

```
python3 tools/vision/inkling2_vision_ref.py --checkpoint CHECKPOINT_DIR --out REF IMAGE.png... [synth:WxH[:seed]]
strix-inkling2-vision-gate --checkpoint CHECKPOINT_DIR --ref REF --backend host NAME...
strix-inkling2-vision-gate-hip --checkpoint CHECKPOINT_DIR --ref REF --backend hip NAME...
```

The manual generator requires Linux with procfs and a fresh output directory or unused case names. It refuses
images whose padded grids exceed 4096 tokens. The standalone tower gate requires exact patches and relative L2
at most 0.02 by default for both hidden and projected rows. It reports the worst row cosine for each. The CLI
workload also covers media admission, prompt IDs and language-model logits on CPU, HIP and CUDA.

## Qwen4 35B-A3B

`src/qwen/vision/qwen_vision.{hpp,cpp}`, validator `qwen_vision::validate_vision`, host test `qwen-vision`. The
geometry is the `[vision]` table of `models/qwen4-35b-a3b.toml` (the checkpoint's `config.json` `vision_config`);
`qwen_model_description` checks the file against the generated header, and `require_qwen4_35b_a3b_tower` refuses a
projector file of another tower before any weight is read.

The tower ships as a separate GGUF projector file (`general.architecture = clip`, `clip.projector_type =
qwen3vl_merger`, FP32 / FP16 / BF16). Read from the file: 27 blocks, width 1152, 16 heads (head dimension 72, which
the HIP and CUDA towers take), LayerNorm with bias (epsilon 1e-6), fused qkv, out and MLP linears with bias, GELU
(tanh) MLP 4304, patch 16 over two frames (two patch kernels, the image fills both), a learned 48 x 48 position table,
the merger's LayerNorm (`v.post_ln`) as the tower's final norm, merger `mm.0` (4608 to 4608) and `mm.2` (4608 to
2048). A DeepStack layer or tensor is refused.

| Stage | Shared component | Model-specific code |
|---|---|---|
| Canvas and resample | `vision::smart_resize`, `vision::resize` (bicubic, antialias) | factor 32, 65,536 to 16,777,216 pixels, aspect ratio at most 200, no padding |
| Normalise, patchify | `vision::normalize_div255`, `vision::patchify` (2 frames, 2x2 block order) | mean and standard deviation from the file |
| Positions | `EncoderConfig::Pos::rope2d_plus_learned` | the learned table at `linspace(0, 47, n)` per axis (FP32 as the framework forms it), rotary `1 / 10000^(2 i / 36)`, row angles then column angles |
| Blocks | shared encoder (host, HIP, CUDA) | tensor names; the two patch kernels joined as one `[width][channel][frame][y][x]` weight |
| Merger | `MergeProjector` with `packed_cells` (four consecutive rows, feature `slot * 1152 + c`), GELU (exact) | the two linears |
| Span | `SpanLayout` | image rows only; `<\|vision_start\|>` (248053) and `<\|vision_end\|>` (248054) are prompt tokens, one `<\|image_pad\|>` (248056) per row; `lm_pos = (0, row, column)` of the merged grid |
| Prompt positions | `vision::mrope_positions`, `vision::mrope_axis`, `vision::mrope_angles` (`include/strix/vision/mrope.hpp`) | sections `[11, 11, 10]` interleaved, from `[rope]` |

M-RoPE: a text token takes the next position on all three axes; an image span starting at position `p` gives its row
`(p, p + row, p + column)`; the text after it continues at `p + max(rows, columns)`. A prompt without images keeps the
1D positions, so the text path is unchanged. Generated tokens sit at `index + delta` (delta = next position - prompt
length). The host test compares these with the reference rope-index formula on a two-image prompt.

Engine side (shared hooks, any family; Qwen binds them from its spec in `src/qwen/vision/qwen_image_binding.hpp`):

| Piece | Shared home |
| --- | --- |
| Prompt plan (vocabulary ids, rows, spans, KV-aligned (t, h, w) positions) | `include/strix/vision/image_prompt.hpp` (`plan_image_prompt`: API virtual ids + `EmbedTable`, or rows files) |
| Embedding-stage rows splice | HIP `ScopedHipEmbedRows` (`strix/hip_embedding_launcher.hpp`), CUDA `cuda_core::ImageRowSplice` (`strix/cuda/image_rows.hpp`) |
| Per-row rotary table | HIP `HipRotaryRows` (`strix/hip_rotary_rows.hpp`, read by the existing rotary table interface), CUDA `cuda_core::gather_rotary_rows` |
| Run helpers | HIP `HipImagePrompt` (`strix/hip_image_prompt.hpp`), CUDA `qwen_prefill::ScopedImagePrompt` |
| Server bridge | `qwen_vision::make_serve_vision_stack` on `vision::ApiMediaBridge` (axes 3) |

Entry points: `strix-hip-decode-token --image-rows FILE` (repeatable), `strix-cuda-qwen-logits ... --image-rows FILE`,
`strix-hip-decode-token --http-serve --vision MMPROJ` and `strix-cuda-qwen-serve --vision MMPROJ` (OpenAI `image_url`
parts, base64 / data URLs; remote URLs follow the shared fetch policy, off by default). Device tower gate:
`strix-qwen4-vision-{hip,cuda} gate MMPROJ IMAGE`.

Override boundary and graph mode: with KV-aligned positions the text after the last image sits at its KV index, so a
plan is native from `ImagePromptPlan::native_from()` (end of the last row whose positions differ from its KV index, or
of the last spliced row). The overrides cover KV rows below `override_until(pool_group)` (rounded up to the pooled key
group, which rotates at its first row) and run eager there; every later row is the native path bit for bit. HIP:
`HipImagePrompt::release_at` closes the scopes at that row and the serial graph executor replays its native graphs
(`--execution-mode graph` with `--image-rows` / `--vision`). CUDA: blocks below the boundary read the gathered table
(`RopeRowsBlock`), decode windows touching it run eager, captured graphs always hold the native table (`STRIX_QRTX_GRAPHS`
stays on).

Prefix cache (CUDA `strix-cuda-qwen-serve --vision`): an image prompt is keyed by `vision::image_cache_key`: every row
below `native_from()` maps to an id outside the vocabulary mixed from `image_plan_digest` (rows, spans, positions,
delta), so a prefix is shared only with the same images at the same positions and never with a text prompt; later rows
keep their ids. The HIP prefix state cache and named sessions key image prompts the same way.

Several concurrent image requests: the overrides belong to one request, never to the engine.
- One rule on both engines: a prefill block or decode window with rows of a request below its `override_until` holds no
  other request (one gathered table and one splice per block). Such a request prefills alone, outside prompt groups,
  and decodes alone and eager until its rows reach the boundary (also when pool-group rounding puts the boundary past
  the prompt). From the boundary on it is native bit for bit and joins groups, cohort windows and graphs like a text
  request. Text requests are unchanged.
- HIP: each request owns its `HipImagePrompt` resources. RAII Use / Suspend guards enter them only around that request's
  own launches, also on the prefill worker thread. `--http-batch` accepts image requests, and `--vision auto` picks
  the batch route. Requests below `override_until` are left out of prompt groups, prompt window cohorts, nested
  prompts and the wide-copy cycle. In-flight prefix joins match only identical keys. RTX state import stays refused for
  image prompts: the registry is keyed by vocabulary ids and the envelope carries no image identity.
- CUDA (`strix-cuda-qwen-serve --vision`, any `--http-slots`): the image state lives on the engine session
  (`Prefill::set_image_rows` / `set_rotary_rows` with a `SessionId`; the forms without one bind session 0, used by
  `strix-cuda-qwen-logits --image-rows` and the serialized path). `run_block`, `prefill_group` and a multi-session
  `verify_cohort` refuse a mixed block. The cohort server keeps image requests out of prompt groups below their
  `Prefill::image_boundary` and verifies them in their own `qc::step` window (rule:
  `strix/cuda/qwen_image_cohort.hpp`, host test `qwen_image_cohort_host`). It drops a request's hooks once its rows
  pass the boundary. Its prefix cache uses `image_cache_key`, as the serialized path does. Image prompts neither serve
  nor take in-flight prefix joins. Admission counts each image request's hook bytes (`Prefill::image_bytes`: the
  provided rows, plus the gathered rotary table of `max_positions` rows) on top of its session. An image request that
  does not fit waits for a running request, or is declined with 503 when nothing runs.

Compressed index-key pool: the model pools each group of `compress_ratio` KV rows (mean, norm) and rotates the pooled
key with the cos / sin of the group's first row at its full (t, h, w) position. Both engines' pool kernels rotate a group
at table row `group * ratio`, so the per-row table gives that rule unchanged (host test `qwen-vision`).

## Image rows in the language model prefill

An encoded image reaches the language model as rows of its hidden width that replace the embedding-table rows of
part of a prefill run. The mechanism is shared; a family only states its per-row extras.

| Piece | Where | What it does |
|---|---|---|
| `vision::span_embed_rows` | `include/strix/vision/embed_span.hpp` | `layout()` + the rows of `encode_cached` become one `session::EmbedRows` (roles, positions, the token id the rows stand for) |
| `session::resolve_embed_run` | `include/strix/session/embed_splice.hpp` | the ids of one run become vocabulary ids plus an `EmbedSplice`: segments of consecutive run rows that read consecutive provided rows, checked against the family's rules (width, row order, positions, deep rows) |
| `session::enqueue_embed_splice` | `include/strix/session/embed_splice_device.hpp`; bodies `src/core/embed_splice.hip` (HIP), `src/cuda/core/embed_splice.cu` (CUDA) | device copy of one segment into the layer-0 input, BF16 or binary16 to FP32, into every residual stream copy of a row; no index arrays |
| `EmbedSplice::slice` | `include/strix/session/embed_splice.hpp` | the part of a run's splice inside one prefill chunk, re-based to the chunk |

A run without a virtual id resolves to the same ids and an empty splice, and the embed stage then launches and
uploads nothing: text prompts are unchanged bit for bit.

### Serial CLI image input

A family that runs the shared serial CLI (`serve::run_serial_generation`) takes images in `--messages` by setting
`SerialGenerationFamily::media` (it returns a `vision::SerialMedia`: the tower tensors through `weight::TensorLookup`,
the adapter's bind, an encoder backend, an interner and the shared `ApiMediaBridge`) and `render_media_messages` (its
renderer with image parts on). Image parts are normalized by the shared media layer (data URLs and base64; the CLI
fetches nothing), each renders one placeholder, the adapter encodes it within the context left by the text, and
`session::expand_embed_rows` turns the placeholders into virtual ids. The decoder receives them through
`SerialGenerationDecoder::prefill_embedded` and resolves them with `resolve_embed_run`. A prompt with virtual ids runs
serial decode. A family without `media` keeps its renderer, which refuses image parts.

### Inkling 2 Mini

On the first image, the CLI opens the tower weights from the checkpoint shard and validates any adjacent
`config.json` against the supported tower geometry. A linked checkpoint path names its target (as for the
language model); both files are opened within the target's held directory, and there the shard and sidecar must be
regular files without symlinks or reparse points at their names. The language model then loads from that same
opened shard (a second lookup of the checkpoint name is not used), or the run is refused. `--logits` is opened
before any input and refused when it is the checkpoint, the tokenizer, the messages file or one of the image input
files under any name (compared by the identity of the opened files). The dump becomes visible under its name only
when the whole run succeeds, and it never replaces anything. It is written to a file without a name in the
destination directory, which is held open from the start (an `O_TMPFILE` file on Linux; on Windows a file under a
random name that is deleted on close and cannot be opened for writing or deletion by others), and on success it is
given the name relative to that directory by an operation that fails when the name exists (`linkat` on Linux, a
rename by handle without replace on Windows). A name that exists at the start, or that appears during the run, fails
the run and is left untouched; a failed run leaves no file behind. On Linux the destination file system must support
`O_TMPFILE`; otherwise `--logits` is refused. The sidecar has
a 1 MiB cap. A directory containing only the shard uses the binding's fixed geometry. Image input is on in
`strix-inkling2-mini-hip`, `strix-inkling2-mini-cuda` and the CPU reference `strix-inkling2-mini-cpu` whenever
they are built with the vision targets (default). Put the image in the `--messages` file as an OpenAI-style
`image_url` part with a base64 `data:` URL (PNG or JPEG). The CLI fetches no `http(s)` URL.

```json
{"messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}},
  {"type": "text", "text": "What shapes are in this picture?"}]}]}
```

```sh
build-hip/strix-inkling2-mini-hip MODEL.safetensors --messages chat.json --generate 128
build-cuda/strix-inkling2-mini-cuda MODEL.safetensors --messages chat.json --generate 128
```

| Item | State |
|---|---|
| Tower | HIP `vision::Encoder` (`vision-f16-v1`), CUDA `vision::CudaEncoder` (`vision-cuda-f32-v1`), CPU `ReferenceEncoder` (`vision-ref-f32`) |
| Rows in the prompt | projected rows pass `embed_norm` like token rows (`MiniResidentDecoder::prefill_spliced`); text-only prompts are unchanged |
| Profiles | `--profile exact` and `fast` both take images; with the builtin recipe the profile changes the language model weights only, not the tower or the splice (exception: an explicit candidate recipe, see [Inkling 2](#inkling-2)) |
| Decode | a prompt with image rows decodes serially (no speculative drafting for that request) |
| Image size | scaled down, aspect kept, to at most 4096 cells of 40 px (pre-processing as in the Inkling 2 adapter section above) |
| Several images | each image part gets its own rows within the context; only single-image prompts have been run on a device |
| Not supported | video, `http(s)` image URLs, the HTTP server, the two-node pair, image-row caching across runs |
| Quality | no gate run yet: no image answer of the device is compared with the CPU reference |
| Off | omit image parts (the text path does not change) |

### DeepSeek V4.1

`DevicePrefill::set_embed_rows(splice)` names the provided rows of the next run. The run looks every token up as
before, overwrites the spliced rows, and for segments marked `extras` (every row of an image span: start, image,
row ends, end)

- sets the per-row image flag, so the routers add their image bias for those rows;
- treats the rows as dead n-gram positions: no Engram n-gram reads through one, and its own n-grams are padding.
  A token history kept for the decode engines marks such rows with `ds41::engram_dead_token`.

Positions are the prompt index, as for text; `resolve_embed_run` refuses a span that is not in row order. A
segment without `extras` is handled exactly as the token rows it replaces, which is what the identity gate uses:

```
strix-deepseek41-prefill MODEL.gguf --prompt IDS --rows N --layers L --embed-identity A:B
```

runs the prompt once from the table and then with rows `[A, B)` provided: the table's own rows must reproduce
every bit (logits, next token, one stream hash per layer, attention state). Shifted rows must change the logits;
one-row or identical-row controls fail as inconclusive. Rows cut to eight significant bits must give the same
bits as binary16 and as BF16. The image arm requires finite logits and an observable change, plus independent
checks: actual dead-position hashes equal a full-padding oracle and differ from plain history; a device router
fixture using an uploaded image flag selects expert 1 with image bias and expert 0 with text bias. These are
internal wiring checks, not model-fidelity qualification. Long text after an image run and a shorter text run
must equal the first run, also when the shorter run has an extras-disabled splice. Choose an interval extending
beyond the prompt midpoint to exercise the stale-tail case. Stream hashes are enabled automatically.
The gate rejects `--ttft-timing` and worlds other than 1 before loading assets.

Image serving remains unqualified: span-role and dead-position semantics need model-contract evidence.
Extend boundaries, cancellation, two-rank splitting and old-binary text equality need separate qualification.

Memory: `deepseek41::vision_memory` (`src/deepseek41/vision_splice.hpp`) lists the device bytes image input adds
once per rank (tower panels and workspace from `vision::plan`, the aligner panels, the splice staging at the
longest run plus a conservative second staging allocation during growth) and the host bytes of one largest image; `add_vision_capacity` adds them to the pools of a slot
capacity report. No served route enables image input yet.

### GLM-5.3 Flash

`Engine::set_embed_rows(splice)` names the provided rows of the next `Engine::prefill` call. The embed stage looks
every token up as before and then overwrites the rows of the splice in all four residual streams with the shared
device splice (`copies = 4`). The engine has no per-row extras: an image row is handled as the token row it
replaces, and its position is the prompt index. The staging holds the provided rows of one chunk (2 bytes per
element) and is allocated in `set_embed_rows`, never inside a prefill.

- Chunked prefill only: the row-by-row reference prefill refuses a splice.
- MTP bootstrap (`prefill_mtp`, also as a session of layer units): the trunk splice runs in the first layer range
  of each piece. The drafter joins the hidden row of prompt row i with the embedding of row i + 1, so it takes the
  provided row there (`glm::engine::mtp_pair_splice`: the run's splice one row later). Decode needs nothing: the
  drafter embeds generated tokens only. The drafter's rows change drafts, never tokens: MTP on and off must give
  the same tokens on an image prompt, as on text.
- Sequence-parallel prefill: a rank embeds only the rows it owns, so it splices only those
  (`glm::engine::embed_pieces`, host test `glm5-embed-splice`: both ranks together write every provided row
  exactly once, for both pipelines and for spans cut by chunks).
- Both ranks must be given the same rows. `strix-glm5-rank --embed-rows` mixes the rows' checksum into the prompt
  agreement the ranks exchange before the first forward.
- Serving (`strix-glm5-serve --vision`, rank 0): the API layer expands each image part to
  `<|begin_of_image|>`, the virtual ids of its rows and `<|end_of_image|>`. The lead flags every prefill command
  whose tokens hold virtual ids (`kPrefillEmbeds`, control version 13); on the pair a fixed-size summary of the
  chunk's embed frame (byte length, span count, rows, width, axes) follows the tokens, and the follower checks it
  against the chunk's distinct virtual ids, the model width and the chunk's row bound (`embed_frame_rows_bound`)
  before it allocates; the frame itself follows, with the rows only for spans the follower does not hold yet, and
  each entry must match the summary. Both ends evict held spans by count and by bytes alike. Each rank resolves the
  chunk against its own table (`session::resolve_embed_run`: vocabulary ids plus the splice) and calls
  `set_embed_rows` before the same `prefill` / `prefill_mtp` call it makes for text. A frame the follower cannot
  apply is a protocol error for the pair. Image prompts stay on the native pair route.
  The lead uses projected row keys for prompt, root and reply snapshots when enabled.
  An epoch change withdraws cached prefixes. A follow-up supplies the expanded transcript.

Status: compiles for gfx1151; on a pair the server path passes a synthetic HTTP smoke (a generated image is admitted,
its rows reach both ranks and a reply is returned). That smoke does not show image correctness: correctness on real
images with the real projector file is pending. The maintainer's [#1281 device report](https://github.com/hyukudan/strix-halo-engine-lab/pull/1281#issuecomment-7163469178) confirms matching greedy and fixed-seed sampled text token IDs against previous main; raw logits and state-digest comparison remain pending.
