# GLM-5.4 (`glm_loop`, `GlmLoopForConditionalGeneration`)

Factual architecture summary derived from the official `zai-org/GLM-5.4` `config.json` (`transformers_version`: `5.28.0`).

## Identity and Special Tokens

| Field | Value |
|---|---|
| `architectures` | `["GlmLoopForConditionalGeneration"]` |
| `model_type` | `glm_loop` (`text_config`: `glm_loop_text`, `vision_config`: `glm_loop_vision`) |
| `tie_word_embeddings` | `false` |
| `eos_token_id` | `[154820, 154827, 154829]` |
| `pad_token_id` | `154820` |
| Image tokens | `image_start=154830`, `image_end=154831`, `image=154854` |
| Video tokens | `video_start=154832`, `video_end=154833`, `video=154855` |

## Text Trunk Geometry (`text_config`)

| Field | Value |
|---|---|
| `num_hidden_layers` | `78` physical layers (`0..77`) |
| `hidden_size` | `6144` |
| `intermediate_size` (dense) | `12288` (`first_k_dense_replace=3`, layers `0..2`) |
| `vocab_size` | `154880` |
| `hidden_act` | `silu` |
| `rms_norm_eps` | `1e-5` |
| `dtype` | `bfloat16` |
| `max_position_embeddings` | `1048576` |
| `num_nextn_predict_layers` | `1` (MTP layer `78`: `eh_proj`, `enorm`, `hnorm`, `shared_head.norm`, full indexer) |

### Approximate Parameter Breakdown (Trunk, excl. norms/MTP/vision/damp gates)

| Component | Count | Approx Params |
|---|---|---|
| `embed_tokens` + `lm_head` | 2 × `154880 × 6144` | `1.903 B` |
| MLA projections (`q_a`, `q_b`, `kv_a`, `kv_b`, `o_proj`) | 78 × `165.02 M` | `12.872 B` |
| Full indexer (`wk`, `wq_b`, `weights_proj`) | 21 × `9.37 M` | `0.197 B` |
| Dense SwiGLU MLP | 3 × `226.49 M` | `0.679 B` |
| MoE (256 routed + 1 shared + router gate) | 75 × `9.703 B` (`37.75 M`/expert) | `727.725 B` |
| **Total trunk** | **78 physical layers** | **~743.38 B** |
| **Active params / token (excl. embed/head)** | **106 effective layers** (`loop_cycles=2`) | **~53.52 B** (no cycle-1 indexer) / **~53.59 B** (if pass 1 re-runs indexers: 21 physical full vs 28 visits) |

## Loop Topology

GLM-5.4 uses a **recurrent-depth looped middle block** (`prelude -> loop × 2 -> coda`):

| Segment | Field | Layer Range (physical) | Count |
|---|---|---|---|
| Prelude | `loop_prelude_layers` | `0..25` | `26` |
| Looped core | `loop_layers` | `26..53` | `28` |
| Coda | `loop_coda_layers` | `54..77` | `24` |

- `loop_cycles = 2` -> effective forward depth is `26 + 28 * 2 + 24 = 106` transformer blocks per token.
- `loop_swa_window = 128` (sliding window attention bound associated with the loop block).
- `quantization_config.modules_to_not_convert` exposes two unquantized loop gating modules with biases:
  - `model.language_model.loop_damp_gates.0` (+ `.bias`)
  - `model.language_model.loop_damp_gates.1` (+ `.bias`)
- **Boundary alignment**: both loop entry (layer `26`) and coda entry (layer `54`) are `"full"` indexer layers.
- **Public vLLM PR #77220 / announcement (`vllm-project/vllm#77220`, post `2135740619331125483`)**: documents the following loop semantics (from the public design doc — **still pending parity verification against official checkpoint tensors**):
  - **Damping gates (`loop_damp_gates`)**: `x0 = prelude(x)`, `β_k = σ(gate_k(rmsnorm(x_k)))`, `z_k = loop(x_k)`, `x_{k+1} = x_k + β_k·(z_k - x_k)` (`Linear(6144, 1)` + bias, scalar per token).
  - **Cycle 1 KV (`prefix_window`)**: reads cycle 0 KV at top-k (`2048`) ∪ own KV in `[t-127, t]` (`128`) in **one unified softmax** (duplicates count twice, no sink tokens), retaining **only** the `128`-token window (`-25%` KV: `15.6 -> 11.6 GiB/rank` at 128K BF16, `31.1 -> 23.3 GiB/rank` at 256K).
  - **No cycle-1 indexer**: cycle 1 **never** runs the indexer; it reuses cycle 0's top-k selection by offset.

## Attention and Indexer (`indexed_attention`)

Unlike GLM-5.3-Flash (hybrid KDA + MLA), **all 78 layers** in GLM-5.4 have `layer_types[i] == "indexed_attention"` (no KDA linear-attention layers):

| Field | Value |
|---|---|
| `num_attention_heads` / `num_key_value_heads` | `64` / `64` |
| `q_lora_rank` / `kv_lora_rank` | `2048` / `512` |
| `qk_head_dim` | `256` (`qk_nope_head_dim=192`, `qk_rope_head_dim=64`) |
| `v_head_dim` | `256` |
| `attention_bias` / `attention_dropout` | `false` / `0.0` |
| `index_n_heads` / `index_head_dim` / `index_topk` | `32` / `128` / `2048` |
| `indexer_rope_interleave` | `true` |
| `index_share_for_mtp_iteration` | `true` |

`indexer_types` schedule across the 78 layers:
- **21 `full` layers**: `0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74` (layers `0..2`, then every 4th layer starting at `2`).
- **57 `shared` layers**: all remaining layers (3 `shared` layers following each `full` layer from layer `2` onward).
- `modules_to_not_convert` confirms only the `full` layers (plus MTP layer `78`) carry `self_attn.indexer.{k_norm, k_norm.bias, weights_proj}`.

## Mixture-of-Experts (`mlp_layer_types`)

| Field | Value |
|---|---|
| `first_k_dense_replace` | `3` (layers `0..2` `dense`, layers `3..77` `sparse` — 75 MoE layers) |
| `n_routed_experts` / `n_shared_experts` | `256` / `1` |
| `num_experts_per_tok` | `8` |
| `moe_intermediate_size` | `2048` |
| `scoring_func` / `topk_method` | `sigmoid` / `noaux_tc` |
| `n_group` / `topk_group` | `1` / `1` |
| `norm_topk_prob` / `routed_scaling_factor` | `true` / `2.5` |
| `moe_router_dtype` | `float32` |

## RoPE (`rope_parameters`)

| Field | Value |
|---|---|
| `rope_type` | `default` |
| `rope_theta` | `8000000` |
| `partial_rotary_factor` | `1.0` |
| `rope_interleave` | `true` |
| `mrope_section` | `[8, 12, 12]` (32 pairs = `64` = `qk_rope_head_dim`) |

## Vision Tower (`vision_config`, `glm_loop_vision`)

| Field | Value |
|---|---|
| `depth` | `24` |
| `hidden_size` / `intermediate_size` | `1024` / `4096` |
| `num_heads` | `16` (head dim `64`) |
| `image_size` / `in_channels` | `448` / `3` |
| `patch_size` / `temporal_patch_size` / `spatial_merge_size` | `14` / `2` / `2` |
| `out_hidden_size` / `projection_intermediate_size` | `6144` / `10240` |
| `hidden_act` / `rms_norm_eps` | `silu` / `1e-5` |
| `attention_bias` / `attention_dropout` | `true` / `0.0` |
| `initializer_range` | `0.02` |

All vision modules (`visual`, `model.visual.blocks.*`, `patch_embed`, `downsample`, `merger`, `post_layernorm`) are listed in `modules_to_not_convert`.

## Quantization (`quantization_config`)

| Field | Value |
|---|---|
| `quant_method` | `mxfp8` |
| `fmt` / `scale_fmt` | `e4m3` / `ue8m0` |
| `activation_scheme` | `dynamic` |
| `weight_block_size` | `[1, 32]` |
| `modules_to_not_convert` | `893` entries (embed, `lm_head`, norms, MoE routers + `e_score_correction_bias`, full-indexer `k_norm`/`k_norm.bias`/`weights_proj` only — **not** `wk`/`wq_b`, which remain MXFP8-quantized — `loop_damp_gates.{0,1}`, MTP layer `78` projections/norms, all vision modules) |

## What Reuses Existing Code

- **`include/strix/core/loop_plan.hpp` & `src/core/looped_layers.hpp`**: `strix::core::LoopPlan{78, 26, 54, 2, kv}` models GLM-5.4's prelude/loop/coda visit schedule and pipeline cut keys (callers pass an explicit `LoopKv`).
- **Hy4 shared sparse/window MLA**: reuse `mla_contract.hpp` and `sparse_flash_mla.hpp` (do **not** assume `src/glm` MLA drops in unchanged).
- **HIP interleaved RoPE**: reuse `rope_device.hpp`.
- **`src/core/`**: low-bit codecs including **`rot-lut225`** (matrix columns divisible by 64: `6144`, `2048`, `576`), `rot_lut275`, `trellis_codec`, `mxfp8_quant` / `mxfp8_quant_hip`, `hc_*` / `ordered_reduce`, `tp_join`, `byte_budget`, `weight_slice_loader` / `tierstream` primitives.
- **`src/glm/`**: `sigmoid` + `noaux_tc` MoE routing math, `serve_json` parsing patterns (`src/glm/load/glm_model_description.cpp`), TP2 collective patterns.
- **`src/vision/`**: ViT patchify/resize/encoder scaffolding and media bridge.

## Exact Gaps for Target Hardware

### 1. Architecture & Runtime Gaps (both targets)
1. **Model config & tensor loader**: map `glm_loop` checkpoint layout (78 layers + MTP layer 78, `loop_damp_gates.{0,1}`, `indexer_types` `full`/`shared`, `mxfp8` `e4m3`/`ue8m0` blocks).
2. **Loop execution & damping gates**: wire `strix::core::LoopPlan` with `loop_damp_gates.{0,1}` and confirm KV/SWA (`loop_swa_window=128`) state semantics per loop iteration against reference outputs.
3. **Shared indexer propagation**: reuse the preceding `full` layer's index/selection on the 57 `shared` layers (21 full indexers total).
4. **MRoPE (`[8, 12, 12]`) & interleaved RoPE**: support 3D multimodal RoPE positions in MLA + indexer.
5. **Vision tower (`glm_loop_vision`)**: support `hidden=1024 -> out_hidden=6144`, `projection_intermediate=10240`, `depth=24`, and video special tokens if video input is enabled.
6. **No KDA path needed**: simplify layer dispatch compared to GLM-5.3-Flash (all 78 layers are `indexed_attention`).

### 2. Memory & Backend Gaps
- **2× Strix Halo (2×128 GiB = 256 GiB unified memory)**:
  - Even `MXFP4-FP8` is `384.2 GiB`, which exceeds total 2×128 GiB unified memory.
  - Resident TP2 requires a **~2.0–2.5 bpw** quantization (e.g., `rot-lut225` / low-bit trellis) for the 727.7 B MoE weights (`743.4 B × 2.25 bpw = 209 GB ≈ 194.7 GiB`, ~`97 GiB/rank` before KV/scratch/OS headroom), **or** disk/TierStream expert streaming.
- **RTX PRO 6000 (96 GiB VRAM)**:
  - Cannot hold the trunk resident at 4-bit or 2.25-bit.
  - Requires **`TierStream`** expert streaming (host/NVMe -> VRAM) for the 75 sparse MoE layers, keeping attention/shared/embed/head/indexer/damp gates resident on GPU.
