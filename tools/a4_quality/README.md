# W4A4 MoE activation recipe: host oracle and evidence

`include/strix/lowprec/a4_policy.hpp` (contract `moe-a4-policy-v1`) is the quality recipe a W4A4 expert GEMM
consumes. Each MoE model declares it in `[moe.a4_policy]` of its TOML. `strix-model-gen` validates the table and
emits it into `include/strix/model_data/<model>.hpp`. `STRIX_A4_POLICY(strix::model_data::<model>::moe)`
projects it at compile time. EXACT never reads it. The recipe is a FAST candidate until a gate v2 receipt
qualifies it.

## Oracle

`a4_oracle.py` runs on the CPU with numpy only. It opens the checkpoint files read-only and does not use the GPU or
the network. Each variant quantises both operands in the same basis: W4 per output column and A4 per token. The
oracle compares the result with the FP64 product. It reports `rel_err` (W4 and A4 together) and `rel_err_a`
(activation error alone, with weights in FP).

- Gate/up input: the RMSNorm gain of the layer multiplied by Student-t(4) rows at unit RMS, with one sink token in
  64. For hyper-connection norms, the oracle uses the per-channel RMS of the copies.
- Down input: `silu(x Wg^T) * (x Wu^T)`. The `natural` scenario uses this value as is. The `massive` scenario
  scales two channels by 40.
- Weights: the oracle decodes checkpoint experts for Inkling 2 Mini (NVFP4) and ERNIE (MXFP4). EXL3 and GGUF
  K-quant packs use Gaussian weights of the model shape. The table shows that the ranking is set by activations.
- Anchor: `nvfp4-g16` (E2M1 x E4M3 per 16 on both operands). This class passed FAST gate v2 for Inkling 2 Mini
  prefill (`docs/band-edges.md`, `inkling2-mini-cuda-w4a4-r2-prefill-fast`).

`summarize.py out/*.tsv` prints the mean per model, projection and variant, and the ratio of the activation error
to the anchor.

## Result (12-06, 8 models, 5 layers each, synthetic activations)

The table gives activation error relative to the NVFP4 g16 anchor (mean over models; 1.00 = anchor):

| Variant | gate_up | down natural | down massive |
|---|---:|---:|---:|
| a4 g32, no rotation | 1.44 | 1.55 | 1.52 |
| H128 g64 | 1.15 | 1.16 | 1.17 |
| H128 g32 (integer WMMA body today) | 1.04 | 1.04-1.17 | 1.04-1.18 |
| H32 g32 | 1.01 | 0.95-1.08 | 0.98-1.08 |
| H128 g32 + weight mse clip + calibrated down smoothing | 1.06-1.09 | 1.05-1.19 | 0.78-0.97 |
| H128 g16 + weight mse clip | 0.91-0.92 | 0.92-1.03 | 0.94-1.09 |
| a8 g32 (fallback) | 0.08 | 0.08-0.10 | 0.14-0.17 |

Readings:

- Rotation is mandatory. Without it, error is 1.4-1.6x the anchor.
- g64 costs about 12 % over g32. g16 is the only integer form below the anchor on every projection.
- A static activation clip does not help (+1 %). The weight mse clip lowers the full error by 3-4 %.
- Smoothing helps only the down input with massive channels (-10 to -30 %) and costs 2-6 % elsewhere. The policy
  keeps it per projection, and its default is off until calibration maxima exist.
- H32, H64 and H128 are within 3 % of each other. H128 is the choice because EXL3 packs (MiniMax, GLM, DS41 ours)
  already store weights in the had128 basis, so the weight side costs nothing. Use `fwht128` from
  `core/a4_tiles.hpp`.
- The worst rows are the down projection of the last layers (Inkling 2 Mini 20-23 are MXFP8 in the checkpoint
  itself) and of the first MoE layer. Those layers form the default `a8_layers`.

## Limits

These are synthetic activations, not captures. No activation dumps exist on the nodes (searched 12-06). Real
massive-activation channels are model specific. The per-layer table therefore has to come from the capture step of
the TICKET, which uses `STRIX_IU4_TAP_DIR` rows, `strix-calib-moments-from-rows --layout diagonal` and this oracle with
`--acts`. The Qwen 27B dense case shows the risk. H128 g32 on only layers 48-63 failed gate v2 (prose KL 0.21,
`docs/models/qwen3.8-27b/README.md`) even though its per-layer error is near this anchor. Per-layer error does not
predict the end metric, so only the gate qualifies a policy.

## DS41: re-quantising stored 2-bit experts

`ds41_requant_budget.py` covers the case the oracle above leaves out: the W4A4 body re-quantises weights that are
already stored at 2 bits (IQ2_XXS gate/up, Q2_K down), so its weight image adds an error the reference does not have.
It uses numpy only and synthetic experts in the stored formats (the IQ2_XXS grid of the tree). The run at its
defaults gives these readings:

- After `fwht128` the stored weights are near-Gaussian whatever their grid. The rotated 4-bit image with one step per
  128 inputs costs about 10.6 % relative weight error (`mse_clip`) on gate/up and on down alike.
- Weights cause about 58 % of the expert output error power of the body today and activations about 42 %. The gate/up
  projection is the larger share on both sides because its error passes through SwiGLU.
- Integer relative activation scales (`u`, `kUMax = 255`) are not a cause. FP32 group scales change the error power
  by less than 2 %.
- `mse_s16` (contract `dense-iu4a4-rot-v3`, `STRIX_DS41_W4A4_WEIGHT=mse_s16`) uses the 16th level of the signed nibble
  with a signed block step. It lowers the weight error to about 9.7 %, about 16 % less in squared terms, and costs
  nothing at run time. The expert output error power falls by 5-10 %.
- Keeping the down projection on the stored weights with A8 rows, while gate/up stays W4A4, removes about 30-40 % of
  the error power.

These are synthetic relative errors. Only a gate v2 receipt qualifies a layer set or a rule.
