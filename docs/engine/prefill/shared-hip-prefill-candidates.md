# HIP prefill candidates

All controls below default to off. Set one to `1` before startup on both ranks,
restart for each comparison and keep prefix state separate between runs. Set it
to `0` to restore the incumbent. These draft identities have no native quality
or throughput verdict. They do not change production profile defaults.

| Control | Draft identity | Admission and behavior |
|---|---|---|
| `STRIX_DS41_FAST_ROUTER_WMMA` | `ds41-router-f16-v1` | FAST dense, aligned FP32 router and shared matrix limits. Convert the weights per call. Recompute nonfinite rows or a weight overflow through the shared fallback before applying the score transform and bias. |
| `STRIX_DS41_FAST_PROJECTION_WMMA` | `ds41-projection-f16-v1` | FAST dense, contiguous FP16 compressor and index projections at the dense row floor. Decode and F8 rows keep their own dispatch. |
| `STRIX_DS41_FAST_SINGLE_OB` | `ds41-ob-k8192-v1` | FAST dense on the row split with all 8192 inputs local. One K chain changes addition order. Tensor partitions retain their exchange. |
| `STRIX_DS41_FAST_HALF_BF16` | `ds41-half-bf16-v1` | On eligible USB4 FAST MoE splits both ranks must opt in. Round the peer half to BF16 (nearest even) and widen before the ordered FP32 sum. Flexible splits lead with five eighths of the smaller live count (capped at 2048 before scaling, rounded down to whole 64-row groups after scaling). Legacy balanced 4096-row splits lead with 1024 rows. |
| `STRIX_DS41_FAST_FULL_PEER_LEAD` | `ds41-full-peer-lead-v1` | Off by default. Both ranks must request this schedule on a flexible BF16 split. Run shared work during staged input transfer. Send the smaller live count while computing the remaining peer rows and all local rows. Equal counts need one half-sum message. Unequal counts retain a padded second message for the difference. |
| `STRIX_DS41_FAST_HC_BF16` | `ds41-hc-bf16-v1` | FAST dense. Round expanded values before reuse in mixes and collapse. The shared store contract keeps FP32 containers for seed transfer, residual readers and borrowed workspace. |
| `STRIX_DS41_FAST_DENSE_A8` | `ds41-oa-a8-v1` | FAST dense grouped output projection. Store FP32 and A8 together. The query low-rank projection still requires normalization before quantization. |
| `STRIX_DS41_FAST_SHARED_A8` | `ds41-shared-a8-v1` | FAST shared expert. Stage gate and up columns together and apply clamped SwiGLU before A8. |
| `STRIX_DS41_FLASH_POST_HEAD` | `ds41-flash-post-v1` | BF16 flash prefill. Reuse the value gather for QK, exchange head fragments in LDS and run the one-slot combine there. The FP16 and trellis consumers retain FP32 heads. |
| `STRIX_ATTN_FLASH_SAME_KV` | `mla-same-kv-v1` | GLM MLA flash with identical key and value rows. Reuse the value gather before transposition. |

For the existing staged two-row schedule, set `STRIX_F16_Q8A8_ROWS4=0`,
`STRIX_F16_Q8A8_ROWS2=1`, `STRIX_F16_Q8A8_STAGE_A=1` and
`STRIX_F16_Q8A8_STAGE32=2` with packed weights. The four-row schedule takes
precedence when both row controls are set.

Check complete logits, tokens and state against the incumbent for scheduling
changes. Compare flash heads and every A8 payload on device. For numerical
arms run the FAST quality gate, including free and replayed routes, before
measuring complete prompts. A compiler resource report cannot qualify a default.
