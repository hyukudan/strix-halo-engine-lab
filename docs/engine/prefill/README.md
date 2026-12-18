# Prefill

## Active

- [Tiled execution](tiled-prefill.md), [known prefixes](known-prefix-prefill.md) and [prefill numerical profiles](prefill-numerical-profile.md).
- [Pair prefill](pair-prefill.md) · [Español](pair-prefill.es.md) · [two-node admission](../serve/two-node.md).

## Implementation

- **Rows and state** · [Batching](prompt-batch.md), [row layout](row-layout.md), [teacher-forced execution](teacher-forced-tiled-prefill.md), [known input windows](known-input-windows.md) and [state receipt format](prefill-state-receipts.md).
- **Attention and MoE** · [GLM selected-index row split](glm-index-row-split.md), [GLM BF16 wire](glm-wire-bf16.md), [compact stage images](compact-stage-images.md), [routed MoE organizations](routed-moe-organizations.md), [MiniMax MoE table ring](../../minimax-prefill-table-ring.md) and [MiniMax RTX FP32 core](../../minimax-rtx-fp32-core.md).
- **Qualification** · [HC output WMMA](hc-output-wmma-qualification.md), [index-score WMMA](index-score-wmma.md) and [Qwen router BF16 WMMA](router-bf16-wmma.md).

## Historical

- [Qwen prefill schedule candidates and adoption record](../../prefill-schedule-candidates.md).

## Research

- **Qwen** · [Routed MoE tiers](moe-tiers.md), [PLE input tile reuse](ple-input-tile.md), [QSA group pruning](qsa-score-group-fusion.md) and [QSA stage batching](../../qsa-prefill-stage-batch.md).
- **DeepSeek** · [AMD approximate prefill](../../amd-approximate-prefill.md) and [exact schedule experiments](../../ds41-prefill-tuning.md).
- **MiniMax** · [Core8 draft](../../minimax-prefill-core8.md) and [row-batched router draft](../../minimax-prefill-router-batch.md).
