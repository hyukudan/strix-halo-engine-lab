# Serving

## Active

- [Launch and expose a server](../../serving.md), [configure it](serve-config.md) and [check health](../../operations/service-health.md).
- [HTTP endpoints and request contract](serving.md#endpoints), [two-node routes](../serve/two-node.md),
  [replica router](../../router.md) and [adaptive cluster serving](adaptive-cluster.md).

## Implementation

- **Lifecycle and input** · [HTTP shutdown](../http-shutdown.md), [incremental tokenization](incremental-tokenizer.md), [auxiliary work](aux-lane.md), [supplied embedding rows](supplied-rows.md) and [token emissions](token-emissions.md).
- **Scheduling** · [Cohorts](../scheduling/multi-request-cohort.md), [row budgets](row-budget.md), [greedy serving](greedy-serving.md) and [MiniMax frontend](../minimax-frontend.md).
- **State** · [Prefix cache](prefix-state-cache.md), [prefill prefix reuse](serving-prefill-prefix-cache.md), [session cache](session-cache.md), [conversation retention](conversation-keep.md) and [token memo](token-memo.md).
- **Integration** · [Gemma4 input continuation](../gemma4-continuation.md), [Qwen CUDA prefill](qwen-cuda-prefill.md), [local client API compatibility](ollama-api.md) and [cycle receipts](cycle-receipt.md).

## Research

- **Prompt compression (LOSSY)** · [Quality and TTFT harness](pflash.md), [region adapters](pflash-regions.md), [CPU drafter](pflash-drafter.md) and [CPU scorer](pflash-scorer.md).
