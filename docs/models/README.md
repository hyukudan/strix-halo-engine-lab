# Model guides

See the [support matrix](../support-matrix.md) for the available combination of
backend, pack and function. Use the model guide to pick assets and commands, and
the [profile table](../toggles.md#profiles-and-automatic-admission) to check what
happens when a profile is omitted.

## Active

| Model | Start here |
|---|---|
| Qwen4-35B-A3B | [Q4_K conversion, CLI and HTTP](qwen4-35b-a3b.md) |
| Qwen3.8-Flash-Next | [HIP generation and serving](qwen3.8/README.md) · [Español](qwen3.8/README.es.md) · [RTX serving](qwen3.8/rtx-serve.md) |
| Qwen3.8-27B | [Hybrid model, HIP and CUDA](qwen3.8-27b/README.md) |
| DeepSeek V4.1 Flash | [Pair and RTX](deepseek-v4.1/README.md) · [Español](deepseek-v4.1/README.es.md) · [Production settings](deepseek-v4.1/production-defaults.md) |
| MiniMax M3.1 Flash | [Pair](minimax-m3.1/README.md) · [Español](minimax-m3.1/README.es.md) |
| MiniMax H3 | [Text, audio and vision](minimax-h3/README.md) · [Español](minimax-h3/README.es.md) · [Paired image route](minimax-h3/image-pair.md) |
| GLM-5.3 Flash | [Pair and RTX](glm-5.3/README.md) · [Español](glm-5.3/README.es.md) |
| Inkling 2 Mini | [HIP and CUDA](inkling2-mini/README.md) · [HIP qualification](inkling2-mini/hip-qualification.md) |
| Inkling 2 Small | [Host inspection only](inkling2-small/README.md) |
| ERNIE 5.5 Flash Preview | [HIP generation and HTTP](ernie-5.5-flash-preview/device-pair.md) |
| Nemotron 3.5 Bolt E4B | [Gemma4-family CLI and HTTP](nemotron-3.5-bolt-e4b/README.md) · [Español](nemotron-3.5-bolt-e4b/README.es.md) |
| Hy4-flash / Hy4.1-flash | [Experimental HIP CLI and HTTP](hy4-flash/README.md) · [Español](hy4-flash/README.es.md) |

## Implementation

- [Model family registry](model-families.md) and [shared model specification](../model-specification.md).
- [ERNIE checkpoint binding](ernie-5.5-flash-preview/engine-bind.md) and [pair plan](ernie-5.5-flash-preview/pair-plan.md).
- [Qwen dense host parser](qwen3.8-27b-host.md) and [Flash Next RTX BF16 routing](qwen3.8/rtx-route-bf16.md).
- [MiniMax descriptive graph](../architecture/minimax-model-graph.md) · [Español](../architecture/minimax-model-graph.es.md).

## Research

- Qwen Flash Next experiments · [RTX BF16/MTP diagnostic](qwen3.8/rtx-bf16-mtp-diagnostic.md) and [GSQ speed profile](../gsq-speed-profile.md).
