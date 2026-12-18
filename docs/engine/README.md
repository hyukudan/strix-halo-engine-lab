# Engine implementation

## Active

- [Add a model](adding-a-model.md) · [Español](adding-a-model.es.md) · [Add an engine family](../adding-an-engine.md).
- [Shared core ownership](shared-cores.md) and [backend entry points](backends.md).
- [Profiles and rollback](../toggles.md), [optimization catalog](../optimizations.md) and [generated optimization table](optimization-table.md).
- [Two-node inference](serve/two-node.md), [topology and placement](topology.md), and [vision input](vision.md).

## Implementation

- [Serving](serving/README.md), [prefill](prefill/README.md), [speculative decoding](speculative/README.md) and [kernels](kernels/README.md).
- **Execution and scheduling** · [Session layer](session-layer.md), [decode profile](decode/optimization-profile.md), [deferred MoE status](decode/deferred-moe-status.md), [generation output](decode/generation-output.md), [host lane and byte budget](scheduling/host-lane.md), [cohort scheduler](scheduling/multi-request-cohort.md) and [joint serving windows](scheduling/joint-serving-windows.md).
- **Weights and memory** · [Weight plans](weight-plans.md), [formats](weight-formats.md), [CUDA sources](cuda-weight-sources.md), [CPU and Intel sources](weight-cpu-intel.md), [loading queue](scheduling/weight-load-queue.md), [expert residency](memory/expert-residency.md) and [Trellis-to-Strix transcode](trellis-transcode.md).
- **State and transport** · [Recurrent state](recurrent-state.md), [paged KV](paged-kv-binding.md), [KV sharding](kv-sharding.md), [communicator](transport/communicator.md), [USB4 queue integration](transport/usb4-gpu-queue-integration.md) and [state handoff](../xfer.md) and [distributed runtime owners](transport/distributed-owner-inventory.md).
- **Evidence** · [Receipts](receipts.md), [profile receipt coverage](profile-receipt-coverage.md), [band-edge timing campaign](bench-band-edges.md) and [arithmetic policies](../optimizations/numeric-arithmetic-policies.md).

## Research

- [Shared-expert stream overlap](scheduling/moe-shared-overlap.md), [fork/join arena](scheduling/moe-fork-join-arena.md) and [staged transport readiness](transport/staged-readiness.md).

## Historical

- **Checkpoint storage adoption** · [DeepSeek pair](checkpoint-ds41-adoption.md), [DeepSeek prefix](checkpoint-ds41-prefix-adoption.md), [DeepSeek CUDA](checkpoint-cuda-ds41-adoption.md).
- **Session owner adoption** · [DeepSeek pair](session-ds41-owner-adoption.md), [DeepSeek prefix](session-ds41-prefix-owner-adoption.md), [GLM](session-glm-owner-adoption.md), [Qwen serial](session-qwen-serial-adoption.md) and [Qwen owner](session-qwen-owner-adoption.md).
