# Kernels

The [kernel design chapter](../../architecture/05-kernel-design.md) defines shared
ownership and native validation.

## Implementation

- **Dense projection and decoding** · [Q8 weight organization](q8-weight-projection-organization.md), [Q6P32](dense-q6p32-weights.md), [CUDA NVFP4](cuda-nvfp4.md), [Trellis codec](trellis-codec.md) and [CUDA Trellis design](cuda-trellis-design.md).
- **Attention and recurrence** · [QSA cohort agenda](qsa-cohort-agenda.md), [GDN recurrent layout](gdn-recurrent-layout.md), [CUDA GDN prefill overlap](gdn-prefill-overlap.md) and [window folds](window-step-folds.md).
- **MoE and hyper-connections** · [Batched MoE activation](batched-moe-activation.md), [staged router logits](staged-router-logits.md), [Q5_1 grouped runtime](q51-grouped-down-runtime.md), [Q5_1 slot-parallel down](q51-slot-parallel.md) and [persistent HC windows](hc-persistent-window-rows.md).

## Historical

- [CUDA Trellis measurements](cuda-trellis-report.md).

## Research

- **Projection probes** · [Q4_K A8G32 gate/up](q4k-a8g32-native-gate-up.md), [grouped Q5_1 down](q51-grouped-down-probe.md), [HC prefetch](hc-projection-prefetch.md), [virtual Q8 GDN input](virtual-q8-gdn-input.md) and [prefetch variant](virtual-q8-gdn-prefetch.md).

- [DeepSeek residual boundary fusions](../../deepseek41-r1-residual-fusions.md), [DeepSeek routed-down cache policy](../../ds41-mall-policy.md) and [Qwen shared-down cache policy](../../qwen-mall-policy.md).
