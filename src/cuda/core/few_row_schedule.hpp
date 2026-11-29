#pragma once
// Independent, bit-preserving schedule choices for few-row kernels.
namespace strix::cuda::core::trellis_ops {
enum RowR2 : unsigned {
    r2_pre = 1u,    // A fragments loaded before each tile's weight decode (strips: MoE, KDA, DSA, MTP)
    r2_dense = 2u,  // dense FP16 [n][k] strips for the ordinary projections (KDA; DSA when its index is not FP32)
    r2_idx = 4u,    // FP32 index projections for up to four rows as one ascending fmaf chain per output
    r2_hc = 8u,     // hyper-connection mix chains with four-wide shared-memory reads
    r2_par = 16u,   // routed MoE prefix sum and expert compaction with one thread per expert
    r2_all = 31u,
};
}  // namespace strix::cuda::core::trellis_ops
