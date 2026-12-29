// MiniMax-H3-Image CUDA sm_120a Non-Causal Tensor Core Flash Attention v2.
//   1. BF16 D128 (DiT 56 heads + Token Refiner), BM=128 BN=64:
//      - Q held in registers (0 B extra smem; staged via sK[0]/sV[0]).
//      - 2-stage cp.async double-buffered K and row-major V (kills transpose_v & d_vt).
//      - XOR-swizzled smem + ldmatrix.x4 / ldmatrix.x4.trans (bank-conflict free).
//      - Hardware cvt.rn.bf16x2.f32 + __any_sync(alpha != 1) rescale skip.
//   2. FP16 D64 (Image VAE 16 heads), batched (grid.z = batch), BM=64 BN=64:
//      - Fixes head-interleaved to_qkv [L][heads][3][64] (h*192 + 0/64/128).
//      - Q in registers, 2-stage cp.async, ldmatrix.x4 / ldmatrix.x4.trans, hw f16x2.

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"

#include "cuda/core/flash_attn_sm120_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strix::h3::cuda {

namespace {

using namespace strix::cuda::core::flash_attn_sm120;

template <bool Sparse>
void prepare_d128() {
    int device = 0, limit = 0;
    cuda_check(cudaGetDevice(&device), "D128 current device");
    cuda_check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
               "D128 opt-in shared memory");
    if (!admits_d128(limit)) {
        throw std::runtime_error("H3 CUDA D128 requires 65536 shared bytes per block, device offers "
                                 + std::to_string(limit));
    }
    cuda_check(cudaFuncSetAttribute(flash_attn_bf16_d128_v2_kernel<Sparse>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, kD128Bytes),
               "D128 dynamic shared memory opt-in");
}

}  // namespace

void SparseWorkspace::release() {
    if (kc) { cudaFree(kc); kc = nullptr; }
    if (qbar) { cudaFree(qbar); qbar = nullptr; }
    if (mean) { cudaFree(mean); mean = nullptr; }
    if (var) { cudaFree(var); var = nullptr; }
    if (thr) { cudaFree(thr); thr = nullptr; }
    if (tile_list) { cudaFree(tile_list); tile_list = nullptr; }
    if (tile_count) { cudaFree(tile_count); tile_count = nullptr; }
    cap_s = 0;
    bytes = 0;
}

void SparseWorkspace::ensure(std::uint32_t S) {
    if (S <= cap_s) return;
    release();
    const std::uint32_t KT = div_up(S, static_cast<std::uint32_t>(kBN128));
    const std::uint32_t QT = div_up(S, static_cast<std::uint32_t>(kBM128));
    const std::size_t inner = static_cast<std::size_t>(kHeads128) * kD128;
    const std::size_t kc_b = static_cast<std::size_t>(KT) * inner * sizeof(std::uint16_t);
    const std::size_t qb_b = static_cast<std::size_t>(KT) * inner * sizeof(float);
    const std::size_t mv_b = inner * sizeof(float);
    const std::size_t thr_b = static_cast<std::size_t>(KT) * kHeads128 * sizeof(float);
    const std::size_t nl = static_cast<std::size_t>(QT) * kHeads128;
    const std::size_t tl_b = nl * KT * sizeof(std::int32_t);
    const std::size_t tc_b = nl * sizeof(std::uint32_t);

    cuda_check(cudaMalloc(&kc, kc_b), "sparse kc");
    cuda_check(cudaMalloc(&qbar, qb_b), "sparse qbar");
    cuda_check(cudaMalloc(&mean, mv_b), "sparse mean");
    cuda_check(cudaMalloc(&var, mv_b), "sparse var");
    cuda_check(cudaMalloc(&thr, thr_b), "sparse thr");
    cuda_check(cudaMalloc(&tile_list, tl_b), "sparse tile_list");
    cuda_check(cudaMalloc(&tile_count, tc_b), "sparse tile_count");
    cap_s = S;
    bytes = kc_b + qb_b + 2 * mv_b + thr_b + tl_b + tc_b;
}

void launch_flash_attn_bf16_d128(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                 const std::uint16_t* d_v, std::uint64_t v_stride,
                                 std::uint32_t rows, std::uint32_t keys,
                                 std::uint16_t* d_out, void* stream) {
    if (rows == 0 || keys == 0) return;
    prepare_d128<false>();
    dim3 grid(div_up(rows, kBM128), kHeads128);
    flash_attn_bf16_d128_v2_kernel<false><<<grid, kThreads128, kD128Bytes, static_cast<cudaStream_t>(stream)>>>(
        d_q, d_k, d_v, v_stride, rows, keys, d_out, nullptr, nullptr, 0U);
    check_launch("flash_attn_bf16_d128_v2");
}

void launch_flash_attn_bf16_d128_sparse(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                        const std::uint16_t* d_v, std::uint64_t v_stride,
                                        std::uint32_t S, std::uint32_t prefix_rows,
                                        const SparseOptions& opts, SparseWorkspace& ws,
                                        std::uint16_t* d_out, void* stream) {
    if (S == 0) return;
    const std::uint32_t KT = div_up(S, static_cast<std::uint32_t>(kBN128));
    const std::uint32_t QT = div_up(S, static_cast<std::uint32_t>(kBM128));
    if (!use_sparse_d128(S, prefix_rows)) {
        launch_flash_attn_bf16_d128(d_q, d_k, d_v, v_stride, S, S, d_out, stream);
        return;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    prepare_d128<true>();
    ws.ensure(S);

    sparse_centroid_qk_kernel<<<dim3(KT, 2U), kCenThreads, 0, cs>>>(d_k, d_q, S, ws.kc, ws.qbar);
    sparse_stats_kernel<<<kHeads128, kD128, 0, cs>>>(ws.kc, KT, ws.mean, ws.var);
    const float c = kSparseScoreScale;
    sparse_threshold_kernel<<<div_up(KT * kHeads128, 64U), 64U, 0, cs>>>(
        ws.qbar, KT, ws.mean, ws.var, c, c * c, opts.tau, ws.thr);
    sparse_select_compact_kernel<<<dim3(QT, kHeads128), 256U, 0, cs>>>(
        KT, prefix_rows, opts.band, ws.qbar, ws.thr, ws.kc, c, ws.tile_list, ws.tile_count);
    check_launch("sparse_router");

    flash_attn_bf16_d128_v2_kernel<true><<<dim3(QT, kHeads128), kThreads128, kD128Bytes, cs>>>(
        d_q, d_k, d_v, v_stride, S, S, d_out, ws.tile_list, ws.tile_count, KT);
    check_launch("flash_attn_bf16_d128_v2_sparse");
}

void launch_flash_attn_f16_d64(const std::uint16_t* d_qkv, std::uint32_t rows,
                               std::uint32_t heads, std::uint16_t* d_out,
                               void* stream) {
    launch_flash_attn_f16_d64_batched(d_qkv, 1U, rows, heads, d_out, stream);
}

void launch_flash_attn_f16_d64_batched(const std::uint16_t* d_qkv, std::uint32_t batch,
                                       std::uint32_t rows, std::uint32_t heads,
                                       std::uint16_t* d_out, void* stream) {
    if (batch == 0 || rows == 0 || heads == 0) return;
    dim3 grid(div_up(rows, kBM64), heads, batch);
    flash_attn_f16_d64_batched_kernel<<<grid, kThreads64, 0, static_cast<cudaStream_t>(stream)>>>(
        d_qkv, rows, heads, d_out);
    check_launch("flash_attn_f16_d64_batched");
}

}  // namespace strix::h3::cuda
