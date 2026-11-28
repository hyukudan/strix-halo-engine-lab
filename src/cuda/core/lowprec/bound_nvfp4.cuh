#pragma once

#include "../arch/sm120/nvfp4_tile.cuh"
#include "../../arch/native_nvfp4.hpp"

namespace strix::cuda::core::nvfp4::tile {

inline cudaError_t enqueue_bound_nvfp4(const GemmArgs& a, cudaStream_t stream) {
    if (!valid(a)) return cudaErrorInvalidValue;
    if (auto e = ::strix::cuda::arch::native_nvfp4_status(); e != cudaSuccess) return e;
    // Feed trait: same tiles, same stage bytes, same MMA order (bitwise); only the stage copy and its synchronisation differ.
    // H16 trait (BF16 hidden rows) is a compile-time instantiation: the FP32 kernels carry no H16 code.
    const bool bulk = a.feed == Feed::bulk, h16 = a.y16 != nullptr;
    const auto kernel = bulk ? (h16 ? sm120::gemm_kernel<Feed::bulk, true> : sm120::gemm_kernel<Feed::bulk, false>)
                             : (h16 ? sm120::gemm_kernel<Feed::lsu, true> : sm120::gemm_kernel<Feed::lsu, false>);
    using Lsu = tall::Dense4<false, false>;
    using Bulk = tall::Dense4<true, false>;
    const unsigned threads = bulk ? Bulk::tile.threads : Lsu::tile.threads;
    // CUDA applies the attribute to the current device; idempotent, no process-global flag.
    if (auto e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm120::kSmem)); e != cudaSuccess)
        return e;
    const std::uint32_t per_cta = a.epi == Epi::glu ? Lsu::glu_outputs : Lsu::tile.outputs;
    const std::uint64_t tiles = static_cast<std::uint64_t>((a.out + per_cta - 1) / per_cta) * (a.rows_pad / Lsu::tile.rows);
    if (tiles > 0x7fffffffULL) return cudaErrorInvalidValue;
    kernel<<<static_cast<unsigned>(tiles), threads, sm120::kSmem, stream>>>(a);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::nvfp4::tile
