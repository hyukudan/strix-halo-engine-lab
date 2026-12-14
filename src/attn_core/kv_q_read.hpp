#pragma once

#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/arch.hpp"
#include "strix/lowprec/kv_q.hpp"
#include "strix/lowprec/resolver.hpp"
#include "attn_core/wmma_frag.hpp"
#include "core/integer_operand.hpp"

#include <hip/hip_runtime.h>
#include <type_traits>

namespace strix::attn_core::kv_q_read {
namespace kv = strix::lowprec::kv_q;
namespace lp = strix::lowprec;

namespace detail {

struct RdnaWmma {
    template <lp::Format>
    __host__ __device__ static constexpr unsigned key_step() { return 16U; }

    __device__ static void sync() { __syncthreads(); }

    template <lp::Format F>
    __device__ static void product([[maybe_unused]] unsigned lane, [[maybe_unused]] const auto& a,
                                   [[maybe_unused]] const auto& b, const auto&, const auto&,
                                   [[maybe_unused]] float* out) {
#if !defined(__HIP_DEVICE_COMPILE__) || STRIX_HIP_ARCH_RDNA3_LAYOUT
        const unsigned column = lane % kv::tile_rows;
        if constexpr (F == lp::Format::bf16 || F == lp::Format::fp16) {
            tile::Frag fa{}, fb{};
            for (unsigned k = 0; k < kv::tile_rows; ++k) {
                fa[k] = static_cast<unsigned short>(a(column, k));
                fb[k] = static_cast<unsigned short>(b(column, k));
            }
            constexpr auto type = F == lp::Format::bf16 ? tile::Operand::bf16 : tile::Operand::f16;
            const auto acc = tile::mma<type>(fa, fb, tile::acc_zero());
            for (unsigned i = 0; i < 8U; ++i) out[tile::acc_row(i, lane) * kv::tile_rows + column] = acc[i];
        } else {
            constexpr int bits = F == lp::Format::int4 ? 4 : 8;
            constexpr unsigned words = kv::tile_rows * static_cast<unsigned>(bits) / 32U;
            using I2 = int __attribute__((ext_vector_type(2)));
            using I4 = int __attribute__((ext_vector_type(4)));
            using Fragment = std::conditional_t<bits == 4, I2, I4>;
            using Acc = int __attribute__((ext_vector_type(8)));
            Fragment fa{}, fb{};
            for (unsigned i = 0; i < words; ++i) {
                const auto k = i * (32U / static_cast<unsigned>(bits));
                fa[i] = __builtin_bit_cast(int, kv::detail::word<F>(a, column, k));
                fb[i] = __builtin_bit_cast(int, kv::detail::word<F>(b, column, k));
            }
            const auto acc = core::integer_wmma<bits>(fa, fb, Acc{});
            for (unsigned i = 0; i < 8U; ++i)
                out[tile::acc_row(i, lane) * kv::tile_rows + column] = static_cast<float>(acc[i]);
        }
#else
        if constexpr (F == lp::Format::bf16) kv::detail::scalar_bf16(lane, a, b, out);
        else __builtin_trap();
#endif
    }
};

template <lp::Format F>
__global__ void read_kernel(lp::KvQReadContract contract, lp::KvQReadArgs args) {
    __shared__ kv::detail::Scratch scratch;
    extern __shared__ float accum[];
    const auto head = kv::detail::bind_head(args, contract, blockIdx.y);
    kv::detail::run_tile<RdnaWmma, F>(head, blockIdx.x * kv::tile_rows, threadIdx.x, scratch, accum);
}

} // namespace detail

inline constexpr bool supports_native(lp::DeviceCaps caps, lp::MatrixClass matrix) {
    return (caps.device == lp::Device::rdna3 || lp::is_rdna35(caps.device)) && caps.supports(matrix) &&
           (matrix == lp::MatrixClass::bf16 || matrix == lp::MatrixClass::fp16 || matrix == lp::MatrixClass::iu8 || matrix == lp::MatrixClass::iu4);
}

inline hipError_t enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& resolution,
                          hipStream_t stream) {
    const auto& contract = resolution.candidate.contract;
    auto bound = args;
    if (!kv::bind_read(contract, bound)) return hipErrorInvalidValue;
    const auto matrix = resolution.candidate.matrix;
    const bool fallback = resolution.body == lp::Body::dequant_bf16;
    if (resolution.candidate.minimum_tier == lp::Tier::exact && (fallback || contract.k.format == lp::Format::fp16 || contract.v.format == lp::Format::fp16 ||
        !lp::exact_storage(contract)))
        return hipErrorNotSupported;
    const lp::Format format = fallback ? lp::Format::bf16 : contract.k.format;
    if (!fallback && (resolution.body != lp::Body::native || !kv::native_contract(contract, format) ||
        !((format == lp::Format::bf16 && matrix == lp::MatrixClass::bf16) ||
          (format == lp::Format::fp16 && matrix == lp::MatrixClass::fp16) ||
          (format == lp::Format::int8 && matrix == lp::MatrixClass::iu8) ||
          (format == lp::Format::int4 && matrix == lp::MatrixClass::iu4)))) return hipErrorNotSupported;
    if (args.query_rows == 0U) return hipSuccess;

    int ordinal = 0;
    hipDeviceProp_t props{};
    if (const auto err = hipGetDevice(&ordinal); err != hipSuccess) return err;
    if (const auto err = hipGetDeviceProperties(&props, ordinal); err != hipSuccess) return err;
    const auto caps = lp::capabilities(lp::device_for_gfx(props.gcnArchName));
    if (!fallback && (!supports_native(caps, matrix) ||
        !hip::arch::launch_refusal(props.gcnArchName, static_cast<unsigned>(props.warpSize),
                                 hip::arch::LaunchRequirement::Rdna3Layout).empty()))
        return hipErrorNotSupported;
    const auto values = static_cast<unsigned>(args.value_dim);
    if (kv::detail::shared_bytes(values) > props.sharedMemPerBlock) return hipErrorInvalidValue;
    const auto bytes = kv::detail::shared_bytes(values) - sizeof(kv::detail::Scratch);
    const dim3 blocks(kv::tiles(static_cast<unsigned>(args.query_rows)), static_cast<unsigned>(args.query_heads));
    switch (format) {
        case lp::Format::fp16:
            detail::read_kernel<lp::Format::fp16><<<blocks, 32U, bytes, stream>>>(contract, bound);
            break;
        case lp::Format::int8:
            detail::read_kernel<lp::Format::int8><<<blocks, 32U, bytes, stream>>>(contract, bound);
            break;
        case lp::Format::int4:
            detail::read_kernel<lp::Format::int4><<<blocks, 32U, bytes, stream>>>(contract, bound);
            break;
        default:
            detail::read_kernel<lp::Format::bf16><<<blocks, 32U, bytes, stream>>>(contract, bound);
    }
    return hipGetLastError();
}

} // namespace strix::attn_core::kv_q_read
