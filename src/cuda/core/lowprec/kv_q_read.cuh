#pragma once

#include "warp_gemm.cuh"
#include "../../arch/native_nvfp4.hpp"
#include "strix/lowprec/kv_q.hpp"
#include "strix/lowprec/resolver.hpp"

namespace strix::cuda::core::lowprec::kv_q_read {
namespace kv = ::strix::lowprec::kv_q;
namespace lp = ::strix::lowprec;

namespace detail {

struct NvMma {
    template <lp::Format F>
    __host__ __device__ static constexpr unsigned key_step() {
        if constexpr (F == lp::Format::nvfp4) return 64U;
        if constexpr (F == lp::Format::fp8_e4m3) return 32U;
        return 16U; // Group-scaled INT8 is padded to the K32 instruction.
    }

    __device__ static void sync() { __syncthreads(); }

    template <lp::Format F>
    __device__ static void product([[maybe_unused]] unsigned lane, [[maybe_unused]] const auto& a,
                                   [[maybe_unused]] const auto& b, [[maybe_unused]] const auto& sa,
                                   [[maybe_unused]] const auto& sb, [[maybe_unused]] float* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr unsigned elements = 32U / kv::detail::code_word_bits<F>();
        for (unsigned col = 0; col < kv::tile_rows; col += 8U) {
            const lowprec::detail::WarpTile tile{0U, col, lane / 4U, lane % 4U};
            const auto a_word = [&](std::size_t row, unsigned k) {
                return k < key_step<F>() ? kv::detail::word<F>(a, static_cast<unsigned>(row), k) : 0U;
            };
            const auto b_word = [&](std::size_t row, unsigned k) {
                return k < key_step<F>() ? kv::detail::word<F>(b, static_cast<unsigned>(row), k) : 0U;
            };
            std::uint32_t af[4], bf[2];
            tile.fragments<elements>(af, bf, a_word, b_word);
            float acc[4]{};
            if constexpr (F == lp::Format::bf16) {
                ptx::mma_bf16(acc, af[0], af[1], af[2], af[3], bf[0], bf[1]);
            } else if constexpr (F == lp::Format::int8) {
                int dots[4];
                ptx::mma_s8_seeded(dots, af[0], af[1], af[2], af[3], bf[0], bf[1], 0);
                for (unsigned i = 0; i < 4U; ++i) acc[i] = static_cast<float>(dots[i]);
            } else if constexpr (F == lp::Format::fp8_e4m3) {
                mma_fp8(acc, af, bf[0], bf[1]);
            } else if constexpr (F == lp::Format::nvfp4) {
                std::uint32_t a_scale = 0U, b_scale = 0U;
                for (unsigned j = 0; j < 4U; ++j) {
                    a_scale |= sa(lane / 4U + 8U * (lane & 1U), j) << (8U * j);
                    b_scale |= sb(col + lane / 4U, j) << (8U * j);
                }
                nvfp4::mma_detail::m16n8k64(acc, af[0], af[1], af[2], af[3], bf[0], bf[1], a_scale, b_scale);
            }

            for (unsigned i = 0; i < 4U; ++i)
                out[tile.m_offset(i) * kv::tile_rows + col + tile.n_offset(i)] = acc[i];
        }
#else
        if constexpr (F == lp::Format::bf16) kv::detail::scalar_bf16(lane, a, b, out);
        else __trap();
#endif
    }
};

template <lp::Format F>
__global__ void read_kernel(lp::KvQReadContract contract, lp::KvQReadArgs args) {
    __shared__ kv::detail::Scratch scratch;
    extern __shared__ float accum[];
    const auto head = kv::detail::bind_head(args, contract, blockIdx.y);
    kv::detail::run_tile<NvMma, F>(head, blockIdx.x * kv::tile_rows, threadIdx.x, scratch, accum);
}

} // namespace detail

inline constexpr bool supports_native(lp::DeviceCaps caps, lp::MatrixClass matrix) {
    if (caps.family != lp::InstructionFamily::nv_mma && caps.family != lp::InstructionFamily::nv_wgmma &&
        caps.family != lp::InstructionFamily::nv_blackwell) return false;
    if (!caps.supports(matrix)) return false;
#if defined(STRIX_CUDA_NATIVE_NVFP4)
    if (matrix == lp::MatrixClass::nvfp4) return caps.device == lp::Device::sm_120;
#endif
    return matrix == lp::MatrixClass::bf16 || matrix == lp::MatrixClass::int8 || matrix == lp::MatrixClass::fp8_e4m3;
}

inline cudaError_t enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& resolution,
                           cudaStream_t stream) {
    const auto& contract = resolution.candidate.contract;
    auto bound = args;
    if (!kv::bind_read(contract, bound)) return cudaErrorInvalidValue;
    const auto matrix = resolution.candidate.matrix;
    const bool fallback = resolution.body == lp::Body::dequant_bf16;
    if (resolution.candidate.minimum_tier == lp::Tier::exact && (fallback || !lp::exact_storage(contract)))
        return cudaErrorNotSupported;
    const lp::Format format = fallback ? lp::Format::bf16 : contract.k.format;
    if (!fallback && (resolution.body != lp::Body::native || !kv::native_contract(contract, format) ||
        !((format == lp::Format::bf16 && matrix == lp::MatrixClass::bf16) ||
          (format == lp::Format::int8 && matrix == lp::MatrixClass::int8) ||
          (format == lp::Format::fp8_e4m3 && matrix == lp::MatrixClass::fp8_e4m3) ||
          (format == lp::Format::nvfp4 && matrix == lp::MatrixClass::nvfp4)))) return cudaErrorNotSupported;
    if (args.query_rows == 0U) return cudaSuccess;

    int ordinal = 0;
    cudaDeviceProp prop{};
    if (const auto err = cudaGetDevice(&ordinal); err != cudaSuccess) return err;
    if (const auto err = cudaGetDeviceProperties(&prop, ordinal); err != cudaSuccess) return err;
    const auto caps = lp::capabilities(lp::device_for_sm(static_cast<unsigned>(prop.major),
                                                       static_cast<unsigned>(prop.minor)));
    if (!fallback && !supports_native(caps, matrix)) return cudaErrorNotSupported;
    if (format == lp::Format::nvfp4) {
        if (const auto err = ::strix::cuda::arch::native_nvfp4_status(); err != cudaSuccess) return err;
    }

    const auto shared = kv::detail::shared_bytes(static_cast<unsigned>(args.value_dim));
    const auto bytes = shared - sizeof(kv::detail::Scratch);
    const auto kernel = format == lp::Format::nvfp4 ? detail::read_kernel<lp::Format::nvfp4> :
                        format == lp::Format::fp8_e4m3 ? detail::read_kernel<lp::Format::fp8_e4m3> :
                        format == lp::Format::int8 ? detail::read_kernel<lp::Format::int8> :
                                                     detail::read_kernel<lp::Format::bf16>;
    if (shared > prop.sharedMemPerBlock) {
        cudaFuncAttributes attributes{};
        if (const auto err = cudaFuncGetAttributes(&attributes, kernel); err != cudaSuccess) return err;
        if (attributes.sharedSizeBytes > prop.sharedMemPerBlockOptin ||
            bytes > prop.sharedMemPerBlockOptin - attributes.sharedSizeBytes) return cudaErrorInvalidValue;
        // Keep this idempotent for simultaneous requests with different value widths.
        const auto maximum = prop.sharedMemPerBlockOptin - attributes.sharedSizeBytes;
        if (const auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(maximum)); err != cudaSuccess) return err;
    }
    const dim3 blocks(kv::tiles(static_cast<unsigned>(args.query_rows)), static_cast<unsigned>(args.query_heads));
    kernel<<<blocks, 32U, bytes, stream>>>(contract, bound);
    return cudaGetLastError();
}

} // namespace strix::cuda::core::lowprec::kv_q_read
