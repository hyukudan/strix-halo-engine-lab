#pragma once

#include <hip/hip_runtime.h>

#include "bf16.hpp"
#include "rdna_wmma.hpp"
#include "strix/lowprec/contract.hpp"
#include "strix/lowprec/resolver.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strix::lowprec::hip_backend {
namespace gemm_detail {

struct Store {
    std::uint8_t* data;
    std::size_t stride;
    unsigned columns;
    Format format;

    __device__ __forceinline__ void put(unsigned, unsigned row, unsigned column, float value) const {
        if (column >= columns) return;
        auto* dest = data + std::size_t{row} * stride;
        if (format == Format::fp32) {
            __builtin_memcpy(dest + std::size_t{column} * sizeof(value), &value, sizeof(value));
            return;
        }
        const std::uint16_t bits = format == Format::bf16 ? weight::scalar_float::bf16_encode(value)
            : __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(value));
        __builtin_memcpy(dest + std::size_t{column} * sizeof(bits), &bits, sizeof(bits));
    }

    __device__ __forceinline__ void put(unsigned, unsigned row, unsigned column, std::int32_t value) const {
        auto* dest = data + std::size_t{row} * stride + std::size_t{column} * sizeof(value);
        __builtin_memcpy(dest, &value, sizeof(value));
    }
};

struct IntegerOperand {
    operand::Bound matrix;

    template <int Bits, class Fragment>
    __device__ __forceinline__ void load(unsigned row, unsigned k, unsigned count, Fragment* dest) const {
        constexpr unsigned per_word = 32U / Bits;
        constexpr std::uint32_t mask = (1U << Bits) - 1U;
        if (count == rdna_wmma::kTile && (Bits == 8 || k % 2U == 0U) &&
            (matrix.view.column_stride_bytes == 0U || (Bits == 8 && matrix.view.column_stride_bytes == 1U))) {
            const auto* bytes = static_cast<const std::uint8_t*>(matrix.view.data);
            const auto* src = bytes + std::size_t{row} * matrix.view.row_stride_bytes + std::size_t{k} * Bits / 8U;
            __builtin_memcpy(dest, src, sizeof(Fragment));
            return;
        }
        std::uint32_t words[rdna_wmma::kTile / per_word]{};
#pragma unroll
        for (unsigned i = 0U; i < rdna_wmma::kTile; ++i) {  // one exit (no break), so the full unroll always applies
            if (i < count) {
                const auto code = static_cast<std::uint32_t>(operand::code(matrix, row, k + i));
                words[i / per_word] |= (code & mask) << (i % per_word * Bits);
            }
        }
        __builtin_memcpy(dest, words, sizeof(Fragment));
    }

    __device__ __forceinline__ float scale(unsigned row, unsigned col) const {
        return operand::scale(matrix, row, col);
    }
};

struct IntegerArgs {
    IntegerOperand a, b;
    Store destination;
    unsigned rows, columns, inner;
    unsigned a_group, b_group;

    __device__ __forceinline__ unsigned group_end(unsigned first) const {
        const unsigned a_remaining = a_group - first % a_group;
        const unsigned b_remaining = b_group - first % b_group;
        const unsigned shared = a_remaining < b_remaining ? a_remaining : b_remaining;
        return first + (shared < inner - first ? shared : inner - first);
    }

    __device__ __forceinline__ float fold(float acc, int dot, float sa, float sb) const {
        return fmaf(static_cast<float>(dot), __fmul_rn(sa, sb), acc);
    }

    template <class Value>
    __device__ __forceinline__ void store(unsigned row, unsigned column, Value value) const {
        destination.put(0U, row, column, value);
    }
};

struct Bf16Decoder {
    operand::Bound a, b;

    __device__ __forceinline__ std::uint16_t bits(bool left, unsigned row, unsigned k) const {
        return weight::scalar_float::bf16_encode(operand::value(left ? a : b, row, k));
    }
};

inline unsigned group_width(Scale scale, unsigned inner) {
    if (scale.granularity == ScaleGranularity::channel) return 1U;
    if (scale.granularity == ScaleGranularity::group) return scale.group_size;
    return inner;
}

template <int Bits, bool Raw>
hipError_t launch_integer(const IntegerArgs& p, hipStream_t stream) {
    constexpr unsigned maximum_magnitude = 1U << (Bits - 1U);
    constexpr auto max_codes = static_cast<unsigned>(std::numeric_limits<std::int32_t>::max()) /
        (maximum_magnitude * maximum_magnitude);
    const unsigned span = Raw ? p.inner : std::min({p.a_group, p.b_group, p.inner});
    if (span > max_codes) return hipErrorNotSupported;
    if (p.rows <= rdna_wmma::Decode::rows)
        return rdna_wmma::launch<Bits, rdna_wmma::Decode, Raw>(p, stream);
    return rdna_wmma::launch<Bits, rdna_wmma::Prefill, Raw>(p, stream);
}

}  // namespace gemm_detail

// Runs the body selected by the shared resolver. A caller can retry a refused
// native geometry only with a separately admitted fallback resolution.
[[nodiscard]] inline hipError_t launch_gemm_q(const Resolution<GemmQContract>& resolved,
                                              const GemmQArgs& args, hipStream_t stream,
                                              Bf16Workspace workspace = {}) {
    namespace detail = gemm_detail;
    constexpr auto max_dim = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const auto& contract = resolved.candidate.contract;
    if (!valid(contract) || args.k == 0U || args.k > max_dim)
        return hipErrorInvalidValue;
    if (args.m == 0U || args.n == 0U) return hipSuccess;
    const auto item_bytes = format_info(contract.output).block_bytes;
    if (!args.output.data || args.m > max_dim || args.n > max_dim ||
        args.n > std::numeric_limits<std::size_t>::max() / item_bytes)
        return hipErrorInvalidValue;

    operand::Bound a{}, b{};
    if (!operand::bind(contract.a, args.a, args.m, args.k, a) ||
        !operand::bind(contract.b, args.b, args.n, args.k, b))
        return hipErrorInvalidValue;

    const auto row_bytes = args.n * item_bytes;
    const auto stride = args.output.row_stride_bytes == 0U ? row_bytes : args.output.row_stride_bytes;
    const auto base = reinterpret_cast<std::uintptr_t>(args.output.data);
    const auto limit = std::numeric_limits<std::uintptr_t>::max() - base;
    if (stride < row_bytes || row_bytes > limit || (args.m - 1U) > (limit - row_bytes) / stride)
        return hipErrorInvalidValue;

    const auto rows = static_cast<unsigned>(args.m), cols = static_cast<unsigned>(args.n);
    const auto inner = static_cast<unsigned>(args.k);
    const detail::Store output{static_cast<std::uint8_t*>(args.output.data), stride, cols, contract.output};
    const auto& active = strix::hip::arch::detail::current_device_caps();
    const auto caps = capabilities(device_for_gfx(active.arch));
    const bool rdna_layout = caps.family == InstructionFamily::rdna_wmma && active.rdna3_refusal.empty();

    if (resolved.body == Body::dequant_bf16) {
        if (contract.accumulate == Accumulate::i32 || resolved.candidate.minimum_tier == Tier::exact)
            return hipErrorNotSupported;
        return launch_bf16(detail::Bf16Decoder{a, b}, output, rows, cols, inner, workspace, rdna_layout, stream);
    }

    const auto matrix = resolved.candidate.matrix;
    const bool raw = contract.accumulate == Accumulate::i32;
    if (resolved.body != Body::native || !rdna_layout || !caps.supports(matrix) ||
        resolved.candidate.minimum_tier == Tier::exact || (!raw && contract.accumulate != Accumulate::i32_then_fp32) ||
        contract.a.format != contract.b.format)
        return hipErrorNotSupported;

    const detail::IntegerArgs p{{a}, {b}, output, rows, cols, inner,
                                detail::group_width(contract.a.scales, inner), detail::group_width(contract.b.scales, inner)};
    if (matrix == MatrixClass::iu8 && contract.a.format == Format::int8)
        return raw ? detail::launch_integer<8, true>(p, stream) : detail::launch_integer<8, false>(p, stream);
    if (matrix == MatrixClass::iu4 && contract.a.format == Format::int4)
        return raw ? detail::launch_integer<4, true>(p, stream) : detail::launch_integer<4, false>(p, stream);
    return hipErrorNotSupported;
}

}  // namespace strix::lowprec::hip_backend
