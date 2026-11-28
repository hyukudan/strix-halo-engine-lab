// HIP gate_up / down_combine launches of the grouped expert family on Strix pack (SP2 / SP3) matrices: the format is
// data. The expert directory is the family's own (device_grouped::ExpertWeights of PackedMatrix); an SP matrix is a
// PackedMatrix whose `codes` point at the 16-byte tensor header followed by the payload (SpOperand::from_matrix), and
// `rows` / `columns` are the logical rows and columns. gate_up is ONE matrix of 2 * intermediate rows (gate rows, then
// up rows, one table), down one matrix of hidden rows. The bodies are the one-row bodies of microscaled_r1.hpp
// (gate_up_assignment / down_combine_ranked) with the streamed SP operand in place of PackedOperand; the NVFP4 /
// MXFP8 launches are not touched. Bits are chosen per matrix from the header (sp_header_bits), so a pack may carry SP3
// gate_up with SP2 down.
#pragma once

#include "moe_core/microscaled_r1_sp.hpp"

#if defined(__HIPCC__)

namespace strix::moe_core::microscaled_r1 {

// Header facts of an SP matrix, read on the host from the matrix bytes before the device pointers are bound.
struct SpHeader {
    unsigned bits;  // 2 or 3, 0 when the header is not a Strix pack header of this family
    int base;
};
inline SpHeader sp_header_bits(const std::uint8_t* header) {
    const unsigned bits = header[1];
    if (header[0] != weight::sp::kVersion || (bits != 2U && bits != 3U) || header[2] != 5U) return {0U, 0};
    return {bits, static_cast<std::int8_t>(header[4])};
}

namespace detail {

template <unsigned Bits>
__device__ __forceinline__ SpOperand<Bits> sp_operand(const packed::PackedMatrix& matrix) {
    return SpOperand<Bits>::from_matrix(matrix);
}

template <unsigned Bits, unsigned TopK, unsigned GateColumns, bool TailAhead>
__device__ __forceinline__ void gate_up_sp_assignment(Args args, unsigned assignment, unsigned block) {
    if (args.failure && args.failure[assignment / TopK] != 0U) return;
    const unsigned expert = args.ids[assignment];
    if (expert >= args.experts) return;
    const unsigned col = gate_first_column(block, threadIdx.x / kWarp, GateColumns);
    if (col >= args.intermediate) return;
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned live = args.intermediate - col;
    const auto at = row_offsets<TopK>(assignment / TopK, args.hidden, args.intermediate);
    const float* input = args.input + at.input;
    auto* activation_row = args.activation + at.activation + std::size_t{assignment % TopK} * args.intermediate;
    using Operand = SpOperand<Bits>;
    const Operand weights = sp_operand<Bits>(args.matrices[expert].gate_up);
    const WaveRows<Operand, GateColumns> row_of{weights, col, args.intermediate, live};
    typename Operand::Tile16Address rows[2U * GateColumns];
    float pair[2U * GateColumns];
#pragma unroll
    for (unsigned i = 0; i < 2U * GateColumns; ++i) {
        rows[i] = row_of(i);
        pair[i] = 0.0F;
    }
    stream_rows<TailAhead>(weights, row_of, rows, input, args.hidden, lane, pair);
#pragma unroll
    for (unsigned i = 0; i < 2U * GateColumns; ++i) pair[i] = gemv::butterfly_sum(pair[i]);
    if (lane == 0U) {
        const moe::SoftcappedSwiglu<activation::DeviceMath> swiglu{args.gate_cap, args.up_cap};
#pragma unroll
        for (unsigned i = 0; i < GateColumns; ++i) {
            if (i >= live) break;
            activation_row[col + i] = activation::activate_bf16(swiglu, pair[i], pair[GateColumns + i]);
        }
    }
}

template <unsigned Bits, unsigned TopK, unsigned GateColumns = kGateColumns, bool TailAhead = false>
__global__ __launch_bounds__(kThreads, kMinWavesPerEu) void gate_up_sp(Args args) {
    gate_up_sp_assignment<Bits, TopK, GateColumns, TailAhead>(args, blockIdx.y, blockIdx.x);
}

template <unsigned Bits, unsigned TopK, unsigned DownColumns, bool TailAhead>
__device__ __forceinline__ void down_combine_sp_row(Args args) {
    if (args.failure && args.failure[blockIdx.y] != 0U) return;
    const auto at = row_offsets<TopK>(blockIdx.y, args.hidden, args.intermediate);
    args.ids += at.route;
    args.weights += at.route;
    args.activation += at.activation;
    args.output += at.output;
    __shared__ float terms[DownColumns][TopK];
    const unsigned col = blockIdx.x * DownColumns;
    const unsigned live = args.hidden - col;
    const unsigned lane = threadIdx.x % kWarp;
    using Operand = SpOperand<Bits>;
    for (unsigned slot = threadIdx.x / kWarp; slot < TopK; slot += kWarps) {
        const unsigned expert = args.ids[slot];
        if (expert >= args.experts) continue;
        const auto* input = args.activation + std::size_t{slot} * args.intermediate;
        const Operand weights = sp_operand<Bits>(args.matrices[expert].down);
        const WaveRows<Operand, DownColumns> row_of{weights, col, 0U, live};
        typename Operand::Tile16Address rows[DownColumns];
        float projected[DownColumns];
#pragma unroll
        for (unsigned i = 0; i < DownColumns; ++i) {
            rows[i] = row_of(i);
            projected[i] = 0.0F;
        }
        stream_rows<TailAhead>(weights, row_of, rows, input, args.intermediate, lane, projected);
#pragma unroll
        for (unsigned i = 0; i < DownColumns; ++i) projected[i] = gemv::butterfly_sum(projected[i]);
        if (lane == 0U) {
            const unsigned rank = StableExpertRank{}.template position<TopK>(args, slot, expert);
#pragma unroll
            for (unsigned i = 0; i < DownColumns; ++i) {
                terms[i][rank] = combine::weighted_bf16<false>(args.weights[slot], projected[i]);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
#pragma unroll
        for (unsigned slot = 0; slot < TopK; ++slot) {
            if (args.ids[slot] >= args.experts) return;
        }
#pragma unroll
        for (unsigned i = 0; i < DownColumns; ++i) {
            if (i >= live) break;
            float result = 0.0F;
#pragma unroll
            for (unsigned slot = 0; slot < TopK; ++slot) result = __fadd_rn(result, terms[i][slot]);
            args.output[col + i] = combine::rounded_bf16<false>(result);
        }
    }
}

template <unsigned Bits, unsigned TopK, unsigned DownColumns, bool TailAhead = false>
__global__ __launch_bounds__(kThreads, kMinWavesPerEu) void down_combine_sp(Args args) {
    down_combine_sp_row<Bits, TopK, DownColumns, TailAhead>(args);
}

}  // namespace detail

// Down columns per wave of an SP down launch: the SP3 body holds four outputs without spill; SP2 takes two (four
// outputs spill on gfx1151, see tests/moe_core/microscaled_r1_sp_hip.hip).
template <unsigned Bits>
inline constexpr unsigned kSpDownColumns = Bits == 2U ? 2U : detail::kDownColumns;

// The rows of an SP matrix are streamed in whole 128-value superblocks and read 4-byte aligned.
template <unsigned TopK>
inline bool fits_sp(const Args& a, unsigned rows) {
    constexpr unsigned k = SpOperand<3>::Trait::Storage::elements;
    return rows >= 1U && rows <= kMaxLaunchRows && a.matrices && a.ids && a.weights && a.input && a.activation &&
           a.output && a.experts >= TopK && a.hidden >= k && a.hidden % k == 0U && a.intermediate >= k &&
           a.intermediate % k == 0U && std::isfinite(a.gate_cap) && a.gate_cap > 0.0F && std::isfinite(a.up_cap) &&
           a.up_cap > 0.0F &&
           std::uint64_t{rows} * TopK * a.intermediate <= std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) &&
           std::uint64_t{rows} * a.hidden <= std::numeric_limits<unsigned>::max();
}

// `bits` is the header width of the gate_up matrices of the whole bank (one bits value per launch: the expert bank is
// one format per projection); `down_bits` that of the down matrices.
template <unsigned TopK>
inline hipError_t launch_gate_up_sp(unsigned bits, const Args& args, hipStream_t stream, unsigned rows = 1U) {
    if (!fits_sp<TopK>(args, rows) || (bits != 2U && bits != 3U)) return hipErrorInvalidValue;
    const unsigned columns = gate_blocks(args.intermediate, detail::kGateColumns);
    if (!grid_launchable(columns, std::uint64_t{rows} * TopK, detail::kThreads, kBackendGridLimits))
        return hipErrorInvalidValue;
    const dim3 grid(columns, rows * TopK);
    if (bits == 3U) {
        detail::gate_up_sp<3U, TopK><<<grid, detail::kThreads, 0, stream>>>(args);
    } else {
        detail::gate_up_sp<2U, TopK><<<grid, detail::kThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

template <unsigned TopK>
inline hipError_t launch_down_combine_sp(unsigned bits, const Args& args, hipStream_t stream, unsigned rows = 1U) {
    if (!fits_sp<TopK>(args, rows) || (bits != 2U && bits != 3U)) return hipErrorInvalidValue;
    const unsigned columns3 = down_blocks(args.hidden, kSpDownColumns<3U>);
    const unsigned columns2 = down_blocks(args.hidden, kSpDownColumns<2U>);
    const unsigned columns = bits == 3U ? columns3 : columns2;
    if (!grid_launchable(columns, rows, detail::kThreads, kBackendGridLimits)) return hipErrorInvalidValue;
    const dim3 grid(columns, rows);
    if (bits == 3U) {
        detail::down_combine_sp<3U, TopK, kSpDownColumns<3U>><<<grid, detail::kThreads, 0, stream>>>(args);
    } else {
        detail::down_combine_sp<2U, TopK, kSpDownColumns<2U>><<<grid, detail::kThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

}  // namespace strix::moe_core::microscaled_r1

#endif  // __HIPCC__
