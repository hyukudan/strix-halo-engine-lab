#pragma once
// F7 short convolution, decode form with a coded per-channel history (the companion of short_convolution.hpp, whose
// FP32 form keeps history [taps - 1][channel]). Here each channel owns `taps` history slots in the binder's codec,
// oldest first, with the current row last: [channel][taps]. One row of one channel:
//   history[0 .. taps-2] = history[1 .. taps-1];  history[taps-1] = Codec::encode(input)
//   sum = weighted_taps<false>(decode(history[t]) * weight[channel * taps + t])   (from +0, tap order, TU contraction)
//   output = Epilogue::apply(sum)                                                  (default: SiLU, then Codec::round)
// The output overwrites the input in place. Rows of one channel run in order (the history is sequential); channels are
// independent. Hooks: Codec {Slot, encode(float), decode(Slot), round(float)}, Load {Kind, load(const void*, Kind, index)}.
// The expressions are the former GDN conv update text verbatim (bits of every existing binder unchanged).
#include <cmath>  // expf
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "core/short_convolution.hpp"
#define STRIX_CONV_RING_FHD __host__ __device__ __forceinline__
#else
#define STRIX_CONV_RING_FHD inline
#endif

namespace strix::core::causal_conv {

// SiLU of the tap sum, rounded by the history codec (the stored activation has the codec's precision).
template <class Codec> struct SiluRound {
    STRIX_CONV_RING_FHD static float apply(float sum) {
        const float silu =
            sum /
            (1.0F +
             expf(-sum));
        return Codec::round(
            silu);
    }
};

// Optional per-channel bias added to the tap sum before SiLU and history-codec rounding (e.g. Mamba-2 conv1d).
// When bias is null/omitted, delegates directly to SiluRound<Codec> with zero extra addition.
template <class Codec> struct SiluBiasRound {
    STRIX_CONV_RING_FHD static float apply(float sum) {
        return SiluRound<Codec>::apply(sum);
    }
    STRIX_CONV_RING_FHD static float apply(float sum, float bias) {
        return SiluRound<Codec>::apply(sum + bias);
    }
    STRIX_CONV_RING_FHD static float apply(float sum, const float* bias, std::uint32_t channel) {
        return bias != nullptr ? SiluRound<Codec>::apply(sum + bias[channel]) : SiluRound<Codec>::apply(sum);
    }
};

// Row stride in elements: 0 defaults to `channels` (dense rows); nonzero stride indexes interleaved rows in place
// (e.g. 6144 conv channels inside a 10304-wide Mamba-2 in_proj row without a copy kernel).
STRIX_CONV_RING_FHD constexpr std::uint64_t effective_row_stride(std::uint32_t channels, unsigned row_stride = 0U) {
    return row_stride != 0U ? static_cast<std::uint64_t>(row_stride) : static_cast<std::uint64_t>(channels);
}

namespace detail {
template <class Epilogue>
STRIX_CONV_RING_FHD float apply_epilogue(float sum, const float* bias, std::uint32_t channel) {
    if constexpr (requires { Epilogue::apply(sum, bias, channel); }) {
        return Epilogue::apply(sum, bias, channel);
    } else if constexpr (requires { Epilogue::apply(sum, 0.0F); }) {
        return bias != nullptr ? Epilogue::apply(sum, bias[channel]) : Epilogue::apply(sum);
    } else {
        return Epilogue::apply(bias != nullptr ? (sum + bias[channel]) : sum);
    }
}

template <class Epilogue>
STRIX_CONV_RING_FHD float apply_epilogue_scalar(float sum, float bias) {
    if constexpr (requires { Epilogue::apply(sum, bias); }) {
        return Epilogue::apply(sum, bias);
    } else {
        return Epilogue::apply(sum + bias);
    }
}
}  // namespace detail

// Shift one channel's history by one row and append the coded input. The input is read after the shift (the order of
// the former text: a value read before the shift schedules the loads differently).
template <class Codec>
STRIX_CONV_RING_FHD void ring_push(typename Codec::Slot* state, std::uint32_t taps, const float* input) {
    for (std::uint32_t index = 0;
         index + 1U < taps;
         ++index) {
        state[index] =
            state[index + 1U];
    }
    state[taps - 1U] =
        Codec::encode(
            *input);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
// Register-history advance (the history of a channel held in registers, oldest first): shift by one slot, then store
// the new last slot. A caller that commits the history later (deferred windows) feeds the coded slot it saved
// (ring_advance); a caller that runs a row feeds its input, which is read and encoded after the shift
// (ring_advance_input; a value read before the shift schedules the loads differently).
template <class Slot, std::uint32_t Taps>
__device__ __forceinline__ void ring_shift(Slot (&window)[Taps]) {
#pragma unroll
    for (std::uint32_t index = 0; index + 1U < Taps; ++index) window[index] = window[index + 1U];
}
template <class Slot, std::uint32_t Taps>
__device__ __forceinline__ void ring_advance(Slot (&window)[Taps], Slot value) {
    ring_shift(window);
    window[Taps - 1U] = value;
}
template <class Codec, std::uint32_t Taps>
__device__ __forceinline__ void ring_advance_input(typename Codec::Slot (&window)[Taps], float input) {
    ring_shift(window);
    window[Taps - 1U] = Codec::encode(input);
}

// Tap chain over a register history: sum from +0, tap order, sum += decode(window[t]) * weight[weight_base + t]
// (TU contraction, as ring_update_rows_registers_kernel and the window routes always computed it).
template <class Codec, class Load, std::uint32_t Taps>
__device__ __forceinline__ float ring_tap_sum(const typename Codec::Slot (&window)[Taps], const void* conv_weights,
                                              typename Load::Kind weight_kind_value, std::uint64_t weight_base) {
    float sum = 0.0F;
    for (std::uint32_t index = 0; index < Taps; ++index)
        sum += Codec::decode(window[index]) * Load::load(conv_weights, weight_kind_value, weight_base + index);
    return sum;
}

template <class Codec, class Load, class Epilogue = SiluRound<Codec>>
__device__ __forceinline__ void ring_update(
    float* qkv, typename Codec::Slot* conv_state, const void* conv_weights,
    typename Load::Kind weight_kind_value, std::uint32_t kernel_size, std::uint32_t channel,
    const float* bias = nullptr) {
    auto* state =
        conv_state +
        static_cast<std::uint64_t>(
            channel) *
            kernel_size;

    ring_push<Codec>(state, kernel_size, qkv + channel);

    const float sum = weighted_taps<false>(kernel_size,
        [&](std::uint32_t tap) { return Codec::decode(state[tap]); },
        [&](std::uint32_t tap) {
            return Load::load(conv_weights, weight_kind_value,
                              static_cast<std::uint64_t>(channel) * kernel_size + tap);
        });
    qkv[channel] = bias != nullptr
        ? detail::apply_epilogue<Epilogue>(sum, bias, channel)
        : Epilogue::apply(sum);
}

// One row, one thread per channel; a non-null nonzero `reject` (graph status) skips the launch's work.
template <class Codec, class Load, class Epilogue = SiluRound<Codec>>
__global__ void ring_update_kernel(
    float* qkv,
    typename Codec::Slot* conv_state,
    const void* conv_weights,
    typename Load::Kind weight_kind_value,
    std::uint32_t channels,
    std::uint32_t kernel_size, std::uint32_t* reject) {
    if (reject != nullptr && *reject != 0) return;
    const auto channel =
        static_cast<std::uint32_t>(
            blockIdx.x) *
            blockDim.x +
        threadIdx.x;
    if (channel >= channels) {
        return;
    }

    ring_update<Codec, Load, Epilogue>(qkv, conv_state, conv_weights, weight_kind_value, kernel_size, channel);
}

// Rows form: one thread per channel walks rows [row][channels] in order (bitwise the per-row launches).
template <class Codec, class Load, bool Stage = false, class Epilogue = SiluRound<Codec>>
__global__ void ring_update_rows_kernel(float* qkv, typename Codec::Slot* conv_state, const void* conv_weights,
                                        typename Load::Kind kind, std::uint32_t channels, std::uint32_t kernel_size,
                                        std::uint32_t rows, const typename Codec::Slot* base,
                                        typename Codec::Slot* tape) {
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const auto offset = static_cast<std::uint64_t>(channel) * kernel_size;
    if constexpr (Stage) {
        for (std::uint32_t tap = 0; tap < kernel_size; ++tap)
            conv_state[offset + tap] = base[offset + tap];
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
        const auto row = static_cast<std::uint64_t>(r) * channels;
        ring_update<Codec, Load, Epilogue>(qkv + row, conv_state, conv_weights, kind, kernel_size, channel);
        if constexpr (Stage) {
            if (tape) tape[row + channel] = conv_state[offset + kernel_size - 1U];
        }
    }
}

// Slot form: grid.y = group of a multi-slot batch (Groups: group[g].row0 / rows / conv_state); group g's thread walks its
// rows in order on its own history. Per row the ring_update of the rows form: the same bits as that group's lone window.
template <class Codec, class Load, class Groups, class Epilogue = SiluRound<Codec>>
__global__ void ring_update_slots_kernel(float* qkv, Groups groups, const void* conv_weights, typename Load::Kind kind,
                                         std::uint32_t channels, std::uint32_t kernel_size) {
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const auto& g = groups.group[blockIdx.y];
    for (std::uint32_t r = 0; r < g.rows; ++r)
        ring_update<Codec, Load, Epilogue>(qkv + static_cast<std::uint64_t>(g.row0 + r) * channels, g.conv_state, conv_weights,
                                           kind, kernel_size, channel);
}

// Register form of the rows kernel (Taps = the kernel size at compile time): the same operations on the same values in
// the same order; history and taps live in registers, the inputs of Ahead rows are loaded together, the history is
// written back after the last row. Same bits as ring_update_rows_kernel.
template <class Codec, class Load, unsigned Taps, unsigned Ahead = 8U, bool Stage = false, class Epilogue = SiluRound<Codec>>
__global__ void ring_update_rows_registers_kernel(float* qkv, typename Codec::Slot* conv_state, const void* conv_weights,
                                                  typename Load::Kind kind, std::uint32_t channels, std::uint32_t rows,
                                                  const typename Codec::Slot* base, typename Codec::Slot* tape) {
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    typename Codec::Slot* state = conv_state + static_cast<std::uint64_t>(channel) * Taps;
    typename Codec::Slot ring[Taps];
    float weight[Taps];
#pragma unroll
    for (unsigned i = 0; i < Taps; ++i) {
        if constexpr (Stage) ring[i] = base[static_cast<std::uint64_t>(channel) * Taps + i];
        else ring[i] = state[i];
        weight[i] = Load::load(conv_weights, kind, static_cast<std::uint64_t>(channel) * Taps + i);
    }
    for (std::uint32_t r0 = 0; r0 < rows; r0 += Ahead) {
        float in[Ahead];
#pragma unroll
        for (unsigned j = 0; j < Ahead; ++j)
            if (r0 + j < rows) in[j] = qkv[static_cast<std::uint64_t>(r0 + j) * channels + channel];
#pragma unroll
        for (unsigned j = 0; j < Ahead; ++j) {
            if (r0 + j >= rows) break;
#pragma unroll
            for (unsigned i = 0; i + 1U < Taps; ++i) ring[i] = ring[i + 1U];
            ring[Taps - 1U] = Codec::encode(in[j]);
            if constexpr (Stage) {
                if (tape) tape[static_cast<std::uint64_t>(r0 + j) * channels + channel] = ring[Taps - 1U];
            }
            float sum = 0.0F;
#pragma unroll
            for (unsigned i = 0; i < Taps; ++i) sum += Codec::decode(ring[i]) * weight[i];
            qkv[static_cast<std::uint64_t>(r0 + j) * channels + channel] = Epilogue::apply(sum);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Taps; ++i) state[i] = ring[i];
}

// Companion kernels with optional per-channel bias and optional row_stride (0 defaults to channels), leaving the
// incumbent kernel signatures and function-pointer types above 100% unchanged.
template <class Codec, class Load, class Epilogue = SiluBiasRound<Codec>>
__global__ void ring_update_biased_kernel(
    float* qkv,
    typename Codec::Slot* conv_state,
    const void* conv_weights,
    typename Load::Kind weight_kind_value,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    std::uint32_t* reject,
    const float* bias = nullptr) {
    if (reject != nullptr && *reject != 0) return;
    const auto channel =
        static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    ring_update<Codec, Load, Epilogue>(qkv, conv_state, conv_weights, weight_kind_value, kernel_size, channel, bias);
}

template <class Codec, class Load, bool Stage = false, class Epilogue = SiluBiasRound<Codec>>
__global__ void ring_update_rows_strided_kernel(
    float* qkv, typename Codec::Slot* conv_state, const void* conv_weights,
    typename Load::Kind kind, std::uint32_t channels, std::uint32_t kernel_size,
    std::uint32_t rows, const typename Codec::Slot* base, typename Codec::Slot* tape,
    const float* bias = nullptr, unsigned row_stride = 0U) {
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const auto stride = effective_row_stride(channels, row_stride);
    const auto offset = static_cast<std::uint64_t>(channel) * kernel_size;
    if constexpr (Stage) {
        for (std::uint32_t tap = 0; tap < kernel_size; ++tap)
            conv_state[offset + tap] = base[offset + tap];
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
        const auto row = static_cast<std::uint64_t>(r) * stride;
        ring_update<Codec, Load, Epilogue>(qkv + row, conv_state, conv_weights, kind, kernel_size, channel, bias);
        if constexpr (Stage) {
            if (tape) tape[static_cast<std::uint64_t>(r) * channels + channel] = conv_state[offset + kernel_size - 1U];
        }
    }
}

template <class Codec, class Load, class Groups, class Epilogue = SiluBiasRound<Codec>>
__global__ void ring_update_slots_strided_kernel(
    float* qkv, Groups groups, const void* conv_weights, typename Load::Kind kind,
    std::uint32_t channels, std::uint32_t kernel_size,
    const float* bias = nullptr, unsigned row_stride = 0U) {
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const auto stride = effective_row_stride(channels, row_stride);
    const auto& g = groups.group[blockIdx.y];
    for (std::uint32_t r = 0; r < g.rows; ++r)
        ring_update<Codec, Load, Epilogue>(qkv + static_cast<std::uint64_t>(g.row0 + r) * stride, g.conv_state,
                                           conv_weights, kind, kernel_size, channel, bias);
}

template <class Codec, class Load, unsigned Taps, unsigned Ahead = 8U, bool Stage = false,
          class Epilogue = SiluBiasRound<Codec>>
__global__ void ring_update_rows_registers_strided_kernel(
    float* qkv, typename Codec::Slot* conv_state, const void* conv_weights,
    typename Load::Kind kind, std::uint32_t channels, std::uint32_t rows,
    const typename Codec::Slot* base, typename Codec::Slot* tape,
    const float* bias = nullptr, unsigned row_stride = 0U) {
    const auto channel = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const auto stride = effective_row_stride(channels, row_stride);
    const float ch_bias = bias != nullptr ? bias[channel] : 0.0F;
    typename Codec::Slot* state = conv_state + static_cast<std::uint64_t>(channel) * Taps;
    typename Codec::Slot ring[Taps];
    float weight[Taps];
#pragma unroll
    for (unsigned i = 0; i < Taps; ++i) {
        if constexpr (Stage) ring[i] = base[static_cast<std::uint64_t>(channel) * Taps + i];
        else ring[i] = state[i];
        weight[i] = Load::load(conv_weights, kind, static_cast<std::uint64_t>(channel) * Taps + i);
    }
    for (std::uint32_t r0 = 0; r0 < rows; r0 += Ahead) {
        float in[Ahead];
#pragma unroll
        for (unsigned j = 0; j < Ahead; ++j)
            if (r0 + j < rows) in[j] = qkv[static_cast<std::uint64_t>(r0 + j) * stride + channel];
#pragma unroll
        for (unsigned j = 0; j < Ahead; ++j) {
            if (r0 + j >= rows) break;
#pragma unroll
            for (unsigned i = 0; i + 1U < Taps; ++i) ring[i] = ring[i + 1U];
            ring[Taps - 1U] = Codec::encode(in[j]);
            if constexpr (Stage) {
                if (tape) tape[static_cast<std::uint64_t>(r0 + j) * channels + channel] = ring[Taps - 1U];
            }
            float sum = 0.0F;
#pragma unroll
            for (unsigned i = 0; i < Taps; ++i) sum += Codec::decode(ring[i]) * weight[i];
            qkv[static_cast<std::uint64_t>(r0 + j) * stride + channel] =
                bias != nullptr ? detail::apply_epilogue_scalar<Epilogue>(sum, ch_bias) : Epilogue::apply(sum);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Taps; ++i) state[i] = ring[i];
}
#endif

}  // namespace strix::core::causal_conv
