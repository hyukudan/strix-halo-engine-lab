#pragma once

#include "strix/device/decode_geometry.hpp"
#include "strix/moe/activation_policy.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_EXPERT_ACT_HD __host__ __device__
#else
#define STRIX_EXPERT_ACT_HD
#endif

namespace strix::moe_core::expert_activation {

// The first GEMM emits rows [gate | up] in FP32 accumulation storage.
// The activation writes BF16 operands for the expert's down GEMM.
// Strides are in elements. Input and output allocations must not overlap.
using Form = moe::ExpertActivation;

struct Args {
    const float* gate_up{};
    std::uint16_t* output{};
    std::size_t rows{};
    std::size_t width{};
    std::size_t gate_up_row{};
    std::size_t output_row{};
    const unsigned* failure{};
    Form form = Form::softcapped_swiglu;
    // CUDA: launch the early-release instance (the successor is a PDL tall projection: grouped_plan_tile::tall_pdl_process).
    bool release_dependents = false;
};

inline device::LaunchGeometry launch_geometry(std::size_t width, std::size_t rows) {
    constexpr unsigned threads = 128;
    constexpr std::size_t limit = 65535;
    const auto columns = static_cast<unsigned>(std::min((width - 1) / threads + 1, limit));
    return device::decode_geometry::row_groups(columns, static_cast<unsigned>(std::min(rows, limit)), threads);
}

inline bool fits_form(Form form, float gate_cap, float up_cap) {
    if (form == Form::gelu_tanh || form == Form::relu2) return true;
    return form == Form::softcapped_swiglu &&
           std::isfinite(gate_cap) && gate_cap > 0.0F && std::isfinite(up_cap) && up_cap > 0.0F;
}

// Unary activation encode (e.g. ExpertActivation::relu2): single up operand, no gate_proj half.
template <Form Activation, bool Weighted = false>
STRIX_EXPERT_ACT_HD inline std::uint16_t encode_unary(float up, float gamma = 1.0F) {
    static_assert(moe::is_unary(Activation), "encode_unary requires a unary ExpertActivation");
    using namespace weight::scalar_float;
    const float value = moe::Relu2{}(up);
    if constexpr (Weighted) return bf16_encode(value * gamma);
    return bf16_encode(value);
}

// Fixed storage contract of the microscaled BF16 down path.
template <Form Activation, class Math, bool Weighted = false>
STRIX_EXPERT_ACT_HD inline std::uint16_t encode(float gate, float up, float gate_cap, float up_cap,
                                               float gamma = 1.0F) {
    using namespace weight::scalar_float;
    const auto value = [&] {
        if constexpr (Activation == Form::gelu_tanh)
            return moe::GeluTanh<Math>{}(gate, up);
        else if constexpr (Activation == Form::relu2)
            return moe::Relu2{}(up);
        else
            return moe::SoftcappedSwiglu<Math>{gate_cap, up_cap}(bf16_round(gate), bf16_round(up));
    }();
    if constexpr (Weighted) return bf16_encode(value * gamma);
    return bf16_encode(value);
}

inline bool fits(const Args& args, float gate_cap, float up_cap) {
    if (args.rows == 0) return true;
    constexpr auto max_input = std::numeric_limits<std::size_t>::max() / sizeof(float);
    constexpr auto max_output = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    const std::size_t input_halves = moe::is_unary(args.form) ? 1U : 2U;
    return args.gate_up && args.output && args.width != 0 && args.width <= max_input / input_halves &&
           args.gate_up_row >= input_halves * args.width && args.output_row >= args.width &&
           args.rows <= max_input / args.gate_up_row && args.rows <= max_output / args.output_row &&
           fits_form(args.form, gate_cap, up_cap);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace detail {

struct DeviceMath {
    __host__ __device__ static float exp(float value) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        return ::expf(value);
#else
        return std::exp(value);
#endif
    }
    __host__ __device__ static float tanh(float value) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        return ::tanhf(value);
#else
        return std::tanh(value);
#endif
    }
};

__device__ __forceinline__ float round_linear(float value) {
    return weight::scalar_float::bf16_round(value);
}

__device__ __forceinline__ std::uint16_t activate_bf16(const moe::SoftcappedSwiglu<DeviceMath>& activation,
                                                      float gate, float up) {
    return weight::scalar_float::bf16_encode(activation(round_linear(gate), round_linear(up)));
}

template <Form Activation, bool Release = false>
static __global__ void activate(const Args args, float gate_cap, float up_cap) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Early PDL release (cuda/core/common.cuh pdl_trigger), only in the instance the launcher picks when the successor is a
    // PDL tall expert projection (STRIX_MOE_CUDA_PLAN_TILE=2 / STRIX_MOE_CUDA_NARROW=2): that successor waits for this
    // grid's completion before any read. Bits unchanged.
    if constexpr (Release) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    if (args.failure && *args.failure != 0U) return;
    const auto first = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto step = std::size_t{gridDim.x} * blockDim.x;
    for (std::size_t row = blockIdx.y; row < args.rows; row += gridDim.y) {
        if constexpr (moe::is_unary(Activation)) {
            const auto* up = args.gate_up + row * args.gate_up_row;
            auto* out = args.output + row * args.output_row;
            for (std::size_t col = first; col < args.width; col += step)
                out[col] = encode_unary<Activation>(up[col]);
        } else {
            const auto* gate = args.gate_up + row * args.gate_up_row;
            const auto* up = gate + args.width;
            auto* out = args.output + row * args.output_row;
            for (std::size_t col = first; col < args.width; col += step)
                out[col] = encode<Activation, DeviceMath>(gate[col], up[col], gate_cap, up_cap);
        }
    }
}

}  // namespace detail

// Apply the model's input/output BF16 stores around the FP32 activation in
// one launch. Compile with strict floating-point math for the division order.
#if defined(__HIPCC__)
inline hipError_t launch(const Args& args, float gate_cap, float up_cap, hipStream_t stream) {
    if (args.rows == 0) return hipSuccess;
    if (!fits(args, gate_cap, up_cap)) return hipErrorInvalidValue;
#else
inline cudaError_t launch(const Args& args, float gate_cap, float up_cap, cudaStream_t stream) {
    if (args.rows == 0) return cudaSuccess;
    if (!fits(args, gate_cap, up_cap)) return cudaErrorInvalidValue;
#endif

    const auto geometry = launch_geometry(args.width, args.rows);
    const auto grid = geometry.grid<dim3>();
    const auto block = geometry.block<dim3>();
#if !defined(__HIPCC__)
    if (args.release_dependents) {
        if (args.form == Form::gelu_tanh)
            detail::activate<Form::gelu_tanh, true><<<grid, block, 0, stream>>>(args, gate_cap, up_cap);
        else if (args.form == Form::relu2)
            detail::activate<Form::relu2, true><<<grid, block, 0, stream>>>(args, gate_cap, up_cap);
        else
            detail::activate<Form::softcapped_swiglu, true><<<grid, block, 0, stream>>>(args, gate_cap, up_cap);
        return cudaGetLastError();
    }
#endif
    if (args.form == Form::gelu_tanh)
        detail::activate<Form::gelu_tanh><<<grid, block, 0, stream>>>(args, gate_cap, up_cap);
    else if (args.form == Form::relu2)
        detail::activate<Form::relu2><<<grid, block, 0, stream>>>(args, gate_cap, up_cap);
    else
        detail::activate<Form::softcapped_swiglu><<<grid, block, 0, stream>>>(args, gate_cap, up_cap);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

#endif

}  // namespace strix::moe_core::expert_activation

#undef STRIX_EXPERT_ACT_HD
