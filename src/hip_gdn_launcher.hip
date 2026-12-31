// The HIP runtime comes first: <cstring> (reached through the headers below) binds std::memcpy to the overloads
// visible at that point, and the device helpers need the device overload.
#include <hip/hip_runtime.h>
#include "strix/weight/decoder_format.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/compact_prefill_storage.hpp"
#include "core/gemv_tree.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include <iostream>
#include "core/short_convolution.hpp"
#include "core/short_convolution_ring.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/hip_gdn_decode_fuse.hpp"
#include "strix/hip_gdn_dims.hpp"
#include "strix/gdn_recurrent_layout_diagnostic.hpp"
#include "strix/gdn_recurrent_lds_index.hpp"
#include "strix/gdn_recurrence_rows.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#ifdef STRIX_BUILD_GDN_LM_WAVE8_DIAGNOSTIC
#include "strix/hip_gdn_lm_wave8_diagnostic.hpp"
#endif
#include "strix/hip_gdn_launcher.hpp"
// A wide cohort step hands GDN up to kCohortOperatorMaxSessions sessions: the host segment tables must hold them all.
static_assert(strix::gdn_row_span_cohort_max_segments >= strix::kCohortOperatorMaxSessions,
              "GDN cohort segment capacity below the shared wide cohort session cap");
#include "strix/recurrent_state_policy.hpp"
#include "attn_core/recurrent_state.hpp"
#include "attn_core/recurrent_round.hpp"
#include "ops/recur/gated_delta_prologue.hpp"
#include "ops/recur/gated_delta_projection_tile.hpp"
#include "ops/recur/gated_delta_chunk_plan.hpp"
#include "ops/recur/gated_delta_core_grid.hpp"
#include "ops/recur/gated_delta_rows.hpp"
#include "ops/recur/gated_delta_step.hpp"
#include "ops/recur/gated_delta_input16_rows.hpp"
#include "ops/recur/gated_delta_window.hpp"
#include "ops/recur/gated_delta_window_accum.hpp"
#include "ops/recur/gated_delta_commit_span.hpp"
#include "ops/recur/gated_delta_out_prologue.hpp"
#include "hip_gdn_identity.hpp"
#include "strix/qpersist.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/known_window_rows_binding.hpp"
#include "hip_q8_rows_gemv.hpp"
#include "strix/gdn_cohort_tail.hpp"
#include "strix/gdn_r1_input_rows.hpp"
#include "hip_dense_f16_tiled.hpp"
#include "core/wave_uniform.hpp"
#include "core/f16_dense_tall.hpp"
#include "strix/hip_gdn_islands.hpp"
#include "strix/hip_model_residency.hpp"
#include "strix/hip_setup_quiescence.hpp"
#include "strix/q8_weight_projection_organization.hpp"
#include "strix/q8_weight_projection_manifest.hpp"

#include "strix/dispatch_resources.hpp"
#include "strix/prepared_tensor_views.hpp"
#include "strix/execution_buffers.hpp"
#include "strix/memory_plan.hpp"
#include "strix/hip_launch_context.hpp"
#include "dist/lockstep_capture_hip.hpp"
#include "dist/lockstep_columns_hip.hpp"
#include "strix/graph_operator_control.hpp"

#include <exception>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <bit>
#include <memory>
#include <tuple>
#include <vector>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <string_view>
#include <utility>

namespace strix {
namespace {

// Recurrent matrix element type (FP32 arithmetic always; load widens, store narrows once). f32 is the incumbent path.
namespace rstate = strix::attn_core::rstate;
template <class F> void with_state_type(RecurrentStateType type, F&& f) {
    switch (type) {
    case RecurrentStateType::f16: f(std::integral_constant<RecurrentStateType, RecurrentStateType::f16>{}); break;
    case RecurrentStateType::bf16: f(std::integral_constant<RecurrentStateType, RecurrentStateType::bf16>{}); break;
    default: f(std::integral_constant<RecurrentStateType, RecurrentStateType::f32>{}); break;
    }
}
// 16-bit state types only (the window-accumulate kernels have no f32 instance: f32 never narrows).
template <class F> void with_state16_type(RecurrentStateType type, F&& f) {
    switch (type) {
    case RecurrentStateType::f16: f(std::integral_constant<RecurrentStateType, RecurrentStateType::f16>{}); break;
    case RecurrentStateType::bf16: f(std::integral_constant<RecurrentStateType, RecurrentStateType::bf16>{}); break;
    default: throw std::logic_error("GDN window-accumulate cadence bound an f32 recurrent state");
    }
}
// STRIX_RECURRENT_STATE_ACCUM=window with a 16-bit state: the rows of a window accumulate in FP32 registers and the
// state narrows once per commit (ops/recur/gated_delta_window_accum.hpp). f32 has no narrowing: always the incumbent kernels.
inline bool gdn_state_window_accum(const HipGdnLauncherConfig& config) {
    return config.model.recurrent_state != RecurrentStateType::f32 &&
        config.model.recurrent_state_cadence == RecurrentStateCadence::window;
}
// Refuse a non-f32 state type on a route whose kernels read the matrix as FP32.
inline void refuse_non_f32_state(const HipGdnLauncherConfig& config, const char* route) {
    if (config.model.recurrent_state != RecurrentStateType::f32)
        throw std::invalid_argument(recurrent_state_route_refusal(config.model.recurrent_state, false, route));
}


inline bool gdn_row_span_tiled_enabled() {
    static const bool enabled = strix::envcfg::flag("STRIX_GDN_ROW_SPAN_TILED", false);
    return enabled;
}

constexpr std::uint32_t kProjectionThreads = 256;
constexpr std::uint32_t kRecurrentThreads = 128;
constexpr std::uint32_t kValueTile = 32;
static_assert(kRecurrentThreads == ops::recur::kStepThreads && kValueTile == ops::recur::kStepValueTile);
constexpr std::uint64_t fnv_prime =
    1099511628211ULL;

using hip_ggml::Q8Block;
using hip_ggml::IQ4NLBlock;
using hip_ggml::IQ4XSBlock;

using WeightKind = ::strix::weight::DecoderFormat;

enum class ProjectionMode { legacy256, virtual_stream, prefetch8, prefetch8_wave8 };

using SmallWeightKind = ::strix::weight::DecoderFormat;

struct TensorPair {
    const ManifestTensor* manifest = nullptr;
    const RuntimeTensorBinding* runtime = nullptr;
};

struct GdnTensors {
    TensorPair qkv;
    TensorPair z;
    TensorPair beta;
    TensorPair alpha;
    TensorPair conv;
    TensorPair dt;
    TensorPair a;
    TensorPair norm;
    TensorPair out;
};

struct Workspace {
    float* qkv = nullptr;
    float* z = nullptr;
    float* beta = nullptr;
    float* gate = nullptr;
    float* core = nullptr;
    std::uint64_t elements = 0;
};

__global__ void validate_gdn_graph_position(const std::uint64_t* position,
    std::uint64_t context_tokens, std::uint32_t* status) {
    if (*position >= context_tokens) atomicOr(status, 2U);
}
__global__ void validate_gdn_graph_input(const std::uint16_t* input, std::uint32_t hidden,
    std::uint32_t* status, std::uint32_t failure) {
    if (atomicAdd(status, 0U) != 0) return;
    for (std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
         index < hidden; index += gridDim.x * blockDim.x) {
        const auto bits = static_cast<std::uint32_t>(input[index]) << 16U;
        if ((bits & 0x7f800000U) == 0x7f800000U) atomicOr(status, failure);
    }
}
__global__ void validate_gdn_graph_values(const float* values, std::uint64_t count, std::uint32_t* status) {
    if (atomicAdd(status, 0U) != 0) return;
    for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += gridDim.x * blockDim.x) {
        if (!isfinite(values[i])) atomicOr(status, 8U);
    }
}

bool verify_graph_invariants() {
    static const bool on = strix::envcfg::flag("STRIX_VERIFY_GRAPH_INVARIANTS", false);
    return on;
}

void hash_u64(
    std::uint64_t& hash,
    std::uint64_t value) noexcept {
    for (unsigned shift = 0;
         shift < 64;
         shift += 8) {
        hash ^= (value >> shift) & 0xffULL;
        hash *= fnv_prime;
    }
}

void check_hip(
    hipError_t error,
    const char* operation) {
    if (error != hipSuccess) {
        throw std::runtime_error(
            std::string(operation) +
            ": " +
            hipGetErrorString(error));
    }
}

std::uint32_t checked_u32(
    std::uint64_t value,
    const char* name) {
    if (value == 0 ||
        value >
            std::numeric_limits<
                std::uint32_t>::max()) {
        throw std::invalid_argument(
            std::string(name) +
            " does not fit uint32");
    }
    return static_cast<std::uint32_t>(
        value);
}

void validate_config(
    const HipGdnLauncherConfig& config) {
    if (config.dense_trellis_projections && (!config.dense_a8_projections || config.enable_device_graph_inputs))
        throw std::invalid_argument("dense trellis GDN requires its eager dense-A8 parent recipe");
#if !defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    if (config.dense_trellis_projections) throw std::invalid_argument("dense trellis runtime is disabled in this build");
#endif
    if (const auto error =
            config.model.validate();
        !error.empty()) {
        throw std::invalid_argument(
            error);
    }
    if (config.recurrent_layout != HipGdnRecurrentLayout::baseline &&
        config.recurrent_layout != HipGdnRecurrentLayout::stride32 &&
        config.recurrent_layout != HipGdnRecurrentLayout::stride33 &&
        config.recurrent_layout != HipGdnRecurrentLayout::transposed)
        throw std::invalid_argument("GDN recurrent LDS layout is invalid");
    if (config.recurrent_layout != HipGdnRecurrentLayout::baseline && config.enable_device_graph_inputs)
        throw std::invalid_argument("GDN recurrent LDS layouts support eager execution only");
    validate_gdn_recurrent_storage(config.recurrent_storage);
    if (config.recurrent_storage != GdnRecurrentStorage::key_value && config.enable_device_graph_inputs)
        throw std::invalid_argument("GDN recurrent storage supports eager execution only");
    // 16-bit state: only the baseline key-value organization is typed (value-key storage and the LDS layout
    // kernels read the matrix as FP32 and are refused rather than run on 16-bit data).
    if (config.recurrent_storage != GdnRecurrentStorage::key_value)
        refuse_non_f32_state(config, "gdn value-key recurrent storage");
    if (config.recurrent_layout != HipGdnRecurrentLayout::baseline)
        refuse_non_f32_state(config, "gdn recurrent LDS layout");
    if (config.prefetch_q8_input_projections && !config.virtual_q8_input_projections)
        throw std::invalid_argument("HIP GDN prefetch Q8 input requires virtual Q8 input");
    if (config.wave8_q8_input_projections) {
        q8_weight_projection_organization::validate_modes(config.virtual_q8_input_projections,
            config.prefetch_q8_input_projections, true,
            config.activation == HipActivationStorage::bf16, config.model.hidden_size,
            config.model.gdn_value_heads * config.model.gdn_value_head_dim);
        if (config.enable_device_graph_inputs)
            throw std::invalid_argument("wave8 GDN input supports eager execution only");
    }
    if (config.wave8_q8_output_projection) {
        if (!config.virtual_q8_output_projection)
            throw std::invalid_argument("wave8 GDN output requires virtual Q8 output");
        if (config.enable_device_graph_inputs)
            throw std::invalid_argument("wave8 GDN output supports eager execution only");
        if (config.model.gdn_value_heads > 10240U / config.model.gdn_value_head_dim)
            throw std::invalid_argument("wave8 GDN output width outside admitted bounds");
        q8_weight_projection_organization::validate_geometry(
            config.model.gdn_value_heads * config.model.gdn_value_head_dim, config.model.hidden_size);
    }
    if (config.activation !=
        HipActivationStorage::bf16) {
        throw std::invalid_argument(
            "HIP GDN v1 targets canonical BF16 activations only");
    }
    if (!config.model.gdn_qk_l2norm ||
        !config.model.gdn_conv_silu ||
        !config.model.gdn_output_gate_sigmoid) {
        throw std::invalid_argument(
            "HIP GDN v1 requires pinned Qwen4Exp GDN semantics");
    }
    if (config.model.gdn_key_head_dim !=
            kRecurrentThreads ||
        config.model.gdn_value_head_dim !=
            kRecurrentThreads ||
        config.model.gdn_key_head_dim !=
            config.model.gdn_value_head_dim ||
        config.model.gdn_value_heads %
                config.model.gdn_key_heads !=
            0 ||
        config.model.gdn_value_head_dim %
                kValueTile !=
            0) {
        throw std::invalid_argument(
            "HIP GDN v1 requires 128-wide equal/tileable key and value heads");
    }
}

WeightKind weight_kind(
    std::uint32_t ggml_type) {
    switch (ggml_type) {
    case 0: return WeightKind::f32;
    case 1: return WeightKind::f16;
    case 8: return WeightKind::q8_0;
    case 20: return WeightKind::iq4_nl;
    case 23: return WeightKind::iq4_xs;
#define STRIX_GGML_KIND_MAP(kind, type) case type: return WeightKind::kind;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_MAP) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_MAP)
#undef STRIX_GGML_KIND_MAP
    case 30: return WeightKind::bf16;
    default:
        throw std::invalid_argument(
            "HIP GDN projection supports F32, F16, BF16, Q8_0, IQ4_NL and IQ4_XS");
    }
}

SmallWeightKind small_weight_kind(
    std::uint32_t ggml_type) {
    switch (ggml_type) {
    case 0: return SmallWeightKind::f32;
    case 1: return SmallWeightKind::f16;
    case 30: return SmallWeightKind::bf16;
    default:
        throw std::invalid_argument(
            "HIP GDN small tensors support F32, F16 and BF16");
    }
}

using numeric::bf16_bits::bf16_to_float;
using numeric::bf16_bits::float_to_bf16;
using numeric::bf16_bits::round_bf16;

template <WeightKind Kind>
__device__ float load_weight(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature);

template <>
__device__ float load_weight<WeightKind::f32>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return static_cast<const float*>(
        weights)[
        row *
            row_width +
        feature];
}

template <>
__device__ float load_weight<WeightKind::f16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return __half2float(
        static_cast<const __half*>(
            weights)[
            row *
                row_width +
            feature]);
}

template <>
__device__ float load_weight<WeightKind::bf16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return bf16_to_float(
        static_cast<
            const std::uint16_t*>(
                weights)[
            row *
                row_width +
            feature]);
}

template <>
__device__ float load_weight<WeightKind::q8_0>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return hip_ggml::q8_0_value(weights, row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::iq4_nl>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return hip_ggml::iq4_nl_value(weights, row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::iq4_xs>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    return hip_ggml::iq4_xs_value(weights, row_width, row, feature);
}

__device__ float load_small(
    const void* values,
    SmallWeightKind kind,
    std::uint64_t index) {
    switch (kind) {
    case SmallWeightKind::f32:
        return static_cast<
            const float*>(values)[index];
    case SmallWeightKind::f16:
        return __half2float(
            static_cast<
                const __half*>(
                    values)[index]);
    case SmallWeightKind::bf16:
        return bf16_to_float(
            static_cast<
                const std::uint16_t*>(
                    values)[index]);
        default: break;
    }
    return 0.0F;
}

#define STRIX_GGML_KIND_LOAD(kind, type)                                                          \
    template <>                                                                                   \
    __device__ float load_weight<WeightKind::kind>(                                               \
        const void* weights, std::uint32_t row_width, std::uint64_t row, std::uint32_t feature) { \
        return hip_ggml::element<type>(weights, row_width, row, feature);                        \
    }
STRIX_GGML_KINDS_K(STRIX_GGML_KIND_LOAD) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_LOAD)
#undef STRIX_GGML_KIND_LOAD

std::uint32_t ggml_type_of(WeightKind kind) {
    switch (kind) {
#define STRIX_GGML_KIND_TYPE(k, type) case WeightKind::k: return type;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_TYPE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_TYPE)
#undef STRIX_GGML_KIND_TYPE
    default: return 0;
    }
}

std::uint64_t required_weight_bytes(
    WeightKind kind,
    std::uint32_t input_width,
    std::uint64_t output_rows) {
    switch (kind) {
    case WeightKind::f32:
        return
            static_cast<std::uint64_t>(
                input_width) *
            output_rows * 4ULL;
    case WeightKind::f16:
    case WeightKind::bf16:
        return
            static_cast<std::uint64_t>(
                input_width) *
            output_rows * 2ULL;
    case WeightKind::q8_0:
    case WeightKind::iq4_nl:
        if (input_width % 32U != 0) {
            throw std::invalid_argument(
                "Q8_0/IQ4_NL GDN projection width must divide 32");
        }
        return
            static_cast<std::uint64_t>(
                input_width / 32U) *
            output_rows *
            (kind == WeightKind::q8_0
                 ? sizeof(Q8Block)
                 : sizeof(IQ4NLBlock));
    case WeightKind::iq4_xs:
        if (input_width % 256U != 0) {
            throw std::invalid_argument(
                "IQ4_XS GDN projection width must divide 256");
        }
        return
            static_cast<std::uint64_t>(
                input_width / 256U) *
            output_rows *
            sizeof(IQ4XSBlock);
    default: {
        const auto g = hip_ggml::geometry(ggml_type_of(kind));
        if (g.elements == 0 || input_width % g.elements != 0) {
            throw std::invalid_argument("weight width is not a multiple of its GGUF block");
        }
        return static_cast<std::uint64_t>(input_width / g.elements) * output_rows * g.bytes;
    }
    }
    throw std::logic_error(
        "unreachable GDN weight kind");
}

std::uint64_t small_weight_bytes(
    SmallWeightKind kind,
    std::uint64_t elements) {
    switch (kind) {
    case SmallWeightKind::f32:
        return elements * 4ULL;
    case SmallWeightKind::f16:
    case SmallWeightKind::bf16:
        return elements * 2ULL;
        default: break;
    }
    throw std::logic_error(
        "unreachable GDN small weight kind");
}


template <WeightKind Kind>
struct ProjectBf16ToFp32 {
    using Input = std::uint16_t;
    using Output = float;
    static constexpr std::uint32_t threads = kProjectionThreads;
    static __device__ __forceinline__ float activation(const Input* input, std::uint32_t feature) { return bf16_to_float(input[feature]); }
    static __device__ __forceinline__ float weight(const void* weights, std::uint32_t width, std::uint32_t row, std::uint32_t feature) {
        return load_weight<Kind>(weights, width, row, feature);
    }
    static __device__ __forceinline__ Output finish(float sum) { return round_bf16(sum); }
};

template <class Binding>
struct GdnPlanes4Projection : Binding {
    static __device__ __forceinline__ float weight(const void* weights, std::uint32_t width,
        std::uint32_t outputs, std::uint32_t row, std::uint32_t feature) {
        const auto block = ::strix::weight::hip::q8_planes4_block(weights, width, outputs, row, feature / 32U);
        return __half2float(__ushort_as_half(block.scale)) * static_cast<float>(block.codes[feature % 32U]);
    }
};

// Eight ascending virtual leaves per physical lane preserve the original
// 256-leaf tree, including its operand order and BF16-in-FP32 epilogue.
__global__ __launch_bounds__(32)
void project_virtual_q8_bf16_to_fp32_kernel(
    const std::uint16_t* input, const void* weights,
    std::uint32_t input_width, std::uint32_t output_width, float* output) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= output_width) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    float partial[8]{};
    for (std::uint64_t chunk = 0; chunk < input_width; chunk += 256U) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local) {
            const auto feature = chunk + 8U * lane + local;
            if (feature < input_width)
                partial[local] += bf16_to_float(input[feature]) *
                    load_weight<WeightKind::q8_0>(weights, input_width, row,
                        static_cast<std::uint32_t>(feature));
        }
    }
#pragma unroll
    for (unsigned distance = 16; distance > 0; distance /= 2) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local) {
            const auto partner = strix::hip_wave32_dpp::down_tree32(partial[local], distance);
            if (lane < distance) partial[local] += partner;
        }
    }
    if (lane == 0) {
        partial[0] += partial[4]; partial[1] += partial[5];
        partial[2] += partial[6]; partial[3] += partial[7];
        partial[0] += partial[2]; partial[1] += partial[3];
        partial[0] += partial[1];
        output[row] = round_bf16(partial[0]);
    }
}

// Distinct opt-in load organization; existing virtual and legacy kernels
// remain unchanged. Actual ISA, not these arrays, qualifies load batching.
__global__ __launch_bounds__(32)
void project_prefetch8_q8_bf16_to_fp32_kernel(
    const std::uint16_t* input, const void* weights,
    std::uint32_t input_width, std::uint32_t output_width, float* output) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x);
    if (row >= output_width) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    float partial[8]{};
    const auto* blocks = static_cast<const Q8Block*>(weights) +
        static_cast<std::uint64_t>(row) * (input_width / 32U);
    for (std::uint64_t chunk = 0; chunk < input_width; chunk += 256U) {
        const auto base = chunk + 8U * lane;
        // The prelaunch Q8 width%32 gate proves all eight leaves are valid
        // together and remain inside one block. No tail load is speculative.
        if (base < input_width) {
            const auto feature = static_cast<std::uint32_t>(base);
            const auto& block = blocks[feature / 32U];
            std::uint16_t bits[8];
            std::int8_t codes[8];
#pragma unroll
            for (unsigned local = 0; local < 8; ++local) {
                bits[local] = input[feature + local];
                codes[local] = block.values[feature % 32U + local];
            }
            const float scale = __half2float(block.scale);
#pragma unroll
            for (unsigned local = 0; local < 8; ++local)
                partial[local] += bf16_to_float(bits[local]) *
                    (scale * static_cast<float>(codes[local]));
        }
    }
#pragma unroll
    for (unsigned distance = 16; distance > 0; distance /= 2) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local) {
            const auto partner = strix::hip_wave32_dpp::down_tree32(partial[local], distance);
            if (lane < distance) partial[local] += partner;
        }
    }
    if (lane == 0) {
        partial[0] += partial[4]; partial[1] += partial[5];
        partial[2] += partial[6]; partial[3] += partial[7];
        partial[0] += partial[2]; partial[1] += partial[3];
        partial[0] += partial[1];
        output[row] = round_bf16(partial[0]);
    }
}
// Explicit geometry overlay of the incumbent prefetch8 body above.
__global__ __launch_bounds__(256)
void project_prefetch8_wave8_q8_bf16_to_fp32_kernel(
    const std::uint16_t* input, const void* weights,
    std::uint32_t input_width, std::uint32_t output_width, float* output) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (row >= output_width) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    float partial[8]{};
    const auto* blocks = static_cast<const Q8Block*>(weights) +
        static_cast<std::uint64_t>(row) * (input_width / 32U);
    for (std::uint64_t chunk = 0; chunk < input_width; chunk += 256U) {
        const auto base = chunk + 8U * lane;
        // The prelaunch Q8 width%32 gate proves all eight leaves are valid
        // together and remain inside one block. No tail load is speculative.
        if (base < input_width) {
            const auto feature = static_cast<std::uint32_t>(base);
            const auto& block = blocks[feature / 32U];
            std::uint16_t bits[8];
            std::int8_t codes[8];
#pragma unroll
            for (unsigned local = 0; local < 8; ++local) {
                bits[local] = input[feature + local];
                codes[local] = block.values[feature % 32U + local];
            }
            const float scale = __half2float(block.scale);
#pragma unroll
            for (unsigned local = 0; local < 8; ++local)
                partial[local] += bf16_to_float(bits[local]) *
                    (scale * static_cast<float>(codes[local]));
        }
    }
#pragma unroll
    for (unsigned distance = 16; distance > 0; distance /= 2) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local) {
            const auto partner = strix::hip_wave32_dpp::down_tree32(partial[local], distance);
            if (lane < distance) partial[local] += partner;
        }
    }
    if (lane == 0) {
        partial[0] += partial[4]; partial[1] += partial[5];
        partial[2] += partial[6]; partial[3] += partial[7];
        partial[0] += partial[2]; partial[1] += partial[3];
        partial[0] += partial[1];
        output[row] = round_bf16(partial[0]);
    }
}


template <WeightKind Kind>
struct ProjectFp32ToBf16 {
    using Input = float;
    using Output = std::uint16_t;
    static constexpr std::uint32_t threads = kProjectionThreads;
    static __device__ __forceinline__ float activation(const Input* input, std::uint32_t feature) { return input[feature]; }
    static __device__ __forceinline__ float weight(const void* weights, std::uint32_t width, std::uint32_t row, std::uint32_t feature) {
        return load_weight<Kind>(weights, width, row, feature);
    }
    static __device__ __forceinline__ Output finish(float sum) { return float_to_bf16(sum); }
};

// One wave simulates the same256 original leaves: virtual t=8*lane+j.
// Ascending per-leaf FMA chains and the128..1 tree are unchanged.
__global__ __launch_bounds__(32)
void project_virtual_q8_fp32_to_bf16_kernel(
    const float* input, const void* weights, std::uint32_t input_width,
    std::uint32_t output_width, std::uint16_t* output) {
    const auto row=static_cast<std::uint32_t>(blockIdx.x);
    if(row>=output_width) return;
    const auto lane=static_cast<std::uint32_t>(threadIdx.x);
    float partial[8]{};
    for(std::uint64_t chunk=0;chunk<input_width;chunk+=256U) {
#pragma unroll
        for(unsigned local=0;local<8;++local) {
            const auto feature=chunk+8U*lane+local;
            if(feature<input_width)
                partial[local]+=input[feature]*load_weight<WeightKind::q8_0>(
                    weights,input_width,row,static_cast<std::uint32_t>(feature));
        }
    }
#pragma unroll
    for(unsigned distance=16;distance>0;distance/=2) {
#pragma unroll
        for(unsigned local=0;local<8;++local) {
            const auto partner=strix::hip_wave32_dpp::down_tree32(partial[local], distance);
            if(lane<distance) partial[local]+=partner;
        }
    }
    if(lane==0) {
        partial[0]+=partial[4];partial[1]+=partial[5];
        partial[2]+=partial[6];partial[3]+=partial[7];
        partial[0]+=partial[2];partial[1]+=partial[3];partial[0]+=partial[1];
        output[row]=float_to_bf16(partial[0]);
    }
}

// Actual incumbent virtual-output ISA uses lower/self as src0 at every tree
// site. Keep this new-only helper distinct from the input projection trees.
__device__ __forceinline__ float gdn_output_virtual_tree_add(float lower, float upper) {
    float result;
    asm volatile("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(lower), "v"(upper));
    return result;
}

// One complete wave owns one output. Eight ascending virtual leaves reproduce
// the incumbent256-leaf DAG and BF16 epilogue; waves share no mutable storage.
__global__ __launch_bounds__(256)
void project_prefetch8_wave8_q8_fp32_to_bf16_kernel(
    const float* input, const void* weights, std::uint32_t input_width,
    std::uint32_t output_width, std::uint16_t* output) {
    const auto row = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (row >= output_width) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    float partial[8]{};
    const auto* blocks = static_cast<const Q8Block*>(weights) +
        static_cast<std::uint64_t>(row) * (input_width / 32U);
    for (std::uint64_t chunk = 0; chunk < input_width; chunk += 256U) {
        const auto base = chunk + 8U * lane;
        if (base < input_width) {
            const auto feature = static_cast<std::uint32_t>(base);
            const auto& block = blocks[feature / 32U];
            float values[8];
            std::int8_t codes[8];
#pragma unroll
            for (unsigned local = 0; local < 8; ++local) {
                values[local] = input[feature + local];
                codes[local] = block.values[feature % 32U + local];
            }
            const float scale = __half2float(block.scale);
#pragma unroll
            for (unsigned local = 0; local < 8; ++local)
                partial[local] += values[local] * (scale * static_cast<float>(codes[local]));
        }
    }
    // The shuffled value is read before this stage overwrites dead upper lanes.
    // Lane0's lineage therefore preserves the original128..8 stages exactly.
#pragma unroll
    for (unsigned distance = 16; distance > 0; distance /= 2) {
#pragma unroll
        for (unsigned local = 0; local < 8; ++local)
            partial[local] = gdn_output_virtual_tree_add(partial[local], __shfl_down(partial[local], distance, 32));
    }
    if (lane == 0) {
        partial[0] = gdn_output_virtual_tree_add(partial[0], partial[4]);
        partial[1] = gdn_output_virtual_tree_add(partial[1], partial[5]);
        partial[2] = gdn_output_virtual_tree_add(partial[2], partial[6]);
        partial[3] = gdn_output_virtual_tree_add(partial[3], partial[7]);
        partial[0] = gdn_output_virtual_tree_add(partial[0], partial[2]);
        partial[1] = gdn_output_virtual_tree_add(partial[1], partial[3]);
        partial[0] = gdn_output_virtual_tree_add(partial[0], partial[1]);
        output[row] = float_to_bf16(partial[0]);
    }
}


#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
// R2 reference kernels, kept for the R2 projection diagnostic.
// New-only rows2 arithmetic. The selected wave8 input ISA binds coefficient
// to src0 and BF16 activation to src1; its FP32 output counterpart reverses
// those two operands. Both selected trees bind lower/self to src0.
__device__ __forceinline__ float gdn_known_window_q8_coefficient(
    unsigned scale_bits, float code) {
    float result;
    STRIX_HIP_RDNA3_ASM(asm volatile("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel_hi:[1,0,0]"
                 : "=v"(result) : "v"(scale_bits), "v"(code)));
    return result;
}
__device__ __forceinline__ float gdn_known_window_tree_add(float lower, float upper) {
    float result;
    asm volatile("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(lower), "v"(upper));
    return result;
}
template <bool Bf16Input>
__device__ __forceinline__ void gdn_known_window_q8_rows2_dot(
    const void* input0, const void* input1, const void* weights,
    std::uint32_t width, std::uint32_t out, float (&result)[2]) {
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    float partial[2][8]{};
    const auto* blocks = static_cast<const Q8Block*>(weights) +
        static_cast<std::uint64_t>(out) * (width / 32U);
    for (std::uint64_t chunk = 0; chunk < width; chunk += 256U) {
        const auto base = chunk + 8U * lane;
        if (base < width) {
            const auto& block = blocks[base / 32U];
            std::int8_t codes[8];
#pragma unroll
            for (unsigned local = 0; local < 8U; ++local)
                codes[local] = block.values[base % 32U + local];
            const auto scale_bits = static_cast<unsigned>(__half_as_ushort(block.scale));
            float values[2][8];
#pragma unroll
            for (unsigned local = 0; local < 8U; ++local) {
                if constexpr (Bf16Input) {
                    values[0][local] = bf16_to_float(static_cast<const std::uint16_t*>(input0)[base + local]);
                    values[1][local] = bf16_to_float(static_cast<const std::uint16_t*>(input1)[base + local]);
                } else {
                    values[0][local] = static_cast<const float*>(input0)[base + local];
                    values[1][local] = static_cast<const float*>(input1)[base + local];
                }
            }
#pragma unroll
            for (unsigned local = 0; local < 8U; ++local) {
                // One decoded coefficient is reused by two independent leaf chains.
                const float coefficient = gdn_known_window_q8_coefficient(scale_bits,
                    static_cast<float>(codes[local]));
                if constexpr (Bf16Input) {
                    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(partial[0][local])
                                 : "v"(coefficient), "v"(values[0][local]));
                    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(partial[1][local])
                                 : "v"(coefficient), "v"(values[1][local]));
                } else {
                    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(partial[0][local])
                                 : "v"(values[0][local]), "v"(coefficient));
                    asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(partial[1][local])
                                 : "v"(values[1][local]), "v"(coefficient));
                }
            }
        }
    }
#pragma unroll
    for (unsigned distance = 16U; distance; distance /= 2U) {
#pragma unroll
        for (unsigned row = 0; row < 2U; ++row) {
#pragma unroll
            for (unsigned local = 0; local < 8U; ++local) {
                const float partner = __shfl_down(partial[row][local], distance, 32);
                if constexpr (Bf16Input) {
                    if (lane < distance)
                        partial[row][local] = gdn_known_window_tree_add(partial[row][local], partner);
                } else partial[row][local] = gdn_known_window_tree_add(partial[row][local], partner);
            }
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned row = 0; row < 2U; ++row) {
            auto* values = partial[row];
            values[0] = gdn_known_window_tree_add(values[0], values[4]);
            values[1] = gdn_known_window_tree_add(values[1], values[5]);
            values[2] = gdn_known_window_tree_add(values[2], values[6]);
            values[3] = gdn_known_window_tree_add(values[3], values[7]);
            values[0] = gdn_known_window_tree_add(values[0], values[2]);
            values[1] = gdn_known_window_tree_add(values[1], values[3]);
            result[row] = gdn_known_window_tree_add(values[0], values[1]);
        }
    }
}
__global__ __launch_bounds__(256)
void project_wave8_q8_bf16_to_fp32_rows2_kernel(
    const std::uint16_t* input0, const std::uint16_t* input1, const void* weights,
    std::uint32_t width, std::uint32_t outputs, float* output0, float* output1) {
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (out >= outputs) return; // complete-wave guard, no block barriers
    float result[2]{};
    gdn_known_window_q8_rows2_dot<true>(input0, input1, weights, width, out, result);
    if ((threadIdx.x % 32U) == 0U) {
        output0[out] = round_bf16(result[0]); output1[out] = round_bf16(result[1]);
    }
}
__global__ __launch_bounds__(256)
void project_wave8_q8_fp32_to_bf16_rows2_kernel(
    const float* input0, const float* input1, const void* weights,
    std::uint32_t width, std::uint32_t outputs, std::uint16_t* output0, std::uint16_t* output1) {
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (out >= outputs) return;
    float result[2]{};
    gdn_known_window_q8_rows2_dot<false>(input0, input1, weights, width, out, result);
    if ((threadIdx.x % 32U) == 0U) {
        output0[out] = float_to_bf16(result[0]); output1[out] = float_to_bf16(result[1]);
    }
}
#endif

// Per-row activation/output pointers of the window kernels.
template <unsigned Rows> struct GdnWidePointers {
    const void* input[Rows];
    void* output[Rows];
};
// T-row sites (q8_rows engine) of the R1 wave8 projections above: same
// coefficient, FMA and tree operand bindings as the R2 kernels, per row.
__device__ __forceinline__ float gdn_rows_coefficient(unsigned scale, std::int8_t code) {
    float result;
    STRIX_HIP_RDNA3_ASM(asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel_hi:[1,0,0]" : "=v"(result) : "v"(scale), "v"(static_cast<float>(code))));
    return result;
}
__device__ __forceinline__ float gdn_rows_tree_add(float lower, float upper) {
    float result;
    asm("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(lower), "v"(upper));
    return result;
}
// Trellis has an FP32-only output binding.
// A partial specialization keeps the trait a template member (an explicit specialization is a
// non-template class whose requires-only use trips -Wunused-const-variable under -Werror).
template <class Output, bool = std::is_same_v<Output, float>> struct GdnInputTrellis {};
template <class Output> struct GdnInputTrellis<Output, true> { static constexpr bool dense_trellis_inputs = true; };

// qkv, z (and Q8 beta/alpha) segments from BF16 rows to BF16-rounded workspaces.
template <unsigned Rows, class Output = float> struct GdnInputRowsSite : GdnInputTrellis<Output> {
    static constexpr unsigned turbo_group = strix::onfly_i4::gdn_in;  // TURBO+ onfly INT4 g64 decode (q8_rows/iu4)
    // All-Q8 windows add the uncopied beta / alpha segments: qkv and z still take their INT4 copies (q8_rows/iu4 split).
    static constexpr bool iu4_partial_segments = true;
    using Input = std::uint16_t;
    static constexpr unsigned rows = Rows;
    static constexpr bool fused_fma = true;  // Site::fma compiles to v_fmac_f32 (wide VOPD rows)
    static constexpr bool tree_upper_src0 = false;  // add(lower, upper) reads lower as src0 (lane VOPD tree)
    const void* input[Rows];
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    Output* output[4][Rows];
    __device__ static float coefficient(unsigned scale, std::int8_t code) { return gdn_rows_coefficient(scale, code); }
    // Fused single-rounding FMA, the v_fmac_f32 of the R1 kernel; as a builtin the compiler may dual-issue it (VOPD).
    __device__ static void fma(float& acc, float c, float x) { acc = __builtin_fmaf(c, x, acc); }
    __device__ static float add(float lower, float upper) { return gdn_rows_tree_add(lower, upper); }
    __device__ void store(std::uint32_t out, unsigned r, float value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        gdn_prefill::store_activation(output[m][r][row], value);
    }
};
// The GDN qkv+z input projection (widest) is slower on the tile at every row count: never selected.
static_assert(q8_rows::a8_row_tile_mask<GdnInputRowsSite<4U>>() == 0U);
// All-Q8 beta / alpha gate rows of a uniformly strided prefill call, Rows per group, group blockIdx.y
// (q8_rows::launch_grouped_rows): one launch instead of one GdnInputRowsSite<Rows> launch per group. The arithmetic
// is GdnInputRowsSite's (same coefficient, FMA and tree operand bindings); row r of group y is the call's row
// y * Rows + r, the row the per-group launch of tiles [8 y, 8 y + 8) stores at its r.
template <unsigned Rows> struct GdnGateGroupedRowsSite {
    using Arith = GdnInputRowsSite<Rows>;
    static constexpr bool grouped_rows = true;
    using Input = std::uint16_t;
    static constexpr unsigned rows = Rows;
    static constexpr bool fused_fma = Arith::fused_fma;
    static constexpr bool tree_upper_src0 = Arith::tree_upper_src0;
    const unsigned char* input0;
    std::uint64_t input_stride;  // bytes
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    float* output0[2];
    std::uint64_t output_stride;  // floats
    __device__ static float coefficient(unsigned scale, std::int8_t code) { return Arith::coefficient(scale, code); }
    __device__ static void fma(float& acc, float c, float x) { Arith::fma(acc, c, x); }
    __device__ static float add(float lower, float upper) { return Arith::add(lower, upper); }
    __device__ std::uint64_t call_row(unsigned r) const { return ::strix::core::q8_grouped_rows::call_row(blockIdx.y, Rows, r); }
    __device__ const Input* row_input(unsigned r) const {
        return reinterpret_cast<const Input*>(input0 + call_row(r) * input_stride);
    }
    __device__ void store(std::uint32_t out, unsigned r, float value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        gdn_prefill::store_activation(output0[m][call_row(r) * output_stride + row], value);
    }
};
static_assert(q8_rows::grouped_vopd_site<GdnGateGroupedRowsSite<64U>>() && !q8_rows::grouped_vopd_site<GdnInputRowsSite<64U>>());
template <unsigned Rows> struct GdnOutputRowsSite {
    static constexpr unsigned turbo_group = strix::onfly_i4::gdn_out;  // TURBO+ onfly INT4 g64 decode (q8_rows/iu4)
    using Input = float;
    static constexpr unsigned rows = Rows;
    // Dense A8 2..15-row WMMA tile: bit r = the tile beats dot4 at r rows (gfx1151 warm fixture, MRQR16; bitwise).
    static constexpr unsigned a8_row_tile_rows = 0x130U;  // rows 4, 5, 8: fixture 43/46/43 -> 36-37 us
    static constexpr bool fused_fma = true;  // Site::fma compiles to v_fmac_f32 (wide VOPD rows)
    static constexpr bool tree_upper_src0 = false;  // add(lower, upper) reads lower as src0 (lane VOPD tree)
    const void* input[Rows];
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    std::uint16_t* output[Rows];
    __device__ static float coefficient(unsigned scale, std::int8_t code) { return gdn_rows_coefficient(scale, code); }
    __device__ static void fma(float& acc, float c, float x) { acc = __builtin_fmaf(x, c, acc); }
    __device__ static float add(float lower, float upper) { return gdn_rows_tree_add(lower, upper); }
    __device__ void store(std::uint32_t out, unsigned r, float value) const { output[r][out] = float_to_bf16(value); }
};
// STRIX_INTPREFILL_DENSE_ROWS (512 | 1024, fast prefill FP16 only): the input projection (qkv + z) of that many uniformly
// strided rows in one launch (row r at row 0's views + r * stride), so each weight byte streams once per that many rows
// instead of once per 256. Same kernels, operands and per-output arithmetic as the 256-row sites.
template <unsigned Rows, class Output> struct GdnInputStridedRowsSite {
    using Input = std::uint16_t;
    static constexpr unsigned rows = Rows;
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    unsigned char* output0[2];
    std::uint64_t output_stride;
    __device__ const Input* row_input(unsigned r) const { return reinterpret_cast<const Input*>(input0 + r * input_stride); }
    __device__ void store(std::uint32_t out, unsigned r, float value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        gdn_prefill::store_activation(reinterpret_cast<Output*>(output0[m] + r * output_stride)[row], value);
    }
};
// STRIX_QPF2K_DENSE=1 (q8_rows::tiled): the input / output projections of all uniformly strided rows of a call in one
// launch; the same store arithmetic as GdnInputStridedRowsSite / GdnOutputRowsSite.
template <class Output> struct GdnInputTiledSite {
    using Input = std::uint16_t;
    static constexpr unsigned qpf2k_pre_form = 4U;  // FP16-scratch A (STRIX_QPF2K_DENSE_INLINE=0 only): form 4 (t8: -2.2 .. -4.1 %)
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    unsigned char* output0[2];
    std::uint64_t output_stride;
    __device__ void store(std::uint32_t out, std::uint32_t r, float value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        gdn_prefill::store_activation(reinterpret_cast<Output*>(output0[m] + r * output_stride)[row], value);
    }
    static constexpr unsigned dense_vector_store = 1U;  // STRIX_QPF2K_DENSE_VEC_SITES bit 1 (default on)
    bool vector_store_supported() const {
        constexpr auto align = 4U * sizeof(Output);
        if (output_stride % align || outputs % 4U) return false;
        for (unsigned m = 0; m < segments.count; ++m)
            if (reinterpret_cast<std::uintptr_t>(output0[m]) % align || segments.first[m] % 4U) return false;
        return true;
    }
    __device__ void store4(std::uint32_t out, std::uint32_t r, q8_rows::tiled::f4 value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        auto* dst = reinterpret_cast<Output*>(output0[m] + r * output_stride) + row;
        if constexpr (std::is_same_v<Output, float>) {
            *reinterpret_cast<q8_rows::tiled::f4*>(dst) =
                {round_bf16(value.x), round_bf16(value.y), round_bf16(value.z), round_bf16(value.w)};
        } else {
            q8_rows::tiled::store4_u16(dst, float_to_bf16(value.x), float_to_bf16(value.y),
                float_to_bf16(value.z), float_to_bf16(value.w));
        }
    }
};
// FAST route qwen-gdn-fp16-chunk: GdnInputTiledSite's outputs as BF16 bits in one compact row (q | k | v, then z at
// z_offset); GdnInputTiledSite stores these same BF16 values as FP32.
struct GdnInputTiled16Site {
    using Input = std::uint16_t;
    static constexpr unsigned qpf2k_pre_form = GdnInputTiledSite<float>::qpf2k_pre_form;
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    std::uint16_t* output;
    std::uint64_t output_stride;
    std::uint32_t z_offset;
    __device__ void store(std::uint32_t out, std::uint32_t r, float value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        output[r * output_stride + (m ? z_offset + row : row)] = float_to_bf16(value);
    }
    // Vector epilogue (STRIX_QPF2K_DENSE_VEC_SITES bit 64): the four BF16 words of 4 outputs of one segment in one 8-byte store.
    static constexpr unsigned dense_vector_store = 64U;
    bool vector_store_supported() const {
        if (reinterpret_cast<std::uintptr_t>(output) % 8U || output_stride % 4U || outputs % 4U || z_offset % 4U) return false;
        for (unsigned m = 0; m < segments.count; ++m) if (segments.first[m] % 4U) return false;
        return true;
    }
    __device__ void store4(std::uint32_t out, std::uint32_t r, q8_rows::tiled::f4 value) const {
        unsigned m; std::uint32_t row;
        static_cast<void>(q8_rows::segment_row(segments, out, width, m, row));
        q8_rows::tiled::store4_u16(output + r * output_stride + (m ? z_offset + row : row),
            float_to_bf16(value.x), float_to_bf16(value.y), float_to_bf16(value.z), float_to_bf16(value.w));
    }
};
// GdnInputTiled16Site's rows for the rows a tiled prefix left to the ladder's launches: the shared body
// (src/ops/recur/gated_delta_input16_rows.hpp).
constexpr auto gdn_input16_tail_kernel = &ops::recur::prefill::input16_tail_kernel<256U>;
// STRIX_QPF2K_GDN_TILED_PREFIX=0 restores the incumbent routing of calls off the 32-row grid (every row in its ladder
// launch). Exact either way: the tiled prefix takes only rows of full FP16 launches, which it computes bit for bit.
inline bool tiled_prefix_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_GDN_TILED_PREFIX", true);
    return on;
}
// STRIX_QPF2K_GDN_OUT_TILED_PREFIX=1 requests the tiled prefix for the GDN output projection and core16 (default
// OFF: calls off the 32-row grid keep every output row in its ladder launch). It stays opt-in until a same-build
// device receipt shows it bit-identical to the ladder and an ABAB shows a win. STRIX_QPF2K_GDN_TILED_PREFIX=0
// disables both the input and the output tiled prefix.
inline bool tiled_out_prefix_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_GDN_OUT_TILED_PREFIX", false);
    return tiled_prefix_enabled() && on;
}
struct GdnOutputTiledSite {
    using Input = float;
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    unsigned char* output0;
    std::uint64_t output_stride;
    __device__ void store(std::uint32_t out, std::uint32_t r, float value) const {
        reinterpret_cast<std::uint16_t*>(output0 + r * output_stride)[out] = float_to_bf16(value);
    }
    // Vector epilogue (STRIX_QPF2K_DENSE_VEC_SITES bit 2); the launcher takes it only with the pinned lean form (the
    // unpinned FP16-scratch form spills with it).
    static constexpr unsigned dense_vector_store = 2U;
    bool vector_store_supported() const { return q8_rows::tiled::bf16_store4_ok(output0, output_stride, outputs); }
    __device__ void store4(std::uint32_t out, std::uint32_t r, q8_rows::tiled::f4 value) const {
        q8_rows::tiled::store4_u16(reinterpret_cast<std::uint16_t*>(output0 + r * output_stride) + out,
            float_to_bf16(value.x), float_to_bf16(value.y), float_to_bf16(value.z), float_to_bf16(value.w));
    }
};

// GDN prologue binder hooks of the shared forms (core/short_convolution_ring.hpp, ops/recur/gated_delta_prologue.hpp):
// the conv history and the activations are BF16 by carry rounding; conv / dt / a tensors are F32, F16 or BF16.
struct GdnBf16 {
    using Slot = std::uint16_t;
    __device__ static std::uint16_t encode(float value) { return float_to_bf16(value); }
    __device__ static float decode(std::uint16_t bits) { return bf16_to_float(bits); }
    __device__ static float round(float value) { return round_bf16(value); }
};
struct GdnSmallLoad {
    using Kind = SmallWeightKind;
    __device__ static float load(const void* data, SmallWeightKind kind, std::uint64_t index) {
        return load_small(data, kind, index);
    }
};
using GdnDecayInput = ops::recur::SoftplusGate;
using ops::recur::gate_prologue::softplus;
constexpr auto conv_update_kernel = &core::causal_conv::ring_update_kernel<GdnBf16, GdnSmallLoad>;
constexpr auto transform_beta_gate_kernel = &ops::recur::gated_delta_gate_kernel<GdnDecayInput, GdnBf16, GdnSmallLoad>;
constexpr auto transform_beta_gate_strided_rows_kernel =
    &ops::recur::gated_delta_gate_strided_rows_kernel<GdnDecayInput, GdnBf16, GdnSmallLoad>;

__device__ __forceinline__ void normalize_qk_body(
    float* qkv, std::uint32_t key_heads, std::uint32_t head_dim,
    float epsilon, std::uint32_t* graph_status, std::uint32_t block, float* scratch) {
    const bool is_key =
        block >= key_heads;
    const auto head =
        is_key
            ? block - key_heads
            : block;
    if (head >= key_heads ||
        threadIdx.x >= head_dim) {
        return;
    }


    const auto base =
        (is_key
             ? static_cast<std::uint64_t>(
                   key_heads) *
                   head_dim
             : 0ULL) +
        static_cast<std::uint64_t>(
            head) *
            head_dim;

    const float value =
        qkv[
            base +
            threadIdx.x];
    scratch[threadIdx.x] =
        value * value;
    __syncthreads();

    for (std::uint32_t stride =
             kRecurrentThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] +=
                scratch[
                    threadIdx.x +
                    stride];
        }
        __syncthreads();
    }

    const float inverse =
        rsqrtf(
            scratch[0] +
            epsilon);
    if (graph_status != nullptr && (!isfinite(scratch[0]) || !isfinite(inverse))) {
        if (threadIdx.x == 0) atomicOr(graph_status, 8U);
        return;
    }
    const float q_scale =
        is_key
            ? 1.0F
            : rsqrtf(
                  static_cast<float>(
                      head_dim));
    qkv[
        base +
        threadIdx.x] =
        value *
        inverse *
        q_scale;
}

__global__ void normalize_qk_kernel(
    float* qkv,
    std::uint32_t key_heads,
    std::uint32_t head_dim,
    float epsilon, std::uint32_t* graph_status) {
    __shared__ unsigned graph_reject;
    if (graph_status != nullptr) {
        if (threadIdx.x == 0) graph_reject = atomicAdd(graph_status, 0U) != 0;
        __syncthreads();
        if (graph_reject) return;
    }
    __shared__ float scratch[kRecurrentThreads];
    normalize_qk_body(qkv, key_heads, head_dim, epsilon, graph_status, blockIdx.x, scratch);
}

#include "hip_gdn_decode_fuse.inc"

template <RecurrentStateType S>
__global__ __launch_bounds__(kRecurrentThreads)
void recurrent_step_kernel(
    const float* qkv,
    const float* beta,
    const float* gate,
    float* state_raw,
    float* core,
    std::uint32_t key_heads,
    std::uint32_t value_heads,
    std::uint32_t head_dim, std::uint32_t* graph_status) {
    const ops::recur::ScalarGate policy{};  // F9 gated_delta, scalar gate (src/ops/recur)
#include "ops/recur/gated_delta_step_body.inc"
}

// Trait `wave` of the same F9 step: the shared recurrence owner's kernel (ops/recur/gated_delta_step.hpp,
// gated_delta_lane_tree.hpp), FP32 state with the scalar gate: same launch and operands as the block form, both key
// trees in registers plus a residue butterfly instead of the LDS tree and its barriers; bitwise the block form.

// One-row decode step kernel: the wave trait when it applies (FP32 state, head_dim == kRecurrentThreads) and is not
// selected (qpf2k::gdn_step_wave_enabled: STRIX_GDN_STEP_WAVE, code default, baseline masters), else the block form.
template <RecurrentStateType S>
bool gdn_step_wave(std::uint32_t head_dim) {
    if constexpr (S != RecurrentStateType::f32) {
        (void)head_dim;
        return false;
    } else {
        return head_dim == kRecurrentThreads && qpf2k::gdn_step_wave_enabled();
    }
}
template <RecurrentStateType S>
const void* gdn_step_symbol(std::uint32_t head_dim) {
    return gdn_step_wave<S>(head_dim) ? reinterpret_cast<const void*>(&ops::recur::gated_delta_step_wave_kernel<RecurrentStateType::f32, ops::recur::ScalarGate>)
                                      : reinterpret_cast<const void*>(recurrent_step_kernel<S>);
}

// Rows of one window in one launch: the retained state tile stays in registers from row to row (the per-row kernel above
// reads and writes it through memory every row). Row r runs exactly the operations of recurrent_step_kernel on the
// qkv / beta / gate / core of row r (strides below), in the same order, so the bits equal `rows` separate launches;
// the stored state of row r is the retained value the next row loads (a float round trip is exact).
// `state` is loaded once before any store and the final tile goes to `state_out` (== state for in place): out of place
// leaves `state` untouched with bitwise the same stored result (verify windows keep it as the checkpoint).
// The reduction buffer's physical index is the form F (gdn_recurrent_lds_index.hpp): column_major (default) is
// conflict-free; lane_major is the original placement (STRIX_GDN_ROWS_LDS_LANE_MAJOR=1). Same elements, pairs, order.
template <gdn_recurrent_lds::Form F>
__global__ __launch_bounds__(kRecurrentThreads)
void recurrent_rows_kernel(
    const float* qkv, const float* beta, const float* gate, const float* state, float* state_out, float* core,
    std::uint32_t key_heads, std::uint32_t value_heads, std::uint32_t head_dim, std::uint32_t rows,
    std::uint64_t qkv_stride, std::uint64_t core_stride) {
    const ops::recur::ScalarGate policy{};  // F9 gated_delta rows form, scalar gate (src/ops/recur)
#include "ops/recur/gated_delta_rows_body.inc"
}
using GdnRecordCheckpoints = attn_core::CheckpointRows<ops::recur::ScalarGate>;
using GdnReplayState = attn_core::StateOnlyRows<ops::recur::ScalarGate>;

#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
template <unsigned Rows> struct GdnRecurrentWindowPointers {
    const float* qkv[Rows];
    const float* beta[Rows];
    const float* gate[Rows];
    float* core[Rows];
};
template <unsigned Rows>
__global__ __launch_bounds__(kRecurrentThreads)
void recurrent_retained_window_kernel(GdnRecurrentWindowPointers<Rows> rows, float* state,
    std::uint32_t key_heads, std::uint32_t value_heads, std::uint32_t head_dim) {
    static_assert(Rows == 2U || Rows == 4U);
    const auto tile_count = head_dim / kValueTile;
    const auto value_head = static_cast<std::uint32_t>(blockIdx.x) / tile_count;
    const auto tile = static_cast<std::uint32_t>(blockIdx.x) % tile_count;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    if (value_head >= value_heads || lane >= head_dim) return;
    const auto key_head = value_head % key_heads;
    const auto value_base = tile * kValueTile;
    const auto q_base = static_cast<std::uint64_t>(key_head) * head_dim;
    const auto k_base = static_cast<std::uint64_t>(key_heads) * head_dim + q_base;
    const auto v_base = static_cast<std::uint64_t>(key_heads) * head_dim * 2ULL +
        static_cast<std::uint64_t>(value_head) * head_dim;
    __shared__ float reduction[kRecurrentThreads * kValueTile];
    __shared__ float deltas[kValueTile];
    float retained[kValueTile];
#pragma unroll
    for (std::uint32_t column = 0; column < kValueTile; ++column) {
        const auto state_index = (static_cast<std::uint64_t>(value_head) * head_dim + lane) * head_dim + value_base + column;
        retained[column] = state[state_index];
    }
    for (unsigned row = 0; row < Rows; ++row) {
        const auto* qkv = rows.qkv[row];
        const auto* beta = rows.beta[row];
        const auto* gate = rows.gate[row];
#pragma unroll
        for (std::uint32_t column = 0; column < kValueTile; ++column) {
            retained[column] = retained[column] * expf(gate[value_head]);
            reduction[static_cast<std::size_t>(lane) * kValueTile + column] = retained[column] * qkv[k_base + lane];
        }
        __syncthreads();
        for (std::uint32_t stride = kRecurrentThreads / 2U; stride > 0; stride >>= 1U) {
            if (lane < stride) {
#pragma unroll
                for (std::uint32_t column = 0; column < kValueTile; ++column)
                    reduction[static_cast<std::size_t>(lane) * kValueTile + column] +=
                        reduction[static_cast<std::size_t>(lane + stride) * kValueTile + column];
            }
            __syncthreads();
        }
        if (lane == 0) {
#pragma unroll
            for (std::uint32_t column = 0; column < kValueTile; ++column)
                deltas[column] = (qkv[v_base + value_base + column] - reduction[column]) * beta[value_head];
        }
        __syncthreads();
#pragma unroll
        for (std::uint32_t column = 0; column < kValueTile; ++column) {
            const auto delta = deltas[column];
            retained[column] += qkv[k_base + lane] * delta;
            reduction[static_cast<std::size_t>(lane) * kValueTile + column] = retained[column] * qkv[q_base + lane];
        }
        __syncthreads();
        for (std::uint32_t stride = kRecurrentThreads / 2U; stride > 0; stride >>= 1U) {
            if (lane < stride) {
#pragma unroll
                for (std::uint32_t column = 0; column < kValueTile; ++column)
                    reduction[static_cast<std::size_t>(lane) * kValueTile + column] +=
                        reduction[static_cast<std::size_t>(lane + stride) * kValueTile + column];
            }
            __syncthreads();
        }
        if (lane == 0) {
#pragma unroll
            for (std::uint32_t column = 0; column < kValueTile; ++column)
                rows.core[row][static_cast<std::uint64_t>(value_head) * head_dim + value_base + column] = reduction[column];
        }
        // Replaces the incumbent kernel boundary: lane zero must finish reading
        // the output tree before another wave starts overwriting its LDS.
        __syncthreads();
    }
#pragma unroll
    for (std::uint32_t column = 0; column < kValueTile; ++column) {
        const auto state_index = (static_cast<std::uint64_t>(value_head) * head_dim + lane) * head_dim + value_base + column;
        state[state_index] = retained[column];
    }
}
#endif

// Only physical LDS addresses differ from the incumbent recurrence. Logical
// columns, arithmetic expressions, barriers and separate delta lifetime remain.
// These same instantiations serve explicit eager choices and diagnostic probes.
template <gdn_recurrent_layout_diagnostic::Layout L>
__device__ __forceinline__ constexpr std::size_t recurrent_layout_index(
    std::uint32_t lane, std::uint32_t column) {
    using gdn_recurrent_layout_diagnostic::Layout;
    return gdn_recurrent_lds::index(L == Layout::transposed ? gdn_recurrent_lds::Form::column_major
                                        : L == Layout::stride33 ? gdn_recurrent_lds::Form::lane_major_pad
                                                                : gdn_recurrent_lds::Form::lane_major,
        lane, column);
}

template <gdn_recurrent_layout_diagnostic::Layout Layout,
    GdnRecurrentStorage Storage = GdnRecurrentStorage::key_value>
__global__ __launch_bounds__(kRecurrentThreads)
void recurrent_storage_kernel(
    const float* qkv,
    const float* beta,
    const float* gate,
    float* state,
    float* core,
    std::uint32_t key_heads,
    std::uint32_t value_heads,
    std::uint32_t head_dim, std::uint32_t* graph_status) {
    __shared__ unsigned graph_reject;
    if (graph_status != nullptr) {
        if (threadIdx.x == 0) graph_reject = atomicAdd(graph_status, 0U) != 0;
        __syncthreads();
        if (graph_reject) return;
    }
    const auto tile_count =
        head_dim /
        kValueTile;
    const auto block =
        static_cast<std::uint32_t>(
            blockIdx.x);
    const auto value_head =
        block /
        tile_count;
    const auto tile =
        block %
        tile_count;
    const auto lane =
        static_cast<std::uint32_t>(
            threadIdx.x);

    if (value_head >= value_heads ||
        lane >= head_dim) {
        return;
    }

    const auto key_head =
        value_head %
        key_heads;
    const auto value_base =
        tile *
        kValueTile;

    const auto q_base =
        static_cast<std::uint64_t>(
            key_head) *
        head_dim;
    const auto k_base =
        static_cast<std::uint64_t>(
            key_heads) *
            head_dim +
        q_base;
    const auto v_base =
        static_cast<std::uint64_t>(
            key_heads) *
            head_dim *
            2ULL +
        static_cast<std::uint64_t>(
            value_head) *
            head_dim;

    __shared__ float reduction[
        kRecurrentThreads *
        (Layout == gdn_recurrent_layout_diagnostic::Layout::stride33 ? 33U : kValueTile)];
    // The first reduction's broadcast must remain immutable while every wave
    // reads it. Reusing reduction[column] for the next tree lets lane zero
    // overwrite a delta before another wave has consumed it.
    __shared__ float deltas[kValueTile];

    float retained[kValueTile];
#pragma unroll
    for (std::uint32_t column = 0;
         column < kValueTile;
         ++column) {
        const auto value_index =
            value_base +
            column;
        const auto state_index =
            (static_cast<std::uint64_t>(
                 value_head) *
                 head_dim +
             (Storage == GdnRecurrentStorage::value_key ? value_index : lane)) *
                head_dim +
            (Storage == GdnRecurrentStorage::value_key ? lane : value_index);
        retained[column] =
            state[state_index] *
            expf(
                gate[value_head]);
        reduction[recurrent_layout_index<Layout>(lane, column)] =
            retained[column] *
            qkv[
                k_base +
                lane];
    }
    __syncthreads();

    for (std::uint32_t stride =
             kRecurrentThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (lane < stride) {
#pragma unroll
            for (std::uint32_t column = 0;
                 column < kValueTile;
                 ++column) {
                reduction[recurrent_layout_index<Layout>(lane, column)] +=
                    reduction[recurrent_layout_index<Layout>(lane + stride, column)];
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
#pragma unroll
        for (std::uint32_t column = 0;
             column < kValueTile;
             ++column) {
            const auto value_index =
                value_base +
                column;
            deltas[column] =
                (qkv[
                     v_base +
                     value_index] -
                 reduction[recurrent_layout_index<Layout>(0U, column)]) *
                beta[value_head];
        }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t column = 0;
         column < kValueTile;
         ++column) {
        const auto delta =
            deltas[column];
        retained[column] +=
            qkv[
                k_base +
                lane] *
            delta;
        reduction[recurrent_layout_index<Layout>(lane, column)] =
            retained[column] *
            qkv[
                q_base +
                lane];
    }
    __syncthreads();

    for (std::uint32_t stride =
             kRecurrentThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (lane < stride) {
#pragma unroll
            for (std::uint32_t column = 0;
                 column < kValueTile;
                 ++column) {
                reduction[recurrent_layout_index<Layout>(lane, column)] +=
                    reduction[recurrent_layout_index<Layout>(lane + stride, column)];
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
#pragma unroll
        for (std::uint32_t column = 0;
             column < kValueTile;
             ++column) {
            core[
                static_cast<std::uint64_t>(
                    value_head) *
                    head_dim +
                value_base +
                column] =
                reduction[recurrent_layout_index<Layout>(0U, column)];
        }
    }

#pragma unroll
    for (std::uint32_t column = 0;
         column < kValueTile;
         ++column) {
        const auto value_index =
            value_base +
            column;
        const auto state_index =
            (static_cast<std::uint64_t>(
                 value_head) *
                 head_dim +
             (Storage == GdnRecurrentStorage::value_key ? value_index : lane)) *
                head_dim +
            (Storage == GdnRecurrentStorage::value_key ? lane : value_index);
        state[state_index] =
            retained[column];
    }
}

__global__ void gated_rms_norm_kernel(
    float* core,
    const float* z,
    const void* norm_weights,
    SmallWeightKind norm_kind,
    std::uint32_t heads,
    std::uint32_t head_dim,
    float epsilon, std::uint32_t* graph_status) {
    __shared__ unsigned graph_reject;
    if (graph_status != nullptr) {
        if (threadIdx.x == 0) graph_reject = atomicAdd(graph_status, 0U) != 0;
        __syncthreads();
        if (graph_reject) return;
    }
    const auto head =
        static_cast<std::uint32_t>(
            blockIdx.x);
    if (head >= heads ||
        threadIdx.x >= head_dim) {
        return;
    }

    __shared__ float scratch[kRecurrentThreads];
    const auto index =
        static_cast<std::uint64_t>(
            head) *
            head_dim +
        threadIdx.x;
    const float value =
        core[index];
    scratch[threadIdx.x] =
        value * value;
    __syncthreads();

    for (std::uint32_t stride =
             kRecurrentThreads / 2U;
         stride > 0;
         stride >>= 1U) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] +=
                scratch[
                    threadIdx.x +
                    stride];
        }
        __syncthreads();
    }

    const float inv =
        rsqrtf(
            scratch[0] /
                static_cast<float>(
                    head_dim) +
            epsilon);
    if (graph_status != nullptr && (!isfinite(scratch[0]) || !isfinite(inv))) {
        if (threadIdx.x == 0) atomicOr(graph_status, 8U);
        return;
    }
    const float gate_value =
        1.0F /
        (1.0F +
         expf(-z[index]));
    core[index] =
        value *
        inv *
        load_small(
            norm_weights,
            norm_kind,
            threadIdx.x) *
        gate_value;
}

// Swish-gated variant (qwen35 dense): core = core * rsqrt(mean(core^2)+eps) * w * silu(z). Same reduction tree
// as gated_rms_norm_kernel (the sigmoid kind keeps its own kernel, so its bits and ISA are untouched).
__global__ void gated_rms_norm_swish_kernel(
    float* core, const float* z, const void* norm_weights, SmallWeightKind norm_kind,
    std::uint32_t heads, std::uint32_t head_dim, float epsilon) {
    const auto head = static_cast<std::uint32_t>(blockIdx.x);
    if (head >= heads || threadIdx.x >= head_dim) return;
    __shared__ float scratch[kRecurrentThreads];
    const auto index = (static_cast<std::uint64_t>(blockIdx.y) * heads + head) * head_dim + threadIdx.x;  // grid.y = window row
    const float value = core[index];
    scratch[threadIdx.x] = value * value;
    __syncthreads();
    for (std::uint32_t stride = kRecurrentThreads / 2U; stride > 0; stride >>= 1U) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(scratch[0] / static_cast<float>(head_dim) + epsilon);
    const float zv = z[index];
    const float gate_value = zv / (1.0F + expf(-zv));
    core[index] = value * inv * load_small(norm_weights, norm_kind, threadIdx.x) * gate_value;
}

// Deferred-commit window, cohort segments and strided prefill rows: the shared gated delta window form
// (ops/recur/gated_delta_window.hpp) bound with the GDN hooks (BF16 conv history and activations, small-tensor loads,
// softplus gate, window control). The kernel names below are its instances.
// Head dims and conv taps come from the descriptor trait (HipGdnRowSpanDims); one head per kRecurrentThreads block.
using GdnHeadDims = HipGdnRowSpanDims;
static_assert(GdnHeadDims::key_head_dim == kRecurrentThreads && GdnHeadDims::value_head_dim == kRecurrentThreads,
    "GDN window/row kernels run one head per kRecurrentThreads block");
constexpr std::uint32_t kGdnRowSpanRows = gdn_row_span_max_rows;
constexpr std::uint32_t kGdnRowSpanKernel = GdnHeadDims::conv_kernel;
struct GdnRowSpanBinder {
    using Codec = GdnBf16;
    using Load = GdnSmallLoad;
    using Gate = GdnDecayInput;
    using Control = GdnRowSpanControl;
    static constexpr std::uint32_t max_rows = kGdnRowSpanRows, taps = kGdnRowSpanKernel;
    static constexpr std::uint32_t key_head_dim = GdnHeadDims::key_head_dim;  // = value_head_dim (static_assert above)
};
#include "ops/recur/gated_delta_partition.hpp"
namespace gwin = ops::recur::window;
template <unsigned Rows> using GdnRowSpanRows = gwin::RowSet<Rows>;
using GdnRowSpanSaved = gwin::SavedRows;
using GdnSegment = gwin::Segment<GdnRowSpanBinder>;
using GdnSegments = gwin::Segments<GdnRowSpanBinder>;
template <std::uint32_t Columns> using GdnRowSpanInputsT = gwin::Inputs<Columns>;
constexpr std::uint32_t kGdnRowSpanColumns = gwin::kWindowColumns;
constexpr std::uint32_t kGdnTiledColumns = gwin::kTiledColumns;
template <unsigned Rows, bool ParallelGates = false>
constexpr auto gdn_row_span_prepare_kernel = &gwin::prepare_kernel<GdnRowSpanBinder, Rows, ParallelGates>;
template <bool ParallelGates>
constexpr auto gdn_row_span_prepare_segments_kernel = &gwin::prepare_segments_kernel<GdnRowSpanBinder, ParallelGates>;
template <bool ParallelGates>
constexpr auto gdn_row_span_prepare_anyseg_kernel = &gwin::prepare_anyseg_kernel<GdnRowSpanBinder, ParallelGates>;
template <unsigned Rows, std::uint32_t Columns>
constexpr auto gdn_row_span_recurrent_tiled_kernel = &gwin::recurrent_tiled_kernel<GdnRowSpanBinder, Rows, Columns>;
template <unsigned Rows, GdnRecurrentStorage Storage, std::uint32_t Columns = kGdnRowSpanColumns, bool Scatter = false,
    RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_recurrent_kernel = &gwin::recurrent_kernel<GdnRowSpanBinder, Rows, Storage, Columns, Scatter, S>;
template <GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_recurrent_segments_kernel = &gwin::recurrent_segments_kernel<GdnRowSpanBinder, Storage, Columns, S>;
template <GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_recurrent_anyseg_kernel = &gwin::recurrent_anyseg_kernel<GdnRowSpanBinder, Storage, Columns, S>;
template <GdnRecurrentStorage Storage, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_commit_kernel = &gwin::commit_kernel<GdnRowSpanBinder, Storage, S>;
template <unsigned Rows> constexpr auto gdn_row_span_norm_kernel = &gwin::norm_kernel<GdnRowSpanBinder, Rows>;
// Dense A8: gdn_row_span_norm_kernel whose waves also quantize the 32-feature block of the out
// projection's input they just wrote (separate kernel so the default one compiles as before).
template <unsigned Rows>
__global__ __launch_bounds__(kRecurrentThreads)
void gdn_row_span_norm_dense_a8_kernel(GdnRowSpanRows<Rows> rows, const void* norm_weights, SmallWeightKind norm_kind,
    std::uint32_t head_dim, float epsilon, std::int8_t* a8_codes, float* a8_deltas, std::uint32_t a8_width) {
    __shared__ float scratch[kRecurrentThreads];
    const auto lane = static_cast<std::uint32_t>(threadIdx.x), row = static_cast<std::uint32_t>(blockIdx.y);
    const auto index = static_cast<std::uint64_t>(blockIdx.x) * head_dim + lane;
    float* core = rows.core[row];
    const float value = core[index];
    const float inv = rsqrtf(gwin::sum128(scratch, lane, value * value) / static_cast<float>(head_dim) + epsilon);
    const float gate_value = 1.0F / (1.0F + expf(-rows.z[row][index]));
    const float result = value * inv * load_small(norm_weights, norm_kind, lane) * gate_value;
    core[index] = result;
    q8_rows::dense_a8_quantize_lane(result, a8_codes + static_cast<std::uint64_t>(row) * a8_width + index,
        a8_deltas + (index / 32U) * q8_rows::kDenseA8Rows + row);
}
// Sixteen independent recurrence waves own all 128 value columns of one head.
// They keep the incumbent tile/leaf arithmetic and physical stores. A local
// barrier then replaces the launch boundary before the same 128-leaf norm.
// The norm's surplus lanes write only unused LDS entries and join every barrier.
// The body is the shared window tail (gwin::recurrent_norm_rows); dense A8 quantizes each output in its epilogue.
template <unsigned Rows, GdnRecurrentStorage Storage, bool Dense, RecurrentStateType S = RecurrentStateType::f32>
__global__ __launch_bounds__(gwin::kTailThreads)
void gdn_row_span_recurrent_norm_kernel(GdnRowSpanRows<Rows> rows, float* state, GdnRowSpanSaved saved,
    const GdnRowSpanControl* control, std::uint32_t key_heads, const void* norm_weights, SmallWeightKind norm_kind,
    float epsilon, std::int8_t* a8_codes, float* a8_deltas, std::uint32_t a8_width) {
    gwin::recurrent_norm_rows<GdnRowSpanBinder, Rows, Storage, S>(rows, state, saved, control, key_heads, norm_weights,
        norm_kind, epsilon, [&](float result, unsigned row, std::uint64_t index) {
            if constexpr (Dense)
                q8_rows::dense_a8_quantize_lane(result, a8_codes + static_cast<std::uint64_t>(row) * a8_width + index,
                    a8_deltas + (index / 32U) * q8_rows::kDenseA8Rows + row);
        });
}
// Cohort tail (include/strix/gdn_cohort_tail.hpp): the window tail of every session in one launch.
template <unsigned Rows, GdnRecurrentStorage Storage, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_recurrent_norm_segments_kernel =
    &gwin::recurrent_norm_segments_kernel<GdnRowSpanBinder, Rows, Storage, S>;
// Replay-plan form of the cohort segment launches (gwin::ReplaySegments; STRIX_COHORT_GDN_REPLAY_PLAN).
using GdnReplaySegments = gwin::ReplaySegments<GdnRowSpanBinder>;
template <bool ParallelGates>
constexpr auto gdn_row_span_prepare_replay_kernel = &gwin::prepare_replay_kernel<GdnRowSpanBinder, ParallelGates>;
template <GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_recurrent_replay_kernel = &gwin::recurrent_replay_kernel<GdnRowSpanBinder, Storage, Columns, S>;
template <unsigned Rows, GdnRecurrentStorage Storage, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_row_span_recurrent_norm_replay_kernel =
    &gwin::recurrent_norm_replay_kernel<GdnRowSpanBinder, Rows, Storage, S>;
// Window-accumulate cadence of a 16-bit state (gwin::*_accum_kernel): the same windows with one narrowing per commit.
template <unsigned Rows, GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S>
constexpr auto gdn_row_span_recurrent_accum_kernel = &gwin::recurrent_accum_kernel<GdnRowSpanBinder, Rows, Storage, Columns, S>;
template <GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S>
constexpr auto gdn_row_span_recurrent_anyseg_accum_kernel =
    &gwin::recurrent_anyseg_accum_kernel<GdnRowSpanBinder, Storage, Columns, S>;
template <GdnRecurrentStorage Storage, std::uint32_t Columns, RecurrentStateType S>
constexpr auto gdn_row_span_recurrent_replay_accum_kernel =
    &gwin::recurrent_replay_accum_kernel<GdnRowSpanBinder, Storage, Columns, S>;
template <unsigned Rows, GdnRecurrentStorage Storage, RecurrentStateType S>
constexpr auto gdn_row_span_recurrent_norm_segments_accum_kernel =
    &gwin::recurrent_norm_segments_accum_kernel<GdnRowSpanBinder, Rows, Storage, S>;
template <unsigned Rows, GdnRecurrentStorage Storage, RecurrentStateType S>
constexpr auto gdn_row_span_recurrent_norm_replay_accum_kernel =
    &gwin::recurrent_norm_replay_accum_kernel<GdnRowSpanBinder, Rows, Storage, S>;
// Multi-layer, multi-span persistent commit (ops/recur/gated_delta_commit_span.hpp).
namespace gcommit = ops::recur::commit_span;
template <GdnRecurrentStorage Storage, RecurrentStateType S, RecurrentStateCadence C>
constexpr auto gdn_row_span_commit_spans_kernel = &gcommit::commit_spans_kernel<GdnRowSpanBinder, Storage, S, C>;
// Gated RMS output norm ahead of the output projection (ops/recur/gated_delta_out_prologue.hpp).
namespace gprologue = ops::recur::out_prologue;
constexpr auto gdn_out_prologue_kernel = &gprologue::gated_norm_pack_kernel<GdnSmallLoad>;
// Batched F32 beta/alpha projections: per row the legacy 256-leaf chain and tree.
__device__ __forceinline__ float gdn_decay_input_weight(const float* w, std::uint64_t i) { return w[i]; }
__device__ __forceinline__ float gdn_decay_input_weight(const std::uint16_t* w, std::uint64_t i) { return bf16_to_float(w[i]); }
template <unsigned Rows, class Weight = float>
__global__ __launch_bounds__(kProjectionThreads)
void gdn_row_span_f32_gates_kernel(GdnWidePointers<Rows> input, const Weight* beta_weights, const Weight* alpha_weights,
    GdnRowSpanRows<Rows> rows, std::uint32_t width, std::uint32_t heads) {
    __shared__ float scratch[Rows][kProjectionThreads];
    const auto lane = static_cast<std::uint32_t>(threadIdx.x);
    const bool alpha = blockIdx.x >= heads;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) - (alpha ? heads : 0U);
    const Weight* weights = (alpha ? alpha_weights : beta_weights) + static_cast<std::uint64_t>(out) * width;
    float sum[Rows]{};
    for (auto feature = lane; feature < width; feature += kProjectionThreads) {
        const float weight = gdn_decay_input_weight(weights, feature);
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row)
            sum[row] += bf16_to_float(static_cast<const std::uint16_t*>(input.input[row])[feature]) * weight;
    }
#pragma unroll
    for (unsigned row = 0; row < Rows; ++row) scratch[row][lane] = sum[row];
    __syncthreads();
    for (std::uint32_t stride = kProjectionThreads / 2U; stride > 32U; stride >>= 1U) {
        if (lane < stride) {
#pragma unroll
            for (unsigned row = 0; row < Rows; ++row)
                scratch[row][lane] = gwin::add(scratch[row][lane], scratch[row][lane + stride]);
        }
        __syncthreads();
    }
    if (lane >= 32U) return;
#pragma unroll
    for (unsigned row = 0; row < Rows; ++row) {
        float total = gwin::add(scratch[row][lane], scratch[row][lane + 32U]);
#pragma unroll
        for (unsigned distance = 16U; distance; distance /= 2U)
            total = gwin::add(total, __shfl_down(total, distance, 32));
        if (lane == 0U) (alpha ? rows.gate[row] : rows.beta[row])[out] = round_bf16(total);
    }
}

using GdnPrefillRows = gwin::StridedRows;

struct GdnCompactRecurrenceRows {
    gdn_recurrence::Rows base;
    gdn_prefill::CompactActivations compact;
};

__device__ __forceinline__ float4 gdn_prefill_widen4(const std::uint16_t* source) {
    const auto v = *reinterpret_cast<const ushort4*>(source);
    return make_float4(bf16_to_float(v.x), bf16_to_float(v.y), bf16_to_float(v.z), bf16_to_float(v.w));
}

// The row kernels load groups of four adjacent values at aligned channel offsets.
__device__ __forceinline__ float4 gdn_prefill_value4(const GdnPrefillRows& rows, std::uint64_t row, std::uint64_t channel) {
    if (rows.compact.qkv) return gdn_prefill_widen4(rows.compact.qkv_row(row) + channel);
    return *reinterpret_cast<const float4*>(rows.qkv + row * rows.stride + channel);
}
constexpr auto gdn_prefill_prepare_kernel = &gwin::prefill_prepare_kernel<GdnRowSpanBinder>;
template <GdnRecurrentStorage Storage, RecurrentStateType S = RecurrentStateType::f32>
constexpr auto gdn_prefill_recurrent_kernel = &gwin::prefill_recurrent_kernel<Storage, S>;
constexpr auto gdn_prefill_norm_kernel = &gwin::prefill_norm_kernel<GdnRowSpanBinder>;

// Row-parallel prefill kernels (head_dim 128, conv kernel 4). Same per-row expressions and trees as the
// kernels above; only work placement differs.
//
// F32 beta/alpha projections of every 8-row tile in one launch (blockIdx.y = tile), each (head, row) the legacy
// 256-leaf chain and tree, then the prepare kernel's sigmoid / softplus transform of that row's value. A block
// computes Heads outputs of one kind for its Rows rows, so each input row is read once per Heads outputs; the
// 32-leaf shuffle stage of the (head, row) trees is spread over the block's waves. Input row r is
// input + r * input_stride.
template <unsigned Rows, unsigned Heads>
__global__ __launch_bounds__(kProjectionThreads)
void gdn_prefill_gates_kernel(const std::uint16_t* input, std::uint64_t input_stride, const float* beta_weights,
    const float* alpha_weights, GdnPrefillRows rows, const void* dt, SmallWeightKind dt_kind, const void* a,
    SmallWeightKind a_kind, std::uint32_t width, std::uint32_t heads) {
    constexpr unsigned Sums = Rows * Heads;
    __shared__ float scratch[Sums][kProjectionThreads];
    const auto lane = static_cast<std::uint32_t>(threadIdx.x), first = static_cast<std::uint32_t>(blockIdx.y) * Rows;
    const auto head0 = static_cast<std::uint32_t>(blockIdx.x) * Heads;
    const bool alpha = head0 >= heads;
    const auto out0 = head0 - (alpha ? heads : 0U);
    const float* weights = (alpha ? alpha_weights : beta_weights) + static_cast<std::uint64_t>(out0) * width;
    float sum[Heads][Rows]{};
    for (auto feature = lane; feature < width; feature += kProjectionThreads) {
        float x[Rows];
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) x[row] = bf16_to_float(input[(first + row) * input_stride + feature]);
#pragma unroll
        for (unsigned h = 0; h < Heads; ++h) {
            const float weight = weights[static_cast<std::uint64_t>(h) * width + feature];
#pragma unroll
            for (unsigned row = 0; row < Rows; ++row) sum[h][row] += x[row] * weight;
        }
    }
#pragma unroll
    for (unsigned h = 0; h < Heads; ++h)
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) scratch[h * Rows + row][lane] = sum[h][row];
    __syncthreads();
    for (std::uint32_t stride = kProjectionThreads / 2U; stride > 32U; stride >>= 1U) {
        if (lane < stride) {
#pragma unroll
            for (unsigned i = 0; i < Sums; ++i) scratch[i][lane] = gwin::add(scratch[i][lane], scratch[i][lane + stride]);
        }
        __syncthreads();
    }
    const auto wave = lane / 32U, l = lane % 32U;
    for (auto i = wave; i < Sums; i += kProjectionThreads / 32U) {
        float total = gwin::add(scratch[i][l], scratch[i][l + 32U]);
#pragma unroll
        for (unsigned distance = 16U; distance; distance /= 2U)
            total = gwin::add(total, __shfl_down(total, distance, 32));
        if (l == 0U) {
            const auto out = out0 + i / Rows, row = first + i % Rows;
            const float raw = round_bf16(total);
            const auto offset = row * rows.stride + out;
            if (alpha) {
                const float biased = raw + load_small(dt, dt_kind, out);
                rows.gate[offset] = load_small(a, a_kind, out) * softplus(biased);
            } else rows.beta[offset] = round_bf16(1.0F / (1.0F + expf(-raw)));
        }
    }
}
// Conv/SiLU and q/k L2 norm of every row. One block per 128-channel head; Chunk rows at a time, wave w takes
// rows w, w + Waves, ... of the chunk. Lane l holds channels l, l+32, l+64, l+96, so the 128-leaf norm tree is
// gwin::key_sum. The BF16 conv inputs of a chunk (plus the three rows before it) are staged in an LDS ring
// before any row of the chunk is overwritten in place.
template <unsigned Waves, unsigned Chunk>
__global__ __launch_bounds__(Waves * 32U)
void gdn_prefill_conv_kernel(GdnPrefillRows rows, std::uint32_t count, std::uint16_t* conv_state,
    const void* conv_weights, SmallWeightKind conv_kind, std::uint32_t key_heads, std::uint32_t head_dim, float epsilon) {
    constexpr unsigned Ring = Chunk * 2U;
    static_assert(Chunk >= 4U && Chunk % Waves == 0U);
    __shared__ std::uint16_t raw[Ring][128];
    const auto thread = static_cast<std::uint32_t>(threadIdx.x), lane = thread % 32U, wave = thread / 32U;
    const auto block = static_cast<std::uint32_t>(blockIdx.x), base = block * head_dim;
    const bool is_qk = block < key_heads * 2U, is_key = is_qk && block >= key_heads;
    const float q_scale = is_key ? 1.0F : rsqrtf(static_cast<float>(head_dim));
    auto* history = conv_state + static_cast<std::uint64_t>(base) * kGdnRowSpanKernel;
    // Rows -3..-1 are the history's last three inputs; ring slot of row r is (r + Ring) % Ring.
    for (auto i = thread; i < 3U * 128U; i += Waves * 32U)
        raw[Ring - 3U + i / 128U][i % 128U] = history[(i % 128U) * kGdnRowSpanKernel + 1U + i / 128U];
    float weight[4][kGdnRowSpanKernel];
#pragma unroll
    for (std::uint32_t part = 0; part < 4U; ++part)
#pragma unroll
        for (std::uint32_t index = 0; index < kGdnRowSpanKernel; ++index)
            weight[part][index] = load_small(conv_weights, conv_kind,
                static_cast<std::uint64_t>(base + part * 32U + lane) * kGdnRowSpanKernel + index);
    for (std::uint32_t first = 0; first < count; first += Chunk) {
        for (auto i = thread; i < Chunk * 128U; i += Waves * 32U) {
            const auto row = first + i / 128U;
            if (row < count) raw[row % Ring][i % 128U] = rows.raw(row, base + i % 128U);
        }
        __syncthreads();
        for (auto row = first + wave; row < first + Chunk && row < count; row += Waves) {
            float value[4], square[4];
#pragma unroll
            for (std::uint32_t part = 0; part < 4U; ++part) {
                const auto channel = part * 32U + lane;
                float sum = 0.0F;
                for (std::uint32_t index = 0; index < kGdnRowSpanKernel; ++index)
                    sum += bf16_to_float(raw[(row + Ring - 3U + index) % Ring][channel]) * weight[part][index];
                const float silu = sum / (1.0F + expf(-sum));
                value[part] = round_bf16(silu);
                square[part] = value[part] * value[part];
            }
            if (is_qk) {
                const float inverse = rsqrtf(gwin::key_sum(square) + epsilon);
#pragma unroll
                for (std::uint32_t part = 0; part < 4U; ++part) value[part] = value[part] * inverse * q_scale;
            }
#pragma unroll
            for (std::uint32_t part = 0; part < 4U; ++part)
                rows.store_conv(row, base + part * 32U + lane, value[part], is_qk);
        }
        __syncthreads();
    }
    for (auto i = thread; i < kGdnRowSpanKernel * 128U; i += Waves * 32U)
        history[(i % 128U) * kGdnRowSpanKernel + i / 128U] = raw[(count - kGdnRowSpanKernel + i / 128U) % Ring][i % 128U];
}
// Recurrence over all rows with the 128 keys of a state column split across G lanes: lane `sub` of a column's
// group owns keys sub, sub+G, sub+2G, ... The incumbent tree pairs keys i and i+d for d = 64, 32, ..., 1, so
// levels 64..G are in-lane adds and levels G/2..1 are xor exchanges inside the group; every lane of the group
// ends with the same root (the operands of each add are the same two values). A block of Waves waves owns
// Waves*32/G columns of one value head. q/k (transposed by key residue), v, beta and exp(gate) of Chunk rows
// are staged in LDS, double-buffered: the next chunk's global loads are in flight during the current chunk.
template <unsigned G> struct GdnLaneShape {
    static constexpr unsigned keys = 128U / G, pitch = 128U / G + 4U, columns = 32U / G;
};
template <unsigned G, unsigned Columns, unsigned Chunk> struct GdnLaneStage {
    alignas(16) float key[Chunk][G][GdnLaneShape<G>::pitch];
    alignas(16) float query[Chunk][G][GdnLaneShape<G>::pitch];
    alignas(16) float value[Chunk][Columns];
    float beta[Chunk], decay[Chunk];
};
template <unsigned N>
__device__ __forceinline__ float gdn_lane_tree(float (&p)[N]) {
#pragma clang fp contract(off)
#pragma unroll
    for (unsigned half = N / 2U; half; half /= 2U)
#pragma unroll
        for (unsigned j = 0; j < half; ++j) p[j] = p[j] + p[j + half];
    return p[0];
}
template <unsigned G>
__device__ __forceinline__ float gdn_lane_group_sum(float sum) {
#pragma clang fp contract(off)
    if constexpr (G > 1U) {
        sum = sum + __int_as_float(STRIX_HIP_MOV_DPP_ROW_SHARE_XMASK(__float_as_int(sum), 0x160 + static_cast<int>(G / 2U),
            0xf, 0xf, false));  // DPP row_xmask:G/2
        return gdn_lane_group_sum<G / 2U>(sum);
    } else return sum;
}
// Workgroup barrier for LDS hand-offs only: unlike __syncthreads it does not wait for outstanding global stores.
__device__ __forceinline__ void gdn_lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
// Compact: rows.compact holds the value rows (BF16 workspace), a trait so the FP32 form carries no compact state.
template <GdnRecurrentStorage Storage, unsigned G, unsigned Waves, unsigned Chunk, RecurrentStateType StateType = RecurrentStateType::f32,
    bool Compact = false>
__global__ __launch_bounds__(Waves * 32U)
void gdn_prefill_lanes_kernel(GdnPrefillRows rows, std::uint32_t count, float* state_raw, std::uint32_t key_heads) {
#pragma clang fp contract(off)
    auto* state = reinterpret_cast<typename rstate::Codec<StateType>::Elem*>(state_raw);
    using Shape = GdnLaneShape<G>;
    constexpr unsigned Threads = Waves * 32U, Columns = Waves * Shape::columns, K = Shape::keys;
    constexpr unsigned KeyQuads = Chunk * 64U / Threads, ValueQuads = (Chunk * Columns / 4U + Threads - 1U) / Threads;
    static_assert(Chunk * 64U % Threads == 0U && 2U * Chunk <= Threads);
    using Stage = GdnLaneStage<G, Columns, Chunk>;
    __shared__ Stage stage[2];
    const auto thread = static_cast<std::uint32_t>(threadIdx.x), lane = thread % 32U;
    const auto sub = lane % G, local = thread / 32U * Shape::columns + lane / G;
    const auto blocks = 128U / Columns;
    const auto value_head = static_cast<std::uint32_t>(blockIdx.x) / blocks;
    const auto column_base = static_cast<std::uint32_t>(blockIdx.x) % blocks * Columns, column = column_base + local;
    const auto key_width = key_heads * 128U, key_offset = value_head % key_heads * 128U;
    const auto value_offset = key_width * 2U + value_head * 128U + column_base;
    // Compact keeps the prefetched value rows as packed BF16 pairs (two registers per quad, never unpacked before the
    // commit) and widens them when it writes the stage. Its value rows are read from one hoisted base and pitch, so the
    // FP32 qkv base is the only other row base live across the recurrence.
    float4 key_query[KeyQuads];
    std::conditional_t<Compact, uint2, float4> values[ValueQuads];
    [[maybe_unused]] const std::uint16_t* compact_values = nullptr;
    [[maybe_unused]] std::uint64_t compact_pitch = 0;
    if constexpr (Compact) {
        compact_values = rows.compact.qkv + value_offset;
        compact_pitch = rows.compact.stride;
    }
    float scalar = 0.0F;
    const auto fetch = [&](std::uint32_t first) {
#pragma unroll
        for (unsigned i = 0; i < KeyQuads; ++i) {
            const auto q = thread + i * Threads, row = q / 64U, within = q % 64U;
            const float* source = rows.qkv + (first + row) * rows.stride + key_offset +
                (within < 32U ? key_width + within * 4U : (within - 32U) * 4U);
            key_query[i] = *reinterpret_cast<const float4*>(source);
        }
#pragma unroll
        for (unsigned i = 0; i < ValueQuads; ++i) {
            const auto q = thread + i * Threads, row = q / (Columns / 4U);
            if (q < Chunk * Columns / 4U) {
                // FP32 form: the incumbent address expression (same schedule and register allocation as before Compact).
                if constexpr (Compact)
                    values[i] = *reinterpret_cast<const uint2*>(compact_values + (first + row) * compact_pitch + q % (Columns / 4U) * 4U);
                else
                    values[i] = *reinterpret_cast<const float4*>(rows.qkv + (first + row) * rows.stride + value_offset +
                        q % (Columns / 4U) * 4U);
            }
        }
        if (thread < 2U * Chunk)
            scalar = (thread < Chunk ? rows.beta : rows.gate)[(first + thread % Chunk) * rows.stride + value_head];
    };
    const auto commit = [&](Stage& s) {
#pragma unroll
        for (unsigned i = 0; i < KeyQuads; ++i) {
            const auto q = thread + i * Threads, row = q / 64U, within = q % 64U;
            const auto key = (within % 32U) * 4U;
            auto& target = within < 32U ? s.key[row] : s.query[row];
            const float parts[4] = {key_query[i].x, key_query[i].y, key_query[i].z, key_query[i].w};
#pragma unroll
            for (unsigned c = 0; c < 4U; ++c) target[(key + c) % G][(key + c) / G] = parts[c];
        }
#pragma unroll
        for (unsigned i = 0; i < ValueQuads; ++i) {
            const auto q = thread + i * Threads;
            if (q < Chunk * Columns / 4U) {
                if constexpr (Compact)
                    *reinterpret_cast<float4*>(&s.value[q / (Columns / 4U)][q % (Columns / 4U) * 4U]) = make_float4(
                        gdn_prefill::widen_bf16_low(values[i].x), gdn_prefill::widen_bf16_high(values[i].x),
                        gdn_prefill::widen_bf16_low(values[i].y), gdn_prefill::widen_bf16_high(values[i].y));
                else
                    *reinterpret_cast<float4*>(&s.value[q / (Columns / 4U)][q % (Columns / 4U) * 4U]) = values[i];
            }
        }
        if (thread < Chunk) s.beta[thread] = scalar;
        else if (thread < 2U * Chunk) s.decay[thread - Chunk] = expf(scalar);
    };
    // Narrow key-major accesses stride 512 bytes, versus 4 bytes for value-major.
    // Give each eight-key batch a fresh address dependency so the compiler cannot
    // retain expanded load addresses across the recurrence for the final stores.
    // The tied operand preserves the key residue and emits no device instruction.
    constexpr bool batch_codec = G == 2U && Chunk == 4U && Storage == GdnRecurrentStorage::key_value &&
                                 StateType != RecurrentStateType::f32;
    auto state_sub = sub;
    float retained[K];
#pragma unroll
    for (unsigned j = 0; j < K; ++j) {
        if constexpr (batch_codec) {
            if ((j & 7U) == 0U) asm volatile("" : "+v"(state_sub) : : "memory");
        }
        retained[j] = rstate::Codec<StateType>::load(state[gwin::state_index<Storage>(value_head, state_sub + j * G, column, 128U)]);
    }
    fetch(0U);
    commit(stage[0]);
    __syncthreads();
    for (std::uint32_t first = 0, buffer = 0; first < count; first += Chunk, buffer ^= 1U) {
        const bool more = first + Chunk < count;
        if (more) fetch(first + Chunk);
        // Row pointers advance by constant strides (a multiplied LDS row offset compiles to a 64-bit mad whose
        // undefined high half can alias an in-flight load's register and force a wait for the prefetch).
        const Stage& s = stage[buffer];
        const float* key = s.key[0][sub];
        const float* query = s.query[0][sub];
        const float* value = &s.value[0][local];
        const float* beta = s.beta;
        const float* decay = s.decay;
        float* core = rows.core + first * rows.stride + value_head * 128U + column;
#pragma unroll 1
        for (unsigned r = 0; r < Chunk; ++r) {
            float products[K];
#pragma unroll
            for (unsigned j = 0; j < K; ++j) {
                retained[j] = retained[j] * *decay;
                products[j] = retained[j] * key[j];
            }
            const float delta = (*value - gdn_lane_group_sum<G>(gdn_lane_tree(products))) * *beta;
            // Reload the 64 keys from immutable LDS after the reduction instead
            // of keeping them live alongside the state and query.
            if constexpr (G == 2U) asm volatile("" :: "v"(delta) : "memory");
#pragma unroll
            for (unsigned j = 0; j < K; ++j) {
                retained[j] = __builtin_fmaf(key[j], delta, retained[j]);
                products[j] = retained[j] * query[j];
            }
            const float out = gdn_lane_group_sum<G>(gdn_lane_tree(products));
            if (sub == 0U) *core = out;
            key += G * Shape::pitch; query += G * Shape::pitch; value += Columns; ++beta; ++decay; core += rows.stride;
        }
        if (more) commit(stage[buffer ^ 1U]);
        gdn_lds_barrier();
    }
#pragma unroll
    for (unsigned j = 0; j < K; ++j) {
        if constexpr (batch_codec) {
            if ((j & 7U) == 0U) asm volatile("" : "+v"(state_sub) : : "memory");
        }
        state[gwin::state_index<Storage>(value_head, state_sub + j * G, column, 128U)] = rstate::Codec<StateType>::store(retained[j]);
    }
}
// Gated RMSNorm, one wave per (row, head): lane l holds channels l, l+32, l+64, l+96 (gwin::key_sum tree).
// A8: each 32-channel part is also one dense A8 block of the out projection's input; the wave quantizes it
// (dense_a8_quantize_lane, the quantizer kernel's values) into a8_codes [row][feature] and a8_deltas laid
// out as the projection's 256-row launches read them ([row / 256][block][row % 256]).
template <unsigned Waves, bool A8 = false>
__global__ __launch_bounds__(Waves * 32U)
void gdn_prefill_norm_rows_kernel(GdnPrefillRows rows, std::uint32_t count, std::uint32_t value_heads,
    const void* norm_weights, SmallWeightKind norm_kind, std::uint32_t head_dim, float epsilon, std::int8_t* a8_codes = nullptr,
    float* a8_deltas = nullptr) {
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto item = static_cast<std::uint32_t>(blockIdx.x) * Waves + static_cast<std::uint32_t>(threadIdx.x) / 32U;
    if (item >= count * value_heads) return;
    const std::uint64_t row = item / value_heads, base = row * rows.stride + item % value_heads * head_dim;
    float value[4], square[4];
#pragma unroll
    for (std::uint32_t part = 0; part < 4U; ++part) {
        value[part] = rows.core[base + part * 32U + lane];
        square[part] = value[part] * value[part];
    }
    const float inv = rsqrtf(gwin::key_sum(square) / static_cast<float>(head_dim) + epsilon);
#pragma unroll
    for (std::uint32_t part = 0; part < 4U; ++part) {
        const auto channel = part * 32U + lane;
        const float gate_value = 1.0F / (1.0F + expf(-rows.gate_z(row, item % value_heads * head_dim + channel)));
        const float result = value[part] * inv * load_small(norm_weights, norm_kind, channel) * gate_value;
        rows.core[base + channel] = result;
        if constexpr (A8) {
            constexpr std::uint64_t pitch = q8_rows::kDenseA8WideRows;
            const std::uint64_t width = static_cast<std::uint64_t>(value_heads) * head_dim, feature = item % value_heads * head_dim + channel;
            q8_rows::dense_a8_quantize_lane(result, a8_codes + row * width + feature,
                a8_deltas + row / pitch * (width / 32U * pitch) + feature / 32U * pitch + row % pitch);
        }
    }
}
#include "hip_gdn_prefill_scan.inc"
#include "hip_gdn_qpf2k_prefill.inc"
#include "hip_gdn_fp16_chunk.inc"

// Tile epilogue for the compact FAST chunk route. A column tile is exactly one
// head; the waves use the same four channels per lane as chunk preparation.
struct GdnInputConvTileSite : GdnInputTiled16Site {
    static constexpr unsigned dense_epilogue_rows = gdn_fp16_chunk::projection_tile::rows;
    gdn_fp16_chunk::Scratch scratch;
    std::uint16_t* edges;
    const void* weights;
    SmallWeightKind kind;
    std::uint32_t key_heads;
    float epsilon;

    __device__ bool stages_tile(unsigned col) const { return col < z_offset; }

    template <unsigned Cols>
    __device__ __forceinline__ void stage(std::uint16_t* image, unsigned first, unsigned col0, unsigned count,
        unsigned row, unsigned col, float value) const {
        if (first + row >= count) return;
        const auto bits = float_to_bf16(value);
        if (stages_tile(col0)) image[row * Cols + col] = bits;
        else output[static_cast<std::uint64_t>(first + row) * output_stride + col0 + col - z_offset] = bits;
    }

    template <unsigned Cols, unsigned Threads>
    __device__ __forceinline__ void finish(const std::uint16_t* image, unsigned first, unsigned col0, unsigned count) const {
        gdn_fp16_chunk::projection_conv_tile<Cols, Threads>(image, first, col0, count, scratch, edges, z_offset, weights, kind,
            key_heads, epsilon);
    }
};
// qwen-gdn-fp16-chunk row epilogue: gdn_prefill_norm_rows_kernel's gated RMSNorm expression (and dense A8) for one row
// and head of the chunked core, or with core16 the fused core's CORE16 staging (RNE FP16 of the same normed value, no
// FP32 core row, one overflow count per aligned 8-lane group). z arrives prefetched; weights once per CTA.
struct GdnFp16NormEpilogue {
    static constexpr bool kRows = true;
    static constexpr bool kWaveRows = true; // rows are wave-uniform: scalar address bases (core/wave_uniform.hpp)
    GdnPrefillRows rows;
    const void* norm_weights;
    SmallWeightKind norm_kind;
    std::uint32_t head_dim, value_heads;
    float epsilon;
    std::int8_t* a8_codes;
    float* a8_deltas;
    _Float16* core16;
    std::uint32_t core16_pitch;
    std::uint32_t core16_rows;
    unsigned* core16_overflow;
    __device__ void weights(unsigned lane, float (&w)[4]) const {
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part) w[part] = load_small(norm_weights, norm_kind, part * 32U + lane);
    }
    __device__ void operator()(std::uint64_t row, unsigned head, const float (&value)[4], const float (&z)[4],
        const float (&w)[4]) const {
        const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
        const std::uint64_t base = row * rows.stride + head * head_dim;
        float square[4];
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part) square[part] = value[part] * value[part];
        const float inv = rsqrtf(gwin::key_sum(square) / static_cast<float>(head_dim) + epsilon);
#pragma unroll
        for (std::uint32_t part = 0; part < 4U; ++part) {
            const auto channel = part * 32U + lane;
            const float gate_value = 1.0F / (1.0F + expf(-z[part]));
            const float result = value[part] * inv * w[part] * gate_value;
            if (core16 && row < core16_rows) {
                _Float16* const part16 = strix::core::wave_row(core16, row * core16_pitch + head * head_dim + part * 32U);
                part16[lane] = static_cast<_Float16>(result);
                const auto bad = __ballot(isfinite(result) && !(fabsf(result) <= 65504.0F));
                if (bad != 0ULL && lane % 8U == 0U && ((bad >> lane) & 0xffULL) != 0ULL) atomicAdd(core16_overflow, 1U);
                continue;
            }
            float* const part32 = strix::core::wave_row(rows.core, base + part * 32U);
            part32[lane] = result;
            if (a8_codes) {
                constexpr std::uint64_t pitch = q8_rows::kDenseA8WideRows;
                const std::uint64_t width = static_cast<std::uint64_t>(value_heads) * head_dim, feature = head * head_dim + channel;
                std::int8_t* const part8 = strix::core::wave_row(a8_codes, row * width + head * head_dim + part * 32U);
                q8_rows::dense_a8_quantize_lane(result, part8 + lane,
                    a8_deltas + row / pitch * (width / 32U * pitch) + feature / 32U * pitch + row % pitch);
            }
        }
    }
};
// Quantized out-projection input of whole 256-row launches (the norm kernel writes it; prefill steps of up to
// kGdnFusedA8Rows rows at most kDenseA8MaxWidth wide).
constexpr std::uint32_t kGdnFusedA8Rows = 2048U;
q8_rows::DenseA8Slot gdn_fused_a8_scratch() {
    static unsigned char* const pool = [] {
        void* p = nullptr;
        const std::uint64_t bytes = std::uint64_t{kGdnFusedA8Rows} * q8_rows::kDenseA8MaxWidth +
            std::uint64_t{q8_rows::kDenseA8MaxWidth / 32U} * kGdnFusedA8Rows * 4U;
        if (hipMalloc(&p, bytes) != hipSuccess) throw std::runtime_error("GDN prefill: fused dense A8 scratch allocation failed");
        return static_cast<unsigned char*>(p);
    }();
    return {reinterpret_cast<std::int8_t*>(pool),
        reinterpret_cast<float*>(pool + std::uint64_t{kGdnFusedA8Rows} * q8_rows::kDenseA8MaxWidth)};
}

struct GdnKernelNode {
    const void* function;
    dim3 grid, block;
    std::size_t shared_bytes;
    bool iu4 = false;  // an INT4 node recorded through the q8_rows launch observer (IU4 island variant)
};
using GdnKernelLedger = std::vector<GdnKernelNode>;
// The IU4 island variant (HipGdnIslands::Impl::build) binds a q8_rows INT4 launch observer while it captures. Only then does
// an island emitter take a single-row IU4 detour; without a ledger (eager) the incumbent single_row_copy rule applies.
bool gdn_single_row_detour(const void* weights, std::uint32_t width, std::uint32_t outputs, const void* ledger) noexcept {
    if (!ledger) return q6p::single_row_copy(weights, width, outputs);
    return q8_rows::iu4_launch_observer() != nullptr && q6p::iu4_single_row_copy(weights, width, outputs);
}
std::size_t gdn_iu4_observed_launches() noexcept {
    const auto* observer = q8_rows::iu4_launch_observer();
    return observer ? observer->launches.size() : 0U;
}
// An island detour must have launched exactly one INT4 kernel; it becomes the ledger node of this projection.
void record_gdn_iu4_launch(std::vector<GdnKernelNode>* ledger, std::size_t before) {
    if (!ledger) return;
    const auto* observer = q8_rows::iu4_launch_observer();
    if (!observer || observer->launches.size() != before + 1U)
        throw std::runtime_error("GDN island IU4 detour did not launch exactly one INT4 kernel");
    const auto& launch = observer->launches.back();
    ledger->push_back({launch.function, launch.grid, launch.block, 0, true});
}
struct GdnEmitTarget {
    hipStream_t stream;
    std::uint32_t* graph_status;
    const std::uint64_t* graph_position;
    std::uint64_t context_tokens;
    GdnKernelLedger* ledger;
};
void record_gdn_kernel(GdnKernelLedger* ledger, const void* function, dim3 grid, dim3 block) {
    if (ledger) ledger->push_back({function, grid, block, 0, false});
}
// Returns whether Q/K normalization also ran. Guarded graphs deliberately keep
// its status-publishing grid separate; beta/gate remains unconditional as before.
bool enqueue_decode_prepare(const HipGdnDecodeFuseFixture& v,
    SmallWeightKind conv_kind, SmallWeightKind dt_kind, SmallWeightKind a_kind,
    unsigned head_dim, hipStream_t stream, std::uint32_t* status, GdnKernelLedger* ledger) {
    if (!status && head_dim == kRecurrentThreads) {
        const dim3 grid(2U * v.key_heads + v.value_heads), block(kRecurrentThreads);
        record_gdn_kernel(ledger, reinterpret_cast<const void*>(decode_prepare_kernel), grid, block);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, decode_prepare_kernel, grid, block, 0, stream,
            v.qkv, v.conv_state, v.conv, conv_kind, v.beta, v.gate, v.dt, dt_kind, v.a, a_kind,
            v.key_heads, v.value_heads, head_dim, v.kernel, v.qk_epsilon);
        check_hip(hipGetLastError(), "HIP GDN fused decode preparation launch");
        return true;
    }
    const unsigned channels = (2U * v.key_heads + v.value_heads) * head_dim;
    const dim3 grid((channels + kRecurrentThreads - 1U) / kRecurrentThreads +
        (v.value_heads + kRecurrentThreads - 1U) / kRecurrentThreads), block(kRecurrentThreads);
    record_gdn_kernel(ledger, reinterpret_cast<const void*>(decode_conv_gate_kernel), grid, block);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, decode_conv_gate_kernel, grid, block, 0, stream,
        v.qkv, v.conv_state, v.conv, conv_kind, v.beta, v.gate, v.dt, dt_kind, v.a, a_kind,
        channels, v.value_heads, v.kernel, status);
    check_hip(hipGetLastError(), "HIP GDN fused decode convolution/gate launch");
    return false;
}

template <WeightKind Kind>
void launch_projection(
    const std::uint16_t* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    float* output, hipStream_t stream, GdnKernelLedger* ledger) {
    record_gdn_kernel(ledger, reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<Kind>>),
        dim3(output_width), dim3(kProjectionThreads));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        HIP_KERNEL_NAME(
            core::gemv_tree::rows_kernel<ProjectBf16ToFp32<Kind>>),
        dim3(output_width),
        dim3(kProjectionThreads),
        0,
        stream,
        input,
        reinterpret_cast<const void*>(
            weights.address),
        input_width,
        output_width,
        output);
    check_hip(
        hipGetLastError(),
        "HIP GDN input projection launch");
}

void launch_projection_by_kind(
    WeightKind kind,
    const std::uint16_t* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    float* output, ProjectionMode mode, hipStream_t stream, GdnKernelLedger* ledger) {
    switch (kind) {
    case WeightKind::f32:
        launch_projection<WeightKind::f32>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::f16:
        launch_projection<WeightKind::f16>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::bf16:
        launch_projection<WeightKind::bf16>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::q8_0:
        if (mode == ProjectionMode::prefetch8_wave8 &&
            gdn_single_row_detour(reinterpret_cast<const void*>(weights.address), input_width, output_width, ledger)) {
            // Registered Q6P32 copy (bitwise the prefetch8 wave8 kernel) or single-row IU4 copy: the one-row q8_rows site.
            // Island emitters (ledger) keep the recorded Q8_0 kernel for Q6P32 (same numerics); their IU4 capture records
            // the INT4 node through the launch observer (gdn_single_row_detour).
            GdnInputRowsSite<1> site{};
            site.segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.address), output_width}});
            site.width = input_width; site.outputs = output_width; site.input[0] = input; site.output[0][0] = output;
            const auto before = gdn_iu4_observed_launches();
            q8_rows::launch(site, false, stream);
            check_hip(hipGetLastError(), "HIP GDN Q6P32 input projection launch");
            record_gdn_iu4_launch(ledger, before);
            return;
        }
        if (mode == ProjectionMode::prefetch8_wave8 && !ledger && weights.q8_planes4_address) {
            GdnInputRowsSite<1> site{};
            site.segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.q8_planes4_address), output_width}});
            site.width = input_width; site.outputs = output_width; site.input[0] = input; site.output[0][0] = output;
            q8_rows::launch_planes4_rows(q8_rows::RowsPlanes4Site<GdnInputRowsSite<1>>{site, 1U}, stream);
            check_hip(hipGetLastError(), "HIP GDN planes4 wave8 input projection launch");
            return;
        }
        if (mode == ProjectionMode::prefetch8_wave8) {
            record_gdn_kernel(ledger, reinterpret_cast<const void*>(project_prefetch8_wave8_q8_bf16_to_fp32_kernel), dim3((output_width + 7U) / 8U), dim3(256));
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_bf16_to_fp32_kernel,
                dim3((output_width + 7U) / 8U), dim3(256), 0, stream,
                input, reinterpret_cast<const void*>(weights.address),
                input_width, output_width, output);
            check_hip(hipGetLastError(), "HIP GDN prefetch8 wave8 Q8 input projection launch");
            return;
        }
        if (mode == ProjectionMode::prefetch8) {
            record_gdn_kernel(ledger, reinterpret_cast<const void*>(project_prefetch8_q8_bf16_to_fp32_kernel), dim3(output_width), dim3(32));
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_q8_bf16_to_fp32_kernel,
                dim3(output_width), dim3(32), 0, stream,
                input, reinterpret_cast<const void*>(weights.address),
                input_width, output_width, output);
            check_hip(hipGetLastError(), "HIP GDN prefetch8 Q8 input projection launch");
            return;
        }
        if (mode == ProjectionMode::virtual_stream) {
            record_gdn_kernel(ledger, reinterpret_cast<const void*>(project_virtual_q8_bf16_to_fp32_kernel), dim3(output_width), dim3(32));
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_virtual_q8_bf16_to_fp32_kernel,
                dim3(output_width), dim3(32), 0, stream,
                input, reinterpret_cast<const void*>(weights.address),
                input_width, output_width, output);
            check_hip(hipGetLastError(), "HIP GDN virtual Q8 input projection launch");
            return;
        }
        if (!ledger && weights.q8_planes4_address) {
            using Binding = GdnPlanes4Projection<ProjectBf16ToFp32<WeightKind::q8_0>>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, core::gemv_tree::rows_kernel<Binding>, dim3(output_width),
                dim3(kProjectionThreads), 0, stream, input, reinterpret_cast<const void*>(weights.q8_planes4_address),
                input_width, output_width, output);
            check_hip(hipGetLastError(), "HIP GDN planes4 input projection launch");
            return;
        }
        launch_projection<WeightKind::q8_0>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::iq4_nl:
        launch_projection<WeightKind::iq4_nl>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::iq4_xs:
        launch_projection<WeightKind::iq4_xs>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
#define STRIX_GGML_KIND_CASE(KIND, type) \
    case WeightKind::KIND: \
        launch_projection<WeightKind::KIND>( \
            input, weights, input_width, output_width, output, stream, ledger); \
        return;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
}

template <WeightKind Kind>
void launch_output_projection(
    const float* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    std::uint16_t* output, hipStream_t stream, GdnKernelLedger* ledger) {
    record_gdn_kernel(ledger, reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectFp32ToBf16<Kind>>),
        dim3(output_width), dim3(kProjectionThreads));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        HIP_KERNEL_NAME(
            core::gemv_tree::rows_kernel<ProjectFp32ToBf16<Kind>>),
        dim3(output_width),
        dim3(kProjectionThreads),
        0,
        stream,
        input,
        reinterpret_cast<const void*>(
            weights.address),
        input_width,
        output_width,
        output);
    check_hip(
        hipGetLastError(),
        "HIP GDN output projection launch");
}

void launch_output_by_kind(
    WeightKind kind,
    const float* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    std::uint16_t* output, bool virtual_q8, bool wave8, hipStream_t stream, GdnKernelLedger* ledger) {
    if (wave8) {
        if (!virtual_q8 || kind != WeightKind::q8_0)
            throw std::invalid_argument("wave8 GDN output requires virtual Q8_0 weights");
        q8_weight_projection_organization::validate_fp32_bf16_views(input_width, output_width,
            {reinterpret_cast<std::uintptr_t>(input), static_cast<std::uint64_t>(input_width) * sizeof(float)},
            {weights.address, weights.bytes},
            {reinterpret_cast<std::uintptr_t>(output), static_cast<std::uint64_t>(output_width) * sizeof(std::uint16_t)});
        if (gdn_single_row_detour(reinterpret_cast<const void*>(weights.address), input_width, output_width, ledger)) {
            // Registered Q6P32 copy (bitwise the prefetch8 wave8 kernel) or single-row IU4 copy: the one-row q8_rows site.
            GdnOutputRowsSite<1> site{};
            site.segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.address), output_width}});
            site.width = input_width; site.outputs = output_width; site.input[0] = input; site.output[0] = output;
            const auto before = gdn_iu4_observed_launches();
            q8_rows::launch(site, false, stream);
            check_hip(hipGetLastError(), "HIP GDN Q6P32 output projection launch");
            record_gdn_iu4_launch(ledger, before);
            return;
        }
        if (!ledger && weights.q8_planes4_address) {
            GdnOutputRowsSite<1> site{};
            site.segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.q8_planes4_address), output_width}});
            site.width = input_width; site.outputs = output_width; site.input[0] = input; site.output[0] = output;
            q8_rows::launch_planes4_rows(q8_rows::RowsPlanes4Site<GdnOutputRowsSite<1>>{site, 1U}, stream);
            check_hip(hipGetLastError(), "HIP GDN planes4 wave8 output projection launch");
            return;
        }
        record_gdn_kernel(ledger, reinterpret_cast<const void*>(project_prefetch8_wave8_q8_fp32_to_bf16_kernel), dim3((output_width + 7U) / 8U), dim3(256));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_fp32_to_bf16_kernel, dim3((output_width + 7U) / 8U), dim3(256), 0,
            stream, input, reinterpret_cast<const void*>(weights.address), input_width, output_width, output);
        check_hip(hipGetLastError(), "HIP GDN prefetch8 wave8 Q8 output projection launch");
        return;
    }
    if(virtual_q8) {
        if(kind!=WeightKind::q8_0 || input_width%32U!=0U)
            throw std::invalid_argument("virtual Q8 GDN output requires aligned Q8_0 weights");
        record_gdn_kernel(ledger, reinterpret_cast<const void*>(project_virtual_q8_fp32_to_bf16_kernel), dim3(output_width), dim3(32));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_virtual_q8_fp32_to_bf16_kernel,dim3(output_width),dim3(32),0,
            stream,input,reinterpret_cast<const void*>(weights.address),input_width,output_width,output);
        check_hip(hipGetLastError(),"HIP GDN virtual Q8 output projection launch");return;
    }
    switch (kind) {
    case WeightKind::f32:
        launch_output_projection<WeightKind::f32>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::f16:
        launch_output_projection<WeightKind::f16>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::bf16:
        launch_output_projection<WeightKind::bf16>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::q8_0:
        if (!ledger && weights.q8_planes4_address) {
            using Binding = GdnPlanes4Projection<ProjectFp32ToBf16<WeightKind::q8_0>>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, core::gemv_tree::rows_kernel<Binding>, dim3(output_width),
                dim3(kProjectionThreads), 0, stream, input, reinterpret_cast<const void*>(weights.q8_planes4_address),
                input_width, output_width, output);
            check_hip(hipGetLastError(), "HIP GDN planes4 output projection launch");
            return;
        }
        launch_output_projection<WeightKind::q8_0>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::iq4_nl:
        launch_output_projection<WeightKind::iq4_nl>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
    case WeightKind::iq4_xs:
        launch_output_projection<WeightKind::iq4_xs>(
            input, weights, input_width, output_width, output, stream, ledger);
        return;
#define STRIX_GGML_KIND_CASE(KIND, type) \
    case WeightKind::KIND: \
        launch_output_projection<WeightKind::KIND>( \
            input, weights, input_width, output_width, output, stream, ledger); \
        return;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
}

bool contains(
    std::string_view text,
    std::string_view needle) {
    return text.find(needle) !=
        std::string_view::npos;
}

TensorPair tensor_pair(
    const ExecutionDispatchContext& context,
    std::uint32_t index) {
    if (context.resources == nullptr ||
        context.resources->model_manifest ==
            nullptr) {
        throw std::invalid_argument(
            "HIP GDN requires model manifest resources");
    }
    if (index >=
        context.resources->
            model_manifest->
            tensors.size()) {
        throw std::out_of_range(
            "HIP GDN tensor index exceeds manifest");
    }
    return TensorPair{
        &context.resources->
            model_manifest->
            tensors[index],
        &resolve_dispatch_tensor(
            context,
            index),
    };
}

void assign_unique(
    TensorPair& destination,
    std::uint32_t& count,
    TensorPair candidate) {
    destination =
        candidate;
    ++count;
}

GdnTensors identify_tensors(
    const ExecutionDispatchContext& context,
    const HipGdnLauncherConfig& config) {
    GdnTensors result;
    if(const auto* cached=context.prepared_tensor_views) {
        if(!context.resources) throw std::invalid_argument("prepared GDN roles require retained resources");
        cached->validate_stage_scope(context.resources->distributed_stage,context.step_id);
        cached->validate_source_handles(context.resources->model_manifest,context.resources->model_weights,context.resources->tensor_access);
        const auto& roles=cached->gdn_roles(context.execution_identity,context.step_id);
        result.qkv=tensor_pair(context,roles.qkv);result.z=tensor_pair(context,roles.z);
        result.beta=tensor_pair(context,roles.beta);result.alpha=tensor_pair(context,roles.alpha);
        result.conv=tensor_pair(context,roles.conv);result.dt=tensor_pair(context,roles.dt);
        result.a=tensor_pair(context,roles.a);result.norm=tensor_pair(context,roles.norm);result.out=tensor_pair(context,roles.out);
    } else {
    const auto& recurrent =
        resolve_dispatch_tensor_access(
            context, 0);
    const auto& attention =
        resolve_dispatch_tensor_access(
            context, 1);

    std::uint32_t qkv_count = 0;
    std::uint32_t z_count = 0;
    std::uint32_t beta_count = 0;
    std::uint32_t alpha_count = 0;
    std::uint32_t conv_count = 0;
    std::uint32_t dt_count = 0;
    std::uint32_t a_count = 0;
    std::uint32_t norm_count = 0;
    std::uint32_t out_count = 0;

    for (const auto index :
         attention.tensor_indices) {
        const auto pair =
            tensor_pair(
                context,
                index);
        const auto& tensor =
            *pair.manifest;
        if (tensor.role !=
            TensorRole::attention_projection) {
            continue;
        }
        if (contains(
                tensor.name,
                "attn_qkv")) {
            assign_unique(
                result.qkv,
                qkv_count,
                pair);
        } else if (contains(
                       tensor.name,
                       "attn_gate")) {
            assign_unique(
                result.z,
                z_count,
                pair);
        }
    }

    for (const auto index :
         recurrent.tensor_indices) {
        const auto pair =
            tensor_pair(
                context,
                index);
        const auto& tensor =
            *pair.manifest;
        if (tensor.role !=
            TensorRole::recurrent_state) {
            continue;
        }
        const auto name =
            std::string_view(
                tensor.name);
        if (contains(
                name,
                "ssm_conv1d")) {
            assign_unique(
                result.conv,
                conv_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_beta")) {
            assign_unique(
                result.beta,
                beta_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_alpha")) {
            assign_unique(
                result.alpha,
                alpha_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_dt")) {
            assign_unique(
                result.dt,
                dt_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_norm")) {
            assign_unique(
                result.norm,
                norm_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_out")) {
            assign_unique(
                result.out,
                out_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_a") &&
                   !contains(
                       name,
                       "ssm_alpha")) {
            assign_unique(
                result.a,
                a_count,
                pair);
        } else if (contains(
                       name,
                       "ssm_in")) {
            throw std::invalid_argument(
                "HIP GDN v1 does not support legacy fused ssm_in export");
        }
    }

    if (qkv_count != 1 ||
        z_count != 1 ||
        beta_count != 1 ||
        alpha_count != 1 ||
        conv_count != 1 ||
        dt_count != 1 ||
        a_count != 1 ||
        norm_count != 1 ||
        out_count != 1) {
        throw std::invalid_argument(
            "HIP GDN tensor family is missing or ambiguous");
    }

    }

    const auto hidden =
        config.model.hidden_size;
    const auto key_width =
        config.model.gdn_key_heads *
        config.model.gdn_key_head_dim;
    const auto value_width =
        config.model.gdn_value_heads *
        config.model.gdn_value_head_dim;
    const auto conv_width =
        key_width * 2ULL +
        value_width;

    const auto expect_matrix =
        [&](const TensorPair& pair,
            std::uint64_t input,
            std::uint64_t output,
            const char* name) {
            if (pair.manifest->
                    dimensions.size() < 2 ||
                pair.manifest->
                    dimensions[0] !=
                    input ||
                pair.manifest->
                    dimensions[1] !=
                    output) {
                throw std::invalid_argument(
                    std::string(name) +
                    " GDN tensor geometry mismatch");
            }
        };
    const auto expect_vector =
        [&](const TensorPair& pair,
            std::uint64_t elements,
            const char* name) {
            if (pair.manifest->
                    dimensions.empty() ||
                pair.manifest->
                    dimensions[0] !=
                    elements) {
                throw std::invalid_argument(
                    std::string(name) +
                    " GDN vector geometry mismatch");
            }
        };

    expect_matrix(
        result.qkv,
        hidden,
        conv_width,
        "qkv");
    expect_matrix(
        result.z,
        hidden,
        value_width,
        "z");
    expect_matrix(
        result.beta,
        hidden,
        config.model.gdn_value_heads,
        "beta");
    expect_matrix(
        result.alpha,
        hidden,
        config.model.gdn_value_heads,
        "alpha");
    expect_matrix(
        result.conv,
        config.model.gdn_conv_kernel,
        conv_width,
        "conv");
    expect_vector(
        result.dt,
        config.model.gdn_value_heads,
        "dt");
    expect_vector(
        result.a,
        config.model.gdn_value_heads,
        "A");
    expect_vector(
        result.norm,
        config.model.gdn_value_head_dim,
        "norm");
    expect_matrix(
        result.out,
        value_width,
        hidden,
        "out");

    return result;
}

void validate_projection_tensor(
    const TensorPair& pair,
    std::uint32_t input_width,
    std::uint64_t output_rows,
    const char* name) {
    if (pair.runtime == nullptr ||
        pair.manifest == nullptr ||
        !runtime_tensor_gpu_visible(pair.runtime->storage) ||
        pair.runtime->address == 0) {
        throw std::invalid_argument(
            std::string(name) +
            " GDN projection is not GPU-visible");
    }
    const auto required =
        required_weight_bytes(
            weight_kind(
                pair.manifest->
                    ggml_type),
            input_width,
            output_rows);
    if (pair.runtime->bytes <
        required) {
        throw std::invalid_argument(
            std::string(name) +
            " GDN projection binding is undersized");
    }
}

void validate_small_tensor(
    const TensorPair& pair,
    std::uint64_t elements,
    const char* name) {
    if (pair.runtime == nullptr ||
        pair.manifest == nullptr ||
        !runtime_tensor_gpu_visible(pair.runtime->storage) ||
        pair.runtime->address == 0) {
        throw std::invalid_argument(
            std::string(name) +
            " GDN tensor is not GPU-visible");
    }
    const auto required =
        small_weight_bytes(
            small_weight_kind(
                pair.manifest->
                    ggml_type),
            elements);
    if (pair.runtime->bytes <
        required) {
        throw std::invalid_argument(
            std::string(name) +
            " GDN tensor binding is undersized");
    }
}

Workspace workspace_for(
    const ExecutionBufferAddress& temporary,
    const ModelContract& model) {
    const auto key_width =
        model.gdn_key_heads *
        model.gdn_key_head_dim;
    const auto value_width =
        model.gdn_value_heads *
        model.gdn_value_head_dim;
    const auto conv_width =
        key_width * 2ULL +
        value_width;
    const auto elements =
        conv_width +
        value_width +
        model.gdn_value_heads * 2ULL +
        value_width;

    if (temporary.address == 0 ||
        temporary.bytes <
            elements *
                sizeof(float)) {
        throw std::invalid_argument(
            "HIP GDN temporary workspace is undersized");
    }

    auto* base =
        reinterpret_cast<float*>(
            temporary.address);
    Workspace result;
    result.qkv = base;
    result.z =
        result.qkv +
        conv_width;
    result.beta =
        result.z +
        value_width;
    result.gate =
        result.beta +
        model.gdn_value_heads;
    result.core =
        result.gate +
        model.gdn_value_heads;
    result.elements =
        elements;
    return result;
}

struct PreparedGdnLaunch {
    ExecutionBufferAddress input, output, temporary;
    Workspace workspace;
    GdnTensors tensors;
    SessionStateAddress matrix_state, conv_state;
    std::uint32_t hidden, key_heads, value_heads, head_dim, value_width, conv_width, kernel;
    ProjectionMode projection_mode;
    bool graph_capture;
};

PreparedGdnLaunch prepare_gdn_launch(
    const ExecutionDispatchContext& context, const HipGdnLauncherConfig* config_ptr) {
    if (context.op !=
        SerialOp::gated_delta_net) {
        throw std::invalid_argument(
            "HIP GDN launcher attached to wrong operator");
    }
    if (!context.layer.has_value() ||
        context.reads.size() != 1 ||
        context.writes.size() != 1 ||
        context.temporaries.size() != 1) {
        throw std::invalid_argument(
            "HIP GDN expects layer id, one read/write and one temporary");
    }
    if (context.logical_rows != 1 ||
        context.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP GDN v1 supports only C1 one-row decode");
    }
    if (config_ptr == nullptr) {
        throw std::invalid_argument(
            "HIP GDN requires configuration");
    }

    const auto& config = *config_ptr;
    validate_config(config);

    if (config.recurrent_storage != GdnRecurrentStorage::key_value) {
        if (const auto* scope = current_hip_launch_context(); scope && scope->graph_capture)
            throw std::invalid_argument("GDN recurrent storage supports eager execution only");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check_hip(hipStreamIsCapturing(hip_execution_stream(), &capture), "query GDN recurrent storage capture");
        if (capture != hipStreamCaptureStatusNone && !(capture == hipStreamCaptureStatusActive &&
            dist::lockstep::WindowRecording::owns(hip_execution_stream())))
            throw std::invalid_argument("GDN recurrent storage cannot be captured");
    }
    if (config.recurrent_layout != HipGdnRecurrentLayout::baseline) {
        if (const auto* scope = current_hip_launch_context(); scope && scope->graph_capture)
            throw std::invalid_argument("GDN recurrent LDS layouts support eager execution only");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check_hip(hipStreamIsCapturing(hip_execution_stream(), &capture), "query GDN recurrent LDS capture");
        if (capture != hipStreamCaptureStatusNone && !(capture == hipStreamCaptureStatusActive &&
            dist::lockstep::WindowRecording::owns(hip_execution_stream())))
            throw std::invalid_argument("GDN recurrent LDS layouts cannot be captured");
    }
    if (config.wave8_q8_input_projections || config.wave8_q8_output_projection) {
        if (const auto* scope = current_hip_launch_context(); scope && scope->graph_capture)
            throw std::invalid_argument("wave8 GDN projections support eager execution only");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check_hip(hipStreamIsCapturing(hip_execution_stream(), &capture), "query wave8 GDN capture");
        if (capture != hipStreamCaptureStatusNone && !(capture == hipStreamCaptureStatusActive &&
            dist::lockstep::WindowRecording::owns(hip_execution_stream())))
            throw std::invalid_argument("wave8 GDN projections cannot be captured");
    }

    const auto input =
        resolve_dispatch_read(
            context, 0);
    const auto output =
        resolve_dispatch_write(
            context, 0);
    const auto temporary =
        resolve_dispatch_temporary(
            context, 0);
    const auto workspace =
        workspace_for(
            temporary,
            config.model);
    const auto tensors =
        identify_tensors(
            context,
            config);

    const auto hidden =
        checked_u32(
            config.model.hidden_size,
            "hidden_size");
    const auto key_heads =
        checked_u32(
            config.model.gdn_key_heads,
            "gdn_key_heads");
    const auto value_heads =
        checked_u32(
            config.model.gdn_value_heads,
            "gdn_value_heads");
    const auto head_dim =
        checked_u32(
            config.model.gdn_key_head_dim,
            "gdn_head_dim");
    const auto key_width =
        checked_u32(
            config.model.gdn_key_heads *
                config.model.gdn_key_head_dim,
            "gdn_key_width");
    const auto value_width =
        checked_u32(
            config.model.gdn_value_heads *
                config.model.gdn_value_head_dim,
            "gdn_value_width");
    const auto conv_width =
        checked_u32(
            static_cast<std::uint64_t>(
                key_width) *
                2ULL +
            value_width,
            "gdn_conv_width");
    const auto kernel =
        checked_u32(
            config.model.gdn_conv_kernel,
            "gdn_conv_kernel");

    const auto hidden_bytes =
        static_cast<std::uint64_t>(
            hidden) *
        sizeof(std::uint16_t);
    if (input.bytes <
            hidden_bytes ||
        output.bytes <
            hidden_bytes) {
        throw std::invalid_argument(
            "HIP GDN hidden buffers are undersized");
    }

    validate_projection_tensor(
        tensors.qkv,
        hidden,
        conv_width,
        "qkv");
    validate_projection_tensor(
        tensors.z,
        hidden,
        value_width,
        "z");
    validate_projection_tensor(
        tensors.beta,
        hidden,
        value_heads,
        "beta");
    validate_projection_tensor(
        tensors.alpha,
        hidden,
        value_heads,
        "alpha");
    // Keep the eight-feature dereference proof local to the opt-in path,
    // independently of required_weight_bytes' existing alignment check.
    if (config.prefetch_q8_input_projections && hidden % 32U != 0U &&
        (tensors.qkv.manifest->ggml_type == 8U || tensors.z.manifest->ggml_type == 8U ||
         tensors.beta.manifest->ggml_type == 8U || tensors.alpha.manifest->ggml_type == 8U))
        throw std::invalid_argument("HIP GDN prefetch8 Q8 input width must align to32");
    if (config.wave8_q8_input_projections) {
        const bool dense_covers = config.dense_a8_projections && q8_rows::dense_a8_type(tensors.qkv.manifest->ggml_type) &&
            q8_rows::dense_a8_type(tensors.z.manifest->ggml_type);
        if (!dense_covers && (tensors.qkv.manifest->ggml_type != 8U || tensors.z.manifest->ggml_type != 8U))
            throw std::invalid_argument("wave8 GDN input requires Q8_0 qkv and z weights");
        const auto validate = [&](const TensorPair& tensor, std::uint32_t rows, float* target) {
            if (tensor.manifest->ggml_type != 8U) return;
            q8_weight_projection_organization::validate_views(hidden, rows,
                {input.address, input.bytes}, {tensor.runtime->address, tensor.runtime->bytes},
                {reinterpret_cast<std::uintptr_t>(target), static_cast<std::uint64_t>(rows) * sizeof(float)});
        };
        validate(tensors.qkv, conv_width, workspace.qkv);
        validate(tensors.z, value_width, workspace.z);
        validate(tensors.beta, value_heads, workspace.beta);
        validate(tensors.alpha, value_heads, workspace.gate);
    }
    const auto projection_mode = config.wave8_q8_input_projections ? ProjectionMode::prefetch8_wave8
        : config.prefetch_q8_input_projections ? ProjectionMode::prefetch8
        : config.virtual_q8_input_projections ? ProjectionMode::virtual_stream : ProjectionMode::legacy256;

    validate_projection_tensor(
        tensors.out,
        value_width,
        hidden,
        "out");
    // GSQ-RCO (STRIX_GSQ_Q20_A8=1): a typed ssm_out runs the dense A8 segments, not the virtual/wave8 Q8 forms.
    const bool gsq_out = config.dense_a8_projections && tensors.out.manifest->ggml_type != 8U &&
        q8_rows::dense_a8_type(tensors.out.manifest->ggml_type);
    if(config.virtual_q8_output_projection && !gsq_out &&
        (tensors.out.manifest->ggml_type!=8U || value_width%32U!=0U))
        throw std::invalid_argument("virtual Q8 GDN output requires aligned Q8_0 weights");
    if (config.wave8_q8_output_projection && !gsq_out) {
        const auto core_offset = q8_weight_projection_organization::gdn_output_core_offset_bytes(config.model);
        const auto core_address = reinterpret_cast<std::uintptr_t>(workspace.core);
        const auto core_bytes = static_cast<std::uint64_t>(value_width) * sizeof(float);
        if (core_address < temporary.address || core_address - temporary.address != core_offset ||
            core_offset > temporary.bytes || core_bytes > temporary.bytes - core_offset)
            throw std::invalid_argument("wave8 GDN output core workspace mapping differs");
        q8_weight_projection_organization::validate_fp32_bf16_views(value_width, hidden,
            {core_address, core_bytes}, {tensors.out.runtime->address, tensors.out.runtime->bytes},
            {output.address, output.bytes});
    }
    validate_small_tensor(
        tensors.conv,
        static_cast<std::uint64_t>(
            conv_width) *
            kernel,
        "conv");
    validate_small_tensor(
        tensors.dt,
        value_heads,
        "dt");
    validate_small_tensor(
        tensors.a,
        value_heads,
        "A");
    validate_small_tensor(
        tensors.norm,
        head_dim,
        "norm");

    const auto matrix_state =
        resolve_dispatch_gdn_layer_state(
            context,
            config.model,
            SessionStateComponent::
                recurrent_matrix);
    const auto conv_state =
        resolve_dispatch_gdn_layer_state(
            context,
            config.model,
            SessionStateComponent::
                gdn_convolution);
    if (matrix_state.storage !=
            SessionStateStorage::device ||
        conv_state.storage !=
            SessionStateStorage::device ||
        matrix_state.bytes <
            gdn_matrix_state_bytes_per_layer(
                config.model) ||
        conv_state.bytes <
            gdn_conv_state_bytes_per_layer(
                config.model)) {
        throw std::invalid_argument(
            "HIP GDN persistent state bindings are invalid");
    }

    const auto* storage_layout = context.resources && context.resources->session_state_layout
        ? context.resources->session_state_layout : context.session_state_layout;
    if (!storage_layout || storage_layout->recurrent_storage != config.recurrent_storage)
        throw std::invalid_argument("GDN recurrent storage differs from session layout");

    if (const auto* graph = current_hip_launch_context(); graph && graph->graph_capture) {
        if (!config.enable_device_graph_inputs) {
            throw std::invalid_argument("GDN device graph inputs are not explicitly enabled");
        }
        const auto* layout = context.resources && context.resources->session_state_layout
            ? context.resources->session_state_layout : context.session_state_layout;
        if (!layout || graph->context_tokens != layout->context_tokens ||
            graph->context_tokens > config.model.effective_max_positions()) {
            throw std::invalid_argument("GDN graph context exceeds the model position limit");
        }
        GraphOperatorControlRequest request;
        request.execution_identity = context.execution_identity;
        request.context_tokens = graph->context_tokens;
        request.arguments = graph->arguments;
        request.status = graph->status;
        for (const auto* view : {&input, &output}) {
            request.resources.push_back({view->address, view->bytes, view->allocation_generation, 2});
        }
        request.resources.push_back({temporary.address, temporary.bytes, temporary.allocation_generation, 4});
        request.resources.push_back({matrix_state.address, matrix_state.bytes, matrix_state.allocation_generation, 4});
        request.resources.push_back({conv_state.address, conv_state.bytes, conv_state.allocation_generation, 2});
        for (const auto* tensor : {&tensors.qkv, &tensors.z, &tensors.beta, &tensors.alpha,
                                  &tensors.conv, &tensors.dt, &tensors.a, &tensors.norm, &tensors.out}) {
            request.resources.push_back({tensor->runtime->address, tensor->runtime->bytes,
                tensor->runtime->allocation_generation, tensor->manifest->ggml_type == 0 ? 4U : 2U});
        }
        (void)prepare_graph_operator_control(request);
    }
    return {input, output, temporary, workspace, tensors, matrix_state, conv_state,
            hidden, key_heads, value_heads, head_dim, value_width, conv_width, kernel,
            projection_mode, current_hip_launch_context() && current_hip_launch_context()->graph_capture};
}

void preflight_gdn(const ExecutionDispatchContext& context, void* user_data) {
    static_cast<void>(prepare_gdn_launch(context, static_cast<const HipGdnLauncherConfig*>(user_data)));
}

template <GdnRecurrentStorage Storage = GdnRecurrentStorage::key_value>
void emit_gdn_recurrent_layout(const PreparedGdnLaunch& row, HipGdnRecurrentLayout layout,
    const GdnEmitTarget& target) {
    const auto grid = dim3(row.value_heads * (row.head_dim / kValueTile));
    const auto block = dim3(kRecurrentThreads);
#define STRIX_GDN_RECURRENT_LAYOUT(kernel) \
    record_gdn_kernel(target.ledger, reinterpret_cast<const void*>(kernel), grid, block); \
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel), grid, block, 0, target.stream, \
        row.workspace.qkv, row.workspace.beta, row.workspace.gate, \
        reinterpret_cast<float*>(row.matrix_state.address), row.workspace.core, \
        row.key_heads, row.value_heads, row.head_dim, target.graph_status)
    switch (layout) {
    case HipGdnRecurrentLayout::baseline:
    case HipGdnRecurrentLayout::stride32:
        STRIX_GDN_RECURRENT_LAYOUT(HIP_KERNEL_NAME(recurrent_storage_kernel<gdn_recurrent_layout_diagnostic::Layout::stride32, Storage>));
        break;
    case HipGdnRecurrentLayout::stride33:
        STRIX_GDN_RECURRENT_LAYOUT(HIP_KERNEL_NAME(recurrent_storage_kernel<gdn_recurrent_layout_diagnostic::Layout::stride33, Storage>));
        break;
    case HipGdnRecurrentLayout::transposed:
        STRIX_GDN_RECURRENT_LAYOUT(HIP_KERNEL_NAME(recurrent_storage_kernel<gdn_recurrent_layout_diagnostic::Layout::transposed, Storage>));
        break;
    default:
        throw std::invalid_argument("GDN recurrent LDS candidate is invalid");
    }
#undef STRIX_GDN_RECURRENT_LAYOUT
    check_hip(hipGetLastError(), "HIP GDN recurrent LDS layout launch");
}

// Only the input source changes. Keep the direct wave8 output count and weight prefetch depth.
struct GdnStagedInput : GdnInputRowsSite<1U> {
    static constexpr unsigned outs = 1U, prefetch = 1U;
    static constexpr bool stage_single_row = true;
};

bool gdn_stage_input(const PreparedGdnLaunch& prepared) {
    static const bool enabled = envcfg::flag("STRIX_GDN_WAVE8_REUSE", false);
    return enabled && gdn::r1_stage_input(prepared.hidden, prepared.input.address,
        q8_rows::kStageBytes, prepared.graph_capture);
}

// R1 input projections in one q8_rows launch (the rows contract of the window and prompt sites, so R1 rows
// match them). Dense A8 (a8): every Q8_0 / GSQ matrix of qkv, z, beta, alpha. Exact (!a8): the four Q8_0
// matrices of an all-Q8_0 layer; each output keeps the leaves, FMA chain, tree and BF16-rounded store of
// project_prefetch8_wave8_q8_bf16_to_fp32_kernel, so only the launch count changes (4 -> 1).
void launch_gdn_r1_inputs(const PreparedGdnLaunch& prepared, bool a8, hipStream_t stream) {
    GdnInputRowsSite<1U> in{};
    std::array<std::uintptr_t, q8_rows::kMaxSegments> planes4{};
    const auto add = [&](const TensorPair& tensor, std::uint32_t outputs, float* target) {
        if (a8 ? !q8_rows::dense_a8_type(tensor.manifest->ggml_type) : weight_kind(tensor.manifest->ggml_type) != WeightKind::q8_0)
            return;
        const auto m = in.segments.count++;
        in.segments.types[m] = q8_rows::segment_type(tensor.manifest->ggml_type);
        in.segments.weights[m] = reinterpret_cast<const unsigned char*>(tensor.runtime->address);
        planes4[m] = tensor.runtime->q8_planes4_address;
        in.segments.first[m + 1U] = in.segments.first[m] + outputs;
        in.output[m][0] = target;
    };
    const auto& tensors = prepared.tensors;
    add(tensors.qkv, prepared.conv_width, prepared.workspace.qkv);
    add(tensors.z, prepared.value_width, prepared.workspace.z);
    add(tensors.beta, prepared.value_heads, prepared.workspace.beta);
    add(tensors.alpha, prepared.value_heads, prepared.workspace.gate);
    if (!in.segments.count) return;
    in.input[0] = reinterpret_cast<const void*>(prepared.input.address);
    in.width = prepared.hidden; in.outputs = in.segments.first[in.segments.count];
    if (auto* pair = dist::lockstep::column_execution(stream))
        launch_gdn_head_slice(in, prepared.key_heads * prepared.head_dim, *pair);
    else if (!a8 && gdn_stage_input(prepared))
        q8_rows::launch_resident_q8_rows(GdnStagedInput{in}, planes4, false, stream);
    else q8_rows::launch_resident_q8_rows(in, planes4, a8, stream);
    check_hip(hipGetLastError(), a8 ? "HIP GDN dense A8 input projection launch" : "HIP GDN R1 input projection rows launch");
}

// Exact R1 input rows: admission in include/strix/gdn_r1_input_rows.hpp (STRIX_GDN_R1_INPUT_ROWS, unset = on).
bool gdn_r1_input_rows(const PreparedGdnLaunch& prepared, const HipGdnLauncherConfig& config, const GdnEmitTarget& target) {
    static const bool enabled = env_flag_default_on("STRIX_GDN_R1_INPUT_ROWS");
    static const bool allow_qkv_z = [] {
        const char* mode = envcfg::lookup_unrecorded("STRIX_GDN_R1_INPUT_ROWS");
        return mode && std::string_view(mode) == "qkvz";
    }();
    const auto& t = prepared.tensors;
    const auto q8 = [](const TensorPair& tensor) { return weight_kind(tensor.manifest->ggml_type) == WeightKind::q8_0; };
    return gdn::r1_input_rows({.enabled = enabled, .island_ledger = target.ledger != nullptr,
        .dense_trellis = config.dense_trellis_projections,
        .row_form = prepared.projection_mode == ProjectionMode::prefetch8_wave8,
        .lossy_registration = q6p::registered_count() != 0U || q6p::iu4::count() != 0U || q6p::iu4::tap_active(),
        .hidden = prepared.hidden, .q8_0 = {q8(t.qkv), q8(t.z), q8(t.beta), q8(t.alpha)},
        .allow_qkv_z = allow_qkv_z || gdn_stage_input(prepared)});
}

void emit_gdn_sequence(const PreparedGdnLaunch& prepared, const HipGdnLauncherConfig& config,
    const GdnEmitTarget& target) {
    const auto& input = prepared.input; const auto& output = prepared.output;
    const auto& workspace = prepared.workspace; const auto& tensors = prepared.tensors;
    const auto& matrix_state = prepared.matrix_state; const auto& conv_state = prepared.conv_state;
    const auto hidden = prepared.hidden, key_heads = prepared.key_heads, value_heads = prepared.value_heads;
    const auto head_dim = prepared.head_dim, value_width = prepared.value_width, conv_width = prepared.conv_width;
    const auto kernel = prepared.kernel;
    const auto projection_mode = prepared.projection_mode;
    const auto* hidden_input = reinterpret_cast<const std::uint16_t*>(input.address);
    if (prepared.graph_capture && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_position, dim3(1), dim3(1), 0, target.stream,
            target.graph_position, target.context_tokens, target.graph_status);
        check_hip(hipGetLastError(), "HIP GDN device position validation");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_input, dim3(32), dim3(kProjectionThreads), 0, target.stream,
            hidden_input, hidden, target.graph_status, 4U);
        check_hip(hipGetLastError(), "HIP GDN finite input validation");
    }

    auto* pair = dist::lockstep::column_execution(target.stream);
    const bool dense = config.dense_a8_projections;
    if (pair) {
        if (dense || target.ledger || config.dense_trellis_projections ||
            config.model.recurrent_state != RecurrentStateType::f32 ||
            config.recurrent_layout != HipGdnRecurrentLayout::baseline ||
            config.recurrent_storage != GdnRecurrentStorage::key_value ||
            !gdn_step_wave<RecurrentStateType::f32>(head_dim) || key_heads % 2U || value_heads != key_heads * 2U ||
            tensors.qkv.manifest->ggml_type != 8U || tensors.z.manifest->ggml_type != 8U ||
            tensors.out.manifest->ggml_type != 8U || tensors.beta.manifest->ggml_type != tensors.alpha.manifest->ggml_type)
            throw std::invalid_argument("unsupported GDN decode head partition");
        // R1 validation covers the full arena. Define the unowned inputs
        // before the elementwise conv and the inactive recurrent outputs.
        check_hip(hipMemsetAsync(workspace.qkv, 0,
            (conv_width + 2ULL * value_width + 2ULL * value_heads) * sizeof(float), target.stream),
            "initialize partitioned GDN validation rows");
    }
    if (dense) {
        if (prepared.graph_capture || target.ledger || target.graph_status)
            throw std::invalid_argument("HIP GDN dense A8 projections run eager outside islands and graphs");
        launch_gdn_r1_inputs(prepared, true, target.stream);
    }
    // Exact R1 rows: the Q8_0 segments share one launch; mixed gate formats retain their individual launches.
    const bool rows = pair || (!dense && gdn_r1_input_rows(prepared, config, target));
    if (rows) launch_gdn_r1_inputs(prepared, false, target.stream);
    // Under dense A8 the Q8_0 (and GSQ dense) matrices ran above; other formats keep their R1 kernels.
    const auto keep = [&](const TensorPair& tensor) {
        if (rows) return weight_kind(tensor.manifest->ggml_type) != WeightKind::q8_0;
        return !dense || !q8_rows::dense_a8_type(tensor.manifest->ggml_type);
    };
    if (keep(tensors.qkv)) launch_projection_by_kind(
        weight_kind(
            tensors.qkv.manifest->
                ggml_type),
        hidden_input,
        *tensors.qkv.runtime,
        hidden,
        conv_width,
        workspace.qkv, projection_mode, target.stream, target.ledger);
    if (keep(tensors.z)) launch_projection_by_kind(
        weight_kind(
            tensors.z.manifest->
                ggml_type),
        hidden_input,
        *tensors.z.runtime,
        hidden,
        value_width,
        workspace.z, projection_mode, target.stream, target.ledger);
    if (keep(tensors.beta)) launch_projection_by_kind(
        weight_kind(
            tensors.beta.manifest->
                ggml_type),
        hidden_input,
        *tensors.beta.runtime,
        hidden,
        value_heads,
        workspace.beta, projection_mode, target.stream, target.ledger);
    if (keep(tensors.alpha)) launch_projection_by_kind(
        weight_kind(
            tensors.alpha.manifest->
                ggml_type),
        hidden_input,
        *tensors.alpha.runtime,
        hidden,
        value_heads,
        workspace.gate, projection_mode, target.stream, target.ledger);

    if (target.graph_status != nullptr && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0,
            target.stream, workspace.qkv,
            static_cast<std::uint64_t>(conv_width) + value_width + value_heads * 2ULL, target.graph_status);
        check_hip(hipGetLastError(), "HIP GDN finite projection validation");
    }
    const bool decode_fuse = qpf2k::decode_fuse_enabled();
    bool normalized = false;
    if (decode_fuse) {
        HipGdnDecodeFuseFixture v{};
        v.qkv = workspace.qkv; v.beta = workspace.beta; v.gate = workspace.gate;
        v.conv_state = reinterpret_cast<std::uint16_t*>(conv_state.address);
        v.conv = reinterpret_cast<const void*>(tensors.conv.runtime->address);
        v.dt = reinterpret_cast<const void*>(tensors.dt.runtime->address);
        v.a = reinterpret_cast<const void*>(tensors.a.runtime->address);
        v.key_heads = key_heads; v.value_heads = value_heads; v.kernel = kernel;
        v.qk_epsilon = config.model.gdn_qk_l2_epsilon;
        normalized = enqueue_decode_prepare(v, small_weight_kind(tensors.conv.manifest->ggml_type),
            small_weight_kind(tensors.dt.manifest->ggml_type), small_weight_kind(tensors.a.manifest->ggml_type),
            head_dim, target.stream, target.graph_status, target.ledger);
    } else {
        const auto conv_blocks =
            (conv_width +
             kProjectionThreads - 1U) /
            kProjectionThreads;
        record_gdn_kernel(target.ledger, reinterpret_cast<const void*>(conv_update_kernel),
            dim3(conv_blocks), dim3(kProjectionThreads));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
            conv_update_kernel,
            dim3(conv_blocks),
            dim3(kProjectionThreads),
            0,
            target.stream,
            workspace.qkv,
            reinterpret_cast<
                std::uint16_t*>(
                    conv_state.address),
            reinterpret_cast<const void*>(
                tensors.conv.runtime->
                    address),
            small_weight_kind(
                tensors.conv.manifest->
                    ggml_type),
            conv_width,
            kernel, target.graph_status);
        check_hip(
            hipGetLastError(),
            "HIP GDN causal convolution launch");

        const auto parameter_blocks =
            (value_heads +
             kProjectionThreads - 1U) /
            kProjectionThreads;
        record_gdn_kernel(target.ledger, reinterpret_cast<const void*>(transform_beta_gate_kernel),
            dim3(parameter_blocks), dim3(kProjectionThreads));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
            transform_beta_gate_kernel,
            dim3(parameter_blocks),
            dim3(kProjectionThreads),
            0,
            target.stream,
            workspace.beta,
            workspace.gate,
            reinterpret_cast<const void*>(
                tensors.dt.runtime->
                    address),
            small_weight_kind(
                tensors.dt.manifest->
                    ggml_type),
            reinterpret_cast<const void*>(
                tensors.a.runtime->
                    address),
            small_weight_kind(
                tensors.a.manifest->
                    ggml_type),
            value_heads);
        check_hip(
            hipGetLastError(),
            "HIP GDN beta/gate transform launch");

    }
    if (!normalized) {
        record_gdn_kernel(target.ledger, reinterpret_cast<const void*>(normalize_qk_kernel),
            dim3(key_heads * 2U), dim3(kRecurrentThreads));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
            normalize_qk_kernel,
            dim3(key_heads * 2U),
            dim3(kRecurrentThreads),
            0,
            target.stream,
            workspace.qkv,
            key_heads,
            head_dim,
            config.model.
                gdn_qk_l2_epsilon, target.graph_status);
        check_hip(
            hipGetLastError(),
            "HIP GDN q/k normalization launch");
    }

    if (target.graph_status != nullptr && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0,
            target.stream, workspace.qkv,
            static_cast<std::uint64_t>(conv_width) + value_width + value_heads * 2ULL, target.graph_status);
        check_hip(hipGetLastError(), "HIP GDN finite recurrent input validation");
    }
    const auto tiles =
        head_dim /
        kValueTile;
    if (config.recurrent_layout == HipGdnRecurrentLayout::baseline &&
        config.recurrent_storage == GdnRecurrentStorage::key_value) {
        with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
        constexpr RecurrentStateType S = decltype(state_type)::value;
        record_gdn_kernel(target.ledger, gdn_step_symbol<S>(head_dim),
            dim3(value_heads * tiles), dim3(kRecurrentThreads));
        if (pair) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(ops::recur::gated_delta_step_wave_kernel<RecurrentStateType::f32, GdnLocalGate>),
                dim3(value_heads / 2U * tiles), dim3(kRecurrentThreads), 0, target.stream, workspace.qkv, workspace.beta,
                workspace.gate, reinterpret_cast<float*>(matrix_state.address), workspace.core, key_heads, value_heads,
                head_dim, target.graph_status, (GdnLocalGate{{}, pair->routed.rank}));
        } else if (gdn_step_wave<S>(head_dim))
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(ops::recur::gated_delta_step_wave_kernel<RecurrentStateType::f32, ops::recur::ScalarGate>), dim3(value_heads * tiles), dim3(kRecurrentThreads), 0,
                target.stream, workspace.qkv, workspace.beta, workspace.gate, reinterpret_cast<float*>(matrix_state.address),
                workspace.core, key_heads, value_heads, head_dim, target.graph_status, ops::recur::ScalarGate{});
        else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
            recurrent_step_kernel<S>,
            dim3(value_heads * tiles),
            dim3(kRecurrentThreads),
            0,
            target.stream,
            workspace.qkv,
            workspace.beta,
            workspace.gate,
            reinterpret_cast<float*>(
                matrix_state.address),
            workspace.core,
            key_heads,
            value_heads,
            head_dim, target.graph_status);
        });
        check_hip(
            hipGetLastError(),
            "HIP GDN recurrent update launch");
    } else {
        refuse_non_f32_state(config, "gdn recurrent layout / value-key storage");
        if (config.recurrent_storage == GdnRecurrentStorage::value_key)
            emit_gdn_recurrent_layout<GdnRecurrentStorage::value_key>(prepared, config.recurrent_layout, target);
        else
            emit_gdn_recurrent_layout(prepared, config.recurrent_layout, target);
    }
    if (target.graph_status != nullptr && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0,
            target.stream, workspace.core, value_width, target.graph_status);
        check_hip(hipGetLastError(), "HIP GDN finite recurrent output validation");
    }

    record_gdn_kernel(target.ledger, reinterpret_cast<const void*>(gated_rms_norm_kernel),
        dim3(value_heads), dim3(kRecurrentThreads));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        gated_rms_norm_kernel,
        dim3(value_heads),
        dim3(kRecurrentThreads),
        0,
        target.stream,
        workspace.core,
        workspace.z,
        reinterpret_cast<const void*>(
            tensors.norm.runtime->
                address),
        small_weight_kind(
            tensors.norm.manifest->
                ggml_type),
        value_heads,
        head_dim,
        config.model.
            rms_norm_epsilon, target.graph_status);
    check_hip(
        hipGetLastError(),
        "HIP GDN gated RMSNorm launch");

    if (pair && pair->project_output) {
        dist::lockstep::OutputProjection projection{reinterpret_cast<const void*>(tensors.out.runtime->address),
            1U, 2U, value_width, hidden};
        projection.input[0] = workspace.core;
        projection.output[0] = reinterpret_cast<std::uint16_t*>(output.address);
        pair->project_output(projection);
    } else if (!pair && !keep(tensors.out)) {
        GdnOutputRowsSite<1U> out{};
        out.segments = q8_rows::segments({{reinterpret_cast<const void*>(tensors.out.runtime->address), hidden}});
        out.segments.types[0] = q8_rows::segment_type(tensors.out.manifest->ggml_type);
        out.width = value_width; out.outputs = hidden;
        out.input[0] = workspace.core;
        out.output[0] = reinterpret_cast<std::uint16_t*>(output.address);
        q8_rows::launch_resident_q8_rows(out, {tensors.out.runtime->q8_planes4_address}, true, target.stream);
        check_hip(hipGetLastError(), "HIP GDN dense A8 output projection launch");
    } else {
        if (pair) dist::lockstep::gather_heads(*pair, {&workspace.core, 1U}, 2U, key_heads * head_dim);
        launch_output_by_kind(weight_kind(tensors.out.manifest->ggml_type), workspace.core,
            *tensors.out.runtime, value_width, hidden, reinterpret_cast<std::uint16_t*>(output.address),
            config.virtual_q8_output_projection, config.wave8_q8_output_projection, target.stream, target.ledger);
    }
    if (target.graph_status != nullptr && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_input, dim3(32), dim3(kProjectionThreads), 0,
            target.stream, reinterpret_cast<const std::uint16_t*>(output.address), hidden,
            target.graph_status, 8U);
        check_hip(hipGetLastError(), "HIP GDN finite final output validation");
    }
}

void launch_gdn(const ExecutionDispatchContext& context, void* user_data) {
    const auto prepared = prepare_gdn_launch(context, static_cast<const HipGdnLauncherConfig*>(user_data));
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(static_cast<const HipGdnLauncherConfig*>(user_data)->dense_trellis_projections);
#endif
    const auto* graph = current_hip_launch_context();
    emit_gdn_sequence(prepared, *static_cast<const HipGdnLauncherConfig*>(user_data),
        {hip_execution_stream(), hip_graph_status(), hip_graph_position(),
         graph ? graph->context_tokens : 0, nullptr});
}

bool has_gdn_recurrent_layout_marker(std::string_view id) noexcept {
    return id.find(".lds32-v1") != std::string_view::npos ||
        id.find(".lds33-v1") != std::string_view::npos ||
        id.find(".lds-transposed-v1") != std::string_view::npos;
}

using hip_gdn_identity::kernel_id;
using hip_gdn_identity::implementation_identity;

// R2 consumes the same complete pure host admission as the R1 factory.
using GdnKnownWindowRow = PreparedGdnLaunch;
enum class Format { all_q8, q8_large_f32_gates };

void launch_gdn_known_window_core(const GdnKnownWindowRow& row,
    const HipGdnLauncherConfig& config) {
    const auto& workspace = row.workspace; const auto& tensors = row.tensors;
    const auto& matrix_state = row.matrix_state; const auto& conv_state = row.conv_state;
    const auto key_heads = row.key_heads, value_heads = row.value_heads, head_dim = row.head_dim;
    const auto value_width = row.value_width, conv_width = row.conv_width, kernel = row.kernel;
    const auto conv_blocks =
        (conv_width +
         kProjectionThreads - 1U) /
        kProjectionThreads;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        conv_update_kernel,
        dim3(conv_blocks),
        dim3(kProjectionThreads),
        0,
        hip_execution_stream(),
        workspace.qkv,
        reinterpret_cast<
            std::uint16_t*>(
                conv_state.address),
        reinterpret_cast<const void*>(
            tensors.conv.runtime->
                address),
        small_weight_kind(
            tensors.conv.manifest->
                ggml_type),
        conv_width,
        kernel, hip_graph_status());
    check_hip(
        hipGetLastError(),
        "HIP GDN causal convolution launch");

    const auto parameter_blocks =
        (value_heads +
         kProjectionThreads - 1U) /
        kProjectionThreads;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        transform_beta_gate_kernel,
        dim3(parameter_blocks),
        dim3(kProjectionThreads),
        0,
        hip_execution_stream(),
        workspace.beta,
        workspace.gate,
        reinterpret_cast<const void*>(
            tensors.dt.runtime->
                address),
        small_weight_kind(
            tensors.dt.manifest->
                ggml_type),
        reinterpret_cast<const void*>(
            tensors.a.runtime->
                address),
        small_weight_kind(
            tensors.a.manifest->
                ggml_type),
        value_heads);
    check_hip(
        hipGetLastError(),
        "HIP GDN beta/gate transform launch");

    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        normalize_qk_kernel,
        dim3(key_heads * 2U),
        dim3(kRecurrentThreads),
        0,
        hip_execution_stream(),
        workspace.qkv,
        key_heads,
        head_dim,
        config.model.
            gdn_qk_l2_epsilon, hip_graph_status());
    check_hip(
        hipGetLastError(),
        "HIP GDN q/k normalization launch");

    if (hip_graph_status() != nullptr && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0,
            hip_execution_stream(), workspace.qkv,
            static_cast<std::uint64_t>(conv_width) + value_width + value_heads * 2ULL, hip_graph_status());
        check_hip(hipGetLastError(), "HIP GDN finite recurrent input validation");
    }
    const auto tiles =
        head_dim /
        kValueTile;
    with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
    constexpr RecurrentStateType S = decltype(state_type)::value;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        recurrent_step_kernel<S>,
        dim3(value_heads * tiles),
        dim3(kRecurrentThreads),
        0,
        hip_execution_stream(),
        workspace.qkv,
        workspace.beta,
        workspace.gate,
        reinterpret_cast<float*>(
            matrix_state.address),
        workspace.core,
        key_heads,
        value_heads,
        head_dim, hip_graph_status());
    });
    check_hip(
        hipGetLastError(),
        "HIP GDN recurrent update launch");
    if (hip_graph_status() != nullptr && verify_graph_invariants()) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0,
            hip_execution_stream(), workspace.core, value_width, hip_graph_status());
        check_hip(hipGetLastError(), "HIP GDN finite recurrent output validation");
    }

    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        gated_rms_norm_kernel,
        dim3(value_heads),
        dim3(kRecurrentThreads),
        0,
        hip_execution_stream(),
        workspace.core,
        workspace.z,
        reinterpret_cast<const void*>(
            tensors.norm.runtime->
                address),
        small_weight_kind(
            tensors.norm.manifest->
                ggml_type),
        value_heads,
        head_dim,
        config.model.
            rms_norm_epsilon, hip_graph_status());
    check_hip(
        hipGetLastError(),
        "HIP GDN gated RMSNorm launch");

}


struct GdnKnownWindowRange { std::uintptr_t address; std::uint64_t bytes; };
void validate_gdn_known_window_range(GdnKnownWindowRange view, std::uint64_t alignment) {
    if (!view.address || view.address % alignment || !view.bytes ||
        view.bytes > std::numeric_limits<std::uintptr_t>::max() - view.address)
        throw std::invalid_argument("GDN known-window owner alignment or extent is invalid");
}
void require_gdn_known_window_disjoint(GdnKnownWindowRange a, GdnKnownWindowRange b) {
    if (a.address < b.address + b.bytes && b.address < a.address + a.bytes)
        throw std::invalid_argument("GDN known-window writable or row views alias");
}
std::array<GdnKnownWindowRow, 2> prepare_gdn_known_window_rows(
    std::span<const ExecutionDispatchContext, 2> rows, const HipGdnLauncherConfig& config,
    Format format) {
    validate_config(config);
    if (config.recurrent_layout != HipGdnRecurrentLayout::baseline)
        throw std::invalid_argument("GDN known-window R2 requires the baseline recurrent LDS layout");
    if (config.recurrent_storage != GdnRecurrentStorage::key_value)
        throw std::invalid_argument("GDN known-window R2 requires key-value recurrent storage");
    const auto& model = config.model;
    if (!config.virtual_q8_input_projections || !config.prefetch_q8_input_projections ||
        !config.wave8_q8_input_projections || !config.virtual_q8_output_projection ||
        !config.wave8_q8_output_projection || config.enable_device_graph_inputs ||
        !model.validate().empty() || model.hidden_size % 256U != 0U || !model.gdn_key_heads ||
        model.gdn_value_heads % model.gdn_key_heads != 0U ||
        !GdnHeadDims::admits(model.gdn_key_head_dim, model.gdn_value_head_dim, model.gdn_conv_kernel))
        // Row kernels take the contract geometry at runtime (gdn_row_span_shape, wide rows); head dims and conv taps are the
        // compiled trait's (GdnHeadDims).
        throw std::invalid_argument("GDN known-window R2 requires wave8 Q8 input and output inside the row-kernel envelope");
    const auto* scope = current_hip_launch_context();
    if (!scope || scope->graph_capture || !hip_execution_stream() || hip_graph_status() || hip_graph_position())
        throw std::invalid_argument("GDN known-window R2 requires one owned eager stream");
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(hip_execution_stream(), &capture), "query GDN known-window R2 capture");
    if (capture != hipStreamCaptureStatusNone && !(capture == hipStreamCaptureStatusActive &&
        dist::lockstep::WindowRecording::owns(hip_execution_stream())))
        throw std::invalid_argument("GDN known-window R2 cannot be captured");
    ExecutionBindingRequest selected;
    const auto expected_kernel = kernel_id(selected, config);
    const auto states = PersistentState::recurrent_matrix | PersistentState::convolution_history;
    for (const auto& context : rows) {
        if (!context.execution_identity || !context.arena || !context.resources || !context.resources->scratch ||
            (context.memory && context.memory != context.resources->scratch) ||
            context.prepared_tensor_views || context.prepared_arena_views ||
            !context.resources->session_state_layout || !context.resources->session_state_memory ||
            (context.session_state_layout && context.session_state_layout != context.resources->session_state_layout) ||
            (context.session_state_memory && context.session_state_memory != context.resources->session_state_memory))
            throw std::invalid_argument("GDN known-window R2 requires its current window resource bindings");
        validate_execution_memory_binding(context.execution_identity, *context.arena, *context.resources->scratch);
        if (!context.kernel_id || *context.kernel_id != expected_kernel ||
            context.reads_state != states || context.writes_state != states)
            throw std::invalid_argument("GDN known-window R2 selected serial variant or state flags differ");
        if (context.position >= context.resources->session_state_layout->context_tokens ||
            context.position >= model.effective_max_positions())
            throw std::invalid_argument("GDN known-window R2 position exceeds capacity");
        // Validate whole supplied scratch views before workspace pointer arithmetic.
        if (context.reads.size() != 1U || context.writes.size() != 1U || context.temporaries.size() != 1U)
            throw std::invalid_argument("GDN known-window R2 requires exact row IO");
        for (const auto view : {resolve_dispatch_read(context, 0), resolve_dispatch_write(context, 0),
                               resolve_dispatch_temporary(context, 0)}) {
            validate_gdn_known_window_range({view.address, view.bytes}, 16U);
            const auto& owner = *context.resources->scratch;
            if (view.address < owner.arena_base || view.address - owner.arena_base > owner.arena_bytes ||
                view.bytes > owner.arena_bytes - (view.address - owner.arena_base))
                throw std::invalid_argument("GDN known-window row view exceeds its physical owner");
        }
    }
    const auto& a = rows[0]; const auto& b = rows[1];
    if (a.execution_identity != b.execution_identity || a.step_id != b.step_id || a.op != b.op || a.layer != b.layer ||
        a.reads[0] != b.reads[0] || a.writes[0] != b.writes[0] || a.temporaries[0] != b.temporaries[0] ||
        a.resources->scratch != b.resources->scratch ||
        a.resources->model_manifest != b.resources->model_manifest ||
        a.resources->model_weights != b.resources->model_weights || a.resources->tensor_access != b.resources->tensor_access ||
        a.resources->session_state_layout != b.resources->session_state_layout ||
        a.resources->session_state_memory != b.resources->session_state_memory ||
        a.position == std::numeric_limits<std::uint64_t>::max() || b.position != a.position + 1U)
        throw std::invalid_argument("GDN known-window R2 rows do not share one ordered execution");
    // Every incumbent row-level deep check completes before any kernel submission.
    std::array<GdnKnownWindowRow, 2> result{
        prepare_gdn_launch(a, &config), prepare_gdn_launch(b, &config)};
    const auto same_state = [](const SessionStateAddress& x, const SessionStateAddress& y) {
        return x.component == y.component && x.storage == y.storage && x.address == y.address &&
            x.bytes == y.bytes && x.allocation_generation == y.allocation_generation && x.provisional == y.provisional;
    };
    if (!same_state(result[0].matrix_state, result[1].matrix_state) ||
        !same_state(result[0].conv_state, result[1].conv_state))
        throw std::invalid_argument("GDN known-window R2 causal states differ between rows");
    const std::array<TensorPair GdnTensors::*, 9> members{
        &GdnTensors::qkv, &GdnTensors::z, &GdnTensors::beta, &GdnTensors::alpha, &GdnTensors::conv,
        &GdnTensors::dt, &GdnTensors::a, &GdnTensors::norm, &GdnTensors::out};
    std::array<GdnKnownWindowRange, 11> readonly{};
    readonly[0] = {result[0].input.address, result[0].input.bytes};
    readonly[1] = {result[1].input.address, result[1].input.bytes};
    // q8_rows reads BF16 rows and FP32 core rows as 16-byte vectors.
    for (const auto& row : result)
        if (row.input.address % 16U || reinterpret_cast<std::uintptr_t>(row.workspace.core) % 16U)
            throw std::invalid_argument("GDN known-window rows require 16-byte aligned input and core rows");
    require_gdn_known_window_disjoint(readonly[0], readonly[1]);
    for (std::size_t i = 0; i < members.size(); ++i) {
        const auto& x = result[0].tensors.*members[i]; const auto& y = result[1].tensors.*members[i];
        if (x.manifest != y.manifest || x.runtime != y.runtime)
            throw std::invalid_argument("GDN known-window R2 weights differ between rows");
        readonly[i + 2U] = {x.runtime->address, x.runtime->bytes};
        validate_gdn_known_window_range(readonly[i + 2U], x.manifest->ggml_type == 0U ? 4U : 2U);
    }
    if (format == Format::all_q8) {
        for (const auto member : {&GdnTensors::qkv, &GdnTensors::z, &GdnTensors::beta, &GdnTensors::alpha, &GdnTensors::out})
            if ((result[0].tensors.*member).manifest->ggml_type != 8U)
                throw std::invalid_argument("GDN known-window R2 requires all five Q8_0 projections");
    } else {
        const auto& tensors = result[0].tensors;
        const auto is_f32_gate = [&](const TensorPair& tensor) {
            const auto& manifest = *tensor.manifest;
            return manifest.ggml_type == 0U && manifest.dimensions.size() == 2U &&
                manifest.dimensions[0] == model.hidden_size && manifest.dimensions[1] == model.gdn_value_heads &&
                manifest.byte_size == model.hidden_size * model.gdn_value_heads * 4U;
        };
        // GSQ-RCO (STRIX_GSQ_Q20_A8=1): typed qkv/z/out run as typed dense A8 segments of the same rows sites.
        const auto matrix_ok = [&](const TensorPair& tensor) {
            const auto type = tensor.manifest->ggml_type;
            return type == 8U || (config.dense_a8_projections && q8_rows::dense_a8_type(type));
        };
        if (!matrix_ok(tensors.qkv) || !matrix_ok(tensors.z) ||
            !matrix_ok(tensors.out) || !is_f32_gate(tensors.beta) || !is_f32_gate(tensors.alpha))
            throw std::invalid_argument("GDN known-window R2 F32-gate variant requires Q8_0 qkv/z/out and F32 beta/alpha");
    }
    const std::array<GdnKnownWindowRange, 6> writable{{
        {result[0].output.address, result[0].output.bytes}, {result[1].output.address, result[1].output.bytes},
        {result[0].temporary.address, result[0].temporary.bytes}, {result[1].temporary.address, result[1].temporary.bytes},
        {result[0].matrix_state.address, result[0].matrix_state.bytes},
        {result[0].conv_state.address, result[0].conv_state.bytes}}};
    for (std::size_t i = 0; i < writable.size(); ++i) {
        validate_gdn_known_window_range(writable[i], i == 5U ? 2U : 4U);
        for (const auto input : readonly) require_gdn_known_window_disjoint(writable[i], input);
        for (std::size_t j = 0; j < i; ++j) require_gdn_known_window_disjoint(writable[i], writable[j]);
    }
    check_hip(hipPeekAtLastError(), "GDN known-window R2 pre-enqueue stale error");
    return result;
}

void enqueue_gdn_known_window_inputs(const std::array<GdnKnownWindowRow, 2>& prepared, Format format,
    const HipGdnLauncherConfig& config) {
    const auto& a = prepared[0];
    const bool q8_gates = format == Format::all_q8;
    GdnInputRowsSite<2U> in{};
    const auto weights = [](const TensorPair& tensor) { return reinterpret_cast<const void*>(tensor.runtime->address); };
    in.segments = q8_gates ? q8_rows::segments({{weights(a.tensors.qkv), a.conv_width}, {weights(a.tensors.z), a.value_width},
        {weights(a.tensors.beta), a.value_heads}, {weights(a.tensors.alpha), a.value_heads}}) :
        q8_rows::segments({{weights(a.tensors.qkv), a.conv_width}, {weights(a.tensors.z), a.value_width}});
    if (!q8_gates) {
        in.segments.types[0] = q8_rows::segment_type(a.tensors.qkv.manifest->ggml_type);
        in.segments.types[1] = q8_rows::segment_type(a.tensors.z.manifest->ggml_type);
    }
    in.width = a.hidden; in.outputs = in.segments.first[in.segments.count];
    for (unsigned r = 0; r < 2U; ++r) {
        const auto& w = prepared[r].workspace;
        in.input[r] = reinterpret_cast<const void*>(prepared[r].input.address);
        in.output[0][r] = w.qkv; in.output[1][r] = w.z; in.output[2][r] = w.beta; in.output[3][r] = w.gate;
    }
    q8_rows::launch_resident_q8_rows(in, {a.tensors.qkv.runtime->q8_planes4_address, a.tensors.z.runtime->q8_planes4_address},
        config.dense_a8_projections, hip_execution_stream());
    check_hip(hipGetLastError(), "GDN known-window R2 input projection launch");
    if (!q8_gates) {
        for (const auto& row : prepared) {
            const auto* input = reinterpret_cast<const std::uint16_t*>(row.input.address);
            launch_projection_by_kind(weight_kind(row.tensors.beta.manifest->ggml_type), input,
                *row.tensors.beta.runtime, row.hidden, row.value_heads, row.workspace.beta,
                row.projection_mode, hip_execution_stream(), nullptr);
            launch_projection_by_kind(weight_kind(row.tensors.alpha.manifest->ggml_type), input,
                *row.tensors.alpha.runtime, row.hidden, row.value_heads, row.workspace.gate,
                row.projection_mode, hip_execution_stream(), nullptr);
        }
    }
}

void enqueue_gdn_known_window_completion(const std::array<GdnKnownWindowRow, 2>& prepared,
    const HipGdnLauncherConfig& config) {
    const auto& a = prepared[0]; const auto& b = prepared[1];
    // Causality is unchanged: the same stream finishes row0's state update
    // before row1 reads that matrix/convolution state. Workspace rows are disjoint.
    launch_gdn_known_window_core(a, config);
    launch_gdn_known_window_core(b, config);
    GdnOutputRowsSite<2U> out{};
    out.segments = q8_rows::segments({{reinterpret_cast<const void*>(a.tensors.out.runtime->address), a.hidden}});
    out.segments.types[0] = q8_rows::segment_type(a.tensors.out.manifest->ggml_type);
    out.width = a.value_width; out.outputs = a.hidden;
    for (unsigned r = 0; r < 2U; ++r) {
        out.input[r] = prepared[r].workspace.core;
        out.output[r] = reinterpret_cast<std::uint16_t*>(prepared[r].output.address);
    }
    q8_rows::launch_resident_q8_rows(out, {a.tensors.out.runtime->q8_planes4_address},
        config.dense_a8_projections, hip_execution_stream());
    check_hip(hipGetLastError(), "GDN known-window R2 output projection launch");
}

template <unsigned Rows>
std::array<GdnKnownWindowRow, Rows> prepare_gdn_wide_rows(
    std::span<const ExecutionDispatchContext> rows, const HipGdnLauncherConfig& config,
    Format format = Format::q8_large_f32_gates) {
    static_assert(Rows == 4U || Rows == 8U);
    if (rows.size() != Rows) throw std::invalid_argument("GDN wide-window row count differs");
    std::array<GdnKnownWindowRow, Rows> result{};
    // Reuse every incumbent deep row/format/state check, without enqueueing.
    for (unsigned r = 0; r < Rows; r += 2U) {
        const auto pair = prepare_gdn_known_window_rows(
            std::span<const ExecutionDispatchContext, 2>(rows.data() + r, 2), config, format);
        result[r] = pair[0]; result[r + 1U] = pair[1];
    }
    const auto& first = rows[0];
    if (first.position > std::numeric_limits<std::uint64_t>::max() - (Rows - 1U))
        throw std::invalid_argument("GDN wide-window position overflows");
    if (config.dense_a8_projections)
        for (const auto width : {result[0].hidden, result[0].value_width})
            if (!q8_rows::dense_a8_width(width)) throw std::invalid_argument("GDN wide-window dense A8 width is not admitted");
    const auto same_state = [](const SessionStateAddress& a, const SessionStateAddress& b) {
        return a.component == b.component && a.storage == b.storage && a.address == b.address &&
            a.bytes == b.bytes && a.allocation_generation == b.allocation_generation && a.provisional == b.provisional;
    };
    const std::array<TensorPair GdnTensors::*, 9> members{
        &GdnTensors::qkv, &GdnTensors::z, &GdnTensors::beta, &GdnTensors::alpha, &GdnTensors::conv,
        &GdnTensors::dt, &GdnTensors::a, &GdnTensors::norm, &GdnTensors::out};
    std::array<GdnKnownWindowRange, Rows + 9U> readonly{};
    std::array<GdnKnownWindowRange, 2U * Rows + 2U> writable{};
    for (unsigned r = 0; r < Rows; ++r) {
        const auto& context = rows[r];
        if (context.execution_identity != first.execution_identity || context.step_id != first.step_id ||
            context.op != first.op || context.layer != first.layer || context.position != first.position + r ||
            context.reads[0] != first.reads[0] || context.writes[0] != first.writes[0] ||
            context.temporaries[0] != first.temporaries[0] ||
            context.resources->scratch != first.resources->scratch ||
            context.resources->model_manifest != first.resources->model_manifest ||
            context.resources->model_weights != first.resources->model_weights ||
            context.resources->tensor_access != first.resources->tensor_access ||
            context.resources->session_state_layout != first.resources->session_state_layout ||
            context.resources->session_state_memory != first.resources->session_state_memory ||
            !same_state(result[r].matrix_state, result[0].matrix_state) ||
            !same_state(result[r].conv_state, result[0].conv_state))
            throw std::invalid_argument("GDN wide-window rows do not retain one ordered session binding");
        readonly[r] = {result[r].input.address, result[r].input.bytes};
        for (unsigned prior = 0; prior < r; ++prior)
            require_gdn_known_window_disjoint(readonly[r], readonly[prior]);
        for (const auto member : members) {
            const auto& a = result[0].tensors.*member; const auto& b = result[r].tensors.*member;
            if (a.manifest != b.manifest || a.runtime != b.runtime)
                throw std::invalid_argument("GDN wide-window projection owners differ between rows");
        }
        writable[2U * r] = {result[r].output.address, result[r].output.bytes};
        writable[2U * r + 1U] = {result[r].temporary.address, result[r].temporary.bytes};
    }
    for (unsigned i = 0; i < members.size(); ++i) {
        const auto& tensor = result[0].tensors.*members[i];
        readonly[Rows + i] = {tensor.runtime->address, tensor.runtime->bytes};
    }
    writable[2U * Rows] = {result[0].matrix_state.address, result[0].matrix_state.bytes};
    writable[2U * Rows + 1U] = {result[0].conv_state.address, result[0].conv_state.bytes};
    // Pair admission alone cannot establish disjointness across pair boundaries.
    for (unsigned i = 0; i < writable.size(); ++i) {
        for (const auto read : readonly) require_gdn_known_window_disjoint(writable[i], read);
        for (unsigned j = 0; j < i; ++j) require_gdn_known_window_disjoint(writable[i], writable[j]);
    }
    return result;
}

template <unsigned Rows>
void enqueue_gdn_wide_rows(const std::array<GdnKnownWindowRow, Rows>& prepared,
    const HipGdnLauncherConfig& config, bool q8_gates = false) {
    const auto& first = prepared[0];
    // qkv and z (all-Q8: also beta/alpha, the R2 pair site's segments) share one launch; the output projection
    // reads every row's core.
    GdnInputRowsSite<Rows> in{};
    const auto weights = [](const TensorPair& tensor) { return reinterpret_cast<const void*>(tensor.runtime->address); };
    in.segments = q8_gates ? q8_rows::segments({{weights(first.tensors.qkv), first.conv_width},
        {weights(first.tensors.z), first.value_width}, {weights(first.tensors.beta), first.value_heads},
        {weights(first.tensors.alpha), first.value_heads}}) :
        q8_rows::segments({{weights(first.tensors.qkv), first.conv_width}, {weights(first.tensors.z), first.value_width}});
    if (!q8_gates) {
        in.segments.types[0] = q8_rows::segment_type(first.tensors.qkv.manifest->ggml_type);  // GSQ-RCO typed (0 = Q8_0)
        in.segments.types[1] = q8_rows::segment_type(first.tensors.z.manifest->ggml_type);
    }
    in.width = first.hidden; in.outputs = in.segments.first[in.segments.count];
    for (unsigned r = 0; r < Rows; ++r) {
        in.input[r] = reinterpret_cast<const void*>(prepared[r].input.address);
        in.output[0][r] = prepared[r].workspace.qkv; in.output[1][r] = prepared[r].workspace.z;
        in.output[2][r] = prepared[r].workspace.beta; in.output[3][r] = prepared[r].workspace.gate;
    }
    q8_rows::launch(in, config.dense_a8_projections, hip_execution_stream());
    check_hip(hipGetLastError(), "GDN wide-window Q8 input projection launch");
    for (const auto& row : prepared) {
        if (q8_gates) break;
        const auto* input = reinterpret_cast<const std::uint16_t*>(row.input.address);
        launch_projection_by_kind(weight_kind(row.tensors.beta.manifest->ggml_type), input,
            *row.tensors.beta.runtime, row.hidden, row.value_heads, row.workspace.beta,
            row.projection_mode, hip_execution_stream(), nullptr);
        launch_projection_by_kind(weight_kind(row.tensors.alpha.manifest->ggml_type), input,
            *row.tensors.alpha.runtime, row.hidden, row.value_heads, row.workspace.gate,
            row.projection_mode, hip_execution_stream(), nullptr);
    }
    // Preserve every causal state transition and rounding point in row order.
    for (const auto& row : prepared) launch_gdn_known_window_core(row, config);
    GdnOutputRowsSite<Rows> out{};
    out.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.out.runtime->address), first.hidden}});
    out.segments.types[0] = q8_rows::segment_type(first.tensors.out.manifest->ggml_type);
    out.width = first.value_width; out.outputs = first.hidden;
    for (unsigned r = 0; r < Rows; ++r) {
        out.input[r] = prepared[r].workspace.core;
        out.output[r] = reinterpret_cast<std::uint16_t*>(prepared[r].output.address);
    }
    q8_rows::launch(out, config.dense_a8_projections, hip_execution_stream());
    check_hip(hipGetLastError(), "GDN wide-window Q8 output projection launch");
}

}  // namespace

void gdn_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipGdnLauncherConfig& config, bool q8_gates) {
    const auto format = q8_gates ? Format::all_q8 : Format::q8_large_f32_gates;
    if (rows.size() == 4U) static_cast<void>(prepare_gdn_wide_rows<4U>(rows, config, format));
    else if (rows.size() == 8U) static_cast<void>(prepare_gdn_wide_rows<8U>(rows, config, format));
    else throw std::invalid_argument("GDN wide-window requires exactly four or eight rows");
}
void gdn_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipGdnLauncherConfig& config, bool q8_gates) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.dense_trellis_projections);
#endif
    const auto format = q8_gates ? Format::all_q8 : Format::q8_large_f32_gates;
    if (rows.size() == 4U) enqueue_gdn_wide_rows<4U>(prepare_gdn_wide_rows<4U>(rows, config, format), config, q8_gates);
    else if (rows.size() == 8U) enqueue_gdn_wide_rows<8U>(prepare_gdn_wide_rows<8U>(rows, config, format), config, q8_gates);
    else throw std::invalid_argument("GDN wide-window requires exactly four or eight rows");
}

namespace {
// T rows (a multiple of eight) of one GDN layer: the 8-row tiles keep the admitted wide projections and
// F32 gates, and the causal part (conv/norm prepare, recurrence, gated norm) runs once over all T rows.
std::vector<std::array<GdnKnownWindowRow, 8U>> prepare_gdn_prefill_rows(std::span<const ExecutionDispatchContext> rows,
    const HipGdnLauncherConfig& config, GdnPrefillRows& strided, bool q8_gates = false) {
    if (rows.size() < 16U || rows.size() % 8U)
        throw std::invalid_argument("GDN prefill rows require a multiple of eight, at least sixteen");
    std::vector<std::array<GdnKnownWindowRow, 8U>> tiles;
    tiles.reserve(rows.size() / 8U);
    for (std::size_t t = 0; t < rows.size(); t += 8U)
        tiles.push_back(prepare_gdn_wide_rows<8U>(rows.subspan(t, 8U), config, q8_gates ? Format::all_q8 : Format::q8_large_f32_gates));
    const auto& first = tiles[0][0];
    // The gate step of the core (enqueue_gdn_prefill_gates) is selected by this type: 0 = F32 gates, 8 = all-Q8.
    const unsigned gate_type = q8_gates ? 8U : 0U;
    if (first.kernel != kGdnRowSpanKernel || first.tensors.beta.manifest->ggml_type != gate_type ||
        first.tensors.alpha.manifest->ggml_type != gate_type || !config.wave8_q8_input_projections || !config.wave8_q8_output_projection)
        throw std::invalid_argument("GDN prefill rows require conv kernel 4, F32 (or all-Q8) beta/alpha and wave8 Q8 projections");
    const auto stride = static_cast<std::uint64_t>(tiles[0][1].workspace.qkv - first.workspace.qkv);
    if (!stride) throw std::invalid_argument("GDN prefill rows share one workspace");
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto& row = tiles[r / 8U][r % 8U];
        const auto offset = static_cast<std::ptrdiff_t>(r * stride);
        if (rows[r].position != rows[0].position + r || rows[r].layer != rows[0].layer ||
            row.matrix_state.address != first.matrix_state.address || row.conv_state.address != first.conv_state.address ||
            row.tensors.qkv.runtime != first.tensors.qkv.runtime || row.tensors.out.runtime != first.tensors.out.runtime ||
            row.workspace.qkv != first.workspace.qkv + offset || row.workspace.z != first.workspace.z + offset ||
            row.workspace.beta != first.workspace.beta + offset || row.workspace.gate != first.workspace.gate + offset ||
            row.workspace.core != first.workspace.core + offset)
            throw std::invalid_argument("GDN prefill rows are not one layer at consecutive positions with uniformly strided workspaces");
    }
    strided = {first.workspace.qkv, first.workspace.z, first.workspace.beta, first.workspace.gate, first.workspace.core, stride};
    return tiles;
}
// BF16 element stride of the hidden input rows when row r is at row 0 + r * stride (else 0).
std::uint64_t gdn_prefill_input_stride(const std::vector<std::array<GdnKnownWindowRow, 8U>>& tiles) {
    const auto at = [&](std::size_t r) { return tiles[r / 8U][r % 8U].input.address; };
    const auto bytes = static_cast<std::int64_t>(at(1)) - static_cast<std::int64_t>(at(0));
    if (bytes <= 0 || bytes % 2) return 0;
    for (std::size_t r = 0; r < tiles.size() * 8U; ++r)
        if (at(r) != at(0) + r * static_cast<std::uint64_t>(bytes)) return 0;
    return static_cast<std::uint64_t>(bytes) / 2U;
}
// The row kernels are written for the trait's head dims (GdnHeadDims) and 16-byte aligned q/k/v rows.
bool gdn_prefill_rows_shape(const GdnKnownWindowRow& first, const GdnPrefillRows& strided, std::uint32_t count) {
    constexpr auto dk = GdnHeadDims::key_head_dim, dv = GdnHeadDims::value_head_dim;
    return first.head_dim == dk && first.head_dim == dv && first.kernel == kGdnRowSpanKernel && first.value_heads % first.key_heads == 0U &&
        first.conv_width == first.key_heads * 2U * dk + first.value_heads * dv && first.value_width == first.value_heads * dv &&
        strided.stride % 4U == 0U && reinterpret_cast<std::uintptr_t>(strided.qkv) % 16U == 0U && count % 8U == 0U;
}
// All-Q8 gate step of every row: beta/alpha from the Q8 input rows site (segments and launch of the all-Q8 R2 pair
// site, 64/32/16/8 rows per launch; per-row dot order independent of the row count), then the serial transform body
// (transform_beta_gate_kernel) once per row in one launch. The tile core passes transform=false: its
// gdn_prefill_prepare_kernel applies the same body to every row, so each path transforms the raw gates exactly once.
bool gdn_prefill_q8_gates(const GdnKnownWindowRow& first) { return first.tensors.beta.manifest->ggml_type == 8U; }
void enqueue_gdn_prefill_q8_gates(const std::vector<std::array<GdnKnownWindowRow, 8U>>& tiles,
    const GdnPrefillRows& strided, const HipGdnLauncherConfig& config, hipStream_t stream, bool transform) {
    const auto& first = tiles[0][0];
    const auto project = [&]<unsigned W>(std::size_t t) {
        GdnInputRowsSite<W> in{};
        in.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.beta.runtime->address), first.value_heads},
            {reinterpret_cast<const void*>(first.tensors.alpha.runtime->address), first.value_heads}});
        in.width = first.hidden; in.outputs = in.segments.first[in.segments.count];
        for (unsigned r = 0; r < W; ++r) {
            const auto& row = tiles[t + r / 8U][r % 8U];
            in.input[r] = reinterpret_cast<const void*>(row.input.address);
            in.output[0][r] = row.workspace.beta; in.output[1][r] = row.workspace.gate;
        }
        q8_rows::launch(in, config.dense_a8_projections, stream);
        check_hip(hipGetLastError(), "GDN prefill Q8 gate projection launch");
    };
    std::size_t t = 0;
    // The whole 64-row groups of a uniformly strided call in one launch (was one launch per group: 256 per 16K-row
    // window, 64 blocks each). Same kernel body and per-row bits; STRIX_GDN_Q8_GATES_GROUPED=0 keeps the loop.
    static const bool grouped_env = strix::envcfg::flag("STRIX_GDN_Q8_GATES_GROUPED", true);
    const auto groups = grouped_env ? ::strix::core::q8_grouped_rows::whole_groups(tiles.size(), 64U) : 0U;
    const auto input_stride = groups ? gdn_prefill_input_stride(tiles) : 0U;
    if (input_stride && strided.beta + strided.stride == tiles[0][1].workspace.beta) {
        GdnGateGroupedRowsSite<64U> in{};
        in.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.beta.runtime->address), first.value_heads},
            {reinterpret_cast<const void*>(first.tensors.alpha.runtime->address), first.value_heads}});
        in.width = first.hidden; in.outputs = in.segments.first[in.segments.count];
        in.input0 = reinterpret_cast<const unsigned char*>(first.input.address);
        in.input_stride = input_stride * sizeof(std::uint16_t);
        in.output0[0] = strided.beta; in.output0[1] = strided.gate; in.output_stride = strided.stride;
        if (q8_rows::launch_grouped_rows(in, groups, config.dense_a8_projections, stream)) {
            check_hip(hipGetLastError(), "GDN prefill Q8 grouped gate projection launch");
            static std::once_flag once;
            std::call_once(once, [&] { std::fprintf(stderr, "GDN Q8 gates grouped: %u x 64 rows in one launch\n", groups); });
            t = ::strix::core::q8_grouped_rows::resume_tile(groups, 64U);
        }
    }
    while (t < tiles.size()) {
        const auto left = (tiles.size() - t) * 8U;
        if (left >= 64U) { project.template operator()<64U>(t); t += 8U; }
        else if (left >= 32U) { project.template operator()<32U>(t); t += 4U; }
        else if (left >= 16U) { project.template operator()<16U>(t); t += 2U; }
        else { project.template operator()<8U>(t); t += 1U; }
    }
    if (!transform) return;
    const auto count = static_cast<std::uint32_t>(tiles.size() * 8U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transform_beta_gate_strided_rows_kernel,
        dim3((first.value_heads + kProjectionThreads - 1U) / kProjectionThreads, count), dim3(kProjectionThreads), 0, stream,
        strided.beta, strided.gate, strided.stride,
        reinterpret_cast<const void*>(first.tensors.dt.runtime->address), small_weight_kind(first.tensors.dt.manifest->ggml_type),
        reinterpret_cast<const void*>(first.tensors.a.runtime->address), small_weight_kind(first.tensors.a.manifest->ggml_type),
        first.value_heads);
    check_hip(hipGetLastError(), "GDN prefill Q8 gate transform launch");
}
void enqueue_gdn_prefill_core_tiles(const std::vector<std::array<GdnKnownWindowRow, 8U>>& tiles,
    const GdnPrefillRows& strided, const HipGdnLauncherConfig& config) {
    const auto stream = hip_execution_stream();
    const auto& first = tiles[0][0];
    const auto count = static_cast<std::uint32_t>(tiles.size() * 8U);
    if (gdn_prefill_q8_gates(first)) enqueue_gdn_prefill_q8_gates(tiles, strided, config, stream, false);
    else for (const auto& tile : tiles) {
        GdnWidePointers<8U> x{};
        GdnRowSpanRows<8U> gates{};
        for (unsigned r = 0; r < 8U; ++r) {
            x.input[r] = reinterpret_cast<const void*>(tile[r].input.address);
            gates.beta[r] = tile[r].workspace.beta; gates.gate[r] = tile[r].workspace.gate;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_f32_gates_kernel<8U>), dim3(first.value_heads * 2U),
            dim3(kProjectionThreads), 0, stream, x, reinterpret_cast<const float*>(first.tensors.beta.runtime->address),
            reinterpret_cast<const float*>(first.tensors.alpha.runtime->address), gates, first.hidden, first.value_heads);
        check_hip(hipGetLastError(), "GDN prefill F32 gate projection launch");
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gdn_prefill_prepare_kernel, dim3(first.key_heads * 2U + first.value_heads + 1U), dim3(kRecurrentThreads),
        0, stream, strided, count, reinterpret_cast<std::uint16_t*>(first.conv_state.address),
        reinterpret_cast<const void*>(first.tensors.conv.runtime->address), small_weight_kind(first.tensors.conv.manifest->ggml_type),
        reinterpret_cast<const void*>(first.tensors.dt.runtime->address), small_weight_kind(first.tensors.dt.manifest->ggml_type),
        reinterpret_cast<const void*>(first.tensors.a.runtime->address), small_weight_kind(first.tensors.a.manifest->ggml_type),
        first.key_heads, first.value_heads, first.head_dim, config.model.gdn_qk_l2_epsilon);
    check_hip(hipGetLastError(), "GDN prefill prepare launch");
    const auto tiles_per_layer = dim3(first.value_heads * (first.head_dim / kGdnRowSpanColumns));
    auto* matrix = reinterpret_cast<float*>(first.matrix_state.address);
    if (config.recurrent_storage == GdnRecurrentStorage::value_key)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_recurrent_kernel<GdnRecurrentStorage::value_key>), tiles_per_layer,
            dim3(32), 0, stream, strided, count, matrix, first.key_heads, first.head_dim);
    else with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
        constexpr RecurrentStateType S = decltype(state_type)::value;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_recurrent_kernel<GdnRecurrentStorage::key_value, S>),
            tiles_per_layer, dim3(32), 0, stream, strided, count, matrix, first.key_heads, first.head_dim);
    });
    check_hip(hipGetLastError(), "GDN prefill recurrence launch");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gdn_prefill_norm_kernel, dim3(first.value_heads, count), dim3(kRecurrentThreads), 0, stream, strided,
        reinterpret_cast<const void*>(first.tensors.norm.runtime->address), small_weight_kind(first.tensors.norm.manifest->ggml_type),
        first.head_dim, config.model.rms_norm_epsilon);
    check_hip(hipGetLastError(), "GDN prefill gated RMSNorm launch");
}
// Shapes: STRIX_GDN_LANES (keys of a column split over 2|4|8 lanes, default 4), STRIX_GDN_LANE_WAVES
// (2|4|8 waves per recurrence block, default 8), STRIX_GDN_CHUNK (8|16 staged rows, default 8).
// STRIX_QPF2K_GDN=1 (default OFF): the qpf2k core kernels (gdn_qpf2k_prefill.inc) replace the production gates and lane
// recurrence where their shape conditions hold; STRIX_QPF2K_GDN_PARTS (bit 1 recurrence, bit 2 gates, bit 4 fused core =
// q/k conv per row segment + recurrence with v conv and gated norm, bit 8 = that core with the norm exchange pipelined one
// chunk behind, bit 16 = that core with the lean epilogue (own norm sums in registers, z/norm weights loaded before
// the pair exchange, next chunk's v conv overlapped with the pair wait); default 55 = 1|2|4|16|32 since 4560c3b8, was 23) limits them; bit 32 =
// lean fused core with the decay-NaN dispatch (gdn_decay_nan_kernel flag; Nan 2 pinned launch + Nan 1 VOPD launch, exactly
// one does the work: exact like the pinned kernel, fast on calls without a NaN decay; in the default 55); bit 64 = lean fused core with 4
// columns per lane group (2 waves per block, 4-row chunks, post-order tree; with bit 32 also dispatched); STRIX_QPF2K_GDN_CHECK=1 runs
// the production kernels and the qpf2k kernels on the same inputs and compares bytes (with the fused core the raw v
// part of the qkv rows is left unconverted, so the check covers q/k of qkv and every other written byte).
// One stderr line per process the first time each qpf2k kernel is launched (launch witness for gates/receipts).
void qpf2k_gdn_witness(const char* what, std::uint32_t rows) {
    static std::once_flag gates_once, cols_once;
    std::call_once(what[0] == 'g' ? gates_once : cols_once,
        [&] { std::fprintf(stderr, "QPF2K GDN launch: %s (first call: %u rows)\n", what, rows); });
}
unsigned qpf2k_gdn_parts() {
    static const unsigned parts = [] {
        const char* v = ::strix::qpf2k::raw("STRIX_QPF2K_GDN");
        if (!v || v[0] != '1') return 0U;
        const char* p = ::strix::levers::raw("STRIX_QPF2K_GDN_PARTS");
        // default 55 = 23 | 32 (decay-NaN dispatch ON: exact, t5 in-engine 32K core 1434.8 -> 1287.2 + 3.7 ms flag; 32K ABA never slower)
        return p ? static_cast<unsigned>(std::atoi(p)) & 255U : 55U;
    }();
    return qpf2k::suppressed(qpf2k::Item::gdn) ? 0U : parts;
}
// STRIX_QPF2K_GDN_FP16_CHUNK=1 (rev 2), =3 (rev 3), =4 (C64 TURBO opt-in), 0 (off).
// The chunked GDN kernel (hip_gdn_fp16_chunk.inc) replaces conv + recurrence + gated norm of the
// prefill row route with the chunked WMMA route. STRIX_PREFILL_EXACT_FP16=1 / --prefill-disable gdn_fp16_chunk turn it
// off; ignored under the baseline, for GSQ checkpoints and in the GDN check modes (they compare exact routes); shapes it
// cannot take keep the exact route.
// STRIX_QPF2K_GDN_OUT_PROLOGUE=1 (default off; the qwen-gdn-fp16-chunk route, whole tiled calls, no dense A8 norm
// quantizer and no scan history): the input projection splits into QKV (conv_width columns, LDS convolution, this
// stream) and z (value_width columns, a side stream); the scan stores raw O rows (a RawCore epilogue never reads z)
// beside the z projection, in spans of whole chunks into one scratch; after the join the gated RMS norm of each span
// reads that scratch and writes the output projection's operand (ops/recur/gated_delta_out_prologue.hpp, with the byte
// accounting). Same operand bits as the scan's fused norm epilogue. STRIX_QPF2K_GDN_OUT_PROLOGUE_CHECK=1 compares, on
// the device, (1) everything the decoupled projections write against the coupled q|k|v|z launch and (2) the operand
// rows and the recurrent state against the fused epilogue.
inline bool gdn_out_prologue_requested() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_GDN_OUT_PROLOGUE", false);
    return on;
}
inline bool gdn_out_prologue_check() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_GDN_OUT_PROLOGUE_CHECK", false);
    return on;
}
// STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES declares the raw-O span scratch (suffix K/M/G/T). Unset or 0 grants none and the
// route is refused: no size is compiled in, the operator states what share of the device's cache the scratch may take.
inline std::uint64_t gdn_out_prologue_bytes() {
    static const std::uint64_t bytes = [] {
        const auto declared = strix::env_bytes("STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES", 0U);
        strix::envcfg::record("STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES",
            strix::envcfg::lookup_unrecorded("STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES"), std::to_string(declared));
        return declared;
    }();
    return bytes;
}
// Side stream of the z projection with its fork / join events, one per (device, execution stream), created on first
// use and released by gdn_out_prologue_release. pending: z is in flight and the execution stream does not wait for it yet.
struct GdnOutPrologueFork {
    hipStream_t side = nullptr;
    hipEvent_t forked = nullptr, joined = nullptr;
    bool pending = false;
};
namespace {
struct GdnOutPrologueForks {
    std::mutex mutex;
    std::map<std::pair<int, hipStream_t>, GdnOutPrologueFork> forks;
};
GdnOutPrologueForks& gdn_out_prologue_forks() {
    static GdnOutPrologueForks all;
    return all;
}
int gdn_out_prologue_device() {
    int device = 0;
    check_hip(hipGetDevice(&device), "GDN output prologue device");
    return device;
}
} // namespace
GdnOutPrologueFork& gdn_out_prologue_fork(hipStream_t stream) {
    auto& all = gdn_out_prologue_forks();
    const auto key = std::make_pair(gdn_out_prologue_device(), stream);
    const std::lock_guard lock(all.mutex);
    if (const auto found = all.forks.find(key); found != all.forks.end()) return found->second;
    // Complete or absent: a partial fork is never stored.
    GdnOutPrologueFork fork;
    const auto status = [&] {
        if (const auto e = hipStreamCreate(&fork.side); e != hipSuccess) return e;
        if (const auto e = hipEventCreate(&fork.forked); e != hipSuccess) return e;
        return hipEventCreate(&fork.joined);
    }();
    if (status != hipSuccess) {
        if (fork.forked) (void)hipEventDestroy(fork.forked);
        if (fork.side) (void)hipStreamDestroy(fork.side);
        check_hip(status, "GDN output prologue side stream");
    }
    return all.forks.emplace(key, fork).first->second;
}
// The execution stream waits for the z projection (once per fork).
void gdn_out_prologue_join(GdnOutPrologueFork& fork, hipStream_t stream, const char* what) {
    if (!fork.pending) return;
    check_hip(hipStreamWaitEvent(stream, fork.joined, 0), what);
    fork.pending = false;
}
// Scope of one call that may fork. However the scope is left, nothing queued later on the execution stream (the scratch
// owner's drain on growth included) overtakes the side stream's writes: a fork still pending gets its join wait here,
// and on an exception, where the join event may not have been recorded, the side stream is drained instead.
struct GdnOutPrologueJoin {
    hipStream_t stream = nullptr;
    GdnOutPrologueFork* fork = nullptr;
    GdnOutPrologueJoin(const GdnOutPrologueJoin&) = delete;
    GdnOutPrologueJoin& operator=(const GdnOutPrologueJoin&) = delete;
    explicit GdnOutPrologueJoin(hipStream_t execution) : stream(execution) {}
    ~GdnOutPrologueJoin() {
        if (!fork || !fork->pending) return;
        fork->pending = false;
        if (std::uncaught_exceptions() != 0 || hipStreamWaitEvent(stream, fork->joined, 0) != hipSuccess)
            (void)hipStreamSynchronize(fork->side);
    }
};
bool gdn_fp16_chunk_enabled(const GdnKnownWindowRow& first, const GdnPrefillRows& rows) {
    static const bool check = [] {
        const auto on = [](const char* name) { const char* v = ::strix::levers::raw(name); return v && v[0] == '1'; };
        return on("STRIX_QPF2K_GDN_CHECK") || on("STRIX_GDN_PREFILL_CHECK");
    }();
    const auto* policy = strix::RequestPrefillScope::get();
    const auto startup_requested = [] {
        static const bool enabled = strix::prefill_option_enabled(strix::PrefillOption::gdn_fp16_chunk);
        return enabled;
    };
    const bool requested = !check && (policy
        ? (policy->option_mask & strix::prefill_option_bit(strix::PrefillOption::gdn_fp16_chunk)) != 0U
        : startup_requested());
    if (!requested || qpf2k::baseline || qpf2k::gsq_model) {
        static const bool noted = [] {
            strix::profile::all_on::engaged("STRIX_QPF2K_GDN_FP16_CHUNK", false,
                qpf2k::gsq_model ? "GSQ checkpoint" : qpf2k::baseline ? "baseline" : "prefill option is off or a check mode is set", std::cerr);
            return true;
        }();
        (void)noted;
        return false;
    }
    const bool fits = gdn_fp16_chunk_supported(first.head_dim, first.key_heads, first.value_heads, rows);
    static std::once_flag once;
    std::call_once(once, [&] {
        strix::profile::all_on::engaged("STRIX_QPF2K_GDN_FP16_CHUNK", fits, "shape not supported", std::cerr);
        const char* tier = gdn_fp16_chunk::revision() == 4U ? "TURBO" : "FAST";
        std::fprintf(stderr, fits ? "GDN %s lever %s: ON (bit-changing; STRIX_QPF2K_GDN_FP16_CHUNK=0 is exact)\n"
                                  : "GDN %s lever %s: requested, shape not supported -> exact recurrence\n", tier, gdn_fp16_chunk::identity());
    });
    return fits;
}
// Fused core resources: the norm exchange (per stream) and the q/k segment-boundary side buffer.
constexpr unsigned kQpf2kSegments = 8U, kQpf2kCoreWaves = 4U;
// Chunk-16 core default (STRIX_QPF2K_GDN_CHUNK16 unset): calls of at most this many rows. Exact either way; receipts
// (tight padded Chunk-16 vs 8-row dispatch core, gdn_core, ABBA): T 1024 -4.6 %, T 2048 -1.1 %, T 4096 -0.8 %,
// T 8192 +0.4 %, T 16384 +5 %: 4096 is the last measured winning point. STRIX_QPF2K_GDN_CHUNK16_MAX_ROWS overrides it
// for crossover measurements.
constexpr std::uint32_t kQpf2kChunk16MaxRows = 4096U;
struct Qpf2kCoreScratch {
    qpf2k_gdn::NormExchange exchange{}; std::uint16_t* side = nullptr; std::uint64_t side_bytes = 0;
    unsigned ring_rows = 8U;   // rows per norm ring slot (16 only once a Chunk-16 core call needed it)
};
// Returned by value: the pool may grow under a concurrent caller.
Qpf2kCoreScratch qpf2k_core_scratch(hipStream_t stream, std::uint32_t value_heads, std::uint64_t side_bytes, unsigned ring_rows = 8U) {
    static std::mutex mutex;
    static std::vector<std::pair<hipStream_t, Qpf2kCoreScratch>> pool;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto& [s, scratch] : pool)
        if (s == stream && scratch.side_bytes >= side_bytes && scratch.ring_rows >= ring_rows) return scratch;
    for (auto& [s, scratch] : pool)
        if (s == stream) ring_rows = std::max(ring_rows, scratch.ring_rows);
    Qpf2kCoreScratch x;
    const std::uint64_t partial = std::uint64_t{value_heads} * 2U * qpf2k_gdn::kNormRing * ring_rows * 32U * 4U;
    void* p = nullptr;
    if (hipMalloc(&p, partial + std::uint64_t{value_heads} * 2U * 8U + 16U + side_bytes) != hipSuccess)
        throw std::runtime_error("qpf2k GDN core scratch allocation failed");
    x.exchange.partial = static_cast<float*>(p);
    x.exchange.published = reinterpret_cast<unsigned*>(static_cast<unsigned char*>(p) + partial);
    x.exchange.consumed = x.exchange.published + value_heads * 2U;
    x.exchange.base = 0;
    x.exchange.decay_nan = x.exchange.consumed + value_heads * 2U;   // one word (16 bytes reserved), zeroed with the counters
    x.exchange.witness = x.exchange.consumed + value_heads * 2U + 1U;  // PARTS bit 128: the NaN witness (next word, zeroed too)
    x.exchange.arrival = x.exchange.consumed + value_heads * 2U + 2U;  // two ticket words: first core, then paired / fallback
    x.side = reinterpret_cast<std::uint16_t*>(x.exchange.consumed + value_heads * 2U + 4U);
    x.side_bytes = side_bytes;
    x.ring_rows = ring_rows;
    for (auto& [s, scratch] : pool)
        if (s == stream) { scratch = x; return scratch; }  // grown (the old block stays allocated: in-flight launches)
    pool.emplace_back(stream, x);
    return pool.back().second;
}
// PARTS bit 128: per-stream scratch for the witness kernel's final state and v conv history.
struct Qpf2kWitnessScratch { float* state = nullptr; std::uint16_t* conv = nullptr; std::uint64_t state_bytes = 0, conv_bytes = 0; };
Qpf2kWitnessScratch qpf2k_witness_scratch(hipStream_t stream, std::uint64_t state_bytes, std::uint64_t conv_bytes) {
    static std::mutex mutex;
    static std::vector<std::pair<hipStream_t, Qpf2kWitnessScratch>> pool;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto& [s, scratch] : pool)
        if (s == stream && scratch.state_bytes >= state_bytes && scratch.conv_bytes >= conv_bytes) return scratch;
    for (auto& [s, scratch] : pool)
        if (s == stream) { state_bytes = std::max(state_bytes, scratch.state_bytes); conv_bytes = std::max(conv_bytes, scratch.conv_bytes); }
    Qpf2kWitnessScratch x;
    void* p = nullptr;
    const std::uint64_t state_aligned = (state_bytes + 255U) / 256U * 256U;
    if (hipMalloc(&p, state_aligned + conv_bytes) != hipSuccess) throw std::runtime_error("qpf2k GDN witness scratch allocation failed");
    x.state = static_cast<float*>(p);
    x.conv = reinterpret_cast<std::uint16_t*>(static_cast<unsigned char*>(p) + state_aligned);
    x.state_bytes = state_bytes; x.conv_bytes = conv_bytes;
    for (auto& [s, scratch] : pool)
        if (s == stream) { scratch = x; return scratch; }  // grown (the old block stays allocated: in-flight launches)
    pool.emplace_back(stream, x);
    return pool.back().second;
}
// Bit 128 layout (STRIX_QPF2K_GDN_KR_G = 4 (default) | 8 | 16): G-lane groups, 4 waves, 64 columns per block, Cc = G / 2.
// G 4 runs Opt 118 (pipelined rows, paired query/key trees, fused DPP group sums: bench -0.25 ms per 8K call vs the
// decay-NaN dispatch) + bit 256 by default (Opt 374, qpf2k_kr_opt); G 8 / 16 run Opt 6 (bench: slower).
unsigned qpf2k_kr_g() {
    static const unsigned g = [] {
        const char* v = ::strix::levers::raw("STRIX_QPF2K_GDN_KR_G");
        const int x = v ? std::atoi(v) : 4;
        return x == 16 ? 16U : x == 8 ? 8U : 4U;
    }();
    return g;
}
template <unsigned G> constexpr unsigned kQpf2kKrOpt = G == 4U ? 118U : 6U;
// G 4 default Opt 374 (+ bit 256: norm completion deferred one chunk; engine 8K: -0.30 ms per call vs Opt 118 in 5 / 5
// alternating pairs, receipts == BASE); STRIX_QPF2K_GDN_KR_OPT=118 restores Opt 118; 886 / 1398 are NO-GAIN variants.
unsigned qpf2k_kr_opt() {
    static const unsigned opt = [] {
        const char* v = ::strix::levers::raw("STRIX_QPF2K_GDN_KR_OPT");
        return v && std::strcmp(v, "1398") == 0 ? 1398U : v && std::strcmp(v, "886") == 0 ? 886U : v && std::strcmp(v, "118") == 0 ? 118U : 374U;
    }();
    return opt;
}
bool qpf2k_gdn_coop_launch() {
    // Read once per process; launch-policy changes require a fresh process.
    static const bool enabled = strix::envcfg::flag("STRIX_QPF2K_GDN_COOP_LAUNCH", false);
    return enabled;
}
// Linux 7.4 cooperative-queue eviction/restore left the grid partly non-resident and hung prefill.
// Plain launches leave that queue; arrival pairing still has a pair-local norm wait, not arbitrary restore safety.
void qpf2k_core_launch(const void* kernel, std::uint32_t blocks, unsigned threads, void** args, hipStream_t stream, const char* what) {
    strix::hip::arch::require_current_device(strix::hip::arch::LaunchRequirement::Rdna3Layout);
    check_hip(qpf2k_gdn_coop_launch()
        ? hipLaunchCooperativeKernel(kernel, dim3(blocks), dim3(threads), args, 0, stream)
        : hipLaunchKernel(kernel, dim3(blocks), dim3(threads), args, 0, stream), what);
}
// STRIX_QPF2K_GDN_CORE_PAIRWISE=1 (default OFF) requests pairwise grid admission of the fused core
// (ops/recur/gated_delta_core_grid.hpp): on a plain launch the grid may exceed the co-resident capacity, because a
// block only ever waits for the other half of its value head and arrival tickets make the halves consecutive. A model
// with more value heads than half the capacity (two blocks per head) otherwise runs the unfused row kernels. Same
// kernels and per-row arithmetic as a whole-grid launch. It stays opt-in until a same-build device receipt shows
// logits and state bit-identical to the unfused kernels and an ABAB shows a win. Off under the baseline and
// STRIX_QPF2K_DEFAULTS=0; the cooperative launch (STRIX_QPF2K_GDN_COOP_LAUNCH=1) and the witness core keep
// whole-grid admission.
bool qpf2k_gdn_core_pairwise() {
    static const bool on = strix::envcfg::flag("STRIX_QPF2K_GDN_CORE_PAIRWISE", false) &&
        qpf2k::long_context_item_enabled("STRIX_QPF2K_GDN_CORE_PAIRWISE", false);
    return on;
}
// Keep the historical admission in both modes so only the launch call changes. Capacity (co-resident blocks)
// is computed once per process (one device per engine process) and compared with every call's block count.
template <GdnRecurrentStorage S, unsigned G, unsigned Opt = kQpf2kKrOpt<G>, bool F16 = false>
bool qpf2k_kr_fits(std::uint32_t blocks) {
    static const std::uint64_t capacity = [] {
        int device = 0, cooperative = 0, units = 0, per_unit = 0;
        if (hipGetDevice(&device) != hipSuccess) return std::uint64_t{0};
        if (hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, device) != hipSuccess || !cooperative) return std::uint64_t{0};
        if (hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess) return std::uint64_t{0};
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_unit,
                reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, G, G / 2U, 4U, 8U, Opt, false, 1U, 4U, F16>), 128, 0) != hipSuccess)
            return std::uint64_t{0};
        if (units < 1 || per_unit < 1) return std::uint64_t{0};
        const auto c = static_cast<std::uint64_t>(units) * static_cast<std::uint64_t>(per_unit);
        std::fprintf(stderr, "QPF2K GDN core residency (witness G %u Opt %u F16 %u): units %d blocks/unit %d capacity %llu\n", G, Opt, static_cast<unsigned>(F16), units, per_unit,
            static_cast<unsigned long long>(c));
        return c;
    }();
    return capacity >= blocks;
}
// Both launch modes retain whole-grid capacity admission, decided before any q/k row is rewritten.
// Rows: chunk rows (0 = the column count's default: 4 for 4 columns, else 8); OptBits: added to Opt.
// Compact: the BF16 workspace form of the kernel (decay-NaN dispatch cores only, see qpf2k_dispatch_core).
// kGdnCompact names that form at every instantiation site: without the build capability it is the FP32 form, so the
// BF16 kernels are not built and the compact branches (unreachable: the lever is refused) reuse the FP32 kernels.
constexpr bool kGdnCompact = kCompactPrefillStorage;
using GdnCompactOutput = std::conditional_t<kCompactPrefillStorage, std::uint16_t, float>;
template <GdnRecurrentStorage S, unsigned Lean = 0U, unsigned Cc = 2U, unsigned Nan = 3U, bool F16 = false, unsigned Rows = 0U,
    unsigned OptBits = 0U, bool Compact = false>
bool qpf2k_core_fits(std::uint32_t blocks) {
    // Opt 6 (post-order tree) for the 4-column core and for the dispatched kernels (Nan 1 / 2); Opt 2 for the default Nan 3
    constexpr unsigned Waves = Cc == 4U ? 2U : kQpf2kCoreWaves, Chunk = Rows != 0U ? Rows : Cc == 4U ? 4U : 8U,
        Opt = (Cc == 4U || Nan == 1U || Nan == 2U ? 6U : 2U) | OptBits;
    // As qpf2k_kr_fits: the device capacity of this kernel form is cached once per process and every call's block
    // count is admitted against it (owners may alternate models with different value-head counts). An unknown
    // capacity declines without a line, as before; the residency line is printed once per distinct block count.
    struct Capacity { int units = 0, per_unit = 0; std::uint64_t blocks = 0U; };
    static const Capacity capacity = [] {
        Capacity c;
        int device = 0, cooperative = 0;
        if (hipGetDevice(&device) != hipSuccess) return Capacity{};
        if (hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, device) != hipSuccess || !cooperative) return Capacity{};
        if (hipDeviceGetAttribute(&c.units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess) return Capacity{};
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&c.per_unit,
                reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, Cc, Waves, Chunk, Opt, false, Lean, Nan, F16, Compact>),
                static_cast<int>(Waves * 32U), 0) != hipSuccess) return Capacity{};
        if (c.units < 1 || c.per_unit < 1) return Capacity{};
        c.blocks = static_cast<std::uint64_t>(c.units) * static_cast<std::uint64_t>(c.per_unit);
        return c;
    }();
    if (capacity.blocks == 0U) return false;
    const auto grid = ops::recur::gdn_core::core_grid(capacity.blocks, blocks, qpf2k_gdn_coop_launch(), qpf2k_gdn_core_pairwise());
    const bool ok = grid != ops::recur::gdn_core::CoreGrid::declined;
    static std::mutex printed_mutex;
    static std::vector<std::uint32_t> printed;
    bool first = false;
    {
        const std::lock_guard<std::mutex> lock(printed_mutex);
        first = std::find(printed.begin(), printed.end(), blocks) == printed.end();
        if (first) printed.push_back(blocks);
    }
    if (first)
        std::fprintf(stderr, "QPF2K GDN core residency (%u columns per lane group, nan %u%s%s): units %d blocks/unit %d need %u -> %s\n", Cc,
            Nan, Rows != 16U ? "" : (OptBits & 2048U) != 0U ? ", chunk 16 single stage unpadded" : ", chunk 16 single stage",
            Compact ? ", BF16 workspace" : "", capacity.units, capacity.per_unit, blocks,
            grid == ops::recur::gdn_core::CoreGrid::pairwise ? "fused core (pairwise grid: more blocks than fit at once)"
            : ok ? "fused core" : Rows == 16U ? "not this variant" : "unfused kernels");
    return ok;
}
// The decay-NaN dispatch core (lean, 2 columns, Nan 1 / 2) in the workspace format of the call. The BF16 workspace
// (STRIX_GDN_PREFILL_BF16_WORKSPACE, opt-in) is instantiated for these cores only, the default parts route; under it
// every other fused core form gives way to the unfused row kernels, which read both formats.
template <GdnRecurrentStorage S, unsigned Chunk, unsigned Opt, unsigned Nan, bool F16>
const void* qpf2k_dispatch_core(bool compact) {
    static_assert(Nan == 1U || Nan == 2U);
    if (compact) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, kQpf2kCoreWaves, Chunk, Opt, false, 1U, Nan, F16, kGdnCompact>);
    return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, kQpf2kCoreWaves, Chunk, Opt, false, 1U, Nan, F16>);
}
// The projection must not borrow tiled::scratch: another projection can grow and release it.
// Calls on a stream reuse these owned rows only after that stream's preceding projection.
struct Qpf2kCore16Route {
    GdnOutputTiledSite site{};
    _Float16* a16 = nullptr;                 // non-null only after a supported lean core selects this route
    std::uint32_t rows = 0U;                 // leading rows handled by core16 (count, or wmma_prefix_rows on off-grid calls)
    unsigned form = 4U, raster = 2U;
};
// CORE16 row pitch: the dense value width value_heads x value_head_dim (GdnHeadDims) plus the tiled reader's pad, the
// same pitch q8_rows::tiled reads the output site (width value_width) with.
std::uint32_t qpf2k_core16_pitch(const GdnKnownWindowRow& first) {
    return q8_rows::tiled::scratch_pitch(static_cast<std::uint32_t>(GdnHeadDims::value_width(first.value_heads)));
}
_Float16* qpf2k_core16_scratch(hipStream_t stream, std::uint32_t rows, std::uint32_t pitch) {
    struct Slot { void* p = nullptr; std::uint64_t bytes = 0; };
    static std::mutex mutex;
    static std::vector<std::pair<hipStream_t, Slot>> pool;
    const std::lock_guard lock(mutex);
    auto it = std::find_if(pool.begin(), pool.end(), [&](const auto& entry) { return entry.first == stream; });
    if (it == pool.end()) it = pool.emplace(pool.end(), stream, Slot{});
    auto& s = it->second;
    const auto bytes = (static_cast<std::uint64_t>(rows) + q8_rows::tiled::kBM - 1U) / q8_rows::tiled::kBM *
        q8_rows::tiled::kBM * pitch * 2U;
    if (s.bytes < bytes) {
        if (s.p) {
            check_hip(hipStreamSynchronize(stream), "qpf2k GDN core16 scratch drain");
            check_hip(hipFree(s.p), "qpf2k GDN core16 scratch release");
            s = {};
        }
        check_hip(hipMalloc(&s.p, bytes), "qpf2k GDN core16 scratch allocation");
        s.bytes = bytes;
    }
    return static_cast<_Float16*>(s.p);
}
void enqueue_gdn_prefill_core_rows(const std::vector<std::array<GdnKnownWindowRow, 8U>>& tiles,
    const GdnPrefillRows& strided, std::uint64_t input_stride, const HipGdnLauncherConfig& config, const q8_rows::DenseA8Slot* fused_a8,
    unsigned qpf2k = qpf2k_gdn_parts(), Qpf2kCore16Route* core16 = nullptr, const std::uint16_t* x16 = nullptr,
    const std::uint16_t* projection_edges = nullptr, GdnOutPrologueFork* prologue = nullptr) {
    const auto stream = hip_execution_stream();
    const auto& first = tiles[0][0];
    const auto count = static_cast<std::uint32_t>(tiles.size() * 8U);
    // The FAST chunked route replaces conv + recurrence + norm after the gates: no fused qpf2k core.
    const bool fp16_chunk = gdn_fp16_chunk_enabled(first, strided);
    if (prologue && !fp16_chunk) {
        // Only the chunk route has the raw-core scan: any other route reads z in its own epilogue, after the join.
        gdn_out_prologue_join(*prologue, stream, "GDN output prologue join (route without the prologue)");
        prologue = nullptr;
    }
    if (fp16_chunk && config.model.recurrent_state != RecurrentStateType::f32) qpf2k &= ~5U;
    if (qpf2k & 5U) refuse_non_f32_state(config, "STRIX_QPF2K_GDN");  // cols (1) and fused core (4) read the state as FP32
    if (fp16_chunk) qpf2k &= ~4U;
    // STRIX_GDN_DECAY_INPUT_HEADS: beta/alpha outputs per gates block (1|2|4, default 2; must divide the head count).
    static const auto gate_heads_env = 1U << strix::env_choice("STRIX_GDN_DECAY_INPUT_HEADS", 1, {"1", "2", "4"});
    const auto gate_heads = first.value_heads % gate_heads_env ? 1U : gate_heads_env;
    const auto gates = [&]<unsigned H>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_gates_kernel<8U, H>), dim3(first.value_heads * 2U / H, count / 8U),
            dim3(kProjectionThreads), 0, stream, reinterpret_cast<const std::uint16_t*>(first.input.address), input_stride,
            reinterpret_cast<const float*>(first.tensors.beta.runtime->address),
            reinterpret_cast<const float*>(first.tensors.alpha.runtime->address), strided,
            reinterpret_cast<const void*>(first.tensors.dt.runtime->address), small_weight_kind(first.tensors.dt.manifest->ggml_type),
            reinterpret_cast<const void*>(first.tensors.a.runtime->address), small_weight_kind(first.tensors.a.manifest->ggml_type),
            first.hidden, first.value_heads);
    };
    // STRIX_GDN_GATES_ROWS=1: gdn_gates::gdn_gates_rows_kernel (the same chains, tree and transform; all rows of 16-row
    // tiles share their staged inputs and the weights of 16 outputs).
    static const bool gates_rows = strix::envcfg::flag("STRIX_GDN_GATES_ROWS", false);
    constexpr unsigned GatesRB = 16U, GatesO = 4U, GatesS = 4U, GatesC = 8U;
    const bool q8_gates = gdn_prefill_q8_gates(first);
    const bool rows_fit = !q8_gates && gates_rows && count >= 256U && count % GatesRB == 0U && first.hidden % gdn_gates::kChains == 0U &&
        (first.value_heads * 2U) % (GatesO * GatesS) == 0U && input_stride % 8U == 0U &&
        reinterpret_cast<std::uintptr_t>(first.input.address) % 16U == 0U;
    constexpr unsigned QGatesO = 1U, QGatesW = 8U, QGatesRC = 4U, QGatesRB = 64U;
    // Keep 2048 opt-in pending device parity. Eight steps per chain, same 256-leaf reduction.
    static const bool gates_2048 = strix::envcfg::flag("STRIX_QPF2K_GDN_GATES_2048", false);
    const bool qpf2k_gates = !q8_gates && (qpf2k & 2U) &&
        (first.hidden == 2560U || (first.hidden == 2048U && gates_2048)) && count % QGatesRB == 0U &&
        (first.value_heads * 2U) % (QGatesO * QGatesW) == 0U && input_stride % 8U == 0U &&
        reinterpret_cast<std::uintptr_t>(first.input.address) % 16U == 0U;
    // STRIX_QPF2K_GDN_GATES_BATCH=1: the same kernel with Sched bit 4 (dt/a preloaded, transforms across lanes).
    static const bool gates_batch_env = ::strix::qpf2k::flag("STRIX_QPF2K_GDN_GATES_BATCH", false);
    const bool gates_batch = gates_batch_env && !qpf2k::suppressed(qpf2k::Item::gdn_gates_batch);
    // FAST gdn_gates_f16 (STRIX_PREFILL_GDN_GATES_F16=1, default OFF): only inside the FAST gdn_fp16_chunk route; the gates
    // product on the shared dense FP16 core with the incumbent epilogue (qpf2k_gdn::gates_f16). Changes logits (gatef16).
    const bool gates_f16 = !q8_gates && fp16_chunk &&
        strix::prefill_option_enabled(strix::PrefillOption::gdn_gates_f16) &&
        qpf2k_gdn::gates_f16::supported(first.hidden, first.value_heads, count, input_stride, reinterpret_cast<const void*>(first.input.address));
    if (gates_f16)
        qpf2k_gdn::gates_f16::launch(
            {reinterpret_cast<const std::uint16_t*>(first.input.address), input_stride,
             reinterpret_cast<const float*>(first.tensors.beta.runtime->address),
             reinterpret_cast<const float*>(first.tensors.alpha.runtime->address), first.hidden, first.value_heads, 0U, 0U},
            {strided, reinterpret_cast<const void*>(first.tensors.dt.runtime->address), small_weight_kind(first.tensors.dt.manifest->ggml_type),
             reinterpret_cast<const void*>(first.tensors.a.runtime->address), small_weight_kind(first.tensors.a.manifest->ggml_type),
             first.value_heads, 0U},
            count, stream);
    else if (qpf2k_gates) {
        const auto launch = [&]<unsigned Width, unsigned Sched>() {
            static_assert(QGatesW * 32U == kProjectionThreads);
            static_assert(QGatesRC * Width * sizeof(float) <= 40U * 1024U);  // incumbent LDS footprint
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_gdn::gdn_qpf2k_gates_kernel<QGatesO, QGatesW, QGatesRC, QGatesRB, Width, Sched>),
                dim3(first.value_heads * 2U / (QGatesO * QGatesW), count / QGatesRB), dim3(QGatesW * 32U), 0, stream,
                reinterpret_cast<const std::uint16_t*>(first.input.address), input_stride,
                reinterpret_cast<const float*>(first.tensors.beta.runtime->address),
                reinterpret_cast<const float*>(first.tensors.alpha.runtime->address), strided,
                reinterpret_cast<const void*>(first.tensors.dt.runtime->address), small_weight_kind(first.tensors.dt.manifest->ggml_type),
                reinterpret_cast<const void*>(first.tensors.a.runtime->address), small_weight_kind(first.tensors.a.manifest->ggml_type),
                first.value_heads);
        };
        const auto dispatch = [&]<unsigned Width>() {
            if (gates_batch) launch.template operator()<Width, 4U>();
            else launch.template operator()<Width, 0U>();
        };
        if (first.hidden == 2048U) dispatch.template operator()<2048U>();
        else dispatch.template operator()<2560U>();
    }
    if (gates_f16) qpf2k_gdn_witness("gates f16_dense_tall (FAST gdn_gates_f16)", count);
    else if (qpf2k_gates) qpf2k_gdn_witness(gates_batch ? "gates gdn_qpf2k_gates_kernel<1,8,4,64,batch>" : "gates gdn_qpf2k_gates_kernel<1,8,4,64>", count);
    else if (q8_gates) enqueue_gdn_prefill_q8_gates(tiles, strided, config, stream, true);
    else if (rows_fit)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_gates::gdn_gates_rows_kernel<GatesRB, GatesO, GatesS, GatesC>),
            dim3(first.value_heads * 2U / (GatesO * GatesS), count / GatesRB), dim3(GatesS * 256U), 0, stream,
            reinterpret_cast<const std::uint16_t*>(first.input.address), input_stride,
            reinterpret_cast<const float*>(first.tensors.beta.runtime->address),
            reinterpret_cast<const float*>(first.tensors.alpha.runtime->address), strided,
            reinterpret_cast<const void*>(first.tensors.dt.runtime->address), small_weight_kind(first.tensors.dt.manifest->ggml_type),
            reinterpret_cast<const void*>(first.tensors.a.runtime->address), small_weight_kind(first.tensors.a.manifest->ggml_type),
            first.hidden, first.value_heads);
    else if (gate_heads == 2U) gates.template operator()<2U>();
    else if (gate_heads == 4U) gates.template operator()<4U>();
    else gates.template operator()<1U>();
    check_hip(hipGetLastError(), "GDN prefill F32 gate rows launch");
    // qpf2k fused core (bit 4): replaces the conv, recurrence and gated-norm launches below.
    {
        auto* matrix_state = reinterpret_cast<float*>(first.matrix_state.address);
        const bool vk = config.recurrent_storage == GdnRecurrentStorage::value_key;
        const auto blocks = first.value_heads * 2U;
        const bool pipe = qpf2k & 8U, lean = (qpf2k & 16U) && !pipe;
        // bits 32 / 64 (gdn-dense): decay-NaN dispatch / 4 columns per lane group, lean epilogue only. Both launch modes
        // check capacity for every kernel (Nan 1 and 2 with dispatch, else Nan 3); a 4-column core that does not
        // fit falls back to the 2-column core.
        // BF16 workspace: only the 2-column decay-NaN dispatch cores (qpf2k_dispatch_core); every other form runs unfused.
        const bool compact = strided.compact.qkv != nullptr;
        const auto fits_of = [&]<unsigned Cc, unsigned Nan>() {
            if constexpr (Cc == 2U && (Nan == 1U || Nan == 2U)) {
                if (compact)
                    return vk ? qpf2k_core_fits<GdnRecurrentStorage::value_key, 1U, Cc, Nan, false, 0U, 0U, kGdnCompact>(blocks)
                              : qpf2k_core_fits<GdnRecurrentStorage::key_value, 1U, Cc, Nan, false, 0U, 0U, kGdnCompact>(blocks);
            }
            return vk ? qpf2k_core_fits<GdnRecurrentStorage::value_key, 1U, Cc, Nan>(blocks) : qpf2k_core_fits<GdnRecurrentStorage::key_value, 1U, Cc, Nan>(blocks);
        };
        const bool dispatch_bit = lean && (qpf2k & 32U);
        // bit 128: witness core (Nan 4, G-lane layout) + pinned Nan 2 fallback guarded by the witness;
        // both launch modes check the 2-column Nan 2 kernel's capacity too.
        const unsigned kr_g = qpf2k_kr_g(), kr_opt = qpf2k_kr_opt();
        const bool witness = !compact && lean && (qpf2k & 128U) && !(qpf2k & 64U) &&
            (vk ? (kr_g == 16U ? qpf2k_kr_fits<GdnRecurrentStorage::value_key, 16U>(blocks) : kr_g == 8U ? qpf2k_kr_fits<GdnRecurrentStorage::value_key, 8U>(blocks)
                                 : (kr_opt == 1398U ? qpf2k_kr_fits<GdnRecurrentStorage::value_key, 4U, 1398U>(blocks)
                                 : kr_opt == 886U ? qpf2k_kr_fits<GdnRecurrentStorage::value_key, 4U, 886U>(blocks)
                                 : kr_opt == 374U ? qpf2k_kr_fits<GdnRecurrentStorage::value_key, 4U, 374U>(blocks) : qpf2k_kr_fits<GdnRecurrentStorage::value_key, 4U>(blocks)))
                : (kr_g == 16U ? qpf2k_kr_fits<GdnRecurrentStorage::key_value, 16U>(blocks) : kr_g == 8U ? qpf2k_kr_fits<GdnRecurrentStorage::key_value, 8U>(blocks)
                                 : (kr_opt == 1398U ? qpf2k_kr_fits<GdnRecurrentStorage::key_value, 4U, 1398U>(blocks)
                                 : kr_opt == 886U ? qpf2k_kr_fits<GdnRecurrentStorage::key_value, 4U, 886U>(blocks)
                                 : kr_opt == 374U ? qpf2k_kr_fits<GdnRecurrentStorage::key_value, 4U, 374U>(blocks) : qpf2k_kr_fits<GdnRecurrentStorage::key_value, 4U>(blocks)))) &&
            fits_of.template operator()<2U, 2U>();
        Qpf2kWitnessScratch witness_scratch{};
        const std::uint64_t witness_state_elems = std::uint64_t{first.value_heads} * 128U * 128U;
        const std::uint64_t witness_conv_elems = (std::uint64_t{first.key_heads} * 2U * 128U + std::uint64_t{first.value_heads} * 128U) * kGdnRowSpanKernel;
        if (witness) {
            try { witness_scratch = qpf2k_witness_scratch(stream, witness_state_elems * 4U, witness_conv_elems * 2U); }
            catch (const std::exception&) { witness_scratch = {}; (void)hipGetLastError(); }   // clear the failed allocation
        }
        const bool witness_ok = witness && witness_scratch.state != nullptr;
        const bool four = !compact && lean && (qpf2k & 64U) &&
            (dispatch_bit ? fits_of.template operator()<4U, 1U>() && fits_of.template operator()<4U, 2U>() : fits_of.template operator()<4U, 3U>());
        const bool dispatch = !witness_ok && dispatch_bit &&
            (four || (fits_of.template operator()<2U, 1U>() && fits_of.template operator()<2U, 2U>()));
        const bool fits = witness_ok || four || dispatch
                        || (!compact && (lean ? (vk ? qpf2k_core_fits<GdnRecurrentStorage::value_key, 1U>(blocks) : qpf2k_core_fits<GdnRecurrentStorage::key_value, 1U>(blocks))
                                 : (vk ? qpf2k_core_fits<GdnRecurrentStorage::value_key>(blocks) : qpf2k_core_fits<GdnRecurrentStorage::key_value>(blocks))));
        if ((qpf2k & 4U) && !fused_a8 && count % 8U == 0U && count >= 8U && first.head_dim == GdnHeadDims::value_head_dim && fits) {
            // Check the actual FP16 variants in both launch modes before replacing any FP32 stores.
            const auto fits16 = [&]<unsigned Cc, unsigned Nan>() {
                if constexpr (Cc == 2U && (Nan == 1U || Nan == 2U)) {
                    if (compact)
                        return vk ? qpf2k_core_fits<GdnRecurrentStorage::value_key, 1U, Cc, Nan, true, 0U, 0U, kGdnCompact>(blocks)
                                  : qpf2k_core_fits<GdnRecurrentStorage::key_value, 1U, Cc, Nan, true, 0U, 0U, kGdnCompact>(blocks);
                }
                return vk ? qpf2k_core_fits<GdnRecurrentStorage::value_key, 1U, Cc, Nan, true>(blocks)
                          : qpf2k_core_fits<GdnRecurrentStorage::key_value, 1U, Cc, Nan, true>(blocks);
            };
            const auto kr_fits16 = [&]<GdnRecurrentStorage S>() {
                if (kr_g == 16U) return qpf2k_kr_fits<S, 16U, kQpf2kKrOpt<16U>, true>(blocks);
                if (kr_g == 8U) return qpf2k_kr_fits<S, 8U, kQpf2kKrOpt<8U>, true>(blocks);
                if (kr_opt == 374U) return qpf2k_kr_fits<S, 4U, 374U, true>(blocks);
                if (kr_opt == 118U) return qpf2k_kr_fits<S, 4U, 118U, true>(blocks);
                return false;   // Opt 886 / 1398 remain FP32-only.
            };
            const bool f16 = core16 && lean && (witness_ok
                ? (vk ? kr_fits16.template operator()<GdnRecurrentStorage::value_key>()
                      : kr_fits16.template operator()<GdnRecurrentStorage::key_value>()) && fits16.template operator()<2U, 2U>()
                : (four
                ? (dispatch ? fits16.template operator()<4U, 1U>() && fits16.template operator()<4U, 2U>() : fits16.template operator()<4U, 3U>())
                : (dispatch ? fits16.template operator()<2U, 1U>() && fits16.template operator()<2U, 2U>() : fits16.template operator()<2U, 3U>())));
            if (f16) core16->a16 = qpf2k_core16_scratch(stream, core16->rows, qpf2k_core16_pitch(first));
            // Chunk-16 core: the dispatched 2-column block pairs (Nan 2 / Nan 1) with 16-row chunks and one stage (half the
            // barriers and norm exchanges per row; the same per-row work, bit-identical outputs, so the choice is per call)
            // when the call's rows are a multiple of 16 (both modes: same capacity admission): padded rows (Opt 6) if they fit,
            // else (forced only) unpadded (Opt 2054); else the 8-row kernels. The norm ring is sized for 16 rows only for such a call.
            // STRIX_QPF2K_GDN_CHUNK16: unset = auto (calls of at most kQpf2kChunk16MaxRows rows, or
            // STRIX_QPF2K_GDN_CHUNK16_MAX_ROWS), 1 = every eligible call, 0 = off (8-row kernels). Off under the baseline,
            // STRIX_QPF2K_DEFAULTS=0 and GSQ models (code-default exact item, --print-effective-config long_context_items).
            static const bool chunk16_on = qpf2k::long_context_item_enabled("STRIX_QPF2K_GDN_CHUNK16", false);
            static const bool chunk16_forced = strix::envcfg::flag("STRIX_QPF2K_GDN_CHUNK16", false);
            static const std::uint32_t chunk16_max_rows = [] {
                const char* v = ::strix::levers::raw("STRIX_QPF2K_GDN_CHUNK16_MAX_ROWS");
                const long long n = v ? std::atoll(v) : static_cast<long long>(kQpf2kChunk16MaxRows);
                return n >= 0 && n <= 0xffffffffLL ? static_cast<std::uint32_t>(n) : kQpf2kChunk16MaxRows;
            }();
            const auto chunk16_fits = [&]<GdnRecurrentStorage S, bool F16, unsigned Bits, bool Compact = false>() {
                return qpf2k_core_fits<S, 1U, 2U, 1U, F16, 16U, Bits, Compact>(blocks) && qpf2k_core_fits<S, 1U, 2U, 2U, F16, 16U, Bits, Compact>(blocks);
            };
            const auto chunk16_fits_of = [&]<unsigned Bits>() {
                if constexpr (Bits == 0U) {   // BF16 workspace: padded rows only
                    if (compact)
                        return vk ? (f16 ? chunk16_fits.template operator()<GdnRecurrentStorage::value_key, true, Bits, kGdnCompact>()
                                         : chunk16_fits.template operator()<GdnRecurrentStorage::value_key, false, Bits, kGdnCompact>())
                                  : (f16 ? chunk16_fits.template operator()<GdnRecurrentStorage::key_value, true, Bits, kGdnCompact>()
                                         : chunk16_fits.template operator()<GdnRecurrentStorage::key_value, false, Bits, kGdnCompact>());
                }
                return vk ? (f16 ? chunk16_fits.template operator()<GdnRecurrentStorage::value_key, true, Bits>()
                                 : chunk16_fits.template operator()<GdnRecurrentStorage::value_key, false, Bits>())
                          : (f16 ? chunk16_fits.template operator()<GdnRecurrentStorage::key_value, true, Bits>()
                                 : chunk16_fits.template operator()<GdnRecurrentStorage::key_value, false, Bits>());
            };
            const bool chunk16_route = chunk16_on && !qpf2k::gsq_model && !qpf2k::suppressed(qpf2k::Item::gdn) && dispatch && !four &&
                !witness_ok && lean && count % 16U == 0U && (chunk16_forced || count <= chunk16_max_rows);
            const bool chunk16_padded = chunk16_route && chunk16_fits_of.template operator()<0U>();
            // the unpadded rows (bank conflicts) measured slower than the 8-row kernels: only when forced (STRIX_QPF2K_GDN_CHUNK16=1)
            const bool chunk16_unpadded = chunk16_route && chunk16_forced && !compact && !chunk16_padded && chunk16_fits_of.template operator()<2048U>();
            const bool chunk16 = chunk16_padded || chunk16_unpadded;
            const auto qk_channels = first.key_heads * 2U * 128U;
            const unsigned segs = count >= 64U * kQpf2kSegments ? kQpf2kSegments : 1U;
            const unsigned seg_rows = (count / segs + 31U) / 32U * 32U, nseg = (count + seg_rows - 1U) / seg_rows;
            const auto scratch = chunk16
                ? qpf2k_core_scratch(stream, first.value_heads, std::uint64_t{kQpf2kSegments} * 3U * qk_channels * 2U, 16U)
                : qpf2k_core_scratch(stream, first.value_heads, std::uint64_t{kQpf2kSegments} * 3U * qk_channels * 2U);
            auto* conv_state = reinterpret_cast<std::uint16_t*>(first.conv_state.address);
            const void* conv_w = reinterpret_cast<const void*>(first.tensors.conv.runtime->address);
            const auto conv_kind = small_weight_kind(first.tensors.conv.manifest->ggml_type);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_gdn::gdn_qk_boundary_kernel<>), dim3(16, nseg), dim3(256), 0, stream, strided, seg_rows,
                qk_channels, static_cast<const std::uint16_t*>(conv_state), scratch.side);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_gdn::gdn_qk_conv_kernel<8U, 32U>), dim3(first.key_heads * 2U, nseg), dim3(256), 0, stream,
                strided, count, seg_rows, conv_state, static_cast<const std::uint16_t*>(scratch.side), conv_w, conv_kind, first.key_heads,
                first.head_dim, config.model.gdn_qk_l2_epsilon);
            check_hip(hipGetLastError(), "qpf2k GDN q/k conv launch");
            check_hip(hipMemsetAsync(scratch.exchange.published, 0, std::uint64_t{first.value_heads} * 2U * 2U * 4U + 16U, stream),
                "qpf2k GDN exchange reset");   // counters + decay-NaN flag + NaN witness + two per-launch ticket words
            if (dispatch) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_gdn::gdn_decay_nan_kernel<>), dim3(64), dim3(256), 0, stream, strided, count,
                    first.value_heads, const_cast<unsigned*>(scratch.exchange.decay_nan));
                check_hip(hipGetLastError(), "qpf2k GDN decay-NaN flag launch");
            }
            auto rows_arg = strided; auto count_arg = count; auto* state_arg = matrix_state; auto key_heads_arg = first.key_heads;
            auto* conv_arg = conv_state; auto conv_w_arg = conv_w; auto conv_kind_arg = conv_kind;
            const void* norm_w = reinterpret_cast<const void*>(first.tensors.norm.runtime->address);
            auto norm_kind = small_weight_kind(first.tensors.norm.manifest->ggml_type);
            float eps = config.model.rms_norm_epsilon; auto xch = scratch.exchange;
            if (f16) {
                xch.core16 = core16->a16;
                xch.core16_pitch = qpf2k_core16_pitch(first);
                xch.core16_rows = core16->rows;
                xch.core16_overflow = q8_rows::dense_f16_overflow_counter();
            }
            void* args[] = {&rows_arg, &count_arg, &state_arg, &key_heads_arg, &conv_arg, &conv_w_arg, &conv_kind_arg, &norm_w, &norm_kind,
                &eps, &xch};
            using KV = std::integral_constant<GdnRecurrentStorage, GdnRecurrentStorage::key_value>;
            const void* kernel = lean ? (vk ? reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<GdnRecurrentStorage::value_key, 4U, 2U, kQpf2kCoreWaves, 8U, 2U, false, 1U>)
                                            : reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<KV::value, 4U, 2U, kQpf2kCoreWaves, 8U, 2U, false, 1U>))
                               : vk ? (pipe ? reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<GdnRecurrentStorage::value_key, 4U, 2U, kQpf2kCoreWaves, 8U, 2U, true>)
                                            : reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<GdnRecurrentStorage::value_key, 4U, 2U, kQpf2kCoreWaves, 8U, 2U>))
                                    : (pipe ? reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<KV::value, 4U, 2U, kQpf2kCoreWaves, 8U, 2U, true>)
                                            : reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<KV::value, 4U, 2U, kQpf2kCoreWaves, 8U, 2U>));
            if (f16) kernel = vk
                ? reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<GdnRecurrentStorage::value_key, 4U, 2U, kQpf2kCoreWaves, 8U, 2U, false, 1U, 3U, true>)
                : reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<KV::value, 4U, 2U, kQpf2kCoreWaves, 8U, 2U, false, 1U, 3U, true>);
            // gdn-dense variants (lean only): Nan 2 (pinned, runs iff the flag is set) then Nan 1 (VOPD, runs iff clear).
            const auto variant = [&]<GdnRecurrentStorage S, unsigned Nan>() -> const void* {
                if (f16) {
                    if (four) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 4U, 2U, 4U, 6U, false, 1U, Nan, true>);
                    if constexpr (Nan != 3U) return qpf2k_dispatch_core<S, 8U, 6U, Nan, true>(compact);
                    return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, kQpf2kCoreWaves, 8U, 6U, false, 1U, Nan, true>);
                }
                if (four) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 4U, 2U, 4U, 6U, false, 1U, Nan>);
                if constexpr (Nan != 3U) return qpf2k_dispatch_core<S, 8U, 6U, Nan, false>(compact);
                // t1 (bench): the post-order tree (Opt 6, 201 VGPRs) is faster than Opt 2 at 2 columns too (9.92 vs 10.10 ms per 8K call)
                return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, kQpf2kCoreWaves, 8U, 6U, false, 1U, Nan>);
            };
            const auto chunk16_variant = [&]<GdnRecurrentStorage S, unsigned Nan>() -> const void* {
                if (chunk16_unpadded) {
                    if (f16) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, kQpf2kCoreWaves, 16U, 2054U, false, 1U, Nan, true>);
                    return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, kQpf2kCoreWaves, 16U, 2054U, false, 1U, Nan>);
                }
                if (f16) return qpf2k_dispatch_core<S, 16U, 6U, Nan, true>(compact);
                return qpf2k_dispatch_core<S, 16U, 6U, Nan, false>(compact);
            };
            const unsigned threads = four ? 64U : kQpf2kCoreWaves * 32U;
            if (witness_ok) {
                const std::uint64_t state_elems = witness_state_elems;
                const auto& ws = witness_scratch;
                xch.state_out = ws.state; xch.conv_out = ws.conv;
                const auto kr_of = [&]<GdnRecurrentStorage S, bool F16 = false>() -> const void* {
                    if (kr_g == 16U) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 16U, 8U, 4U, 8U, kQpf2kKrOpt<16U>, false, 1U, 4U, F16>);
                    if (kr_g == 8U) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 8U, 4U, 4U, 8U, kQpf2kKrOpt<8U>, false, 1U, 4U, F16>);
                    if constexpr (!F16) {
                        if (kr_opt == 1398U) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, 4U, 8U, 1398U, false, 1U, 4U, F16>);
                        if (kr_opt == 886U) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, 4U, 8U, 886U, false, 1U, 4U, F16>);
                    }
                    if (kr_opt == 374U) return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, 4U, 8U, 374U, false, 1U, 4U, F16>);
                    return reinterpret_cast<const void*>(&qpf2k_gdn::gdn_core_kernel<S, 4U, 2U, 4U, 8U, kQpf2kKrOpt<4U>, false, 1U, 4U, F16>);
                };
                const void* kr = f16
                    ? (vk ? kr_of.template operator()<GdnRecurrentStorage::value_key, true>() : kr_of.template operator()<KV::value, true>())
                    : (vk ? kr_of.template operator()<GdnRecurrentStorage::value_key>() : kr_of.template operator()<KV::value>());
                qpf2k_core_launch(kr, blocks, 128U, args, stream, "qpf2k GDN witness core launch");
                // fallback: pinned Nan 2 (exact for every input) from the untouched live state, iff the witness is set; its
                // exchange counters continue from the witness kernel's (count / 8 chunks published and consumed per block).
                // Witness excludes bit 64, so variant selects 2 columns and inherits f16 for a full core16 replay.
                xch.base = count / 8U; xch.decay_nan = xch.witness;
                ++xch.arrival;
                const void* pinned = vk ? variant.template operator()<GdnRecurrentStorage::value_key, 2U>() : variant.template operator()<KV::value, 2U>();
                qpf2k_core_launch(pinned, blocks, threads, args, stream, "qpf2k GDN witness fallback launch");
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_gdn::gdn_witness_commit_kernel<>), dim3(256), dim3(256), 0, stream,
                    static_cast<const unsigned*>(xch.witness), static_cast<const float*>(ws.state), matrix_state, state_elems / 4U,
                    static_cast<const std::uint16_t*>(ws.conv), conv_state, std::uint64_t{first.key_heads} * 2U * 128U * kGdnRowSpanKernel,
                    std::uint64_t{first.value_heads} * 128U * kGdnRowSpanKernel);
                check_hip(hipGetLastError(), "qpf2k GDN witness commit launch");
                qpf2k_gdn_witness(kr_g == 16U ? "recurrence gdn_core_kernel<16,8,4,8,6,lean,witness> + pinned fallback (fused conv + norm)"
                                  : kr_g == 8U ? "recurrence gdn_core_kernel<8,4,4,8,6,lean,witness> + pinned fallback (fused conv + norm)"
                                                : kr_opt == 1398U ? "recurrence gdn_core_kernel<4,2,4,8,1398,lean,witness> + pinned fallback (pending sigmoid + deferred norm)"
                                                : kr_opt == 886U ? "recurrence gdn_core_kernel<4,2,4,8,886,lean,witness> + pinned fallback (packed conv + deferred norm)"
                                               : kr_opt == 374U ? "recurrence gdn_core_kernel<4,2,4,8,374,lean,witness> + pinned fallback (fused conv + norm)"
                                               : "recurrence gdn_core_kernel<4,2,4,8,118,lean,witness> + pinned fallback (fused conv + norm)", count);
                return;
            }
            if (chunk16) {
                const void* pinned = vk ? chunk16_variant.template operator()<GdnRecurrentStorage::value_key, 2U>()
                                        : chunk16_variant.template operator()<KV::value, 2U>();
                const void* paired = vk ? chunk16_variant.template operator()<GdnRecurrentStorage::value_key, 1U>()
                                        : chunk16_variant.template operator()<KV::value, 1U>();
                qpf2k_core_launch(pinned, blocks, threads, args, stream, "qpf2k GDN fused core launch (chunk 16 pinned)");
                ++xch.arrival;
                qpf2k_core_launch(paired, blocks, threads, args, stream, "qpf2k GDN fused core launch (chunk 16 paired)");
            } else if (dispatch) {
                const void* pinned = vk ? variant.template operator()<GdnRecurrentStorage::value_key, 2U>() : variant.template operator()<KV::value, 2U>();
                const void* paired = vk ? variant.template operator()<GdnRecurrentStorage::value_key, 1U>() : variant.template operator()<KV::value, 1U>();
                qpf2k_core_launch(pinned, blocks, threads, args, stream, "qpf2k GDN fused core launch (pinned)");
                ++xch.arrival;
                qpf2k_core_launch(paired, blocks, threads, args, stream, "qpf2k GDN fused core launch (paired)");
            } else if (four) {
                const void* k4 = vk ? variant.template operator()<GdnRecurrentStorage::value_key, 3U>() : variant.template operator()<KV::value, 3U>();
                qpf2k_core_launch(k4, blocks, threads, args, stream, "qpf2k GDN fused core launch (4 columns)");
            } else
            qpf2k_core_launch(kernel, blocks, kQpf2kCoreWaves * 32U, args, stream, "qpf2k GDN fused core launch");
            if (chunk16)
                qpf2k_gdn_witness(chunk16_unpadded ? "recurrence gdn_core_kernel<4,2,4,16,2054,lean> x decay-NaN dispatch (chunk 16, single stage, unpadded)"
                                                   : "recurrence gdn_core_kernel<4,2,4,16,6,lean> x decay-NaN dispatch (chunk 16, single stage)", count);
            else if (four || dispatch)
                qpf2k_gdn_witness(four && dispatch ? "recurrence gdn_core_kernel<4,4,2,4,6,lean> x decay-NaN dispatch (fused conv + norm)"
                                  : four ? "recurrence gdn_core_kernel<4,4,2,4,6,lean> (fused conv + norm, 4 columns per lane group)"
                                         : "recurrence gdn_core_kernel<4,2,4,8,6,lean> x decay-NaN dispatch (fused conv + norm)", count);
            else
            qpf2k_gdn_witness(lean ? "recurrence gdn_core_kernel<4,2,4,8,2,lean> (fused conv + norm, lean epilogue)"
                              : pipe ? "recurrence gdn_core_kernel<4,2,4,8,2,pipe> (fused conv + pipelined norm)"
                                     : "recurrence gdn_core_kernel<4,2,4,8,2> (fused conv + norm)", count);
            return;
        }
    }
    // The chunk route fuses convolution into preparation and gated norm (+ A8 / CORE16) into the scan.
    if (fp16_chunk) {
        auto* matrix = reinterpret_cast<float*>(first.matrix_state.address);
        auto* conv_state = reinterpret_cast<std::uint16_t*>(first.conv_state.address);
        const auto z_offset = projection_edges ? 0U : first.conv_width;
        const std::uint64_t x16_width = static_cast<std::uint64_t>(z_offset) + first.value_width;
        const void* conv_w = reinterpret_cast<const void*>(first.tensors.conv.runtime->address);
        const auto conv_kind = small_weight_kind(first.tensors.conv.manifest->ggml_type);
        if (prologue) {
            // Output prologue route: the scan stores raw O rows and never reads z, so it runs beside the z projection
            // on the side stream. It runs in spans of whole chunks into one scratch; the join precedes the first
            // span's gated norm, which reads that scratch and writes the output projection's operand.
            if (!x16 || !projection_edges || fused_a8) throw std::logic_error("GDN output prologue bound without its decoupled projection");
            const auto plan = gprologue::span_plan(gdn_out_prologue_bytes(), count, first.value_width, gdn_fp16_chunk::chunk_rows());
            if (!plan.admitted()) throw std::logic_error("GDN output prologue bound without an admitted span plan");
            const std::uint64_t raw_stride = first.value_width;
            auto* const raw = static_cast<float*>(gdn_fp16_chunk::persistent_scratch(stream,
                std::uint64_t{plan.span_rows} * gprologue::raw_row_bytes(first.value_width), 2U));
            const std::uint32_t pitch16 = qpf2k_core16_pitch(first);
            _Float16* a16 = nullptr;
            std::uint32_t rows16 = 0U;
            if (core16) {
                core16->a16 = a16 = qpf2k_core16_scratch(stream, core16->rows, pitch16);
                rows16 = core16->rows;
            }
            const void* const norm_w = reinterpret_cast<const void*>(first.tensors.norm.runtime->address);
            const auto norm_kind = small_weight_kind(first.tensors.norm.manifest->ggml_type);
            const auto norm_span = [&](std::uint32_t first_row, std::uint32_t span) {
                gdn_out_prologue_join(*prologue, stream, "GDN output prologue join");
                const std::uint32_t half = first_row < rows16 ? std::min(span, rows16 - first_row) : 0U;
                const gprologue::Rows operand{raw, raw_stride, strided.core + std::uint64_t{first_row} * strided.stride, strided.stride,
                    x16 + z_offset + std::uint64_t{first_row} * x16_width, x16_width,
                    half ? a16 + std::uint64_t{first_row} * pitch16 : nullptr, pitch16, half,
                    half ? q8_rows::dense_f16_overflow_counter() : nullptr};
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gdn_out_prologue_kernel, dim3(gprologue::blocks(span, first.value_heads)),
                    dim3(gprologue::kStripRows * gprologue::kLanes), 0, stream, operand, span, first.value_heads, norm_w, norm_kind,
                    config.model.rms_norm_epsilon);
                check_hip(hipGetLastError(), "GDN gated-norm output prologue launch");
            };
            if (config.recurrent_storage == GdnRecurrentStorage::value_key)
                launch_gdn_fp16_chunk_conv_spans<GdnRecurrentStorage::value_key, RecurrentStateType::f32>(strided, count, matrix, conv_state,
                    conv_w, conv_kind, first.key_heads, first.value_heads, config.model.gdn_qk_l2_epsilon, stream, x16, x16_width, z_offset,
                    projection_edges, raw, raw_stride, plan.span_rows, norm_span);
            else with_state_type(config.model.recurrent_state, [&](auto type) {
                launch_gdn_fp16_chunk_conv_spans<GdnRecurrentStorage::key_value, decltype(type)::value>(strided, count, matrix, conv_state,
                    conv_w, conv_kind, first.key_heads, first.value_heads, config.model.gdn_qk_l2_epsilon, stream, x16, x16_width, z_offset,
                    projection_edges, raw, raw_stride, plan.span_rows, norm_span);
            });
            check_hip(hipGetLastError(), "GDN fp16 chunk conv/recurrence launch (raw core spans)");
            static std::once_flag plan_once;
            std::call_once(plan_once, [&] {
                const auto bytes = gprologue::span_bytes(plan, count, first.value_width, first.matrix_state.bytes);
                std::fprintf(stderr, "GDN output prologue: rows %u in %u span(s) of %u rows, raw-O scratch %llu bytes (declared %llu), "
                    "raw store+load %llu bytes through it, state reload %llu bytes\n", count, plan.spans, plan.span_rows,
                    static_cast<unsigned long long>(bytes.scratch), static_cast<unsigned long long>(gdn_out_prologue_bytes()),
                    static_cast<unsigned long long>(bytes.raw_store_load), static_cast<unsigned long long>(bytes.state_reload));
            });
            qpf2k_gdn_witness(a16 ? "recurrence qwen-gdn-fp16-chunk (raw core spans, z on the side stream) + gated-norm output prologue/CORE16"
                                  : "recurrence qwen-gdn-fp16-chunk (raw core spans, z on the side stream) + gated-norm output prologue", count);
            return;
        }
        GdnFp16NormEpilogue epilogue{strided, reinterpret_cast<const void*>(first.tensors.norm.runtime->address),
            small_weight_kind(first.tensors.norm.manifest->ggml_type), first.head_dim, first.value_heads,
            config.model.rms_norm_epsilon, fused_a8 ? fused_a8->codes : nullptr, fused_a8 ? fused_a8->deltas : nullptr,
            nullptr, 0U, 0U, nullptr};
        if (core16 && !fused_a8) {
            core16->a16 = qpf2k_core16_scratch(stream, core16->rows, qpf2k_core16_pitch(first));
            epilogue.core16 = core16->a16;
            epilogue.core16_pitch = qpf2k_core16_pitch(first);
            epilogue.core16_rows = core16->rows;
            epilogue.core16_overflow = q8_rows::dense_f16_overflow_counter();
        }
        if (config.recurrent_storage == GdnRecurrentStorage::value_key)
            launch_gdn_fp16_chunk_conv_fast<GdnRecurrentStorage::value_key>(strided, count, matrix, conv_state, conv_w, conv_kind,
                first.key_heads, first.value_heads, config.model.gdn_qk_l2_epsilon, stream, epilogue, x16, x16_width, z_offset, projection_edges);
        else with_state_type(config.model.recurrent_state, [&](auto type) {
            launch_gdn_fp16_chunk_conv_fast<GdnRecurrentStorage::key_value, GdnFp16NormEpilogue, decltype(type)::value>(
                strided, count, matrix, conv_state, conv_w, conv_kind, first.key_heads, first.value_heads,
                config.model.gdn_qk_l2_epsilon, stream, epilogue, x16, x16_width, z_offset, projection_edges);
        });
        const unsigned revision = gdn_fp16_chunk::revision();
        if (revision == 4U)
            qpf2k_gdn_witness(epilogue.core16 ? "recurrence qwen-gdn-fp16-chunk rev 4 (C64, norm/CORE16)"
                                              : "recurrence qwen-gdn-fp16-chunk rev 4 (C64, norm)", count);
        else if (revision == 3U)
            qpf2k_gdn_witness(x16 ? (epilogue.core16 ? "recurrence qwen-gdn-fp16-chunk rev 3 (BF16 rows, factored prep + staged scan + norm/CORE16)"
                                                   : "recurrence qwen-gdn-fp16-chunk rev 3 (BF16 rows, factored prep + staged scan + norm)")
                                : (epilogue.core16 ? "recurrence qwen-gdn-fp16-chunk rev 3 (factored prep + staged scan + norm/CORE16)"
                                                   : "recurrence qwen-gdn-fp16-chunk rev 3 (factored prep + staged scan + norm)"), count);
        else qpf2k_gdn_witness(x16 ? (epilogue.core16 ? "recurrence qwen-gdn-fp16-chunk rev 2 (BF16 rows, conv prep + staged scan + norm/CORE16)"
                                                 : "recurrence qwen-gdn-fp16-chunk rev 2 (BF16 rows, conv prep + staged scan + norm)")
                              : (epilogue.core16 ? "recurrence qwen-gdn-fp16-chunk rev 2 (conv prep + staged scan + norm/CORE16)"
                                                 : "recurrence qwen-gdn-fp16-chunk rev 2 (conv prep + staged scan + norm)"), count);
        check_hip(hipGetLastError(), "GDN fp16 chunk conv/recurrence/norm launch");
        return;
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_conv_kernel<8U, 32U>), dim3(first.key_heads * 2U + first.value_heads),
        dim3(256), 0, stream, strided, count, reinterpret_cast<std::uint16_t*>(first.conv_state.address),
        reinterpret_cast<const void*>(first.tensors.conv.runtime->address), small_weight_kind(first.tensors.conv.manifest->ggml_type),
        first.key_heads, first.head_dim, config.model.gdn_qk_l2_epsilon);
    check_hip(hipGetLastError(), "GDN prefill conv rows launch");
    static const auto lanes = 2U << strix::env_choice("STRIX_GDN_LANES", 1, {"2", "4", "8"});
    static const auto waves = 2U << strix::env_choice("STRIX_GDN_LANE_WAVES", 2, {"2", "4", "8"});
    static const auto chunk_env = 8U << strix::env_choice("STRIX_GDN_CHUNK", 0, {"8", "16"});
    const auto chunk = count % chunk_env ? 8U : chunk_env;
    auto* matrix = reinterpret_cast<float*>(first.matrix_state.address);
    const auto launch = [&]<GdnRecurrentStorage S, unsigned G, unsigned W, unsigned C>() {
        constexpr unsigned columns = W * 32U / G;
        with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
            if (strided.compact.qkv)
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_lanes_kernel<S, G, W, C, decltype(state_type)::value, kGdnCompact>),
                    dim3(first.value_heads * (128U / columns)), dim3(W * 32U), 0, stream, strided, count, matrix, first.key_heads);
            else
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_lanes_kernel<S, G, W, C, decltype(state_type)::value>),
                    dim3(first.value_heads * (128U / columns)), dim3(W * 32U), 0, stream, strided, count, matrix, first.key_heads);
        });
    };
    const auto by_chunk = [&]<GdnRecurrentStorage S, unsigned G, unsigned W>() {
        // Two lanes retain 64 state elements each. Split either admitted chunk
        // into four-row stages to bound prefetch pressure across the recurrence.
        if constexpr (G == 2U) launch.template operator()<S, G, W, 4U>();
        else if (chunk == 16U) launch.template operator()<S, G, W, 16U>();
        else launch.template operator()<S, G, W, 8U>();
    };
    const auto by_waves = [&]<GdnRecurrentStorage S, unsigned G>() {
        if (waves == 2U) by_chunk.template operator()<S, G, 2U>();
        else if (waves == 8U) by_chunk.template operator()<S, G, 8U>();
        else by_chunk.template operator()<S, G, 4U>();
    };
    const auto by_lanes = [&]<GdnRecurrentStorage S>() {
        if (lanes == 2U) by_waves.template operator()<S, 2U>();
        else if (lanes == 8U) by_waves.template operator()<S, 8U>();
        else by_waves.template operator()<S, 4U>();
    };
    // STRIX_GDN_FUSED_NORM=1 (prefill steps of >= 256 rows): gdn_gates::gdn_prefill_lanes_norm_kernel (recurrence + gated
    // RMSNorm, one block per value head; the same values as the lane recurrence followed by the norm rows kernel).
    static const bool fused_norm = strix::envcfg::flag("STRIX_GDN_FUSED_NORM", false);
    if (fused_norm && first.head_dim == 128U && count >= 256U && count % 8U == 0U) {
        refuse_non_f32_state(config, "STRIX_GDN_FUSED_NORM");
        const auto fused = [&]<GdnRecurrentStorage S, bool A8>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_gates::gdn_prefill_lanes_norm_kernel<S, 4U, 16U, 8U, A8>), dim3(first.value_heads), dim3(512),
                0, stream, strided, count, matrix, first.key_heads, first.value_heads,
                reinterpret_cast<const void*>(first.tensors.norm.runtime->address), small_weight_kind(first.tensors.norm.manifest->ggml_type),
                config.model.rms_norm_epsilon, fused_a8 ? fused_a8->codes : nullptr, fused_a8 ? fused_a8->deltas : nullptr);
        };
        const bool vk = config.recurrent_storage == GdnRecurrentStorage::value_key;
        if (vk && fused_a8) fused.template operator()<GdnRecurrentStorage::value_key, true>();
        else if (vk) fused.template operator()<GdnRecurrentStorage::value_key, false>();
        else if (fused_a8) fused.template operator()<GdnRecurrentStorage::key_value, true>();
        else fused.template operator()<GdnRecurrentStorage::key_value, false>();
        check_hip(hipGetLastError(), "GDN prefill fused recurrence/norm launch");
        return;
    }
    // qpf2k recurrence: QColsG lanes per column group, QColsC columns per group, QColsW waves per block (4 lanes x 32
    // keys, 2 columns per lane, 4 waves = 64 columns per block, 96 blocks; SGPR decay/beta).
    using QColsDefault = qpf2k_gdn::ColsDefault;
    constexpr unsigned QColsG = QColsDefault::G, QColsC = QColsDefault::C, QColsW = QColsDefault::W, QColsChunk = QColsDefault::Chunk,
                       QColsOpt = QColsDefault::Opt;
    using QCols = qpf2k_gdn::ColsShape<QColsG, QColsC, QColsW>;
    if ((qpf2k & 1U) && count % QColsChunk == 0U) {
        const auto cols = [&]<GdnRecurrentStorage S>() {
            const auto view = gdn_recurrence::uniform(strided.qkv, strided.beta, strided.gate, strided.core, strided.stride);
            const auto grid = dim3(first.value_heads * (128U / QCols::columns)), block = dim3(QColsW * 32U);
            const auto* decay_flag = static_cast<const unsigned*>(nullptr);  // Nan 3 (pinned) never reads the flag
            if constexpr (kGdnCompact) {
                if (strided.compact.qkv) {
                    const GdnCompactRecurrenceRows compact{view, strided.compact};
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
                        HIP_KERNEL_NAME(qpf2k_gdn::gdn_qpf2k_cols_kernel<S, QColsG, QColsC, QColsW, QColsChunk, QColsOpt, 3U, GdnCompactRecurrenceRows>),
                        grid, block, 0, stream, compact, count, matrix, first.key_heads, decay_flag);
                    return;
                }
            }
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
                HIP_KERNEL_NAME(qpf2k_gdn::gdn_qpf2k_cols_kernel<S, QColsG, QColsC, QColsW, QColsChunk, QColsOpt>),
                grid, block, 0, stream, view, count, matrix, first.key_heads, decay_flag);
        };
        if (config.recurrent_storage == GdnRecurrentStorage::value_key) cols.template operator()<GdnRecurrentStorage::value_key>();
        else cols.template operator()<GdnRecurrentStorage::key_value>();
        qpf2k_gdn_witness("recurrence gdn_qpf2k_cols_kernel<4,2,4,8,2>", count);
    } else if (config.recurrent_storage == GdnRecurrentStorage::value_key) by_lanes.template operator()<GdnRecurrentStorage::value_key>();
    else by_lanes.template operator()<GdnRecurrentStorage::key_value>();
    check_hip(hipGetLastError(), "GDN prefill lane recurrence launch");
    if (fused_a8)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_norm_rows_kernel<8U, true>), dim3((count * first.value_heads + 7U) / 8U), dim3(256),
            0, stream, strided, count, first.value_heads,
            reinterpret_cast<const void*>(first.tensors.norm.runtime->address), small_weight_kind(first.tensors.norm.manifest->ggml_type),
            first.head_dim, config.model.rms_norm_epsilon, fused_a8->codes, fused_a8->deltas);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_prefill_norm_rows_kernel<8U>), dim3((count * first.value_heads + 7U) / 8U), dim3(256),
        0, stream, strided, count, first.value_heads,
        reinterpret_cast<const void*>(first.tensors.norm.runtime->address), small_weight_kind(first.tensors.norm.manifest->ggml_type),
        first.head_dim, config.model.rms_norm_epsilon);
    check_hip(hipGetLastError(), "GDN prefill gated RMSNorm rows launch");
}
// Debug snapshot of what the causal core reads and writes: q/k/v (and beta, gate, core when `outputs`) of every
// row, the conv history and the recurrent state.
struct GdnPrefillSnapshot {
    struct Region { std::uintptr_t device; std::uint64_t pitch, width, rows, offset; };
    std::vector<Region> regions;
    std::vector<std::uint8_t> bytes;
    GdnPrefillSnapshot(const GdnKnownWindowRow& first, const GdnPrefillRows& s, std::uint32_t count, bool outputs,
        std::uint64_t qkv_width = 0) {
        const auto pitch = s.stride * 4U;
        const auto add = [&](const void* device, std::uint64_t width, std::uint64_t rows, std::uint64_t row_pitch) {
            regions.push_back({reinterpret_cast<std::uintptr_t>(device), row_pitch, width, rows, bytes.size()});
            bytes.resize(bytes.size() + width * rows);
        };
        if (s.compact.qkv) {
            const std::uint64_t qk = std::uint64_t{first.key_heads} * 2U * first.head_dim;
            if (outputs) {
                add(s.qkv, qk * sizeof(float), count, pitch);
                if (!qkv_width) add(s.compact.qkv + qk, first.value_width * sizeof(std::uint16_t), count, pitch);
            } else add(s.compact.qkv, first.conv_width * sizeof(std::uint16_t), count, pitch);
        } else add(s.qkv, (qkv_width ? qkv_width : first.conv_width) * sizeof(float), count, pitch);
        if (outputs) {
            add(s.beta, first.value_heads * 4ULL, count, pitch);
            add(s.gate, first.value_heads * 4ULL, count, pitch);
            add(s.core, first.value_width * 4ULL, count, pitch);
        }
        add(reinterpret_cast<const void*>(first.conv_state.address), first.conv_state.bytes, 1, first.conv_state.bytes);
        add(reinterpret_cast<const void*>(first.matrix_state.address), first.matrix_state.bytes, 1, first.matrix_state.bytes);
        check_hip(hipStreamSynchronize(hip_execution_stream()), "GDN prefill check synchronize");
        for (const auto& r : regions)
            check_hip(hipMemcpy2D(bytes.data() + r.offset, r.width, reinterpret_cast<const void*>(r.device), r.pitch, r.width,
                r.rows, hipMemcpyDeviceToHost), "GDN prefill check snapshot");
    }
    void restore() const {
        for (const auto& r : regions)
            check_hip(hipMemcpy2D(reinterpret_cast<void*>(r.device), r.pitch, bytes.data() + r.offset, r.width, r.width,
                r.rows, hipMemcpyHostToDevice), "GDN prefill check restore");
    }
};
void enqueue_gdn_prefill_rows(const std::vector<std::array<GdnKnownWindowRow, 8U>>& tiles, GdnPrefillRows strided,
    const HipGdnLauncherConfig& config) {
    const auto stream = hip_execution_stream();
    const auto& first = tiles[0][0];
    const auto count = static_cast<std::uint32_t>(tiles.size() * 8U);
    // Q8 projections run W rows per launch (64/32/16, R1-exact wide q8_rows; each weight byte is
    // read from DRAM about once per launch). STRIX_PREFILL_GDN_WIDE=8 keeps 8-row projections.
    static const std::uint32_t wide_env = [] {
        const char* v = ::strix::levers::raw("STRIX_PREFILL_GDN_WIDE");
        const int n = v ? std::atoi(v) : 64;
        return n == 8 || n == 16 || n == 32 ? static_cast<std::uint32_t>(n) : 64U;
    }();
    // The capability FP16 family takes 64-row (and wider) launches whatever STRIX_PREFILL_GDN_WIDE asks: narrower
    // launches would run exact rows under the family's FP16 identity.
    const auto wide = config.capability_prompt_f16 ? 64U : wide_env;
    // STRIX_PREFILL_DENSE_A8_ROWS = 64 / 128 / 256 (default): rows per dense A8 projection launch.
    static const std::uint32_t dense_env = [] {
        const char* v = ::strix::levers::raw("STRIX_PREFILL_DENSE_A8_ROWS");
        const int n = v ? std::atoi(v) : 256;
        return n == 64 || n == 128 ? static_cast<std::uint32_t>(n) : 256U;
    }();
    // The capability FP16 family (no dense A8) takes the same 256 (128)-row launches, run by launch_dense_f16.
    const std::uint32_t dense_wide = (config.dense_a8_projections || config.capability_prompt_f16) && wide >= 64U ? dense_env : 0U;
    // Prompt row ladder and tail policy (strix/prompt_tail_plan.hpp); exact_rows is the incumbent ladder.
    const prompt_tail::Policy tail_policy = config.prefill_tail_mask32 ? prompt_tail::Policy::masked32 : prompt_tail::Policy::exact_rows;
    const prompt_tail::Ladder tail_ladder{dense_wide, wide, config.dense_f16_prefill};
    const auto project_in = [&]<class Output, std::uint32_t W>(std::size_t first_tile) {
        GdnInputRowsSite<W, Output> in{};
        in.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.qkv.runtime->address), first.conv_width},
            {reinterpret_cast<const void*>(first.tensors.z.runtime->address), first.value_width}});
        in.segments.types[0] = q8_rows::segment_type(first.tensors.qkv.manifest->ggml_type);  // GSQ-RCO typed (0 = Q8_0)
        in.segments.types[1] = q8_rows::segment_type(first.tensors.z.manifest->ggml_type);
        in.width = first.hidden; in.outputs = first.conv_width + first.value_width;
        for (unsigned r = 0; r < W; ++r) {
            const auto& row = tiles[first_tile + r / 8U][r % 8U];
            in.input[r] = reinterpret_cast<const void*>(row.input.address);
            if constexpr (std::is_same_v<Output, float>) {
                in.output[0][r] = row.workspace.qkv; in.output[1][r] = row.workspace.z;
            } else {
                in.output[0][r] = strided.compact.qkv_row(first_tile * 8U + r);
                in.output[1][r] = strided.compact.z_row(first_tile * 8U + r);
            }
        }
        q8_rows::launch_prefill_tail(in, config.dense_a8_projections, config.dense_f16_prefill, stream, false, config.dense_g64_prefill || config.prefill_g64_in,
            q8_rows::prefill_operand_form(config.prefill_q8_bf16), tail_policy);
        check_hip(hipGetLastError(), "GDN prefill Q8 input projection launch");
    };
    // Dense A8 with 256-row output launches over whole 256-row steps: the gated RMSNorm quantizes the out
    // projection's input (no quantizer launch). STRIX_GDN_FUSED_A8=0 keeps the quantizer launches.
    static const bool fused_env = strix::envcfg::flag("STRIX_GDN_FUSED_A8", true);
    const q8_rows::DenseA8Slot fused_slot = fused_env && !config.dense_f16_prefill && !config.dense_g64_prefill && !config.prefill_g64_out && dense_wide >= q8_rows::kDenseA8WideRows && count % q8_rows::kDenseA8WideRows == 0U &&
            count <= kGdnFusedA8Rows && q8_rows::dense_a8_width(first.value_width) && first.tensors.out.manifest->ggml_type == 8U &&
            reinterpret_cast<std::uintptr_t>(first.tensors.out.runtime->address) % 4U == 0U ? gdn_fused_a8_scratch() : q8_rows::DenseA8Slot{};
    const q8_rows::DenseA8Slot* fused_a8 = nullptr;
    const auto project_out = [&]<std::uint32_t W>(std::size_t first_tile) {
        GdnOutputRowsSite<W> out{};
        out.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.out.runtime->address), first.hidden}});
        out.segments.types[0] = q8_rows::segment_type(first.tensors.out.manifest->ggml_type);
        out.width = first.value_width; out.outputs = first.hidden;
        for (unsigned r = 0; r < W; ++r) {
            const auto& row = tiles[first_tile + r / 8U][r % 8U];
            out.input[r] = row.workspace.core;
            out.output[r] = reinterpret_cast<std::uint16_t*>(row.output.address);
        }
        if constexpr (W == q8_rows::kDenseA8WideRows) {
            // Rows quantized by the gated RMSNorm (fused_a8): the projection alone.
            if (fused_a8) {
                const std::uint64_t row0 = first_tile * 8U, width = first.value_width;
                const q8_rows::DenseA8Slot slot{fused_a8->codes + row0 * width, fused_a8->deltas + row0 / W * (width / 32U * W)};
                // STRIX_GDN_FUSED_A8_CHECK=1: the quantizer kernel on the same rows, compared byte for byte.
                static const bool fused_check = strix::envcfg::flag("STRIX_GDN_FUSED_A8_CHECK", false);
                if (fused_check) {
                    const auto reference = q8_rows::dense_a8_wide_slot(q8_rows::a8_family_of<decltype(out)>());
                    const auto items = static_cast<std::uint32_t>(W * (width / 8U));
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, q8_rows::dense_a8_quantize_kernel<decltype(out)>, dim3((items + 255U) / 256U), dim3(256U), 0, stream,
                        out, reference.codes, reference.deltas);
                    check_hip(hipStreamSynchronize(stream), "GDN fused A8 check");
                    const std::uint64_t code_bytes = W * width, delta_bytes = width / 32U * W * 4U;
                    std::vector<unsigned char> a(code_bytes + delta_bytes), b(code_bytes + delta_bytes);
                    check_hip(hipMemcpy(a.data(), reference.codes, code_bytes, hipMemcpyDeviceToHost), "GDN fused A8 check copy");
                    check_hip(hipMemcpy(a.data() + code_bytes, reference.deltas, delta_bytes, hipMemcpyDeviceToHost), "GDN fused A8 check copy");
                    check_hip(hipMemcpy(b.data(), slot.codes, code_bytes, hipMemcpyDeviceToHost), "GDN fused A8 check copy");
                    check_hip(hipMemcpy(b.data() + code_bytes, slot.deltas, delta_bytes, hipMemcpyDeviceToHost), "GDN fused A8 check copy");
                    std::uint64_t differ = 0;
                    for (std::uint64_t i = 0; i < a.size(); ++i) differ += a[i] != b[i];
                    std::fprintf(stderr, "GDN fused A8 check: rows %u bytes %llu differ %llu\n", W, static_cast<unsigned long long>(a.size()),
                        static_cast<unsigned long long>(differ));
                    if (differ) throw std::runtime_error("GDN fused A8 codes differ from the quantizer kernel");
                }
                q8_rows::launch_dense_a8_projection(out, slot, stream);
                check_hip(hipGetLastError(), "GDN prefill Q8 output projection launch");
                return;
            }
        }
        q8_rows::launch_prefill_tail(out, config.dense_a8_projections, config.dense_f16_prefill, stream, false, config.dense_g64_prefill || config.prefill_g64_out,
            q8_rows::prefill_operand_form(config.prefill_q8_bf16), tail_policy);
        check_hip(hipGetLastError(), "GDN prefill Q8 output projection launch");
    };
    static const std::uint32_t dense_rows_env = [] {
        const char* v = ::strix::qpf2k::raw("STRIX_INTPREFILL_DENSE_ROWS");
        const int n = v ? std::atoi(v) : 0;
        return n == 512 || n == 1024 ? static_cast<std::uint32_t>(n) : 0U;
    }();
    // Row r of tiles [t, t + rows / 8) at view(0) + r * stride for every view of the step, or false.
    const auto uniform = [&](std::size_t t, std::uint32_t rows, const auto& view, std::uint64_t& stride) {
        const auto at = [&](std::uint32_t r) { return reinterpret_cast<std::uintptr_t>(view(tiles[t + r / 8U][r % 8U])); };
        const auto a0 = at(0U), a1 = at(1U);
        if (a1 <= a0) return false;
        stride = a1 - a0;
        for (std::uint32_t r = 2U; r < rows; ++r) if (at(r) != a0 + r * stride) return false;
        return true;
    };
    const auto strided_in = [&]<class Output, std::uint32_t W>(std::size_t t) {
        if (config.prefill_g64_in) return false;
        GdnInputStridedRowsSite<W, Output> in{};
        std::uint64_t si = 0, sq = 0, sz = 0;
        if (!uniform(t, W, [](const auto& row) { return reinterpret_cast<const void*>(row.input.address); }, si) ||
            !uniform(t, W, [](const auto& row) { return static_cast<const void*>(row.workspace.qkv); }, sq) ||
            !uniform(t, W, [](const auto& row) { return static_cast<const void*>(row.workspace.z); }, sz) || sq != sz)
            return false;
        in.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.qkv.runtime->address), first.conv_width},
            {reinterpret_cast<const void*>(first.tensors.z.runtime->address), first.value_width}});
        in.width = first.hidden; in.outputs = first.conv_width + first.value_width;
        in.input0 = reinterpret_cast<const unsigned char*>(tiles[t][0].input.address); in.input_stride = si;
        if constexpr (std::is_same_v<Output, float>) {
            in.output0[0] = reinterpret_cast<unsigned char*>(tiles[t][0].workspace.qkv);
            in.output0[1] = reinterpret_cast<unsigned char*>(tiles[t][0].workspace.z);
        } else {
            in.output0[0] = reinterpret_cast<unsigned char*>(strided.compact.qkv_row(t * 8U));
            in.output0[1] = reinterpret_cast<unsigned char*>(strided.compact.z_row(t * 8U));
        }
        in.output_stride = sq;
        q8_rows::launch_dense_f16(in, stream, false, q8_rows::prefill_operand_form(config.prefill_q8_bf16));
        check_hip(hipGetLastError(), "GDN prefill strided input projection launch");
        return true;
    };
    // Largest width that divides what is left, so every row runs exactly once. The output projection keeps 256-row
    // launches (fixture p4: 6144->2560 at 512/1024 rows was slower with cold weights, equal warm).
    const auto none = [&]<std::uint32_t W>(std::size_t) { return false; };
    // STRIX_QPF2K_DENSE=1: every row the launches below would give to launch_dense_f16 (launches of >= 32 rows: all rows
    // when the count is a multiple of 32 and the widths reach 32) runs in one q8_rows::tiled launch per projection, same
    // bits; anything else keeps the launches below.
    const bool code_epoch = q8_rows::tiled::bf16_code_epoch(config.prefill_q8_bf16);
    const bool tiled_form = config.dense_f16_prefill && (!config.prefill_q8_bf16 || code_epoch) &&
        !config.dense_g64_prefill && wide >= 32U;
    const bool tiled_rows = tiled_form && count % 32U == 0U && count >= q8_rows::tiled::min_rows();
    // Rows the tiled input projection takes: every row when tiled_rows admits the call, else (a count off the 32-row grid,
    // e.g. a prompt packet's remainder) the leading rows of the walk's full FP16 launches: the dense-rows launches
    // (STRIX_INTPREFILL_DENSE_ROWS, each_width below) and then the ladder's (prompt_tail::wmma_prefix_rows). Those rows
    // are launch_dense_f16's rows, taken by one tiled launch (same bits); the rows after them keep their launches.
    const bool dense_rows_walk = !qpf2k::suppressed(qpf2k::Item::dense_rows) && dense_rows_env && config.dense_f16_prefill &&
        dense_wide >= 256U;
    const std::uint32_t dense_rows_lead = dense_rows_walk ? count / dense_rows_env * dense_rows_env : 0U;
    const std::uint32_t tiled_in_rows = tiled_rows ? count : ((!tiled_form || !tiled_prefix_enabled()) ? 0U :
        dense_rows_lead + prompt_tail::wmma_prefix_rows(count - dense_rows_lead, tail_ladder, tail_policy));
    // Output projection keeps the ladder walk (no dense_rows_lead): its tiled prefix is wmma_prefix_rows(count).
    const std::uint32_t tiled_out_rows = tiled_rows ? count : ((!tiled_form || !tiled_out_prefix_enabled()) ? 0U :
        prompt_tail::wmma_prefix_rows(count, tail_ladder, tail_policy));
    // Causal core. STRIX_GDN_PREFILL_ROWS=0 keeps the per-tile gates and the serial prepare/recurrence/norm
    // kernels; STRIX_GDN_PREFILL_CHECK=1 runs both on the same inputs and compares every written byte.
    static const bool rows_env = strix::envcfg::flag("STRIX_GDN_PREFILL_ROWS", true);
    static const bool check = strix::envcfg::flag("STRIX_GDN_PREFILL_CHECK", false);
    const auto input_stride = gdn_prefill_input_stride(tiles);
    static const bool qpf2k_check = strix::envcfg::flag("STRIX_QPF2K_GDN_CHECK", false);
    const bool eligible_rows = rows_env && input_stride && gdn_prefill_rows_shape(first, strided, count);
    // Packed matrices use the typed scalar core unless the typed WMMA scan is selected.
    const bool rows = eligible_rows && (config.model.recurrent_state == RecurrentStateType::f32 ||
        (!check && !qpf2k_check && gdn_fp16_chunk_enabled(first, strided)));
    // FAST route qwen-gdn-fp16-chunk on the row path: the tiled input projection writes BF16 rows for it.
    const bool fp16_chunk = rows && gdn_fp16_chunk_enabled(first, strided);
    const bool fast16 = fp16_chunk && !check && !qpf2k_check;
    static const bool compact_requested = strix::envcfg::flag("STRIX_GDN_PREFILL_BF16_WORKSPACE", false);
    if (!kCompactPrefillStorage && compact_requested)
        throw std::invalid_argument("STRIX_GDN_PREFILL_BF16_WORKSPACE=1 needs a build with -DSTRIX_ENABLE_HIP_RUNTIME=ON");
    if (compact_requested && !fp16_chunk && !config.dense_trellis_projections)
        strided.compact = gdn_prefill::compact_activations(strided.qkv, strided.stride,
            std::uint64_t{first.key_heads} * 2U * first.head_dim, first.conv_width, first.value_width);
    const std::uint16_t* x16 = nullptr;
    std::uint16_t* x16_rows = nullptr;  // x16 when the plain tiled BF16 form wrote it (the tail copy's destination)
    const std::uint16_t* projection_edges = nullptr;
    // Output prologue route (gdn_out_prologue_requested): set when the decoupled QKV / z projections were launched.
    GdnOutPrologueFork* prologue_fork = nullptr;
    GdnOutPrologueJoin prologue_join(stream);
    const bool out_prologue = gdn_out_prologue_requested() && !gdn_fp16_chunk::scan_history_requested() && !fused_slot.codes &&
        first.head_dim == gprologue::kHeadDim;
    const auto tiled_in = [&]<class Output>() {
        const std::uint32_t rows_t = tiled_in_rows;
        if (!rows_t || config.prefill_g64_in || !q8_rows::tiled::site_enabled(1U) || rows_t < q8_rows::tiled::min_rows(1U) ||
            rows_t < q8_rows::tiled::min_rows()) return false;
        std::uint64_t si = 0, sq = 0, sz = 0;
        if (!uniform(0U, count, [](const auto& row) { return reinterpret_cast<const void*>(row.input.address); }, si) ||
            !uniform(0U, count, [](const auto& row) { return static_cast<const void*>(row.workspace.qkv); }, sq) ||
            !uniform(0U, count, [](const auto& row) { return static_cast<const void*>(row.workspace.z); }, sz) || sq != sz)
            return false;
        if (code_epoch && (first.tensors.qkv.manifest->ggml_type != 8U || first.tensors.z.manifest->ggml_type != 8U))
            return false;
        if (fast16) {
            // FAST route: the same values as BF16 rows only (its kernels are the only readers of qkv / z).
            GdnInputTiled16Site in16{};
            in16.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.qkv.runtime->address), first.conv_width},
                {reinterpret_cast<const void*>(first.tensors.z.runtime->address), first.value_width}});
            in16.width = first.hidden; in16.outputs = first.conv_width + first.value_width;
            in16.input0 = reinterpret_cast<const unsigned char*>(tiles[0][0].input.address); in16.input_stride = si;
            in16.output_stride = in16.outputs; in16.z_offset = first.conv_width;
            // The LDS-convolution form publishes per-tile edges of every row, so it takes whole calls only (conv_tile_shape
            // below). A call whose tiled prefix stops short of its count keeps the plain BF16-row form here, whose tail rows
            // are copied in after the ladder; that form computes the same BF16 rows (and preparation the same conv values)
            // as the incumbent ladder walk, so the request no longer sends the whole call back to the per-width launches.
            if (q8_rows::tiled::supports_prefill_operand(in16, rows_t, code_epoch)) {
                using namespace gdn_fp16_chunk;
                hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
                const bool conv_tile_shape = rows_t == count &&
                    first.conv_width == (2U * first.key_heads + first.value_heads) * kD &&
                    first.value_width == first.value_heads * kD &&
                    hipStreamIsCapturing(stream, &capture) == hipSuccess && capture == hipStreamCaptureStatusNone;
                // Output prologue admission, decided before the route is entered: the lever takes the LDS-convolution
                // form only together with its own decoupled launches, never the coupled form on its own.
                // QKV alone (conv_width columns) with the LDS convolution on this stream; z alone (value_width
                // columns) on the side stream, into the same z rows the coupled launch writes.
                GdnInputTiled16Site qkv16 = in16, z_rows = in16;
                qkv16.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.qkv.runtime->address), first.conv_width}});
                qkv16.outputs = first.conv_width;
                z_rows.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.z.runtime->address), first.value_width}});
                z_rows.outputs = first.value_width;
                z_rows.output_stride = first.value_width; z_rows.z_offset = 0U;
                bool decoupled = false;
                if (out_prologue && conv_tile_shape) {
                    const bool sites = q8_rows::tiled::supports_prefill_operand(qkv16, count, code_epoch) &&
                        q8_rows::tiled::supports_prefill_operand(z_rows, count, code_epoch);
                    const bool spans = gprologue::span_plan(gdn_out_prologue_bytes(), count, first.value_width, chunk_rows()).admitted();
                    decoupled = sites && spans;
                    if (!decoupled) {
                        static std::once_flag refused_once;
                        std::call_once(refused_once, [&] {
                            std::fprintf(stderr, "GDN output prologue refused (the fused norm epilogue runs): %s\n",
                                !sites ? "the decoupled q|k|v or z projection is not a supported tiled operand"
                                       : "STRIX_QPF2K_GDN_OUT_PROLOGUE_BYTES declares no raw-O scratch that holds one scan chunk");
                        });
                    }
                }
                if (conv_tile_shape && (projection_conv_requested() || decoupled)) {
                    const auto z_elements = static_cast<std::uint64_t>(count) * first.value_width;
                    const auto edge_elements = static_cast<std::uint64_t>(projection_tile::count(count)) * projection_tile::slots * first.conv_width;
                    GdnInputConvTileSite site{};
                    static_cast<GdnInputTiled16Site&>(site) = in16;
                    site.output = static_cast<std::uint16_t*>(persistent_scratch(stream, 2U * (z_elements + edge_elements), 1U));
                    site.output_stride = first.value_width;
                    site.edges = site.output + z_elements;
                    const unsigned geometry = chunk_rows();
                    site.scratch = scratch_view(persistent_scratch(stream, scratch_bytes(count, first.key_heads, first.value_heads, geometry)),
                        count, first.key_heads, first.value_heads, geometry);
                    site.weights = reinterpret_cast<const void*>(first.tensors.conv.runtime->address);
                    site.kind = small_weight_kind(first.tensors.conv.manifest->ggml_type);
                    site.key_heads = first.key_heads;
                    site.epsilon = config.model.gdn_qk_l2_epsilon;
                    // The incumbent launch: q | k | v | z in one grid.
                    const auto launch_coupled = [&] {
                        if (code_epoch) q8_rows::tiled::launch_bf16_code_epoch(site, count, stream);
                        else q8_rows::tiled::launch_tile_epilogue(site, count, stream);
                    };
                    if (decoupled) {
                        GdnInputConvTileSite qkv = site;
                        qkv.segments = qkv16.segments;
                        qkv.outputs = qkv16.outputs;
                        z_rows.output = site.output;
                        auto& fork = gdn_out_prologue_fork(stream);
                        const auto launch_decoupled = [&] {
                            check_hip(hipEventRecord(fork.forked, stream), "GDN output prologue fork");
                            check_hip(hipStreamWaitEvent(fork.side, fork.forked, 0), "GDN output prologue fork wait");
                            fork.pending = true;
                            prologue_join.fork = &fork;
                            q8_rows::tiled::launch_prefill_operand(z_rows, count, fork.side, code_epoch);
                            check_hip(hipGetLastError(), "GDN prefill tiled z projection launch (side stream)");
                            check_hip(hipEventRecord(fork.joined, fork.side), "GDN output prologue join record");
                            if (code_epoch) q8_rows::tiled::launch_bf16_code_epoch(qkv, count, stream);
                            else q8_rows::tiled::launch_tile_epilogue(qkv, count, stream);
                        };
                        if (gdn_out_prologue_check()) {
                            // STRIX_QPF2K_GDN_OUT_PROLOGUE_CHECK=1, part 1: the coupled launch first, then the decoupled
                            // pair, each into the poisoned buffers; every byte a projection writes is compared (z rows,
                            // tile edges, staged q / k and v rows), so a difference is located in the projection.
                            const auto rows_p = chunk_plan::padded_rows(count, geometry);
                            struct Range { const char* name; void* at; std::uint64_t bytes; };
                            const Range ranges[] = {
                                {"z rows", site.output, 2U * z_elements},
                                {"tile edges", site.edges, 2U * edge_elements},
                                {"q/k rows", site.scratch.q16, 2U * std::uint64_t{2U} * first.key_heads * rows_p * kD},
                                {"v rows", site.scratch.v16, 2U * std::uint64_t{first.value_heads} * rows_p * kD}};
                            const auto image = [&](const auto& launch) {
                                check_hip(hipStreamSynchronize(stream), "GDN output prologue projection check synchronize");
                                std::uint64_t total = 0;
                                for (const auto& range : ranges) {
                                    check_hip(hipMemset(range.at, 0xA5, range.bytes), "GDN output prologue projection check poison");
                                    total += range.bytes;
                                }
                                launch();
                                check_hip(hipGetLastError(), "GDN output prologue projection check launch");
                                check_hip(hipStreamSynchronize(fork.side), "GDN output prologue projection check synchronize");
                                check_hip(hipStreamSynchronize(stream), "GDN output prologue projection check synchronize");
                                std::vector<std::uint8_t> bytes(total);
                                std::uint64_t at = 0;
                                for (const auto& range : ranges) {
                                    check_hip(hipMemcpy(bytes.data() + at, range.at, range.bytes, hipMemcpyDeviceToHost),
                                        "GDN output prologue projection check copy");
                                    at += range.bytes;
                                }
                                return bytes;
                            };
                            const auto reference = image(launch_coupled);
                            const auto candidate = image(launch_decoupled);
                            std::uint64_t differ = 0, at = 0;
                            for (const auto& range : ranges) {
                                std::uint64_t range_differ = 0, mismatch = UINT64_MAX;
                                for (std::uint64_t i = 0; i < range.bytes; ++i)
                                    if (reference[at + i] != candidate[at + i]) { ++range_differ; if (mismatch == UINT64_MAX) mismatch = i; }
                                std::fprintf(stderr, "GDN output prologue projection check (%s): rows %u bytes %llu differ %llu first %lld\n",
                                    range.name, count, static_cast<unsigned long long>(range.bytes),
                                    static_cast<unsigned long long>(range_differ), mismatch == UINT64_MAX ? -1LL : static_cast<long long>(mismatch));
                                differ += range_differ;
                                at += range.bytes;
                            }
                            if (differ) throw std::runtime_error("GDN decoupled q|k|v and z projections differ from the coupled q|k|v|z launch");
                        } else launch_decoupled();
                        prologue_fork = &fork;
                    } else launch_coupled();
                    check_hip(hipGetLastError(), "GDN prefill tiled projection convolution launch");
                    static std::once_flag projection_once;
                    std::call_once(projection_once, [&] {
                        std::fprintf(stderr, "GDN prefill input projection with LDS convolution and Q/K normalization: %u rows\n", count);
                    });
                    x16 = site.output;
                    projection_edges = site.edges;
                    return true;
                }
                in16.output = gdn_fp16_chunk_input16(stream, count, in16.outputs); // every row: the tail is copied in below
                q8_rows::tiled::launch_prefill_operand(in16, rows_t, stream, code_epoch);
                check_hip(hipGetLastError(), "GDN prefill tiled BF16 input projection launch");
                x16 = x16_rows = in16.output;
                return true;
            }
        }
        GdnInputTiledSite<Output> in{};
        in.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.qkv.runtime->address), first.conv_width},
            {reinterpret_cast<const void*>(first.tensors.z.runtime->address), first.value_width}});
        in.width = first.hidden; in.outputs = first.conv_width + first.value_width;
        in.input0 = reinterpret_cast<const unsigned char*>(tiles[0][0].input.address); in.input_stride = si;
        if constexpr (std::is_same_v<Output, float>) {
            in.output0[0] = reinterpret_cast<unsigned char*>(strided.qkv);
            in.output0[1] = reinterpret_cast<unsigned char*>(strided.z);
        } else {
            in.output0[0] = reinterpret_cast<unsigned char*>(strided.compact.qkv);
            in.output0[1] = reinterpret_cast<unsigned char*>(strided.compact.z);
        }
        in.output_stride = sq;
        if (!q8_rows::tiled::supports_prefill_operand(in, rows_t, code_epoch)) return false;
        q8_rows::tiled::launch_prefill_operand(in, rows_t, stream, code_epoch);
        check_hip(hipGetLastError(), "GDN prefill tiled input projection launch");
        return true;
    };
    Qpf2kCore16Route core16;
    const auto prepare_core16 = [&]() {
        static const auto minimum = [] {
            const char* v = ::strix::levers::raw("STRIX_QPF2K_GDN_CORE16_MIN_ROWS");
            const int n = v ? std::atoi(v) : 2048;
            return n >= 0 ? static_cast<std::uint32_t>(n) : 2048U;
        }();
        const std::uint32_t core16_rows = tiled_out_rows;
        if (!core16_rows || code_epoch || config.prefill_g64_out || !q8_rows::tiled::site_enabled(2U) ||
            core16_rows < minimum || core16_rows < q8_rows::tiled::min_rows(2U) || core16_rows < q8_rows::tiled::min_rows() ||
            first.head_dim != GdnHeadDims::value_head_dim || first.value_width != GdnHeadDims::value_width(first.value_heads))
            return false;  // CORE16 writers stage value_heads x value_head_dim per row (any head count) at qpf2k_core16_pitch
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone) return false;
        std::uint64_t si = 0, so = 0;
        if (!uniform(0U, count, [](const auto& row) { return static_cast<const void*>(row.workspace.core); }, si) ||
            !uniform(0U, count, [](const auto& row) { return reinterpret_cast<const void*>(row.output.address); }, so)) return false;
        auto& out = core16.site;
        out.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.out.runtime->address), first.hidden}});
        out.width = first.value_width; out.outputs = first.hidden;
        out.input0 = reinterpret_cast<const unsigned char*>(first.workspace.core); out.input_stride = si;
        out.output0 = reinterpret_cast<unsigned char*>(first.output.address); out.output_stride = so;
        if (!q8_rows::tiled::supported(out, core16_rows, q8_rows::tiled::kPre)) return false;
        core16.rows = core16_rows;
        core16.form = static_cast<decltype(core16.form)>(strix::env_choice("STRIX_QPF2K_GDN_CORE16_FORM", 4, {"0", "1", "2", "3", "4"}));
        static const auto raster = [] {
            const char* v = ::strix::levers::raw("STRIX_QPF2K_GDN_CORE16_RASTER");
            const int n = v ? std::atoi(v) : 2;
            return n >= 1 && n <= 64 ? static_cast<unsigned>(n) : 2U;
        }();
        core16.raster = raster;
        return true;                        // the core still must select a resident F16 lean variant
    };
    const auto tiled_out = [&]() -> std::uint32_t {
        if (core16.a16) {
            // Same FP16 bits and K16 order as inline FP32 staging. Forms 3/4 have the same per-output arithmetic;
            // the fixture gates forms 0..4 bitwise in kPre and inline modes. Bypass launch()'s conversion/form policy.
            q8_rows::tiled::launch_projection<GdnOutputTiledSite, q8_rows::tiled::kPre>(core16.site, core16.rows, stream, false,
                core16.form, core16.raster, core16.a16);
            check_hip(hipGetLastError(), "qpf2k GDN core16 output projection launch");
            static std::once_flag once;
            std::call_once(once, [&] {
                std::fprintf(stderr, "qpf2k GDN core16: fp16 core rows + output projection form %u raster %u rows %u/%u\n",
                    core16.form, core16.raster, core16.rows, count);
            });
            return core16.rows;
        }
        const std::uint32_t rows_t = tiled_out_rows;
        if (!rows_t || config.prefill_g64_out || !q8_rows::tiled::site_enabled(2U) ||
            rows_t < q8_rows::tiled::min_rows(2U) || rows_t < q8_rows::tiled::min_rows()) return 0U;
        std::uint64_t si = 0, so = 0;
        if (!uniform(0U, count, [](const auto& row) { return static_cast<const void*>(row.workspace.core); }, si) ||
            !uniform(0U, count, [](const auto& row) { return reinterpret_cast<const void*>(row.output.address); }, so))
            return 0U;
        if (code_epoch && first.tensors.out.manifest->ggml_type != 8U) return 0U;
        GdnOutputTiledSite out{};
        out.segments = q8_rows::segments({{reinterpret_cast<const void*>(first.tensors.out.runtime->address), first.hidden}});
        out.width = first.value_width; out.outputs = first.hidden;
        out.input0 = reinterpret_cast<const unsigned char*>(tiles[0][0].workspace.core); out.input_stride = si;
        out.output0 = reinterpret_cast<unsigned char*>(tiles[0][0].output.address); out.output_stride = so;
        if (!q8_rows::tiled::supports_prefill_operand(out, rows_t, code_epoch)) return 0U;
        q8_rows::tiled::launch_prefill_operand(out, rows_t, stream, code_epoch);
        check_hip(hipGetLastError(), "GDN prefill tiled output projection launch");
        return rows_t;
    };
    const auto each_width = [&](auto&& project, auto&& strided, std::size_t start = 0U) {
        for (std::size_t t = start; t < tiles.size();) {
            const auto left = (tiles.size() - t) * 8U;
            if (!qpf2k::suppressed(qpf2k::Item::dense_rows) && dense_rows_env && config.dense_f16_prefill && dense_wide >= 256U && left >= dense_rows_env) {
                const bool done = dense_rows_env == 1024U ? strided.template operator()<1024U>(t) : strided.template operator()<512U>(t);
                if (done) { t += dense_rows_env / 8U; continue; }
            }
            // Dense A8: one WMMA launch per 256 (128) rows, so each weight byte streams once per 256 rows. The ladder and
            // its tail policy (exact rows, or one masked 32-row WMMA launch under tail-mask32-v1) are the shared plan's.
            const auto step = prompt_tail::next(static_cast<std::uint32_t>(t * 8U), static_cast<std::uint32_t>(left), tail_ladder, tail_policy);
            switch (step.valid) {
            case 256U: project.template operator()<256U>(t); break;
            case 128U: project.template operator()<128U>(t); break;
            case 64U: project.template operator()<64U>(t); break;
            case 32U: project.template operator()<32U>(t); break;
            case 24U: project.template operator()<24U>(t); break;
            case 16U: project.template operator()<16U>(t); break;
            default: project.template operator()<8U>(t); break;
            }
            t += step.valid / 8U;
        }
    };
    const auto project_activations = [&]<class Output>() {
        const auto project = [&]<std::uint32_t W>(std::size_t t) { project_in.template operator()<Output, W>(t); };
        const auto project_strided = [&]<std::uint32_t W>(std::size_t t) { return strided_in.template operator()<Output, W>(t); };
        if (!tiled_in.template operator()<Output>()) each_width(project, project_strided);
        else if (tiled_in_rows < count) {
            // The rows after the tiled prefix: the ladder walk resumed there (prompt_tail::wmma_prefix_rows).
            each_width(project, project_strided, tiled_in_rows / 8U);
            if (x16_rows) {
                // FAST route: its kernels read x16 for every row, so the tail's FP32 rows are copied in as BF16.
                if constexpr (!std::is_same_v<Output, float>) throw std::logic_error("GDN tiled prefix: BF16 rows need FP32 tail rows");
                else {
                    std::uint64_t sq = 0, sz = 0;
                    if (!uniform(0U, count, [](const auto& row) { return static_cast<const void*>(row.workspace.qkv); }, sq) ||
                        !uniform(0U, count, [](const auto& row) { return static_cast<const void*>(row.workspace.z); }, sz) ||
                        sq != sz || sq % sizeof(float))
                        throw std::logic_error("GDN tiled prefix: tail rows are not uniformly strided");
                    const std::uint32_t outputs = first.conv_width + first.value_width;
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gdn_input16_tail_kernel, dim3((outputs + 255U) / 256U, count - tiled_in_rows), dim3(256),
                        0, stream, static_cast<const float*>(static_cast<const void*>(tiles[0][0].workspace.qkv)),
                        static_cast<const float*>(static_cast<const void*>(tiles[0][0].workspace.z)), sq / sizeof(float),
                        first.conv_width, first.value_width, x16_rows, tiled_in_rows);
                    check_hip(hipGetLastError(), "GDN prefill tiled prefix BF16 tail launch");
                }
            }
        }
    };
    if (strided.compact.qkv) project_activations.template operator()<GdnCompactOutput>();
    else project_activations.template operator()<float>();
    // Only the row route below takes the output prologue; every other consumer of the projection (the qpf2k and
    // prefill check modes, the tile kernels) reads z in its own kernels, so it waits for the side stream here.
    if (prologue_fork && (!rows || check || (qpf2k_check && qpf2k_gdn_parts()))) {
        gdn_out_prologue_join(*prologue_fork, stream, "GDN output prologue join (check or tile route)");
        prologue_fork = nullptr;
    }
    // Decide before the producer: check modes and every fallback must retain FP32 core rows.
    const bool core16_candidate = rows && !check && !qpf2k_check && prepare_core16();
    if (rows && qpf2k_check && qpf2k_gdn_parts() && !check) {
        // The production row kernels on a snapshot of the inputs, then the qpf2k kernels on the same inputs.
        const GdnPrefillSnapshot inputs(first, strided, count, false);
        enqueue_gdn_prefill_core_rows(tiles, strided, input_stride, config, nullptr, 0U);
        // With the fused core the v part of qkv keeps the raw projection values: compare q/k and every other output.
        const std::uint64_t qkv_width = (qpf2k_gdn_parts() & 4U) ? std::uint64_t{first.key_heads} * 2U * first.head_dim : 0U;
        const GdnPrefillSnapshot reference(first, strided, count, true, qkv_width);
        inputs.restore();
        enqueue_gdn_prefill_core_rows(tiles, strided, input_stride, config, nullptr);
        const GdnPrefillSnapshot candidate(first, strided, count, true, qkv_width);
        std::uint64_t differ = 0, mismatch = UINT64_MAX;
        for (std::uint64_t i = 0; i < reference.bytes.size(); ++i)
            if (reference.bytes[i] != candidate.bytes[i]) { ++differ; if (mismatch == UINT64_MAX) mismatch = i; }
        std::fprintf(stderr, "QPF2K GDN check: layer-rows %u parts %u bytes %llu differ %llu first %lld\n", count, qpf2k_gdn_parts(),
            static_cast<unsigned long long>(reference.bytes.size()), static_cast<unsigned long long>(differ),
            mismatch == UINT64_MAX ? -1LL : static_cast<long long>(mismatch));
        if (differ) throw std::runtime_error("qpf2k GDN prefill kernels differ from the production row kernels");
        each_width(project_out, none);
        return;
    }
    if (!rows || !check) {
        if (rows) {
            if (fused_slot.codes) fused_a8 = &fused_slot;
            // STRIX_QPF2K_GDN_OUT_PROLOGUE_CHECK=1, part 2: the incumbent scan with its fused norm epilogue first, on
            // the projection outputs part 1 proved equal to the coupled launch's and on the same state; the output
            // projection's operand rows (CORE16 prefix and FP32 tail) and the recurrent state it leaves (matrix and
            // conv history, which the span scan stores and reloads) are compared byte for byte.
            if (prologue_fork && gdn_out_prologue_check()) {
                Qpf2kCore16Route* const route = core16_candidate ? &core16 : nullptr;
                const std::uint64_t conv_bytes = first.conv_state.bytes, matrix_bytes = first.matrix_state.bytes;
                auto* const conv_at = reinterpret_cast<void*>(first.conv_state.address);
                auto* const matrix_at = reinterpret_cast<void*>(first.matrix_state.address);
                const auto state_image = [&] {
                    std::vector<std::uint8_t> image(conv_bytes + matrix_bytes);
                    check_hip(hipStreamSynchronize(stream), "GDN output prologue check synchronize");
                    check_hip(hipMemcpy(image.data(), conv_at, conv_bytes, hipMemcpyDeviceToHost), "GDN output prologue check state copy");
                    check_hip(hipMemcpy(image.data() + conv_bytes, matrix_at, matrix_bytes, hipMemcpyDeviceToHost),
                        "GDN output prologue check state copy");
                    return image;
                };
                const auto operand_image = [&] {
                    check_hip(hipStreamSynchronize(stream), "GDN output prologue check synchronize");
                    const std::uint32_t half_rows = route && route->a16 ? route->rows : 0U;
                    const std::uint64_t half_bytes = std::uint64_t{half_rows} * qpf2k_core16_pitch(first) * sizeof(_Float16);
                    const std::uint64_t row_bytes = std::uint64_t{first.value_width} * sizeof(float);
                    std::vector<std::uint8_t> image(half_bytes + (count - half_rows) * row_bytes);
                    if (half_bytes)
                        check_hip(hipMemcpy(image.data(), route->a16, half_bytes, hipMemcpyDeviceToHost), "GDN output prologue check copy");
                    if (half_rows < count)
                        check_hip(hipMemcpy2D(image.data() + half_bytes, row_bytes, strided.core + std::uint64_t{half_rows} * strided.stride,
                            strided.stride * sizeof(float), row_bytes, count - half_rows, hipMemcpyDeviceToHost), "GDN output prologue check copy");
                    return image;
                };
                const auto compare = [&](const char* what, const std::vector<std::uint8_t>& reference, const std::vector<std::uint8_t>& candidate) {
                    std::uint64_t differ = reference.size() == candidate.size() ? 0U : 1U, mismatch = UINT64_MAX;
                    for (std::uint64_t i = 0; i < reference.size() && i < candidate.size(); ++i)
                        if (reference[i] != candidate[i]) { ++differ; if (mismatch == UINT64_MAX) mismatch = i; }
                    std::fprintf(stderr, "GDN output prologue check (%s): rows %u bytes %llu differ %llu first %lld\n", what, count,
                        static_cast<unsigned long long>(reference.size()), static_cast<unsigned long long>(differ),
                        mismatch == UINT64_MAX ? -1LL : static_cast<long long>(mismatch));
                    return differ;
                };
                // Before each arm the operand rows are poisoned: a row an arm fails to write must not keep the other
                // arm's bytes, and the row pad no arm writes holds the same bytes in both images.
                const auto poison_operand = [&] {
                    check_hip(hipStreamSynchronize(stream), "GDN output prologue check synchronize");
                    const std::uint32_t half_rows = route ? route->rows : 0U;
                    if (half_rows)
                        check_hip(hipMemset(qpf2k_core16_scratch(stream, half_rows, qpf2k_core16_pitch(first)), 0xA5,
                            std::uint64_t{half_rows} * qpf2k_core16_pitch(first) * sizeof(_Float16)), "GDN output prologue check poison");
                    for (std::uint32_t row = 0; row < count; ++row)
                        check_hip(hipMemset(strided.core + std::uint64_t{row} * strided.stride, 0xA5,
                            std::uint64_t{first.value_width} * sizeof(float)), "GDN output prologue check poison");
                };
                gdn_out_prologue_join(*prologue_fork, stream, "GDN output prologue check join");
                const auto state_in = state_image();
                poison_operand();
                enqueue_gdn_prefill_core_rows(tiles, strided, input_stride, config, fused_a8, qpf2k_gdn_parts(), route, x16, projection_edges);
                const auto reference = operand_image();
                const auto reference_state = state_image();
                poison_operand();
                check_hip(hipMemcpy(conv_at, state_in.data(), conv_bytes, hipMemcpyHostToDevice), "GDN output prologue check state restore");
                check_hip(hipMemcpy(matrix_at, state_in.data() + conv_bytes, matrix_bytes, hipMemcpyHostToDevice),
                    "GDN output prologue check state restore");
                enqueue_gdn_prefill_core_rows(tiles, strided, input_stride, config, fused_a8, qpf2k_gdn_parts(), route, x16, projection_edges,
                    prologue_fork);
                const auto candidate = operand_image();
                const auto candidate_state = state_image();
                const std::uint64_t differ = compare("operand rows", reference, candidate) +
                    compare("recurrent state", reference_state, candidate_state);
                if (differ) throw std::runtime_error("GDN gated-norm output prologue differs from the scan's fused norm epilogue");
            } else
            enqueue_gdn_prefill_core_rows(tiles, strided, input_stride, config, fused_a8, qpf2k_gdn_parts(),
                core16_candidate ? &core16 : nullptr, x16, projection_edges, prologue_fork);
        } else enqueue_gdn_prefill_core_tiles(tiles, strided, config);
        const std::uint32_t out_done = tiled_out();
        if (out_done < count) each_width(project_out, none, out_done / 8U);
        return;
    }
    const GdnPrefillSnapshot inputs(first, strided, count, false);
    enqueue_gdn_prefill_core_tiles(tiles, strided, config);
    const GdnPrefillSnapshot reference(first, strided, count, true);
    inputs.restore();
    enqueue_gdn_prefill_core_rows(tiles, strided, input_stride, config, nullptr);
    const GdnPrefillSnapshot candidate(first, strided, count, true);
    std::uint64_t differ = 0, mismatch = UINT64_MAX;
    for (std::uint64_t i = 0; i < reference.bytes.size(); ++i)
        if (reference.bytes[i] != candidate.bytes[i]) { ++differ; if (mismatch == UINT64_MAX) mismatch = i; }
    std::fprintf(stderr, "GDN prefill check: rows %u bytes %llu differ %llu first %lld\n", count,
        static_cast<unsigned long long>(reference.bytes.size()), static_cast<unsigned long long>(differ),
        mismatch == UINT64_MAX ? -1LL : static_cast<long long>(mismatch));
    if (differ) throw std::runtime_error("GDN prefill row kernels differ from the tile/serial kernels");
    const std::uint32_t out_done = tiled_out();
    if (out_done < count) each_width(project_out, none, out_done / 8U);
}
}  // namespace

void gdn_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows, const HipGdnLauncherConfig& config,
    bool q8_gates) {
    GdnPrefillRows strided{};
    static_cast<void>(prepare_gdn_prefill_rows(rows, config, strided, q8_gates));
}
void gdn_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows, const HipGdnLauncherConfig& config,
    bool q8_gates) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.dense_trellis_projections);
#endif
    GdnPrefillRows strided{};
    const auto tiles = prepare_gdn_prefill_rows(rows, config, strided, q8_gates);
    enqueue_gdn_prefill_rows(tiles, strided, config);
}

void gdn_known_window_r2_preflight(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config) {
    static_cast<void>(prepare_gdn_known_window_rows(rows, config, Format::all_q8));
}
void gdn_known_window_r2_launch(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.dense_trellis_projections);
#endif
    // Repeat current-view validation at this public entry; preflight isn't a permit.
    const auto prepared = prepare_gdn_known_window_rows(rows, config, Format::all_q8);
    enqueue_gdn_known_window_inputs(prepared, Format::all_q8, config);
    enqueue_gdn_known_window_completion(prepared, config);
}
void gdn_known_window_r2_f32_gates_preflight(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config) {
    static_cast<void>(prepare_gdn_known_window_rows(rows, config, Format::q8_large_f32_gates));
}
void gdn_known_window_r2_f32_gates_launch(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.dense_trellis_projections);
#endif
    const auto prepared = prepare_gdn_known_window_rows(rows, config, Format::q8_large_f32_gates);
    enqueue_gdn_known_window_inputs(prepared, Format::q8_large_f32_gates, config);
    enqueue_gdn_known_window_completion(prepared, config);
}

namespace {
struct GdnRowSpanShape {
    std::uint32_t hidden, key_heads, value_heads, head_dim, key_width, value_width, conv_width;
};
GdnRowSpanShape gdn_row_span_shape(const ModelContract& model) {
    const auto head_dim = static_cast<std::uint32_t>(model.gdn_key_head_dim);
    const auto key_width = static_cast<std::uint32_t>(model.gdn_key_heads) * head_dim;
    const auto value_width = static_cast<std::uint32_t>(model.gdn_value_heads) * head_dim;
    return {static_cast<std::uint32_t>(model.hidden_size), static_cast<std::uint32_t>(model.gdn_key_heads),
        static_cast<std::uint32_t>(model.gdn_value_heads), head_dim, key_width, value_width, key_width * 2U + value_width};
}
GdnRowSpanSaved gdn_row_span_saved(const ModelContract& model, const void* retained) {
    const auto shape = gdn_row_span_shape(model);
    const auto align = [](std::uint64_t bytes) { return (bytes + 255U) / 256U * 256U; };
    GdnRowSpanSaved saved{reinterpret_cast<std::uintptr_t>(retained), 0, align(shape.conv_width * 2ULL), 0, 0, 0};
    saved.v = saved.k + shape.key_width * 4ULL;
    saved.beta = saved.v + shape.value_width * 4ULL;
    saved.gate = saved.beta + shape.value_heads * 4ULL;
    saved.row_bytes = align(saved.gate + shape.value_heads * 4ULL);
    return saved;
}
template <unsigned Rows>
GdnRowSpanRows<Rows> gdn_row_span_rows(std::span<const GdnRowSpanRow> input, const GdnRowSpanShape& shape) {
    GdnRowSpanRows<Rows> rows{};
    for (unsigned r = 0; r < Rows; ++r) {
        rows.qkv[r] = input[r].workspace; rows.z[r] = rows.qkv[r] + shape.conv_width;
        rows.beta[r] = rows.z[r] + shape.value_width; rows.gate[r] = rows.beta[r] + shape.value_heads;
        rows.core[r] = rows.gate[r] + shape.value_heads;
    }
    return rows;
}
void validate_gdn_row_span(const GdnRowSpanLayer& layer, std::span<const GdnRowSpanRow> rows, bool window,
    const GdnRowSpanControl* control, const HipGdnLauncherConfig& config, void* stream) {
    validate_config(config);
    if (!config.wave8_q8_input_projections || !config.wave8_q8_output_projection ||
        !GdnHeadDims::admits(config.model.gdn_key_head_dim, config.model.gdn_value_head_dim, config.model.gdn_conv_kernel))
        throw std::invalid_argument("GDN window requires wave8 Q8 input/output projections and the compiled GDN head dims / conv taps");
    if (!control || !stream || !layer.matrix || !layer.conv_state || !layer.retained ||
        reinterpret_cast<std::uintptr_t>(layer.retained) % 256U)
        throw std::invalid_argument("GDN window state, retained rows, control or stream is missing");
    if (!window) return;
    if (rows.empty() || rows.size() > gdn_row_span_max_rows)
        throw std::invalid_argument("GDN window requires 1..8 rows");
    if (!layer.qkv || !layer.z || !layer.beta || !layer.alpha || !layer.out || !layer.conv || !layer.dt || !layer.a || !layer.norm)
        throw std::invalid_argument("GDN window weights are missing");
    if (layer.gate_type != 0U && layer.gate_type != 8U && !(layer.gate_type == 30U && q8_rows::gsq_dense_enabled()))
        throw std::invalid_argument("GDN window beta/alpha must be F32 or Q8_0 (BF16 for GSQ-RCO files)");
    for (const auto type : {layer.qkv_type, layer.z_type, layer.out_type})
        if (type != 8U && !(config.dense_a8_projections && q8_rows::dense_a8_type(type)))
            throw std::invalid_argument("GDN window qkv/z/out must be Q8_0 (or GSQ dense types under dense A8)");
    (void)small_weight_kind(layer.conv_type); (void)small_weight_kind(layer.dt_type);
    (void)small_weight_kind(layer.a_type); (void)small_weight_kind(layer.norm_type);
    for (const auto& row : rows)
        if (!row.input || !row.output || !row.workspace || reinterpret_cast<std::uintptr_t>(row.workspace) % 16U ||
            reinterpret_cast<std::uintptr_t>(row.input) % 16U)
            throw std::invalid_argument("GDN window row views are missing or misaligned");
    if (config.dense_a8_projections)
        for (const auto width : {static_cast<std::uint64_t>(config.model.hidden_size), static_cast<std::uint64_t>(gdn_row_span_shape(config.model).value_width)})
            if (!q8_rows::dense_a8_width(width)) throw std::invalid_argument("GDN window dense A8 width is not admitted");
}
// STRIX_GDN_ROW_SPAN_COLUMNS=4|2: fewer value columns per wave (more waves, shorter serial chains; same sums).
std::uint32_t gdn_row_span_window_columns() {
    static const std::uint32_t columns = [] {
        const char* v = ::strix::levers::raw("STRIX_GDN_ROW_SPAN_COLUMNS");
        const int n = v ? std::atoi(v) : 8;
        return static_cast<std::uint32_t>(n == 4 || n == 2 ? n : 8);
    }();
    return columns;
}
// parts: 1 input projections and gates, 2 prepare and recurrence (the only parts that read or write
// the layer's recurrent/conv state, retained rows and control), 4 gated norm and output projection.
// Parts 1 and 4 are per-row arithmetic over weights only, so a cohort runs them once for the rows of
// several sessions and part 2 per session. 8 (with 4): the cohort tail already ran every row's gated norm
// (gdn_row_span_recurrent_norm_segments_kernel), so part 4 is the output projection alone.
template <unsigned Rows>
void enqueue_gdn_row_span(const GdnRowSpanLayer& layer, std::span<const GdnRowSpanRow> input,
    const GdnRowSpanControl* control, const HipGdnLauncherConfig& config, hipStream_t stream, unsigned parts = 7U) {
    const auto shape = gdn_row_span_shape(config.model);
    const auto rows = gdn_row_span_rows<Rows>(input, shape);
    auto* pair = dist::lockstep::column_execution(stream);
    if (pair && ((Rows != 2U && Rows != 4U && Rows != 8U) || parts != 7U ||
                 config.dense_a8_projections || config.dense_trellis_projections ||
                 config.model.recurrent_state != RecurrentStateType::f32 ||
                 layer.qkv_type != 8U || layer.z_type != 8U || layer.out_type != 8U ||
                 shape.key_heads % 2U || shape.value_heads != shape.key_heads * 2U))
        throw std::invalid_argument("unsupported GDN window head partition");
    bool fused_norm = false;
    q8_rows::DenseA8Slot fused_slot{};
    if (parts & 1U) {
    GdnWidePointers<Rows> x{};
    for (unsigned r = 0; r < Rows; ++r) x.input[r] = input[r].input;
    // qkv, z and Q8 beta/alpha share one q8_rows launch.
    GdnInputRowsSite<Rows> in{};
    const bool q8_gates = layer.gate_type == 8U;
    in.segments = q8_gates ? q8_rows::segments({{layer.qkv, shape.conv_width}, {layer.z, shape.value_width},
        {layer.beta, shape.value_heads}, {layer.alpha, shape.value_heads}}) :
        q8_rows::segments({{layer.qkv, shape.conv_width}, {layer.z, shape.value_width}});
    in.segments.types[0] = q8_rows::segment_type(layer.qkv_type); in.segments.types[1] = q8_rows::segment_type(layer.z_type);
    in.width = shape.hidden; in.outputs = in.segments.first[in.segments.count];
    for (unsigned r = 0; r < Rows; ++r) {
        in.input[r] = input[r].input;
        in.output[0][r] = rows.qkv[r]; in.output[1][r] = rows.z[r]; in.output[2][r] = rows.beta[r]; in.output[3][r] = rows.gate[r];
    }
    if (pair) launch_gdn_head_slice(in, shape.key_heads * shape.head_dim, *pair);
    else q8_rows::launch_resident_q8_rows(in, {layer.qkv_planes4, layer.z_planes4}, config.dense_a8_projections, stream);
    check_hip(hipGetLastError(), "GDN window Q8 input projection launch");
    if (!q8_gates) {
        // Any-order (STRIX_ANYORDER=0 disables): the F32 gates read the same inputs as the Q8 projection queued
        // just before and write only beta/gate, so they may run alongside it. STRIX_GDN_GATES_ANYORDER=0|1
        // (measurement) sets this launch alone.
        static const bool any_order = [] {
            const char* v = ::strix::levers::raw("STRIX_GDN_GATES_ANYORDER");
            return v && (v[0] == '0' || v[0] == '1') ? v[0] == '1' : strix_any_order_enabled();
        }();
        const auto gates = [&]<class Weight>() {
            const auto launch = [&]<unsigned Part>(const GdnWidePointers<Part>& px, const GdnRowSpanRows<Part>& pr) {
                if (any_order)
                    STRIX_HIP_EXT_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_f32_gates_kernel<Part, Weight>), dim3(shape.value_heads * 2U),
                        dim3(kProjectionThreads), 0, stream, nullptr, nullptr, hipExtAnyOrderLaunch, px,
                        static_cast<const Weight*>(layer.beta), static_cast<const Weight*>(layer.alpha), pr, shape.hidden,
                        shape.value_heads);
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_f32_gates_kernel<Part, Weight>), dim3(shape.value_heads * 2U),
                    dim3(kProjectionThreads), 0, stream, px, static_cast<const Weight*>(layer.beta),
                    static_cast<const Weight*>(layer.alpha), pr, shape.hidden, shape.value_heads);
            };
            // The 64-row wide tile runs the gates as 32-row halves: the kernel's scratch[Rows][256] floats would be
            // 64 KB of LDS at 64 rows; the gate weights are 0.5 MB and every row is independent (same bits).
            if constexpr (Rows > 32U) {
                for (unsigned half = 0; half < Rows / 32U; ++half) {
                    GdnWidePointers<32U> hx{};
                    for (unsigned r = 0; r < 32U; ++r) hx.input[r] = x.input[32U * half + r];
                    launch.template operator()<32U>(hx, gdn_row_span_rows<32U>(input.subspan(32U * half, 32U), shape));
                }
            } else launch.template operator()<Rows>(x, rows);
        };
        if (layer.gate_type == 30U) gates.template operator()<std::uint16_t>(); else gates.template operator()<float>();
        check_hip(hipGetLastError(), "GDN window F32 gate projection launch");
    }
    }
    if constexpr (Rows == 2U || Rows == 4U || Rows == 8U) if (pair) {
        const auto saved = gdn_row_span_saved(config.model, layer.retained);
        const auto local = [&]<class B>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gwin::prepare_kernel<B, Rows>),
                dim3(shape.key_heads + shape.value_heads / 2U + 1U), dim3(kRecurrentThreads), 0,
                stream, rows, layer.conv_state, layer.conv, small_weight_kind(layer.conv_type), layer.dt,
                small_weight_kind(layer.dt_type), layer.a, small_weight_kind(layer.a_type), saved, control,
                shape.key_heads, shape.value_heads, shape.head_dim, config.model.gdn_qk_l2_epsilon);
            check_hip(hipGetLastError(), "GDN local window prepare");
            constexpr unsigned columns = 8U;
            const auto update = config.recurrent_storage == GdnRecurrentStorage::key_value
                ? gwin::recurrent_kernel<B, Rows, GdnRecurrentStorage::key_value, columns>
                : gwin::recurrent_kernel<B, Rows, GdnRecurrentStorage::value_key, columns>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, update, dim3(shape.value_heads / 2U * (shape.head_dim / columns)),
                dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
            check_hip(hipGetLastError(), "GDN local window state");
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gwin::norm_kernel<B, Rows>),
                dim3(shape.value_heads / 2U, Rows), dim3(kRecurrentThreads), 0, stream, rows,
                layer.norm, small_weight_kind(layer.norm_type), shape.head_dim, config.model.rms_norm_epsilon);
            check_hip(hipGetLastError(), "GDN local window norm");
        };
        if (pair->routed.rank) local.template operator()<GdnLocalRows<1>>();
        else local.template operator()<GdnLocalRows<0>>();
        if (pair->project_output) {
            dist::lockstep::OutputProjection projection{layer.out, Rows, 2U, shape.value_width, shape.hidden};
            for (unsigned r = 0; r < Rows; ++r) {
                projection.input[r] = rows.core[r];
                projection.output[r] = static_cast<std::uint16_t*>(input[r].output);
            }
            pair->project_output(projection);
            return;
        }
        dist::lockstep::gather_heads(*pair, rows.core, 2U, shape.key_heads * shape.head_dim);
        fused_norm = true;
    }
    if constexpr (Rows <= kGdnRowSpanRows) if (!pair && (parts & 2U)) {
    if (gdn_row_span_tiled_enabled()) refuse_non_f32_state(config, "STRIX_GDN_ROW_SPAN_TILED");
    const auto saved = gdn_row_span_saved(config.model, layer.retained);
    // STRIX_GDN_ROW_SPAN_PREPARE_GATES=1: the beta/gate scalars of the prepare spread over (head, row) pairs.
    static const bool parallel_gates = strix::envcfg::flag("STRIX_GDN_ROW_SPAN_PREPARE_GATES", false);
    const auto prepare = parallel_gates ? gdn_row_span_prepare_kernel<Rows, true> : gdn_row_span_prepare_kernel<Rows, false>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, prepare, dim3(shape.key_heads * 2U + shape.value_heads + 1U), dim3(kRecurrentThreads), 0,
        stream, rows, layer.conv_state, layer.conv, small_weight_kind(layer.conv_type), layer.dt,
        small_weight_kind(layer.dt_type), layer.a, small_weight_kind(layer.a_type), saved, control, shape.key_heads,
        shape.value_heads, shape.head_dim, config.model.gdn_qk_l2_epsilon);
    check_hip(hipGetLastError(), "GDN window prepare launch");
    const std::uint32_t window_columns = gdn_row_span_window_columns();
    // Window-accumulate cadence: its own recurrence launch (no fused tail, scatter or tiled form), then the norm launch.
    const bool accum = gdn_state_window_accum(config);
    if constexpr (Rows == 2U || Rows == 4U || Rows == 8U) {
        if (!accum && qpersist_gdn_row_span_tail_admitted(Rows) && (parts & 4U) && shape.head_dim == GdnHeadDims::value_head_dim && window_columns == 8U) {
            // Alternate recurrence organizations retain their own mapping.
            static const bool alternate = [] {
                const bool tiled = gdn_row_span_tiled_enabled();
                const char* scatter = ::strix::levers::raw("STRIX_QKERN_GDN_SCATTER");
                return tiled || (scatter && scatter[0] == '1');
            }();
            if (!alternate) {
                const bool dense = config.dense_a8_projections;
                if (dense) fused_slot = q8_rows::dense_a8_slot(0U);
                const auto launch = [&]<GdnRecurrentStorage Storage, bool Dense>() {
                  with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
                    constexpr RecurrentStateType S = decltype(state_type)::value;
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_norm_kernel<Rows, Storage, Dense, S>),
                        dim3(shape.value_heads), dim3(512), 0, stream, rows, layer.matrix, saved, control,
                        shape.key_heads, layer.norm, small_weight_kind(layer.norm_type), config.model.rms_norm_epsilon,
                        fused_slot.codes, fused_slot.deltas, shape.value_width);
                  });
                };
                if (config.recurrent_storage == GdnRecurrentStorage::value_key) {
                    if (dense) launch.template operator()<GdnRecurrentStorage::value_key, true>();
                    else launch.template operator()<GdnRecurrentStorage::value_key, false>();
                } else {
                    if (dense) launch.template operator()<GdnRecurrentStorage::key_value, true>();
                    else launch.template operator()<GdnRecurrentStorage::key_value, false>();
                }
                fused_norm = true;
            }
        }
    }
    const auto recurrence = [&]<std::uint32_t Columns>() {
        const auto tiles = dim3(shape.value_heads * (shape.head_dim / Columns));
        static const bool scatter = strix::envcfg::flag("STRIX_QKERN_GDN_SCATTER", false);
      with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
        constexpr RecurrentStateType S = decltype(state_type)::value;
        if constexpr (Columns == 4U || Columns == 8U) if (scatter) {
            if (config.recurrent_storage == GdnRecurrentStorage::value_key)
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_kernel<Rows, GdnRecurrentStorage::value_key, Columns, true, S>), tiles,
                    dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
            else
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_kernel<Rows, GdnRecurrentStorage::key_value, Columns, true, S>), tiles,
                    dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
            return;
        }
        if (config.recurrent_storage == GdnRecurrentStorage::value_key)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_kernel<Rows, GdnRecurrentStorage::value_key, Columns, false, S>), tiles,
                dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
        else
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_kernel<Rows, GdnRecurrentStorage::key_value, Columns, false, S>), tiles,
                dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
      });
    };
    // STRIX_GDN_ROW_SPAN_TILED=1: key-value storage, coalesced 32-column slices through LDS (columns per wave as above).
    const bool tiled = gdn_row_span_tiled_enabled();
    const auto tiled_recurrence = [&]<std::uint32_t Columns>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_tiled_kernel<Rows, Columns>),
            dim3(shape.value_heads * (shape.head_dim / kGdnTiledColumns)), dim3(32U * (kGdnTiledColumns / Columns)), 0, stream,
            rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
    };
    const auto accum_recurrence = [&]<std::uint32_t Columns>() {
        const auto tiles = dim3(shape.value_heads * (shape.head_dim / Columns));
        with_state16_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
            constexpr RecurrentStateType S = decltype(state_type)::value;
            if (config.recurrent_storage == GdnRecurrentStorage::value_key)
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_accum_kernel<Rows, GdnRecurrentStorage::value_key, Columns, S>), tiles,
                    dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
            else
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_recurrent_accum_kernel<Rows, GdnRecurrentStorage::key_value, Columns, S>), tiles,
                    dim3(32), 0, stream, rows, layer.matrix, saved, control, shape.key_heads, shape.head_dim);
        });
    };
    if (fused_norm) {
    } else if (accum) {
        if (window_columns == 4U) accum_recurrence.template operator()<4U>();
        else if (window_columns == 2U) accum_recurrence.template operator()<2U>();
        else accum_recurrence.template operator()<8U>();
    } else if (tiled && config.recurrent_storage == GdnRecurrentStorage::key_value && shape.head_dim == GdnHeadDims::value_head_dim) {
        if (window_columns == 8U) tiled_recurrence.template operator()<8U>();
        else if (window_columns == 4U) tiled_recurrence.template operator()<4U>();
        else tiled_recurrence.template operator()<2U>();
    }
    else if (window_columns == 4U) recurrence.template operator()<4U>();
    else if (window_columns == 2U) recurrence.template operator()<2U>();
    else recurrence.template operator()<8U>();
    check_hip(hipGetLastError(), "GDN window recurrence launch");
    }
    if (!(parts & 4U)) return;
    // Dense A8: the gated norm (one wave per 32 features) also quantizes the out projection's
    // rows into a scratch slot, so the projection needs no quantizer launch.
    const bool dense = config.dense_a8_projections;
    if (parts & 8U) {
        if (dense) throw std::logic_error("GDN cohort tail ran the norm without the dense A8 quantizer");
        fused_norm = true;
    }
    if (dense && (shape.head_dim != GdnHeadDims::value_head_dim || shape.head_dim % 32U))
        throw std::invalid_argument("GDN window dense A8 norm quantizer requires one 128-feature head per block");
    const auto slot = fused_norm ? fused_slot : dense ? q8_rows::dense_a8_slot(0U) : q8_rows::DenseA8Slot{};
    if (!fused_norm && dense)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_norm_dense_a8_kernel<Rows>), dim3(shape.value_heads, Rows),
            dim3(kRecurrentThreads), 0, stream, rows, layer.norm, small_weight_kind(layer.norm_type), shape.head_dim,
            config.model.rms_norm_epsilon, slot.codes, slot.deltas, shape.value_width);
    else if (!fused_norm) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_norm_kernel<Rows>), dim3(shape.value_heads, Rows),
        dim3(kRecurrentThreads), 0, stream, rows, layer.norm, small_weight_kind(layer.norm_type), shape.head_dim,
        config.model.rms_norm_epsilon);
    check_hip(hipGetLastError(), "GDN window gated RMSNorm launch");
    GdnOutputRowsSite<Rows> out{};
    out.segments = q8_rows::segments({{layer.out, shape.hidden}});
    out.segments.types[0] = q8_rows::segment_type(layer.out_type);
    out.width = shape.value_width; out.outputs = shape.hidden;
    for (unsigned r = 0; r < Rows; ++r) { out.input[r] = rows.core[r]; out.output[r] = static_cast<std::uint16_t*>(input[r].output); }
    q8_rows::launch_resident_q8_rows(out, {layer.out_planes4}, dense, stream, dense ? &slot : nullptr);
    check_hip(hipGetLastError(), "GDN window Q8 output projection launch");
}
} // namespace

std::uint64_t gdn_row_span_retained_row_bytes(const ModelContract& model) {
    return gdn_row_span_saved(model, nullptr).row_bytes;
}
std::uint64_t gdn_row_span_retained_bytes(const ModelContract& model) {
    return 2ULL * gdn_row_span_max_rows * gdn_row_span_retained_row_bytes(model);
}
static void enqueue_bound_gdn_row_span(const GdnRowSpanLayer& layer, std::span<const GdnRowSpanRow> rows,
    const GdnRowSpanControl* control, const HipGdnLauncherConfig& config, void* stream) {
    const auto native = static_cast<hipStream_t>(stream);
    switch (rows.size()) {
    case 1: enqueue_gdn_row_span<1U>(layer, rows, control, config, native); break;
    case 2: enqueue_gdn_row_span<2U>(layer, rows, control, config, native); break;
    case 3: enqueue_gdn_row_span<3U>(layer, rows, control, config, native); break;
    case 4: enqueue_gdn_row_span<4U>(layer, rows, control, config, native); break;
    case 5: enqueue_gdn_row_span<5U>(layer, rows, control, config, native); break;
    case 6: enqueue_gdn_row_span<6U>(layer, rows, control, config, native); break;
    case 7: enqueue_gdn_row_span<7U>(layer, rows, control, config, native); break;
    default: enqueue_gdn_row_span<8U>(layer, rows, control, config, native); break;
    }
}
void gdn_row_span_enqueue(const GdnRowSpanLayer& layer, std::span<const GdnRowSpanRow> rows,
    const GdnRowSpanControl* control, const HipGdnLauncherConfig& config, void* stream) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.dense_trellis_projections);
#endif
    // Direct callers still need admission; rows launchers already validated at bind.
    validate_gdn_row_span(layer, rows, true, control, config, stream);
    enqueue_bound_gdn_row_span(layer, rows, control, config, stream);
}
// The per-layer commit launch (row cadence): one launch per (layer, session).
static void enqueue_gdn_row_span_commit_layer(const GdnRowSpanLayer& layer, const GdnRowSpanControl* control,
    const HipGdnLauncherConfig& config, void* stream) {
    validate_gdn_row_span(layer, {}, false, control, config, stream);
    const auto shape = gdn_row_span_shape(config.model);
    const auto saved = gdn_row_span_saved(config.model, layer.retained);
    const auto grid = dim3(shape.value_heads * (shape.head_dim / kGdnRowSpanColumns) + shape.conv_width / 32U);
    const auto native = static_cast<hipStream_t>(stream);
    with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
    constexpr RecurrentStateType S = decltype(state_type)::value;
    if (config.recurrent_storage == GdnRecurrentStorage::value_key)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_commit_kernel<GdnRecurrentStorage::value_key, S>), grid,
            dim3(32), 0, native, layer.matrix, layer.conv_state, saved, control,
            shape.key_heads, shape.value_heads, shape.head_dim);
    else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_commit_kernel<GdnRecurrentStorage::key_value, S>), grid,
            dim3(32), 0, native, layer.matrix, layer.conv_state, saved, control,
            shape.key_heads, shape.value_heads, shape.head_dim);
    });
    check_hip(hipGetLastError(), "GDN window commit launch");
}

// Output-norm prologue fork of `stream` (gdn_out_prologue_fork above): defined here, outside the launcher's internal
// namespace, because it is the public release entry (include/strix/hip_gdn_launcher.hpp).
void gdn_out_prologue_release(void* stream) {
    auto& all = gdn_out_prologue_forks();
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return;
    GdnOutPrologueFork fork;
    {
        const std::lock_guard lock(all.mutex);
        const auto found = all.forks.find(std::make_pair(device, static_cast<hipStream_t>(stream)));
        if (found == all.forks.end()) return;
        fork = found->second;
        all.forks.erase(found);
    }
    // The side stream's last launches write the execution stream's scratch: drained before anything is destroyed.
    (void)hipStreamSynchronize(fork.side);
    (void)hipEventDestroy(fork.joined);
    (void)hipEventDestroy(fork.forked);
    (void)hipStreamDestroy(fork.side);
}
// Multi-layer, multi-span persistent commit (ops/recur/gated_delta_commit_span.hpp). STRIX_GDN_COMMIT_SPANS=1 (default
// off: the per-layer launches) routes the callers that commit several layers or sessions through it; the
// window-accumulate cadence always uses it (its only standalone commit). Same per-head update as the per-layer launch.
bool gdn_row_span_commit_spans_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_GDN_COMMIT_SPANS", false);
    return on;
}
namespace {
// STRIX_GDN_COMMIT_SPANS_LAYERS = 1.. : layers per launch (unset or 0: as many whole layers as fit the span table).
// STRIX_GDN_COMMIT_SPANS_GROUPS = 1..1024: persistent work groups per launch (unset or 0: one per compute unit the
// runtime reports for the launch's device; no count is compiled in). Neither changes a value.
std::uint32_t gdn_commit_spans_layers() {
    static const std::uint32_t layers = strix::envcfg::number<std::uint32_t>("STRIX_GDN_COMMIT_SPANS_LAYERS", 0U, 0U, gcommit::kMaxSpans);
    return layers;
}
std::uint32_t gdn_commit_spans_groups() {
    static const std::uint32_t groups = strix::envcfg::number<std::uint32_t>("STRIX_GDN_COMMIT_SPANS_GROUPS", 0U, 0U, gcommit::kMaxGroups);
    return groups;
}
// Compute units of the current device as the runtime reports them (0: not reported; the plan then keeps the plain grid).
std::uint32_t gdn_commit_spans_compute_units() {
    const auto& device = hip::arch::detail::current_device_caps();
    const unsigned units = device.processors.compute_units;
    return units ? units : device.processors.reported;
}
// One launch over at most kMaxSpans validated spans.
void enqueue_gdn_commit_span_table(std::span<const GdnRowSpanCommitSpan> spans, const HipGdnLauncherConfig& config,
    hipStream_t stream) {
    if (spans.empty() || spans.size() > gcommit::kMaxSpans) throw std::logic_error("GDN multi-span commit launch exceeds its span table");
    const auto shape = gdn_row_span_shape(config.model);
    gcommit::Table table{};
    for (std::size_t i = 0; i < spans.size(); ++i)
        table.span[i] = {reinterpret_cast<std::uintptr_t>(spans[i].layer.matrix),
            reinterpret_cast<std::uintptr_t>(spans[i].layer.conv_state),
            reinterpret_cast<std::uintptr_t>(spans[i].layer.retained), reinterpret_cast<std::uintptr_t>(spans[i].control)};
    const auto layout = gdn_row_span_saved(config.model, nullptr);
    const auto count = static_cast<std::uint32_t>(spans.size());
    const auto geometry = gcommit::geometry(shape.value_heads, shape.head_dim, shape.conv_width);
    const auto grid = dim3(gcommit::groups(gcommit::total_units(geometry, count), gdn_commit_spans_compute_units(),
        gdn_commit_spans_groups()));
    const auto block = dim3(gcommit::kWaves * 32U);
    const auto launch = [&]<GdnRecurrentStorage Storage, RecurrentStateCadence C>(auto state_type) {
        constexpr RecurrentStateType S = decltype(state_type)::value;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_row_span_commit_spans_kernel<Storage, S, C>), grid, block, 0, stream,
            table, count, layout, shape.key_heads, shape.value_heads, shape.head_dim, shape.conv_width);
    };
    const auto storage = [&]<RecurrentStateCadence C>(auto state_type) {
        if (config.recurrent_storage == GdnRecurrentStorage::value_key) launch.template operator()<GdnRecurrentStorage::value_key, C>(state_type);
        else launch.template operator()<GdnRecurrentStorage::key_value, C>(state_type);
    };
    // The window cadence exists for 16-bit states only: no f32 instance of it is built.
    if (gdn_state_window_accum(config))
        with_state16_type(config.model.recurrent_state, [&](auto state_type) { storage.template operator()<RecurrentStateCadence::window>(state_type); });
    else
        with_state_type(config.model.recurrent_state, [&](auto state_type) { storage.template operator()<RecurrentStateCadence::row>(state_type); });
    check_hip(hipGetLastError(), "GDN multi-span commit launch");
}
// Matrix and conv-history bytes of every span, in span order (STRIX_GDN_COMMIT_SPANS_CHECK).
struct GdnCommitSpanImage {
    std::uint64_t matrix_bytes, conv_bytes;
    std::vector<std::uint8_t> bytes;
    GdnCommitSpanImage(std::span<const GdnRowSpanCommitSpan> spans, const HipGdnLauncherConfig& config, hipStream_t stream) {
        const auto shape = gdn_row_span_shape(config.model);
        matrix_bytes = recurrent_state_bytes(std::uint64_t{shape.value_heads} * shape.head_dim * shape.head_dim, config.model.recurrent_state);
        conv_bytes = std::uint64_t{shape.conv_width} * kGdnRowSpanKernel * sizeof(std::uint16_t);
        bytes.resize(spans.size() * (matrix_bytes + conv_bytes));
        check_hip(hipStreamSynchronize(stream), "GDN multi-span commit check synchronize");
        for (std::size_t i = 0; i < spans.size(); ++i) {
            auto* at = bytes.data() + i * (matrix_bytes + conv_bytes);
            check_hip(hipMemcpy(at, spans[i].layer.matrix, matrix_bytes, hipMemcpyDeviceToHost), "GDN multi-span commit check copy");
            check_hip(hipMemcpy(at + matrix_bytes, spans[i].layer.conv_state, conv_bytes, hipMemcpyDeviceToHost), "GDN multi-span commit check copy");
        }
    }
    void restore(std::span<const GdnRowSpanCommitSpan> spans) const {
        for (std::size_t i = 0; i < spans.size(); ++i) {
            const auto* at = bytes.data() + i * (matrix_bytes + conv_bytes);
            check_hip(hipMemcpy(spans[i].layer.matrix, at, matrix_bytes, hipMemcpyHostToDevice), "GDN multi-span commit check restore");
            check_hip(hipMemcpy(spans[i].layer.conv_state, at + matrix_bytes, conv_bytes, hipMemcpyHostToDevice), "GDN multi-span commit check restore");
        }
    }
};
} // namespace

void gdn_row_span_commit_spans_enqueue(std::span<const GdnRowSpanCommitSpan> spans, std::uint32_t sessions,
    const HipGdnLauncherConfig& config, void* stream) {
    if (spans.empty()) return;
    if (sessions == 0U || spans.size() % sessions != 0U)
        throw std::invalid_argument("GDN multi-span commit requires whole layers of every session");
    for (std::size_t i = 0; i < spans.size(); ++i) {
        validate_gdn_row_span(spans[i].layer, {}, false, spans[i].control, config, stream);
        for (std::size_t o = 0; o < i; ++o)
            if (spans[o].layer.matrix == spans[i].layer.matrix || spans[o].layer.conv_state == spans[i].layer.conv_state ||
                spans[o].layer.retained == spans[i].layer.retained)
                throw std::invalid_argument("GDN multi-span commit spans share layer state");
    }
    const auto native = static_cast<hipStream_t>(stream);
    const auto shape = gdn_row_span_shape(config.model);
    const bool accum = gdn_state_window_accum(config);
    if (!gcommit::admits(shape.value_heads, shape.head_dim, shape.conv_width)) {
        if (accum)
            throw std::invalid_argument(recurrent_state_cadence_route_refusal(RecurrentStateCadence::window, false,
                "GDN commit of this head geometry"));
        for (const auto& span : spans) enqueue_gdn_row_span_commit_layer(span.layer, span.control, config, stream);
        return;
    }
    const auto per_launch = gcommit::launch_items(sessions, gdn_commit_spans_layers());
    const auto run = [&] {
        for (std::size_t first = 0; first < spans.size(); first += per_launch)
            enqueue_gdn_commit_span_table(spans.subspan(first, std::min<std::size_t>(per_launch, spans.size() - first)), config, native);
    };
    // STRIX_GDN_COMMIT_SPANS_CHECK=1 (row cadence): the per-layer launches on the same inputs, every state byte compared.
    // The window cadence has no per-layer kernel to compare with (this launch is its only standalone commit): the
    // check cannot run there and says so, once, instead of passing silently.
    static const bool check = strix::envcfg::flag("STRIX_GDN_COMMIT_SPANS_CHECK", false);
    if (check && accum) {
        static std::once_flag skipped_once;
        std::call_once(skipped_once, [] {
            std::fprintf(stderr, "GDN multi-span commit check: SKIPPED under STRIX_RECURRENT_STATE_ACCUM=window (no per-layer "
                "reference of that cadence; qualify STRIX_GDN_COMMIT_SPANS_CHECK=1 under the row cadence first)\n");
        });
    }
    if (!check || accum) {
        run();
        return;
    }
    const GdnCommitSpanImage inputs(spans, config, native);
    for (const auto& span : spans) enqueue_gdn_row_span_commit_layer(span.layer, span.control, config, stream);
    const GdnCommitSpanImage reference(spans, config, native);
    inputs.restore(spans);
    run();
    const GdnCommitSpanImage candidate(spans, config, native);
    std::uint64_t differ = 0, mismatch = UINT64_MAX;
    for (std::uint64_t i = 0; i < reference.bytes.size(); ++i)
        if (reference.bytes[i] != candidate.bytes[i]) { ++differ; if (mismatch == UINT64_MAX) mismatch = i; }
    std::fprintf(stderr, "GDN multi-span commit check: spans %zu launches %u bytes %llu differ %llu first %lld\n", spans.size(),
        gcommit::launches(spans.size(), per_launch), static_cast<unsigned long long>(reference.bytes.size()),
        static_cast<unsigned long long>(differ), mismatch == UINT64_MAX ? -1LL : static_cast<long long>(mismatch));
    if (differ) throw std::runtime_error("GDN multi-span commit differs from the per-layer commit launches");
}
void gdn_row_span_commit_enqueue(const GdnRowSpanLayer& layer, const GdnRowSpanControl* control,
    const HipGdnLauncherConfig& config, void* stream) {
    if (gdn_state_window_accum(config)) {
        const GdnRowSpanCommitSpan one{layer, control};
        gdn_row_span_commit_spans_enqueue({&one, 1U}, 1U, config, stream);
        return;
    }
    enqueue_gdn_row_span_commit_layer(layer, control, config, stream);
}

namespace {
struct GdnRowSpanBinding {
    GdnRowSpanLayer layer;
    std::array<GdnRowSpanRow, gdn_row_span_max_rows> rows{};
    std::size_t count = 0;
};
GdnRowSpanBinding bind_gdn_row_span(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config,
    bool window) {
    if (rows.empty() || rows.size() > gdn_row_span_max_rows || (!window && rows.size() != 1U))
        throw std::invalid_argument("GDN window requires 1..8 row contexts");
    GdnRowSpanBinding result;
    std::array<PreparedGdnLaunch, gdn_row_span_max_rows> prepared{};
    for (std::size_t r = 0; r < rows.size(); ++r) {
        prepared[r] = prepare_gdn_launch(rows[r], &config.gdn);
        const auto& first = prepared[0];
        if (rows[r].layer != rows[0].layer || rows[r].position != rows[0].position + r ||
            prepared[r].matrix_state.address != first.matrix_state.address ||
            prepared[r].conv_state.address != first.conv_state.address ||
            prepared[r].tensors.qkv.runtime != first.tensors.qkv.runtime ||
            prepared[r].tensors.out.runtime != first.tensors.out.runtime)
            throw std::invalid_argument("GDN window rows do not share one layer at consecutive positions");
        result.rows[r] = {reinterpret_cast<const std::uint16_t*>(prepared[r].input.address),
            reinterpret_cast<std::uint16_t*>(prepared[r].output.address), prepared[r].workspace.qkv};
    }
    const auto& row = prepared[0]; const auto& tensors = row.tensors;
    const bool gsq_dense = config.gdn.dense_a8_projections && q8_rows::dense_a8_type(tensors.qkv.manifest->ggml_type) &&
        q8_rows::dense_a8_type(tensors.z.manifest->ggml_type) && q8_rows::dense_a8_type(tensors.out.manifest->ggml_type);
    if ((!gsq_dense && (tensors.qkv.manifest->ggml_type != 8U || tensors.z.manifest->ggml_type != 8U ||
         tensors.out.manifest->ggml_type != 8U)) || tensors.beta.manifest->ggml_type != tensors.alpha.manifest->ggml_type)
        throw std::invalid_argument("GDN window requires Q8_0 qkv/z/out and one beta/alpha type");
    const auto& model = config.gdn.model;
    const auto layer = static_cast<std::uint64_t>(*rows[0].layer);
    const auto ordinal = layer - (layer + 1U) / model.full_attention_interval;
    const auto per_layer = gdn_row_span_retained_bytes(model);
    if (!config.retained || ordinal >= model.gdn_layers || config.retained_bytes < (ordinal + 1U) * per_layer)
        throw std::invalid_argument("GDN window retained owner does not cover this layer");
    const auto address = [](const TensorPair& tensor) { return reinterpret_cast<const void*>(tensor.runtime->address); };
    auto& out = result.layer;
    out.qkv = address(tensors.qkv); out.z = address(tensors.z); out.beta = address(tensors.beta);
    out.alpha = address(tensors.alpha); out.out = address(tensors.out); out.conv = address(tensors.conv);
    out.qkv_planes4 = tensors.qkv.runtime->q8_planes4_address;
    out.z_planes4 = tensors.z.runtime->q8_planes4_address;
    out.out_planes4 = tensors.out.runtime->q8_planes4_address;
    out.dt = address(tensors.dt); out.a = address(tensors.a); out.norm = address(tensors.norm);
    out.gate_type = tensors.beta.manifest->ggml_type; out.conv_type = tensors.conv.manifest->ggml_type;
    out.qkv_type = tensors.qkv.manifest->ggml_type; out.z_type = tensors.z.manifest->ggml_type;
    out.out_type = tensors.out.manifest->ggml_type;
    out.dt_type = tensors.dt.manifest->ggml_type; out.a_type = tensors.a.manifest->ggml_type;
    out.norm_type = tensors.norm.manifest->ggml_type;
    out.matrix = reinterpret_cast<float*>(row.matrix_state.address);
    out.conv_state = reinterpret_cast<std::uint16_t*>(row.conv_state.address);
    out.retained = static_cast<std::byte*>(config.retained) + ordinal * per_layer;
    result.count = rows.size();
    validate_gdn_row_span(out, {result.rows.data(), window ? result.count : 0U}, window, config.control, config.gdn,
        hip_execution_stream());
    return result;
}
} // namespace

void gdn_row_span_rows_preflight(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config) {
    std::optional<GdnRowSpanBinding> local;
    static_cast<void>(KnownWindowRowsBindingScope::get(local, [&] { return bind_gdn_row_span(rows, config, true); }));
}
void gdn_row_span_rows_launch(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config) {
    std::optional<GdnRowSpanBinding> local;
    const auto& bound = KnownWindowRowsBindingScope::get(local, [&] { return bind_gdn_row_span(rows, config, true); });
    // The binding contains no positions; runtime admission checks each window's positions.
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.gdn.dense_trellis_projections);
#endif
    enqueue_bound_gdn_row_span(bound.layer, {bound.rows.data(), bound.count}, config.control, config.gdn, hip_execution_stream());
}
void gdn_row_span_commit_launch(const ExecutionDispatchContext& row, const HipGdnRowSpanConfig& config) {
    const auto bound = bind_gdn_row_span({&row, 1U}, config, false);
    gdn_row_span_commit_enqueue(bound.layer, config.control, config.gdn, hip_execution_stream());
}
void gdn_row_span_commit_cohort_launch(std::span<const HipGdnRowSpanCommitSession> sessions) {
    if (sessions.empty()) return;
    const auto& lead = sessions[0];
    if (!lead.config) throw std::invalid_argument("GDN cohort commit session has no configuration");
    const bool spans_route = gdn_row_span_commit_spans_enabled() || gdn_state_window_accum(lead.config->gdn);
    for (const auto& session : sessions) {
        if (!session.config || session.rows.size() != lead.rows.size() ||
            session.config->gdn.recurrent_storage != lead.config->gdn.recurrent_storage ||
            session.config->gdn.model.recurrent_state != lead.config->gdn.model.recurrent_state ||
            session.config->gdn.model.recurrent_state_cadence != lead.config->gdn.model.recurrent_state_cadence)
            throw std::invalid_argument("GDN cohort commit sessions differ in layers or state arithmetic");
        if (!spans_route) for (const auto& row : session.rows) gdn_row_span_commit_launch(row, *session.config);
    }
    if (!spans_route) return;
    // Layer-major spans: every session of layer 0, then layer 1, ... (gated_delta_commit_plan.hpp).
    std::vector<GdnRowSpanCommitSpan> spans;
    spans.reserve(lead.rows.size() * sessions.size());
    for (std::size_t layer = 0; layer < lead.rows.size(); ++layer)
        for (const auto& session : sessions) {
            if (!session.rows[layer].layer || session.rows[layer].layer != lead.rows[layer].layer)
                throw std::invalid_argument("GDN cohort commit sessions list their layers in different orders");
            spans.push_back({bind_gdn_row_span({&session.rows[layer], 1U}, *session.config, false).layer, session.config->control});
        }
    gdn_row_span_commit_spans_enqueue(spans, static_cast<std::uint32_t>(sessions.size()), lead.config->gdn, hip_execution_stream());
}
void gdn_row_span_commit_layers_launch(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config) {
    const HipGdnRowSpanCommitSession session{rows, &config};
    gdn_row_span_commit_cohort_launch({&session, 1U});
}

namespace {
template <class Body> void gdn_row_span_rows_dispatch(std::size_t rows, Body&& body) {
    switch (rows) {
    case 1: body(std::integral_constant<unsigned, 1U>{}); break;
    case 2: body(std::integral_constant<unsigned, 2U>{}); break;
    case 3: body(std::integral_constant<unsigned, 3U>{}); break;
    case 4: body(std::integral_constant<unsigned, 4U>{}); break;
    case 5: body(std::integral_constant<unsigned, 5U>{}); break;
    case 6: body(std::integral_constant<unsigned, 6U>{}); break;
    case 7: body(std::integral_constant<unsigned, 7U>{}); break;
    case 8: body(std::integral_constant<unsigned, 8U>{}); break;
    default: throw std::invalid_argument("GDN window requires 1..8 rows");
    }
}
struct GdnCohortBinding {
    std::array<GdnRowSpanBinding, gdn_row_span_cohort_max_segments> segments;
    std::size_t count = 0;
};
GdnCohortBinding bind_gdn_row_span_cohort(std::span<const HipGdnRowSpanCohortSegment> segments) {
    if (segments.empty() || segments.size() > gdn_row_span_cohort_max_segments)
        throw std::invalid_argument("GDN cohort window requires 1..64 session segments");
    GdnCohortBinding out;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto& segment = segments[s];
        if (!segment.config || segment.rows.empty() || *segment.rows[0].layer != *segments[0].rows[0].layer ||
            segment.config->gdn.dense_a8_projections != segments[0].config->gdn.dense_a8_projections ||
            segment.config->gdn.dense_trellis_projections != segments[0].config->gdn.dense_trellis_projections ||
            segment.config->gdn.recurrent_storage != segments[0].config->gdn.recurrent_storage ||
            segment.config->gdn.model.recurrent_state != segments[0].config->gdn.model.recurrent_state)
            throw std::invalid_argument("GDN cohort window segments differ in layer or arithmetic");
        // Every session segment passes the complete single-session window binding.
        out.segments[s] = bind_gdn_row_span(segment.rows, *segment.config, true);
    }
    out.count = segments.size();
    return out;
}
} // namespace

// Private sinks of the padding rows of cohort projections, one buffer per stream (allocated zeroed on first use,
// grown on demand; that stream is drained before a larger one replaces it). One stream's launches are ordered, so
// a per-stream buffer is never written by two streams at once; inside a launch every padding row owns its slice
// (cohort_pad_layout), so no two CTAs share a padding address.
static std::byte* gdn_cohort_pad_sink(hipStream_t stream, std::uint64_t bytes) {
    struct Sink { void* memory = nullptr; std::uint64_t held = 0; };
    static std::map<hipStream_t, Sink> sinks;
    static std::mutex mutex;
    const std::lock_guard lock(mutex);
    auto& sink = sinks[stream];
    if (sink.held < bytes) {
        if (sink.memory) {
            check_hip(hipStreamSynchronize(stream), "drain GDN cohort pad sink");
            check_hip(hipFree(sink.memory), "free GDN cohort pad sink");
            sink = {};
        }
        check_hip(hipMalloc(&sink.memory, bytes), "allocate GDN cohort pad sink");
        check_hip(hipMemsetAsync(sink.memory, 0, bytes, stream), "zero GDN cohort pad sink");
        sink.held = bytes;
    }
    return static_cast<std::byte*>(sink.memory);
}
// Parts 1 and 4 of one cohort launch: 1..8 rows, or 16 / 32 rows (cohorts of several 8-row chunks; the 16-row-tile
// projection forms, per-row arithmetic of the 1..8-row forms), or 64 rows (the wide tile: one WMMA row tile of the
// same dense A8 family, slot pitch 64). Wider cohorts run several such launches (cohort_tile_plan).
template <class Body> void gdn_cohort_rows_dispatch(std::size_t rows, Body&& body) {
    switch (rows) {
    case 16: body(std::integral_constant<unsigned, 16U>{}); break;
    case 32: body(std::integral_constant<unsigned, 32U>{}); break;
    case 64: body(std::integral_constant<unsigned, 64U>{}); break;
    default:
        if (rows > gdn_row_span_max_rows) throw std::invalid_argument("GDN cohort window requires 1..8, 16, 32 or 64 rows");
        gdn_row_span_rows_dispatch(rows, std::forward<Body>(body));
    }
}
// Part 2 (prepare and recurrence) of every cohort segment in one launch each:
// legacy 2/4/8 rows, or 1..8 through the separate ANYSEG entry points.
// tail (gdn::cohort_tail): the recurrence launch is the cohort tail, which also runs every row's gated norm.
template <bool Replay, class Table>
static void enqueue_gdn_row_span_segment_table(const Table& all, std::span<const GdnRowSpanCohortSegment> segments,
    const HipGdnLauncherConfig& config, hipStream_t stream, [[maybe_unused]] bool anyseg, bool tail);
static void enqueue_gdn_row_span_segments(std::span<const GdnRowSpanCohortSegment> segments, const HipGdnLauncherConfig& config,
    hipStream_t stream, bool anyseg = false, bool tail = false) {
    if (segments.size() > gdn_row_span_cohort_max_segments) throw std::invalid_argument("GDN cohort segments exceed 64 sessions");
    // The kernel table holds eight segments: more sessions run as consecutive launches of at most eight. Every block
    // reads and writes only its own segment's state, so the split changes no value.
    if (segments.size() > gdn_row_span_max_rows) {
        enqueue_gdn_row_span_segments(segments.first(gdn_row_span_max_rows), config, stream, anyseg, tail);
        enqueue_gdn_row_span_segments(segments.subspan(gdn_row_span_max_rows), config, stream, anyseg, tail);
        return;
    }
    const auto shape = gdn_row_span_shape(config.model);
    GdnSegments all{};
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto& segment = segments[s];
        auto& g = all.segment[s];
        g.count = static_cast<std::uint32_t>(segment.rows.size());
        for (std::uint32_t r = 0; r < g.count; ++r) {
            g.rows.qkv[r] = segment.rows[r].workspace; g.rows.z[r] = g.rows.qkv[r] + shape.conv_width;
            g.rows.beta[r] = g.rows.z[r] + shape.value_width; g.rows.gate[r] = g.rows.beta[r] + shape.value_heads;
            g.rows.core[r] = g.rows.gate[r] + shape.value_heads;
        }
        g.conv_state = segment.layer.conv_state; g.matrix = segment.layer.matrix;
        g.saved = gdn_row_span_saved(config.model, segment.layer.retained); g.control = segment.control;
    }
    // A planned round (any segment with a host snapshot) runs the replay-plan entry points; otherwise the incumbent
    // segment kernels run with their unchanged table.
    const bool planned = std::any_of(segments.begin(), segments.end(), [](const auto& s) { return s.replay != nullptr; });
    if (!planned) {
        enqueue_gdn_row_span_segment_table<false>(all, segments, config, stream, anyseg, tail);
        return;
    }
    GdnReplaySegments replay{};
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto control = recur::bind_gdn_segment_control(segments[s].control, segments[s].replay);
        replay.segment[s].base = all.segment[s];
        replay.segment[s].base.control = control.mapped;
        replay.segment[s].replay = control.value;
    }
    enqueue_gdn_row_span_segment_table<true>(replay, segments, config, stream, anyseg, tail);
}
template <bool Replay, class Table>
static void enqueue_gdn_row_span_segment_table(const Table& all, std::span<const GdnRowSpanCohortSegment> segments,
    const HipGdnLauncherConfig& config, hipStream_t stream, [[maybe_unused]] bool anyseg, bool tail) {
    const auto shape = gdn_row_span_shape(config.model);
    const auto& layer = segments[0].layer;
    const auto count = static_cast<std::uint32_t>(segments.size());
    static const bool parallel_gates = strix::envcfg::flag("STRIX_GDN_ROW_SPAN_PREPARE_GATES", false);
    const auto prepare = [&] {
        if constexpr (Replay)
            return parallel_gates ? gdn_row_span_prepare_replay_kernel<true> : gdn_row_span_prepare_replay_kernel<false>;
        else
            return anyseg
                ? (parallel_gates ? gdn_row_span_prepare_anyseg_kernel<true> : gdn_row_span_prepare_anyseg_kernel<false>)
                : (parallel_gates ? gdn_row_span_prepare_segments_kernel<true> : gdn_row_span_prepare_segments_kernel<false>);
    }();
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, prepare, dim3(shape.key_heads * 2U + shape.value_heads + 1U, count), dim3(kRecurrentThreads), 0, stream, all,
        layer.conv, small_weight_kind(layer.conv_type), layer.dt, small_weight_kind(layer.dt_type), layer.a,
        small_weight_kind(layer.a_type), shape.key_heads, shape.value_heads, shape.head_dim, config.model.gdn_qk_l2_epsilon);
    check_hip(hipGetLastError(), "GDN cohort segments prepare launch");
    const bool accum = gdn_state_window_accum(config);
    if (tail) {
        const auto launch = [&]<unsigned Rows>() {
            if (accum) {
                with_state16_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
                    constexpr RecurrentStateType S = decltype(state_type)::value;
                    const auto kernel = [&] {
                        if constexpr (Replay)
                            return config.recurrent_storage == GdnRecurrentStorage::value_key
                                ? gdn_row_span_recurrent_norm_replay_accum_kernel<Rows, GdnRecurrentStorage::value_key, S>
                                : gdn_row_span_recurrent_norm_replay_accum_kernel<Rows, GdnRecurrentStorage::key_value, S>;
                        else
                            return config.recurrent_storage == GdnRecurrentStorage::value_key
                                ? gdn_row_span_recurrent_norm_segments_accum_kernel<Rows, GdnRecurrentStorage::value_key, S>
                                : gdn_row_span_recurrent_norm_segments_accum_kernel<Rows, GdnRecurrentStorage::key_value, S>;
                    }();
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(shape.value_heads, count), dim3(512), 0, stream, all,
                        shape.key_heads, layer.norm, small_weight_kind(layer.norm_type), config.model.rms_norm_epsilon);
                });
                return;
            }
            with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
                constexpr RecurrentStateType S = decltype(state_type)::value;
                const auto kernel = [&] {
                    if constexpr (Replay)
                        return config.recurrent_storage == GdnRecurrentStorage::value_key
                            ? gdn_row_span_recurrent_norm_replay_kernel<Rows, GdnRecurrentStorage::value_key, S>
                            : gdn_row_span_recurrent_norm_replay_kernel<Rows, GdnRecurrentStorage::key_value, S>;
                    else
                        return config.recurrent_storage == GdnRecurrentStorage::value_key
                            ? gdn_row_span_recurrent_norm_segments_kernel<Rows, GdnRecurrentStorage::value_key, S>
                            : gdn_row_span_recurrent_norm_segments_kernel<Rows, GdnRecurrentStorage::key_value, S>;
                }();
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(shape.value_heads, count), dim3(512), 0, stream, all,
                    shape.key_heads, layer.norm, small_weight_kind(layer.norm_type), config.model.rms_norm_epsilon);
            });
        };
        // gdn::cohort_tail admits one size for every session (2, 4 or 8 rows).
        switch (segments[0].rows.size()) {
        case 2: launch.template operator()<2U>(); break;
        case 4: launch.template operator()<4U>(); break;
        case 8: launch.template operator()<8U>(); break;
        default: throw std::logic_error("GDN cohort tail admitted a session size without a whole-head form");
        }
        check_hip(hipGetLastError(), "GDN cohort segments tail launch");
        return;
    }
    const std::uint32_t window_columns = gdn_row_span_window_columns();
    const auto recurrence = [&]<std::uint32_t Columns>() {
        const auto tiles = dim3(shape.value_heads * (shape.head_dim / Columns), count);
        const auto launch = [&]<GdnRecurrentStorage Storage>() {
          if (accum) {
            // One table form for every count 1..8 (the 2 / 4 / 8 table is the same cases).
            with_state16_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
                constexpr RecurrentStateType S = decltype(state_type)::value;
                const auto kernel = [&] {
                    if constexpr (Replay) return gdn_row_span_recurrent_replay_accum_kernel<Storage, Columns, S>;
                    else return gdn_row_span_recurrent_anyseg_accum_kernel<Storage, Columns, S>;
                }();
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, tiles, dim3(32), 0, stream, all, shape.key_heads, shape.head_dim);
            });
            return;
          }
          with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
            constexpr RecurrentStateType S = decltype(state_type)::value;
            const auto kernel = [&] {
                if constexpr (Replay) return gdn_row_span_recurrent_replay_kernel<Storage, Columns, S>;
                else return anyseg ? gdn_row_span_recurrent_anyseg_kernel<Storage, Columns, S>
                    : gdn_row_span_recurrent_segments_kernel<Storage, Columns, S>;
            }();
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, tiles, dim3(32), 0, stream, all, shape.key_heads, shape.head_dim);
          });
        };
        if (config.recurrent_storage == GdnRecurrentStorage::value_key) launch.template operator()<GdnRecurrentStorage::value_key>();
        else launch.template operator()<GdnRecurrentStorage::key_value>();
    };
    if (window_columns == 4U) recurrence.template operator()<4U>();
    else if (window_columns == 2U) recurrence.template operator()<2U>();
    else recurrence.template operator()<8U>();
    check_hip(hipGetLastError(), "GDN cohort segments recurrence launch");
}
void gdn_row_span_cohort_enqueue(std::span<const GdnRowSpanCohortSegment> segments, const HipGdnLauncherConfig& config, void* stream) {
#if defined(STRIX_HAS_EXPERIMENTAL_DENSE_TRELLIS)
    HipDenseTrellisScope arithmetic(config.dense_trellis_projections);
#endif
    if (segments.empty() || segments.size() > gdn_row_span_cohort_max_segments)
        throw std::invalid_argument("GDN cohort window requires 1..64 session segments");
    std::array<GdnRowSpanRow, gdn_row_span_cohort_max_rows> rows{};
    std::size_t count = 0;
    const auto& a = segments[0].layer;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const auto& segment = segments[s];
        validate_gdn_row_span(segment.layer, segment.rows, true, segment.control, config, stream);
        const auto& b = segment.layer;
        if (count + segment.rows.size() > gdn_row_span_cohort_max_rows)
            throw std::invalid_argument("GDN cohort window segments exceed 128 rows");
        if (a.qkv != b.qkv || a.z != b.z || a.beta != b.beta || a.alpha != b.alpha || a.out != b.out || a.conv != b.conv ||
            a.dt != b.dt || a.a != b.a || a.norm != b.norm || a.gate_type != b.gate_type || a.conv_type != b.conv_type ||
            a.dt_type != b.dt_type || a.a_type != b.a_type || a.norm_type != b.norm_type)
            throw std::invalid_argument("GDN cohort window segments bind different weights");
        for (std::size_t o = 0; o < s; ++o)
            if (segments[o].layer.matrix == b.matrix || segments[o].layer.conv_state == b.conv_state ||
                segments[o].layer.retained == b.retained || segments[o].control == segment.control)
                throw std::invalid_argument("GDN cohort window segments share session state");
        for (const auto& row : segment.rows) rows[count++] = row;
    }
    // More than 8 rows: the dense A8 16-row-tile WMMA forms, or the exact FP32 Q8 wide forms (T = 16 / 32, every
    // row bitwise its R1 = 1..8-row arithmetic, tests/hip_q8_rows_projection_tests.hip) while no lossy copy that
    // only the 1..8-row forms read is registered (known_window_exact_wide_rows). Split projections into existing
    // row forms; only 15 / 31 retain a sink row reading row 0, since splitting would save just one row.
    if (count > gdn_row_span_max_rows && !config.dense_a8_projections &&
        (config.dense_f16_prefill || config.dense_trellis_projections ||
         !known_window_exact_wide_rows(q6p::q8_copy_count() != 0U || q6p::iu4::count() != 0U || q6p::iu4::tap_active())))
        throw std::invalid_argument("GDN cohort window of more than 8 rows requires dense A8 or exact Q8 wide rows");
    const auto native = static_cast<hipStream_t>(stream);
    auto plan = cohort_row_split(count);
    // STRIX_COHORT_GDN_SPLIT=1 selects the split; the default stays the padded 16 / 32-row launch until a served
    // cohort of 9..15 / 17..31 rows has passed the bitwise gate (the lockstep CLI cohorts never exceed 8 rows per
    // call). In-process A/B: STRIX_COHORT_AB_OFF=gdnsplit.
    static const bool split = [] { const char* v = ::strix::levers::raw("STRIX_COHORT_GDN_SPLIT"); return v && v[0] == '1'; }();
    // Unsplit above 32 rows: full 64-row launches (the wide tile: parts 1 and 4 stream their weights once per
    // launch, so 33..64 rows take one sweep instead of two and 97..128 rows two instead of four), then the tail as
    // one launch padded to 16 / 32 / 64 rows (a tail of 1..8 rows keeps its own form). Up to 32 rows this is the one
    // padded 16 / 32-row launch, unchanged. Every row keeps its per-row arithmetic (same dense A8 WMMA family, rows
    // independent). In-process A/B: STRIX_COHORT_AB_OFF=gdn64 restores the 32-row tile.
    if (count > gdn_row_span_max_rows && (!split || known_window_cohort_feature_off("gdnsplit")))
        plan = cohort_tile_plan(count, known_window_cohort_feature_off("gdn64") ? kCohortNarrowRows : kCohortWideTileRows);
    const auto padded = cohort_plan_padded_rows(plan, count);
    if (padded > rows.size()) throw std::logic_error("GDN cohort padded rows exceed the row table");
    if (padded > count) {
        // Padding rows read row 0's input (read-only) and write only their own workspace / output slice.
        const auto shape = gdn_row_span_shape(config.model);
        const auto layout = cohort_pad_layout(padded - count,
            (static_cast<std::uint64_t>(shape.conv_width) + 2U * shape.value_width + 2U * shape.value_heads) * sizeof(float),
            static_cast<std::uint64_t>(config.model.hidden_size) * 2U);
        const auto sink = gdn_cohort_pad_sink(native, layout.bytes);
        for (auto r = count; r < padded; ++r)
            rows[r] = {rows[0].input, reinterpret_cast<std::uint16_t*>(sink + layout.output(r - count)),
                reinterpret_cast<float*>(sink + layout.workspace(r - count))};
    }
    const std::span<const GdnRowSpanRow> all(rows.data(), padded);
    for (const auto& launch : plan) {
        if (launch.rows == 0U) break;
        gdn_cohort_rows_dispatch(launch.rows, [&](auto width) {
            enqueue_gdn_row_span<decltype(width)::value>(a, all.subspan(launch.offset, launch.rows),
                segments[0].control, config, native, 1U);
        });
    }
    // Part 2 of every segment in one prepare and one recurrence launch (STRIX_COHORT_GDN_SEGMENTS=0: one pair per
    // segment). The tiled recurrence (STRIX_GDN_ROW_SPAN_TILED=1) keeps one pair per segment.
    static const bool segmented = strix::envcfg::flag("STRIX_COHORT_GDN_SEGMENTS", true);
    const bool tiled = gdn_row_span_tiled_enabled();
    static const bool anyseg_set = strix::envcfg::flag("STRIX_COHORT_GDN_ANYSEG", false);
    const bool anyseg = anyseg_set && !known_window_cohort_feature_off("anyseg"); // in-process A/B: STRIX_COHORT_AB_OFF=anyseg
    bool fused = segmented && !tiled && segments.size() >= 2U && !known_window_cohort_feature_off("gdnseg");
    for (const auto& segment : segments)
        fused = fused && (anyseg || segment.rows.size() == 2U || segment.rows.size() == 4U || segment.rows.size() == 8U);
    if (fused && anyseg) {
        static const bool noted = [&] {
            std::fprintf(stderr, "lever active: STRIX_COHORT_GDN_ANYSEG (first launch: %zu segments)\n", segments.size());
            return true;
        }();
        static_cast<void>(noted);
    }
    // Cohort tail (include/strix/gdn_cohort_tail.hpp, STRIX_GDN_COHORT_TAIL=0 or STRIX_COHORT_AB_OFF=gdntail restores the
    // separate launches): the segments recurrence also runs the gated norm of its rows, so part 4 skips the norm launch.
    static const bool tail_set = strix::envcfg::flag("STRIX_GDN_COHORT_TAIL", true);
    std::array<std::uint32_t, gdn_row_span_cohort_max_segments> session_rows{};
    std::uint32_t admitted_sizes = 0U;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        session_rows[s] = static_cast<std::uint32_t>(segments[s].rows.size());
        if (qpersist_gdn_row_span_tail_admitted(session_rows[s])) admitted_sizes |= gdn::cohort_tail_size_bit(session_rows[s]);
    }
    const bool tail = gdn::cohort_tail({.enabled = tail_set && !known_window_cohort_feature_off("gdntail"),
        .segments_launch = fused, .dense_a8 = config.dense_a8_projections, .columns = gdn_row_span_window_columns(),
        .head_dim = gdn_row_span_shape(config.model).head_dim,
        .admitted_sizes = admitted_sizes, .session_rows = {session_rows.data(), segments.size()}});
    if (fused) enqueue_gdn_row_span_segments(segments, config, native, anyseg, tail);
    else for (const auto& segment : segments)
        gdn_row_span_rows_dispatch(segment.rows.size(), [&](auto width) {
            enqueue_gdn_row_span<decltype(width)::value>(segment.layer, segment.rows, segment.control, config, native, 2U);
        });
    for (const auto& launch : plan) {
        if (launch.rows == 0U) break;
        gdn_cohort_rows_dispatch(launch.rows, [&](auto width) {
            enqueue_gdn_row_span<decltype(width)::value>(a, all.subspan(launch.offset, launch.rows),
                segments[0].control, config, native, tail ? 12U : 4U);
        });
    }
}

void gdn_row_span_cohort_rows_preflight(std::span<const HipGdnRowSpanCohortSegment> segments) {
    static_cast<void>(bind_gdn_row_span_cohort(segments));
}
void gdn_row_span_cohort_rows_launch(std::span<const HipGdnRowSpanCohortSegment> segments) {
    const auto bound = bind_gdn_row_span_cohort(segments);
    std::array<GdnRowSpanCohortSegment, gdn_row_span_cohort_max_segments> layers{};
    for (std::size_t s = 0; s < bound.count; ++s)
        layers[s] = {bound.segments[s].layer, {bound.segments[s].rows.data(), bound.segments[s].count},
            segments[s].config->control, segments[s].replay};
    gdn_row_span_cohort_enqueue({layers.data(), bound.count}, segments[0].config->gdn, hip_execution_stream());
}

#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
void gdn_row_span_serial_row_probe(const GdnRowSpanLayer& layer, const GdnRowSpanRow& row,
    const HipGdnLauncherConfig& config, void* stream_ptr) {
    const GdnRowSpanControl unused{};
    validate_gdn_row_span(layer, {&row, 1U}, true, &unused, config, stream_ptr);
    const auto shape = gdn_row_span_shape(config.model);
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const auto workspace = gdn_row_span_rows<1U>({&row, 1U}, shape);
    const auto binding = [](const void* weights, std::uint64_t bytes) {
        RuntimeTensorBinding result; result.address = reinterpret_cast<std::uintptr_t>(weights); result.bytes = bytes;
        return result;
    };
    const auto q8 = [](std::uint32_t width, std::uint32_t outputs) { return width / 32ULL * outputs * sizeof(Q8Block); };
    const auto gate_bytes = layer.gate_type ? q8(shape.hidden, shape.value_heads) : 4ULL * shape.hidden * shape.value_heads;
    const auto mode = ProjectionMode::prefetch8_wave8;
    launch_projection_by_kind(WeightKind::q8_0, row.input, binding(layer.qkv, q8(shape.hidden, shape.conv_width)),
        shape.hidden, shape.conv_width, workspace.qkv[0], mode, stream, nullptr);
    launch_projection_by_kind(WeightKind::q8_0, row.input, binding(layer.z, q8(shape.hidden, shape.value_width)),
        shape.hidden, shape.value_width, workspace.z[0], mode, stream, nullptr);
    launch_projection_by_kind(weight_kind(layer.gate_type), row.input, binding(layer.beta, gate_bytes),
        shape.hidden, shape.value_heads, workspace.beta[0], mode, stream, nullptr);
    launch_projection_by_kind(weight_kind(layer.gate_type), row.input, binding(layer.alpha, gate_bytes),
        shape.hidden, shape.value_heads, workspace.gate[0], mode, stream, nullptr);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, conv_update_kernel, dim3((shape.conv_width + kProjectionThreads - 1U) / kProjectionThreads),
        dim3(kProjectionThreads), 0, stream, workspace.qkv[0], layer.conv_state, layer.conv,
        small_weight_kind(layer.conv_type), shape.conv_width, kGdnRowSpanKernel, nullptr);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transform_beta_gate_kernel, dim3((shape.value_heads + kProjectionThreads - 1U) / kProjectionThreads),
        dim3(kProjectionThreads), 0, stream, workspace.beta[0], workspace.gate[0], layer.dt,
        small_weight_kind(layer.dt_type), layer.a, small_weight_kind(layer.a_type), shape.value_heads);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, normalize_qk_kernel, dim3(shape.key_heads * 2U), dim3(kRecurrentThreads), 0, stream,
        workspace.qkv[0], shape.key_heads, shape.head_dim, config.model.gdn_qk_l2_epsilon, nullptr);
    if (config.recurrent_layout == HipGdnRecurrentLayout::baseline && config.recurrent_storage == GdnRecurrentStorage::key_value) {
        with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
            constexpr RecurrentStateType S = decltype(state_type)::value;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, recurrent_step_kernel<S>, dim3(shape.value_heads * (shape.head_dim / kValueTile)),
                dim3(kRecurrentThreads), 0, stream, workspace.qkv[0], workspace.beta[0], workspace.gate[0], layer.matrix,
                workspace.core[0], shape.key_heads, shape.value_heads, shape.head_dim, nullptr);
        });
    } else {
        refuse_non_f32_state(config, "gdn window serial reference layout / value-key storage");
        PreparedGdnLaunch prepared{};
        prepared.workspace = {workspace.qkv[0], workspace.z[0], workspace.beta[0], workspace.gate[0], workspace.core[0], 0};
        prepared.matrix_state.address = reinterpret_cast<std::uintptr_t>(layer.matrix);
        prepared.key_heads = shape.key_heads; prepared.value_heads = shape.value_heads; prepared.head_dim = shape.head_dim;
        const GdnEmitTarget target{stream, nullptr, nullptr, 0, nullptr};
        if (config.recurrent_storage == GdnRecurrentStorage::value_key)
            emit_gdn_recurrent_layout<GdnRecurrentStorage::value_key>(prepared, config.recurrent_layout, target);
        else emit_gdn_recurrent_layout(prepared, config.recurrent_layout, target);
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_kernel, dim3(shape.value_heads), dim3(kRecurrentThreads), 0, stream,
        workspace.core[0], workspace.z[0], layer.norm, small_weight_kind(layer.norm_type), shape.value_heads,
        shape.head_dim, config.model.rms_norm_epsilon, nullptr);
    check_hip(hipGetLastError(), "GDN window serial reference core launch");
    launch_output_by_kind(WeightKind::q8_0, workspace.core[0], binding(layer.out, q8(shape.value_width, shape.hidden)),
        shape.value_width, shape.hidden, row.output, true, true, stream, nullptr);
}
#endif

#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
template <unsigned Rows>
void enqueue_retained_recurrent_probe(std::span<const GdnRecurrentWindowRowView> input,
    GdnKnownWindowProjectionView state, std::uint32_t key_heads,
    std::uint32_t value_heads, std::uint32_t head_dim, hipStream_t stream) {
    GdnRecurrentWindowPointers<Rows> views{};
    for (unsigned r = 0; r < Rows; ++r) {
        views.qkv[r] = reinterpret_cast<const float*>(input[r].qkv.address);
        views.beta[r] = reinterpret_cast<const float*>(input[r].beta.address);
        views.gate[r] = reinterpret_cast<const float*>(input[r].gate.address);
        views.core[r] = reinterpret_cast<float*>(input[r].core.address);
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(recurrent_retained_window_kernel<Rows>),
        dim3(value_heads * (head_dim / kValueTile)), dim3(kRecurrentThreads), 0, stream,
        views, reinterpret_cast<float*>(state.address), key_heads, value_heads, head_dim);
    check_hip(hipGetLastError(), "GDN retained-window diagnostic recurrence launch");
}
void gdn_recurrent_window_probe(std::span<const GdnRecurrentWindowRowView> rows,
    GdnKnownWindowProjectionView state, std::uint32_t key_heads, std::uint32_t value_heads,
    std::uint32_t head_dim, GdnRetainedWindowMode mode, void* stream) {
    if ((rows.size() != 2U && rows.size() != 4U) || key_heads != 16U || value_heads != 48U || head_dim != 128U ||
        (mode != GdnRetainedWindowMode::serial_rows && mode != GdnRetainedWindowMode::retained_rows) ||
        !stream || static_cast<hipStream_t>(stream) == hipStreamLegacy || static_cast<hipStream_t>(stream) == hipStreamPerThread ||
        current_hip_launch_context())
        throw std::invalid_argument("GDN retained-window diagnostic requires canonical R2/R4 and a standalone eager stream");
    std::array<GdnKnownWindowRange, 12> reads{};
    std::array<GdnKnownWindowRange, 5> writes{};
    const auto check_view = [](GdnKnownWindowProjectionView view, std::uint64_t required) {
        validate_gdn_known_window_range({view.address, view.bytes}, 16U);
        if (view.bytes < required) throw std::invalid_argument("GDN retained-window diagnostic view is undersized");
    };
    for (unsigned r = 0; r < rows.size(); ++r) {
        check_view(rows[r].qkv, static_cast<std::uint64_t>(key_heads * 2U + value_heads) * head_dim * sizeof(float));
        check_view(rows[r].beta, static_cast<std::uint64_t>(value_heads) * sizeof(float));
        check_view(rows[r].gate, static_cast<std::uint64_t>(value_heads) * sizeof(float));
        check_view(rows[r].core, static_cast<std::uint64_t>(value_heads) * head_dim * sizeof(float));
        reads[3U*r] = {rows[r].qkv.address, rows[r].qkv.bytes};
        reads[3U*r+1U] = {rows[r].beta.address, rows[r].beta.bytes};
        reads[3U*r+2U] = {rows[r].gate.address, rows[r].gate.bytes};
        writes[r] = {rows[r].core.address, rows[r].core.bytes};
    }
    check_view(state, static_cast<std::uint64_t>(value_heads) * head_dim * head_dim * sizeof(float));
    writes[rows.size()] = {state.address, state.bytes};
    for (unsigned i = 0; i <= rows.size(); ++i) {
        for (unsigned r = 0; r < 3U*rows.size(); ++r) require_gdn_known_window_disjoint(writes[i], reads[r]);
        for (unsigned j = 0; j < i; ++j) require_gdn_known_window_disjoint(writes[i], writes[j]);
    }
    if (recurrent_state_policy().type != RecurrentStateType::f32)  // no config here: the diagnostic is f32-only
        throw std::invalid_argument(recurrent_state_route_refusal(recurrent_state_policy().type, false, "gdn retained-window diagnostic"));
    const auto native_stream = static_cast<hipStream_t>(stream);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(native_stream, &capture), "query GDN retained-window diagnostic capture");
    if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("GDN retained-window diagnostic cannot be captured");
    check_hip(hipPeekAtLastError(), "GDN retained-window diagnostic pre-enqueue stale error");
    if (mode == GdnRetainedWindowMode::serial_rows) {
        for (const auto& row : rows) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, recurrent_step_kernel<RecurrentStateType::f32>, dim3(value_heads * (head_dim / kValueTile)), dim3(kRecurrentThreads), 0,
                native_stream, reinterpret_cast<const float*>(row.qkv.address), reinterpret_cast<const float*>(row.beta.address),
                reinterpret_cast<const float*>(row.gate.address), reinterpret_cast<float*>(state.address),
                reinterpret_cast<float*>(row.core.address), key_heads, value_heads, head_dim, nullptr);
            check_hip(hipGetLastError(), "GDN retained-window diagnostic incumbent recurrence launch");
        }
    } else if (rows.size() == 2U) enqueue_retained_recurrent_probe<2U>(rows, state, key_heads, value_heads, head_dim, native_stream);
    else enqueue_retained_recurrent_probe<4U>(rows, state, key_heads, value_heads, head_dim, native_stream);
}

void gdn_known_window_r2_input_stage_probe(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config, GdnKnownWindowFormat format,
    GdnKnownWindowProjectionMode mode) {
    if ((format != GdnKnownWindowFormat::q8_all5 && format != GdnKnownWindowFormat::q8_rows2_f32_gates) ||
        (mode != GdnKnownWindowProjectionMode::incumbent_row_loop && mode != GdnKnownWindowProjectionMode::rows2))
        throw std::invalid_argument("GDN known-window input-stage diagnostic format or mode is invalid");
    const auto internal_format = format == GdnKnownWindowFormat::q8_all5
        ? Format::all_q8 : Format::q8_large_f32_gates;
    const auto prepared = prepare_gdn_known_window_rows(rows, config, internal_format);
    if (mode == GdnKnownWindowProjectionMode::rows2) {
        enqueue_gdn_known_window_inputs(prepared, internal_format, config);
    } else {
        for (const auto& row : prepared) {
            const auto* input = reinterpret_cast<const std::uint16_t*>(row.input.address);
            const auto project = [&](const TensorPair& tensor, std::uint32_t outputs, float* output) {
                launch_projection_by_kind(weight_kind(tensor.manifest->ggml_type), input,
                    *tensor.runtime, row.hidden, outputs, output, row.projection_mode,
                    hip_execution_stream(), nullptr);
            };
            project(row.tensors.qkv, row.conv_width, row.workspace.qkv);
            project(row.tensors.z, row.value_width, row.workspace.z);
            project(row.tensors.beta, row.value_heads, row.workspace.beta);
            project(row.tensors.alpha, row.value_heads, row.workspace.gate);
        }
    }
}

void gdn_known_window_r2_projection_probe(GdnKnownWindowProjectionDirection direction,
    GdnKnownWindowProjectionMode mode, std::span<const GdnKnownWindowProjectionView, 2> input,
    GdnKnownWindowProjectionView weights, std::span<const GdnKnownWindowProjectionView, 2> output,
    std::uint32_t width, std::uint32_t outputs, void* stream) {
    if ((direction != GdnKnownWindowProjectionDirection::bf16_to_fp32 &&
         direction != GdnKnownWindowProjectionDirection::fp32_to_bf16) ||
        (mode != GdnKnownWindowProjectionMode::incumbent_row_loop && mode != GdnKnownWindowProjectionMode::rows2) ||
        !stream || static_cast<hipStream_t>(stream) == hipStreamPerThread || static_cast<hipStream_t>(stream) == hipStreamLegacy)
        throw std::invalid_argument("GDN known-window projection diagnostic mode or stream is invalid");
    const bool bf16 = direction == GdnKnownWindowProjectionDirection::bf16_to_fp32;
    for (unsigned row = 0; row < 2U; ++row) {
        const q8_weight_projection_organization::View x{input[row].address, input[row].bytes};
        const q8_weight_projection_organization::View w{weights.address, weights.bytes};
        const q8_weight_projection_organization::View y{output[row].address, output[row].bytes};
        if (bf16) q8_weight_projection_organization::validate_views(width, outputs, x, w, y);
        else q8_weight_projection_organization::validate_fp32_bf16_views(width, outputs, x, w, y);
    }
    for (unsigned row = 0; row < 2U; ++row) {
        const GdnKnownWindowRange write{output[row].address, output[row].bytes};
        for (const auto read : input) require_gdn_known_window_disjoint(write, {read.address, read.bytes});
        require_gdn_known_window_disjoint(write, {weights.address, weights.bytes});
    }
    require_gdn_known_window_disjoint({output[0].address, output[0].bytes}, {output[1].address, output[1].bytes});
    const auto native_stream = static_cast<hipStream_t>(stream);
    const auto* packed = reinterpret_cast<const void*>(weights.address);
    check_hip(hipPeekAtLastError(), "GDN known-window diagnostic pre-enqueue stale error");
    if (mode == GdnKnownWindowProjectionMode::incumbent_row_loop) {
        for (unsigned row = 0; row < 2U; ++row) {
            if (bf16) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_bf16_to_fp32_kernel,
                    dim3((outputs + 7U) / 8U), dim3(kProjectionThreads), 0, native_stream,
                    reinterpret_cast<const std::uint16_t*>(input[row].address), packed, width, outputs,
                    reinterpret_cast<float*>(output[row].address));
            } else {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_fp32_to_bf16_kernel,
                    dim3((outputs + 7U) / 8U), dim3(kProjectionThreads), 0, native_stream,
                    reinterpret_cast<const float*>(input[row].address), packed, width, outputs,
                    reinterpret_cast<std::uint16_t*>(output[row].address));
            }
            check_hip(hipGetLastError(), "GDN known-window diagnostic incumbent projection");
        }
    } else if (bf16) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_wave8_q8_bf16_to_fp32_rows2_kernel,
            dim3((outputs + 7U) / 8U), dim3(kProjectionThreads), 0, native_stream,
            reinterpret_cast<const std::uint16_t*>(input[0].address), reinterpret_cast<const std::uint16_t*>(input[1].address),
            packed, width, outputs, reinterpret_cast<float*>(output[0].address), reinterpret_cast<float*>(output[1].address));
        check_hip(hipGetLastError(), "GDN known-window diagnostic R2 input projection");
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_wave8_q8_fp32_to_bf16_rows2_kernel,
            dim3((outputs + 7U) / 8U), dim3(kProjectionThreads), 0, native_stream,
            reinterpret_cast<const float*>(input[0].address), reinterpret_cast<const float*>(input[1].address),
            packed, width, outputs, reinterpret_cast<std::uint16_t*>(output[0].address), reinterpret_cast<std::uint16_t*>(output[1].address));
        check_hip(hipGetLastError(), "GDN known-window diagnostic R2 output projection");
    }
}
template <unsigned Rows>
void enqueue_gdn_wide_projection_probe(bool bf16, GdnKnownWindowRowsProbeMode mode, std::span<const GdnKnownWindowProjectionView> input,
    GdnKnownWindowProjectionView weights, std::span<const GdnKnownWindowProjectionView> output,
    std::uint32_t width, std::uint32_t outputs, hipStream_t stream) {
    const auto launch = [&](const auto& site) {
        if constexpr (Rows <= 2U) {
            if (mode == GdnKnownWindowRowsProbeMode::decode_native || mode == GdnKnownWindowRowsProbeMode::decode_planes4) {
                const auto layout = mode == GdnKnownWindowRowsProbeMode::decode_native
                    ? q8_decode::Layout::native : q8_decode::Layout::planes4;
                q8_rows::launch_decode_layout_probe(site, layout, stream);
                return;
            }
        }
        q8_rows::launch(site, mode == GdnKnownWindowRowsProbeMode::rows_a8, stream);
    };
    const auto segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.address), outputs}});
    if (bf16) {
        GdnInputRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = outputs;
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.output[0][r] = reinterpret_cast<float*>(output[r].address);
        }
        launch(site);
    } else {
        GdnOutputRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = outputs;
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.output[r] = reinterpret_cast<std::uint16_t*>(output[r].address);
        }
        launch(site);
    }
    check_hip(hipGetLastError(), "GDN wide-window diagnostic projection launch");
}
void testing::invalidate_gdn_projection_weights() { q8_rows::invalidate_lane_weights(); }
void gdn_known_window_rows_projection_probe(GdnKnownWindowProjectionDirection direction,
    std::span<const GdnKnownWindowProjectionView> input, GdnKnownWindowProjectionView weights,
    std::span<const GdnKnownWindowProjectionView> output, std::uint32_t width, std::uint32_t outputs, void* stream,
    GdnKnownWindowRowsProbeMode mode) {
    const auto rows = static_cast<std::uint32_t>(input.size());
    // The fixture rewrites weights in place between calls (STRIX_Q8_ROWS_LANE_PROBE_CACHE=1 keeps the
    // lane kernel's repacked weights, for timing one unchanged matrix).
    if (!strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_PROBE_CACHE", 0U)) q8_rows::invalidate_lane_weights();
    if (rows < 1U || (rows > 8U && rows != 16U && rows != 32U && rows != 64U) || output.size() != rows ||
        (direction != GdnKnownWindowProjectionDirection::bf16_to_fp32 &&
         direction != GdnKnownWindowProjectionDirection::fp32_to_bf16) ||
        (mode != GdnKnownWindowRowsProbeMode::rows && mode != GdnKnownWindowRowsProbeMode::rows_a8 &&
         mode != GdnKnownWindowRowsProbeMode::row_loop &&
         mode != GdnKnownWindowRowsProbeMode::decode_native && mode != GdnKnownWindowRowsProbeMode::decode_planes4) ||
        (rows > 2U && (mode == GdnKnownWindowRowsProbeMode::decode_native || mode == GdnKnownWindowRowsProbeMode::decode_planes4)) ||
        !stream || static_cast<hipStream_t>(stream) == hipStreamLegacy || static_cast<hipStream_t>(stream) == hipStreamPerThread)
        throw std::invalid_argument("GDN wide-window diagnostic requires 1..8, 16, 32 or 64 rows, a mode and an owned stream");
    const bool bf16 = direction == GdnKnownWindowProjectionDirection::bf16_to_fp32;
    for (unsigned r = 0; r < rows; ++r) {
        const q8_weight_projection_organization::View x{input[r].address, input[r].bytes}, w{weights.address, weights.bytes},
            y{output[r].address, output[r].bytes};
        if (bf16) q8_weight_projection_organization::validate_views(width, outputs, x, w, y);
        else q8_weight_projection_organization::validate_fp32_bf16_views(width, outputs, x, w, y);
        for (unsigned prior = 0; prior < r; ++prior) {
            require_gdn_known_window_disjoint({input[r].address, input[r].bytes}, {input[prior].address, input[prior].bytes});
            require_gdn_known_window_disjoint({output[r].address, output[r].bytes}, {output[prior].address, output[prior].bytes});
        }
        const GdnKnownWindowRange write{output[r].address, output[r].bytes};
        for (const auto read : input) require_gdn_known_window_disjoint(write, {read.address, read.bytes});
        require_gdn_known_window_disjoint(write, {weights.address, weights.bytes});
    }
    if (mode == GdnKnownWindowRowsProbeMode::rows_a8 && !q8_rows::dense_a8_width(width))
        throw std::invalid_argument("GDN wide-window dense A8 width is not admitted");
    const auto native_stream = static_cast<hipStream_t>(stream);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(native_stream, &capture), "query GDN wide diagnostic capture");
    if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("GDN wide-window diagnostic cannot be captured");
    check_hip(hipPeekAtLastError(), "GDN wide-window diagnostic pre-enqueue stale error");
    const auto* packed = reinterpret_cast<const void*>(weights.address);
    if (mode == GdnKnownWindowRowsProbeMode::row_loop) {
        for (unsigned r = 0; r < rows; ++r) {
            if (bf16) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_bf16_to_fp32_kernel, dim3((outputs + 7U) / 8U),
                dim3(kProjectionThreads), 0, native_stream, reinterpret_cast<const std::uint16_t*>(input[r].address),
                packed, width, outputs, reinterpret_cast<float*>(output[r].address));
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_fp32_to_bf16_kernel, dim3((outputs + 7U) / 8U),
                dim3(kProjectionThreads), 0, native_stream, reinterpret_cast<const float*>(input[r].address),
                packed, width, outputs, reinterpret_cast<std::uint16_t*>(output[r].address));
            check_hip(hipGetLastError(), "GDN wide-window diagnostic row-loop projection");
        }
        return;
    }
    switch (rows) {
    case 1: enqueue_gdn_wide_projection_probe<1U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 2: enqueue_gdn_wide_projection_probe<2U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 3: enqueue_gdn_wide_projection_probe<3U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 4: enqueue_gdn_wide_projection_probe<4U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 5: enqueue_gdn_wide_projection_probe<5U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 6: enqueue_gdn_wide_projection_probe<6U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 7: enqueue_gdn_wide_projection_probe<7U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 16: enqueue_gdn_wide_projection_probe<16U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 32: enqueue_gdn_wide_projection_probe<32U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    case 64: enqueue_gdn_wide_projection_probe<64U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    default: enqueue_gdn_wide_projection_probe<8U>(bf16, mode, input, weights, output, width, outputs, native_stream); break;
    }
}
template <unsigned Rows>
void enqueue_gdn_gsq_rows_probe(bool bf16, std::span<const std::uint32_t> types,
    std::span<const GdnKnownWindowProjectionView> weights, std::span<const std::uint32_t> counts,
    std::span<const GdnKnownWindowProjectionView> input, std::span<const GdnKnownWindowProjectionView> output,
    std::uint32_t width, hipStream_t stream) {
    q8_rows::Segments segments{};
    for (unsigned m = 0; m < types.size(); ++m) {
        segments.weights[m] = reinterpret_cast<const unsigned char*>(weights[m].address);
        segments.types[m] = q8_rows::segment_type(types[m]);
        segments.first[m + 1U] = segments.first[m] + counts[m];
    }
    segments.count = static_cast<unsigned>(types.size());
    if (bf16) {
        GdnInputRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = segments.first[segments.count];
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            for (unsigned m = 0; m < segments.count; ++m) site.output[m][r] = reinterpret_cast<float*>(output[m * Rows + r].address);
        }
        q8_rows::launch(site, true, stream);
    } else {
        GdnOutputRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = segments.first[1];
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.output[r] = reinterpret_cast<std::uint16_t*>(output[r].address);
        }
        q8_rows::launch(site, true, stream);
    }
    check_hip(hipGetLastError(), "GDN GSQ typed rows diagnostic launch");
}
void gdn_gsq_rows_projection_probe(GdnKnownWindowProjectionDirection direction, std::span<const std::uint32_t> types,
    std::span<const GdnKnownWindowProjectionView> weights, std::span<const std::uint32_t> counts,
    std::span<const GdnKnownWindowProjectionView> input, std::span<const GdnKnownWindowProjectionView> output,
    std::uint32_t width, void* stream) {
    const auto rows = static_cast<std::uint32_t>(input.size());
    const bool bf16 = direction == GdnKnownWindowProjectionDirection::bf16_to_fp32;
    if (rows < 1U || rows > 8U || types.empty() || types.size() > (bf16 ? 4U : 1U) || weights.size() != types.size() ||
        counts.size() != types.size() || output.size() != types.size() * rows || !q8_rows::dense_a8_width(width) ||
        !stream || static_cast<hipStream_t>(stream) == hipStreamLegacy || static_cast<hipStream_t>(stream) == hipStreamPerThread)
        throw std::invalid_argument("GDN GSQ typed rows diagnostic requires 1..8 rows, 1..4 input (1 output) segments and an owned stream");
    for (unsigned m = 0; m < types.size(); ++m)
        if (!gsq_a8::dense_type(types[m]) || weights[m].bytes < gsq_a8::dense_row_bytes(types[m], width) * counts[m])
            throw std::invalid_argument("GDN GSQ typed rows diagnostic segment type or weight extent");
    for (unsigned m = 0; m < types.size(); ++m)
        if (width % gsq_a8::dense_block_elements(types[m]))
            throw std::invalid_argument("GDN GSQ typed rows diagnostic: width is not whole blocks of a segment type");
    const auto native_stream = static_cast<hipStream_t>(stream);
    check_hip(hipPeekAtLastError(), "GDN GSQ typed rows diagnostic pre-enqueue stale error");
    switch (rows) {
    case 1: enqueue_gdn_gsq_rows_probe<1U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    case 2: enqueue_gdn_gsq_rows_probe<2U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    case 3: enqueue_gdn_gsq_rows_probe<3U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    case 4: enqueue_gdn_gsq_rows_probe<4U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    case 5: enqueue_gdn_gsq_rows_probe<5U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    case 6: enqueue_gdn_gsq_rows_probe<6U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    case 7: enqueue_gdn_gsq_rows_probe<7U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    default: enqueue_gdn_gsq_rows_probe<8U>(bf16, types, weights, counts, input, output, width, native_stream); break;
    }
}
#endif

void register_hip_gdn_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipGdnLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification) {
    validate_config(config);
    if (request.gdn_recurrent_layout != config.recurrent_layout)
        throw std::invalid_argument("GDN recurrent LDS request/config mismatch");
    if (request.gdn_recurrent_storage != config.recurrent_storage)
        throw std::invalid_argument("GDN recurrent storage request/config mismatch");
    if (config.recurrent_storage != GdnRecurrentStorage::key_value &&
        (request.device_graph_inputs || request.require_graph_safe))
        throw std::invalid_argument("GDN recurrent storage registers eager variants only");
    if (config.recurrent_layout != HipGdnRecurrentLayout::baseline &&
        (request.device_graph_inputs || request.require_graph_safe))
        throw std::invalid_argument("GDN recurrent LDS layouts register eager variants only");
    if (request.wave8_q8_gdn_input != config.wave8_q8_input_projections)
        throw std::invalid_argument("GDN wave8 request/config mismatch");
    if (request.wave8_q8_gdn_output != config.wave8_q8_output_projection)
        throw std::invalid_argument("GDN wave8 output request/config mismatch");
    if ((config.wave8_q8_input_projections || config.wave8_q8_output_projection) && (request.device_graph_inputs || request.require_graph_safe))
        throw std::invalid_argument("wave8 GDN input registers eager variants only");
    if (const auto error =
            model.validate();
        !error.empty()) {
        throw std::invalid_argument(
            error);
    }
    if (config.model.hidden_size !=
            model.hidden_size ||
        config.model.gdn_key_heads !=
            model.gdn_key_heads ||
        config.model.gdn_key_head_dim !=
            model.gdn_key_head_dim ||
        config.model.gdn_value_heads !=
            model.gdn_value_heads ||
        config.model.gdn_value_head_dim !=
            model.gdn_value_head_dim ||
        config.model.gdn_conv_kernel !=
            model.gdn_conv_kernel ||
        config.model.rms_norm_epsilon !=
            model.rms_norm_epsilon ||
        config.model.gdn_qk_l2_epsilon !=
            model.gdn_qk_l2_epsilon ||
        config.model.gdn_output_gate_sigmoid !=
            model.gdn_output_gate_sigmoid ||
        config.model.gdn_qk_l2norm !=
            model.gdn_qk_l2norm ||
        config.model.gdn_conv_silu !=
            model.gdn_conv_silu) {
        throw std::invalid_argument(
            "HIP GDN config does not match model contract");
    }
    if (request.logical_rows != 1 ||
        request.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP GDN v1 registers only C1 one-row variants");
    }
    if (request.device_graph_inputs && (!request.require_graph_safe || !config.enable_device_graph_inputs)) {
        throw std::invalid_argument("GDN device graph variant requires explicit graph input and graph-safe mode");
    }
    if (qualification ==
            kernels::QualificationStatus::
                target_qualified ||
        qualification ==
            kernels::QualificationStatus::
                production ||
        qualification ==
            kernels::QualificationStatus::
                rejected) {
        throw std::invalid_argument(
            "unmeasured HIP GDN may only be experimental or oracle-matched");
    }

    kernels::KernelVariant variant;
    variant.id =
        kernel_id(
            request,
            config);
    variant.family =
        kernels::OperatorFamily::
            recurrent;
    variant.phase =
        kernels::ExecutionPhase::
            decode;
    variant.shape =
        execution_shape_for(
            model,
            SerialOp::gated_delta_net,
            request);
    variant.wave =
        kernels::WaveSize::wave32;
    variant.resources.workgroup_threads =
        kProjectionThreads;
    variant.resources.lds_bytes =
        // Conservative 256-byte-aligned bound for both FP32 arrays and the
        // graph rejection broadcast, including possible compiler padding.
        ((kRecurrentThreads *
          (config.recurrent_layout == HipGdnRecurrentLayout::stride33 ? 33U : kValueTile) * sizeof(float) +
          kValueTile * sizeof(float) + sizeof(std::uint32_t) + 255U) / 256U) * 256U;
    variant.resources.scratch_bytes =
        build_serial_execution_buffer_plan(
            model,
            ExecutionBufferRequest{
                1,
                2,
                4,
                4,
                4,
                4,
            }).gdn_workspace_bytes;
    variant.numerics.input_precision =
        "bf16";
    variant.numerics.accumulator_precision =
        "fp32";
    variant.numerics.output_precision =
        "bf16";
    variant.numerics.row_invariant = true;
    variant.numerics.deterministic = true;
    variant.qualification =
        qualification;
    variant.graph_safe = request.device_graph_inputs && config.enable_device_graph_inputs;
    variant.input_layout =
        "row-major";
    variant.output_layout =
        "row-major";
    variant.compiler_identity = config.prefetch_q8_input_projections ? "hip-gfx1151-gdn-v4-prefetch8-virtual256-q8-input"
        : config.virtual_q8_input_projections ? "hip-gfx1151-gdn-v3-virtual256-q8-input" : "hip-gfx1151-gdn-v2";
    if(config.virtual_q8_output_projection) variant.compiler_identity += "-virtual256-q8-output";
    if(config.wave8_q8_input_projections) variant.compiler_identity += ":wave8-input-v1";
    if(config.wave8_q8_output_projection) variant.compiler_identity += ":wave8-q8-output-v1";
    if(config.dense_a8_projections) {
        variant.numerics.accumulator_precision += ";" + std::string(q8_weight_projection_organization::dense_a8_numerical_identity);
        variant.compiler_identity += ":dense-a8-q80-v1";
    }
    if(config.recurrent_layout != HipGdnRecurrentLayout::baseline)
        variant.compiler_identity += ":gdn-recurrent" + std::string(gdn_recurrent_layout_marker(config.recurrent_layout));
    if(config.recurrent_storage != GdnRecurrentStorage::key_value)
        variant.compiler_identity += ":gdn-storage" + std::string(gdn_recurrent_storage_marker(config.recurrent_storage));
    if(config.model.recurrent_state != RecurrentStateType::f32)
        variant.compiler_identity += std::string(":gdn-state-") + recurrent_state_type_name(config.model.recurrent_state);
    variant.measured_seconds = 0.0;

    registry.add(
        std::move(variant));
}

namespace {
// The owner is immutable; these are full descriptor values, never hash keys.
struct GdnIslandView {
    std::uintptr_t address = 0;
    std::uint64_t bytes = 0, generation = 0;
    bool operator==(const GdnIslandView&) const = default;
};
struct GdnIslandTensor {
    const RuntimeTensorBinding* binding = nullptr;
    std::size_t slot = 0;
    std::uintptr_t address = 0;
    std::uint64_t bytes = 0, generation = 0;
    RuntimeTensorStorage storage = RuntimeTensorStorage::resident;
    std::uint32_t ggml_type = 0;
    std::uint32_t tensor_index = 0, owner_node = 0;
    bool operator==(const GdnIslandTensor&) const = default;
};
struct GdnIslandDescriptor {
    std::uint32_t step = 0, layer = 0;
    std::array<GdnIslandView, 3> buffers;
    std::array<std::uintptr_t, 5> workspace;
    std::array<GdnIslandTensor, 9> tensors;
    std::array<GdnIslandView, 2> state;
    std::array<SessionStateStorage, 2> state_storage;
    std::array<std::uint32_t, 7> dimensions;
    ProjectionMode projection_mode = ProjectionMode::legacy256;
    bool graph_capture = false;
    bool operator==(const GdnIslandDescriptor&) const = default;
};
std::array<TensorPair, 9> island_tensors(const GdnTensors& tensors) {
    return {tensors.qkv, tensors.z, tensors.beta, tensors.alpha, tensors.conv,
        tensors.dt, tensors.a, tensors.norm, tensors.out};
}
GdnIslandDescriptor island_descriptor(const ExecutionDispatchContext& context, const PreparedGdnLaunch& p,
    const ModelRuntimeBinding& actual, const GdnIslandDescriptor* expected = nullptr) {
    GdnIslandDescriptor d;
    d.step = context.step_id; d.layer = context.layer.value();
    d.buffers = {{{p.input.address, p.input.bytes, p.input.allocation_generation},
        {p.output.address, p.output.bytes, p.output.allocation_generation},
        {p.temporary.address, p.temporary.bytes, p.temporary.allocation_generation}}};
    d.workspace = {reinterpret_cast<std::uintptr_t>(p.workspace.qkv), reinterpret_cast<std::uintptr_t>(p.workspace.z),
        reinterpret_cast<std::uintptr_t>(p.workspace.beta), reinterpret_cast<std::uintptr_t>(p.workspace.gate),
        reinterpret_cast<std::uintptr_t>(p.workspace.core)};
    const auto tensors = island_tensors(p.tensors);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        std::size_t slot = 0;
        if (expected) {
            slot = expected->tensors[i].slot;
            // Check the current slot address without dereferencing the recorded
            // pointer: vector replacement invalidates admission, not lifetime.
            if (slot >= actual.tensors.size() || &actual.tensors[slot] != expected->tensors[i].binding)
                throw std::invalid_argument("GDN island canonical weight owner slot changed");
        } else {
            // Setup only: the unprepared context must resolve the real owner.
            const auto found = std::find_if(actual.tensors.begin(), actual.tensors.end(),
                [&](const RuntimeTensorBinding& tensor) { return &tensor == t.runtime; });
            if (found == actual.tensors.end())
                throw std::invalid_argument("GDN island setup tensor lacks an actual owner slot");
            slot = static_cast<std::size_t>(found - actual.tensors.begin());
        }
        const auto& canonical = actual.tensors[slot];
        const auto& resolved = *t.runtime;
        // PreparedTensorViews owns a deep metadata copy. Normalize that pointer
        // only after every resolved runtime field matches the retained owner.
        if (resolved.tensor_index != canonical.tensor_index || resolved.storage != canonical.storage ||
            resolved.address != canonical.address || resolved.bytes != canonical.bytes ||
            resolved.allocation_generation != canonical.allocation_generation || resolved.owner_node != canonical.owner_node)
            throw std::invalid_argument("GDN island resolved weight differs from its actual canonical owner slot");
        d.tensors[i] = {&canonical, slot, resolved.address, resolved.bytes,
            resolved.allocation_generation, resolved.storage, t.manifest->ggml_type,
            resolved.tensor_index, resolved.owner_node};
    }
    d.state = {{{p.matrix_state.address, p.matrix_state.bytes, p.matrix_state.allocation_generation},
        {p.conv_state.address, p.conv_state.bytes, p.conv_state.allocation_generation}}};
    d.state_storage = {p.matrix_state.storage, p.conv_state.storage};
    d.dimensions = {p.hidden, p.key_heads, p.value_heads, p.head_dim, p.value_width, p.conv_width, p.kernel};
    d.projection_mode = p.projection_mode; d.graph_capture = p.graph_capture;
    return d;
}

bool same_island_config(const HipGdnLauncherConfig& a, const HipGdnLauncherConfig& b) noexcept {
    return a.model.vocab_size == b.model.vocab_size &&
        a.model.hidden_size == b.model.hidden_size &&
        a.model.max_position_embeddings == b.model.max_position_embeddings &&
        a.model.hidden_layers == b.model.hidden_layers &&
        a.model.full_attention_interval == b.model.full_attention_interval &&
        a.model.ple_layer_1based == b.model.ple_layer_1based &&
        a.model.ple_embed_dim == b.model.ple_embed_dim &&
        a.model.ple_conv_kernel_size == b.model.ple_conv_kernel_size &&
        a.model.ngram_size == b.model.ngram_size &&
        a.model.heads_per_ngram == b.model.heads_per_ngram &&
        a.model.ngram_vocab_size_base == b.model.ngram_vocab_size_base &&
        a.model.ngram_vocab_divisor == b.model.ngram_vocab_divisor &&
        a.model.ngram_hash_seed == b.model.ngram_hash_seed &&
        a.model.ple_eos_token_id == b.model.ple_eos_token_id &&
        a.model.hc_count == b.model.hc_count &&
        a.model.hc_lowrank == b.model.hc_lowrank &&
        a.model.full_attention_layers == b.model.full_attention_layers &&
        a.model.gdn_layers == b.model.gdn_layers &&
        a.model.attention_heads == b.model.attention_heads &&
        a.model.kv_heads == b.model.kv_heads &&
        a.model.attention_kv_storage == b.model.attention_kv_storage &&
        a.model.head_dim == b.model.head_dim &&
        a.model.mtp_full_attention_layers == b.model.mtp_full_attention_layers &&
        a.model.mtp_use_dedicated_embeddings == b.model.mtp_use_dedicated_embeddings &&
        a.model.mtp_hidden_state_source_layer_explicit == b.model.mtp_hidden_state_source_layer_explicit &&
        a.model.gdn_key_heads == b.model.gdn_key_heads &&
        a.model.gdn_key_head_dim == b.model.gdn_key_head_dim &&
        a.model.gdn_value_heads == b.model.gdn_value_heads &&
        a.model.gdn_value_head_dim == b.model.gdn_value_head_dim &&
        a.model.gdn_conv_kernel == b.model.gdn_conv_kernel &&
        a.model.indexer_n_heads == b.model.indexer_n_heads &&
        a.model.indexer_kv_heads == b.model.indexer_kv_heads &&
        a.model.indexer_head_dim == b.model.indexer_head_dim &&
        a.model.indexer_budget == b.model.indexer_budget &&
        same_rotary_model(a.model, b.model) &&
        a.model.indexer_compress_ratio == b.model.indexer_compress_ratio &&
        std::bit_cast<std::uint32_t>(a.model.partial_rotary_factor) == std::bit_cast<std::uint32_t>(b.model.partial_rotary_factor) &&
        std::bit_cast<std::uint32_t>(a.model.rope_theta) == std::bit_cast<std::uint32_t>(b.model.rope_theta) &&
        a.model.moe_intermediate_size == b.model.moe_intermediate_size &&
        a.model.shared_expert_intermediate_size == b.model.shared_expert_intermediate_size &&
        a.model.num_experts == b.model.num_experts &&
        a.model.num_experts_per_token == b.model.num_experts_per_token &&
        std::bit_cast<std::uint32_t>(a.model.rms_norm_epsilon) == std::bit_cast<std::uint32_t>(b.model.rms_norm_epsilon) &&
        a.model.norm_topk_probability == b.model.norm_topk_probability &&
        a.model.gdn_output_gate_sigmoid == b.model.gdn_output_gate_sigmoid &&
        a.model.gdn_qk_l2norm == b.model.gdn_qk_l2norm &&
        std::bit_cast<std::uint32_t>(a.model.gdn_qk_l2_epsilon) == std::bit_cast<std::uint32_t>(b.model.gdn_qk_l2_epsilon) &&
        a.model.gdn_conv_silu == b.model.gdn_conv_silu &&
        a.model.bytes_bf16 == b.model.bytes_bf16 &&
        a.model.bytes_fp32 == b.model.bytes_fp32 &&
        a.activation == b.activation &&
        a.enable_device_graph_inputs == b.enable_device_graph_inputs &&
        a.virtual_q8_input_projections == b.virtual_q8_input_projections &&
        a.prefetch_q8_input_projections == b.prefetch_q8_input_projections &&
        a.wave8_q8_input_projections == b.wave8_q8_input_projections &&
        a.virtual_q8_output_projection == b.virtual_q8_output_projection &&
        a.wave8_q8_output_projection == b.wave8_q8_output_projection &&
        a.recurrent_layout == b.recurrent_layout && a.recurrent_storage == b.recurrent_storage &&
        a.model.recurrent_state == b.model.recurrent_state;
}

std::uint64_t island_organization_identity(const HipGdnLauncherConfig& config) noexcept {
    auto identity = implementation_identity(config);
    hash_u64(identity, 0x47444e49534c3031ULL); // GDNISL01: organization only.
    return identity;
}
bool same_island_memory(const ExecutionMemoryBinding& a, const ExecutionMemoryBinding& b) noexcept {
    return a.execution_identity == b.execution_identity && a.arena_base == b.arena_base &&
        a.arena_bytes == b.arena_bytes && a.allocation_generation == b.allocation_generation;
}
void require_island_d1_scope(const HipLaunchContext& scope, std::uint64_t identity) {
    const auto& record = scope.deferred_moe_status;
    if (scope.graph_capture || !scope.stream || scope.stream == hipStreamLegacy || scope.stream == hipStreamPerThread ||
        record.execution_identity != identity || !record.allocation_generation || !record.arena_base ||
        record.arena_base % alignof(std::uint32_t) || record.arena_bytes != 8 ||
        record.arena_base > std::numeric_limits<std::uintptr_t>::max() - 8U)
        throw std::invalid_argument("GDN islands require an owned eager D1 stream and bounded eight-byte record");
}
const void* wave8_island_input_symbol(std::uint32_t ggml_type) {
    switch (weight_kind(ggml_type)) {
    case WeightKind::f32: return reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::f32>>);
    case WeightKind::f16: return reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::f16>>);
    case WeightKind::bf16: return reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::bf16>>);
    case WeightKind::q8_0: return reinterpret_cast<const void*>(project_prefetch8_wave8_q8_bf16_to_fp32_kernel);
    case WeightKind::iq4_nl: return reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::iq4_nl>>);
    case WeightKind::iq4_xs: return reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::iq4_xs>>);
#define STRIX_GGML_KIND_CASE(KIND, type) case WeightKind::KIND: return reinterpret_cast<const void*>(core::gemv_tree::rows_kernel<ProjectBf16ToFp32<WeightKind::KIND>>);
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
    throw std::invalid_argument("GDN island input projection type is unsupported");
}
unsigned gdn_island_node_count(const HipGdnLauncherConfig& config) {
    if (!qpf2k::decode_fuse_enabled()) return 10U;
    return config.model.gdn_key_head_dim == kRecurrentThreads ? 8U : 9U;
}
// STRIX_GDN_ISLAND_IU4=0: islands capture only the reference organization (IU4 copies are not read inside islands).
bool gdn_island_iu4_enabled() {
    static const bool enabled = env_flag_default_on("STRIX_GDN_ISLAND_IU4");
    return enabled;
}
void validate_island_graph(hipGraph_t graph, const GdnKernelLedger& ledger,
    const PreparedGdnLaunch& prepared, const HipGdnLauncherConfig& config, bool iu4_variant) {
    const unsigned expected_nodes = gdn_island_node_count(config);
    if (ledger.size() != expected_nodes) throw std::runtime_error("GDN island emitter node count differs from resolved organization");
    std::size_t count = 0;
    check_hip(hipGraphGetNodes(graph, nullptr, &count), "GDN island node count");
    if (count != ledger.size()) throw std::runtime_error("GDN island capture differs from resolved node count");
    std::vector<hipGraphNode_t> nodes(count);
    check_hip(hipGraphGetNodes(graph, nodes.data(), &count), "GDN island node inventory");
    if (count != ledger.size()) throw std::runtime_error("GDN island node inventory changed");
    std::vector<bool> used(count, false);
    hipGraphNode_t previous = nullptr;
    std::size_t ordinal = 0;
    // Derive symbols from admitted types/config independently of the emitter's
    // ledger: numerical equality alone cannot distinguish projection geometries.
    std::array<const void*, 5> projection_symbols{};
    if (config.wave8_q8_input_projections && config.wave8_q8_output_projection) {
        projection_symbols = {wave8_island_input_symbol(prepared.tensors.qkv.manifest->ggml_type),
            wave8_island_input_symbol(prepared.tensors.z.manifest->ggml_type),
            wave8_island_input_symbol(prepared.tensors.beta.manifest->ggml_type),
            wave8_island_input_symbol(prepared.tensors.alpha.manifest->ggml_type),
            reinterpret_cast<const void*>(project_prefetch8_wave8_q8_fp32_to_bf16_kernel)};
    }
    // Which projections the IU4 organization reads from a single-row INT4 copy, derived from the registry and the
    // prepared geometry (qkv, z, beta, alpha, out), independently of the emitter's ledger. The reference has none.
    std::array<bool, 5> iu4_projection{};
    if (iu4_variant && config.wave8_q8_input_projections && config.wave8_q8_output_projection) {
        const auto& t = prepared.tensors;
        const auto copy = [](const TensorPair& tensor, std::uint32_t width, std::uint32_t outputs) {
            return q6p::iu4_single_row_copy(reinterpret_cast<const void*>(tensor.runtime->address), width, outputs);
        };
        iu4_projection = {copy(t.qkv, prepared.hidden, prepared.conv_width), copy(t.z, prepared.hidden, prepared.value_width),
            copy(t.beta, prepared.hidden, prepared.value_heads), copy(t.alpha, prepared.hidden, prepared.value_heads),
            copy(t.out, prepared.value_width, prepared.hidden)};
    }
    if (!gdn_island_recurrent_layout_admitted(config.recurrent_layout) ||
        config.recurrent_storage != GdnRecurrentStorage::key_value)
        throw std::runtime_error("GDN island recurrent configuration is not admitted");
    const void* step_symbol = nullptr;
    with_state_type(config.model.recurrent_state, [&]([[maybe_unused]] auto state_type) {
        step_symbol = gdn_step_symbol<decltype(state_type)::value>(prepared.head_dim);
    });
    const auto recurrent_symbol = config.recurrent_layout == HipGdnRecurrentLayout::baseline
        ? step_symbol
        : reinterpret_cast<const void*>(recurrent_storage_kernel<gdn_recurrent_layout_diagnostic::Layout::transposed>);
    for (const auto& expected : ledger) {
        std::size_t selected = count;
        for (std::size_t i = 0; i < count; ++i) {
            if (used[i]) continue;
            std::size_t dependencies = 0;
            check_hip(hipGraphNodeGetDependencies(nodes[i], nullptr, &dependencies), "GDN island dependencies");
            if (dependencies != (previous ? 1U : 0U)) continue;
            if (previous) {
                hipGraphNode_t dependency = nullptr;
                check_hip(hipGraphNodeGetDependencies(nodes[i], &dependency, &dependencies), "GDN island dependency edge");
                if (dependencies != 1 || dependency != previous) continue;
            }
            if (selected != count) throw std::runtime_error("GDN island graph is not one linear chain");
            selected = i;
        }
        if (selected == count) throw std::runtime_error("GDN island graph has a missing linear dependency");
        hipGraphNodeType type{};
        check_hip(hipGraphNodeGetType(nodes[selected], &type), "GDN island node type");
        if (type != hipGraphNodeTypeKernel) throw std::runtime_error("GDN island captured a non-kernel node");
        hipKernelNodeParams parameters{};
        check_hip(hipGraphKernelNodeGetParams(nodes[selected], &parameters), "GDN island kernel parameters");
        if (parameters.func != expected.function || parameters.gridDim.x != expected.grid.x ||
            parameters.gridDim.y != expected.grid.y || parameters.gridDim.z != expected.grid.z ||
            parameters.blockDim.x != expected.block.x || parameters.blockDim.y != expected.block.y ||
            parameters.blockDim.z != expected.block.z || parameters.sharedMemBytes != expected.shared_bytes)
            throw std::runtime_error("GDN island kernel node differs from the emitter ledger");
        const unsigned projection = ordinal < 4U ? static_cast<unsigned>(ordinal) : ordinal == expected_nodes - 1U ? 4U : 5U;
        const bool iu4_node = projection < 5U && iu4_projection[projection];
        if (expected.iu4 != iu4_node)
            throw std::runtime_error("GDN island INT4 node differs from the admitted single-row IU4 copies");
        if (config.wave8_q8_input_projections && config.wave8_q8_output_projection && projection < 5U &&
            (iu4_node ? parameters.func == projection_symbols[projection] : parameters.func != projection_symbols[projection]))
            throw std::runtime_error("GDN island captured projection symbol differs from its admitted wave8 organization");
        if (ordinal == 4U && expected_nodes != 10U && parameters.func !=
            (expected_nodes == 8U ? reinterpret_cast<const void*>(decode_prepare_kernel) :
                reinterpret_cast<const void*>(decode_conv_gate_kernel)))
            throw std::runtime_error("GDN island preparation symbol differs from resolved fusion");
        if (ordinal == expected_nodes - 3U && parameters.func != recurrent_symbol)
            throw std::runtime_error("GDN island recurrent symbol differs from its admitted layout");
        used[selected] = true; previous = nodes[selected];
        ++ordinal;
    }
}
} // namespace

struct HipGdnIslands::Impl {
    struct Island {
        GdnIslandDescriptor descriptor;
        hipGraph_t graph = nullptr;
        hipGraphExec_t executable = nullptr;
        // IU4 organization (decode_iu4 single-row copies on this layer): replayed while INT4 dispatch is live and every
        // captured copy is still the registered one. The leases keep the copies alive for every replay.
        hipGraph_t iu4_graph = nullptr;
        hipGraphExec_t iu4_executable = nullptr;
        std::vector<std::pair<const void*, std::shared_ptr<const q6p::iu4::Tensor>>> iu4_copies;
        std::uint32_t iu4_nodes = 0;
        [[nodiscard]] bool iu4_live() const noexcept {
            if (!iu4_executable || !q6p::iu4::count() || q6p::iu4::suspended() || q6p::iu4::tap_active()) return false;
            for (const auto& [original, copy] : iu4_copies)
                if (!q6p::iu4::rows_copy_current(original, copy->base)) return false;  // tiled or rotated tiled_h256
            return true;
        }
    };
    // Retain actual owners until every graph is destroyed after quiescence.
    std::shared_ptr<const void> resources_owner;
    std::shared_ptr<const HipModelResidency> weights;
    std::shared_ptr<const HipSetupQuiescenceGuard> guard;
    const CompiledSerialExecution compiled;
    const HipGdnLauncherConfig config;
    const ExecutionRuntimeResources* resources;
    const ExecutionRuntimeResources resource_bindings;
    const HipLaunchContext scope;
    const HipGdnIslandBudget budget;
    std::vector<std::unique_ptr<Island>> steps;
    HipGdnIslandReceipt observed;
    hipStream_t setup_stream = nullptr;
    bool capturing = false, failed = false;
    hipGraph_t abandoned_graph = nullptr;
    ModelContentIdentity model_content;
    std::uint64_t manifest_identity = 0;
    std::uint64_t weight_generation = 0;

    Impl(const CompiledSerialExecution& c, const HipGdnLauncherConfig& cfg,
        const ExecutionRuntimeResources& r, const HipLaunchContext& s,
        std::shared_ptr<const HipModelResidency> w, std::shared_ptr<const void> owner,
        std::shared_ptr<const HipSetupQuiescenceGuard> g, HipGdnIslandBudget b)
        : resources_owner(std::move(owner)), weights(std::move(w)), guard(std::move(g)),
          compiled(c), config(cfg), resources(&r), resource_bindings(r), scope(s), budget(b) {}

    void finish_capture() noexcept {
        if (!capturing) return;
        hipGraph_t graph = nullptr;
        const auto error = hipStreamEndCapture(setup_stream, &graph);
        if (error == hipSuccess || error == hipErrorStreamCaptureInvalidated) capturing = false;
        if (graph && hipGraphDestroy(graph) != hipSuccess) abandoned_graph = graph;
    }
    bool destroy() noexcept {
        if (capturing) return false;
        bool okay = true;
        for (auto& island : steps) if (island) {
            if (island->iu4_executable) {
                if (hipGraphExecDestroy(island->iu4_executable) == hipSuccess) island->iu4_executable = nullptr;
                else okay = false;
            }
            if (island->iu4_graph) {
                if (hipGraphDestroy(island->iu4_graph) == hipSuccess) island->iu4_graph = nullptr;
                else okay = false;
            }
            if (island->executable) {
                if (hipGraphExecDestroy(island->executable) == hipSuccess) island->executable = nullptr;
                else okay = false;
            }
            if (island->graph) {
                if (hipGraphDestroy(island->graph) == hipSuccess) island->graph = nullptr;
                else okay = false;
            }
        }
        if (abandoned_graph) {
            if (hipGraphDestroy(abandoned_graph) == hipSuccess) abandoned_graph = nullptr;
            else okay = false;
        }
        if (setup_stream) {
            if (hipStreamDestroy(setup_stream) == hipSuccess) setup_stream = nullptr;
            else okay = false;
        }
        return okay;
    }
    void device_range(GdnIslandView range) const {
        if (!range.address || !range.bytes || !range.generation ||
            range.bytes > std::numeric_limits<std::uintptr_t>::max() - range.address)
            throw std::invalid_argument("GDN island has an invalid native resource range");
        hipPointerAttribute_t attributes{};
        check_hip(hipPointerGetAttributes(&attributes, reinterpret_cast<const void*>(range.address)), "GDN island device identity");
        if (attributes.type != hipMemoryTypeDevice || attributes.isManaged || attributes.device != guard->device_index())
            throw std::invalid_argument("GDN island scratch/state requires original-device allocations");
        hipDeviceptr_t allocation{}; std::size_t bytes = 0;
        check_hip(hipMemGetAddressRange(&allocation, &bytes, reinterpret_cast<hipDeviceptr_t>(range.address)),
            "GDN island native extent");
        const auto base = reinterpret_cast<std::uintptr_t>(allocation);
        if (range.address < base || range.address - base > bytes || range.bytes > bytes - (range.address - base))
            throw std::invalid_argument("GDN island resource exceeds its native allocation");
    }
    void build() {
        if (current_hip_launch_context()) throw std::invalid_argument("GDN island setup requires no active launch scope");
        validate_config(config);
        if (!gdn_island_recurrent_layout_admitted(config.recurrent_layout))
            throw std::invalid_argument("GDN islands require baseline or transposed recurrent LDS layout");
        if (config.recurrent_storage != GdnRecurrentStorage::key_value)
            throw std::invalid_argument("GDN islands require key-value recurrent storage");
        const bool legacy = !config.virtual_q8_input_projections && !config.prefetch_q8_input_projections &&
            !config.virtual_q8_output_projection;
        const bool profile = config.virtual_q8_input_projections && config.prefetch_q8_input_projections &&
            config.virtual_q8_output_projection;
        if (config.enable_device_graph_inputs ||
            config.wave8_q8_input_projections != config.wave8_q8_output_projection ||
            (config.wave8_q8_input_projections && !profile) ||
            (!legacy && !profile) ||
            compiled.device_graph_inputs || compiled.logical_rows != 1 || compiled.request_concurrency != 1 ||
            !compiled.execution_identity || !compiled.kernel_plan_identity ||
            compiled.execution.steps.size() != compiled.io.steps.size() ||
            compiled.execution.steps.size() != compiled.bindings.bindings.size())
            throw std::invalid_argument("GDN islands require a complete eager R1/C1 legacy, prefetch8 or both-wave8 source");
        if (!resources_owner || !weights || !guard || &weights->binding() != resources->model_weights || !weights->generation())
            throw std::invalid_argument("GDN islands require the actual retained D1 and weight owners");
        require_island_d1_scope(scope, compiled.execution_identity);
        validate_execution_runtime_resources(compiled.execution_identity, compiled.arena, *resources, 0);
        model_content = weights->binding().model_content_identity;
        manifest_identity = weights->binding().manifest_layout_identity;
        weight_generation = weights->generation();
        std::uint32_t count = 0;
        std::vector<std::uint32_t> layers;
        ExecutionBindingRequest request;
        for (std::size_t i = 0; i < compiled.execution.steps.size(); ++i) {
            const auto& step = compiled.execution.steps[i];
            const auto& binding = compiled.bindings.bindings[i];
            const auto& io = compiled.io.steps[i];
            if (step.id != i || binding.step_id != step.id || binding.op != step.op || io.step_id != step.id || io.op != step.op)
                throw std::invalid_argument("GDN island source step/binding/IO must be dense and consistent");
            if (step.op != SerialOp::gated_delta_net) continue;
            if (!step.layer || binding.host_or_runtime_step || !binding.kernel_id ||
                *binding.kernel_id != kernel_id(request, config) ||
                std::find(layers.begin(), layers.end(), *step.layer) != layers.end())
                throw std::invalid_argument("GDN island source requires one exact selected kernel per GDN layer");
            layers.push_back(*step.layer);
            if (count == std::numeric_limits<std::uint32_t>::max()) throw std::overflow_error("GDN island count overflow");
            ++count;
        }
        if (!count || count > budget.max_islands || count > budget.max_kernel_nodes / gdn_island_node_count(config))
            throw std::invalid_argument("GDN island count exceeds explicit setup admission");
        steps.resize(compiled.execution.steps.size());
        observed.organization_identity = island_organization_identity(config);
        observed.islands = count; observed.kernel_nodes = count * gdn_island_node_count(config);
        const auto& scratch = *resources->scratch;
        const auto& state = *resources->session_state_memory;
        device_range({scratch.arena_base, scratch.arena_bytes, scratch.allocation_generation});
        device_range({state.device_base, state.device_bytes, state.device_allocation_generation});
        device_range({scope.deferred_moe_status.arena_base, 8, scope.deferred_moe_status.allocation_generation});
        const std::array<GdnIslandView, 3> writable_owners{{
            {scratch.arena_base, scratch.arena_bytes, scratch.allocation_generation},
            {state.device_base, state.device_bytes, state.device_allocation_generation},
            {scope.deferred_moe_status.arena_base, 8, scope.deferred_moe_status.allocation_generation}}};
        const auto overlaps = [](GdnIslandView a, GdnIslandView b) {
            return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
        };
        for (std::size_t i = 0; i < writable_owners.size(); ++i)
            for (std::size_t j = i + 1; j < writable_owners.size(); ++j)
                if (overlaps(writable_owners[i], writable_owners[j]))
                    throw std::invalid_argument("GDN island scratch, state and D1 record owners must be disjoint");
        for (const auto& tensor : weights->binding().tensors) {
            if (!runtime_tensor_gpu_visible(tensor.storage)) continue;
            if (!tensor.address || !tensor.bytes || tensor.bytes > std::numeric_limits<std::uintptr_t>::max() - tensor.address)
                throw std::invalid_argument("GDN island weight extent is invalid");
            for (const auto& owner : writable_owners)
                if (overlaps(owner, {tensor.address, tensor.bytes, tensor.allocation_generation}))
                    throw std::invalid_argument("GDN island writable owner aliases weights");
        }
        check_hip(hipStreamCreateWithFlags(&setup_stream, hipStreamNonBlocking), "GDN island setup stream create");
        std::size_t before = 0, after = 0, total = 0;
        const bool before_observed = hipMemGetInfo(&before, &total) == hipSuccess;
        try {
            for (std::size_t i = 0; i < compiled.execution.steps.size(); ++i) {
                const auto& step = compiled.execution.steps[i];
                if (step.op != SerialOp::gated_delta_net) continue;
                const auto& io = compiled.io.steps[i];
                ExecutionDispatchContext context;
                context.execution_identity = compiled.execution_identity;
                context.step_id = step.id; context.op = step.op; context.layer = step.layer;
                context.logical_rows = 1; context.request_concurrency = 1;
                context.reads = io.reads; context.writes = io.writes; context.temporaries = io.temporaries;
                context.arena = &compiled.arena; context.memory = resources->scratch; context.resources = resources;
                context.session_state_layout = resources->session_state_layout;
                context.session_state_memory = resources->session_state_memory;
                context.reads_state = step.reads_state; context.writes_state = step.writes_state;
                context.kernel_id = *compiled.bindings.bindings[i].kernel_id;
                const auto prepared = [&] {
                    const HipLaunchScope prepare_scope(scope);
                    return prepare_gdn_launch(context, &config);
                }();
                auto island = std::make_unique<Island>();
                island->descriptor = island_descriptor(context, prepared, weights->binding());
                for (const auto& buffer : island->descriptor.buffers) device_range(buffer);
                for (const auto& view : island->descriptor.state) device_range(view);
                for (const auto& tensor : island->descriptor.tensors) {
                    if ((tensor.storage != RuntimeTensorStorage::resident && tensor.storage != RuntimeTensorStorage::repacked_cache &&
                         tensor.storage != RuntimeTensorStorage::registered_file_mapped) ||
                        tensor.generation != weights->generation() || !weights->covers_device_range(tensor.address, tensor.bytes))
                        throw std::invalid_argument("GDN island tensor is outside its actual retained residency");
                }
                steps[i] = std::move(island);
                const auto capture_into = [&](hipGraph_t& graph, GdnKernelLedger& ledger) {
                    if (current_hip_launch_context())
                        throw std::runtime_error("GDN island capture requires no active launch scope before capture");
                    check_hip(hipStreamBeginCapture(setup_stream, hipStreamCaptureModeThreadLocal), "GDN island capture begin");
                    capturing = true;
                    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
                    check_hip(hipStreamIsCapturing(setup_stream, &capture), "GDN island capture state");
                    if (capture != hipStreamCaptureStatusActive || current_hip_launch_context())
                        throw std::runtime_error("GDN island capture requires the explicit setup target without a launch scope");
                    emit_gdn_sequence(prepared, config, {setup_stream, nullptr, nullptr, 0, &ledger});
                    const auto ended = hipStreamEndCapture(setup_stream, &graph);
                    if (ended == hipSuccess || ended == hipErrorStreamCaptureInvalidated) capturing = false;
                    check_hip(ended, "GDN island capture end");
                };
                // Reference organization: the recorded Q8_0 projections (prompt rows under q6p::iu4::SuspendScope, IU4 off).
                GdnKernelLedger ledger; ledger.reserve(10);
                capture_into(steps[i]->graph, ledger);
                validate_island_graph(steps[i]->graph, ledger, prepared, config, false);
                check_hip(hipGraphInstantiate(&steps[i]->executable, steps[i]->graph, nullptr, nullptr, 0), "GDN island instantiate");
                // IU4 organization: the same emitter with the INT4 launch observer bound, so the single-row IU4 copies the
                // eager step reads (q6p::single_row_copy) are captured as named INT4 nodes. Only when a copy applies.
                if (gdn_island_iu4_enabled() && q6p::iu4::count() && !q6p::iu4::suspended() && !q6p::iu4::tap_active()) {
                    q8_rows::Iu4LaunchObserver observer;
                    GdnKernelLedger iu4_ledger; iu4_ledger.reserve(10);
                    hipGraph_t iu4_graph = nullptr;
                    {
                        const q8_rows::Iu4LaunchObserverScope observe(observer);
                        capture_into(iu4_graph, iu4_ledger);
                    }
                    steps[i]->iu4_graph = iu4_graph;
                    if (!observer.launches.empty()) {
                        validate_island_graph(iu4_graph, iu4_ledger, prepared, config, true);
                        check_hip(hipGraphInstantiate(&steps[i]->iu4_executable, iu4_graph, nullptr, nullptr, 0),
                            "GDN IU4 island instantiate");
                        for (auto& launch : observer.launches)
                            for (auto& copy : launch.copies) steps[i]->iu4_copies.push_back(std::move(copy));
                        steps[i]->iu4_nodes = static_cast<std::uint32_t>(observer.launches.size());
                        ++observed.iu4_islands; observed.iu4_kernel_nodes += static_cast<std::uint32_t>(iu4_ledger.size());
                    } else {
                        check_hip(hipGraphDestroy(iu4_graph), "GDN IU4 island discard");
                        steps[i]->iu4_graph = nullptr;
                    }
                }
            }
            if (observed.iu4_islands) hash_u64(observed.organization_identity, 0x47444e4955343031ULL);  // GDNIU401
        } catch (...) { finish_capture(); throw; }
        check_hip(hipStreamDestroy(setup_stream), "GDN island setup stream destroy"); setup_stream = nullptr;
        const bool after_observed = hipMemGetInfo(&after, &total) == hipSuccess;
        if (before_observed && after_observed && before <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) &&
            after <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            observed.memory_observed = true;
            observed.observed_setup_free_delta_bytes = static_cast<std::int64_t>(before) - static_cast<std::int64_t>(after);
            if (budget.observed_setup_delta_reject_bytes && observed.observed_setup_free_delta_bytes > 0 &&
                static_cast<std::uint64_t>(observed.observed_setup_free_delta_bytes) > budget.observed_setup_delta_reject_bytes)
                throw std::invalid_argument("GDN island observed setup memory delta exceeds explicit rejection threshold");
        }
    }
    Island& admit(const ExecutionDispatchContext& context, const PreparedGdnLaunch& prepared) {
        if (failed) throw std::logic_error("GDN island owner is failed and cannot be reused");
        const auto* active = current_hip_launch_context();
        if (!active || active->graph_capture || active->stream != scope.stream ||
            !same_island_memory(active->deferred_moe_status, scope.deferred_moe_status) ||
            context.execution_identity != compiled.execution_identity || context.resources != resources ||
            resources->scratch != resource_bindings.scratch || resources->model_manifest != resource_bindings.model_manifest ||
            resources->tensor_access != resource_bindings.tensor_access ||
            resources->session_state_layout != resource_bindings.session_state_layout ||
            resources->session_state_memory != resource_bindings.session_state_memory ||
            resources->model_weights != &weights->binding() || weights->binding().model_content_identity != model_content ||
            weights->binding().manifest_layout_identity != manifest_identity || weights->generation() != weight_generation ||
            context.step_id >= steps.size() || !steps[context.step_id] ||
            !context.kernel_id || !compiled.bindings.bindings[context.step_id].kernel_id ||
            *context.kernel_id != *compiled.bindings.bindings[context.step_id].kernel_id ||
            !(island_descriptor(context, prepared, weights->binding(), &steps[context.step_id]->descriptor) ==
                steps[context.step_id]->descriptor))
            throw std::invalid_argument("GDN island replay scope, owner or complete descriptor changed");
        return *steps[context.step_id];
    }
    void registration(const CompiledSerialExecution& source, const HipGdnLauncherConfig& cfg) const {
        if (failed || source.execution_identity != compiled.execution_identity ||
            source.kernel_plan_identity != compiled.kernel_plan_identity || source.device_graph_inputs ||
            source.logical_rows != 1 || source.request_concurrency != 1 || !same_island_config(config, cfg) ||
            source.execution.steps.size() != compiled.execution.steps.size() ||
            source.bindings.bindings.size() != compiled.bindings.bindings.size())
            throw std::invalid_argument("GDN island registration source/config differs from its fixed owner");
        std::size_t count = 0;
        for (std::size_t i = 0; i < source.execution.steps.size(); ++i) {
            const auto& step = source.execution.steps[i];
            if (step.op != SerialOp::gated_delta_net) {
                if (steps[i]) throw std::invalid_argument("GDN island registration lost a GDN step");
                continue;
            }
            if (!steps[i] || step.id != i || !step.layer || *step.layer != steps[i]->descriptor.layer)
                throw std::invalid_argument("GDN island registration step/layer coverage changed");
            const auto& binding = source.bindings.bindings[i];
            const auto& original = compiled.bindings.bindings[i];
            if (binding.step_id != step.id || binding.op != step.op || binding.host_or_runtime_step ||
                binding.kernel_id != original.kernel_id)
                throw std::invalid_argument("GDN island registration selected numerical kernel changed");
            ++count;
        }
        if (count != observed.islands) throw std::invalid_argument("GDN island registration has incomplete coverage");
    }
};

HipGdnIslands::HipGdnIslands(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
std::shared_ptr<HipGdnIslands> HipGdnIslands::create(const CompiledSerialExecution& compiled,
    const HipGdnLauncherConfig& config, const ExecutionRuntimeResources& resources, const HipLaunchContext& scope,
    std::shared_ptr<const HipModelResidency> weights, std::shared_ptr<const void> owner,
    std::shared_ptr<const HipSetupQuiescenceGuard> guard, HipGdnIslandBudget budget) {
    if (!weights || !owner || !guard) throw std::invalid_argument("GDN island setup requires strong actual owners");
    if (config.dense_a8_projections) throw std::invalid_argument("GDN islands capture the incumbent projections, not dense A8");
    auto impl = std::make_unique<Impl>(compiled, config, resources, scope, std::move(weights), std::move(owner), guard, budget);
    try { guard->run([&] { impl->build(); }); }
    catch (...) {
        impl->finish_capture(); guard->recover_or_fail_stop();
        if (!impl->destroy()) (void)impl.release();
        throw;
    }
    return std::shared_ptr<HipGdnIslands>(new HipGdnIslands(std::move(impl)));
}
HipGdnIslands::~HipGdnIslands() {
    if (impl_) {
        impl_->guard->recover_or_fail_stop();
        if (!impl_->destroy()) (void)impl_.release();
    }
}
HipGdnIslandReceipt HipGdnIslands::receipt() const noexcept { return impl_->observed; }
void HipGdnIslands::preflight_gdn_island(const ExecutionDispatchContext& context, void* opaque) {
    if (!opaque) throw std::invalid_argument("GDN island launcher lacks its owner");
    auto& owner = *static_cast<HipGdnIslands*>(opaque);
    try {
        const auto prepared = prepare_gdn_launch(context, &owner.impl_->config);
        (void)owner.impl_->admit(context, prepared);
    } catch (...) { owner.impl_->failed = true; throw; }
}
void HipGdnIslands::launch_gdn_island(const ExecutionDispatchContext& context, void* opaque) {
    if (!opaque) throw std::invalid_argument("GDN island launcher lacks its owner");
    auto& owner = *static_cast<HipGdnIslands*>(opaque);
    try {
        const auto prepared = prepare_gdn_launch(context, &owner.impl_->config);
        auto& island = owner.impl_->admit(context, prepared);
        if (owner.impl_->observed.replays == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("GDN island replay counter overflow");
        if (island.iu4_live()) {
            check_hip(hipGraphLaunch(island.iu4_executable, owner.impl_->scope.stream), "GDN IU4 island replay");
            ++owner.impl_->observed.iu4_replays;
            q6p::iu4::launches.fetch_add(island.iu4_nodes, std::memory_order_relaxed);
        } else check_hip(hipGraphLaunch(island.executable, owner.impl_->scope.stream), "GDN island replay");
        ++owner.impl_->observed.replays;
    } catch (...) { owner.impl_->failed = true; throw; }
}


ExecutionLauncher
make_hip_gdn_launcher(
    std::string kernel_id_value,
    HipGdnLauncherConfig* config, bool reserve_device_scratch) {
    if (kernel_id_value.empty() ||
        config == nullptr) {
        throw std::invalid_argument(
            "HIP GDN launcher requires id and config");
    }
    validate_config(*config);
    if ((kernel_id_value.find(q8_weight_projection_organization::dense_a8_marker) != std::string::npos) != config->dense_a8_projections)
        throw std::invalid_argument("HIP GDN launcher dense A8 identity differs from config");
    // The dense A8 scratch is allocated at setup, never on the first decode step.
    if (reserve_device_scratch && config->dense_a8_projections) q8_rows::dense_a8_reserve();
    if (config->recurrent_storage != GdnRecurrentStorage::key_value || kernel_id_value.find(".state-vk-v1") != std::string::npos) {
        ExecutionBindingRequest request;
        if (kernel_id_value != kernel_id(request, *config))
            throw std::invalid_argument("GDN recurrent storage launcher requires its exact eager C1 kernel id");
    }
    if (config->recurrent_layout != HipGdnRecurrentLayout::baseline || has_gdn_recurrent_layout_marker(kernel_id_value)) {
        ExecutionBindingRequest request;
        if (kernel_id_value != kernel_id(request, *config))
            throw std::invalid_argument("GDN recurrent LDS launcher requires its exact eager C1 kernel id");
    }
    if (config->wave8_q8_input_projections || config->wave8_q8_output_projection ||
        kernel_id_value.find(q8_weight_projection_organization::gdn_wave8_marker) != std::string::npos ||
        kernel_id_value.find(q8_weight_projection_organization::gdn_output_wave8_marker) != std::string::npos) {
        ExecutionBindingRequest request;
        if (kernel_id_value != kernel_id(request, *config))
            throw std::invalid_argument("wave8 GDN launcher requires its exact eager C1 kernel id");
    }
    return ExecutionLauncher{
        std::move(kernel_id_value),
        implementation_identity(
            *config),
        &launch_gdn,
        config,
        &preflight_gdn,
    };
}

void HipGdnLauncherBundle::
register_for_compiled_execution(
    const CompiledSerialExecution& compiled,
    ExecutionLauncherRegistry& registry, HipGdnIslands* islands, bool reserve_device_scratch) {
    if (compiled.execution_identity == 0 ||
        compiled.execution.steps.size() !=
            compiled.bindings.bindings.size()) {
        throw std::invalid_argument(
            "HIP GDN bundle requires valid compiled execution");
    }

    if (islands) islands->impl_->registration(compiled, config_);
    std::string registered_id;
    for (std::size_t index = 0;
         index <
            compiled.execution.steps.size();
         ++index) {
        if (compiled.execution.steps[index].op !=
            SerialOp::gated_delta_net) {
            continue;
        }

        const auto& binding =
            compiled.bindings.bindings[index];
        if (binding.host_or_runtime_step ||
            !binding.kernel_id.has_value() ||
            binding.kernel_id->empty()) {
            throw std::invalid_argument(
                "HIP GDN step has no kernel binding");
        }

        std::string_view selected_id=*binding.kernel_id;
        if (config_.recurrent_storage != GdnRecurrentStorage::key_value || selected_id.find(".state-vk-v1") != std::string_view::npos) {
            ExecutionBindingRequest request;
            request.logical_rows = compiled.logical_rows;
            request.request_concurrency = compiled.request_concurrency;
            if (*binding.kernel_id != kernel_id(request, config_))
                throw std::invalid_argument("HIP GDN selected kernel disagrees with recurrent storage configuration");
        }
        if (config_.recurrent_layout != HipGdnRecurrentLayout::baseline || has_gdn_recurrent_layout_marker(selected_id)) {
            ExecutionBindingRequest request;
            request.logical_rows = compiled.logical_rows;
            request.request_concurrency = compiled.request_concurrency;
            if (*binding.kernel_id != kernel_id(request, config_))
                throw std::invalid_argument("HIP GDN selected kernel disagrees with recurrent LDS configuration");
        }
        hip_gdn_identity::validate_projection_id(selected_id, config_);
        if (config_.wave8_q8_input_projections || config_.wave8_q8_output_projection ||
            selected_id.find(q8_weight_projection_organization::gdn_wave8_marker) != std::string::npos ||
            selected_id.find(q8_weight_projection_organization::gdn_output_wave8_marker) != std::string::npos) {
            ExecutionBindingRequest request;
            request.logical_rows = compiled.logical_rows;
            request.request_concurrency = compiled.request_concurrency;
            if (*binding.kernel_id != kernel_id(request, config_))
                throw std::invalid_argument("HIP GDN wave8 selected kernel disagrees with exact configuration");
        }

        if (registered_id.empty()) {
            registered_id =
                *binding.kernel_id;
            if (islands) {
                registry.add_kernel_launcher({registered_id, island_organization_identity(config_),
                    &HipGdnIslands::launch_gdn_island, islands, &HipGdnIslands::preflight_gdn_island});
            } else {
                registry.add_kernel_launcher(
                    make_hip_gdn_launcher(registered_id, &config_, reserve_device_scratch));
            }
        } else if (registered_id !=
                   *binding.kernel_id) {
            throw std::invalid_argument(
                "HIP GDN bundle requires one selected kernel id");
        }
    }
}


#ifdef STRIX_BUILD_GDN_LM_WAVE8_DIAGNOSTIC
namespace gdn_lm_wave8_diagnostic::detail {
const void* gdn_symbol(Arm arm) {
    switch (arm) {
    case Arm::reference: case Arm::prefetch1:
        return reinterpret_cast<const void*>(project_prefetch8_q8_bf16_to_fp32_kernel);
    case Arm::wave8:
        return reinterpret_cast<const void*>(project_prefetch8_wave8_q8_bf16_to_fp32_kernel);
    }
    throw std::invalid_argument("invalid GDN diagnostic arm");
}
void enqueue_gdn(Shape shape, Span input, Span weights, Span output, Arm arm, hipStream_t stream) {
    const auto launch = validate(shape, input, weights, output, Kind::gdn_bf16, arm);
    check_hip(hipPeekAtLastError(), "GDN wave8 diagnostic stale error");
    if (arm == Arm::wave8) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_wave8_q8_bf16_to_fp32_kernel,
            dim3(launch.grid_x), dim3(launch.block_x), 0, stream,
            reinterpret_cast<const std::uint16_t*>(input.address),
            reinterpret_cast<const void*>(weights.address), shape.width, shape.outputs,
            reinterpret_cast<float*>(output.address));
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_prefetch8_q8_bf16_to_fp32_kernel,
            dim3(launch.grid_x), dim3(launch.block_x), 0, stream,
            reinterpret_cast<const std::uint16_t*>(input.address),
            reinterpret_cast<const void*>(weights.address), shape.width, shape.outputs,
            reinterpret_cast<float*>(output.address));
    }
    check_hip(hipGetLastError(), "GDN wave8 diagnostic launch");
}
} // namespace gdn_lm_wave8_diagnostic::detail
#endif

#ifdef STRIX_BUILD_GDN_RECURRENT_LAYOUT_DIAGNOSTIC
namespace gdn_recurrent_layout_diagnostic {
const void* kernel_symbol(Layout layout) {
    switch (layout) {
    case Layout::reference:
        return reinterpret_cast<const void*>(recurrent_step_kernel<RecurrentStateType::f32>);
    case Layout::stride32:
        return reinterpret_cast<const void*>(recurrent_storage_kernel<Layout::stride32>);
    case Layout::stride33:
        return reinterpret_cast<const void*>(recurrent_storage_kernel<Layout::stride33>);
    case Layout::transposed:
        return reinterpret_cast<const void*>(recurrent_storage_kernel<Layout::transposed>);
    }
    throw std::invalid_argument("invalid GDN recurrent diagnostic layout");
}

void enqueue(Shape shape, const Bindings& bindings, Layout layout, hipStream_t stream) {
    const auto launch = validate(shape, bindings, layout);
    if (!stream || stream == hipStreamPerThread || stream == hipStreamLegacy)
        throw std::invalid_argument("GDN recurrent diagnostic requires an explicitly owned stream");
    check_hip(hipPeekAtLastError(), "GDN recurrent diagnostic stale error");
    const auto* qkv = reinterpret_cast<const float*>(bindings.qkv.address);
    const auto* beta = reinterpret_cast<const float*>(bindings.beta.address);
    const auto* gate = reinterpret_cast<const float*>(bindings.gate.address);
    auto* state = reinterpret_cast<float*>(bindings.state.address);
    auto* core = reinterpret_cast<float*>(bindings.core.address);
    auto* status = reinterpret_cast<std::uint32_t*>(bindings.graph_status.address);
#define STRIX_RECURRENT_LAYOUT_LAUNCH(kernel) \
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(launch.grid_x), dim3(launch.block_x), 0, stream, \
        qkv, beta, gate, state, core, shape.key_heads, shape.value_heads, shape.head_dim, status)
    switch (layout) {
    case Layout::reference: STRIX_RECURRENT_LAYOUT_LAUNCH(recurrent_step_kernel<RecurrentStateType::f32>); break;
    case Layout::stride32:
        STRIX_RECURRENT_LAYOUT_LAUNCH(HIP_KERNEL_NAME(recurrent_storage_kernel<Layout::stride32>)); break;
    case Layout::stride33:
        STRIX_RECURRENT_LAYOUT_LAUNCH(HIP_KERNEL_NAME(recurrent_storage_kernel<Layout::stride33>)); break;
    case Layout::transposed:
        STRIX_RECURRENT_LAYOUT_LAUNCH(HIP_KERNEL_NAME(recurrent_storage_kernel<Layout::transposed>)); break;
    }
#undef STRIX_RECURRENT_LAYOUT_LAUNCH
    check_hip(hipGetLastError(), "GDN recurrent diagnostic launch");
}
} // namespace gdn_recurrent_layout_diagnostic
#endif

void hip_gdn_decode_fuse_fixture(const HipGdnDecodeFuseFixture& v, bool fuse,
    std::uint32_t* status, void* stream_ptr) {
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const auto kind = small_weight_kind(v.small_type);
    constexpr unsigned d = kRecurrentThreads;
    const unsigned channels = (2U * v.key_heads + v.value_heads) * d;
    if (status) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0, stream,
        v.qkv, channels + v.value_heads * d + v.value_heads * 2ULL, status);
    bool normalized = false;
    if (fuse) normalized = enqueue_decode_prepare(v, kind, kind, kind, d, stream, status, nullptr);
    else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, conv_update_kernel, dim3((channels + kProjectionThreads - 1U) / kProjectionThreads),
            dim3(kProjectionThreads), 0, stream, v.qkv, v.conv_state, v.conv, kind, channels, v.kernel, status);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transform_beta_gate_kernel, dim3((v.value_heads + kProjectionThreads - 1U) / kProjectionThreads),
            dim3(kProjectionThreads), 0, stream, v.beta, v.gate, v.dt, kind, v.a, kind, v.value_heads);
    }
    if (!normalized) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, normalize_qk_kernel, dim3(v.key_heads * 2U), dim3(d), 0, stream,
        v.qkv, v.key_heads, d, v.qk_epsilon, status);
    // These are the same guarded grid boundaries used by emit_gdn_sequence.
    // qkv|z|beta|gate must be one contiguous image, as in the R1 workspace.
    if (status) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0, stream,
        v.qkv, channels + v.value_heads * d + v.value_heads * 2ULL, status);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, recurrent_step_kernel<RecurrentStateType::f32>, dim3(v.value_heads * (d / kValueTile)), dim3(d), 0, stream,
        v.qkv, v.beta, v.gate, v.matrix, v.core, v.key_heads, v.value_heads, d, status);
    if (status) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, validate_gdn_graph_values, dim3(32), dim3(kProjectionThreads), 0, stream,
        v.core, v.value_heads * d, status);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_kernel, dim3(v.value_heads), dim3(d), 0, stream,
        v.core, v.z, v.norm, kind, v.value_heads, d, v.rms_epsilon, status);
    check_hip(hipGetLastError(), "HIP GDN decode fusion fixture launch");
}

// Window forms of the per-row R1 helpers (the same bodies, the same per-row operation order: bitwise the per-row
// launches). conv: one thread per channel walks the rows in order (its conv history is that channel's own state);
// transform / normalize: grid.y = row. STRIX_GDN_DIMS_ROW_LAUNCH=1 keeps the old per-row launches.
template <bool Stage>
constexpr auto conv_update_rows_kernel = &core::causal_conv::ring_update_rows_kernel<GdnBf16, GdnSmallLoad, Stage>;
template <unsigned Taps, bool Stage>
constexpr auto conv_update_rows_ring_kernel =
    &core::causal_conv::ring_update_rows_registers_kernel<GdnBf16, GdnSmallLoad, Taps, 8U, Stage>;
constexpr auto transform_beta_gate_rows_kernel = &ops::recur::gated_delta_gate_rows_kernel<GdnDecayInput, GdnBf16, GdnSmallLoad>;
__global__ void normalize_qk_rows_kernel(float* qkv, std::uint32_t key_heads, std::uint32_t head_dim, float epsilon,
                                         std::uint64_t channels) {
    __shared__ float scratch[kRecurrentThreads];
    normalize_qk_body(qkv + static_cast<std::uint64_t>(blockIdx.y) * channels, key_heads, head_dim, epsilon,
                      static_cast<std::uint32_t*>(nullptr), blockIdx.x, scratch);
}
// Off switch of the conflict-free recurrence LDS form (bits are the same either way; for A/B timing and rollback).
static bool gdn_rows_lds_lane_major() {
    static const bool on = strix::envcfg::flag("STRIX_GDN_ROWS_LDS_LANE_MAJOR", false);
    return on;
}
// Off switch of the shared chunked recurrence core in the window path (bits are the same either way: A/B timing, rollback).
// Off switch of the register-ring window conv (bits are the same either way: A/B timing, rollback).
static bool gdn_dims_conv_ring() {
    static const bool on = strix::envcfg::flag("STRIX_GDN_DIMS_CONV_RING", true);
    return on;
}
static bool gdn_dims_cols() {
    static const bool on = strix::envcfg::flag("STRIX_GDN_DIMS_COLS", true);
    return on;
}
static bool gdn_dims_row_launch() {
    static const bool on = strix::envcfg::flag("STRIX_GDN_DIMS_ROW_LAUNCH", false);
    return on;
}

void hip_gdn_decode_step_dims(const HipGdnDimsStep& v, void* stream_ptr) {
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    constexpr unsigned d = kRecurrentThreads;  // == GdnHeadDims key/value head dim (static_assert at GdnRowSpanBinder)
    if (v.head_dim != GdnHeadDims::key_head_dim || v.head_dim != GdnHeadDims::value_head_dim || v.key_heads == 0 ||
        v.value_heads == 0 || v.value_heads % v.key_heads != 0U ||
        v.kernel == 0U || (v.conv_out && v.conv_out == v.conv_state) || (v.conv_tape && !v.conv_out) ||
        (v.checkpoints && (!v.matrix_out || v.matrix_out == v.matrix ||
                           v.checkpoint_stride < std::size_t{v.value_heads} * d * d)))
        throw std::invalid_argument("invalid HIP GDN decode geometry or staged buffers");
    const auto kind = small_weight_kind(v.small_type);
    const unsigned channels = (2U * v.key_heads + v.value_heads) * d;
    // Rows run one after the other (R1 per row): row r is bit-identical alone or in any window. The conv / transform / norm
    // steps are per row (the conv history is sequential); the recurrence of all rows is ONE launch (state in registers).
    const bool window = v.rows > 1U && !gdn_dims_row_launch();
    const bool staged_conv = v.conv_out != nullptr;
    if (window || staged_conv) {
        const dim3 grid((channels + kProjectionThreads - 1U) / kProjectionThreads);
        if (window && v.kernel == kGdnRowSpanKernel && gdn_dims_conv_ring()) {
            const auto kernel = staged_conv ? conv_update_rows_ring_kernel<kGdnRowSpanKernel, true>
                                            : conv_update_rows_ring_kernel<kGdnRowSpanKernel, false>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, grid, dim3(kProjectionThreads), 0, stream,
                v.qkv, staged_conv ? v.conv_out : v.conv_state, v.conv, kind, channels, v.rows, v.conv_state, v.conv_tape);
        } else {
            const auto kernel = staged_conv ? conv_update_rows_kernel<true> : conv_update_rows_kernel<false>;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, grid, dim3(kProjectionThreads), 0, stream,
                v.qkv, staged_conv ? v.conv_out : v.conv_state, v.conv, kind, channels, v.kernel, v.rows,
                v.conv_state, v.conv_tape);
        }
    }
    if (window) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transform_beta_gate_rows_kernel, dim3((v.value_heads + kProjectionThreads - 1U) / kProjectionThreads, v.rows),
            dim3(kProjectionThreads), 0, stream, v.beta, v.gate, v.dt, kind, v.a, kind, v.value_heads);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, normalize_qk_rows_kernel, dim3(v.key_heads * 2U, v.rows), dim3(d), 0, stream,
            v.qkv, v.key_heads, d, v.qk_epsilon, static_cast<std::uint64_t>(channels));
    }
    for (unsigned r = 0; !window && r < v.rows; ++r) {
        float* qkv = v.qkv + std::size_t(r) * channels;
        float* beta = v.beta + std::size_t(r) * v.value_heads;
        float* gate = v.gate + std::size_t(r) * v.value_heads;
        if (!staged_conv)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, conv_update_kernel, dim3((channels + kProjectionThreads - 1U) / kProjectionThreads),
                dim3(kProjectionThreads), 0, stream, qkv, v.conv_state, v.conv, kind, channels, v.kernel,
                static_cast<std::uint32_t*>(nullptr));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transform_beta_gate_kernel, dim3((v.value_heads + kProjectionThreads - 1U) / kProjectionThreads),
            dim3(kProjectionThreads), 0, stream, beta, gate, v.dt, kind, v.a, kind, v.value_heads);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, normalize_qk_kernel, dim3(v.key_heads * 2U), dim3(d), 0, stream,
            qkv, v.key_heads, d, v.qk_epsilon, static_cast<std::uint32_t*>(nullptr));
    }
    const auto rows_kernel = gdn_rows_lds_lane_major() ? recurrent_rows_kernel<gdn_recurrent_lds::Form::lane_major>
                                                       : recurrent_rows_kernel<gdn_recurrent_lds::Form::column_major>;
    // The shared chunked core (qpf2k_gdn::gdn_qpf2k_cols_kernel: no barrier inside a row, in-lane + DPP tree; 0.79 us per
    // row-layer on the 48 x 128 x 128 shape vs ~8.7 us for rows_kernel) runs the first multiple of its chunk; rows_kernel
    // continues from the state it stored. Same operations, operand pairs and order as rows_kernel: the same bits
    // (include/strix/gdn_recurrence_rows.hpp). STRIX_GDN_DIMS_COLS=0: rows_kernel for every row.
    // A deferred verify window writes its state to v.matrix_out and keeps v.matrix as the checkpoint; the chunked core
    // updates its state in place, so such a window runs rows_kernel for every row (in -> out, the measured decode form).
    using QCols = qpf2k_gdn::ColsDefault;
    const bool in_place = v.matrix_out == nullptr || v.matrix_out == v.matrix;
    const auto part = gdn_recurrence::split(window && in_place && gdn_dims_cols() ? v.rows : 0U, QCols::Chunk);
    const gdn_recurrence::Rows all{v.qkv, v.beta, v.gate, v.core, channels, v.value_heads, static_cast<std::uint64_t>(v.value_heads) * d};
    if (part.bulk)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qpf2k_gdn::gdn_qpf2k_cols_kernel<GdnRecurrentStorage::key_value, QCols::G, QCols::C, QCols::W,
                               QCols::Chunk, QCols::Opt>),
            dim3(v.value_heads * (d / qpf2k_gdn::ColsShape<QCols::G, QCols::C, QCols::W>::columns)), dim3(QCols::W * 32U), 0, stream,
            all, part.bulk, v.matrix, v.key_heads, static_cast<const unsigned*>(nullptr));   // Nan 3 (pinned): the flag is not read
    if (v.checkpoints) {
        const auto record = gdn_rows_lds_lane_major()
            ? ops::recur::gated_delta_rows_kernel<gdn_recurrent_lds::Form::lane_major, GdnRecordCheckpoints>
            : ops::recur::gated_delta_rows_kernel<gdn_recurrent_lds::Form::column_major, GdnRecordCheckpoints>;
        const GdnRecordCheckpoints policy{{}, v.checkpoints, v.checkpoint_stride};
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, record, dim3(v.value_heads * (d / kValueTile)), dim3(d), 0, stream,
            v.qkv, v.beta, v.gate, v.matrix, v.matrix_out, v.core, v.key_heads, v.value_heads, d, v.rows,
            all.qkv_stride, all.core_stride, policy);
    } else if (const auto tail = gdn_recurrence::advance(all, part.bulk); part.bulk < v.rows) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_kernel, dim3(v.value_heads * (d / kValueTile)), dim3(d), 0, stream,
            tail.qkv, tail.beta, tail.gate, v.matrix, v.matrix_out ? v.matrix_out : v.matrix, tail.core,
            v.key_heads, v.value_heads, d, v.rows - part.bulk,
            static_cast<std::uint64_t>(channels), static_cast<std::uint64_t>(v.value_heads) * d);
    }
    if (window && v.norm_kind == HipGdnGatedNorm::swish)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_swish_kernel, dim3(v.value_heads, v.rows), dim3(d), 0, stream,
            v.core, v.z, v.norm, kind, v.value_heads, d, v.rms_epsilon);
    for (unsigned r = 0; !(window && v.norm_kind == HipGdnGatedNorm::swish) && r < v.rows; ++r) {
        float* core = v.core + std::size_t(r) * v.value_heads * d;
        const float* z = v.z + std::size_t(r) * v.value_heads * d;
        if (v.norm_kind == HipGdnGatedNorm::swish)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_swish_kernel, dim3(v.value_heads), dim3(d), 0, stream,
                core, z, v.norm, kind, v.value_heads, d, v.rms_epsilon);
        else
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_kernel, dim3(v.value_heads), dim3(d), 0, stream,
                core, z, v.norm, kind, v.value_heads, d, v.rms_epsilon, static_cast<std::uint32_t*>(nullptr));
    }
    check_hip(hipGetLastError(), "HIP GDN dims decode step launch");
}

void hip_gdn_decode_step_slots(const HipGdnDimsStep& v, const HipGdnSlotGroups& groups, void* stream_ptr) {
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    constexpr unsigned d = kRecurrentThreads;
    if (v.head_dim != d || v.key_heads == 0U || v.value_heads == 0U ||
        v.value_heads % v.key_heads != 0U || v.kernel == 0U)
        throw std::invalid_argument("hip_gdn_decode_step_slots: head_dim must be 128 and value_heads a multiple of key_heads");
    if (v.conv_out || v.conv_tape || v.checkpoints)
        throw std::invalid_argument("hip_gdn_decode_step_slots: staged convolution and checkpoint views require one lane");
    if (groups.count == 0U || groups.count > kHipGdnSlotGroups)
        throw std::invalid_argument("hip_gdn_decode_step_slots: 1..64 groups");
    std::uint32_t next = 0;
    for (std::uint32_t g = 0; g < groups.count; ++g) {
        const HipGdnSlotGroup& x = groups.group[g];
        if (x.rows == 0U || x.row0 != next || x.rows > v.rows - next || !x.conv_state || !x.matrix)
            throw std::invalid_argument("hip_gdn_decode_step_slots: groups must be consecutive, non-empty, with state");
        next += x.rows;
    }
    if (next != v.rows) throw std::invalid_argument("hip_gdn_decode_step_slots: group rows must add up to step.rows");
    const auto kind = small_weight_kind(v.small_type);
    const unsigned channels = (2U * v.key_heads + v.value_heads) * d;
    // The window forms of hip_gdn_decode_step_dims, one launch each over every group: conv per group on its own history
    // (rows in order), the stateless transform / normalize / gated norm over all rows, the recurrence per group on its state.
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::causal_conv::ring_update_slots_kernel<GdnBf16, GdnSmallLoad, HipGdnSlotGroups>),
        dim3((channels + kProjectionThreads - 1U) / kProjectionThreads, groups.count), dim3(kProjectionThreads), 0, stream,
        v.qkv, groups, v.conv, kind, channels, v.kernel);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transform_beta_gate_rows_kernel, dim3((v.value_heads + kProjectionThreads - 1U) / kProjectionThreads, v.rows),
        dim3(kProjectionThreads), 0, stream, v.beta, v.gate, v.dt, kind, v.a, kind, v.value_heads);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, normalize_qk_rows_kernel, dim3(v.key_heads * 2U, v.rows), dim3(d), 0, stream,
        v.qkv, v.key_heads, d, v.qk_epsilon, static_cast<std::uint64_t>(channels));
    using ops::recur::ScalarGate;
    using ops::recur::gated_delta_slot_rows_kernel;
    using gdn_recurrent_lds::Form;
    const auto slots_kernel = gdn_rows_lds_lane_major()
        ? gated_delta_slot_rows_kernel<Form::lane_major, HipGdnSlotGroups, ScalarGate>
        : gated_delta_slot_rows_kernel<Form::column_major, HipGdnSlotGroups, ScalarGate>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, slots_kernel, dim3(v.value_heads * (d / kValueTile), groups.count), dim3(d), 0, stream,
        v.qkv, v.beta, v.gate, v.core, groups, v.key_heads, v.value_heads, d,
        static_cast<std::uint64_t>(channels), static_cast<std::uint64_t>(v.value_heads) * d, ScalarGate{});
    if (v.norm_kind == HipGdnGatedNorm::swish)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_swish_kernel, dim3(v.value_heads, v.rows), dim3(d), 0, stream,
            v.core, v.z, v.norm, kind, v.value_heads, d, v.rms_epsilon);
    for (unsigned r = 0; v.norm_kind != HipGdnGatedNorm::swish && r < v.rows; ++r)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_rms_norm_kernel, dim3(v.value_heads), dim3(d), 0, stream,
            v.core + std::size_t(r) * v.value_heads * d, v.z + std::size_t(r) * v.value_heads * d, v.norm, kind, v.value_heads, d,
            v.rms_epsilon, static_cast<std::uint32_t*>(nullptr));
    check_hip(hipGetLastError(), "HIP GDN slots decode step launch");
}

void hip_gdn_commit_partial_dims(const HipGdnPartialCommit& v, void* stream_ptr) {
    constexpr auto d = kRecurrentThreads;
    if (v.layers == 0U) return;
    const auto channels = (std::uint64_t{v.key_heads} * 2U + v.value_heads) * d;
    const auto matrix_elements = std::uint64_t{v.value_heads} * d * d;
    if (v.head_dim != d || v.key_heads == 0U || v.value_heads == 0U || v.value_heads % v.key_heads != 0U ||
        !v.keep || !v.taps || !v.conv || !v.samples || !v.conv_out || v.conv == v.conv_out || !v.matrix_out ||
        v.matrix_layer_stride < matrix_elements || v.conv_layer_stride < channels * v.taps ||
        v.sample_layer_stride < channels * v.keep)
        throw std::invalid_argument("invalid HIP GDN partial commit geometry");
    const bool tape = v.checkpoint != nullptr;
    if (tape ? v.checkpoint_layer_stride < v.matrix_layer_stride :
        (!v.qkv || !v.beta || !v.gate || !v.matrix || v.matrix == v.matrix_out ||
         v.qkv_layer_stride < channels * v.keep || v.scalar_layer_stride < std::uint64_t{v.value_heads} * v.keep))
        throw std::invalid_argument("invalid HIP GDN partial commit source");
    const auto recur_blocks = tape ? static_cast<std::uint32_t>((matrix_elements + 4U * d - 1U) / (4U * d))
                                  : v.value_heads * (d / kValueTile);
    const auto conv_blocks = static_cast<std::uint32_t>((channels + d - 1U) / d);
    const auto kernel = tape ? ops::recur::gated_delta_commit_partial_kernel<gdn_recurrent_lds::Form::column_major, true, HipGdnPartialCommit, GdnReplayState>
        : gdn_rows_lds_lane_major() ? ops::recur::gated_delta_commit_partial_kernel<gdn_recurrent_lds::Form::lane_major, false, HipGdnPartialCommit, GdnReplayState>
                                    : ops::recur::gated_delta_commit_partial_kernel<gdn_recurrent_lds::Form::column_major, false, HipGdnPartialCommit, GdnReplayState>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, dim3(recur_blocks + conv_blocks, v.layers), dim3(d), 0,
        static_cast<hipStream_t>(stream_ptr), v, recur_blocks);
    check_hip(hipGetLastError(), "HIP GDN partial commit launch");
}

}  // namespace strix
