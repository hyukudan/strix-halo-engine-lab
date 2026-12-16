#include "strix/weight/decoder_format.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "core/gemv_tree.hpp"
#include "moe_core/shared_router_gate.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/shared_expert_fused_policy.hpp"
#include "core/row_layout.hpp"
#include "core/ordered_reduce.hpp"
#include "core/strided_ahead.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "core/hip_q8_c1_gemv.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include "strix/moe/shared_down_narrow.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/spec/mtp/hip_mtp_shared_expert.hpp"
#include "strix/spec/mtp/hip_mtp_native_validation.hpp"
#include "strix/spec/mtp/hip_mtp_stage_gate.hpp"
#include "strix/hip_launch_context.hpp"
#include "dist/lockstep_capture_hip.hpp"
#include "strix/dist/lockstep_execution_hip.hpp"
#include "strix/hip_shared_expert_launcher.hpp"
#include "hip_q8_rows_gemv.hpp"
#include "hip_dense_f16_tiled.hpp"
#include "strix/hip_shared_serving_cohort.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/known_window_geometry.hpp"
#include "strix/q8_weight_projection_organization.hpp"
#include "strix/shared_expert_rows_diagnostic_contract.hpp"
#if defined(STRIX_BUILD_SHARED_EXPERT_ROWS_DIAGNOSTIC)
#include "strix/hip_shared_expert_rows_diagnostic.hpp"
#endif

#include "strix/dispatch_resources.hpp"
#include "strix/prepared_tensor_views.hpp"

#include <cstdlib>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix {
namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint64_t kLauncherTag =
    0x5348455850455254ULL;
constexpr std::uint64_t fnv_offset =
    14695981039346656037ULL;
constexpr std::uint64_t fnv_prime =
    1099511628211ULL;

using hip_ggml::Q8Block;
using hip_ggml::IQ4NLBlock;
using hip_ggml::IQ4XSBlock;

using WeightKind = ::strix::weight::DecoderFormat;

struct TensorPair {
    const ManifestTensor* manifest = nullptr;
    const RuntimeTensorBinding* runtime = nullptr;
};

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

void validate_config(
    const HipSharedExpertLauncherConfig& config) {
    if (config.hidden_size == 0 ||
        config.intermediate_size == 0) {
        throw std::invalid_argument(
            "HIP shared-expert geometry must be non-zero");
    }
    shared_expert_prefetch::validate_layers(static_cast<std::uint64_t>(UINT32_MAX)+1U,config.prefetch_q8,config.prefetch_eligible_layers);
    if (config.activation !=
            HipActivationStorage::bf16 &&
        config.activation !=
            HipActivationStorage::fp32) {
        throw std::invalid_argument(
            "HIP shared-expert activation storage is unsupported");
    }
}

const char* storage_name(
    HipActivationStorage storage) noexcept {
    switch (storage) {
    case HipActivationStorage::bf16:
        return "bf16";
    case HipActivationStorage::fp32:
        return "fp32";
    }
    return "unknown";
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
            "HIP shared expert supports F32, F16, BF16, Q8_0, IQ4_NL and IQ4_XS");
    }
}

using numeric::bf16_bits::bf16_to_float;

__device__ float load_activation(
    const float* value) {
    return *value;
}

__device__ float load_activation(
    const std::uint16_t* value) {
    return bf16_to_float(*value);
}

__device__ void store_activation(
    float* destination,
    float value) {
    *destination = value;
}

__device__ void store_activation(
    std::uint16_t* destination,
    float value) {
    *destination = numeric::bf16_bits::float_to_bf16(value);
}

template <WeightKind Kind>
__device__ float load_weight(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature);

template <>
__device__ float load_weight<WeightKind::f32>(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature) {
    return static_cast<const float*>(weights)[
        static_cast<std::uint64_t>(row) *
            row_width +
        feature];
}

template <>
__device__ float load_weight<WeightKind::f16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature) {
    const auto* values =
        static_cast<const __half*>(weights);
    return __half2float(
        values[
            static_cast<std::uint64_t>(row) *
                row_width +
            feature]);
}

template <>
__device__ float load_weight<WeightKind::bf16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature) {
    const auto* values =
        static_cast<const std::uint16_t*>(weights);
    return bf16_to_float(
        values[
            static_cast<std::uint64_t>(row) *
                row_width +
            feature]);
}

template <>
__device__ float load_weight<WeightKind::q8_0>(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature) {
    return hip_ggml::q8_0_value(weights, row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::iq4_nl>(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature) {
    return hip_ggml::iq4_nl_value(weights, row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::iq4_xs>(
    const void* weights,
    std::uint32_t row_width,
    std::uint32_t row,
    std::uint32_t feature) {
    return hip_ggml::iq4_xs_value(weights, row_width, row, feature);
}

#define STRIX_GGML_KIND_LOAD(kind, type)                                                          \
    template <>                                                                                   \
    __device__ float load_weight<WeightKind::kind>(                                               \
        const void* weights, std::uint32_t row_width, std::uint32_t row, std::uint32_t feature) { \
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
    std::uint32_t input,
    std::uint64_t output) {
    switch (kind) {
    case WeightKind::f32:
        return
            static_cast<std::uint64_t>(
                input) *
            output * 4ULL;
    case WeightKind::f16:
    case WeightKind::bf16:
        return
            static_cast<std::uint64_t>(
                input) *
            output * 2ULL;
    case WeightKind::q8_0:
        if (input % 32U != 0) {
            throw std::invalid_argument(
                "Q8_0 shared-expert input width must be divisible by 32");
        }
        return
            static_cast<std::uint64_t>(
                input / 32U) *
            output *
            sizeof(Q8Block);
    case WeightKind::iq4_nl:
        if (input % 32U != 0) {
            throw std::invalid_argument(
                "IQ4_NL shared-expert input width must be divisible by 32");
        }
        return
            static_cast<std::uint64_t>(
                input / 32U) *
            output *
            sizeof(IQ4NLBlock);
    case WeightKind::iq4_xs:
        if (input % 256U != 0) {
            throw std::invalid_argument(
                "IQ4_XS shared-expert input width must be divisible by 256");
        }
        return
            static_cast<std::uint64_t>(
                input / 256U) *
            output *
            sizeof(IQ4XSBlock);
    default: {
        const auto g = hip_ggml::geometry(ggml_type_of(kind));
        if (g.elements == 0 || input % g.elements != 0) {
            throw std::invalid_argument("weight width is not a multiple of its GGUF block");
        }
        return static_cast<std::uint64_t>(input / g.elements) * output * g.bytes;
    }
    }
    throw std::logic_error(
        "unreachable shared-expert weight kind");
}

template <typename Storage, WeightKind Kind>
struct ProjectionToFp32 {
    using Input = Storage;
    using Output = float;
    static constexpr std::uint32_t threads = kThreads;
    static __device__ __forceinline__ float activation(const Input* input, std::uint32_t feature) { return load_activation(&input[feature]); }
    static __device__ __forceinline__ float weight(const void* weights, std::uint32_t width, std::uint32_t row, std::uint32_t feature) {
        return load_weight<Kind>(weights, width, row, feature);
    }
    static __device__ __forceinline__ Output finish(float sum) { return sum; }
};

// The rows kernels' scalar gate tree adds in the operand order of the serial scalar_projection_kernel
// (core/gemv_tree.inc), so a row with two NaN partials keeps the serial NaN payload bit for bit.
// Default ON (allin53 keeps the serial operand order bit for bit); explicit 0 selects the plain tree for an A/B.
bool shared_gate_serial_order() {
    static const bool enabled = envcfg::flag("STRIX_HIP_SHARED_GATE_SERIAL_ORDER", true, EnvFlagMatch::exact);
    return enabled;
}

__device__ __forceinline__ float shared_gate_tree(float* scratch, float sum, bool serial_order) {
    using namespace ::strix::core::ordered_reduce;
    return serial_order ? tree_to_lane0<kThreads, AddOrder::upper_src0>(scratch, sum, threadIdx.x)
                        : tree_to_lane0<kThreads>(scratch, sum, threadIdx.x);
}
__global__ void gated_activation_kernel(
    float* workspace,
    std::uint32_t intermediate_size,
    const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    const auto index =
        static_cast<std::uint32_t>(
            blockIdx.x) *
            blockDim.x +
        threadIdx.x;
    if (index >= intermediate_size) {
        return;
    }
    const float gate =
        workspace[index];
    const float up =
        workspace[
            intermediate_size +
            index];
    workspace[index] =
        (gate /
         (1.0F + expf(-gate))) *
        up;
}

template <
    typename Input,
    WeightKind Kind>
__global__ void scalar_projection_kernel(
    const Input* input,
    const void* weights,
    std::uint32_t input_width,
    float* output,
    const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    __shared__ float scratch[kThreads];
#define GEMV_TREE_THREADS kThreads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH input_width
#define GEMV_TREE_ACTIVATION(feature) load_activation(&input[feature])
#define GEMV_TREE_WEIGHT(feature) load_weight<Kind>(weights, input_width, 0, feature)
#include "core/gemv_tree.inc"
    if (threadIdx.x == 0) {
        *output =
            1.0F /
            (1.0F +
             expf(-scratch[0]));
    }
}

// The same sequential feature chain for a physical or virtual leaf. One CTA per row is latency bound, so each chunk
// issues its loads before the first FMA and accumulates them in feature order (core/strided_ahead.hpp: the plain
// loop's terms and order; hidden 2048 = one chunk of eight per leaf).
using SharedGateChunks = core::ahead::StridedChunks<8U, kThreads>;
__device__ __forceinline__ float shared_gate_leaf(const std::uint16_t* input, const void* scalar_weights,
    std::uint32_t input_width, std::uint32_t leaf) {
    float sum = 0.0F;
    for (std::uint32_t first = leaf; first < input_width; first += SharedGateChunks::step) {
        float activation[SharedGateChunks::count];
        float weight[SharedGateChunks::count];
#pragma unroll
        for (std::uint32_t k = 0; k < SharedGateChunks::count; ++k) {
            const auto feature = SharedGateChunks::loaded(first, k, input_width);
            activation[k] = load_activation(&input[feature]);
            weight[k] = load_weight<WeightKind::f32>(scalar_weights, input_width, 0, feature);
        }
#pragma unroll
        for (std::uint32_t k = 0; k < SharedGateChunks::count; ++k)
            if (SharedGateChunks::valid(first, k, input_width)) sum += activation[k] * weight[k];
    }
    return sum;
}

// The activation of window row blockIdx.y (gate[i] := silu(gate[i]) * up[i]).
__device__ __forceinline__ float* rows_shared_activation_row(
    std::uint64_t workspace_base, std::uint64_t workspace_stride, std::uint32_t intermediate_size) {
    auto* workspace = reinterpret_cast<float*>(workspace_base + blockIdx.y * workspace_stride);
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < intermediate_size) {
        const float gate = workspace[index];
        const float up = workspace[intermediate_size + index];
        workspace[index] = (gate / (1.0F + expf(-gate))) * up;
    }
    return workspace;
}

// Window rows: activation and F32 scalar gate of every row in one launch
// (blockIdx.y = row). Block 0 of a row writes the scalar into up[0] only after
// its own activation consumed up[0]; both keep the per-row kernels' arithmetic.
__global__ void __launch_bounds__(kThreads) rows_shared_activation_scalar_kernel(
    std::uint64_t workspace_base, std::uint64_t workspace_stride, std::uint64_t input_base,
    std::uint64_t input_stride, const void* scalar_weights, std::uint32_t intermediate_size,
    std::uint32_t input_width, bool serial_order) {
    __shared__ float scratch[kThreads];
    auto* workspace = rows_shared_activation_row(workspace_base, workspace_stride, intermediate_size);
    if (blockIdx.x != 0) return;
    const auto* input = reinterpret_cast<const std::uint16_t*>(input_base + blockIdx.y * input_stride);
    // The leaf's sequential feature chain with its loads in flight (one CTA per row is latency bound).
    const float sum = shared_gate_leaf(input, scalar_weights, input_width, static_cast<std::uint32_t>(threadIdx.x));
    // The scratch halving tree, levels 16..1 in wave 0 registers (same pairing and bits, 3 barriers instead of 9).
    const float dot = shared_gate_tree(scratch, sum, serial_order);
    if (threadIdx.x == 0) workspace[intermediate_size] = 1.0F / (1.0F + expf(-dot));
}

// Window rows whose shared gate came from the router (STRIX_ROUTER_SHARED_GATE: an extra router output row
// per window row): the activation alone; the down epilogue reads each row's router slot instead of up[0].
__global__ void __launch_bounds__(kThreads) rows_shared_activation_kernel(
    std::uint64_t workspace_base, std::uint64_t workspace_stride, std::uint32_t intermediate_size) {
    (void)rows_shared_activation_row(workspace_base, workspace_stride, intermediate_size);
}

// Cohort rows: the same activation and scalar gate as rows_shared_activation_scalar_kernel for rows that are not
// one strided run (the sessions of a cohort), through per-row addresses: one launch for every session's rows.
struct SharedActivationRowsSite {
    std::uint64_t workspace[32];
    std::uint64_t input[32];
};
__global__ void __launch_bounds__(kThreads) rows_shared_activation_scalar_site_kernel(
    SharedActivationRowsSite site, const void* scalar_weights, std::uint32_t intermediate_size,
    std::uint32_t input_width, bool serial_order) {
    __shared__ float scratch[kThreads];
    auto* workspace = reinterpret_cast<float*>(site.workspace[blockIdx.y]);
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < intermediate_size) {
        const float gate = workspace[index];
        const float up = workspace[intermediate_size + index];
        workspace[index] = (gate / (1.0F + expf(-gate))) * up;
    }
    if (blockIdx.x != 0) return;
    const auto* input = reinterpret_cast<const std::uint16_t*>(site.input[blockIdx.y]);
    // The leaf's sequential feature chain with its loads in flight (one CTA per row is latency bound).
    const float sum = shared_gate_leaf(input, scalar_weights, input_width, static_cast<std::uint32_t>(threadIdx.x));
    // The scratch halving tree, levels 16..1 in wave 0 registers (same pairing and bits, 3 barriers instead of 9).
    const float dot = shared_gate_tree(scratch, sum, serial_order);
    if (threadIdx.x == 0) workspace[intermediate_size] = 1.0F / (1.0F + expf(-dot));
}

__device__ __forceinline__ void shared_gate_dot(float* workspace, const std::uint16_t* input, const void* scalar_weights,
    std::uint32_t intermediate_size, std::uint32_t input_width, float* scratch, bool serial_order) {
    const float sum = shared_gate_leaf(input, scalar_weights, input_width, threadIdx.x);
    const float dot = shared_gate_tree(scratch, sum, serial_order);
    if (threadIdx.x == 0) workspace[intermediate_size] = 1.0F / (1.0F + expf(-dot));
}
// Paired route (core/glu_pair.hpp): the gate|up epilogue already wrote act16, only the shared gate remains (one CTA per row).
__global__ void __launch_bounds__(kThreads) rows_shared_gate_dot_kernel(std::uint64_t workspace_base,
    std::uint64_t workspace_stride, std::uint64_t input_base, std::uint64_t input_stride, const void* scalar_weights,
    std::uint32_t intermediate_size, std::uint32_t input_width, bool serial_order) {
    __shared__ float scratch[kThreads];
    shared_gate_dot(reinterpret_cast<float*>(workspace_base + blockIdx.y * workspace_stride),
        reinterpret_cast<const std::uint16_t*>(input_base + blockIdx.y * input_stride), scalar_weights, intermediate_size,
        input_width, scratch, serial_order);
}

// One wave owns one row. Registers pair the virtual leaves at distances
// 128, 64 and 32. The shared ordered reduction then runs levels 16..1.
constexpr unsigned kSharedGateRowsPerBlock = 4U;
__global__ void __launch_bounds__(32U * kSharedGateRowsPerBlock) rows_shared_gate_wave_kernel(
    std::uint64_t workspace_base, std::uint64_t workspace_stride, std::uint64_t input_base,
    std::uint64_t input_stride, const void* scalar_weights, std::uint32_t intermediate_size,
    std::uint32_t input_width, std::uint32_t rows) {
    using namespace core::ordered_reduce;
    static_assert(kThreads == 256U);
    const unsigned row = blockIdx.x * kSharedGateRowsPerBlock + threadIdx.x / 32U;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32U;
    const auto* input = reinterpret_cast<const std::uint16_t*>(input_base + row * input_stride);
    float partial[kThreads / 32U];
#pragma unroll
    for (unsigned group = 0; group < kThreads / 32U; ++group)
        partial[group] = shared_gate_leaf(input, scalar_weights, input_width, lane + group * 32U);
#pragma unroll
    for (unsigned distance = kThreads / 64U; distance; distance /= 2U) {
#pragma unroll
        for (unsigned group = 0; group < distance; ++group)
            partial[group] = add<AddOrder::upper_src0>(partial[group], partial[group + distance]);
    }
    const float dot = wave0_levels<AddOrder::upper_src0>(partial[0]);
    if (lane == 0U) {
        auto* workspace = reinterpret_cast<float*>(workspace_base + row * workspace_stride);
        workspace[intermediate_size] = 1.0F / (1.0F + expf(-dot));
    }
}

// Opt-in producer for the tiled prefix (every row it covers feeds the kPre down from FP16): FP16 activation plus the
// scalar's 256-leaf tree. The FP32 activation has no reader on these rows and is not written (tail rows keep the
// complete activation kernel).
__global__ void __launch_bounds__(kThreads) rows_shared_activation_scalar_pre_kernel(
    std::uint64_t workspace_base, std::uint64_t workspace_stride, std::uint64_t input_base,
    std::uint64_t input_stride, const void* scalar_weights, std::uint32_t intermediate_size,
    std::uint32_t input_width, _Float16* a16, std::uint32_t pre_rows, unsigned* overflow, bool serial_order) {
    __shared__ float scratch[kThreads];
    auto* workspace = reinterpret_cast<float*>(workspace_base + blockIdx.y * workspace_stride);
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < intermediate_size) {
        const float gate = workspace[index];
        const float up = workspace[intermediate_size + index];
        // The product as one v_mul_f32: without an FP32 store, LLVM would fold it with the FP16 cast into one
        // v_fma_mixlo_f16 (a single rounding, 1-ulp different from the FP32 activation's RNE FP16).
        const float act = core::glu_pair::act(gate, up);
        if (blockIdx.y < pre_rows) {
            a16[blockIdx.y * q8_rows::tiled::scratch_pitch(intermediate_size) + index] = static_cast<_Float16>(act);
            unsigned bad = isfinite(act) && !(fabsf(act) <= 65504.0F);
            // One increment per aligned eight features, as the tiled FP32 staging (not per rounded infinity).
            for (unsigned offset = 4U; offset; offset >>= 1U) bad |= __shfl_down(bad, offset, 8);
            if ((threadIdx.x & 7U) == 0U && bad) atomicAdd(overflow, 1U);
        }
    }
    if (blockIdx.x != 0) return;
    shared_gate_dot(workspace, reinterpret_cast<const std::uint16_t*>(input_base + blockIdx.y * input_stride), scalar_weights,
        intermediate_size, input_width, scratch, serial_order);
}

template <
    typename Output,
    WeightKind Kind>
__global__ void down_projection_kernel(
    const float* intermediate,
    const float* shared_gate,
    const void* weights,
    std::uint32_t intermediate_size,
    std::uint32_t hidden_size,
    Output* output,
    const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    const auto out =
        static_cast<std::uint32_t>(
            blockIdx.x);
    if (out >= hidden_size) {
        return;
    }

    __shared__ float scratch[kThreads];
#define GEMV_TREE_THREADS kThreads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH intermediate_size
#define GEMV_TREE_ACTIVATION(feature) intermediate[feature]
#define GEMV_TREE_WEIGHT(feature) load_weight<Kind>(weights, intermediate_size, out, feature)
#include "core/gemv_tree.inc"
    if (threadIdx.x == 0) {
        store_activation(
            &output[out],
            scratch[0] *
                *shared_gate);
    }
}

// Exact virtual T256 leaves. New kernels alone use this helper; all legacy
// device functions remain literal. Compiler contraction and denormal modes are
// inherited from this same translation unit and require linked ISA qualification.
// The legacy LDS tree emits upper/partner as v_add_f32 src0 and lower/self as
// src1. Commuting them preserves finite sums but can select a different NaN
// payload. Keep that actual operand order in every new virtual-tree addition.
__device__ __forceinline__ float shared_q8_legacy_tree_add(float lower, float upper) {
    float result;
    asm volatile("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(upper), "v"(lower));
    return result;
}

// HoistChunks=N (N>0, Prefetch only, caller guarantees width==256*N): all N chunks'
// activation/code/scale loads are issued before the first FMA, so one DRAM round trip
// covers the row instead of one per chunk. Per-partial FMA order (chunk 0..N-1, same
// expression load*(scale*code)) and the reduction tree are unchanged: bitwise identical.
template<typename Input,bool Prefetch,unsigned HoistChunks=0U>
__device__ __forceinline__ float shared_q8_virtual256_dot(const Input* input,const void* weights,std::uint32_t width,std::uint32_t row){
    const unsigned lane=threadIdx.x&31U;float partial[8]{};
    const auto* blocks=static_cast<const Q8Block*>(weights)+static_cast<std::uint64_t>(row)*(width/32U);
    if constexpr(Prefetch&&HoistChunks>0U){
        Input values[HoistChunks][8];std::int8_t codes[HoistChunks][8];float scale[HoistChunks];
#pragma unroll
        for(unsigned c=0;c<HoistChunks;++c){const auto feature=static_cast<std::uint32_t>(c*256U+8U*lane);const auto& block=blocks[feature/32U];
#pragma unroll
            for(unsigned local=0;local<8;++local){values[c][local]=input[feature+local];codes[c][local]=block.values[feature%32U+local];}
            scale[c]=__half2float(block.scale);}
#pragma unroll
        for(unsigned c=0;c<HoistChunks;++c)
#pragma unroll
            for(unsigned local=0;local<8;++local)partial[local]+=load_activation(&values[c][local])*(scale[c]*static_cast<float>(codes[c][local]));
    }else{
    for(std::uint64_t chunk=0;chunk<width;chunk+=256U){
        if constexpr(Prefetch){const auto base=chunk+8U*lane;if(base<width){const auto feature=static_cast<std::uint32_t>(base);const auto& block=blocks[feature/32U];Input values[8];std::int8_t codes[8];
#pragma unroll
            for(unsigned local=0;local<8;++local){values[local]=input[feature+local];codes[local]=block.values[feature%32U+local];}
            const float scale=__half2float(block.scale);
#pragma unroll
            for(unsigned local=0;local<8;++local)partial[local]+=load_activation(&values[local])*(scale*static_cast<float>(codes[local]));
        }}else{
#pragma unroll
            for(unsigned local=0;local<8;++local){const auto feature=chunk+8U*lane+local;if(feature<width)partial[local]+=load_activation(&input[feature])*load_weight<WeightKind::q8_0>(weights,width,row,static_cast<std::uint32_t>(feature));}
        }
    }
    }
#pragma unroll
    for(unsigned distance=16;distance>0;distance/=2){
#pragma unroll
        for(unsigned local=0;local<8;++local){const float partner=strix::hip_wave32_dpp::down_tree32(partial[local],distance);if(lane<distance)partial[local]=shared_q8_legacy_tree_add(partial[local],partner);}
    }
    if(lane==0){partial[0]=shared_q8_legacy_tree_add(partial[0],partial[4]);partial[1]=shared_q8_legacy_tree_add(partial[1],partial[5]);partial[2]=shared_q8_legacy_tree_add(partial[2],partial[6]);partial[3]=shared_q8_legacy_tree_add(partial[3],partial[7]);partial[0]=shared_q8_legacy_tree_add(partial[0],partial[2]);partial[1]=shared_q8_legacy_tree_add(partial[1],partial[3]);partial[0]=shared_q8_legacy_tree_add(partial[0],partial[1]);}
    return partial[0];
}
// S1 identity (SplitRows trait and RowsPerBlock policy), bitwise by construction:
// every output row is owned by exactly one 32-lane wave (row = block*R + tid/32)
// and computed by shared_q8_virtual256_dot alone: lane l reads features
// chunk+8l..+7 of that row, accumulates partial[0..7] in the same order, then the
// same DPP down_tree32 + legacy tree. Nothing in that chain reads blockIdx,
// blockDim or another wave, so neither R nor the gate/up split can change a bit.
// SplitRows: rows [0,split) use `weights` row r, rows [split,outputs) use
// `weights_hi` row r-split; output[row] is stored at the same global index that
// the two separate launches (output=gate, output=gate+split=up) would write.
// The branch is wave-uniform (one row per wave). Probe:
// hip_shared_fused_gateup_identity_probe (old two-launch R8 vs fused/policy).
template<typename Input,bool Prefetch,unsigned RowsPerBlock,bool SplitRows=false,unsigned HoistChunks=0U>
__global__ void shared_q8_virtual_projection_kernel(const Input* input,const void* weights,std::uint32_t width,std::uint32_t outputs,float* output,const void* weights_hi=nullptr,std::uint32_t split=0U){
    const auto row=static_cast<std::uint32_t>(blockIdx.x)*RowsPerBlock+threadIdx.x/32U;if(row>=outputs)return;
    const void* row_weights=weights;std::uint32_t weight_row=row;
    if constexpr(SplitRows){if(row>=split){row_weights=weights_hi;weight_row=row-split;}}else{(void)weights_hi;(void)split;}
    const float sum=shared_q8_virtual256_dot<Input,Prefetch,HoistChunks>(input,row_weights,width,weight_row);if((threadIdx.x&31U)==0)output[row]=sum;
}
template<typename Output,bool Prefetch,unsigned RowsPerBlock,bool Paired=false,bool SplitOne=false,unsigned HoistChunks=0U>
__global__ void shared_q8_virtual_down_kernel(const float* input,const float* shared_gate,const void* weights,std::uint32_t width,std::uint32_t outputs,Output* output){
    const auto store = [=](unsigned row, float sum) {
        // Match the legacy emitted multiply: gate src0, reduction src1.
        // Both operands may be NaNs, so commuting them can change payload bits.
        float gated;
        asm volatile("v_mul_f32 %0, %1, %2" : "=v"(gated) : "v"(*shared_gate), "v"(sum));
        store_activation(&output[row],gated);
    };
    if constexpr (Paired || SplitOne) {
        namespace c1 = core::q8_c1;
        const auto decode = [](const float* value) { return load_activation(value); };
        const auto add = [](float lower, float upper) { return shared_q8_legacy_tree_add(lower, upper); };
        if constexpr (SplitOne) {
            static_assert(Prefetch && RowsPerBlock == c1::split_waves && !Paired);
            c1::split_one(input, weights, width, decode, add, store);
        } else {
            c1::paired_rows<RowsPerBlock>(input, weights, width, outputs, decode, add, store);
        }
    } else {
        const auto row=static_cast<std::uint32_t>(blockIdx.x)*RowsPerBlock+threadIdx.x/32U;if(row>=outputs)return;
        const float sum=shared_q8_virtual256_dot<float,Prefetch,HoistChunks>(input,weights,width,row);
        if((threadIdx.x&31U)==0) store(row, sum);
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
    std::uint32_t tensor_index) {
    if (context.resources == nullptr ||
        context.resources->model_manifest ==
            nullptr) {
        throw std::invalid_argument(
            "HIP shared expert requires model manifest");
    }
    if (tensor_index >=
        context.resources->
            model_manifest->
            tensors.size()) {
        throw std::out_of_range(
            "shared-expert tensor index exceeds manifest");
    }
    return TensorPair{
        &context.resources->
            model_manifest->
            tensors[tensor_index],
        &resolve_dispatch_tensor(
            context,
            tensor_index),
    };
}

struct SharedTensors {
    TensorPair gate;
    TensorPair up;
    TensorPair down;
    TensorPair shared_gate;
};

SharedTensors identify_tensors(
    const ExecutionDispatchContext& context,
    const ExecutionTensorAccess& access,
    const HipSharedExpertLauncherConfig& config) {
    if(const auto* cached=context.prepared_tensor_views) {
        if(!context.resources) throw std::invalid_argument("prepared shared roles require retained resources");
        cached->validate_stage_scope(context.resources->distributed_stage,context.step_id);
        cached->validate_source_handles(context.resources->model_manifest,context.resources->model_weights,context.resources->tensor_access);
        const auto& roles=cached->shared_roles(context.execution_identity,context.step_id,config.hidden_size,config.intermediate_size);
        return {tensor_pair(context,roles.gate),tensor_pair(context,roles.up),tensor_pair(context,roles.down),tensor_pair(context,roles.shared_gate)};
    }
    SharedTensors result;
    std::uint32_t gate_matches = 0;
    std::uint32_t up_matches = 0;
    std::uint32_t down_matches = 0;
    std::uint32_t scalar_matches = 0;

    for (const auto index :
         access.tensor_indices) {
        const auto pair =
            tensor_pair(
                context,
                index);
        const auto& tensor =
            *pair.manifest;
        if (tensor.role !=
            TensorRole::dense_projection) {
            continue;
        }

        const bool scalar_geometry =
            tensor.dimensions.size() >= 1 &&
            tensor.dimensions[0] ==
                config.hidden_size &&
            (tensor.dimensions.size() == 1 ||
             (tensor.dimensions.size() >= 2 &&
              tensor.dimensions[1] == 1));
        if (scalar_geometry &&
            (contains(
                 tensor.name,
                 "gate_inp") ||
             contains(
                 tensor.name,
                 "shared_expert_gate") ||
             contains(
                 tensor.name,
                 "shexp_gate_inp"))) {
            result.shared_gate = pair;
            ++scalar_matches;
            continue;
        }

        if (tensor.dimensions.size() < 2) {
            continue;
        }

        if (tensor.dimensions[0] ==
                config.intermediate_size &&
            tensor.dimensions[1] ==
                config.hidden_size &&
            contains(
                tensor.name,
                "down")) {
            result.down = pair;
            ++down_matches;
            continue;
        }

        if (tensor.dimensions[0] ==
                config.hidden_size &&
            tensor.dimensions[1] ==
                config.intermediate_size) {
            if (contains(
                    tensor.name,
                    "up")) {
                result.up = pair;
                ++up_matches;
                continue;
            }
            if (contains(
                    tensor.name,
                    "gate")) {
                result.gate = pair;
                ++gate_matches;
                continue;
            }
        }
    }

    if (gate_matches != 1 ||
        up_matches != 1 ||
        down_matches != 1 ||
        scalar_matches != 1) {
        throw std::invalid_argument(
            "shared-expert tensor family is missing or ambiguous");
    }
    return result;
}

void validate_tensor(
    const TensorPair& pair,
    std::uint32_t input,
    std::uint64_t output,
    const char* name) {
    if (pair.manifest == nullptr ||
        pair.runtime == nullptr) {
        throw std::invalid_argument(
            std::string(name) +
            " tensor is missing");
    }
    if (!runtime_tensor_gpu_visible(pair.runtime->storage) ||
        pair.runtime->address == 0) {
        throw std::invalid_argument(
            std::string(name) +
            " tensor is not GPU-visible");
    }
    const auto kind =
        weight_kind(
            pair.manifest->ggml_type);
    const auto required =
        required_weight_bytes(
            kind,
            input,
            output);
    if (pair.runtime->bytes <
        required) {
        throw std::invalid_argument(
            std::string(name) +
            " tensor binding is undersized");
    }
}

// One-row q8_rows sites over a registered Q6P32 copy (bitwise the R1 prefetch8 kernels);
// false when the weights have none.
bool shared_q6_r1_gate_up(const std::uint16_t* input, const void* weights, std::uint32_t width, std::uint32_t outputs,
    float* output, hipStream_t stream);
bool shared_q6_r1_down(const float* input, const float* gate, const void* weights, std::uint32_t width,
    std::uint32_t outputs, std::uint16_t* output, hipStream_t stream);

// S1 switch: fused gate+up launch and the down rows-per-block policy. Default ON;
// STRIX_SHARED_FUSED_GATEUP=0 restores the two R=8 gate/up launches and R=8 down.
bool shared_fused_gate_up_enabled(){static const bool on=env_flag_default_on("STRIX_SHARED_FUSED_GATEUP");return on;}

// STRIX_SHARED_Q8_HOIST=0 restores the per-chunk loop (loads inside the chunk loop).
// Default ON: K=512/2048 rows issue all chunk loads before the first FMA (bitwise identical).
bool shared_q8_hoist_enabled(){static const bool on=strix::envcfg::flag("STRIX_SHARED_Q8_HOIST",true);return on;}
template<typename Input,bool SplitRows,unsigned H>
void launch_virtual_projection_rows_h(std::uint32_t rows,const Input* input,const void* weights,std::uint32_t width,std::uint32_t outputs,float* output,const void* weights_hi,std::uint32_t split,hipStream_t stream){
    const dim3 grid(shared_expert_fused::blocks_for(outputs,rows));
    switch(rows){
    case 8U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<Input,true,8,SplitRows,H>),grid,dim3(256),0,stream,input,weights,width,outputs,output,weights_hi,split); break;
    case 4U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<Input,true,4,SplitRows,H>),grid,dim3(128),0,stream,input,weights,width,outputs,output,weights_hi,split); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<Input,true,2,SplitRows,H>),grid,dim3(64),0,stream,input,weights,width,outputs,output,weights_hi,split); break;
    default: throw std::logic_error("shared fused projection rows invalid");
    }
    check_hip(hipGetLastError(),"HIP shared fused gate/up launch");
}
template<typename Output,unsigned H>
void launch_virtual_down_rows_h(std::uint32_t rows,const float* input,const float* gate,const void* weights,std::uint32_t width,std::uint32_t outputs,Output* output,hipStream_t stream){
    const dim3 grid(shared_expert_fused::blocks_for(outputs,rows));
    switch(rows){
    case 8U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<Output,true,8,false,false,H>),grid,dim3(256),0,stream,input,gate,weights,width,outputs,output); break;
    case 4U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<Output,true,4,false,false,H>),grid,dim3(128),0,stream,input,gate,weights,width,outputs,output); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<Output,true,2,false,false,H>),grid,dim3(64),0,stream,input,gate,weights,width,outputs,output); break;
    default: throw std::logic_error("shared down rows invalid");
    }
    check_hip(hipGetLastError(),"HIP shared prefetch down launch");
}
template<typename Input,bool SplitRows>
void launch_virtual_projection_rows(std::uint32_t rows,const Input* input,const void* weights,std::uint32_t width,std::uint32_t outputs,float* output,const void* weights_hi,std::uint32_t split,hipStream_t stream){
    if(shared_q8_hoist_enabled()){
        if(width==2048U){launch_virtual_projection_rows_h<Input,SplitRows,8U>(rows,input,weights,width,outputs,output,weights_hi,split,stream);return;}
        if(width==512U){launch_virtual_projection_rows_h<Input,SplitRows,2U>(rows,input,weights,width,outputs,output,weights_hi,split,stream);return;}
    }
    launch_virtual_projection_rows_h<Input,SplitRows,0U>(rows,input,weights,width,outputs,output,weights_hi,split,stream);
}
template<typename Output>
void launch_virtual_down_rows(std::uint32_t rows,const float* input,const float* gate,const void* weights,std::uint32_t width,std::uint32_t outputs,Output* output,hipStream_t stream,bool allow_candidate=true){
    namespace c1 = core::q8_c1;
    if (allow_candidate && c1::shared_down_enabled() && c1::wide_rows(width, reinterpret_cast<std::uintptr_t>(weights)) &&
        reinterpret_cast<std::uintptr_t>(input) % 16U == 0U) {
        constexpr unsigned waves = 4U;
        if (outputs == 1U) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<Output,true,c1::split_waves,false,true>),
                dim3(1U),dim3(c1::lanes*c1::split_waves),0,stream,input,gate,weights,width,outputs,output);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<Output,true,waves,true>),
                dim3(c1::blocks_for(outputs,waves*c1::rows_per_wave)),dim3(c1::lanes*waves),0,stream,input,gate,weights,width,outputs,output);
        }
        check_hip(hipGetLastError(),"HIP shared C1 Q8 down launch");
        return;
    }
    if(shared_q8_hoist_enabled()){
        if(width==512U){launch_virtual_down_rows_h<Output,2U>(rows,input,gate,weights,width,outputs,output,stream);return;}
        if(width==2048U){launch_virtual_down_rows_h<Output,8U>(rows,input,gate,weights,width,outputs,output,stream);return;}
    }
    launch_virtual_down_rows_h<Output,0U>(rows,input,gate,weights,width,outputs,output,stream);
}

template <typename Input>
void launch_projection_by_kind(
    WeightKind kind,
    const Input* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    float* output,bool prefetch=false,shared_expert_prefetch::RuntimeDispatchStats* stats=nullptr) {
    if constexpr (std::is_same_v<Input, std::uint16_t>)
        if(prefetch && kind==WeightKind::q8_0 && input_width%32U==0 &&
           shared_q6_r1_gate_up(input,reinterpret_cast<const void*>(weights.address),input_width,output_width,output,hip_execution_stream())){
            if(stats)stats->dispatched_projections.fetch_add(1,std::memory_order_relaxed);
            return;
        }
    if(prefetch && kind==WeightKind::q8_0 && input_width%32U==0){STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<Input,true,8>),dim3(output_width/8U+(output_width%8U!=0U)),dim3(256),0,hip_execution_stream(),input,reinterpret_cast<const void*>(weights.address),input_width,output_width,output);check_hip(hipGetLastError(),"HIP shared prefetch8 gate/up launch");if(stats)stats->dispatched_projections.fetch_add(1,std::memory_order_relaxed);return;}
#define STRIX_LAUNCH_CASE(kind_name)     STRIX_HIP_LAUNCH_GGL(Rdna3Layout,          HIP_KERNEL_NAME(             core::gemv_tree::rows_kernel<ProjectionToFp32<Input, WeightKind::kind_name>>),         dim3(output_width),         dim3(kThreads),         0, hip_execution_stream(),         input,         reinterpret_cast<const void*>(weights.address),         input_width,         output_width,         output)
    switch (kind) {
    case WeightKind::f32: STRIX_LAUNCH_CASE(f32); break;
    case WeightKind::f16: STRIX_LAUNCH_CASE(f16); break;
    case WeightKind::bf16: STRIX_LAUNCH_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_LAUNCH_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_LAUNCH_CASE(iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_LAUNCH_CASE(iq4_xs); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_LAUNCH_CASE(k); break;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_LAUNCH_CASE
    check_hip(
        hipGetLastError(),
        "HIP shared-expert projection launch");
}

template <typename Input>
void launch_scalar_by_kind(
    WeightKind kind,
    const Input* input,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    float* output) {
#define STRIX_SCALAR_CASE(kind_name)     STRIX_HIP_LAUNCH_GGL(Rdna3Layout,          HIP_KERNEL_NAME(             scalar_projection_kernel<                 Input, WeightKind::kind_name>),         dim3(1), dim3(kThreads), 0, hip_execution_stream(),         input,         reinterpret_cast<const void*>(weights.address),         input_width, output, nullptr)
    switch (kind) {
    case WeightKind::f32: STRIX_SCALAR_CASE(f32); break;
    case WeightKind::f16: STRIX_SCALAR_CASE(f16); break;
    case WeightKind::bf16: STRIX_SCALAR_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_SCALAR_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_SCALAR_CASE(iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_SCALAR_CASE(iq4_xs); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_SCALAR_CASE(k); break;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_SCALAR_CASE
    check_hip(
        hipGetLastError(),
        "HIP shared-expert gate launch");
}

template <typename Output>
void launch_down_by_kind(
    WeightKind kind,
    const float* intermediate,
    const float* shared_gate,
    const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size,
    std::uint32_t hidden_size,
    Output* output,bool prefetch=false,shared_expert_prefetch::RuntimeDispatchStats* stats=nullptr) {
    if constexpr (std::is_same_v<Output, std::uint16_t>)
        if(prefetch && kind==WeightKind::q8_0 && intermediate_size%32U==0 &&
           shared_q6_r1_down(intermediate,shared_gate,reinterpret_cast<const void*>(weights.address),intermediate_size,hidden_size,output,
               hip_execution_stream())){
            if(stats)stats->dispatched_projections.fetch_add(1,std::memory_order_relaxed);
            return;
        }
    if(prefetch && kind==WeightKind::q8_0 && intermediate_size%32U==0){launch_virtual_down_rows<Output>(shared_fused_gate_up_enabled()?shared_expert_fused::rows_per_block(hidden_size):8U,intermediate,shared_gate,reinterpret_cast<const void*>(weights.address),intermediate_size,hidden_size,output,hip_execution_stream());if(stats)stats->dispatched_projections.fetch_add(1,std::memory_order_relaxed);return;}
#define STRIX_DOWN_CASE(kind_name)     STRIX_HIP_LAUNCH_GGL(Rdna3Layout,          HIP_KERNEL_NAME(             down_projection_kernel<                 Output, WeightKind::kind_name>),         dim3(hidden_size),         dim3(kThreads),         0, hip_execution_stream(),         intermediate,         shared_gate,         reinterpret_cast<const void*>(weights.address),         intermediate_size,         hidden_size,         output,         nullptr)
    switch (kind) {
    case WeightKind::f32: STRIX_DOWN_CASE(f32); break;
    case WeightKind::f16: STRIX_DOWN_CASE(f16); break;
    case WeightKind::bf16: STRIX_DOWN_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_DOWN_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_DOWN_CASE(iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_DOWN_CASE(iq4_xs); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_DOWN_CASE(k); break;
    STRIX_GGML_KINDS_K(STRIX_GGML_KIND_CASE) STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_DOWN_CASE
    check_hip(
        hipGetLastError(),
        "HIP shared-expert down launch");
}

// Dense A8 R1 projections (defined with the rows sites below).
void launch_shared_dense_a8_gate_up(const SharedTensors& tensors, const std::uint16_t* hidden, float* workspace,
    std::uint32_t hidden_size, std::uint32_t intermediate_size, hipStream_t stream);
void launch_shared_dense_a8_down(const SharedTensors& tensors, const float* intermediate, const float* shared_gate,
    std::uint16_t* output, std::uint32_t hidden_size, std::uint32_t intermediate_size, hipStream_t stream);

template <typename Storage>
void launch_typed(
    const HipSharedExpertLauncherConfig& config,
    const ExecutionBufferAddress& input,
    const ExecutionBufferAddress& output,
    const ExecutionBufferAddress& temporary,
    const SharedTensors& tensors, const float* routed_gate) {
    auto* workspace =
        reinterpret_cast<float*>(
            temporary.address);
    auto* gate =
        workspace;
    auto* up =
        workspace +
        config.intermediate_size;
    const float* shared_gate = routed_gate ? routed_gate : up;

    const auto* hidden =
        reinterpret_cast<const Storage*>(
            input.address);

    // Dense A8: gate and up (both Q8_0) in one launch, down after the activation.
    const bool dense = config.dense_a8_projections;
    if constexpr (std::is_same_v<Storage, std::uint16_t>) {
        if (dense) {
            if (!q8_rows::dense_a8_type(tensors.gate.manifest->ggml_type) || !q8_rows::dense_a8_type(tensors.up.manifest->ggml_type) ||
                !q8_rows::dense_a8_type(tensors.down.manifest->ggml_type))
                throw std::invalid_argument("HIP shared-expert dense A8 requires Q8_0 (or GSQ dense) gate, up and down");
            launch_shared_dense_a8_gate_up(tensors, hidden, workspace, config.hidden_size, config.intermediate_size,
                hip_execution_stream());
        }
    } else if (dense) throw std::invalid_argument("HIP shared-expert dense A8 requires BF16 activations");

    // S1: gate and up rows in one launch over 2*I rows (up = gate + I in workspace).
    bool fused_gate_up = false;
    if (!dense) {
        const bool gate_q8 = config.prefetch_q8 && weight_kind(tensors.gate.manifest->ggml_type) == WeightKind::q8_0 &&
            shared_expert_prefetch::eligible(*tensors.gate.manifest);
        const bool up_q8 = config.prefetch_q8 && weight_kind(tensors.up.manifest->ggml_type) == WeightKind::q8_0 &&
            shared_expert_prefetch::eligible(*tensors.up.manifest);
        bool q6 = false;
        if constexpr (std::is_same_v<Storage, std::uint16_t>)
            q6 = q6p::single_row_copy(reinterpret_cast<const void*>(tensors.gate.runtime->address), config.hidden_size, config.intermediate_size) ||
                q6p::single_row_copy(reinterpret_cast<const void*>(tensors.up.runtime->address), config.hidden_size, config.intermediate_size);
        fused_gate_up = shared_expert_fused::fused_gate_up_eligible(shared_fused_gate_up_enabled(), gate_q8, up_q8, q6,
            config.hidden_size, config.intermediate_size);
        if (fused_gate_up) {
            const auto rows = 2U * config.intermediate_size;
            launch_virtual_projection_rows<Storage, true>(shared_expert_fused::rows_per_block(rows), hidden,
                reinterpret_cast<const void*>(tensors.gate.runtime->address), config.hidden_size, rows, gate,
                reinterpret_cast<const void*>(tensors.up.runtime->address), config.intermediate_size, hip_execution_stream());
            if (config.prefetch_stats) config.prefetch_stats->dispatched_projections.fetch_add(2, std::memory_order_relaxed);
        }
    }
    if (!dense && !fused_gate_up) launch_projection_by_kind(
        weight_kind(
            tensors.gate.manifest->
                ggml_type),
        hidden,
        *tensors.gate.runtime,
        config.hidden_size,
        config.intermediate_size,
        gate,config.prefetch_q8 && shared_expert_prefetch::eligible(*tensors.gate.manifest),config.prefetch_stats.get());

    if (!dense && !fused_gate_up) launch_projection_by_kind(
        weight_kind(
            tensors.up.manifest->
                ggml_type),
        hidden,
        *tensors.up.runtime,
        config.hidden_size,
        config.intermediate_size,
        up,config.prefetch_q8 && shared_expert_prefetch::eligible(*tensors.up.manifest),config.prefetch_stats.get());

    const auto blocks =
        (config.intermediate_size +
         kThreads - 1U) /
        kThreads;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
        gated_activation_kernel,
        dim3(blocks),
        dim3(kThreads),
        0, hip_execution_stream(),
        workspace,
        config.intermediate_size, nullptr);
    check_hip(
        hipGetLastError(),
        "HIP shared-expert activation launch");

    if (!routed_gate)
        launch_scalar_by_kind(weight_kind(tensors.shared_gate.manifest->ggml_type), hidden,
            *tensors.shared_gate.runtime, config.hidden_size, up);

    if constexpr (std::is_same_v<Storage, std::uint16_t>) {
        if (dense) {
            launch_shared_dense_a8_down(tensors, gate, shared_gate, reinterpret_cast<std::uint16_t*>(output.address),
                config.hidden_size, config.intermediate_size, hip_execution_stream());
            return;
        }
    }
    launch_down_by_kind(
        weight_kind(
            tensors.down.manifest->
                ggml_type),
        gate,
        shared_gate,
        *tensors.down.runtime,
        config.intermediate_size,
        config.hidden_size,
        reinterpret_cast<Storage*>(
            output.address),config.prefetch_q8 && shared_expert_prefetch::eligible(*tensors.down.manifest),config.prefetch_stats.get());
}

struct PreparedSharedExpert {
    const HipSharedExpertLauncherConfig& config;
    ExecutionBufferAddress input, output, temporary;
    SharedTensors tensors;
};
PreparedSharedExpert prepare_shared_expert(
    const ExecutionDispatchContext& context,
    void* user_data) {
    if (context.op !=
        SerialOp::shared_expert) {
        throw std::invalid_argument(
            "HIP shared-expert launcher attached to wrong operator");
    }
    if (context.reads.size() != 1 ||
        context.writes.size() != 1 ||
        context.temporaries.size() != 1) {
        throw std::invalid_argument(
            "HIP shared expert expects one read, one write and one temporary");
    }
    if (context.logical_rows != 1 ||
        context.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP shared-expert v1 supports only C1 one-row execution");
    }
    if (user_data == nullptr) {
        throw std::invalid_argument(
            "HIP shared expert requires configuration");
    }

    const auto& config =
        *static_cast<
            HipSharedExpertLauncherConfig*>(
                user_data);
    validate_config(config);

    const auto input =
        resolve_dispatch_read(
            context, 0);
    const auto output =
        resolve_dispatch_write(
            context, 0);
    const auto temporary =
        resolve_dispatch_temporary(
            context, 0);

    const auto activation_bytes =
        static_cast<std::uint32_t>(
            config.activation);
    const auto hidden_required =
        static_cast<std::uint64_t>(
            config.hidden_size) *
        activation_bytes;
    const auto temp_required =
        static_cast<std::uint64_t>(
            config.intermediate_size) *
        2ULL *
        sizeof(float);

    if (input.bytes <
            hidden_required ||
        output.bytes <
            hidden_required ||
        temporary.bytes <
            temp_required) {
        throw std::invalid_argument(
            "HIP shared-expert buffers are undersized");
    }

    const auto& access =
        resolve_dispatch_tensor_access(
            context, 0);
    const auto tensors =
        identify_tensors(
            context,
            access,
            config);

    validate_tensor(
        tensors.gate,
        config.hidden_size,
        config.intermediate_size,
        "shared gate projection");
    validate_tensor(
        tensors.up,
        config.hidden_size,
        config.intermediate_size,
        "shared up projection");
    validate_tensor(
        tensors.down,
        config.intermediate_size,
        config.hidden_size,
        "shared down projection");
    validate_tensor(
        tensors.shared_gate,
        config.hidden_size,
        1,
        "shared expert gate");

    if(config.prefetch_q8){
        if(!shared_expert_prefetch::selected(true,config.prefetch_eligible_layers,context.layer))throw std::invalid_argument("shared prefetch layer differs from admitted plan");
        unsigned eligible=0;for(const auto* tensor:{&tensors.gate,&tensors.up,&tensors.down})if(shared_expert_prefetch::eligible(*tensor->manifest)){++eligible;const auto required=shared_expert_prefetch::required_weight_bytes(tensor->manifest->dimensions[0],tensor->manifest->dimensions[1]);if(tensor->manifest->absolute_offset%16U!=0 || tensor->runtime->address%16U!=0 || tensor->manifest->byte_size<required || tensor->runtime->bytes<required)throw std::invalid_argument("shared prefetch weight alignment/extent invalid");}
        if(eligible==0)throw std::invalid_argument("shared prefetch step has no eligible matrix");
        struct Range{std::uintptr_t address;std::uint64_t bytes;};
        std::array<Range,5> reads{};reads[0]={input.address,input.bytes};unsigned index=1;for(const auto* tensor:{&tensors.gate,&tensors.up,&tensors.down,&tensors.shared_gate})reads[index++]={tensor->runtime->address,tensor->runtime->bytes};
        const std::array<Range,2> writes{{{temporary.address,temporary.bytes},{output.address,output.bytes}}};
        const auto valid=[](Range v){return v.address!=0 && v.bytes!=0 && v.bytes<=UINTPTR_MAX-v.address;};const auto overlap=[](Range a,Range b){return a.address<b.address+b.bytes && b.address<a.address+a.bytes;};
        if(input.address%activation_bytes || output.address%activation_bytes || temporary.address%4U)throw std::invalid_argument("shared prefetch activation owner alignment invalid");
        for(auto v:reads)if(!valid(v))throw std::invalid_argument("shared prefetch read owner invalid");
        for(unsigned i=0;i<writes.size();++i){if(!valid(writes[i]))throw std::invalid_argument("shared prefetch write owner invalid");for(auto v:reads)if(overlap(writes[i],v))throw std::invalid_argument("shared prefetch writable/read alias");for(unsigned j=0;j<i;++j)if(overlap(writes[i],writes[j]))throw std::invalid_argument("shared prefetch writable alias");}
    }

    return {config, input, output, temporary, tensors};
}

void preflight_shared_expert(const ExecutionDispatchContext& context, void* user_data) {
    if (const auto* scope = current_hip_launch_context(); scope && scope->graph_capture)
        throw std::invalid_argument("known-window launcher preflight requires eager scope");
    static_cast<void>(prepare_shared_expert(context, user_data));
}

void launch_shared_expert(
    const ExecutionDispatchContext& context,
    void* user_data) {
    const auto prepared = prepare_shared_expert(context, user_data);
    const auto& config = prepared.config;
    const auto& input = prepared.input;
    const auto& output = prepared.output;
    const auto& temporary = prepared.temporary;
    const auto& tensors = prepared.tensors;
    const auto* handoff = context.shared_gate;
    const auto* routed_gate = handoff && handoff->gate && handoff->hidden == input.address &&
        handoff->route_step + 1U == context.step_id && handoff->stream == hip_execution_stream()
        ? reinterpret_cast<const float*>(handoff->gate) : nullptr;

    // A serial capture can borrow the disjoint head staging plane through
    // the immediately following routed exchange. The dispatcher checks the
    // read and write lifetimes before advancing past this step.
    if (auto* pair = dist::lockstep::ExecutionScope::current(); pair && hip_graph_status() &&
        !routed_gate && config.activation == HipActivationStorage::bf16 && !config.dense_a8_projections &&
        pair->shared_temporary.size() >= 2ULL * config.intermediate_size * sizeof(float)) {
        static const bool detach = envcfg::flag("STRIX_SHARED_DETACH", true);
        if (detach) {
            if (pair->during_routed || pair->stream != hip_execution_stream())
                throw std::logic_error("overlapping serial shared expert");
            auto scratch = temporary;
            scratch.address = reinterpret_cast<std::uintptr_t>(pair->shared_temporary.data());
            scratch.bytes = pair->shared_temporary.size();
            pair->during_routed = [prepared, scratch] {
                launch_typed<std::uint16_t>(prepared.config, prepared.input, prepared.output, scratch,
                    prepared.tensors, nullptr);
            };
            return;
        }
    }

    switch (config.activation) {
    case HipActivationStorage::bf16:
        launch_typed<std::uint16_t>(
            config,
            input,
            output,
            temporary,
            tensors, routed_gate);
        return;
    case HipActivationStorage::fp32:
        launch_typed<float>(
            config,
            input,
            output,
            temporary,
            tensors, routed_gate);
        return;
    }
    throw std::logic_error(
        "unreachable shared-expert activation storage");
}

std::string kernel_id(
    const ExecutionBindingRequest& request,
    const HipSharedExpertLauncherConfig& config) {
    return
        "hip.shared_expert." +
        std::string(
            storage_name(
                config.activation)) +
        ".h" +
        std::to_string(
            config.hidden_size) +
        ".m" +
        std::to_string(
            config.intermediate_size) +
        ".r" +
        std::to_string(
            request.logical_rows) +
        ".c" +
        std::to_string(
            request.request_concurrency) +
        (config.dense_a8_projections ? std::string(q8_weight_projection_organization::dense_a8_marker) : "") +
        (config.prefetch_q8?std::string(shared_expert_prefetch::kernel_suffix):"");
}

std::uint64_t implementation_identity(
    const HipSharedExpertLauncherConfig& config) noexcept {
    std::uint64_t hash = fnv_offset;
    hash_u64(hash, kLauncherTag);
    hash_u64(hash, config.hidden_size);
    hash_u64(hash, config.intermediate_size);
    hash_u64(
        hash,
        static_cast<std::uint64_t>(
            config.activation));
    if(config.prefetch_q8){hash_u64(hash,0x5348505246563031ULL);for(auto layer:config.prefetch_eligible_layers)hash_u64(hash,layer);}
    if(config.dense_a8_projections) hash_u64(hash, 0x5348524441385631ULL); // SHRDA8V1
    return hash;
}

}  // namespace

namespace {
template<typename Storage>
void shared_projection_probe_typed(HipSharedQ8WeightProjectionRole role,HipSharedQ8WeightProjectionMode mode,HipSharedQ8WeightProjectionView input,HipSharedQ8WeightProjectionView weights,HipSharedQ8WeightProjectionView gate,HipSharedQ8WeightProjectionView output,unsigned width,unsigned outputs,hipStream_t stream){
    const auto* w=reinterpret_cast<const void*>(weights.address);const auto* g=reinterpret_cast<const float*>(gate.address);
    if(role==HipSharedQ8WeightProjectionRole::gate_up){const auto* in=reinterpret_cast<const Storage*>(input.address);auto* out=reinterpret_cast<float*>(output.address);
        if(mode==HipSharedQ8WeightProjectionMode::legacy256)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::gemv_tree::rows_kernel<ProjectionToFp32<Storage,WeightKind::q8_0>>),dim3(outputs),dim3(256),0,stream,in,w,width,outputs,out);
        else if(mode==HipSharedQ8WeightProjectionMode::virtual256)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<Storage,false,1>),dim3(outputs),dim3(32),0,stream,in,w,width,outputs,out);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<Storage,true,8>),dim3(outputs/8U+(outputs%8U!=0U)),dim3(256),0,stream,in,w,width,outputs,out);
    }else{const auto* in=reinterpret_cast<const float*>(input.address);auto* out=reinterpret_cast<Storage*>(output.address);
        if(mode==HipSharedQ8WeightProjectionMode::legacy256)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_projection_kernel<Storage,WeightKind::q8_0>),dim3(outputs),dim3(256),0,stream,in,g,w,width,outputs,out,nullptr);
        else if(mode==HipSharedQ8WeightProjectionMode::virtual256)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<Storage,false,1>),dim3(outputs),dim3(32),0,stream,in,g,w,width,outputs,out);
        else launch_virtual_down_rows<Storage>(8U,in,g,w,width,outputs,out,stream);
    }
}
}
void launch_hip_shared_q8_weight_projection_probe(HipSharedQ8WeightProjectionRole role,HipSharedQ8WeightProjectionMode mode,HipActivationStorage storage,HipSharedQ8WeightProjectionView input,HipSharedQ8WeightProjectionView weights,HipSharedQ8WeightProjectionView gate,HipSharedQ8WeightProjectionView output,std::uint32_t width,std::uint32_t outputs,void* stream){
    const bool down=role==HipSharedQ8WeightProjectionRole::down;const auto weight_bytes=shared_expert_prefetch::required_weight_bytes(width,outputs);const auto element_bytes=static_cast<std::uint64_t>(storage);
    const auto valid=[](HipSharedQ8WeightProjectionView v,std::uint64_t n){return v.address!=0 && v.address%16U==0 && v.bytes==n && v.bytes<=UINTPTR_MAX-v.address;};
    if((role!=HipSharedQ8WeightProjectionRole::gate_up && !down) || (mode!=HipSharedQ8WeightProjectionMode::legacy256 && mode!=HipSharedQ8WeightProjectionMode::virtual256 && mode!=HipSharedQ8WeightProjectionMode::prefetch8) || (storage!=HipActivationStorage::bf16 && storage!=HipActivationStorage::fp32) || !valid(input,static_cast<std::uint64_t>(width)*(down?4U:element_bytes)) || !valid(weights,weight_bytes) || !valid(output,static_cast<std::uint64_t>(outputs)*(down?element_bytes:4U)) || (down?!valid(gate,4U):(gate.address!=0 || gate.bytes!=0)))throw std::invalid_argument("shared projection probe exact views/role invalid");
    const auto overlap=[](HipSharedQ8WeightProjectionView x,HipSharedQ8WeightProjectionView y){return x.address<y.address+y.bytes && y.address<x.address+x.bytes;};if(overlap(output,input)||overlap(output,weights)||(down && overlap(output,gate)))throw std::invalid_argument("shared projection probe writable alias");
    check_hip(hipPeekAtLastError(),"shared projection probe stale error");
    if(storage==HipActivationStorage::bf16)shared_projection_probe_typed<std::uint16_t>(role,mode,input,weights,gate,output,width,outputs,static_cast<hipStream_t>(stream));else shared_projection_probe_typed<float>(role,mode,input,weights,gate,output,width,outputs,static_cast<hipStream_t>(stream));check_hip(hipGetLastError(),"shared projection probe launch");
}

void register_hip_shared_expert_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipSharedExpertLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification) {
    if (const auto error =
            model.validate();
        !error.empty()) {
        throw std::invalid_argument(
            error);
    }
    validate_config(config);
    if(config.prefetch_q8!=request.prefetch_q8_shared_expert || config.prefetch_eligible_layers!=request.shared_expert_prefetch_layers)throw std::invalid_argument("shared prefetch config/request mismatch");
    shared_expert_prefetch::validate_layers(model.hidden_layers,config.prefetch_q8,config.prefetch_eligible_layers);
    if(config.prefetch_q8 && qualification!=kernels::QualificationStatus::experimental)throw std::invalid_argument("shared prefetch variant remains experimental");
    if (config.hidden_size !=
            model.hidden_size ||
        config.intermediate_size !=
            model.shared_expert_intermediate_size) {
        throw std::invalid_argument(
            "HIP shared-expert config does not match model contract");
    }
    if (request.logical_rows != 1 ||
        request.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP shared-expert v1 registers only C1 one-row variants");
    }
    if (qualification ==
            kernels::QualificationStatus::target_qualified ||
        qualification ==
            kernels::QualificationStatus::production ||
        qualification ==
            kernels::QualificationStatus::rejected) {
        throw std::invalid_argument(
            "unmeasured HIP shared expert may only be experimental or oracle-matched");
    }

    kernels::KernelVariant variant;
    variant.id =
        kernel_id(
            request,
            config);
    variant.family =
        kernels::OperatorFamily::shared_expert;
    variant.phase =
        kernels::ExecutionPhase::decode;
    variant.shape =
        execution_shape_for(
            model,
            SerialOp::shared_expert,
            request);
    variant.wave =
        kernels::WaveSize::wave32;
    variant.resources.workgroup_threads =
        kThreads;
    variant.resources.lds_bytes =
        kThreads * sizeof(float);
    variant.resources.scratch_bytes =
        static_cast<std::uint64_t>(
            config.intermediate_size) *
        2ULL *
        sizeof(float);
    variant.numerics.input_precision =
        storage_name(
            config.activation);
    variant.numerics.accumulator_precision =
        "fp32";
    variant.numerics.output_precision =
        storage_name(
            config.activation);
    variant.numerics.row_invariant = true;
    variant.numerics.deterministic = true;
    variant.qualification =
        qualification;
    variant.graph_safe = true;
    variant.input_layout =
        "row-major";
    variant.output_layout =
        "row-major";
    variant.compiler_identity =
        config.prefetch_q8?"hip-gfx1151-shared-expert-v2-prefetch8-virtual256-q8":"hip-gfx1151-shared-expert-v1";
    if (config.dense_a8_projections) {
        variant.numerics.accumulator_precision += ";" + std::string(q8_weight_projection_organization::dense_a8_numerical_identity);
        variant.compiler_identity += ":dense-a8-q80-v1";
    }
    variant.measured_seconds = 0.0;

    registry.add(
        std::move(variant));
}

ExecutionLauncher
make_hip_shared_expert_launcher(
    std::string kernel_id_value,
    HipSharedExpertLauncherConfig* config) {
    if (kernel_id_value.empty() ||
        config == nullptr) {
        throw std::invalid_argument(
            "HIP shared-expert launcher requires id and config");
    }
    validate_config(*config);
    return ExecutionLauncher{
        std::move(kernel_id_value),
        implementation_identity(
            *config),
        &launch_shared_expert,
        config,
        &preflight_shared_expert,
    };
}

void HipSharedExpertLauncherBundle::
register_for_compiled_execution(
    const CompiledSerialExecution& compiled,
    ExecutionLauncherRegistry& registry) {
    if (compiled.execution_identity == 0 ||
        compiled.execution.steps.size() !=
            compiled.bindings.bindings.size()) {
        throw std::invalid_argument(
            "HIP shared-expert bundle requires valid compiled execution");
    }

    ExecutionBindingRequest shape;shape.logical_rows=compiled.logical_rows;shape.request_concurrency=compiled.request_concurrency;
    if(config_.prefetch_q8 && !strix::moe_q4k_a8::q20_a8_enabled() && std::none_of(compiled.bindings.bindings.begin(),compiled.bindings.bindings.end(),
        [](const auto& binding){return binding.op==SerialOp::shared_expert && binding.kernel_id &&
            binding.kernel_id->ends_with(shared_expert_prefetch::kernel_suffix);}))
        throw std::invalid_argument("shared prefetch bundle has no eligible step");
    std::vector<std::string> registered;bool saw_prefetch=false;
    for(std::size_t i=0;i<compiled.execution.steps.size();++i){if(compiled.execution.steps[i].op!=SerialOp::shared_expert)continue;const auto& binding=compiled.bindings.bindings[i];if(binding.host_or_runtime_step || !binding.kernel_id || binding.kernel_id->empty())throw std::invalid_argument("HIP shared step has no kernel binding");const bool prefetch=binding.kernel_id->ends_with(shared_expert_prefetch::kernel_suffix);if(prefetch!=shared_expert_prefetch::selected(config_.prefetch_q8,config_.prefetch_eligible_layers,compiled.execution.steps[i].layer))throw std::invalid_argument("shared prefetch bundle layer/config mismatch");auto* selected=prefetch?&config_:&fallback_config_;if(*binding.kernel_id!=kernel_id(shape,*selected))throw std::invalid_argument("HIP shared bundle permits only its base/prefetch pair");if(std::find(registered.begin(),registered.end(),*binding.kernel_id)==registered.end()){registry.add_kernel_launcher(make_hip_shared_expert_launcher(*binding.kernel_id,selected));registered.push_back(*binding.kernel_id);}saw_prefetch|=prefetch;}
    if(config_.prefetch_q8 && !saw_prefetch && !strix::moe_q4k_a8::q20_a8_enabled())throw std::invalid_argument("shared prefetch bundle has no eligible step");
}

}  // namespace strix

namespace strix {
namespace {
// Each wave handles one output feature and all Rows independent input vectors.
// A Q8 block's eight codes and scale are loaded/decoded once per lane/chunk,
// then reused across Rows accumulators. No cross-row arithmetic/reduction.
template <typename Input, unsigned Rows>
__device__ __forceinline__ void shared_rows_q8_dot(
    const Input* input, std::uint64_t input_stride, const void* weights,
    std::uint32_t width, std::uint32_t out, float (&result)[Rows]) {
    const unsigned lane = threadIdx.x & 31U;
    float partial[Rows][8]{};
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
            const float scale = __half2float(block.scale);
            float coefficient[8];
#pragma unroll
            for (unsigned local = 0; local < 8U; ++local)
                coefficient[local] = scale * static_cast<float>(codes[local]);
#pragma unroll
            for (unsigned row = 0; row < Rows; ++row) {
                Input values[8];
#pragma unroll
                for (unsigned local = 0; local < 8U; ++local)
                    values[local] = input[row * input_stride + base + local];
#pragma unroll
                for (unsigned local = 0; local < 8U; ++local)
                    partial[row][local] += load_activation(&values[local]) * coefficient[local];
            }
        }
    }
#pragma unroll
    for (unsigned distance = 16U; distance; distance /= 2U) {
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) {
#pragma unroll
            for (unsigned local = 0; local < 8U; ++local) {
                const float partner = strix::hip_wave32_dpp::down_tree32(partial[row][local], distance);
                if (lane < distance)
                    partial[row][local] = shared_q8_legacy_tree_add(partial[row][local], partner);
            }
        }
    }
    if (lane == 0U) {
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) {
            auto* p = partial[row];
            p[0] = shared_q8_legacy_tree_add(p[0], p[4]);
            p[1] = shared_q8_legacy_tree_add(p[1], p[5]);
            p[2] = shared_q8_legacy_tree_add(p[2], p[6]);
            p[3] = shared_q8_legacy_tree_add(p[3], p[7]);
            p[0] = shared_q8_legacy_tree_add(p[0], p[2]);
            p[1] = shared_q8_legacy_tree_add(p[1], p[3]);
            result[row] = shared_q8_legacy_tree_add(p[0], p[1]);
        }
    }
}
template <unsigned Rows, bool Down>
__global__ void shared_rows_q8_weight_projection_kernel(
    const void* input, std::uint64_t input_stride_bytes, const void* weights,
    std::uint32_t width, std::uint32_t outputs, void* output,
    std::uint64_t output_stride_bytes, const float* shared_gate,
    std::uint64_t gate_stride_floats) {
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + threadIdx.x / 32U;
    if (out >= outputs) return; // wave-uniform; kernel has no block barriers
    float sums[Rows];
    if constexpr (Down)
        shared_rows_q8_dot<float, Rows>(static_cast<const float*>(input), input_stride_bytes / 4U,
                                       weights, width, out, sums);
    else
        shared_rows_q8_dot<std::uint16_t, Rows>(static_cast<const std::uint16_t*>(input), input_stride_bytes / 2U,
                                               weights, width, out, sums);
    if ((threadIdx.x & 31U) == 0U) {
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) {
            auto* destination = static_cast<unsigned char*>(output) + row * output_stride_bytes;
            if constexpr (Down) {
                float gated;
                asm volatile("v_mul_f32 %0, %1, %2" : "=v"(gated)
                             : "v"(shared_gate[row * gate_stride_floats]), "v"(sums[row]));
                store_activation(reinterpret_cast<std::uint16_t*>(destination) + out, gated);
            } else reinterpret_cast<float*>(destination)[out] = sums[row];
        }
    }
}
// q8_rows sites of the prefetch8 virtual256 gate/up and down kernels: same C++
// coefficient/FMA expressions, upper-src0 tree and gate-src0 down multiply.
__device__ __forceinline__ float shared_rows_tree_add(float lower, float upper) {
    float result;
    asm("v_add_f32 %0, %1, %2" : "=v"(result) : "v"(upper), "v"(lower));
    return result;
}
__device__ __forceinline__ float shared_rows_coefficient(unsigned scale, std::int8_t code) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(scale))) * static_cast<float>(code);
}
// gate then up (two segments) into each row's contiguous FP32 workspace.
template <unsigned Rows> struct SharedExpertGateAndUpRowsSite {
    static constexpr unsigned turbo_group = strix::onfly_i4::shared_expert;  // TURBO+ onfly INT4 g64 decode (q8_rows/iu4)
    using Input = std::uint16_t;
    static constexpr unsigned rows = Rows;
    // Dense A8 2..15-row WMMA tile: bit r = the tile beats dot4 at r rows (gfx1151 warm fixture, MRQR16; bitwise).
    static constexpr unsigned a8_row_tile_rows = 0x1E0U;  // rows 5..8: fixture 20-22 -> 18-19 us
    static constexpr bool fused_fma = true;  // Site::fma compiles to v_fmac_f32 (wide VOPD rows)
    static constexpr bool tree_upper_src0 = true;  // add(lower, upper) reads upper as src0 (lane VOPD tree)
    const void* input[Rows];
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    float* output[Rows];
    __device__ static float coefficient(unsigned scale, std::int8_t code) { return shared_rows_coefficient(scale, code); }
    __device__ static void fma(float& acc, float c, float x) { acc += x * c; }
    __device__ static float add(float lower, float upper) { return shared_rows_tree_add(lower, upper); }
    __device__ void store(std::uint32_t out, unsigned r, float value) const { output[r][out] = value; }
};
template <unsigned Rows> struct SharedDownRowsSite {
    static constexpr unsigned turbo_group = strix::onfly_i4::shared_expert;  // TURBO+ onfly INT4 g64 decode (q8_rows/iu4)
    using Input = float;
    static constexpr unsigned rows = Rows;
    // Dense A8 2..15-row WMMA tile: bit r = the tile beats dot4 at r rows (gfx1151 warm fixture, MRQR16; bitwise).
    static constexpr unsigned a8_row_tile_rows = 0x1C0U;  // rows 6..8: fixture 13-14 -> 12 us
    static constexpr bool short_k_q8 = true;
    // The routed expert rows overlap this stream and reuse weights across window rows.
    static constexpr bool allow_mall_nontemporal = true;
    static constexpr bool fused_fma = true;  // Site::fma compiles to v_fmac_f32 (wide VOPD rows)
    static constexpr bool tree_upper_src0 = true;  // add(lower, upper) reads upper as src0 (lane VOPD tree)
    const void* input[Rows];
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    const float* gate[Rows];
    std::uint16_t* output[Rows];
    __device__ static float coefficient(unsigned scale, std::int8_t code) { return shared_rows_coefficient(scale, code); }
    __device__ static void fma(float& acc, float c, float x) { acc += x * c; }
    __device__ static float add(float lower, float upper) { return shared_rows_tree_add(lower, upper); }
    __device__ void store(std::uint32_t out, unsigned r, float value) const {
        float gated;
        asm("v_mul_f32 %0, %1, %2" : "=v"(gated) : "v"(*gate[r]), "v"(value));
        store_activation(output[r] + out, gated);
    }
};
// STRIX_QPF2K_DENSE=1 (q8_rows::tiled): gate+up / down of all rows of a prefill stripe in one launch each; the same
// store arithmetic as SharedExpertGateAndUpRowsSite / SharedDownRowsSite (row r of every view at view(0) + r * stride).
struct SharedExpertGateAndUpTiledSite {
    using Input = std::uint16_t;
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    unsigned char* output0;
    std::uint64_t output_stride;
    __device__ void store(std::uint32_t out, std::uint32_t r, float value) const {
        reinterpret_cast<float*>(output0 + r * output_stride)[out] = value;
    }
};
// Paired gate|up of the shared-pre rows (core/glu_pair.hpp, STRIX_QPF2K_GLU_PAIR): outputs interleave 16-blocks of
// gate and up, the epilogue writes the kPre down's FP16 activation rows (and its overflow count) directly; no FP32
// gate|up or activation image. Inject (fixture only): FP32 gate|up rows (2 * features, compact) replace the accumulators.
template <bool Inject = false> struct SharedGluPairTiledSite {
    using Input = std::uint16_t;
    static constexpr bool glu_pair = true;
    const unsigned char* input0;
    std::uint64_t input_stride;
    q8_rows::Segments segments;  // gate, up: features outputs each
    std::uint32_t width, outputs;
    _Float16* a16;  // rows at q8_rows::tiled::scratch_pitch(features)
    unsigned* overflow;
    const float* injected;
    __device__ void store_pair(std::uint32_t feature, std::uint32_t r, bool live, float gate, float up) const {
        const std::uint32_t features = outputs / 2U;
        if constexpr (Inject) {
            const float* row = injected + static_cast<std::uint64_t>(r) * outputs;
            gate = live ? row[feature] : 0.0F;
            up = live ? row[features + feature] : 0.0F;
        }
        core::glu_pair::store(a16 + static_cast<std::uint64_t>(r) * q8_rows::tiled::scratch_pitch(features) + feature, live,
            gate, up, overflow);
    }
};
struct SharedDownTiledSite {
    using Input = float;
    static constexpr unsigned dense_lean_site = 32U;  // STRIX_QPF2K_DENSE_LEAN_SITES bit 32: FP16-scratch A form 4 (DENSE_FORM=4: -20 %)
    const unsigned char* input0;  // the workspace rows: activation [intermediate] then the shared gate
    std::uint64_t input_stride;
    q8_rows::Segments segments;
    std::uint32_t width, outputs;
    unsigned char* output0;
    std::uint64_t output_stride;
    __device__ void store(std::uint32_t out, std::uint32_t r, float value) const {
        const float gate = reinterpret_cast<const float*>(input0 + r * input_stride)[width];
        float gated;
        asm("v_mul_f32 %0, %1, %2" : "=v"(gated) : "v"(gate), "v"(value));
        store_activation(reinterpret_cast<std::uint16_t*>(output0 + r * output_stride) + out, gated);
    }
};
// R8 narrow: retain two outputs per wave, but only allocate the width / 32 real Q8 blocks of each chain, for
// each described shared-expert width (strix::moe::shared_down_narrow_widths). Every output keeps its dot4
// products, ascending block FMA chain, canonicalization and gated BF16 store. Other widths use the base site.
template <unsigned Width>
struct SharedDownR8NarrowSite : SharedDownRowsSite<8U> {
    static constexpr unsigned dense_a8_width = Width;
};
template <std::size_t Index>
bool launch_shared_down_narrow_one(const SharedDownRowsSite<8U>& site, hipStream_t stream) {
    constexpr unsigned width = strix::moe::shared_down_narrow_widths[Index];
    if constexpr (!strix::moe::shared_down_narrow_first(Index)) {
        return false;
    } else {
        if (site.width != width) return false;
        SharedDownR8NarrowSite<width> narrow{};
        static_cast<SharedDownRowsSite<8U>&>(narrow) = site;
        q8_rows::launch(narrow, true, stream);
        return true;
    }
}
template <std::size_t... I>
bool launch_shared_down_narrow(const SharedDownRowsSite<8U>& site, hipStream_t stream, std::index_sequence<I...>) {
    return (launch_shared_down_narrow_one<I>(site, stream) || ...);
}
template <unsigned Rows>
void launch_shared_down_rows(const SharedDownRowsSite<Rows>& site, bool a8, hipStream_t stream, int forced = -1) {
    if constexpr (Rows == 8U) {
        // Default on (EXACT: same integer dots, ascending Q8-block chain and BF16 store as the q8_rows form;
        // bitwise fixture in strix-hip-q8-rows-projection-tests). STRIX_QWEN_SHARED_DOWN_NARROW=0 restores q8_rows.
        static const bool enabled = strix::envcfg::flag("STRIX_QWEN_SHARED_DOWN_NARROW", true);
        if (a8 && (forced < 0 ? enabled : forced != 0) &&
            launch_shared_down_narrow(site, stream,
                                      std::make_index_sequence<strix::moe::shared_down_narrow_width_count>{}))
            return;
    } else static_cast<void>(forced);
    q8_rows::launch(site, a8, stream);
}
void launch_shared_dense_a8_gate_up(const SharedTensors& tensors, const std::uint16_t* hidden, float* workspace,
    std::uint32_t hidden_size, std::uint32_t intermediate_size, hipStream_t stream) {
    SharedExpertGateAndUpRowsSite<1U> site{};
    site.segments = q8_rows::segments({{reinterpret_cast<const void*>(tensors.gate.runtime->address), intermediate_size},
        {reinterpret_cast<const void*>(tensors.up.runtime->address), intermediate_size}});
    site.segments.types[0] = q8_rows::segment_type(tensors.gate.manifest->ggml_type);
    site.segments.types[1] = q8_rows::segment_type(tensors.up.manifest->ggml_type);
    site.input[0] = hidden;
    site.output[0] = workspace;  // gate then up, contiguous
    site.width = hidden_size; site.outputs = 2U * intermediate_size;
    q8_rows::launch(site, true, stream);
    check_hip(hipGetLastError(), "HIP shared-expert dense A8 gate/up launch");
}
void launch_shared_dense_a8_down(const SharedTensors& tensors, const float* intermediate, const float* shared_gate,
    std::uint16_t* output, std::uint32_t hidden_size, std::uint32_t intermediate_size, hipStream_t stream) {
    SharedDownRowsSite<1U> site{};
    site.segments = q8_rows::segments({{reinterpret_cast<const void*>(tensors.down.runtime->address), hidden_size}});
    site.segments.types[0] = q8_rows::segment_type(tensors.down.manifest->ggml_type);
    site.input[0] = intermediate;
    site.gate[0] = shared_gate;
    site.output[0] = output;
    site.width = intermediate_size; site.outputs = hidden_size;
    q8_rows::launch(site, true, stream);
    check_hip(hipGetLastError(), "HIP shared-expert dense A8 down launch");
}
bool shared_q6_r1_gate_up(const std::uint16_t* input, const void* weights, std::uint32_t width, std::uint32_t outputs,
    float* output, hipStream_t stream) {
    if (!q6p::single_row_copy(weights, width, outputs)) return false;
    SharedExpertGateAndUpRowsSite<1> site{};
    site.segments = q8_rows::segments({{weights, outputs}});
    site.width = width; site.outputs = outputs; site.input[0] = input; site.output[0] = output;
    q8_rows::launch(site, false, stream);
    check_hip(hipGetLastError(), "HIP shared Q6P32 gate/up launch");
    return true;
}
bool shared_q6_r1_down(const float* input, const float* gate, const void* weights, std::uint32_t width,
    std::uint32_t outputs, std::uint16_t* output, hipStream_t stream) {
    if (!q6p::single_row_copy(weights, width, outputs)) return false;
    SharedDownRowsSite<1> site{};
    site.segments = q8_rows::segments({{weights, outputs}});
    site.width = width; site.outputs = outputs; site.input[0] = input; site.gate[0] = gate; site.output[0] = output;
    q8_rows::launch(site, false, stream);
    check_hip(hipGetLastError(), "HIP shared Q6P32 down launch");
    return true;
}
} // namespace
} // namespace strix

#if defined(STRIX_BUILD_SHARED_EXPERT_ROWS_DIAGNOSTIC)
namespace strix {
namespace {
template <unsigned Rows>
void enqueue_shared_rows_projection(bool down, shared_expert_rows_diagnostic::Shape s,
    shared_expert_rows_diagnostic::Span input, shared_expert_rows_diagnostic::Span weights,
    shared_expert_rows_diagnostic::Span workspace, shared_expert_rows_diagnostic::Span output,
    hipStream_t stream) {
    const auto* gate = reinterpret_cast<const float*>(workspace.address) + s.intermediate;
    if (down) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_rows_q8_weight_projection_kernel<Rows, true>),
            dim3((s.hidden + 7U) / 8U), dim3(256), 0, stream,
            reinterpret_cast<const void*>(workspace.address), s.workspace_stride_bytes,
            reinterpret_cast<const void*>(weights.address), s.intermediate, s.hidden,
            reinterpret_cast<void*>(output.address), s.output_stride_bytes, gate, s.workspace_stride_bytes / 4U);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_rows_q8_weight_projection_kernel<Rows, false>),
            dim3((s.intermediate + 7U) / 8U), dim3(256), 0, stream,
            reinterpret_cast<const void*>(input.address), s.input_stride_bytes,
            reinterpret_cast<const void*>(weights.address), s.hidden, s.intermediate,
            reinterpret_cast<void*>(output.address), s.workspace_stride_bytes, nullptr, 0ULL);
    }
    check_hip(hipGetLastError(), "shared multirow Q8 projection launch");
}
} // namespace

namespace shared_expert_rows_diagnostic {
const void* projection_symbol(Arm arm, std::uint32_t rows, bool down) {
    if (rows != 2U && rows != 4U && rows != 8U)
        throw std::invalid_argument("shared rows symbol geometry is invalid");
    if (arm == Arm::reference_rows) {
        if (down) return reinterpret_cast<const void*>(shared_q8_virtual_down_kernel<std::uint16_t, true, 8>);
        return reinterpret_cast<const void*>(shared_q8_virtual_projection_kernel<std::uint16_t, true, 8>);
    }
    if (arm != Arm::shared_q8_rows) throw std::invalid_argument("shared rows symbol arm is invalid");
#define STRIX_SHARED_ROWS_SYMBOL(R) \
    if (rows == R) { \
        if (down) return reinterpret_cast<const void*>(shared_rows_q8_weight_projection_kernel<R, true>); \
        return reinterpret_cast<const void*>(shared_rows_q8_weight_projection_kernel<R, false>); \
    }
    STRIX_SHARED_ROWS_SYMBOL(2U)
    STRIX_SHARED_ROWS_SYMBOL(4U)
    STRIX_SHARED_ROWS_SYMBOL(8U)
#undef STRIX_SHARED_ROWS_SYMBOL
    throw std::logic_error("unreachable shared rows symbol");
}
void enqueue(Shape s, Span input, Weights weights, Span workspace, Span output, Arm arm, hipStream_t stream) {
    (void)validate(s, input, weights, workspace, output, arm);
    if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread)
        throw std::invalid_argument("shared rows diagnostic requires explicit owned stream");
    check_hip(hipPeekAtLastError(), "shared rows diagnostic stale launch error");
    const auto candidate_projection = [&](bool down, Span weight, Span target) {
        switch (s.rows) {
        case 2: enqueue_shared_rows_projection<2>(down, s, input, weight, workspace, target, stream); break;
        case 4: enqueue_shared_rows_projection<4>(down, s, input, weight, workspace, target, stream); break;
        case 8: enqueue_shared_rows_projection<8>(down, s, input, weight, workspace, target, stream); break;
        default: throw std::logic_error("unreachable shared rows launch");
        }
    };
    if (arm == Arm::shared_q8_rows) {
        candidate_projection(false, weights.gate_q8, workspace);
        auto up = workspace; up.address += static_cast<std::uint64_t>(s.intermediate) * 4U;
        candidate_projection(false, weights.up_q8, up);
    }
    for (std::uint32_t row = 0; row < s.rows; ++row) {
        const auto* hidden = reinterpret_cast<const std::uint16_t*>(input.address + row * s.input_stride_bytes);
        auto* gate = reinterpret_cast<float*>(workspace.address + row * s.workspace_stride_bytes);
        auto* up = gate + s.intermediate;
        if (arm == Arm::reference_rows) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<std::uint16_t, true, 8>),
                dim3((s.intermediate + 7U) / 8U), dim3(256), 0, stream,
                hidden, reinterpret_cast<const void*>(weights.gate_q8.address), s.hidden, s.intermediate, gate);
            check_hip(hipGetLastError(), "shared rows reference gate launch");
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<std::uint16_t, true, 8>),
                dim3((s.intermediate + 7U) / 8U), dim3(256), 0, stream,
                hidden, reinterpret_cast<const void*>(weights.up_q8.address), s.hidden, s.intermediate, up);
            check_hip(hipGetLastError(), "shared rows reference up launch");
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_activation_kernel, dim3((s.intermediate + 255U) / 256U),
            dim3(256), 0, stream, gate, s.intermediate, nullptr);
        check_hip(hipGetLastError(), "shared rows activation launch");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(scalar_projection_kernel<std::uint16_t, WeightKind::f32>),
            dim3(1), dim3(256), 0, stream, hidden,
            reinterpret_cast<const void*>(weights.shared_gate_f32.address), s.hidden, up, nullptr);
        check_hip(hipGetLastError(), "shared rows scalar launch");
        if (arm == Arm::reference_rows) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<std::uint16_t, true, 8>),
                dim3((s.hidden + 7U) / 8U), dim3(256), 0, stream, gate, up,
                reinterpret_cast<const void*>(weights.down_q8.address), s.intermediate, s.hidden,
                reinterpret_cast<std::uint16_t*>(output.address + row * s.output_stride_bytes));
            check_hip(hipGetLastError(), "shared rows reference down launch");
        }
    }
    if (arm == Arm::shared_q8_rows) candidate_projection(true, weights.down_q8, output);
}
} // namespace shared_expert_rows_diagnostic
} // namespace strix
#endif

namespace strix {
namespace {
using KnownSharedSpan = shared_expert_rows_diagnostic::Span;
struct KnownSharedR2Views {
    shared_expert_rows_diagnostic::Shape shape;
    KnownSharedSpan input, workspace, output;
    shared_expert_rows_diagnostic::Weights weights;
};

bool known_shared_overlap(KnownSharedSpan left, KnownSharedSpan right) {
    return left.address < right.address + right.bytes && right.address < left.address + left.bytes;
}
void known_shared_range(KnownSharedSpan view) {
    if (!view.address || !view.bytes || view.bytes > UINTPTR_MAX - view.address)
        throw std::invalid_argument("known-window shared R2 owner range is invalid");
}
std::uint64_t known_shared_stride(const ExecutionBufferAddress& first,
                                  const ExecutionBufferAddress& second) {
    return core::retained_row_stride(first.address, first.bytes, second.address, second.bytes);
}
const ExecutionMemoryBinding& known_shared_memory(const ExecutionDispatchContext& row) {
    if (!row.resources || !row.resources->scratch || !row.arena)
        throw std::invalid_argument("known-window shared R2 requires retained row resources");
    const auto& memory = *row.resources->scratch;
    validate_execution_memory_binding(row.execution_identity, *row.arena, memory);
    if (row.memory && row.memory != row.resources->scratch)
        throw std::invalid_argument("known-window shared R2 scratch aliases another memory binding");
    return memory;
}
KnownSharedR2Views known_shared_r2_views(std::span<const ExecutionDispatchContext, 2> rows,
                                       const HipSharedExpertLauncherConfig& config) {
    validate_config(config);
    // validate_config holds the contract bounds; the R2 views size every row from hidden/intermediate at runtime.
    if (config.activation != HipActivationStorage::bf16 || config.hidden_size % 256U != 0U ||
        config.intermediate_size % 32U != 0U)
        throw std::invalid_argument("known-window shared R2 requires BF16 geometry inside the row-kernel envelope");
    if (const auto* scope = current_hip_launch_context(); scope && scope->graph_capture)
        throw std::invalid_argument("known-window shared R2 is eager only");
    const auto& first = rows[0];
    const auto& second = rows[1];
    if (!first.execution_identity || first.execution_identity != second.execution_identity ||
        first.op != SerialOp::shared_expert || second.op != first.op || first.step_id != second.step_id ||
        !first.layer || first.layer != second.layer || first.position == UINT64_MAX ||
        second.position != first.position + 1U || !first.kernel_id || first.kernel_id != second.kernel_id)
        throw std::invalid_argument("known-window shared R2 row identity/position differs");
    ExecutionBindingRequest serial_shape;
    if (*first.kernel_id != kernel_id(serial_shape, config) ||
        (config.prefetch_q8 && !shared_expert_prefetch::selected(true, config.prefetch_eligible_layers, first.layer)))
        throw std::invalid_argument("known-window shared R2 serial base/prefetch ID differs");
    if (!first.resources || !second.resources ||
        first.resources->scratch != second.resources->scratch ||
        first.resources->model_manifest != second.resources->model_manifest ||
        first.resources->model_weights != second.resources->model_weights ||
        first.resources->tensor_access != second.resources->tensor_access)
        throw std::invalid_argument("known-window shared R2 weight/access owners differ");
    std::array<ExecutionBufferAddress, 2> input{}, output{}, workspace{};
    std::array<SharedTensors, 2> tensors{};
    const ExecutionMemoryBinding* shared_memory = nullptr;
    for (unsigned index = 0; index < 2U; ++index) {
        const auto& row = rows[index];
        if (row.prepared_tensor_views || row.prepared_arena_views ||
            row.logical_rows != 1U || row.request_concurrency != 1U || row.reads.size() != 1U ||
            row.writes.size() != 1U || row.temporaries.size() != 1U ||
            row.reads[0] != first.reads[0] || row.writes[0] != first.writes[0] ||
            row.temporaries[0] != first.temporaries[0])
            throw std::invalid_argument("known-window shared R2 requires matching C1 row IO");
        const auto& memory = known_shared_memory(row);
        if (shared_memory && (memory.arena_base != shared_memory->arena_base ||
            memory.arena_bytes != shared_memory->arena_bytes ||
            memory.allocation_generation != shared_memory->allocation_generation))
            throw std::invalid_argument("known-window shared R2 rows use different allocations");
        shared_memory = &memory;
        if (!row.resources->model_manifest || !row.resources->model_weights || !row.resources->tensor_access)
            throw std::invalid_argument("known-window shared R2 model resources are missing");
        validate_model_runtime_binding_unless_scoped(*row.resources->model_manifest, *row.resources->model_weights);
        input[index] = resolve_dispatch_read(row, 0);
        output[index] = resolve_dispatch_write(row, 0);
        workspace[index] = resolve_dispatch_temporary(row, 0);
        for (const auto view : {input[index], output[index], workspace[index]}) {
            known_shared_range({view.address, view.bytes});
            if (view.allocation_generation != memory.allocation_generation)
                throw std::invalid_argument("known-window shared R2 resolved allocation is stale");
        }
        const auto& access = resolve_dispatch_tensor_access(row, 0);
        tensors[index] = identify_tensors(row, access, config);
        const auto validate_weight = [&](const TensorPair& tensor, std::uint32_t width,
                                         std::uint32_t outputs, std::uint32_t type) {
            const bool gsq = type == 8U && config.dense_a8_projections && q8_rows::dense_a8_type(tensor.manifest->ggml_type);
            if (!tensor.manifest || !tensor.runtime || (tensor.manifest->ggml_type != type && !gsq) ||
                tensor.manifest->layer != row.layer || !tensor.runtime->allocation_generation ||
                tensor.manifest->absolute_offset % 16U || tensor.runtime->address % 16U)
                throw std::invalid_argument("known-window shared R2 tensor type/layer/owner differs");
            const auto& dims = tensor.manifest->dimensions;
            if (dims.empty() || dims[0] != width ||
                (outputs == 1U ? !(dims.size() == 1U || (dims.size() == 2U && dims[1] == 1U)) :
                                  !(dims.size() == 2U && dims[1] == outputs)))
                throw std::invalid_argument("known-window shared R2 tensor dimensions differ");
            validate_tensor(tensor, width, outputs, "known-window shared R2");
            const auto required = gsq && tensor.manifest->ggml_type != 8U
                ? std::uint64_t{gsq_a8::dense_row_bytes(tensor.manifest->ggml_type, width)} * outputs
                : required_weight_bytes(weight_kind(type), width, outputs);
            if (tensor.manifest->byte_size != required)
                throw std::invalid_argument("known-window shared R2 tensor byte extent differs");
            known_shared_range({tensor.runtime->address, tensor.runtime->bytes});
        };
        validate_weight(tensors[index].gate, config.hidden_size, config.intermediate_size, 8U);
        validate_weight(tensors[index].up, config.hidden_size, config.intermediate_size, 8U);
        validate_weight(tensors[index].down, config.intermediate_size, config.hidden_size, 8U);
        validate_weight(tensors[index].shared_gate, config.hidden_size, 1U, 0U);
    }
    const auto pairs = [](const SharedTensors& value) {
        return std::array{value.gate, value.up, value.down, value.shared_gate};
    };
    const auto row0_weights = pairs(tensors[0]);
    const auto row1_weights = pairs(tensors[1]);
    std::array<KnownSharedSpan, 6> reads{};
    reads[0] = {input[0].address, input[0].bytes}; reads[1] = {input[1].address, input[1].bytes};
    for (unsigned index = 0; index < 4U; ++index) {
        const auto& left = *row0_weights[index].runtime;
        const auto& right = *row1_weights[index].runtime;
        // Prepared row caches may own separate immutable binding snapshots.
        // Compare their source tensor and complete physical binding, rather
        // than requiring the snapshot objects themselves to share an address.
        if (row0_weights[index].manifest != row1_weights[index].manifest ||
            left.tensor_index != right.tensor_index || left.storage != right.storage ||
            left.address != right.address || left.bytes != right.bytes ||
            left.allocation_generation != right.allocation_generation || left.owner_node != right.owner_node)
            throw std::invalid_argument("known-window shared R2 resolved weight snapshots differ");
        reads[index + 2U] = {row0_weights[index].runtime->address, row0_weights[index].runtime->bytes};
    }
    const std::array<KnownSharedSpan, 4> writes{{
        {workspace[0].address, workspace[0].bytes}, {workspace[1].address, workspace[1].bytes},
        {output[0].address, output[0].bytes}, {output[1].address, output[1].bytes}}};
    for (unsigned index = 0; index < writes.size(); ++index) {
        for (const auto read : reads) if (known_shared_overlap(writes[index], read))
            throw std::invalid_argument("known-window shared R2 cross-row writable/read alias");
        for (unsigned previous = 0; previous < index; ++previous)
            if (known_shared_overlap(writes[index], writes[previous]))
                throw std::invalid_argument("known-window shared R2 cross-row writable alias");
    }
    KnownSharedR2Views result;
    result.shape = {config.hidden_size, config.intermediate_size, 2U,
        known_shared_stride(input[0], input[1]), known_shared_stride(output[0], output[1]),
        known_shared_stride(workspace[0], workspace[1])};
    const auto layout = shared_expert_rows_diagnostic::layout(
        result.shape, shared_expert_rows_diagnostic::Arm::shared_q8_rows);
    if (input[0].bytes < static_cast<std::uint64_t>(config.hidden_size) * 2U ||
        output[0].bytes < static_cast<std::uint64_t>(config.hidden_size) * 2U ||
        workspace[0].bytes < static_cast<std::uint64_t>(config.intermediate_size) * 8U)
        throw std::invalid_argument("known-window shared R2 row payload is undersized");
    result.input = {input[0].address, layout.input_bytes};
    result.output = {output[0].address, layout.output_bytes};
    result.workspace = {workspace[0].address, layout.workspace_bytes};
    result.weights = {{tensors[0].gate.runtime->address, tensors[0].gate.manifest->byte_size},
        {tensors[0].up.runtime->address, tensors[0].up.manifest->byte_size},
        {tensors[0].down.runtime->address, tensors[0].down.manifest->byte_size},
        {tensors[0].shared_gate.runtime->address, layout.scalar_weight_bytes},
        tensors[0].gate.manifest->ggml_type, tensors[0].up.manifest->ggml_type, tensors[0].down.manifest->ggml_type};
    (void)shared_expert_rows_diagnostic::validate(result.shape, result.input, result.weights,
        result.workspace, result.output, shared_expert_rows_diagnostic::Arm::shared_q8_rows);
    return result;
}
// Rows of one stripe: gate+up (two segments) into the workspaces, then down with
// each row's shared gate into the outputs.
// routed_gates (down, at most 8 rows): each row's shared gate from its router rows step, else up[0].
template <unsigned Rows>
void known_shared_engine_projection(bool down, const KnownSharedR2Views& views, hipStream_t stream,
    const HipSharedExpertLauncherConfig& config, bool allow_any_order = true,
    prompt_tail::Policy tail = prompt_tail::Policy::exact_rows, const float* const* routed_gates = nullptr) {
    const auto& s = views.shape;
    const auto row = [](KnownSharedSpan span, std::uint64_t stride, unsigned r) { return span.address + r * stride; };
    if (down) {
        SharedDownRowsSite<Rows> site{};
        site.segments = q8_rows::segments({{reinterpret_cast<const void*>(views.weights.down_q8.address), s.hidden}});
        site.segments.types[0] = q8_rows::segment_type(views.weights.down_type);
        site.width = s.intermediate; site.outputs = s.hidden;
        for (unsigned r = 0; r < Rows; ++r) {
            const auto workspace = row(views.workspace, s.workspace_stride_bytes, r);
            site.input[r] = reinterpret_cast<const void*>(workspace);
            site.gate[r] = Rows <= 8U && routed_gates ? routed_gates[r] : reinterpret_cast<const float*>(workspace) + s.intermediate;
            site.output[r] = reinterpret_cast<std::uint16_t*>(row(views.output, s.output_stride_bytes, r));
        }
        // An 8-row masked tail (tail-mask32-v1) takes the FP16 WMMA prompt form; other launches of <= 8 rows keep theirs.
        if constexpr (Rows <= 8U && !prompt_tail::masked_rows(Rows)) launch_shared_down_rows(site, config.dense_a8_projections, stream);
        else if constexpr (Rows <= 8U) {
            if (config.dense_f16_prefill && tail == prompt_tail::Policy::masked32)
                q8_rows::launch_dense_f16_masked_tail(site, stream, false, q8_rows::prefill_operand_form(config.prefill_q8_bf16));
            else launch_shared_down_rows(site, config.dense_a8_projections, stream);
        } else q8_rows::launch_prefill_tail(site, config.dense_a8_projections, config.dense_f16_prefill, stream, false, config.dense_g64_prefill,
            q8_rows::prefill_operand_form(config.prefill_q8_bf16), tail);
    } else {
        SharedExpertGateAndUpRowsSite<Rows> site{};
        site.segments = q8_rows::segments({{reinterpret_cast<const void*>(views.weights.gate_q8.address), s.intermediate},
            {reinterpret_cast<const void*>(views.weights.up_q8.address), s.intermediate}});
        site.segments.types[0] = q8_rows::segment_type(views.weights.gate_type);
        site.segments.types[1] = q8_rows::segment_type(views.weights.up_type);
        site.width = s.hidden; site.outputs = 2U * s.intermediate;
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(row(views.input, s.input_stride_bytes, r));
            site.output[r] = reinterpret_cast<float*>(row(views.workspace, s.workspace_stride_bytes, r));
        }
        // Any-order (STRIX_ANYORDER=0 disables): gate/up reads only the MoE input and writes this expert's own
        // workspace, independent of the router's top-k selection queued just before it.
        static const bool any_order_enabled = strix_any_order_enabled();
        const bool any_order = any_order_enabled && allow_any_order;
        q8_rows::launch_prefill_tail(site, config.dense_a8_projections, config.dense_f16_prefill, stream, any_order, config.dense_g64_prefill,
            q8_rows::prefill_operand_form(config.prefill_q8_bf16), tail);
    }
    check_hip(hipGetLastError(), "known-window shared rows projection launch");
    if (config.prefetch_q8 && config.prefetch_stats)
        config.prefetch_stats->dispatched_projections.fetch_add(down ? 1U : 2U, std::memory_order_relaxed);
}
void require_known_shared_a8(std::size_t, const HipSharedExpertLauncherConfig& config) {
    if (config.dense_a8_projections &&
        (!q8_rows::dense_a8_width(config.hidden_size) || !q8_rows::dense_a8_width(config.intermediate_size)))
        throw std::invalid_argument("known-window shared dense A8 width is not admitted");
}
} // namespace

void shared_expert_known_window_r2_preflight(std::span<const ExecutionDispatchContext, 2> rows,
    const HipSharedExpertLauncherConfig& config) {
    (void)known_shared_r2_views(rows, config);
    require_known_shared_a8(2U, config);
}

namespace {
KnownSharedR2Views known_shared_rows_views(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config) {
    if (rows.size() != 4U && rows.size() != 8U)
        throw std::invalid_argument("known-window shared rows count must be R4 or R8");
    const auto& first = rows.front();
    if (first.position > UINT64_MAX - (rows.size() - 1U))
        throw std::invalid_argument("known-window shared rows positions overflow");
    // Retain the complete original admission, including exact tensor metadata,
    // for every row. No pair is submitted while a later pair is unvalidated.
    std::array<KnownSharedR2Views, 4> pairs{};
    for (std::size_t pair = 0; pair < rows.size() / 2U; ++pair)
        pairs[pair] = known_shared_r2_views(
            std::span<const ExecutionDispatchContext, 2>(rows.data() + pair * 2U, 2U), config);
    std::array<ExecutionBufferAddress, 8> inputs{}, outputs{}, workspaces{};
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto& row = rows[r];
        if (row.execution_identity != first.execution_identity || row.step_id != first.step_id ||
            row.op != first.op || row.layer != first.layer || row.kernel_id != first.kernel_id ||
            row.position != first.position + r || row.reads_state != first.reads_state ||
            row.writes_state != first.writes_state || row.reads[0] != first.reads[0] ||
            row.writes[0] != first.writes[0] || row.temporaries[0] != first.temporaries[0])
            throw std::invalid_argument("known-window shared rows identity/position/IO differs");
        const auto& a = *first.resources; const auto& b = *row.resources;
        if (a.scratch != b.scratch || a.model_manifest != b.model_manifest || a.model_weights != b.model_weights ||
            a.tensor_access != b.tensor_access || a.session_state_layout != b.session_state_layout ||
            a.session_state_memory != b.session_state_memory || a.ple_embedding_lookup != b.ple_embedding_lookup ||
            a.ple_history_hash_contract != b.ple_history_hash_contract || a.ple_prefetch != b.ple_prefetch ||
            row.session_state_layout != first.session_state_layout || row.session_state_memory != first.session_state_memory)
            throw std::invalid_argument("known-window shared rows retained resource owners differ");
        const auto& memory = known_shared_memory(row);
        if (memory.arena_bytes > UINTPTR_MAX - memory.arena_base)
            throw std::invalid_argument("known-window shared rows scratch extent overflows");
        if (memory.execution_identity != first.resources->scratch->execution_identity ||
            memory.arena_base != first.resources->scratch->arena_base ||
            memory.arena_bytes != first.resources->scratch->arena_bytes ||
            memory.allocation_generation != first.resources->scratch->allocation_generation)
            throw std::invalid_argument("known-window shared rows physical allocation differs");
        inputs[r] = resolve_dispatch_read(row, 0);
        outputs[r] = resolve_dispatch_write(row, 0);
        workspaces[r] = resolve_dispatch_temporary(row, 0);
        for (const auto view : {inputs[r], outputs[r], workspaces[r]}) {
            if (view.address < memory.arena_base || view.address - memory.arena_base > memory.arena_bytes ||
                view.bytes > memory.arena_bytes - (view.address - memory.arena_base))
                throw std::invalid_argument("known-window shared rows resolved view exceeds physical scratch");
        }
        if (r && (known_shared_stride(inputs[r - 1U], inputs[r]) != pairs[0].shape.input_stride_bytes ||
            known_shared_stride(outputs[r - 1U], outputs[r]) != pairs[0].shape.output_stride_bytes ||
            known_shared_stride(workspaces[r - 1U], workspaces[r]) != pairs[0].shape.workspace_stride_bytes))
            throw std::invalid_argument("known-window shared rows stripe differs");
    }
    const auto weights = [](const KnownSharedR2Views& p) {
        return std::array{p.weights.gate_q8, p.weights.up_q8, p.weights.down_q8, p.weights.shared_gate_f32};
    };
    const auto first_weights = weights(pairs[0]);
    for (std::size_t pair = 1; pair < rows.size() / 2U; ++pair) {
        const auto other = weights(pairs[pair]);
        for (std::size_t w = 0; w < first_weights.size(); ++w)
            if (other[w].address != first_weights[w].address || other[w].bytes != first_weights[w].bytes)
                throw std::invalid_argument("known-window shared rows selected weights differ");
    }
    std::array<KnownSharedSpan, 16> writes{};
    for (std::size_t r = 0; r < rows.size(); ++r) {
        writes[2U * r] = {outputs[r].address, outputs[r].bytes};
        writes[2U * r + 1U] = {workspaces[r].address, workspaces[r].bytes};
    }
    for (std::size_t w = 0; w < 2U * rows.size(); ++w) {
        for (std::size_t r = 0; r < rows.size(); ++r)
            if (known_shared_overlap(writes[w], {inputs[r].address, inputs[r].bytes}))
                throw std::invalid_argument("known-window shared rows cross-row writable/input alias");
        for (const auto weight : first_weights) if (known_shared_overlap(writes[w], weight))
            throw std::invalid_argument("known-window shared rows writable/weight alias");
        for (std::size_t previous = 0; previous < w; ++previous)
            if (known_shared_overlap(writes[w], writes[previous]))
                throw std::invalid_argument("known-window shared rows cross-row writable alias");
    }
    auto result = pairs[0];
    result.shape.rows = static_cast<std::uint32_t>(rows.size());
    const auto layout = shared_expert_rows_diagnostic::layout(result.shape,
        shared_expert_rows_diagnostic::Arm::shared_q8_rows);
    result.input.bytes = layout.input_bytes; result.output.bytes = layout.output_bytes;
    result.workspace.bytes = layout.workspace_bytes;
    (void)shared_expert_rows_diagnostic::validate(result.shape, result.input, result.weights,
        result.workspace, result.output, shared_expert_rows_diagnostic::Arm::shared_q8_rows);
    return result;
}
hipStream_t known_shared_rows_stream() {
    const auto* scope = current_hip_launch_context();
    if (!scope || scope->graph_capture || !scope->stream || scope->stream == hipStreamLegacy ||
        scope->stream == hipStreamPerThread)
        throw std::invalid_argument("known-window shared rows requires explicit eager owned stream");
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(scope->stream, &capture), "known-window shared rows capture query");
    if (capture != hipStreamCaptureStatusNone && !(capture == hipStreamCaptureStatusActive &&
        dist::lockstep::WindowRecording::owns(scope->stream)))
        throw std::invalid_argument("known-window shared rows cannot run during capture");
    return scope->stream;
}
// STRIX_ROUTER_SHARED_GATE: every row's gate record written by the router rows step right before this
// step, on this row's input and behind route_stream (the shared rows' own stream, or the owner stream
// their detach fork follows). All rows or none: the activation launch serves the whole window.
bool known_shared_r2_router_gate_enabled() {
    static const bool enabled = envcfg::flag("STRIX_MOE_SHARED_R2_ROUTER_GATE", false);
    return enabled;
}
bool known_shared_routed_gates(std::span<const ExecutionDispatchContext> rows, const KnownSharedR2Views& views,
    const void* route_stream, std::array<const float*, 8>& gates) {
    if (!route_stream || rows.size() > gates.size()) return false;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto* record = rows[r].shared_gate;
        const auto input = views.input.address + r * views.shape.input_stride_bytes;
        if (!moe_core::SharedRouterGateRows::consumes(record, input, rows[r].step_id, route_stream)) return false;
        gates[r] = reinterpret_cast<const float*>(record->gate);
    }
    return true;
}
template <unsigned Rows>
void known_shared_rows_enqueue(const KnownSharedR2Views& views, hipStream_t stream,
    const HipSharedExpertLauncherConfig& config, bool allow_any_order = true, const float* const* routed_gates = nullptr) {
    known_shared_engine_projection<Rows>(false, views, stream, config, allow_any_order);
    if (routed_gates)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_kernel, dim3((config.intermediate_size + kThreads - 1U) / kThreads, Rows),
            dim3(kThreads), 0, stream, views.workspace.address, views.shape.workspace_stride_bytes, config.intermediate_size);
    else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_kernel, dim3((config.intermediate_size + kThreads - 1U) / kThreads, Rows),
            dim3(kThreads), 0, stream, views.workspace.address, views.shape.workspace_stride_bytes, views.input.address,
            views.shape.input_stride_bytes, reinterpret_cast<const void*>(views.weights.shared_gate_f32.address),
            config.intermediate_size, config.hidden_size, shared_gate_serial_order());
    check_hip(hipGetLastError(), "known-window shared rows activation/scalar launch");
    known_shared_engine_projection<Rows>(true, views, stream, config, true, prompt_tail::Policy::exact_rows, routed_gates);
}
} // namespace

namespace {
// Prefill: all T rows of a shared-expert step. Every 8-row tile passes the window admission and
// the tiles must continue the tile's own row strides, so the T rows are one strided view. The
// Q8 projections run 64 (then 32/16/8) rows per launch with the R1-exact wide q8_rows sites and
// the activation/scalar kernel covers all T rows.
// A compiled prefill step has one tensor owner and one row pitch. The first
// tile admits the kernel and tensor binding. Check each remaining physical
// row without re-resolving and validating those same immutable weights.
bool shared_prefill_uniform_owner(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config, const KnownSharedR2Views& views) {
    const auto& first = rows.front();
    const auto& shape = views.shape;
    const auto pitch = shape.input_stride_bytes;
    if (!pitch || pitch != shape.output_stride_bytes || pitch != shape.workspace_stride_bytes ||
        first.position > UINT64_MAX - (rows.size() - 1U)) return false;
    const auto addresses = [](const ExecutionDispatchContext& row) {
        return std::array{resolve_dispatch_read(row, 0), resolve_dispatch_write(row, 0),
            resolve_dispatch_temporary(row, 0)};
    };
    const auto bases = addresses(first);
    // At a common pitch, these periodic ranges must be disjoint even across
    // tile boundaries. The shorter tile checker remains available otherwise.
    for (std::size_t i = 0; i < bases.size(); ++i) {
        if (bases[i].bytes > pitch) return false;
        for (std::size_t j = 0; j < i; ++j) {
            const auto left = bases[i].address % pitch, right = bases[j].address % pitch;
            const auto distance = left >= right ? left - right : pitch - (right - left);
            if (distance < bases[j].bytes || bases[i].bytes > pitch - distance) return false;
        }
    }
    const auto& memory = *first.resources->scratch;
    const KnownSharedSpan scratch{memory.arena_base, memory.arena_bytes};
    const auto tensors = identify_tensors(first, resolve_dispatch_tensor_access(first, 0), config);
    for (const auto* weight : {tensors.gate.runtime, tensors.up.runtime, tensors.down.runtime, tensors.shared_gate.runtime})
        if (known_shared_overlap(scratch, {weight->address, weight->bytes})) return false;
    if (rows.size() - 1U > memory.arena_bytes / pitch) return false;
    const auto matches_io = [](std::span<const ExecutionBufferUse> first_io, std::span<const ExecutionBufferUse> io) {
        return io.size() == 1U && io.front() == first_io.front();
    };
    // Include the first tile to establish equal row extents throughout the
    // whole run before applying the periodic disjointness argument.
    for (std::size_t r = 1U; r < rows.size(); ++r) {
        const auto& row = rows[r];
        if (row.resources != first.resources || row.memory != first.memory ||
            row.session_state_layout != first.session_state_layout || row.session_state_memory != first.session_state_memory ||
            row.execution_identity != first.execution_identity || row.step_id != first.step_id || row.op != first.op ||
            row.layer != first.layer || row.kernel_id != first.kernel_id || row.position != first.position + r ||
            row.reads_state != first.reads_state || row.writes_state != first.writes_state ||
            row.prepared_tensor_views || row.prepared_arena_views || row.logical_rows != 1U || row.request_concurrency != 1U ||
            !matches_io(first.reads, row.reads) || !matches_io(first.writes, row.writes) ||
            !matches_io(first.temporaries, row.temporaries)) return false;
        const auto actual = addresses(row);
        const auto offset = r * pitch;
        for (std::size_t i = 0; i < bases.size(); ++i) {
            if (actual[i].address < bases[i].address || actual[i].address - bases[i].address != offset ||
                actual[i].bytes != bases[i].bytes || actual[i].allocation_generation != memory.allocation_generation)
                return false;
        }
    }
    return true;
}

KnownSharedR2Views known_shared_prefill_views(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config) {
    if (rows.size() < 16U || rows.size() % 8U || rows.size() > 65535U)
        throw std::invalid_argument("known shared prefill rows require 8-row tiles");
    auto views = known_shared_rows_views(rows.first(8U), config);
    if (shared_prefill_uniform_owner(rows, config, views)) return views;
    const auto& s = views.shape;
    for (std::size_t t = 1; t < rows.size() / 8U; ++t) {
        const auto tile = known_shared_rows_views(rows.subspan(t * 8U, 8U), config);
        const auto rows_before = static_cast<std::uint64_t>(t) * 8U;
        if (tile.shape.input_stride_bytes != s.input_stride_bytes || tile.shape.output_stride_bytes != s.output_stride_bytes ||
            tile.shape.workspace_stride_bytes != s.workspace_stride_bytes ||
            tile.input.address != views.input.address + rows_before * s.input_stride_bytes ||
            tile.output.address != views.output.address + rows_before * s.output_stride_bytes ||
            tile.workspace.address != views.workspace.address + rows_before * s.workspace_stride_bytes ||
            tile.weights.gate_q8.address != views.weights.gate_q8.address || tile.weights.up_q8.address != views.weights.up_q8.address ||
            tile.weights.down_q8.address != views.weights.down_q8.address ||
            tile.weights.shared_gate_f32.address != views.weights.shared_gate_f32.address)
            throw std::invalid_argument("known shared prefill tiles are not one strided view");
    }
    return views;
}
// The shared-pre FP16 preimage pool: one slot per stream (gate|up may itself use tiled::scratch and grow it after the
// admission). Callers hold shared_pre_mutex() while they use a slot.
struct SharedPreSlot { void* p = nullptr; std::uint64_t bytes = 0; };
std::mutex& shared_pre_mutex() { static std::mutex mutex; return mutex; }
std::map<hipStream_t, SharedPreSlot>& shared_pre_slots() { static std::map<hipStream_t, SharedPreSlot> slots; return slots; }
bool known_shared_prefill_enqueue(std::span<const ExecutionDispatchContext> rows, const KnownSharedR2Views& views,
    hipStream_t stream, const HipSharedExpertLauncherConfig& config, bool first_barrier = false,
    int shared_pre_override = -1, const float* injected_gate_up = nullptr, int glu_pair_override = -1,
    unsigned paired_form = ~0U, SharedPreFixtureRoute* route = nullptr) {
    if (route) *route = {};
    const auto& s = views.shape;
    const auto at = [&](std::uint64_t r) {
        auto v = views;
        v.input.address += r * s.input_stride_bytes; v.output.address += r * s.output_stride_bytes;
        v.workspace.address += r * s.workspace_stride_bytes;
        return v;
    };
    // STRIX_PREFILL_DENSE_A8_ROWS=64 keeps the dense A8 projections at 64 rows per launch.
    static const std::uint32_t dense_env = [] {
        const char* v = ::strix::levers::raw("STRIX_PREFILL_DENSE_A8_ROWS");
        const int n = v ? std::atoi(v) : 256;
        return n == 64 || n == 128 ? static_cast<std::uint32_t>(n) : 256U;
    }();
    // The capability FP16 family (no dense A8) takes the same 256 (128)-row launches, run by launch_dense_f16.
    const std::uint32_t dense_wide = config.dense_a8_projections || config.capability_prompt_f16 ? dense_env : 0U;
    // Prompt row ladder and tail policy (strix/prompt_tail_plan.hpp); exact_rows is the incumbent ladder.
    const prompt_tail::Policy tail_policy = config.prefill_tail_mask32 ? prompt_tail::Policy::masked32 : prompt_tail::Policy::exact_rows;
    const prompt_tail::Ladder tail_ladder{dense_wide, 64U, config.dense_f16_prefill};
    // STRIX_QPF2K_DENSE=1: the rows of the >= 32-row stripes (launch_dense_f16 when dense_f16_prefill and not g64) in one
    // q8_rows::tiled launch per projection, same bits; the 16/8-row remainder keeps its launches.
    const bool code_epoch = q8_rows::tiled::bf16_code_epoch(config.prefill_q8_bf16);
    const std::uint64_t tiled_rows = config.dense_f16_prefill && (!config.prefill_q8_bf16 || code_epoch) &&
        !config.dense_g64_prefill && rows.size() / 32U * 32U >= q8_rows::tiled::min_rows()
        ? rows.size() / 32U * 32U : 0U;
    static const bool shared_pre_env = ::strix::qpf2k::flag("STRIX_QPF2K_SHARED_PRE", false, strix::EnvFlagMatch::exact);
    SharedDownTiledSite pre_site{};
    _Float16* pre_image = nullptr;
    unsigned* pre_overflow = nullptr;
    const auto pre_rows = static_cast<std::uint32_t>(tiled_rows);
    if ((shared_pre_override < 0 ? shared_pre_env : shared_pre_override != 0) &&
        !qpf2k::suppressed(qpf2k::Item::shared_pre) &&
        !qpf2k::suppressed(qpf2k::Item::dense) && !code_epoch && tiled_rows && q8_rows::tiled::site_enabled(32U) &&
        tiled_rows >= q8_rows::tiled::min_rows(32U)) {
        pre_site.segments = q8_rows::segments({{reinterpret_cast<const void*>(views.weights.down_q8.address), s.hidden}});
        pre_site.width = s.intermediate; pre_site.outputs = s.hidden;
        pre_site.input0 = reinterpret_cast<const unsigned char*>(views.workspace.address); pre_site.input_stride = s.workspace_stride_bytes;
        pre_site.output0 = reinterpret_cast<unsigned char*>(views.output.address); pre_site.output_stride = s.output_stride_bytes;
        if (q8_rows::tiled::supported(pre_site, pre_rows) && q8_rows::tiled::supported(pre_site, pre_rows, q8_rows::tiled::kPre)) {
            try {
                const std::lock_guard lock(shared_pre_mutex());
                auto& slot = shared_pre_slots()[stream];
                const auto bytes = (static_cast<std::uint64_t>(pre_rows) + 255U) / 256U * 256U *
                    q8_rows::tiled::scratch_pitch(s.intermediate) * 2U;
                if (slot.bytes < bytes) {
                    if (slot.p) {
                        check_hip(hipStreamSynchronize(stream), "shared pre scratch drain");
                        check_hip(hipFree(slot.p), "shared pre scratch release");
                        slot = {};
                    }
                    void* allocation = nullptr;
                    if (hipMalloc(&allocation, bytes) == hipSuccess) { slot.p = allocation; slot.bytes = bytes; }
                    else static_cast<void>(hipGetLastError());  // Consume this declined allocation's error before the default launches.
                }
                if (slot.bytes >= bytes) {
                    pre_overflow = q8_rows::dense_f16_overflow_counter();
                    const auto real_bytes = static_cast<std::uint64_t>(pre_rows) * q8_rows::tiled::scratch_pitch(s.intermediate) * 2U;
                    // Real rows are overwritten by the producer; unclamped kPre loads also need initialized padded rows.
                    if (bytes == real_bytes || hipMemsetAsync(static_cast<unsigned char*>(slot.p) + real_bytes, 0,
                        bytes - real_bytes, stream) == hipSuccess) pre_image = static_cast<_Float16*>(slot.p);
                    else static_cast<void>(hipGetLastError());
                }
            } catch (const std::exception&) {
                static_cast<void>(hipGetLastError());
                pre_image = nullptr;  // Admission failure keeps the complete default path.
            }
        }
    }
    // Paired gate|up (core/glu_pair.hpp): with the FP16 preimage admitted and the tiled gate|up admitted for the same rows,
    // the gate|up epilogue writes the preimage itself (same SiLU, RNE cast and overflow count as the pre-kernel) and the
    // activation pass shrinks to the scalar gate's dot. STRIX_QPF2K_GLU_PAIR: 0 = pre-kernel, 1 = paired (default form
    // rule), 2 = paired on form 0, 3 = paired with one wave per scalar gate. Failed checks keep the pre-kernel route.
    static const int glu_pair_env = strix::envcfg::integer("STRIX_QPF2K_GLU_PAIR", 1);
    const int glu_pair = glu_pair_override < 0 ? glu_pair_env : glu_pair_override;
    const auto fill_pair = [&](auto& site) {
        site.segments = q8_rows::segments({{reinterpret_cast<const void*>(views.weights.gate_q8.address), s.intermediate},
            {reinterpret_cast<const void*>(views.weights.up_q8.address), s.intermediate}});
        site.width = s.hidden; site.outputs = 2U * s.intermediate;
        site.input0 = reinterpret_cast<const unsigned char*>(views.input.address); site.input_stride = s.input_stride_bytes;
        site.a16 = pre_image; site.overflow = pre_overflow; site.injected = injected_gate_up;
    };
    const bool paired_requested = glu_pair >= 1 && glu_pair <= 3;
    bool paired = false;
    if (pre_image && paired_requested && q8_rows::tiled::site_enabled(16U) && tiled_rows >= q8_rows::tiled::min_rows(16U)) {
        SharedGluPairTiledSite<> site{};
        fill_pair(site);
        paired = q8_rows::tiled::supported(site, pre_rows);
    }
    if (route) {
        route->producer = paired ? SharedPreProducer::paired : pre_image ? SharedPreProducer::pre_kernel
            : SharedPreProducer::complete_activation;
        if (paired) route->fallback = SharedPreFallback::none;
        else if (pre_image) {
            if (!paired_requested) route->fallback = SharedPreFallback::pair_disabled;
            else if (!q8_rows::tiled::site_enabled(16U)) route->fallback = SharedPreFallback::pair_site_disabled;
            else if (tiled_rows < q8_rows::tiled::min_rows(16U)) route->fallback = SharedPreFallback::pair_short_rows;
            else route->fallback = SharedPreFallback::pair_unsupported;
        } else if (!(shared_pre_override < 0 ? shared_pre_env : shared_pre_override != 0))
            route->fallback = SharedPreFallback::disabled;
        else if (qpf2k::suppressed(qpf2k::Item::shared_pre) || qpf2k::suppressed(qpf2k::Item::dense))
            route->fallback = SharedPreFallback::suppressed;
        else if (!tiled_rows) route->fallback = SharedPreFallback::short_rows;
        else route->fallback = SharedPreFallback::preimage_unavailable;
    }
    const auto tiled = [&](bool down) -> std::uint64_t {
        if (!tiled_rows || !q8_rows::tiled::site_enabled(down ? 32U : 16U) || tiled_rows < q8_rows::tiled::min_rows(down ? 32U : 16U)) return 0U;
        const auto n = static_cast<std::uint32_t>(tiled_rows);
        if (!down && paired) {
            const unsigned form = paired_form != ~0U ? paired_form : glu_pair == 2 ? 0U : ~0U;
            // Same any-order rule as the FP32 gate|up below (it reads only the MoE input).
            if (injected_gate_up) {
                SharedGluPairTiledSite<true> site{};
                fill_pair(site);
                q8_rows::tiled::launch(site, n, stream, strix_any_order_enabled(), ~0U, 0U, form, route ? &route->form : nullptr);
            } else {
                SharedGluPairTiledSite<> site{};
                fill_pair(site);
                q8_rows::tiled::launch(site, n, stream, strix_any_order_enabled(), ~0U, 0U, form, route ? &route->form : nullptr);
            }
            check_hip(hipGetLastError(), "known shared prefill paired gate|up launch");
            return tiled_rows;
        }
        if (down && pre_image) {
            q8_rows::tiled::launch_projection<SharedDownTiledSite, q8_rows::tiled::kPre>(pre_site, pre_rows, stream, false,
                q8_rows::tiled::form<SharedDownTiledSite>(q8_rows::tiled::kPre), q8_rows::tiled::raster(q8_rows::tiled::kPre), pre_image);
        } else if (down) {
            SharedDownTiledSite site{};
            site.segments = q8_rows::segments({{reinterpret_cast<const void*>(views.weights.down_q8.address), s.hidden}});
            site.width = s.intermediate; site.outputs = s.hidden;
            site.input0 = reinterpret_cast<const unsigned char*>(views.workspace.address); site.input_stride = s.workspace_stride_bytes;
            site.output0 = reinterpret_cast<unsigned char*>(views.output.address); site.output_stride = s.output_stride_bytes;
            if (!q8_rows::tiled::supports_prefill_operand(site, n, code_epoch)) return 0U;
            q8_rows::tiled::launch_prefill_operand(site, n, stream, code_epoch);
        } else {
            SharedExpertGateAndUpTiledSite site{};
            site.segments = q8_rows::segments({{reinterpret_cast<const void*>(views.weights.gate_q8.address), s.intermediate},
                {reinterpret_cast<const void*>(views.weights.up_q8.address), s.intermediate}});
            site.width = s.hidden; site.outputs = 2U * s.intermediate;
            site.input0 = reinterpret_cast<const unsigned char*>(views.input.address); site.input_stride = s.input_stride_bytes;
            site.output0 = reinterpret_cast<unsigned char*>(views.workspace.address); site.output_stride = s.workspace_stride_bytes;
            if (!q8_rows::tiled::supports_prefill_operand(site, n, code_epoch)) return 0U;
            // Any-order reads only the MoE input, independent of the router's top-k.
            q8_rows::tiled::launch_prefill_operand(site, n, stream, code_epoch, strix_any_order_enabled());
        }
        check_hip(hipGetLastError(), "known shared prefill tiled projection launch");
        return tiled_rows;
    };
    const auto each_width = [&](bool down) {
        for (std::uint64_t r = tiled(down); r < rows.size();) {
            const auto left = rows.size() - r;
            // Detached: the first launch follows a cross-stream wait and keeps its barrier (the rest as before).
            const bool any = !(first_barrier && !down && r == 0U);
            // The shared plan's ladder (narrow width 64) and tail policy; exact_rows is the incumbent ladder.
            const auto step = prompt_tail::next(static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(left), tail_ladder, tail_policy);
            switch (step.valid) {
            case 256U: known_shared_engine_projection<256U>(down, at(r), stream, config, any, tail_policy); break;
            case 128U: known_shared_engine_projection<128U>(down, at(r), stream, config, any, tail_policy); break;
            case 64U: known_shared_engine_projection<64U>(down, at(r), stream, config, any, tail_policy); break;
            case 32U: known_shared_engine_projection<32U>(down, at(r), stream, config, any, tail_policy); break;
            case 24U: known_shared_engine_projection<24U>(down, at(r), stream, config, any, tail_policy); break;
            case 16U: known_shared_engine_projection<16U>(down, at(r), stream, config, any, tail_policy); break;
            default: known_shared_engine_projection<8U>(down, at(r), stream, config, any, tail_policy); break;
            }
            r += step.valid;
        }
    };
    if (paired) {
        // The shared gate's dot first (it reads only the input): the paired gate|up then writes the FP16 preimage just
        // before its down reads it, still MALL-resident (a dot between them evicts it: down +6 % measured).
        const auto* weights = reinterpret_cast<const void*>(views.weights.shared_gate_f32.address);
        const bool serial_order = shared_gate_serial_order();
        const bool wave_gate = glu_pair == 3 && serial_order;
        if (route) route->wave_gate = wave_gate;
        if (wave_gate) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_gate_wave_kernel,
                dim3((pre_rows + kSharedGateRowsPerBlock - 1U) / kSharedGateRowsPerBlock),
                dim3(32U * kSharedGateRowsPerBlock), 0, stream, views.workspace.address, s.workspace_stride_bytes,
                views.input.address, s.input_stride_bytes, weights, config.intermediate_size, config.hidden_size, pre_rows);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_gate_dot_kernel, dim3(1U, pre_rows), dim3(kThreads), 0, stream,
                views.workspace.address, s.workspace_stride_bytes, views.input.address, s.input_stride_bytes,
                weights, config.intermediate_size, config.hidden_size, serial_order);
        }
        check_hip(hipGetLastError(), "known shared prefill shared gate dot launch");
    }
    each_width(false);
    // Diagnostic injection is after the real gate|up transaction and before either activation producer. Paired rows
    // read the injection in their epilogue; only the other rows take the copy (it would overwrite the gate's float).
    const std::uint64_t injected_from = paired ? pre_rows : 0U;
    if (injected_gate_up && injected_from < rows.size())
        check_hip(hipMemcpy2DAsync(reinterpret_cast<void*>(views.workspace.address + injected_from * s.workspace_stride_bytes),
            s.workspace_stride_bytes, injected_gate_up + injected_from * 2U * s.intermediate, 2U * s.intermediate * sizeof(float),
            2U * s.intermediate * sizeof(float), rows.size() - injected_from, hipMemcpyDeviceToDevice, stream),
            "shared pre diagnostic gate/up injection");
    if (pre_image) {
        static std::atomic<bool> witnessed{false};
        if (!witnessed.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "qpf2k shared pre active (rows %u, stream %p, glu pair %d)\n", pre_rows, static_cast<void*>(stream),
                paired ? 1 : 0);
        if (!paired) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_pre_kernel,
            dim3((config.intermediate_size + kThreads - 1U) / kThreads, pre_rows),
            dim3(kThreads), 0, stream, views.workspace.address, s.workspace_stride_bytes, views.input.address,
            s.input_stride_bytes, reinterpret_cast<const void*>(views.weights.shared_gate_f32.address),
            config.intermediate_size, config.hidden_size, pre_image, pre_rows, pre_overflow, shared_gate_serial_order());
        check_hip(hipGetLastError(), "known shared prefill activation/scalar pre launch");
        if (pre_rows < rows.size()) {
            const auto tail = at(pre_rows);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_kernel,
                dim3((config.intermediate_size + kThreads - 1U) / kThreads, static_cast<unsigned>(rows.size() - pre_rows)),
                dim3(kThreads), 0, stream, tail.workspace.address, s.workspace_stride_bytes, tail.input.address,
                s.input_stride_bytes, reinterpret_cast<const void*>(views.weights.shared_gate_f32.address),
                config.intermediate_size, config.hidden_size, shared_gate_serial_order());
        }
    } else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_kernel,
        dim3((config.intermediate_size + kThreads - 1U) / kThreads, static_cast<unsigned>(rows.size())),
        dim3(kThreads), 0, stream, views.workspace.address, s.workspace_stride_bytes, views.input.address,
        s.input_stride_bytes, reinterpret_cast<const void*>(views.weights.shared_gate_f32.address),
        config.intermediate_size, config.hidden_size, shared_gate_serial_order());
    check_hip(hipGetLastError(), "known shared prefill activation/scalar launch");
    each_width(true);
    return pre_image != nullptr;
}
} // namespace

unsigned shared_expert_shared_pre_fixture_overflow_count() { return q8_rows::dense_f16_overflow_count(); }

// Explicit fixture seam, independent of the immutable production environment parser; admission is still mandatory.
bool shared_expert_shared_pre_fixture_launch(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config, bool shared_pre, const float* injected_gate_up, int glu_pair,
    unsigned paired_form, SharedPreFixtureRoute* route) {
    const auto views = known_shared_prefill_views(rows, config);
    const auto stream = known_shared_rows_stream();
    check_hip(hipPeekAtLastError(), "shared pre fixture stale launch error");
    return known_shared_prefill_enqueue(rows, views, stream, config, false, shared_pre ? 1 : 0, injected_gate_up, glu_pair,
        paired_form, route);
}
std::vector<std::uint16_t> shared_expert_shared_pre_fixture_a16(void* raw_stream, std::uint32_t rows, std::uint32_t features) {
    const auto stream = static_cast<hipStream_t>(raw_stream);
    const auto pitch = static_cast<std::uint64_t>(q8_rows::tiled::scratch_pitch(features));
    std::vector<std::uint16_t> image(static_cast<std::size_t>(rows * pitch)), result;
    {
        const std::lock_guard lock(shared_pre_mutex());
        const auto it = shared_pre_slots().find(stream);
        if (it == shared_pre_slots().end() || !it->second.p || it->second.bytes < image.size() * 2U)
            throw std::logic_error("shared pre fixture: no preimage slot for this stream");
        check_hip(hipStreamSynchronize(stream), "shared pre fixture preimage drain");
        check_hip(hipMemcpy(image.data(), it->second.p, image.size() * 2U, hipMemcpyDeviceToHost), "shared pre fixture preimage read");
    }
    result.reserve(static_cast<std::size_t>(rows) * features);
    for (std::uint64_t r = 0; r < rows; ++r)
        result.insert(result.end(), image.begin() + static_cast<std::ptrdiff_t>(r * pitch),
            image.begin() + static_cast<std::ptrdiff_t>(r * pitch + features));
    return result;
}

void shared_expert_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config) {
    static_cast<void>(known_shared_prefill_views(rows, config));
    static_cast<void>(known_shared_rows_stream());
}
void shared_expert_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config) {
    const auto views = known_shared_prefill_views(rows, config);
    const auto stream = known_shared_rows_stream();
    check_hip(hipPeekAtLastError(), "known shared prefill stale launch error");
    known_shared_prefill_enqueue(rows, views, stream, config);
}

void shared_expert_known_prefill_rows_launch_detached(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config, void* raw_stream, std::uintptr_t workspace, std::uint64_t workspace_bytes) {
    auto views = known_shared_prefill_views(rows, config);
    const auto stream = static_cast<hipStream_t>(raw_stream);
    // Same admission as the launch on the owner's stream (explicit eager stream, no capture), then the own workspace.
    static_cast<void>(known_shared_rows_stream());
    // Compact rows: one row's workspace view rounded up to 256 bytes (the arena's row stride spans the whole row view).
    const auto row_bytes = resolve_dispatch_temporary(rows[0], 0).bytes;
    const auto stride = core::physical_row_stride((row_bytes + 255U) / 256U * 256U, rows.size(), 256U);
    if (!stream || !workspace || workspace % 256U || !row_bytes || row_bytes > views.shape.workspace_stride_bytes ||
        stride > UINT64_MAX / rows.size() || workspace_bytes < stride * rows.size() || workspace_bytes > UINTPTR_MAX - workspace)
        throw std::invalid_argument("detached known shared prefill workspace is invalid");
    for (const auto& r : rows) {
        const auto input = resolve_dispatch_read(r, 0), output = resolve_dispatch_write(r, 0);
        for (const auto& owned : {input, output})
            if (owned.address < workspace + workspace_bytes && workspace < owned.address + owned.bytes)
                throw std::invalid_argument("detached known shared prefill workspace aliases row storage");
    }
    views.workspace.address = workspace; views.shape.workspace_stride_bytes = stride;
    check_hip(hipPeekAtLastError(), "detached known shared prefill stale launch error");
    known_shared_prefill_enqueue(rows, views, stream, config, true);
}

void shared_expert_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config) {
    if (rows.size() == 2U) {
        shared_expert_known_window_r2_preflight(std::span<const ExecutionDispatchContext, 2>(rows.data(), 2), config);
        return;
    }
    static_cast<void>(known_shared_rows_views(rows, config));
    static_cast<void>(known_shared_rows_stream());
    require_known_shared_a8(rows.size(), config);
}
void shared_expert_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config) {
    if (rows.size() == 2U) {
        shared_expert_known_window_r2_launch(std::span<const ExecutionDispatchContext, 2>(rows.data(), 2), config);
        return;
    }
    const auto views = known_shared_rows_views(rows, config);
    const auto stream = known_shared_rows_stream();
    require_known_shared_a8(rows.size(), config);
    check_hip(hipPeekAtLastError(), "known-window shared rows stale launch error");
    std::array<const float*, 8> gates{};
    const auto* routed = known_shared_routed_gates(rows, views, stream, gates) ? gates.data() : nullptr;
    if (rows.size() == 4U) known_shared_rows_enqueue<4U>(views, stream, config, true, routed);
    else known_shared_rows_enqueue<8U>(views, stream, config, true, routed);
}
void shared_expert_known_window_rows_launch_detached(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config, void* raw_stream, std::uintptr_t workspace, std::uint64_t workspace_bytes) {
    const auto stream = static_cast<hipStream_t>(raw_stream);
    if (rows.size() != 2U && rows.size() != 4U && rows.size() != 8U)
        throw std::invalid_argument("detached known-window shared rows require 2, 4 or 8 rows");
    auto views = rows.size() == 2U ?
        known_shared_r2_views(std::span<const ExecutionDispatchContext, 2>(rows.data(), 2), config) :
        known_shared_rows_views(rows, config);
    require_known_shared_a8(rows.size(), config);
    // The rows keep their arena layout (row r at r * stride) in the caller's own workspace: the arena may
    // reuse the step's workspace for the steps that now run alongside it.
    const auto stride = views.shape.workspace_stride_bytes;
    if (!stream || !workspace || workspace % 256U || stride % 256U || !views.workspace.bytes ||
        views.workspace.bytes > stride * rows.size() || workspace_bytes < views.workspace.bytes ||
        workspace_bytes > UINTPTR_MAX - workspace)
        throw std::invalid_argument("detached known-window shared rows workspace is invalid");
    for (const auto& r : rows) {
        const auto input = resolve_dispatch_read(r, 0), output = resolve_dispatch_write(r, 0);
        for (const auto& owned : {input, output})
            if (owned.address < workspace + workspace_bytes && workspace < owned.address + owned.bytes)
                throw std::invalid_argument("detached known-window shared workspace aliases row storage");
    }
    views.workspace.address = workspace;
    check_hip(hipPeekAtLastError(), "detached known-window shared rows stale launch error");
    // The first kernel follows a cross-stream wait, so it keeps its barrier.
    // The router ran on the owner's stream before the detach fork event this stream waits on. The slots
    // follow the route weights, rewritten only by the next layer's router, which runs after the join.
    // R2 takes the R4 / R8 form (routed gates, else the activation/scalar launch).
    const auto* scope = current_hip_launch_context();
    std::array<const float*, 8> gates{};
    const bool may_consume = rows.size() != 2U || known_shared_r2_router_gate_enabled();
    const auto* routed = scope && may_consume && known_shared_routed_gates(rows, views, scope->stream, gates) ? gates.data() : nullptr;
    if (rows.size() == 2U) known_shared_rows_enqueue<2U>(views, stream, config, false, routed);
    else if (rows.size() == 4U) known_shared_rows_enqueue<4U>(views, stream, config, false, routed);
    else known_shared_rows_enqueue<8U>(views, stream, config, false, routed);
}
void shared_expert_known_window_r2_launch(std::span<const ExecutionDispatchContext, 2> rows,
    const HipSharedExpertLauncherConfig& config) {
    const auto views = known_shared_r2_views(rows, config);
    const auto* scope = current_hip_launch_context();
    if (!scope || scope->graph_capture || !scope->stream || scope->stream == hipStreamLegacy ||
        scope->stream == hipStreamPerThread)
        throw std::invalid_argument("known-window shared R2 requires explicit eager owned stream");
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(scope->stream, &capture), "known-window shared R2 capture query");
    if (capture != hipStreamCaptureStatusNone && !(capture == hipStreamCaptureStatusActive &&
        dist::lockstep::WindowRecording::owns(scope->stream)))
        throw std::invalid_argument("known-window shared R2 cannot run during capture");
    check_hip(hipPeekAtLastError(), "known-window shared R2 stale launch error");
    require_known_shared_a8(2U, config);
    // The R4 / R8 form: the router's gate records when every row has one (STRIX_ROUTER_SHARED_GATE), else the
    // activation and F32 scalar gate in one launch, the per-row kernels' arithmetic.
    std::array<const float*, 8> gates{};
    const auto* routed = known_shared_r2_router_gate_enabled() &&
        known_shared_routed_gates(rows, views, scope->stream, gates) ? gates.data() : nullptr;
    known_shared_rows_enqueue<2U>(views, scope->stream, config, true, routed);
}
namespace {
// Cohort: the projections of all segments' rows through per-row pointers (each row exactly as in its
// own window), the activation/scalar kernel per segment over its own strided rows.
void* shared_cohort_padding(hipStream_t stream,std::uint64_t bytes) {
    struct Buffer {void* memory=nullptr;std::uint64_t bytes=0;};
    static std::mutex mutex;
    static std::map<hipStream_t,Buffer> buffers;
    const std::lock_guard lock(mutex);
    auto& b=buffers[stream];
    if(b.bytes<bytes) {
        if(b.memory) {check_hip(hipStreamSynchronize(stream),"drain shared cohort padding");check_hip(hipFree(b.memory),"free shared cohort padding");}
        check_hip(hipMalloc(&b.memory,bytes),"allocate shared cohort padding");b.bytes=bytes;
    }
    return b.memory;
}
// One cohort row: its addresses as each phase derives them (gate/up and down use the lead segment's strides,
// the activation/scalar kernel its own segment's strides, exactly as the per-segment form did).
struct SharedCohortRow {
    std::uint64_t input, workspace, output, act_input, act_workspace;
};
// Rows of one launch tile: 4 and 8 exact, 9..16 and 17..32 padded to 16 / 32.
template <class Body> void shared_cohort_by_rows(std::size_t rows, Body&& body) {
    if (rows == 4U) body.template operator()<4U>();
    else if (rows == 8U) body.template operator()<8U>();
    else if (rows <= 16U) body.template operator()<16U>();
    else body.template operator()<32U>();
}
template <unsigned Rows>
void known_shared_cohort_gate_up(std::span<const SharedCohortRow> rows, const KnownSharedR2Views& lead, hipStream_t stream,
    const HipSharedExpertLauncherConfig& config) {
    const auto& s = lead.shape;
    const auto& weights = lead.weights;
    SharedExpertGateAndUpRowsSite<Rows> site{};
    site.segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.gate_q8.address), s.intermediate},
        {reinterpret_cast<const void*>(weights.up_q8.address), s.intermediate}});
    site.segments.types[0] = q8_rows::segment_type(weights.gate_type);
    site.segments.types[1] = q8_rows::segment_type(weights.up_type);
    site.width = s.hidden; site.outputs = 2U * s.intermediate;
    unsigned row = 0;
    for (const auto& r : rows) {
        site.input[row] = reinterpret_cast<const void*>(r.input);
        site.output[row++] = reinterpret_cast<float*>(r.workspace);
    }
    if constexpr(Rows>8U) if(row<Rows) {
        auto* sink=static_cast<float*>(shared_cohort_padding(stream,static_cast<std::uint64_t>(Rows-row)*2U*s.intermediate*sizeof(float)));
        for(auto r=row;r<Rows;++r) {site.input[r]=site.input[0];site.output[r]=sink+static_cast<std::uint64_t>(r-row)*2U*s.intermediate;}
    }
    // The first kernel follows a cross-stream wait, so it keeps its barrier.
    q8_rows::launch(site, config.dense_a8_projections, stream, false);
    check_hip(hipGetLastError(), "known-window cohort shared gate/up launch");
}
template <unsigned Rows>
void known_shared_cohort_down(std::span<const SharedCohortRow> rows, const KnownSharedR2Views& lead, hipStream_t stream,
    const HipSharedExpertLauncherConfig& config) {
    const auto& s = lead.shape;
    SharedDownRowsSite<Rows> site{};
    site.segments = q8_rows::segments({{reinterpret_cast<const void*>(lead.weights.down_q8.address), s.hidden}});
    site.segments.types[0] = q8_rows::segment_type(lead.weights.down_type);
    site.width = s.intermediate; site.outputs = s.hidden;
    unsigned row = 0;
    for (const auto& r : rows) {
        site.input[row] = reinterpret_cast<const void*>(r.workspace);
        site.gate[row] = reinterpret_cast<const float*>(r.workspace) + s.intermediate;
        site.output[row++] = reinterpret_cast<std::uint16_t*>(r.output);
    }
    if constexpr(Rows>8U) if(row<Rows) {
        auto* sink=static_cast<std::uint16_t*>(shared_cohort_padding(stream,static_cast<std::uint64_t>(Rows-row)*s.hidden*sizeof(std::uint16_t)));
        for(auto r=row;r<Rows;++r) {site.input[r]=site.input[0];site.gate[r]=site.gate[0];site.output[r]=sink+static_cast<std::uint64_t>(r-row)*s.hidden;}
    }
    q8_rows::launch(site, config.dense_a8_projections, stream);
    check_hip(hipGetLastError(), "known-window cohort shared down launch");
}
// The rows of every session. Up to kCohortNarrowRows rows run as one tile (the narrow band's launches); a wider
// cohort runs full 32-row tiles plus the tail tile, each projection's tiles back to back (its weights stay in
// cache), so every row keeps the arithmetic of a narrow tile.
void known_shared_cohort_enqueue(std::span<const KnownSharedR2Views> segments, std::span<const unsigned> counts,
    hipStream_t stream, const HipSharedExpertLauncherConfig& config) {
    const auto& lead = segments[0];
    const auto& s = lead.shape;
    const auto at = [](KnownSharedSpan span, std::uint64_t stride, unsigned r) { return span.address + r * stride; };
    std::array<SharedCohortRow, kCohortOperatorMaxRows> all{};
    std::size_t total = 0;
    for (std::size_t k = 0; k < segments.size(); ++k)
        for (unsigned r = 0; r < counts[k]; ++r)
            all[total++] = {at(segments[k].input, s.input_stride_bytes, r), at(segments[k].workspace, s.workspace_stride_bytes, r),
                at(segments[k].output, s.output_stride_bytes, r), at(segments[k].input, segments[k].shape.input_stride_bytes, r),
                at(segments[k].workspace, segments[k].shape.workspace_stride_bytes, r)};
    const std::span<const SharedCohortRow> rows(all.data(), total);
    const auto tiles = [&](auto&& body) {
        for (std::size_t first = 0; first < total; first += kCohortNarrowRows)
            body(rows.subspan(first, std::min<std::size_t>(kCohortNarrowRows, total - first)));
    };
    tiles([&](std::span<const SharedCohortRow> tile) {
        shared_cohort_by_rows(tile.size(), [&]<unsigned Rows>() { known_shared_cohort_gate_up<Rows>(tile, lead, stream, config); });
    });
    // One launch per 32-row tile for the rows of every session (STRIX_COHORT_SHARED_ACT_MERGED=0: one launch per
    // session; in-process A/B: STRIX_COHORT_AB_OFF=sharedact).
    static const bool merged_activation = strix::envcfg::flag("STRIX_COHORT_SHARED_ACT_MERGED", true);
    if (merged_activation && !known_window_cohort_feature_off("sharedact")) tiles([&](std::span<const SharedCohortRow> tile) {
        SharedActivationRowsSite site{};
        unsigned row = 0;
        for (const auto& r : tile) {
            site.workspace[row] = r.act_workspace;
            site.input[row++] = r.act_input;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_site_kernel,
            dim3((config.intermediate_size + kThreads - 1U) / kThreads, row), dim3(kThreads), 0, stream, site,
            reinterpret_cast<const void*>(lead.weights.shared_gate_f32.address), config.intermediate_size, config.hidden_size, shared_gate_serial_order());
        check_hip(hipGetLastError(), "known-window cohort shared activation/scalar rows launch");
    });
    else for (std::size_t k = 0; k < segments.size(); ++k) {
        const auto& views = segments[k];
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_kernel, dim3((config.intermediate_size + kThreads - 1U) / kThreads, counts[k]),
            dim3(kThreads), 0, stream, views.workspace.address, views.shape.workspace_stride_bytes, views.input.address,
            views.shape.input_stride_bytes, reinterpret_cast<const void*>(views.weights.shared_gate_f32.address),
            config.intermediate_size, config.hidden_size, shared_gate_serial_order());
        check_hip(hipGetLastError(), "known-window cohort shared activation/scalar launch");
    }
    tiles([&](std::span<const SharedCohortRow> tile) {
        shared_cohort_by_rows(tile.size(), [&]<unsigned Rows>() { known_shared_cohort_down<Rows>(tile, lead, stream, config); });
    });
    if (config.prefetch_q8 && config.prefetch_stats)
        config.prefetch_stats->dispatched_projections.fetch_add(3U, std::memory_order_relaxed);
}
} // namespace

void shared_expert_known_window_cohort_launch(std::span<const std::span<const ExecutionDispatchContext>> segments,
    const HipSharedExpertLauncherConfig& config, void* raw_stream, std::uintptr_t workspace, std::uint64_t workspace_bytes) {
    const auto stream = static_cast<hipStream_t>(raw_stream);
    if (segments.size() < 2U || segments.size() > kCohortOperatorMaxSessions || !stream)
        throw std::invalid_argument("known-window cohort shared rows require two to sixty-four sessions and a stream");
    std::array<KnownSharedR2Views, kCohortOperatorMaxSessions> views{};
    std::array<unsigned, kCohortOperatorMaxSessions> counts{};
    unsigned total = 0;
    std::uint64_t workspace_extent = 0;
    for (std::size_t k = 0; k < segments.size(); ++k) {
        const auto rows = segments[k];
        if (rows.size() != 2U && rows.size() != 4U && rows.size() != 8U)
            throw std::invalid_argument("known-window cohort shared segments require 2, 4 or 8 rows");
        // Every session segment passes the complete single-session admission.
        views[k] = rows.size() == 2U ? known_shared_r2_views(std::span<const ExecutionDispatchContext, 2>(rows.data(), 2), config) :
            known_shared_rows_views(rows, config);
        counts[k] = static_cast<unsigned>(rows.size());
        const auto& a = views[0]; const auto& b = views[k];
        if (b.weights.gate_q8.address != a.weights.gate_q8.address || b.weights.up_q8.address != a.weights.up_q8.address ||
            b.weights.down_q8.address != a.weights.down_q8.address ||
            b.weights.shared_gate_f32.address != a.weights.shared_gate_f32.address ||
            b.shape.hidden != a.shape.hidden || b.shape.intermediate != a.shape.intermediate ||
            b.shape.workspace_stride_bytes != a.shape.workspace_stride_bytes || *rows[0].layer != *segments[0][0].layer)
            throw std::invalid_argument("known-window cohort shared segments differ in layer, weights or row layout");
        total += counts[k];
        workspace_extent += b.shape.workspace_stride_bytes * counts[k];
    }
    if (total != 4U && total != 8U && (total<9U || total>kCohortOperatorMaxRows))
        throw std::invalid_argument("known-window cohort shared rows require 4, 8 or 9..128 rows");
    // More than 8 rows: dense A8, or the exact FP32 Q8 wide forms (every row bitwise its R1 = 1..8-row arithmetic,
    // tests/hip_q8_rows_projection_tests.hip) while no lossy copy read only by the 1..8-row forms is registered.
    if(total>8U && !config.dense_a8_projections && (config.dense_f16_prefill ||
        !known_window_exact_wide_rows(q6p::q8_copy_count() != 0U || q6p::iu4::count() != 0U || q6p::iu4::tap_active())))
        throw std::invalid_argument("wide shared cohort requires dense A8 or exact Q8 wide rows");
    require_known_shared_a8(total, config);
    if (workspace) {
        // Detached: every segment's rows keep their arena stride in the caller's own workspace, one after another.
        const auto stride = views[0].shape.workspace_stride_bytes;
        if (workspace % 256U || stride % 256U || workspace_bytes < workspace_extent || workspace_bytes > UINTPTR_MAX - workspace)
            throw std::invalid_argument("known-window cohort shared workspace is invalid");
        std::uint64_t offset = 0;
        for (std::size_t k = 0; k < segments.size(); ++k) {
            for (const auto& r : segments[k]) {
                const auto input = resolve_dispatch_read(r, 0), output = resolve_dispatch_write(r, 0);
                for (const auto& owned : {input, output})
                    if (owned.address < workspace + workspace_bytes && workspace < owned.address + owned.bytes)
                        throw std::invalid_argument("known-window cohort shared workspace aliases row storage");
            }
            views[k].workspace.address = workspace + offset;
            offset += stride * counts[k];
        }
    }
    check_hip(hipPeekAtLastError(), "known-window cohort shared rows stale launch error");
    const std::span<const KnownSharedR2Views> all(views.data(), segments.size());
    const std::span<const unsigned> sizes(counts.data(), segments.size());
    known_shared_cohort_enqueue(all, sizes, stream, config);
}
} // namespace strix

namespace strix {
namespace {
struct ServingSharedPointers {
    std::uintptr_t input[4]{}, output[4]{}, workspace[4]{};
};
struct ServingSharedPrepared { KnownSharedR2Views views; ServingSharedPointers pointers; };
ServingSharedPrepared prepare_serving_shared(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config,HipSharedServingStaging staging) {
    // Dimensions are the retained model's contract (staging.geometry); Flash Next (2560, 640) keeps the former literals.
    const auto& g=staging.geometry;
    if ((rows.size()!=2U && rows.size()!=4U) || rows.size()>staging.capacity_rows || !g.admitted() ||
        config.hidden_size!=g.hidden || config.intermediate_size!=g.intermediate || config.activation!=HipActivationStorage::bf16 ||
        !staging.address || staging.address%256U || !staging.allocation_generation ||
        staging.bytes!=hip_shared_serving_staging_bytes(staging.capacity_rows,g) || staging.bytes>UINTPTR_MAX-staging.address)
        throw std::invalid_argument("shared serving cohort has invalid rows, geometry or staging");
    require_known_shared_a8(rows.size(),config);
    KnownWindowGeometry serial_geometry;
    serial_geometry.hidden=g.hidden; serial_geometry.shared_intermediate=g.intermediate;
    const std::string serial_base=serial_geometry.shared_base();
    ServingSharedPrepared result;
    const auto range=[](KnownSharedSpan v) {
        if(!v.address || !v.bytes || v.bytes>UINTPTR_MAX-v.address)
            throw std::invalid_argument("shared serving cohort has an invalid retained range");
    };
    std::array<KnownSharedSpan,12> writes{}, reads{};
    std::array<RuntimeTensorBinding,4> weights{};
    const auto& first=rows.front();
    for(std::size_t row=0;row<rows.size();++row) {
        const auto& context=rows[row];
        if(context.logical_rows!=1U || context.request_concurrency!=1U || !context.execution_identity ||
            context.execution_identity!=first.execution_identity || context.step_id!=first.step_id || !context.layer || context.layer!=first.layer ||
            !context.kernel_id || context.kernel_id!=first.kernel_id || context.reads_state!=PersistentState::none ||
            context.writes_state!=PersistentState::none || !context.resources || !context.resources->model_weights ||
            !context.resources->model_weights->model_content_identity.valid() ||
            context.resources->model_weights->model_content_identity!=first.resources->model_weights->model_content_identity)
            throw std::invalid_argument("shared serving cohort original C1 step or model differs");
        const std::string_view base=serial_base; // e.g. hip.shared_expert.bf16.h2560.m640.r1.c1 for Flash Next
        const auto actual=*context.kernel_id;
        const bool exact=config.prefetch_q8 ? actual.size()==base.size()+shared_expert_prefetch::kernel_suffix.size() &&
            actual.starts_with(base) && actual.ends_with(shared_expert_prefetch::kernel_suffix) : actual==base;
        if(!exact)
            throw std::invalid_argument("shared serving cohort requires the exact selected serial shared ID");
        const auto prepared=prepare_shared_expert(context,const_cast<HipSharedExpertLauncherConfig*>(&config));
        const std::array<TensorPair,4> tensors{prepared.tensors.gate,prepared.tensors.up,prepared.tensors.down,prepared.tensors.shared_gate};
        for(std::size_t i=0;i<tensors.size();++i) {
            const auto& t=tensors[i]; const auto& w=*t.runtime;
            if(t.manifest->ggml_type!=(i==3U?0U:8U) || !w.allocation_generation || w.address%16U ||
                t.manifest->absolute_offset%16U)
                throw std::invalid_argument("shared serving cohort requires aligned Q8 matrices and F32 scalar");
            const auto& dims=t.manifest->dimensions;
            const auto width=i==2U?g.intermediate:g.hidden;
            const auto outputs=i==3U?1U:(i==2U?g.hidden:g.intermediate);
            if(t.manifest->layer!=context.layer || dims.empty() || dims[0]!=width ||
                (i==3U ? !(dims.size()==1U || (dims.size()==2U && dims[1]==1U)) : !(dims.size()==2U && dims[1]==outputs)) ||
                t.manifest->byte_size<required_weight_bytes(weight_kind(t.manifest->ggml_type),width,outputs))
                throw std::invalid_argument("shared serving cohort tensor shape or source extent differs");
            range({w.address,w.bytes});
            if(!row) weights[i]=w;
            else if(w.tensor_index!=weights[i].tensor_index || w.storage!=weights[i].storage || w.address!=weights[i].address ||
                w.bytes!=weights[i].bytes || w.allocation_generation!=weights[i].allocation_generation || w.owner_node!=weights[i].owner_node)
                throw std::invalid_argument("shared serving cohort actual immutable weight owners differ");
        }
        const KnownSharedSpan input{prepared.input.address,prepared.input.bytes};
        const KnownSharedSpan output{prepared.output.address,prepared.output.bytes};
        const KnownSharedSpan work{prepared.temporary.address,prepared.temporary.bytes};
        range(input); range(output); range(work);
        if(input.address%16U || output.address%16U || work.address%16U)
            throw std::invalid_argument("shared serving cohort row view is misaligned");
        result.pointers.input[row]=input.address; result.pointers.output[row]=output.address; result.pointers.workspace[row]=work.address;
        reads[row]=input; writes[2U*row]=output; writes[2U*row+1U]=work;
    }
    for(std::size_t i=0;i<4U;++i) reads[rows.size()+i]={weights[i].address,weights[i].bytes};
    const KnownSharedSpan pool{staging.address,staging.bytes};
    for(std::size_t i=0;i<rows.size()+4U;++i) {
        if(known_shared_overlap(pool,reads[i])) throw std::invalid_argument("shared serving staging aliases a request input or weight");
        for(std::size_t j=0;j<2U*rows.size();++j)
            if(known_shared_overlap(writes[j],reads[i])) throw std::invalid_argument("shared serving cohort writable/read alias");
    }
    for(std::size_t i=0;i<2U*rows.size();++i) {
        if(known_shared_overlap(pool,writes[i])) throw std::invalid_argument("shared serving staging aliases request writes");
        for(std::size_t j=0;j<i;++j) if(known_shared_overlap(writes[i],writes[j]))
            throw std::invalid_argument("shared serving cohort writable owners alias");
    }
    auto& view=result.views;
    // Flash Next: strides 5120/5120/5120, workspace at capacity*5120, output at capacity*10240 (the former literals).
    view.shape={g.hidden,g.intermediate,static_cast<std::uint32_t>(rows.size()),g.input_stride(),g.output_stride(),g.workspace_stride()};
    view.input={staging.address,rows.size()*g.input_stride()};
    view.workspace={staging.address+g.workspace_offset(staging.capacity_rows),rows.size()*g.workspace_stride()};
    view.output={staging.address+g.output_offset(staging.capacity_rows),rows.size()*g.output_stride()};
    view.weights={{weights[0].address,weights[0].bytes},{weights[1].address,weights[1].bytes},
        {weights[2].address,weights[2].bytes},{weights[3].address,weights[3].bytes}};
    return result;
}
// Pure copies: hidden BF16 features per row in, output (2 x hidden bytes) and gate|up workspace (8 x intermediate bytes)
// per row out, packed rows at the staging strides.
__global__ void serving_shared_gather(ServingSharedPointers pointers,std::uint16_t* packed,std::uint32_t hidden,
    std::uint32_t input_stride_elements) {
    const auto feature=static_cast<std::uint32_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto row=static_cast<std::uint32_t>(blockIdx.y);
    if(feature<hidden) packed[row*input_stride_elements+feature]=reinterpret_cast<const std::uint16_t*>(pointers.input[row])[feature];
}
__global__ void serving_shared_scatter(ServingSharedPointers pointers,const unsigned char* output,const unsigned char* work,
    std::uint32_t output_bytes,std::uint32_t output_stride,std::uint32_t work_bytes,std::uint32_t work_stride) {
    const auto byte=static_cast<std::uint32_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const auto row=static_cast<std::uint32_t>(blockIdx.y);
    if(byte<output_bytes) reinterpret_cast<unsigned char*>(pointers.output[row])[byte]=output[row*output_stride+byte];
    if(byte<work_bytes) reinterpret_cast<unsigned char*>(pointers.workspace[row])[byte]=work[row*work_stride+byte];
}
} // namespace
void shared_expert_serving_cohort_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config,HipSharedServingStaging staging) {
    (void)prepare_serving_shared(rows,config,staging);
}
void shared_expert_serving_cohort_launch(std::span<const ExecutionDispatchContext> rows,
    const HipSharedExpertLauncherConfig& config,HipSharedServingStaging staging) {
    const auto prepared=prepare_serving_shared(rows,config,staging);
    const auto stream=known_shared_rows_stream();
    const auto* scope=current_hip_launch_context();
    if(scope->deferred_moe_status.arena_base) throw std::invalid_argument("shared serving cohort cannot publish a request D1 record");
    check_hip(hipPeekAtLastError(),"shared serving cohort stale error");
    const auto& g=staging.geometry; // admitted by prepare_serving_shared: every count below fits 32 bits
    const auto out_bytes=static_cast<std::uint32_t>(g.output_bytes()),work_bytes=static_cast<std::uint32_t>(g.workspace_bytes());
    const auto copy_blocks=(std::max(out_bytes,work_bytes)+255U)/256U; // Flash Next: gather 10, scatter 20 (former grids)
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, serving_shared_gather,dim3((g.hidden+255U)/256U,static_cast<unsigned>(rows.size())),dim3(256),0,stream,
        prepared.pointers,reinterpret_cast<std::uint16_t*>(prepared.views.input.address),g.hidden,
        static_cast<std::uint32_t>(g.input_stride()/2U));
    check_hip(hipGetLastError(),"shared serving input gather");
    if(rows.size()==2U) known_shared_rows_enqueue<2U>(prepared.views,stream,config);
    else known_shared_rows_enqueue<4U>(prepared.views,stream,config);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, serving_shared_scatter,dim3(copy_blocks,static_cast<unsigned>(rows.size())),dim3(256),0,stream,
        prepared.pointers,reinterpret_cast<const unsigned char*>(prepared.views.output.address),
        reinterpret_cast<const unsigned char*>(prepared.views.workspace.address),out_bytes,
        static_cast<std::uint32_t>(g.output_stride()),work_bytes,static_cast<std::uint32_t>(g.workspace_stride()));
    check_hip(hipGetLastError(),"shared serving output/workspace scatter");
}
} // namespace strix

namespace strix {
namespace {
HipMtpFfnGeometry mtp_shared_geometry(const ModelContract& m){
    if(m.hidden_size>4096U || m.shared_expert_intermediate_size>768U)
        throw std::invalid_argument("MTP shared expert geometry is unsupported");
    return {static_cast<std::uint32_t>(m.hidden_size),static_cast<std::uint32_t>(m.shared_expert_intermediate_size),1U,1U};
}
void mtp_shared_q8_stage(const HipMtpFfnGeometry& g,const std::uint16_t* input,const void* gate,const void* up_weights,
    const void* down,const void* scalar,float* workspace,std::uint16_t* output,void* raw_stream,const std::uint32_t* halt);
void mtp_shared_prepare(const MtpNativeContext& c){
    mtp_native::context(c);
    const auto g=mtp_shared_geometry(*c.model);
    if(!hip_mtp_ffn_geometry_valid(g))throw std::invalid_argument("MTP shared expert geometry is unsupported");
    const std::uint64_t h=g.hidden,f=g.intermediate;
    const auto input=mtp_native::buffer(c,HipMtpBuffer::hidden0,h*2U,2U);
    const auto output=mtp_native::buffer(c,HipMtpBuffer::hidden1,h*2U,2U);
    const auto workspace=mtp_native::buffer(c,HipMtpBuffer::moe_workspace,hip_mtp_shared_workspace_floats(g)*4U,4U);
    mtp_native::disjoint({input,output,workspace});
    const auto& t=*c.tensors;const std::array tensors{t.shared_gate,t.shared_up,t.shared_down,t.shared_scalar_gate};
    for(std::size_t i=0;i<tensors.size();++i){const auto pair=tensors[i];const bool scalar=i==3U,down=i==2U;
        const std::vector<std::uint64_t> shape=scalar?std::vector<std::uint64_t>{h}:
            std::vector<std::uint64_t>{down?f:h,down?h:f};
        const std::uint64_t bytes=scalar?h*4U:static_cast<std::uint64_t>(shape[0]/32U)*34U*shape[1];
        if(!pair.manifest || !pair.runtime || pair.manifest->ggml_type!=(scalar?0U:8U) || pair.manifest->dimensions!=shape ||
           pair.manifest->byte_size!=bytes || !runtime_tensor_gpu_visible(pair.runtime->storage) || !pair.runtime->address ||
           !pair.runtime->allocation_generation || pair.runtime->bytes<bytes || pair.runtime->address%16U ||
           pair.runtime->bytes>std::numeric_limits<std::uintptr_t>::max()-pair.runtime->address)
            throw std::invalid_argument("MTP shared expert tensor type, shape, extent or owner is invalid");
        const MtpDeviceView weights{pair.runtime->address,pair.runtime->bytes,pair.runtime->allocation_generation};
        mtp_native::disjoint({weights,output,workspace});
    }
}
}
void shared_gate_fixture_scalar(const std::uint16_t* hidden, const float* gate,
    std::uint32_t width, float* output) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(scalar_projection_kernel<std::uint16_t, WeightKind::f32>),
        dim3(1U), dim3(kThreads), 0, nullptr, hidden, gate, width, output, nullptr);
    check_hip(hipGetLastError(), "router gate fixture scalar");
}

// The window rows' scalar gate launch the router rows form replaces (intermediate width 0: only the gate,
// row r's sigmoid at output[r]).
void shared_gate_rows_fixture_scalar(const std::uint16_t* hidden, std::uint32_t rows, const float* gate,
    std::uint32_t width, float* output) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rows_shared_activation_scalar_kernel, dim3(1U, rows), dim3(kThreads), 0, nullptr,
        reinterpret_cast<std::uint64_t>(output), static_cast<std::uint64_t>(sizeof(float)),
        reinterpret_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(width) * sizeof(std::uint16_t),
        static_cast<const void*>(gate), 0U, width, shared_gate_serial_order());
    check_hip(hipGetLastError(), "router gate rows fixture scalar");
}

void preflight_hip_mtp_shared_expert(const MtpNativeContext& c){mtp_shared_prepare(c);}
void launch_hip_mtp_shared_expert(const MtpNativeContext& c,void* raw_stream){
    mtp_shared_prepare(c);
    if(!raw_stream || raw_stream!=c.resources->stream())throw std::invalid_argument("MTP shared expert stream differs from actual owner");
    const auto stream=static_cast<hipStream_t>(raw_stream);hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(stream,&capture),"MTP shared capture query");
    if(capture!=hipStreamCaptureStatusNone)throw std::invalid_argument("MTP shared expert is eager only");
    check_hip(hipPeekAtLastError(),"MTP shared prior HIP error");
    const auto& owner=*c.resources;const auto& t=*c.tensors;
    mtp_shared_q8_stage(mtp_shared_geometry(*c.model),reinterpret_cast<const std::uint16_t*>(owner.view(HipMtpBuffer::hidden0).address),
        reinterpret_cast<const void*>(t.shared_gate.runtime->address),reinterpret_cast<const void*>(t.shared_up.runtime->address),
        reinterpret_cast<const void*>(t.shared_down.runtime->address),reinterpret_cast<const void*>(t.shared_scalar_gate.runtime->address),
        reinterpret_cast<float*>(owner.view(HipMtpBuffer::moe_workspace).address),
        reinterpret_cast<std::uint16_t*>(owner.view(HipMtpBuffer::hidden1).address),stream,c.halt);
}
void enqueue_hip_mtp_shared_expert_q8(const std::uint16_t* input,const void* gate,const void* up_weights,const void* down,
    const void* scalar,float* workspace,std::uint16_t* output,void* raw_stream) {
    enqueue_hip_mtp_shared_expert_q8(hip_mtp_flash_next_ffn,input,gate,up_weights,down,scalar,workspace,output,raw_stream);
}
// Same kernels for every geometry; for (2560, 640) the grids (640 / 640 / 3 / 1 / 2560 blocks) and the arguments are
// those of the former Flash-Next-only body. Only hidden and intermediate are read from the geometry.
void enqueue_hip_mtp_shared_expert_q8(const HipMtpFfnGeometry& g,const std::uint16_t* input,const void* gate,
    const void* up_weights,const void* down,const void* scalar,float* workspace,std::uint16_t* output,void* raw_stream) {
    mtp_shared_q8_stage(g,input,gate,up_weights,down,scalar,workspace,output,raw_stream,nullptr);
}
namespace {
// Stage gate: `halt` is the draft chain's cut word (nullptr = ungated); the activation, scalar and down kernels return
// at entry once it is set (the gate/up GEMVs through the shared core's gated_rows_kernel entry).
void mtp_shared_q8_stage(const HipMtpFfnGeometry& g,const std::uint16_t* input,const void* gate,const void* up_weights,
    const void* down,const void* scalar,float* workspace,std::uint16_t* output,void* raw_stream,const std::uint32_t* halt) {
    if(!g.hidden || g.hidden>4096U || g.hidden%32U || !g.intermediate || g.intermediate>768U || g.intermediate%32U)
        throw std::invalid_argument("MTP shared expert geometry is unsupported");
    const auto stream=static_cast<hipStream_t>(raw_stream);const unsigned h=g.hidden,f=g.intermediate;auto* up=workspace+f;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::gemv_tree::gated_rows_kernel<ProjectionToFp32<std::uint16_t,WeightKind::q8_0>>),dim3(f),dim3(kThreads),0,stream,
        input,gate,h,f,workspace,halt);
    check_hip(hipGetLastError(),"MTP shared Q8 gate projection");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(core::gemv_tree::gated_rows_kernel<ProjectionToFp32<std::uint16_t,WeightKind::q8_0>>),dim3(f),dim3(kThreads),0,stream,
        input,up_weights,h,f,up,halt);
    check_hip(hipGetLastError(),"MTP shared Q8 up projection");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gated_activation_kernel,dim3((f+kThreads-1U)/kThreads),dim3(kThreads),0,stream,workspace,f,halt);
    check_hip(hipGetLastError(),"MTP shared activation");
    // Scalar replaces up[0] ONLY after activation consumed the complete up row.
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(scalar_projection_kernel<std::uint16_t,WeightKind::f32>),dim3(1U),dim3(kThreads),0,stream,
        input,scalar,h,up,halt);
    check_hip(hipGetLastError(),"MTP shared F32 scalar gate");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_projection_kernel<std::uint16_t,WeightKind::q8_0>),dim3(h),dim3(kThreads),0,stream,
        workspace,up,down,f,h,output,halt);
    check_hip(hipGetLastError(),"MTP shared Q8 down output");
}
} // namespace
// S1 device identity probe: old form (gate and up as two R=8 launches, down R=8)
// vs new form (one SplitRows launch over 2*I rows, down at the policy R) on random
// Q8_0 weights and BF16/FP32 activations; returns the number of differing bytes
// (0 = bitwise equal). Run: strix-hip-shared-fused-gateup-probe [hidden intermediate seed].
template <typename Input>
std::uint64_t shared_fused_gateup_identity_probe_typed(std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t seed) {
    if (hidden == 0U || intermediate == 0U || hidden % 32U != 0U || intermediate % 32U != 0U)
        throw std::invalid_argument("shared fused probe shape must be multiples of 32");
    std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ seed;
    const auto next = [&state]() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; };
    const auto unit = [&next]() { return static_cast<float>(static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0)) * 2.0F - 1.0F; };
    const auto q8 = [&](std::uint32_t rows, std::uint32_t width) {
        std::vector<Q8Block> w(static_cast<std::size_t>(rows) * (width / 32U));
        for (auto& b : w) { b.scale = __float2half(unit() * 0.05F); for (auto& v : b.values) v = static_cast<std::int8_t>(static_cast<int>(next() % 255U) - 127); }
        return w;
    };
    const auto gate_w = q8(intermediate, hidden), up_w = q8(intermediate, hidden), down_w = q8(hidden, intermediate);
    std::vector<Input> x(hidden);
    for (auto& v : x) {
        const float f = unit();
        if constexpr (std::is_same_v<Input, float>) v = f;
        else { std::uint32_t bits; std::memcpy(&bits, &f, 4); v = static_cast<std::uint16_t>(bits >> 16); }
    }
    std::vector<float> act(intermediate);
    for (auto& v : act) v = unit();
    const float sg = unit();
    hipStream_t stream{};
    check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "shared fused probe stream");
    std::vector<void*> owned;
    const auto upload = [&](const void* host, std::size_t bytes) { void* d{}; check_hip(hipMalloc(&d, bytes), "shared fused probe alloc"); owned.push_back(d);
        check_hip(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice), "shared fused probe upload"); return d; };
    const auto alloc = [&](std::size_t bytes) { void* d{}; check_hip(hipMalloc(&d, bytes), "shared fused probe alloc"); owned.push_back(d);
        check_hip(hipMemset(d, 0xA5, bytes), "shared fused probe fill"); return d; };
    const auto* dg = upload(gate_w.data(), gate_w.size() * sizeof(Q8Block));
    const auto* du = upload(up_w.data(), up_w.size() * sizeof(Q8Block));
    const auto* dd = upload(down_w.data(), down_w.size() * sizeof(Q8Block));
    const auto* dx = static_cast<const Input*>(upload(x.data(), x.size() * sizeof(Input)));
    const auto* da = static_cast<const float*>(upload(act.data(), act.size() * 4U));
    const auto* dsg = static_cast<const float*>(upload(&sg, 4U));
    auto* old_gu = static_cast<float*>(alloc(2U * intermediate * 4U));
    auto* new_gu = static_cast<float*>(alloc(2U * intermediate * 4U));
    auto* old_dn = static_cast<Input*>(alloc(hidden * sizeof(Input)));
    auto* new_dn = static_cast<Input*>(alloc(hidden * sizeof(Input)));
    launch_virtual_projection_rows<Input, false>(8U, dx, dg, hidden, intermediate, old_gu, nullptr, 0U, stream);
    launch_virtual_projection_rows<Input, false>(8U, dx, du, hidden, intermediate, old_gu + intermediate, nullptr, 0U, stream);
    launch_virtual_down_rows<Input>(8U, da, dsg, dd, intermediate, hidden, old_dn, stream,false);
    const auto rows = 2U * intermediate;
    launch_virtual_projection_rows<Input, true>(shared_expert_fused::rows_per_block(rows), dx, dg, hidden, rows, new_gu, du, intermediate, stream);
    launch_virtual_down_rows<Input>(shared_expert_fused::rows_per_block(hidden), da, dsg, dd, intermediate, hidden, new_dn, stream);
    check_hip(hipStreamSynchronize(stream), "shared fused probe sync");
    std::vector<unsigned char> a(rows * 4U), b(rows * 4U), c(hidden * sizeof(Input)), d(hidden * sizeof(Input));
    check_hip(hipMemcpy(a.data(), old_gu, a.size(), hipMemcpyDeviceToHost), "shared fused probe read");
    check_hip(hipMemcpy(b.data(), new_gu, b.size(), hipMemcpyDeviceToHost), "shared fused probe read");
    check_hip(hipMemcpy(c.data(), old_dn, c.size(), hipMemcpyDeviceToHost), "shared fused probe read");
    check_hip(hipMemcpy(d.data(), new_dn, d.size(), hipMemcpyDeviceToHost), "shared fused probe read");
    for (auto* p : owned) (void)hipFree(p);
    (void)hipStreamDestroy(stream);
    std::uint64_t diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
    for (std::size_t i = 0; i < c.size(); ++i) diff += c[i] != d[i];
    return diff;
}
// Both activation storages (BF16 and FP32 input; down output in the same storage).
std::uint64_t hip_shared_fused_gateup_identity_probe(std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t seed) {
    return shared_fused_gateup_identity_probe_typed<std::uint16_t>(hidden, intermediate, seed) +
        shared_fused_gateup_identity_probe_typed<float>(hidden, intermediate, seed);
}
} // namespace strix

#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
namespace strix {
namespace {
template <unsigned Rows>
void enqueue_shared_rows_probe(bool down, bool a8, std::span<const HipSharedQ8WeightProjectionView> input,
    HipSharedQ8WeightProjectionView weights, std::span<const HipSharedQ8WeightProjectionView> gate,
    std::span<const HipSharedQ8WeightProjectionView> output, std::uint32_t width, std::uint32_t outputs, hipStream_t stream, int forced = -1) {
    const auto segments = q8_rows::segments({{reinterpret_cast<const void*>(weights.address), outputs}});
    if (down) {
        SharedDownRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = outputs;
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.gate[r] = reinterpret_cast<const float*>(gate[r].address);
            site.output[r] = reinterpret_cast<std::uint16_t*>(output[r].address);
        }
        launch_shared_down_rows(site, a8, stream, forced);
    } else {
        SharedExpertGateAndUpRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = outputs;
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.output[r] = reinterpret_cast<float*>(output[r].address);
        }
        q8_rows::launch(site, a8, stream);
    }
}
} // namespace
void launch_hip_shared_rows_projection_probe(HipSharedQ8WeightProjectionRole role, HipSharedRowsProbeMode mode,
    std::span<const HipSharedQ8WeightProjectionView> input, HipSharedQ8WeightProjectionView weights,
    std::span<const HipSharedQ8WeightProjectionView> gate, std::span<const HipSharedQ8WeightProjectionView> output,
    std::uint32_t width, std::uint32_t outputs, void* stream) {
    const auto rows = static_cast<std::uint32_t>(input.size());
    // The fixture rewrites weights in place between calls (STRIX_Q8_ROWS_LANE_PROBE_CACHE=1 keeps the
    // lane kernel's repacked weights, for timing one unchanged matrix).
    if (!strix::env_number<unsigned>("STRIX_Q8_ROWS_LANE_PROBE_CACHE", 0U)) q8_rows::invalidate_lane_weights();
    const bool down = role == HipSharedQ8WeightProjectionRole::down;
    if ((rows != 1U && rows != 2U && rows != 4U && rows != 8U && rows != 16U && rows != 32U && rows != 64U) || output.size() != rows || gate.size() != (down ? rows : 0U) ||
        (!down && role != HipSharedQ8WeightProjectionRole::gate_up) ||
        (mode != HipSharedRowsProbeMode::rows && mode != HipSharedRowsProbeMode::rows_a8 && mode != HipSharedRowsProbeMode::row_loop &&
         mode != HipSharedRowsProbeMode::rows_a8_reference && mode != HipSharedRowsProbeMode::rows_a8_narrow) ||
        !stream || static_cast<hipStream_t>(stream) == hipStreamLegacy || static_cast<hipStream_t>(stream) == hipStreamPerThread ||
        !width || width % 32U || !outputs)
        throw std::invalid_argument("shared rows projection diagnostic requires 1/2/4/8/16/32/64 rows, a role, a mode and an owned stream");
    if (mode == HipSharedRowsProbeMode::rows_a8_reference || mode == HipSharedRowsProbeMode::rows_a8_narrow) {
        if (!down || rows != 8U || !strix::moe::shared_down_narrow_admits(width))
            throw std::invalid_argument("explicit shared down organization requires A8 R8 at a described narrow width");
    }
    const auto overlap = [](HipSharedQ8WeightProjectionView x, HipSharedQ8WeightProjectionView y) {
        return x.address < y.address + y.bytes && y.address < x.address + x.bytes;
    };
    const auto exact = [](HipSharedQ8WeightProjectionView v, std::uint64_t bytes) {
        if (!v.address || v.address % 16U || v.bytes != bytes || v.bytes > UINTPTR_MAX - v.address)
            throw std::invalid_argument("shared rows projection diagnostic view has invalid alignment or extent");
    };
    exact(weights, static_cast<std::uint64_t>(width / 32U) * outputs * 34U);
    for (unsigned r = 0; r < rows; ++r) {
        exact(input[r], static_cast<std::uint64_t>(width) * (down ? 4U : 2U));
        exact(output[r], static_cast<std::uint64_t>(outputs) * (down ? 2U : 4U));
        if (down) exact(gate[r], 4U);
        if (overlap(output[r], weights)) throw std::invalid_argument("shared rows projection output aliases weights");
        for (unsigned other = 0; other < rows; ++other)
            if (overlap(output[r], input[other]) || (down && overlap(output[r], gate[other])) ||
                (other < r && overlap(output[r], output[other])))
                throw std::invalid_argument("shared rows projection output aliases a row");
    }
    if (mode == HipSharedRowsProbeMode::rows_a8 && !q8_rows::dense_a8_width(width))
        throw std::invalid_argument("shared rows dense A8 width is not admitted");
    const auto native = static_cast<hipStream_t>(stream);
    check_hip(hipPeekAtLastError(), "shared rows projection diagnostic pre-enqueue stale error");
    const auto* packed = reinterpret_cast<const void*>(weights.address);
    if (mode == HipSharedRowsProbeMode::row_loop) {
        for (unsigned r = 0; r < rows; ++r) {
            if (down) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_down_kernel<std::uint16_t, true, 8>), dim3((outputs + 7U) / 8U),
                dim3(256), 0, native, reinterpret_cast<const float*>(input[r].address), reinterpret_cast<const float*>(gate[r].address),
                packed, width, outputs, reinterpret_cast<std::uint16_t*>(output[r].address));
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(shared_q8_virtual_projection_kernel<std::uint16_t, true, 8>), dim3((outputs + 7U) / 8U),
                dim3(256), 0, native, reinterpret_cast<const std::uint16_t*>(input[r].address), packed, width, outputs,
                reinterpret_cast<float*>(output[r].address));
            check_hip(hipGetLastError(), "shared rows projection diagnostic row-loop launch");
        }
        return;
    }
    const bool a8 = mode == HipSharedRowsProbeMode::rows_a8 || mode == HipSharedRowsProbeMode::rows_a8_reference ||
        mode == HipSharedRowsProbeMode::rows_a8_narrow;
    const int forced = mode == HipSharedRowsProbeMode::rows_a8_reference ? 0 :
        mode == HipSharedRowsProbeMode::rows_a8_narrow ? 1 : -1;
    if (rows == 1U) enqueue_shared_rows_probe<1U>(down, a8, input, weights, gate, output, width, outputs, native);
    else if (rows == 2U) enqueue_shared_rows_probe<2U>(down, a8, input, weights, gate, output, width, outputs, native);
    else if (rows == 4U) enqueue_shared_rows_probe<4U>(down, a8, input, weights, gate, output, width, outputs, native);
    else if (rows == 8U) enqueue_shared_rows_probe<8U>(down, a8, input, weights, gate, output, width, outputs, native, forced);
    else if (rows == 16U) enqueue_shared_rows_probe<16U>(down, a8, input, weights, gate, output, width, outputs, native);
    else if (rows == 32U) enqueue_shared_rows_probe<32U>(down, a8, input, weights, gate, output, width, outputs, native);
    else enqueue_shared_rows_probe<64U>(down, a8, input, weights, gate, output, width, outputs, native);
    check_hip(hipGetLastError(), "shared rows projection diagnostic launch");
}
namespace {
template <unsigned Rows>
void enqueue_shared_gsq_rows_probe(bool down, bool narrow, std::span<const std::uint32_t> types,
    std::span<const HipSharedQ8WeightProjectionView> weights, std::span<const std::uint32_t> counts,
    std::span<const HipSharedQ8WeightProjectionView> input, std::span<const HipSharedQ8WeightProjectionView> gate,
    std::span<const HipSharedQ8WeightProjectionView> output, std::uint32_t width, hipStream_t stream) {
    q8_rows::Segments segments{};
    for (unsigned m = 0; m < types.size(); ++m) {
        segments.weights[m] = reinterpret_cast<const unsigned char*>(weights[m].address);
        segments.types[m] = q8_rows::segment_type(types[m]);
        segments.first[m + 1U] = segments.first[m] + counts[m];
    }
    segments.count = static_cast<unsigned>(types.size());
    if (down) {
        SharedDownRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = segments.first[1];
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.gate[r] = reinterpret_cast<const float*>(gate[r].address);
            site.output[r] = reinterpret_cast<std::uint16_t*>(output[r].address);
        }
        launch_shared_down_rows(site, true, stream, narrow ? 1 : 0);
    } else {
        SharedExpertGateAndUpRowsSite<Rows> site{};
        site.segments = segments; site.width = width; site.outputs = segments.first[segments.count];
        for (unsigned r = 0; r < Rows; ++r) {
            site.input[r] = reinterpret_cast<const void*>(input[r].address);
            site.output[r] = reinterpret_cast<float*>(output[r].address);
        }
        q8_rows::launch(site, true, stream);
    }
}
} // namespace
void launch_hip_shared_gsq_rows_probe(HipSharedQ8WeightProjectionRole role, bool narrow, std::span<const std::uint32_t> types,
    std::span<const HipSharedQ8WeightProjectionView> weights, std::span<const std::uint32_t> counts,
    std::span<const HipSharedQ8WeightProjectionView> input, std::span<const HipSharedQ8WeightProjectionView> gate,
    std::span<const HipSharedQ8WeightProjectionView> output, std::uint32_t width, void* stream) {
    const auto rows = static_cast<std::uint32_t>(input.size());
    const bool down = role == HipSharedQ8WeightProjectionRole::down;
    if ((rows != 1U && rows != 2U && rows != 4U && rows != 8U) || types.empty() || types.size() > (down ? 1U : 2U) ||
        weights.size() != types.size() || counts.size() != types.size() || output.size() != rows || gate.size() != (down ? rows : 0U) ||
        (!down && role != HipSharedQ8WeightProjectionRole::gate_up) || (narrow && (!down || rows != 8U || !strix::moe::shared_down_narrow_admits(width))) ||
        !q8_rows::dense_a8_width(width) ||
        !stream || static_cast<hipStream_t>(stream) == hipStreamLegacy || static_cast<hipStream_t>(stream) == hipStreamPerThread)
        throw std::invalid_argument("shared GSQ typed rows diagnostic requires 1/2/4/8 rows, 1..2 gate/up (1 down) segments and an owned stream");
    for (unsigned m = 0; m < types.size(); ++m)
        if (!gsq_a8::dense_type(types[m]) || weights[m].bytes < gsq_a8::dense_row_bytes(types[m], width) * counts[m])
            throw std::invalid_argument("shared GSQ typed rows diagnostic segment type or weight extent");
    for (unsigned m = 0; m < types.size(); ++m)
        if (width % gsq_a8::dense_block_elements(types[m]))
            throw std::invalid_argument("shared GSQ typed rows diagnostic: width is not whole blocks of a segment type");
    const auto native = static_cast<hipStream_t>(stream);
    check_hip(hipPeekAtLastError(), "shared GSQ typed rows diagnostic pre-enqueue stale error");
    if (rows == 1U) enqueue_shared_gsq_rows_probe<1U>(down, narrow, types, weights, counts, input, gate, output, width, native);
    else if (rows == 2U) enqueue_shared_gsq_rows_probe<2U>(down, narrow, types, weights, counts, input, gate, output, width, native);
    else if (rows == 4U) enqueue_shared_gsq_rows_probe<4U>(down, narrow, types, weights, counts, input, gate, output, width, native);
    else enqueue_shared_gsq_rows_probe<8U>(down, narrow, types, weights, counts, input, gate, output, width, native);
    check_hip(hipGetLastError(), "shared GSQ typed rows diagnostic launch");
}
} // namespace strix
#endif
