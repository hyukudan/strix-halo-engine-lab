// Seven TUs compile this file in the HIP runtime (build time only): this source as part 0 and six build-tree copies,
// each with STRIX_MOE_EXPERTS_PART=k (cmake/StrixTuParts.cmake, strix_hip_runtime). Without the macro the file is the
// whole launcher in one TU.
//   0 serial   the serial kernels and their launches (launch_typed, A8 / Q5_1 slot, MTP stage), the launcher object
//   1 wave     moe-wave-rows launches (gate/up, down, H32 / H256 staging)
//   2, 3       exact grouped wave projection, FP32 / BF16 input
//   4, 5       exact grouped tile projection, FP32 / BF16 input
//   6 rows     exact grouped chain, known-window and known-prefill rows, exact rows, the wave-rows probe
// Every part takes the prelude (types, device helpers, kernel templates, host policy). A kernel instantiation is
// launched from one part only; another part reaches it through a host entry point of moe_experts_tu, defined by the
// owning part. State with one copy per process is defined by part 0 (moe_experts_tu as well).
#if !defined(STRIX_MOE_EXPERTS_PART)
#define STRIX_MOE_EXPERTS_IN(part) 1
#define STRIX_MOE_EXPERTS_OWNS(part) 0
#else
#define STRIX_MOE_EXPERTS_IN(part) (STRIX_MOE_EXPERTS_PART == (part))
#define STRIX_MOE_EXPERTS_OWNS(part) (STRIX_MOE_EXPERTS_PART == (part))
#pragma clang diagnostic push  // each part uses a subset of the prelude's helpers
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-const-variable"
#pragma clang diagnostic ignored "-Wunused-member-function"
#pragma clang diagnostic ignored "-Wunneeded-internal-declaration"
#endif
#define STRIX_MOE_EXPERTS_OUT(part) (!STRIX_MOE_EXPERTS_IN(part))
#include "moe_core/hip_bf16_dot2.hpp"
#include "core/hadamard.hpp"
#include "moe_core/hip_h32.hpp"
#include "moe_core/wave_raw_decode.hpp"
#include "strix/moe/h32_image.hpp"
#include "strix/moe/routed_window_batch.hpp"
#include "moe_core/slot_sum.hpp"
#include "strix/weight/decoder_format.hpp"
#include "strix/iq4_nl.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "core/lowprec_hip/iu4r_row_dot.hpp"
#include "core/lowprec_hip/rot_lut_bound_kernels.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/hip_rot_lut_binding.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "hip/core/step_reader.hpp"
#include "core/streaming_weight_load.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "core/gemv_tree.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/lever.hpp"
#include "core/row_layout.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "core/scatter256_tree.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/prefill_moe_policy.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "strix/profile/decline.hpp"
#include <iostream>
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include "strix/spec/mtp/hip_mtp_projection.hpp"
#include "strix/spec/mtp/hip_mtp_stage_gate.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/hip_moe_experts_launcher.hpp"
#include "moe_core/route_validation.hpp"
#include "moe_core/lockstep_partition_hip.hpp"
#include "strix/moe/exact_grouped_workspace.hpp"
#include "strix/moe/exact_rows_plan.hpp"
#include "strix/dist/lockstep_execution_hip.hpp"
#include "dist/lockstep_capture_hip.hpp"
#include "strix/moe_rot_lut_rows_plan.hpp"
#include "strix/moe_rot_lut_prompt_plan.hpp"
#include "strix/moe/wave_rows.hpp"
#include "strix/hip_qwen_moe_prepared.hpp"
#include "strix/deferred_moe_status.hpp"
#include "strix/q51_slot_parallel_contract.hpp"
#include "strix/moe_a8_down_contract.hpp"

#include "strix/dispatch_resources.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/serve/cohort_weight_reuse.hpp"
#include "strix/cohort_step_plan.hpp"
#include "moe_core/decode_schedule.hpp"
#include "moe_core/expert_gemm_select.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "strix/hip_arch_caps.hpp"
#include "strix/prepared_tensor_views.hpp"
#include "strix/hip_setup_quiescence.hpp"
#ifdef STRIX_BUILD_MOE_BATCHED_ACTIVATION_DIAGNOSTIC
#include "strix/moe_batched_activation_diagnostic.hpp"
#endif
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "strix/hip_q51_grouped_down_probe.hpp"
#include "strix/hip_moe_a8_down.hpp"
#endif
#include "strix/moe_slot_merge.hpp"
#include "strix/q4k_a8_runtime.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/q51_grouped_down_contract.hpp"
// Self-contained format headers (STRIX_GGML_KINDS_GSQ, hip_ggml, gsq_a8) are needed with the A8 runtime OFF too.
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/gsq_a8_groups.hpp"
#include "hip/weight/gsq_plan.hpp"
#include <array>
#include <functional>
#include <algorithm>
#include <limits>
#include <optional>
#include <mutex>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <type_traits>

namespace strix {

// Types and host entry points shared by the part TUs of this file (see its head). Row views cross a TU boundary as
// (base, row stride, slot stride): the view types stay in the unnamed namespace with the kernels they parameterise.
namespace moe_experts_tu {
using WeightKind = ::strix::weight::DecoderFormat;

struct NarrowRows {
    const std::uint16_t* input;
    const std::uint32_t* routes;
    const float* weights;
    float* accumulation;
    std::uint64_t input_stride, route_stride, weight_stride, output_stride;
    const void *gate, *up, *down;
    const std::uint32_t* status;
};
bool try_narrow(const NarrowRows&, WeightKind, WeightKind, unsigned, unsigned, unsigned, unsigned, unsigned);

// Host types of the launcher. Their own namespace keeps the entry points below out of argument-dependent lookup.
namespace host {
struct TensorPair {
    const ManifestTensor* manifest = nullptr;
    const RuntimeTensorBinding* runtime = nullptr;
};

struct RoutedTensors {
    TensorPair gate_up;
    TensorPair gate;
    TensorPair up;
    TensorPair down;
    bool fused_gate_up = false;
};

struct H256RoutedBanks {
    std::shared_ptr<const q6p::iu4::Tensor> gate, up, down;
    explicit operator bool() const { return static_cast<bool>(gate); }
};
}  // namespace host
using host::H256RoutedBanks;
using host::RoutedTensors;
using host::TensorPair;

// One copy per process (part 0): each caches a switch on first use.
bool wave_rows_ahead_enabled();
bool exact_grouped_tile_wide_slab();
bool moe_r1_glue_fuse_enabled();
bool moe_r1_tail_fold_enabled();

// Part 0.
template <typename Storage>
void launch_typed(const HipMoeExpertsLauncherConfig& config, const ExecutionBufferAddress& hidden,
    const ExecutionBufferAddress& route_indices, const ExecutionBufferAddress& route_weights,
    const ExecutionBufferAddress& output, const ExecutionBufferAddress& temporary, const RoutedTensors& tensors,
    const std::uint32_t* producer_status, const H256RoutedBanks& h256);
void launch_moe_experts(const ExecutionDispatchContext& context, void* user_data);
void enqueue_deferred_moe_status(const std::uint32_t* local, DeferredMoeDomain domain);
template <typename Input>
void launch_projection_by_kind(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t slot,
    const RuntimeTensorBinding& weights, std::uint32_t input_width, std::uint32_t output_width, std::uint32_t experts,
    float* output, const std::uint32_t* status);
template <typename Output>
void launch_down_by_kind(WeightKind kind, const float* intermediate, const std::uint32_t* routes, const float* route_weights,
    std::uint32_t slot, const RuntimeTensorBinding& weights, std::uint32_t intermediate_size, std::uint32_t hidden_size,
    std::uint32_t experts, Output* output, const std::uint32_t* status);
void launch_batched_routed_activation(dim3 grid, hipStream_t stream, float* slots, std::uint32_t intermediate_size,
    const std::uint32_t* status);
// Part 1.
template <bool StageH32, typename Input>
void launch_wave_rows_gate_up(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t top_k,
    const RuntimeTensorBinding& gate, const RuntimeTensorBinding& up, std::uint32_t input_width,
    std::uint32_t output_width, std::uint32_t experts, float* slots, const std::uint32_t* status, bool pair,
    bool dot2, bool fused_activation);
void launch_wave_rows_down(WeightKind kind, const float* slots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t top_k, const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size, std::uint32_t hidden_size, std::uint32_t experts, float* output,
    const std::uint32_t* status, bool pair, bool dot2, bool stage_h32);
template <typename Input>
void launch_wave_rows_stage_h32_input(const Input* input, std::uint64_t input_row, std::uint64_t input_slot, float* output,
    std::uint64_t output_row, std::uint64_t output_slot, std::uint32_t width, std::uint32_t rows,
    const std::uint32_t* status);
template <typename Storage>
void launch_h256_routed_rows(const HipMoeExpertsLauncherConfig& c, const H256RoutedBanks& banks,
    const Storage* input, float* activation, const std::uint32_t* routes, const float* route_weights,
    float* slots, float* output, const std::uint32_t* status);
// Parts 2 (In = float) and 3 (In = BF16 bits); parts 4 and 5 for the tile form.
template <typename In>
void exact_grouped_project(WeightKind kind, const In* input, std::uint64_t input_row, std::uint64_t input_slot,
    std::uint32_t K, std::uint32_t E, const void* w, std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets,
    const std::uint32_t* pairs, float* out, std::uint64_t out_row, std::uint64_t out_slot, std::uint32_t out_offset,
    const std::uint32_t* status, hipStream_t stream, const void* w_hi, std::uint32_t split);
template <typename In>
void exact_grouped_project_tile(WeightKind kind, const In* input, std::uint64_t input_row, std::uint64_t input_slot,
    std::uint32_t K, std::uint32_t E, const void* w, std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets,
    const std::uint32_t* pairs, float* out, std::uint64_t out_row, std::uint64_t out_slot, std::uint32_t out_offset,
    std::uint32_t out_group, const std::uint32_t* status, hipStream_t stream);
// Part 6.
template <typename Storage>
void enqueue_exact_grouped_moe(const HipMoeExpertsLauncherConfig& c, std::uint32_t count, const Storage* inputs,
    std::uint64_t inputs_row, std::uint64_t inputs_slot, const std::uint32_t* routes, std::uint64_t routes_row,
    std::uint64_t routes_slot, const float* route_weights, std::uint64_t route_weights_row, std::uint64_t route_weights_slot,
    Storage* outputs, std::uint64_t outputs_row, std::uint64_t outputs_slot, WeightKind gate_kind, const void* gate,
    WeightKind up_kind, const void* up, bool fused, WeightKind down_kind, const void* down, void* workspace,
    std::uint64_t workspace_bytes, hipStream_t stream, bool clear_status, int tile_mode);
void launch_exact_grouped_activation_h32(dim3 grid, hipStream_t stream, float* slots, std::uint64_t slots_row,
    std::uint64_t slots_slot, std::uint32_t top_k, std::uint32_t intermediate_size, const std::uint32_t* status);
}  // namespace moe_experts_tu

namespace {

constexpr std::uint32_t kThreads = 256;
constexpr std::uint64_t kLauncherTag =
    0x4d4f454558505255ULL;
constexpr std::uint64_t fnv_offset =
    14695981039346656037ULL;
constexpr std::uint64_t fnv_prime =
    1099511628211ULL;

using hip_ggml::Q8Block;
using hip_ggml::IQ4NLBlock;
using hip_ggml::IQ4XSBlock;

struct Q51Block {
    __half d;
    __half m;
    std::uint8_t qh[4];
    std::uint8_t qs[16];
};

struct Q4KBlock {
    __half d;
    __half dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
};

struct Q5KBlock {
    __half d;
    __half dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};

static_assert(sizeof(Q51Block) == 24);
static_assert(sizeof(Q4KBlock) == 144);
static_assert(sizeof(Q5KBlock) == 176);

using WeightKind = ::strix::weight::DecoderFormat;

using moe_experts_tu::TensorPair;
using moe_experts_tu::RoutedTensors;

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

// Layer count of the content A8 down admits (validate_a8_down_content: the Flash Next file and its derived
// packs), bound from that model's descriptor; the content identity, not this count, is the admission.
constexpr std::uint32_t kA8DownContentLayers =
    ::strix::model::narrow<std::uint32_t>(::strix::model_data::qwen3_8_flash_next::dims::layers);

void validate_config(
    const HipMoeExpertsLauncherConfig& config) {
    if (config.expansion != moe::Expansion{} &&
        (config.top_k != moe::execution_top_k(config.expansion, config.expansion.trained_k, config.expert_count) ||
         config.activation != HipActivationStorage::bf16 || config.q4k_a8g32_gate_up || config.decode_bf16_dot2 ||
         config.h32_stage || config.prefill_f16wmma || config.prefill_moe_route_bf16 || config.prompt_kquant_wmma ||
         config.prompt_moe_w4a4 || config.prompt_defer_routed_merge || config.prefill_moe_route_prune.active()))
        throw std::invalid_argument("MoE expansion requires matching reference routed-expert arithmetic");
    if (config.q5k_a8g32_gate_up &&
        (!config.q4k_a8g32_gate_up || !config.a8_down_q51 || !config.a8_down_q80))
        throw std::invalid_argument("Q5_K A8 gate/up requires the complete Q5_1/Q8_0 A8 down profile");
    if (config.a8_down_q80 && !config.a8_down_q51)
        throw std::invalid_argument("Q8_0 A8 down phase b requires Q5_1 A8 down");
    if (config.a8_down_q51 || config.a8_down_q80) {
        if (!config.q4k_a8g32_gate_up || !config.grouped_exact_q51_down ||
            !config.q51_slot_parallel_down || !config.batched_slot_activation || !config.deferred_moe_status)
            throw std::invalid_argument("A8 down requires explicit A8 batched slot-parallel eager D1 configuration");
        // Geometry comes from the bound model (registration compares it with the ModelContract); the shared
        // contracts own the limits: the C1 A8 gate/up envelope and the Q5_1 grouped-down shape (which throws).
        if (!moe_q4k_a8::fits_c1({config.hidden_size, config.intermediate_size, config.expert_count, config.top_k}) ||
            config.activation != HipActivationStorage::bf16)
            throw std::invalid_argument("A8 down requires BF16 activations and a geometry inside the C1 A8 envelope");
        (void)q51_grouped_down::required_bytes(
            {config.hidden_size, config.intermediate_size, config.expert_count, config.top_k});
    }
    if (config.batched_slot_activation && !config.q4k_a8g32_gate_up)
        throw std::invalid_argument("batched routed activation requires Q4K A8 independent slot workspace");
    if(config.grouped_exact_q51_down && !config.q4k_a8g32_gate_up)
        throw std::invalid_argument("grouped exact Q5_1 down requires Q4K A8 slot workspace");
    if (config.q51_slot_parallel_down && !config.grouped_exact_q51_down)
        throw std::invalid_argument("slot-parallel Q5_1 down requires grouped exact Q5_1 workspace");
    if (config.q4k_a8g32_gate_up) {
#ifndef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
        throw std::invalid_argument("Q4K A8 runtime capability is not built");
#else
        strix::require_q4k_a8_runtime("Q4K A8 runtime capability is not built");
        (void)moe_q4k_a8::build_runtime_workspace(config.hidden_size,
            config.intermediate_size, config.expert_count, config.top_k, config.q51_slot_parallel_down,
            config.a8_down_q51 || config.a8_down_q80);
#endif
    }
    if (config.hidden_size == 0 ||
        config.intermediate_size == 0 ||
        config.expert_count == 0 ||
        config.top_k == 0 ||
        config.top_k > config.expert_count || config.top_k > moe::kMaxExpandedTopK) {
        throw std::invalid_argument(
            "HIP routed-expert geometry is invalid");
    }
    if (config.activation !=
            HipActivationStorage::bf16 &&
        config.activation !=
            HipActivationStorage::fp32) {
        throw std::invalid_argument(
            "HIP routed-expert activation storage is unsupported");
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
    case 7: return WeightKind::q5_1;
    case 12: return WeightKind::q4_k;
    case 13: return WeightKind::q5_k;
    case 20: return WeightKind::iq4_nl;
    case moe_core::h32::gguf_type: return WeightKind::h32_iq4_nl;
    case 23: return WeightKind::iq4_xs;
    case 30: return WeightKind::bf16;
#define STRIX_GGML_KIND_MAP(kind, type) case type: return WeightKind::kind;
    STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_MAP)
#undef STRIX_GGML_KIND_MAP
    default:
        throw std::invalid_argument(
            "HIP routed experts support F32, F16, BF16, Q8_0, IQ4_NL, IQ4_XS, Q5_1, Q4_K, Q5_K and the GSQ-RCO formats");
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
    // One rounding with the in-launch slot-merge commit (strix/moe_slot_merge.hpp).
    *destination = moe_slot_merge::bf16_rne(__float_as_uint(value));
}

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
    return static_cast<const float*>(weights)[
        row * row_width + feature];
}

template <>
__device__ float load_weight<WeightKind::f16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    const auto* values =
        static_cast<const __half*>(weights);
    return __half2float(
        values[row * row_width + feature]);
}

template <>
__device__ float load_weight<WeightKind::bf16>(
    const void* weights,
    std::uint32_t row_width,
    std::uint64_t row,
    std::uint32_t feature) {
    const auto* values =
        static_cast<const std::uint16_t*>(weights);
    return bf16_to_float(
        values[row * row_width + feature]);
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

template <>
__device__ float load_weight<WeightKind::q5_1>(
    const void* weights, std::uint32_t row_width,
    std::uint64_t row, std::uint32_t feature) {
    const auto* blocks = static_cast<const Q51Block*>(weights);
    const auto& block = blocks[row * (row_width / 32U) + feature / 32U];
    const auto lane = feature % 32U;
    const auto byte = block.qs[lane % 16U];
    const auto low = lane < 16U ? byte & 15U : byte >> 4U;
    const auto high = (block.qh[lane / 8U] >> (lane % 8U)) & 1U;
    return __half2float(block.d) * static_cast<float>(low | (high << 4U)) +
           __half2float(block.m);
}

// K-block groups carry unsigned six-bit scale and minimum factors in twelve
// bytes. The last four groups use the high bits of the first eight bytes.
__device__ void k_group_factors(
    const std::uint8_t* packed, std::uint32_t group,
    std::uint32_t& scale, std::uint32_t& minimum) {
    if (group < 4U) {
        scale = packed[group] & 63U;
        minimum = packed[group + 4U] & 63U;
    } else {
        scale = (packed[group + 4U] & 15U) | ((static_cast<std::uint32_t>(packed[group - 4U]) >> 6U) << 4U);
        minimum = (static_cast<std::uint32_t>(packed[group + 4U]) >> 4U) | ((static_cast<std::uint32_t>(packed[group]) >> 6U) << 4U);
    }
}

template <typename Block>
__device__ float load_k_weight(
    const Block* blocks, std::uint32_t row_width,
    std::uint64_t row, std::uint32_t feature) {
    const auto& block = blocks[row * (row_width / 256U) + feature / 256U];
    const auto lane = feature % 256U;
    const auto group = lane / 32U;
    const auto byte = block.qs[(group / 2U) * 32U + lane % 32U];
    auto code = group % 2U == 0U ? byte & 15U : byte >> 4U;
    if constexpr (sizeof(Block) == sizeof(Q5KBlock)) {
        code |= ((block.qh[lane % 32U] >> group) & 1U) << 4U;
    }
    std::uint32_t scale = 0, minimum = 0;
    k_group_factors(block.scales, group, scale, minimum);
    return (__half2float(block.d) * static_cast<float>(scale)) * static_cast<float>(code) -
           __half2float(block.dmin) * static_cast<float>(minimum);
}

template <>
__device__ float load_weight<WeightKind::q4_k>(
    const void* weights, std::uint32_t row_width,
    std::uint64_t row, std::uint32_t feature) {
    return load_k_weight(static_cast<const Q4KBlock*>(weights), row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::q5_k>(
    const void* weights, std::uint32_t row_width,
    std::uint64_t row, std::uint32_t feature) {
    return load_k_weight(static_cast<const Q5KBlock*>(weights), row_width, row, feature);
}

template <>
__device__ float load_weight<WeightKind::h32_iq4_nl>(
    const void* weights, std::uint32_t width, std::uint64_t row, std::uint32_t feature) {
    return load_weight<WeightKind::iq4_nl>(weights, width, row, feature);
}

template <WeightKind Kind, typename Input>
__device__ __forceinline__ float load_expert_activation(const Input* input, unsigned feature) {
    const float value = load_activation(input + feature);
    if constexpr (Kind == WeightKind::h32_iq4_nl) return moe_core::h32::lane_value(value, feature);
    else return value;
}

#define STRIX_GGML_KIND_LOAD(kind, type)                                                              template <>                                                                                       __device__ float load_weight<WeightKind::kind>(                                                       const void* weights, std::uint32_t row_width, std::uint64_t row, std::uint32_t feature) {         return hip_ggml::element<type>(weights, row_width, row, feature);                            }
STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_LOAD)
#undef STRIX_GGML_KIND_LOAD

std::uint32_t ggml_type_of(WeightKind kind) {
    switch (kind) {
#define STRIX_GGML_KIND_TYPE(k, type) case WeightKind::k: return type;
    STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_TYPE)
#undef STRIX_GGML_KIND_TYPE
    default: return 0;
    }
}

std::uint64_t required_weight_bytes(
    WeightKind kind,
    std::uint32_t input,
    std::uint64_t output_rows,
    std::uint32_t experts) {
    std::uint64_t row_bytes = 0;
    switch (kind) {
    case WeightKind::f32:
        row_bytes =
            static_cast<std::uint64_t>(input) * 4ULL;
        break;
    case WeightKind::f16:
    case WeightKind::bf16:
        row_bytes =
            static_cast<std::uint64_t>(input) * 2ULL;
        break;
    case WeightKind::q8_0:
        if (input % 32U != 0) {
            throw std::invalid_argument(
                "Q8_0 routed-expert input width must be divisible by 32");
        }
        row_bytes =
            static_cast<std::uint64_t>(
                input / 32U) *
            sizeof(Q8Block);
        break;
    case WeightKind::iq4_xs:
        if (input % 256U != 0) {
            throw std::invalid_argument(
                "IQ4_XS routed-expert input width must be divisible by 256");
        }
        row_bytes =
            static_cast<std::uint64_t>(
                input / 256U) *
            sizeof(IQ4XSBlock);
        break;
    case WeightKind::h32_iq4_nl:
    case WeightKind::iq4_nl:
        if (input % 32U != 0) {
            throw std::invalid_argument(
                "IQ4_NL routed-expert input width must be divisible by 32");
        }
        row_bytes = static_cast<std::uint64_t>(input / 32U) * sizeof(IQ4NLBlock);
        break;
    case WeightKind::q5_1:
        if (input % 32U != 0) {
            throw std::invalid_argument("Q5_1 routed-expert input width must be divisible by 32");
        }
        row_bytes = static_cast<std::uint64_t>(input / 32U) * sizeof(Q51Block);
        break;
    case WeightKind::q4_k:
    case WeightKind::q5_k:
        if (input % 256U != 0) {
            throw std::invalid_argument("K-quant routed-expert input width must be divisible by 256");
        }
        row_bytes = static_cast<std::uint64_t>(input / 256U) *
            (kind == WeightKind::q4_k ? sizeof(Q4KBlock) : sizeof(Q5KBlock));
        break;
    default: {
        const auto g = hip_ggml::geometry(ggml_type_of(kind));
        if (g.elements == 0 || input % g.elements != 0) {
            throw std::invalid_argument("routed-expert input width is not a multiple of its GGUF block");
        }
        row_bytes = static_cast<std::uint64_t>(input / g.elements) * g.bytes;
        break;
    }
    }
    return row_bytes *
           output_rows *
           experts;
}

template <
    typename Input,
    WeightKind Kind>
__global__ void selected_projection_kernel(
    const Input* input,
    const std::uint32_t* route_indices,
    std::uint32_t slot,
    const void* weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    std::uint32_t expert_count,
    float* output, const std::uint32_t* status, const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    if (*status != 0U) return;
    const auto out =
        static_cast<std::uint32_t>(
            blockIdx.x);
    if (out >= output_width) {
        return;
    }
    const auto expert =
        route_indices[slot];
    if (expert >= expert_count) {
        return;
    }

    __shared__ float scratch[kThreads];
    const auto row =
        static_cast<std::uint64_t>(expert) *
            output_width +
        out;

#define GEMV_TREE_THREADS kThreads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH input_width
#define GEMV_TREE_ACTIVATION(feature) load_expert_activation<Kind>(input, feature)
#define GEMV_TREE_WEIGHT(feature) load_weight<Kind>(weights, input_width, row, feature)
#include "core/gemv_tree.inc"

    if (threadIdx.x == 0) {
        output[out] =
            scratch[0];
    }
}

#if STRIX_MOE_EXPERTS_IN(0)
__global__ void routed_activation_kernel(
    float* workspace,
    std::uint32_t intermediate_size, const std::uint32_t* status, const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    if (*status != 0U) return;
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
#endif

// Element address of (row r, slot s): base + r * row + s * slot. Rows and per-pair slots of the serial owners are
// strided (window rows: the retained row stride; per-row inputs: slot 0), so no device pointer tables are needed.
template <typename T>
struct ExactAddr {
    T* base = nullptr;
    std::uint64_t row = 0, slot = 0;
    __host__ __device__ T* at(std::uint32_t r, std::uint32_t s) const { return base + r * row + s * slot; }
};

__device__ __forceinline__ float routed_activation_value(float gate, float up) {
    return (gate / (1.0F + expf(-gate))) * up;
}

// The routed_activation_kernel expression on one [gate | up] slot (batched slots and the exact grouped trait).
template <bool StageH32 = false>
__device__ __forceinline__ void routed_activation_element(float* workspace, std::uint32_t index, std::uint32_t intermediate_size) {
    const float gate = workspace[index];
    const float up = workspace[intermediate_size + index];
    const float value = routed_activation_value(gate, up);
    if constexpr (StageH32) {
        // Keep the FP32 store boundary of the separate SiLU-times-up stage.
        workspace[index] = moe_core::h32::lane_value(core::materialize_fp32(value), index);
    } else {
        workspace[index] = value;
    }
}
// Also the moe-wave-rows activation and the q4pf-P1 exact grouped trait (all builds).
// Each y block owns one pre-existing [gate,up] slot. Arithmetic and x indexing
// remain the original routed_activation_kernel's; status is immutable here.
#if STRIX_MOE_EXPERTS_IN(0)
__global__ void batched_routed_activation_kernel(
    float* slots,
    std::uint32_t intermediate_size, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto index =
        static_cast<std::uint32_t>(
            blockIdx.x) *
            blockDim.x +
        threadIdx.x;
    if (index >= intermediate_size) {
        return;
    }
    routed_activation_element(slots + 2ULL * blockIdx.y * intermediate_size, index, intermediate_size);
}

template <bool InitializeStatus>
__global__ void validate_routes_kernel(
    const std::uint32_t* routes, const float* weights,
    std::uint32_t count, std::uint32_t experts,
    std::uint32_t* status, std::uint32_t* graph_status, const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    if constexpr (InitializeStatus) {
        // Single CTA. Only the local word belongs to this launch, never the graph aggregate.
        if (threadIdx.x == 0U) *status = 0U;
        __syncthreads();
    }
    for (std::uint32_t slot = threadIdx.x; slot < count; slot += blockDim.x) {
        if (moe_core::route_slot_status(routes[slot], weights[slot], experts) != 0U) {
            atomicOr(status, moe_core::invalid_route);
            if (graph_status) atomicOr(graph_status, moe_core::graph_invalid_route);
        }
    }
}
#endif

template <typename Storage>
__global__ void commit_experts_kernel(
    const float* accumulation, Storage* output,
    std::uint32_t count, const std::uint32_t* status, const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    if (*status != 0U) return;
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) store_activation(&output[index], accumulation[index]);
}

template <
    typename Output,
    WeightKind Kind>
__global__ void selected_down_accumulate_kernel(
    const float* intermediate,
    const std::uint32_t* route_indices,
    const float* route_weights,
    std::uint32_t slot,
    const void* weights,
    std::uint32_t intermediate_size,
    std::uint32_t hidden_size,
    std::uint32_t expert_count,
    Output* output, const std::uint32_t* status, const std::uint32_t* halt) {
    if (mtp_stage_halted(halt)) return;
    if (*status != 0U) return;
    const auto out =
        static_cast<std::uint32_t>(
            blockIdx.x);
    if (out >= hidden_size) {
        return;
    }
    const auto expert =
        route_indices[slot];
    if (expert >= expert_count) {
        return;
    }

    __shared__ float scratch[kThreads];
    const auto row =
        static_cast<std::uint64_t>(expert) *
            hidden_size +
        out;

#define GEMV_TREE_THREADS kThreads
#define GEMV_TREE_SCRATCH scratch
#define GEMV_TREE_WIDTH intermediate_size
#define GEMV_TREE_ACTIVATION(feature) load_expert_activation<Kind>(intermediate, feature)
#define GEMV_TREE_WEIGHT(feature) load_weight<Kind>(weights, intermediate_size, row, feature)
#include "core/gemv_tree.inc"

    if (threadIdx.x == 0) {
        const float current =
            load_activation(
                &output[out]);
        store_activation(
            &output[out],
            current +
                scratch[0] *
                    route_weights[slot]);
    }
}

struct MoeScatterWave {
    unsigned lane;
    __device__ __forceinline__ float select(unsigned bit, float lower, float upper) const {
        return (lane & bit) ? upper : lower;
    }
    template <unsigned D>
    __device__ __forceinline__ float exchange(float x) const {
        return hip_wave32_dpp::xor32<D, hip_wave32_dpp::DppExchange>(x);
    }
    __device__ __forceinline__ float add(float left, float right) const { return left + right; }
};

// Virtual 256-leaf tree of core/gemv_tree.inc on one wave: leaf t = 8 * lane + j lives in partial[j] of `lane`.
// The block tree adds scratch[t] += scratch[t + stride] for stride 128 .. 1; strides 128 .. 8 pair lanes at distance
// 16 .. 1 with the same j (DPP shift-down), strides 4 .. 1 pair registers j and j + stride inside lane 0. Lane 0's
// partial[0] then holds the incumbent block's scratch[0] bit for bit (same operands, same order).
template <bool Scatter = false>
__device__ __forceinline__ void virtual256_tree(float (&partial)[8], std::uint32_t lane) {
    if constexpr (Scatter) {
        core::scatter256_tree(partial, MoeScatterWave{lane});
        return;
    }
#pragma unroll
    for(unsigned distance=16;distance>0;distance>>=1U) {
#pragma unroll
        for(unsigned j=0;j<8;++j) {
            const auto neighbor=strix::hip_wave32_dpp::down_tree32(partial[j], distance);
            if(lane<distance) partial[j]+=neighbor;
        }
    }
    if(lane==0U) {
#pragma unroll
        for(unsigned j=0;j<4;++j) partial[j]+=partial[j+4];
#pragma unroll
        for(unsigned j=0;j<2;++j) partial[j]+=partial[j+2];
        partial[0]+=partial[1];
    }
}

#include "moe_core/hip_moe_wave_rows.inc"

#if STRIX_MOE_EXPERTS_IN(0)
#include "moe_core/hip_moe_narrow.inc"
#endif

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
            "HIP routed experts require model manifest");
    }
    if (index >=
        context.resources->
            model_manifest->
            tensors.size()) {
        throw std::out_of_range(
            "routed-expert tensor index exceeds manifest");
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

RoutedTensors identify_tensors(
    const ExecutionDispatchContext& context,
    const ExecutionTensorAccess& access,
    const HipMoeExpertsLauncherConfig& config) {
    if(const auto* cached=context.prepared_tensor_views) {
        if(!context.resources) throw std::invalid_argument("prepared routed roles require retained resources");
        cached->validate_stage_scope(context.resources->distributed_stage,context.step_id);
        cached->validate_source_handles(context.resources->model_manifest,context.resources->model_weights,context.resources->tensor_access);
        const auto& r=cached->routed_roles(context.execution_identity,context.step_id,config.hidden_size,config.intermediate_size,config.expert_count);
        RoutedTensors result;result.fused_gate_up=r.fused_gate_up;result.down=tensor_pair(context,r.down);
        if(r.fused_gate_up) result.gate_up=tensor_pair(context,r.gate_up);
        else {result.gate=tensor_pair(context,r.gate);result.up=tensor_pair(context,r.up);}
        return result;
    }
    RoutedTensors result;
    std::uint32_t fused = 0;
    std::uint32_t gate = 0;
    std::uint32_t up = 0;
    std::uint32_t down = 0;

    for (const auto index :
         access.tensor_indices) {
        const auto pair =
            tensor_pair(
                context,
                index);
        const auto& tensor =
            *pair.manifest;
        if (tensor.role !=
            TensorRole::moe_expert ||
            tensor.dimensions.size() < 3 ||
            tensor.dimensions[2] !=
                config.expert_count) {
            continue;
        }

        if (tensor.dimensions[0] ==
                config.hidden_size &&
            tensor.dimensions[1] ==
                2ULL *
                    config.intermediate_size &&
            contains(
                tensor.name,
                "gate_up")) {
            result.gate_up = pair;
            ++fused;
            continue;
        }

        if (tensor.dimensions[0] ==
                config.hidden_size &&
            tensor.dimensions[1] ==
                config.intermediate_size) {
            if (contains(
                    tensor.name,
                    "gate") &&
                !contains(
                    tensor.name,
                    "gate_up")) {
                result.gate = pair;
                ++gate;
                continue;
            }
            if (contains(
                    tensor.name,
                    "up")) {
                result.up = pair;
                ++up;
                continue;
            }
        }

        if (tensor.dimensions[0] ==
                config.intermediate_size &&
            tensor.dimensions[1] ==
                config.hidden_size &&
            contains(
                tensor.name,
                "down")) {
            result.down = pair;
            ++down;
        }
    }

    if (down != 1) {
        throw std::invalid_argument(
            "routed expert down tensor is missing or ambiguous");
    }
    if (fused == 1 &&
        gate == 0 &&
        up == 0) {
        result.fused_gate_up = true;
        return result;
    }
    if (fused == 0 &&
        gate == 1 &&
        up == 1) {
        result.fused_gate_up = false;
        return result;
    }

    throw std::invalid_argument(
        "routed expert gate/up tensor family is missing or ambiguous");
}

void validate_tensor(
    const TensorPair& pair,
    std::uint32_t input,
    std::uint64_t output,
    std::uint32_t experts,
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

    const auto required =
        required_weight_bytes(
            weight_kind(
                pair.manifest->ggml_type),
            input,
            output,
            experts);
    if (pair.runtime->bytes <
        required) {
        throw std::invalid_argument(
            std::string(name) +
            " tensor binding is undersized");
    }
}

#if STRIX_MOE_EXPERTS_OUT(0)
template <typename Input>
void launch_projection_by_kind(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t slot,
    const RuntimeTensorBinding& weights, std::uint32_t input_width, std::uint32_t output_width, std::uint32_t experts,
    float* output, const std::uint32_t* status) {
    moe_experts_tu::launch_projection_by_kind<Input>(kind, input, routes, slot, weights, input_width, output_width, experts, output, status);
}
template <typename Output>
void launch_down_by_kind(WeightKind kind, const float* intermediate, const std::uint32_t* routes, const float* route_weights,
    std::uint32_t slot, const RuntimeTensorBinding& weights, std::uint32_t intermediate_size, std::uint32_t hidden_size,
    std::uint32_t experts, Output* output, const std::uint32_t* status) {
    moe_experts_tu::launch_down_by_kind<Output>(kind, intermediate, routes, route_weights, slot, weights, intermediate_size, hidden_size, experts, output, status);
}
#else
template <typename Input>
void launch_projection_by_kind(
    WeightKind kind,
    const Input* input,
    const std::uint32_t* routes,
    std::uint32_t slot,
    const RuntimeTensorBinding& weights,
    std::uint32_t input_width,
    std::uint32_t output_width,
    std::uint32_t experts,
    float* output, const std::uint32_t* status) {
#define STRIX_PROJECT_CASE(kind_name)     STRIX_HIP_LAUNCH_GGL(Wave32,          HIP_KERNEL_NAME(             selected_projection_kernel<                 Input, WeightKind::kind_name>),         dim3(output_width), dim3(kThreads), 0, hip_execution_stream(),         input, routes, slot,         reinterpret_cast<const void*>(weights.address),         input_width, output_width, experts, output, status, nullptr)
    switch (kind) {
    case WeightKind::f32: STRIX_PROJECT_CASE(f32); break;
    case WeightKind::f16: STRIX_PROJECT_CASE(f16); break;
    case WeightKind::bf16: STRIX_PROJECT_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_PROJECT_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_PROJECT_CASE(iq4_nl); break;
    case WeightKind::h32_iq4_nl: STRIX_PROJECT_CASE(h32_iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_PROJECT_CASE(iq4_xs); break;
    case WeightKind::q5_1: STRIX_PROJECT_CASE(q5_1); break;
    case WeightKind::q4_k: STRIX_PROJECT_CASE(q4_k); break;
    case WeightKind::q5_k: STRIX_PROJECT_CASE(q5_k); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_PROJECT_CASE(k); break;
    STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_PROJECT_CASE
    check_hip(
        hipGetLastError(),
        "HIP routed-expert projection launch");
}

template <typename Output>
void launch_down_by_kind(
    WeightKind kind,
    const float* intermediate,
    const std::uint32_t* routes,
    const float* route_weights,
    std::uint32_t slot,
    const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size,
    std::uint32_t hidden_size,
    std::uint32_t experts,
    Output* output, const std::uint32_t* status) {
#define STRIX_DOWN_CASE(kind_name)     STRIX_HIP_LAUNCH_GGL(Wave32,          HIP_KERNEL_NAME(             selected_down_accumulate_kernel<                 Output, WeightKind::kind_name>),         dim3(hidden_size), dim3(kThreads), 0, hip_execution_stream(),         intermediate, routes, route_weights, slot,         reinterpret_cast<const void*>(weights.address),         intermediate_size, hidden_size, experts, output, status, nullptr)
    switch (kind) {
    case WeightKind::f32: STRIX_DOWN_CASE(f32); break;
    case WeightKind::f16: STRIX_DOWN_CASE(f16); break;
    case WeightKind::bf16: STRIX_DOWN_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_DOWN_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_DOWN_CASE(iq4_nl); break;
    case WeightKind::h32_iq4_nl: STRIX_DOWN_CASE(h32_iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_DOWN_CASE(iq4_xs); break;
    case WeightKind::q5_1: STRIX_DOWN_CASE(q5_1); break;
    case WeightKind::q4_k: STRIX_DOWN_CASE(q4_k); break;
    case WeightKind::q5_k: STRIX_DOWN_CASE(q5_k); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_DOWN_CASE(k); break;
    STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_DOWN_CASE
    check_hip(
        hipGetLastError(),
        "HIP routed-expert down launch");
}
#endif

// moe-wave-rows slot workspace: after the incumbent temporary block, 16-byte aligned; top_k x 2I floats.
constexpr std::uint64_t wave_rows_slots_offset(std::uint64_t intermediate, std::uint64_t hidden) noexcept {
    return ((2ULL * intermediate + hidden) * sizeof(float) + sizeof(std::uint32_t) + 15ULL) & ~15ULL;
}

bool wave_rows_dot2(const HipMoeExpertsLauncherConfig& config, const RoutedTensors& tensors) noexcept {
    if (!config.decode_bf16_dot2 || !config.wave_rows || tensors.fused_gate_up) return false;
    const auto gate = tensors.gate.manifest->ggml_type, down = tensors.down.manifest->ggml_type;
    return gate != 20U && down != 20U && gate != moe_core::h32::gguf_type &&
        moe_core::moe_wave_rows_triplet(gate, tensors.up.manifest->ggml_type, down) &&
        config.hidden_size % (gate == 8U ? 32U : 256U) == 0U &&
        config.intermediate_size % (down == 12U || down == 13U || down == 14U ? 256U : 32U) == 0U;
}

bool wave_rows_stage_h32(const HipMoeExpertsLauncherConfig& config, WeightKind gate, WeightKind up,
    WeightKind down) noexcept {
    return config.h32_stage && gate == WeightKind::h32_iq4_nl && up == gate && down == gate &&
        config.hidden_size % moe_core::h32::width == 0U && config.intermediate_size % moe_core::h32::width == 0U;
}

template <class InputView, class OutputView>
void launch_wave_rows_stage_h32_input(InputView input, OutputView output, std::uint32_t width,
    std::uint32_t rows, const std::uint32_t* status) {
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_stage_h32_input_kernel<InputView, OutputView>),
        dim3((width + kThreads - 1U) / kThreads, rows), dim3(kThreads), 0, hip_execution_stream(),
        input, output, width, status);
    check_hip(hipGetLastError(), "HIP wave-row H32 input staging");
}
#if STRIX_MOE_EXPERTS_OUT(1)  // single-row views: part 1 launches them; the cohort views stay with their only user
template <typename Input>
void launch_wave_rows_stage_h32_input(ExactAddr<const Input> input, ExactAddr<float> output, std::uint32_t width,
    std::uint32_t rows, const std::uint32_t* status) {
    moe_experts_tu::launch_wave_rows_stage_h32_input<Input>(input.base, input.row, input.slot, output.base, output.row,
        output.slot, width, rows, status);
}
#endif

// moe-wave-rows loads-ahead trait: chunks issued per group (8 = a whole 2048-feature Q4_K row, 4 Q5_1 down slots of 512).
// STRIX_MOE_WAVE_AHEAD (default on; exact either way): this trait for the wave rows, the exact rows and the Q5_1
// slot-parallel raw dots. =0, the baseline or STRIX_QPF2K_DEFAULTS=0 keep the one-chunk loops.
constexpr unsigned kWaveRowsAhead = 8U;
}  // namespace
#if STRIX_MOE_EXPERTS_IN(0)
bool moe_experts_tu::wave_rows_ahead_enabled() {
    static const bool enabled = qpf2k::long_context_item_enabled("STRIX_MOE_WAVE_AHEAD", false);
    return enabled && !qpf2k::baseline;
}
#endif
namespace {
using moe_experts_tu::wave_rows_ahead_enabled;

bool wave_rows_fused_ahead_enabled() {
    static const bool enabled = envcfg::flag("STRIX_MOE_WAVE_FUSED_AHEAD", false, EnvFlagMatch::exact);
    return enabled && wave_rows_ahead_enabled();
}

// Fused gate/up + activation (WaveLeaf::fused_activation, hip_moe_wave_rows.inc): Q4_K gate, one row per wave, whole
// 256-feature chunks, no Dot2 / H32 staging; pairing with loads-ahead requires explicit opt-in.
// Same bits as gate/up followed by batched_routed_activation_kernel; the down kernel reads the same slot layout.
bool wave_rows_fused_activation(WeightKind gate_kind, std::uint32_t input_width, bool pair, bool dot2) {
    return gate_kind == WeightKind::q4_k && input_width % 256U == 0U && !pair && !dot2 &&
        (!wave_rows_ahead_enabled() || wave_rows_fused_ahead_enabled());
}

// One wave per selected slot, one block per output. Only whole K blocks use the raw decoder.
inline bool grouped_k_down(WeightKind kind, unsigned width, unsigned top_k) {
    if ((kind != WeightKind::q5_k && kind != WeightKind::q6_k) || width == 0U || width % 256U != 0U ||
        top_k < 2U || top_k > kThreads / 32U) return false;
    static const bool enabled = envcfg::flag("STRIX_MOE_GROUPED_K_DOWN", false, EnvFlagMatch::exact);
    return enabled && !qpf2k::baseline;
}

#if STRIX_MOE_EXPERTS_OUT(1)
template <bool StageH32 = false, typename Input>
void launch_wave_rows_gate_up(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t top_k,
    const RuntimeTensorBinding& gate, const RuntimeTensorBinding& up, std::uint32_t input_width,
    std::uint32_t output_width, std::uint32_t experts, float* slots, const std::uint32_t* status, bool pair,
    bool dot2 = false, bool fused_activation = false) {
    moe_experts_tu::launch_wave_rows_gate_up<StageH32, Input>(kind, input, routes, top_k, gate, up, input_width, output_width, experts, slots, status, pair, dot2, fused_activation);
}
void launch_wave_rows_down(WeightKind kind, const float* slots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t top_k, const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size, std::uint32_t hidden_size, std::uint32_t experts, float* output,
    const std::uint32_t* status, bool pair, bool dot2 = false, bool stage_h32 = false) {
    moe_experts_tu::launch_wave_rows_down(kind, slots, routes, route_weights, top_k, weights, intermediate_size, hidden_size, experts, output, status, pair, dot2, stage_h32);
}
#else
// Two raw chunks per wave. Keep the incumbent until register pressure and identity are qualified.
constexpr WaveLeaf kWaveKquantAhead{false, 2U};

template <bool Down, typename Launch>
bool try_wave_kquant_ahead(WeightKind kind, unsigned width, bool pair, bool dot2, Launch launch) {
    static const bool enabled = envcfg::flag("STRIX_MOE_WAVE_KQUANT_AHEAD", false, EnvFlagMatch::exact);
    if (!enabled || pair || dot2 || width % 256U != 0U || !wave_rows_ahead_enabled()) return false;
    switch (kind) {
    case WeightKind::q5_k: launch.template operator()<WeightKind::q5_k>(); break;
    case WeightKind::q6_k:
        if constexpr (Down) launch.template operator()<WeightKind::q6_k>();
        else return false;
        break;
    case WeightKind::q8_0: launch.template operator()<WeightKind::q8_0>(); break;
    case WeightKind::iq4_nl: launch.template operator()<WeightKind::iq4_nl>(); break;
    default: return false;
    }
    return true;
}

bool wave_scatter_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SCATTER_REDUCE", false, EnvFlagMatch::exact);
    return enabled;
}

template <bool Scatter, bool StageH32, typename Input>
void launch_wave_rows_gate_up_impl(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t top_k,
    const RuntimeTensorBinding& gate, const RuntimeTensorBinding& up, std::uint32_t input_width,
    std::uint32_t output_width, std::uint32_t experts, float* slots, const std::uint32_t* status, bool pair,
    bool dot2, bool fused_activation) {
    const std::uint32_t rows_per_block = pair && !dot2 ? 16U : 8U;  // eight waves per block, one or two rows per wave
    if (fused_activation) {  // wave_rows_fused_activation admitted it; the slots then hold the activation already
        auto launch = [&]<WaveLeaf Leaf>() {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_gate_up_kernel<1U, Input, WeightKind::q4_k, false, Leaf, Scatter>),
                dim3((output_width + 7U) / 8U, top_k), dim3(kThreads), 0, hip_execution_stream(), input, routes,
                reinterpret_cast<const void*>(gate.address), reinterpret_cast<const void*>(up.address),
                input_width, output_width, experts, slots, status);
        };
        if (wave_rows_fused_ahead_enabled()) launch.template operator()<kWaveLeafFusedAhead>();
        else launch.template operator()<kWaveLeafFusedActivation>();
        check_hip(hipGetLastError(), "HIP fused wave-row routed-expert gate/up activation launch");
        return;
    }
    const dim3 grid((output_width + rows_per_block - 1U) / rows_per_block, 2U * top_k);
    // Loads-ahead trait (hip_moe_wave_rows.inc, same bits): one-row Q4_K rows of whole 256-feature chunks.
    if (!StageH32 && wave_rows_ahead_enabled() && !pair && !dot2 && kind == WeightKind::q4_k && input_width % 256U == 0U) {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_gate_up_kernel<1U, Input, WeightKind::q4_k, false, WaveLeaf{false, kWaveRowsAhead}, Scatter>),
            grid, dim3(kThreads), 0, hip_execution_stream(), input, routes, reinterpret_cast<const void*>(gate.address),
            reinterpret_cast<const void*>(up.address), input_width, output_width, experts, slots, status);
        check_hip(hipGetLastError(), "HIP wave-row routed-expert gate/up launch");
        return;
    }
    if constexpr (!StageH32) {
        if (try_wave_kquant_ahead<false>(kind, input_width, pair, dot2, [&]<WeightKind Kind>() {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_gate_up_kernel<1U, Input, Kind, false, kWaveKquantAhead, Scatter>),
                grid, dim3(kThreads), 0, hip_execution_stream(), input, routes, reinterpret_cast<const void*>(gate.address),
                reinterpret_cast<const void*>(up.address), input_width, output_width, experts, slots, status);
        })) {
            check_hip(hipGetLastError(), "HIP wave-row loads-ahead gate/up launch");
            return;
        }
    }
#define STRIX_WAVE_GATE_UP_LAUNCH(rows, kind_name, dot2_value) STRIX_HIP_LAUNCH_GGL(Wave32, \
        HIP_KERNEL_NAME(wave_rows_gate_up_kernel<rows, Input, WeightKind::kind_name, dot2_value, WaveLeaf{StageH32, 0U}, \
            Scatter && !dot2_value && WeightKind::kind_name != WeightKind::h32_iq4_nl>), grid, dim3(kThreads), 0, \
        hip_execution_stream(), input, routes, reinterpret_cast<const void*>(gate.address), \
        reinterpret_cast<const void*>(up.address), input_width, output_width, experts, slots, status)
#define STRIX_WAVE_GATE_UP_CASE(kind_name) \
    do { if (dot2) STRIX_WAVE_GATE_UP_LAUNCH(1U, kind_name, true); \
         else if (pair) STRIX_WAVE_GATE_UP_LAUNCH(2U, kind_name, false); \
         else STRIX_WAVE_GATE_UP_LAUNCH(1U, kind_name, false); } while (false)
    if constexpr (StageH32) {
        if (pair) STRIX_WAVE_GATE_UP_LAUNCH(2U, h32_iq4_nl, false);
        else STRIX_WAVE_GATE_UP_LAUNCH(1U, h32_iq4_nl, false);
    } else {
        switch (kind) {
        case WeightKind::q4_k: STRIX_WAVE_GATE_UP_CASE(q4_k); break;
        case WeightKind::q5_k: STRIX_WAVE_GATE_UP_CASE(q5_k); break;
        case WeightKind::q8_0: STRIX_WAVE_GATE_UP_CASE(q8_0); break;
        case WeightKind::iq4_nl:
            if (pair) STRIX_WAVE_GATE_UP_LAUNCH(2U, iq4_nl, false);
            else STRIX_WAVE_GATE_UP_LAUNCH(1U, iq4_nl, false);
            break;
        case WeightKind::h32_iq4_nl:
            if (pair) STRIX_WAVE_GATE_UP_LAUNCH(2U, h32_iq4_nl, false);
            else STRIX_WAVE_GATE_UP_LAUNCH(1U, h32_iq4_nl, false);
            break;
        default: throw std::logic_error("moe-wave-rows gate/up kind outside wave_rows_kinds");
        }
    }
#undef STRIX_WAVE_GATE_UP_CASE
#undef STRIX_WAVE_GATE_UP_LAUNCH
    check_hip(hipGetLastError(), "HIP wave-row routed-expert gate/up launch");
}

template <bool StageH32 = false, typename Input>
void launch_wave_rows_gate_up(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t top_k,
    const RuntimeTensorBinding& gate, const RuntimeTensorBinding& up, std::uint32_t input_width,
    std::uint32_t output_width, std::uint32_t experts, float* slots, const std::uint32_t* status, bool pair,
    bool dot2 = false, bool fused_activation = false) {
    if (!StageH32 && wave_scatter_enabled())
        launch_wave_rows_gate_up_impl<true, StageH32>(kind, input, routes, top_k, gate, up, input_width,
            output_width, experts, slots, status, pair, dot2, fused_activation);
    else
        launch_wave_rows_gate_up_impl<false, StageH32>(kind, input, routes, top_k, gate, up, input_width,
            output_width, experts, slots, status, pair, dot2, fused_activation);
}

template <bool Scatter>
void launch_wave_rows_down_impl(WeightKind kind, const float* slots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t top_k, const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size, std::uint32_t hidden_size, std::uint32_t experts, float* output,
    const std::uint32_t* status, bool pair, bool dot2, bool stage_h32) {
    const std::uint32_t rows_per_block = pair && !dot2 ? 16U : 8U;
    const dim3 grid((hidden_size + rows_per_block - 1U) / rows_per_block);
    if (!stage_h32 && !dot2 && grouped_k_down(kind, intermediate_size, top_k)) {
        const auto launch = [&]<WeightKind Kind>() {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_grouped_k_down_kernel<Kind, kWaveKquantAhead, Scatter>),
                dim3(hidden_size), dim3(32U * top_k), 0, hip_execution_stream(), slots, routes, route_weights, top_k,
                reinterpret_cast<const void*>(weights.address), intermediate_size, hidden_size, experts, output, status);
        };
        if (kind == WeightKind::q5_k) launch.template operator()<WeightKind::q5_k>();
        else launch.template operator()<WeightKind::q6_k>();
        check_hip(hipGetLastError(), "HIP grouped K down");
        return;
    }
    // Loads-ahead trait (hip_moe_wave_rows.inc, same bits): one-row Q5_1 / Q4_K rows of whole 256-feature chunks.
    if (!stage_h32 && wave_rows_ahead_enabled() && !pair && !dot2 && intermediate_size % 256U == 0U &&
        (kind == WeightKind::q5_1 || kind == WeightKind::q4_k)) {
        if (kind == WeightKind::q5_1)
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_down_accumulate_kernel<1U, WeightKind::q5_1, false, WaveLeaf{false, kWaveRowsAhead}, Scatter>),
                grid, dim3(kThreads), 0, hip_execution_stream(), slots, routes, route_weights, top_k,
                reinterpret_cast<const void*>(weights.address), intermediate_size, hidden_size, experts, output, status);
        else
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_down_accumulate_kernel<1U, WeightKind::q4_k, false, WaveLeaf{false, kWaveRowsAhead}, Scatter>),
                grid, dim3(kThreads), 0, hip_execution_stream(), slots, routes, route_weights, top_k,
                reinterpret_cast<const void*>(weights.address), intermediate_size, hidden_size, experts, output, status);
        check_hip(hipGetLastError(), "HIP wave-row routed-expert down launch");
        return;
    }
    if (!stage_h32 && try_wave_kquant_ahead<true>(kind, intermediate_size, pair, dot2, [&]<WeightKind Kind>() {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(wave_rows_down_accumulate_kernel<1U, Kind, false, kWaveKquantAhead, Scatter>),
            grid, dim3(kThreads), 0, hip_execution_stream(), slots, routes, route_weights, top_k,
            reinterpret_cast<const void*>(weights.address), intermediate_size, hidden_size, experts, output, status);
    })) {
        check_hip(hipGetLastError(), "HIP wave-row loads-ahead down launch");
        return;
    }
#define STRIX_WAVE_DOWN_LAUNCH(rows, kind_name, dot2_value, stage_value) STRIX_HIP_LAUNCH_GGL(Wave32, \
        HIP_KERNEL_NAME(wave_rows_down_accumulate_kernel<rows, WeightKind::kind_name, dot2_value, WaveLeaf{stage_value, 0U}, \
            Scatter && !dot2_value && WeightKind::kind_name != WeightKind::h32_iq4_nl>), grid, dim3(kThreads), 0, \
        hip_execution_stream(), slots, routes, route_weights, top_k, reinterpret_cast<const void*>(weights.address), \
        intermediate_size, hidden_size, experts, output, status)
#define STRIX_WAVE_DOWN_CASE(kind_name) \
    do { if (dot2) STRIX_WAVE_DOWN_LAUNCH(1U, kind_name, true, false); \
         else if (pair) STRIX_WAVE_DOWN_LAUNCH(2U, kind_name, false, false); \
         else STRIX_WAVE_DOWN_LAUNCH(1U, kind_name, false, false); } while (false)
    switch (kind) {
    case WeightKind::q5_1: STRIX_WAVE_DOWN_CASE(q5_1); break;
    case WeightKind::q8_0: STRIX_WAVE_DOWN_CASE(q8_0); break;
    case WeightKind::q4_k: STRIX_WAVE_DOWN_CASE(q4_k); break;
    case WeightKind::iq4_nl:
        if (pair) STRIX_WAVE_DOWN_LAUNCH(2U, iq4_nl, false, false);
        else STRIX_WAVE_DOWN_LAUNCH(1U, iq4_nl, false, false);
        break;
    case WeightKind::h32_iq4_nl:
        if (stage_h32) {
            if (pair) STRIX_WAVE_DOWN_LAUNCH(2U, h32_iq4_nl, false, true);
            else STRIX_WAVE_DOWN_LAUNCH(1U, h32_iq4_nl, false, true);
        } else if (pair) STRIX_WAVE_DOWN_LAUNCH(2U, h32_iq4_nl, false, false);
        else STRIX_WAVE_DOWN_LAUNCH(1U, h32_iq4_nl, false, false);
        break;
    case WeightKind::q5_k: STRIX_WAVE_DOWN_CASE(q5_k); break;
    case WeightKind::q6_k: STRIX_WAVE_DOWN_CASE(q6_k); break;
    default: throw std::logic_error("moe-wave-rows down kind outside wave_rows_kinds");
    }
#undef STRIX_WAVE_DOWN_CASE
#undef STRIX_WAVE_DOWN_LAUNCH
    check_hip(hipGetLastError(), "HIP wave-row routed-expert down launch");
}

void launch_wave_rows_down(WeightKind kind, const float* slots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t top_k, const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size, std::uint32_t hidden_size, std::uint32_t experts, float* output,
    const std::uint32_t* status, bool pair, bool dot2 = false, bool stage_h32 = false) {
    if (wave_scatter_enabled())
        launch_wave_rows_down_impl<true>(kind, slots, routes, route_weights, top_k, weights,
            intermediate_size, hidden_size, experts, output, status, pair, dot2, stage_h32);
    else
        launch_wave_rows_down_impl<false>(kind, slots, routes, route_weights, top_k, weights,
            intermediate_size, hidden_size, experts, output, status, pair, dot2, stage_h32);
}
#endif

#if STRIX_MOE_EXPERTS_OUT(0)
void enqueue_deferred_moe_status(const std::uint32_t* local, DeferredMoeDomain domain) {
    moe_experts_tu::enqueue_deferred_moe_status(local, domain);
}
#else
__global__ void publish_deferred_moe_first_error(const std::uint32_t* local,
    std::uint32_t* record, std::uint32_t domain) {
    // One thread, one stream: completion of this node precedes the next layer's
    // workspace reset. Existing arithmetic kernels and status words are intact.
    merge_deferred_moe_first_error(*reinterpret_cast<DeferredMoeFirstError*>(record),
        *local, static_cast<DeferredMoeDomain>(domain));
}
void enqueue_deferred_moe_status(const std::uint32_t* local, DeferredMoeDomain domain) {
    STRIX_HIP_LAUNCH_GGL(Wave32, publish_deferred_moe_first_error,dim3(1),dim3(1),0,hip_execution_stream(),
        local,hip_deferred_moe_status(),static_cast<std::uint32_t>(domain));
    check_hip(hipGetLastError(),"publish deferred MoE first-error record");
}
#endif

using moe_experts_tu::H256RoutedBanks;

H256RoutedBanks h256_routed_banks(const HipMoeExpertsLauncherConfig& c, const RoutedTensors& t) {
    if (t.fused_gate_up) return {};
    const auto find = [&](const RuntimeTensorBinding* b, unsigned rows, unsigned columns) {
        return q6p::iu4::find_q4_g64_h256(reinterpret_cast<const void*>(b->address), rows, columns, c.expert_count);
    };
    auto gate = find(t.gate.runtime, c.intermediate_size, c.hidden_size);
    if (!gate) return {};
    auto up = find(t.up.runtime, c.intermediate_size, c.hidden_size);
    auto down = find(t.down.runtime, c.hidden_size, c.intermediate_size);
    if (!up || !down || !c.wave_rows || c.hidden_size + c.hidden_size / 64ULL > 8ULL * c.intermediate_size)
        throw std::invalid_argument("H256 A8 experts require three calibrated banks and the wave-rows workspace");
    return {std::move(gate), std::move(up), std::move(down)};
}

#if STRIX_MOE_EXPERTS_OUT(1)
template <typename Storage>
void launch_h256_routed_rows(const HipMoeExpertsLauncherConfig& c, const H256RoutedBanks& banks,
    const Storage* input, float* activation, const std::uint32_t* routes, const float* route_weights,
    float* slots, float* output, const std::uint32_t* status) {
    moe_experts_tu::launch_h256_routed_rows<Storage>(c, banks, input, activation, routes, route_weights, slots, output, status);
}
#else
template <typename Storage>
void launch_h256_routed_rows(const HipMoeExpertsLauncherConfig& c, const H256RoutedBanks& banks,
    const Storage* input, float* activation, const std::uint32_t* routes, const float* route_weights,
    float* slots, float* output, const std::uint32_t* status) {
    const auto H = c.hidden_size, I = c.intermediate_size, K = c.top_k, E = c.expert_count;
    const auto stream = hip_execution_stream();
    STRIX_HIP_LAUNCH_GGL(Wave32, wave_rows_stage_h256_a8_kernel<Storage>,
        dim3(H / 256U), dim3(32), 0, stream, input, 0U, activation, 0U, H, status);
    STRIX_HIP_LAUNCH_GGL(Wave32,
        HIP_KERNEL_NAME(wave_rows_gate_up_kernel<1U, float, WeightKind::q4_k, false, kWaveLeafH256A8>),
        dim3((I + 7U) / 8U, K), dim3(kThreads), 0, stream, activation, routes, banks.gate->base, banks.up->base,
        H, I, E, slots, status);
    // Each slot's unused up half is large enough for its A8 codes and scales.
    STRIX_HIP_LAUNCH_GGL(Wave32, wave_rows_stage_h256_a8_kernel<float>,
        dim3(I / 256U, K), dim3(32), 0, stream, slots, 2U * I, slots + I,
        2U * I * static_cast<unsigned>(sizeof(float)), I, status);
    STRIX_HIP_LAUNCH_GGL(Wave32,
        HIP_KERNEL_NAME(wave_rows_down_accumulate_kernel<1U, WeightKind::q4_k, false, kWaveLeafH256A8>),
        dim3((H + 7U) / 8U), dim3(kThreads), 0, stream, slots, routes, route_weights, K, banks.down->base,
        I, H, E, output, status);
    check_hip(hipGetLastError(), "HIP H256 A8 routed expert rows");
    q6p::iu4::h256_a8_expert_launches.fetch_add(1U, std::memory_order_relaxed);
}
#endif

// Routed banks of a bound rot-lut pack (strix/hip_rot_lut_binding.hpp). The plan binds the three banks of a layer
// together, so a registered gate implies up and down. The evaluation writes the family's [gate | up] slots after the
// incumbent temporary block (wave_rows_slots_offset), so the step's temporary must hold them. A layer whose three banks
// are bound runs the pack under every routed configuration: the plain step here, and decode windows and cohorts as the
// grouped trait of the exact union (exact_rot_lut_rows_enqueue). An explicitly bound pack takes precedence over the
// A8 expert arithmetic (the A8 operands quantize the stored weights the pack replaces). Prompt steps keep the stored
// experts where their owner says so (a full-T exact step, rows under q6p::iu4::SuspendScope, where find_bound answers
// nothing). A layer the pack cannot serve is one strix-decline/v1 row.
struct RotLutRoutedBanks {
    std::shared_ptr<const hip_rot_lut::BoundMatrix> gate, up, down;
    explicit operator bool() const { return static_cast<bool>(gate); }
};
bool rot_lut_routed_bound(const HipMoeExpertsLauncherConfig& c, const RoutedTensors& t) {
    if (hip_rot_lut::bound_count() == 0U || t.fused_gate_up) return false;
    return hip_rot_lut::find_bound(reinterpret_cast<const void*>(t.gate.runtime->address), c.intermediate_size, c.hidden_size,
        c.expert_count) != nullptr;
}
RotLutRoutedBanks rot_lut_routed_banks(const HipMoeExpertsLauncherConfig& c, const RoutedTensors& t,
    const ExecutionBufferAddress& temporary) {
    if (!rot_lut_routed_bound(c, t)) return {};
    const auto find = [&](const RuntimeTensorBinding* b, unsigned rows, unsigned columns) {
        return hip_rot_lut::find_bound(reinterpret_cast<const void*>(b->address), rows, columns, c.expert_count);
    };
    RotLutRoutedBanks banks{find(t.gate.runtime, c.intermediate_size, c.hidden_size),
        find(t.up.runtime, c.intermediate_size, c.hidden_size), find(t.down.runtime, c.hidden_size, c.intermediate_size)};
    const auto slot_bytes = wave_rows_slots_offset(c.intermediate_size, c.hidden_size) +
        2ULL * c.top_k * c.intermediate_size * sizeof(float);
    const char* why = !banks.gate || !banks.up || !banks.down ? "the gate, up and down banks are not all bound" :
        c.top_k == 0U || c.top_k > hip_rot_lut::kMaxRoutedSlots ? "more routed slots than one pack launch takes" :
        temporary.bytes < slot_bytes ? "the temporary of the step holds no [gate | up] slots" : nullptr;
    if (why) {
        hip_rot_lut::record_site_decline("routed_experts", why);
        return {};
    }
    return banks;
}

// The plain step: the input stage, gate / up and the family's activation in one launch (routed_gate_up_activation:
// the slot bytes of routed_gate_up followed by batched_routed_activation_kernel), then the down and its slot-ordered sum.
// A bank pair of two widths, or `fused` false (the probe's reference arm), keeps the three launches.
template <typename Storage>
void launch_rot_lut_routed_rows(const HipMoeExpertsLauncherConfig& c, const RotLutRoutedBanks& banks, const Storage* input,
    const std::uint32_t* routes, const float* route_weights, float* slots, float* output, const std::uint32_t* status,
    bool fused = true) {
    const auto I = c.intermediate_size, K = c.top_k;
    const auto stream = hip_execution_stream();
    const std::size_t stride = 2ULL * I;
    if (fused && banks.gate->view.bits == banks.up->view.bits) {
        check_hip(hip_rot_lut::routed_gate_up_activation(*banks.gate, *banks.up, input, sizeof(Storage) == 2U, routes, K, slots,
            stride, status, stream), "HIP rot-lut routed expert gate/up activation");
    } else {
        check_hip(hip_rot_lut::routed_gate_up(*banks.gate, *banks.up, input, sizeof(Storage) == 2U, routes, K, slots, stride,
            stream), "HIP rot-lut routed expert gate/up");
        // The family's own activation on the [gate | up] slots.
#if STRIX_MOE_EXPERTS_IN(0)
        STRIX_HIP_LAUNCH_GGL(Wave32, batched_routed_activation_kernel, dim3((I + kThreads - 1U) / kThreads, K), dim3(kThreads), 0,
            stream, slots, I, status);
#else  // part 6 (the grouped rows probe): the kernel is part 0's
        moe_experts_tu::launch_batched_routed_activation(dim3((I + kThreads - 1U) / kThreads, K), stream, slots, I, status);
#endif
        check_hip(hipGetLastError(), "HIP rot-lut routed expert activation");
    }
    check_hip(hip_rot_lut::routed_down(*banks.down, slots, stride, routes, route_weights, K, output, stream),
        "HIP rot-lut routed expert down");
    hip_rot_lut::routed_launches.fetch_add(1U, std::memory_order_relaxed);
}

#if STRIX_MOE_EXPERTS_OUT(0)
template <typename Storage>
void launch_typed(const HipMoeExpertsLauncherConfig& config, const ExecutionBufferAddress& hidden,
    const ExecutionBufferAddress& route_indices, const ExecutionBufferAddress& route_weights,
    const ExecutionBufferAddress& output, const ExecutionBufferAddress& temporary, const RoutedTensors& tensors,
    const std::uint32_t* producer_status = nullptr, const H256RoutedBanks& h256 = {}) {
    moe_experts_tu::launch_typed<Storage>(config, hidden, route_indices, route_weights, output, temporary, tensors, producer_status, h256);
}
#else
template <typename Storage>
void launch_typed(
    const HipMoeExpertsLauncherConfig& config,
    const ExecutionBufferAddress& hidden,
    const ExecutionBufferAddress& route_indices,
    const ExecutionBufferAddress& route_weights,
    const ExecutionBufferAddress& output,
    const ExecutionBufferAddress& temporary,
    const RoutedTensors& tensors, const std::uint32_t* producer_status = nullptr,
    const H256RoutedBanks& h256 = {}) {
    const auto* input =
        reinterpret_cast<const Storage*>(
            hidden.address);
    const auto* routes =
        reinterpret_cast<const std::uint32_t*>(
            route_indices.address);
    const auto* weights =
        reinterpret_cast<const float*>(
            route_weights.address);
    auto* workspace =
        reinterpret_cast<float*>(
            temporary.address);
    auto* accumulation = workspace + 2ULL * config.intermediate_size;
    auto* local_status = reinterpret_cast<std::uint32_t*>(accumulation + config.hidden_size);
    const auto* status = producer_status ? producer_status : local_status;
    if (auto* pair = dist::lockstep::ExecutionScope::checked(hip_execution_stream())) {
        if constexpr (std::is_same_v<Storage, std::uint16_t>) {
            if (config.wave_rows && !h256 && !tensors.fused_gate_up && !wave_rows_dot2(config, tensors) &&
                !rot_lut_routed_banks(config, tensors, temporary) && (hip_graph_status() || hip_deferred_moe_status())) {
                auto* slots = reinterpret_cast<float*>(temporary.address +
                    wave_rows_slots_offset(config.intermediate_size, config.hidden_size));
                if (weight_kind(tensors.gate.manifest->ggml_type) != WeightKind::q4_k ||
                    weight_kind(tensors.up.manifest->ggml_type) != WeightKind::q4_k ||
                    weight_kind(tensors.down.manifest->ggml_type) != WeightKind::q5_1)
                    throw std::invalid_argument("split experts require packed Q4_K gate/up and Q5_1 down");
                dist::lockstep::enqueue_packed_experts({config.hidden_size, config.intermediate_size,
                    config.expert_count, config.top_k, 1U, reinterpret_cast<const void*>(tensors.gate.runtime->address),
                    reinterpret_cast<const void*>(tensors.up.runtime->address),
                    reinterpret_cast<const void*>(tensors.down.runtime->address), input, routes, weights,
                    reinterpret_cast<std::uint16_t*>(output.address), slots, accumulation, pair->routed.serial_plan,
                    producer_status});
                return;
            }
        }
        throw std::invalid_argument("split experts require native BF16 wave rows with deferred status");
    }

    // moe-wave-rows: the per-slot sequence as three launches over all slots (gate+up, activation, ordered down);
    // the slot workspace follows the incumbent's [2I gate/up | H accumulation | status] block (wave_rows_slots_offset).
    const auto rot_lut = h256 ? RotLutRoutedBanks{} : rot_lut_routed_banks(config, tensors, temporary);
    const bool wave_rows = h256 || rot_lut || (config.wave_rows && !tensors.fused_gate_up &&
        moe_core::moe_wave_rows_triplet(tensors.gate.manifest->ggml_type, tensors.up.manifest->ggml_type,
            tensors.down.manifest->ggml_type));
    // Wave down starts at +0 in registers (narrow initializes on slot zero), and
    // H32 staging writes its own input. Invalid rows never commit. Other routes
    // retain the full clear, including the additive per-slot fallback.
    static const bool fold_enabled = envcfg::flag("STRIX_MOE_WAVE_LAUNCH_FOLD", false, EnvFlagMatch::exact);
    const bool fold = fold_enabled && wave_rows && !rot_lut && !h256;
    if (!fold) {
        check_hip(hipMemsetAsync(accumulation, 0,
            static_cast<std::size_t>(config.hidden_size) * sizeof(float) + sizeof(std::uint32_t),
            hip_execution_stream()), "clear routed-expert FP32 accumulation and status");
    }
    if (!producer_status) {
        const auto validate = [&]<bool InitializeStatus>() {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(validate_routes_kernel<InitializeStatus>),
                dim3(1), dim3(kThreads), 0, hip_execution_stream(), routes, weights, config.top_k,
                config.expert_count, local_status, hip_graph_status(), nullptr);
        };
        if (fold) validate.template operator()<true>();
        else validate.template operator()<false>();
        check_hip(hipGetLastError(), "validate routed-expert routes");
    }

    if (rot_lut) {
        auto* slots = reinterpret_cast<float*>(temporary.address +
            wave_rows_slots_offset(config.intermediate_size, config.hidden_size));
        launch_rot_lut_routed_rows(config, rot_lut, input, routes, weights, slots, accumulation, status);
    } else if (h256) {
        auto* slots = reinterpret_cast<float*>(temporary.address +
            wave_rows_slots_offset(config.intermediate_size, config.hidden_size));
        launch_h256_routed_rows(config, h256, input, workspace, routes, weights, slots, accumulation, status);
    } else if (wave_rows) {
        const bool dot2 = wave_rows_dot2(config, tensors);
        auto* slots = reinterpret_cast<float*>(temporary.address +
            wave_rows_slots_offset(config.intermediate_size, config.hidden_size));
        const auto gate = weight_kind(tensors.gate.manifest->ggml_type);
        const auto up = weight_kind(tensors.up.manifest->ggml_type);
        const auto down = weight_kind(tensors.down.manifest->ggml_type);
        const auto H = config.hidden_size, I = config.intermediate_size, K = config.top_k, E = config.expert_count;
        const bool stage_h32 = wave_rows_stage_h32(config, gate, up, down);
        const dim3 activation_grid((I + kThreads - 1U) / kThreads, K);
        const bool narrow = [&] {
            if constexpr (std::is_same_v<Storage, std::uint16_t>) {
                return !dot2 && gate == up && moe_experts_tu::try_narrow(
                    {input, routes, weights, accumulation, H, K, K, H,
                     reinterpret_cast<const void*>(tensors.gate.runtime->address),
                     reinterpret_cast<const void*>(tensors.up.runtime->address),
                     reinterpret_cast<const void*>(tensors.down.runtime->address), status},
                    gate, down, 1U, H, I, K, E);
            }
            return false;
        }();
        if (!narrow && stage_h32) {
            // Gate/up owns the accumulation area until down overwrites it.
            launch_wave_rows_stage_h32_input(ExactAddr<const Storage>{input}, ExactAddr<float>{accumulation}, H, 1U, status);
            launch_wave_rows_gate_up<true>(gate, accumulation, routes, K, *tensors.gate.runtime, *tensors.up.runtime,
                H, I, E, slots, status, config.wave_pair);
            const ExactAddr<float> slot_view{slots, 0U, 2ULL * I};
#if STRIX_MOE_EXPERTS_IN(6)
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_grouped_activation_kernel<ExactAddr, true>),
                activation_grid, dim3(kThreads), 0, hip_execution_stream(), slot_view, K, I, status);
#else  // part 0: the rows part launches every exact grouped activation
            moe_experts_tu::launch_exact_grouped_activation_h32(activation_grid, hip_execution_stream(), slot_view.base,
                slot_view.row, slot_view.slot, K, I, status);
#endif
        } else if (!narrow) {
            const bool fused = wave_rows_fused_activation(gate, H, config.wave_pair, dot2);
            launch_wave_rows_gate_up(gate, input, routes, K, *tensors.gate.runtime, *tensors.up.runtime,
                H, I, E, slots, status, config.wave_pair, dot2, fused);
            if (!fused)
                STRIX_HIP_LAUNCH_GGL(Wave32, batched_routed_activation_kernel, activation_grid, dim3(kThreads), 0,
                    hip_execution_stream(), slots, I, status);
        }
        check_hip(hipGetLastError(), "HIP wave-row routed-expert activation launch");
        if (!narrow) launch_wave_rows_down(down, slots, routes, weights, K, *tensors.down.runtime, I, H, E,
            accumulation, status, config.wave_pair, dot2, stage_h32);
    }
    for (std::uint32_t slot = 0; !wave_rows &&
         slot < config.top_k;
         ++slot) {
        if (tensors.fused_gate_up) {
            launch_projection_by_kind(
                weight_kind(
                    tensors.gate_up.
                        manifest->ggml_type),
                input,
                routes,
                slot,
                *tensors.gate_up.runtime,
                config.hidden_size,
                2U *
                    config.intermediate_size,
                config.expert_count,
                workspace, status);
        } else {
            launch_projection_by_kind(
                weight_kind(
                    tensors.gate.
                        manifest->ggml_type),
                input,
                routes,
                slot,
                *tensors.gate.runtime,
                config.hidden_size,
                config.intermediate_size,
                config.expert_count,
                workspace, status);
            launch_projection_by_kind(
                weight_kind(
                    tensors.up.
                        manifest->ggml_type),
                input,
                routes,
                slot,
                *tensors.up.runtime,
                config.hidden_size,
                config.intermediate_size,
                config.expert_count,
                workspace +
                    config.intermediate_size, status);
        }

        const auto blocks =
            (config.intermediate_size +
             kThreads - 1U) /
            kThreads;
        STRIX_HIP_LAUNCH_GGL(Wave32,
            routed_activation_kernel,
            dim3(blocks),
            dim3(kThreads),
            0, hip_execution_stream(),
            workspace,
            config.intermediate_size, status, nullptr);
        check_hip(
            hipGetLastError(),
            "HIP routed-expert activation launch");

        launch_down_by_kind(
            weight_kind(
                tensors.down.manifest->
                    ggml_type),
            workspace,
            routes,
            weights,
            slot,
            *tensors.down.runtime,
            config.intermediate_size,
            config.hidden_size,
            config.expert_count,
            accumulation, status);
    }
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(commit_experts_kernel<Storage>),
        dim3((config.hidden_size + kThreads - 1U) / kThreads), dim3(kThreads),
        0, hip_execution_stream(), accumulation,
        reinterpret_cast<Storage*>(output.address), config.hidden_size, status, nullptr);
    check_hip(hipGetLastError(), "commit routed-expert output");
    // Graph replay consumes the existing aggregate status at its completion
    // boundary. Eager C1 retains scratch until this stream has drained.
    if (config.deferred_moe_status) {
        enqueue_deferred_moe_status(status,DeferredMoeDomain::legacy);
    } else if (hip_graph_status() == nullptr) {
        std::uint32_t host_status = 0;
        check_hip(hipMemcpyAsync(&host_status, status, sizeof(host_status),
            hipMemcpyDeviceToHost, hip_execution_stream()), "read routed-expert status");
        check_hip(hipStreamSynchronize(hip_execution_stream()), "drain routed-expert validation");
        if (host_status != 0U) throw std::invalid_argument("HIP routed experts rejected invalid routes or nonfinite weights");
    }
}
#endif

// q4pf-P1: EXACT grouped trait of the serial routed-expert kernels above (selected_projection_kernel,
// routed_activation_kernel, selected_down_accumulate_kernel, commit_experts_kernel), for prompt rows whose
// expert weights are not A8 (Qwen4 q4_k capability route). Grouping changes only which device thread evaluates
// which operation; every (row, slot, output) value is the serial one bit for bit:
//  - gemv_tree order, one wave32 per dot: lane l holds the 256 tree leaves l + 32 j (j = 0..7), each summing its
//    features leaf, leaf + 256, ... ascending as sum + act * weight from +0. Tree stride 128 / 64 / 32 are the
//    in-register adds v[j] = v[j] + v[j + stride / 32]; stride 16 .. 1 are s = s + shfl_down(s, stride): the same
//    operands in the same operand order as scratch[t] += scratch[t + stride], stage by stage (ExactTreeOrder test).
//  - A wave keeps ExactOut outputs x ExactPairs (row, slot) pairs of one expert in registers, so each weight is
//    dequantised (load_weight<Kind>, the serial function) once per block into an LDS strip when the strip fits
//    (moe_core::exact_grouped_strip_lds_bytes), else once per pair tile; read from DRAM once per expert either way.
//  - Activation: batched_routed_activation_kernel (the serial expression) on per-pair [gate | up] slots.
//  - Merge: per row acc = acc + dot * route_weight in slot order 0..k-1 from +0, then store_activation: the serial
//    accumulation chain and commit.
//  - Pair order inside an expert's list is atomics order; it selects threads only, never an operand order.
// Invalid routes or nonfinite route weights set the status word and every later kernel stands down (serial: the same
// word per call); the caller throws after its drain.
// Known-window exact rows: layers on the moe-wave-rows chain use exact_grouped_lists, exact_grouped_activation_kernel,
// exact_rows_gate_up_kernel and the serial wave_rows_down_accumulate_kernel<1>; layers on this serial chain (every
// kind of weight_kind) run enqueue_exact_grouped_moe over the window or, on the prompt route, over the full-T step.
constexpr std::uint32_t kExactOut = 4U, kExactPairs = 4U;

// Cohort windows retain independent arenas. Pass their row bases by value
// so the CSR and all consumers share a row index without uploading metadata.
template <typename T>
struct ExactCohortAddr {
    T* base[kCohortOperatorMaxRows]{};
    std::uint64_t slot = 0;
    __host__ __device__ T* at(std::uint32_t r, std::uint32_t s) const { return base[r] + s * slot; }
};
static_assert(sizeof(ExactCohortAddr<float>) * 3U < 3584U);

ExactAddr<const float> exact_read_view(ExactAddr<float> a) { return {a.base, a.row, a.slot}; }
ExactCohortAddr<const float> exact_read_view(const ExactCohortAddr<float>& a) {
    ExactCohortAddr<const float> out{};
    std::copy(std::begin(a.base), std::end(a.base), std::begin(out.base));
    out.slot = a.slot;
    return out;
}

#if STRIX_MOE_EXPERTS_OUT(6)
#define STRIX_MOE_EXACT_GROUPED_SCAN_ELSEWHERE 1  // the scan kernel is not a template: part 6 alone defines it
#endif
#include "moe_core/hip_moe_exact_grouped.inc"

std::uint64_t exact_grouped_workspace_bytes(std::uint32_t rows, const HipMoeExpertsLauncherConfig& c) {
    return moe_core::ExactGroupedGeometry{c.hidden_size, c.intermediate_size, c.expert_count, c.top_k}.bytes(rows);
}

#if STRIX_MOE_EXPERTS_IN(6)
// Count, scan and fill the per-expert (row, slot) lists of `count` rows; status must be cleared with counts.
template <template <class> class Addr>
void exact_grouped_lists(std::uint32_t count, std::uint32_t K, std::uint32_t E, Addr<const std::uint32_t> routes,
    Addr<const float> route_weights, std::uint32_t* status, std::uint32_t* counts, std::uint32_t* cursor,
    std::uint32_t* offsets, std::uint32_t* pairs, hipStream_t stream) {
    const dim3 pair_grid((count * K + kThreads - 1U) / kThreads);
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_count_kernel<Addr>, pair_grid, dim3(kThreads), 0, stream, routes, route_weights, count, K, E, counts, status);
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_scan_kernel, dim3(1), dim3(32), 0, stream, counts, E, offsets, cursor);
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_fill_kernel<Addr>, pair_grid, dim3(kThreads), 0, stream, routes, count, K, cursor, pairs, status);
    check_hip(hipGetLastError(), "exact grouped CSR");
}
#endif
// Weight kinds are the serial launcher's (weight_kind of the manifest type).
// w_hi / split: the paired gate|up launch (exact_batched_expert_projection_kernel); a single tensor passes w, outs.
template <typename In>
void exact_grouped_project(WeightKind kind, ExactAddr<const In> input, std::uint32_t K, std::uint32_t E, const void* w,
    std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets, const std::uint32_t* pairs, ExactAddr<float> out,
    std::uint32_t out_offset, const std::uint32_t* status, hipStream_t stream, const void* w_hi = nullptr,
    std::uint32_t split = 0U) {
    if (!w_hi) { w_hi = w; split = outs; }
    if (split % kExactOut || split > outs) throw std::invalid_argument("exact grouped projection: paired split");
    // Strip in LDS when it fits the plan budget (moe_core::exact_grouped_strip_lds_bytes), else the per-tile decode.
    const auto strip = static_cast<unsigned>(moe_core::exact_grouped_strip_lds_bytes(width, kExactOut));
    // Waves per block from the same plan (a wide strip bounds the blocks per WGP, so the block carries more waves).
    const auto waves = moe_core::exact_grouped_block_waves(strip);
#define STRIX_EXACT_LAUNCH(kind_name, staged, w_count, lds) \
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_batched_expert_projection_kernel<In, WeightKind::kind_name, staged, w_count>), \
        dim3(outs / kExactOut, E), dim3(32U * (w_count)), lds, stream, input, K, w, w_hi, split, width, outs, offsets, pairs, out, \
        out_offset, status)
#define STRIX_EXACT_CASE(kind_name) \
    if (strip != 0U && waves == moe_core::exact_grouped_waves_wide) { \
        STRIX_EXACT_LAUNCH(kind_name, true, moe_core::exact_grouped_waves_wide, strip); \
    } else if (strip != 0U) { \
        STRIX_EXACT_LAUNCH(kind_name, true, moe_core::exact_grouped_waves_narrow, strip); \
    } else { \
        STRIX_EXACT_LAUNCH(kind_name, false, moe_core::exact_grouped_waves_narrow, 0U); \
    }
    switch (kind) {
    case WeightKind::f32: STRIX_EXACT_CASE(f32); break;
    case WeightKind::f16: STRIX_EXACT_CASE(f16); break;
    case WeightKind::bf16: STRIX_EXACT_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_EXACT_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_EXACT_CASE(iq4_nl); break;
    case WeightKind::h32_iq4_nl: STRIX_EXACT_CASE(h32_iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_EXACT_CASE(iq4_xs); break;
    case WeightKind::q5_1: STRIX_EXACT_CASE(q5_1); break;
    case WeightKind::q4_k: STRIX_EXACT_CASE(q4_k); break;
    case WeightKind::q5_k: STRIX_EXACT_CASE(q5_k); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_EXACT_CASE(k); break;
    STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_EXACT_CASE
#undef STRIX_EXACT_LAUNCH
    check_hip(hipGetLastError(), "exact grouped projection");
}
// Parts that do not launch an input type forward its dispatch: FP32 input is part 2's, BF16 input part 3's.
#define STRIX_MOE_EXPERTS_ELSEWHERE(In) \
    template <> void exact_grouped_project<In>(WeightKind kind, ExactAddr<const In> input, std::uint32_t K, std::uint32_t E, \
        const void* w, std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets, const std::uint32_t* pairs, \
        ExactAddr<float> out, std::uint32_t out_offset, const std::uint32_t* status, hipStream_t stream, const void* w_hi, \
        std::uint32_t split) { \
        moe_experts_tu::exact_grouped_project<In>(kind, input.base, input.row, input.slot, K, E, w, width, outs, offsets, pairs, \
            out.base, out.row, out.slot, out_offset, status, stream, w_hi, split); \
    }
#if STRIX_MOE_EXPERTS_OUT(2)
STRIX_MOE_EXPERTS_ELSEWHERE(float)
#endif
#if STRIX_MOE_EXPERTS_OUT(3)
STRIX_MOE_EXPERTS_ELSEWHERE(std::uint16_t)
#endif
#undef STRIX_MOE_EXPERTS_ELSEWHERE

// Tile trait of the projection above (exact_tiled_expert_projection_kernel): the same dots, one thread per
// (pair, output) walking the fixed tree depth-first over operands stored in tile order. Bitwise to the wave form by
// construction (tests/moe_exact_grouped_order_tests.cpp tile_dot; device: moe_exact_grouped_selftest grouped == serial).
// STRIX_MOE_EXACT_TILE=0 restores the wave form.
inline constexpr strix::lever::Decl exact_grouped_tile_lever{
    .name = "moe_exact_grouped_tile", .env = "STRIX_MOE_EXACT_TILE", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "moe_exact_grouped_selftest 8192 rows: grouped == serial bytes, 105-121 vs 261-275 ms per layer; Qwen4 UD "
        "EXACT 8K prefill 21.3/22.3 -> 16.6/16.8 s, logits equal on/off"};
bool exact_grouped_tile_enabled() {
    static const bool on = strix::lever::select(exact_grouped_tile_lever, {}).on;
    return on;
}
constexpr bool exact_tile_kind(WeightKind kind) { return kind != WeightKind::h32_iq4_nl; }
// Slab plan of the tile trait (moe_core::exact_tile_slab_leaves): 64 positions per staged slab for every M
// (64 / M leaves), so the M = 2 down projection stages 4x fewer slabs (16 instead of 64 barriers per tile) and every
// quarter of the block decodes weights. Schedule only (any split of the depth-first walk is the same sequence of adds:
// tests/moe_exact_grouped_order_tests.cpp tile_dot over every slab size). STRIX_MOE_EXACT_TILE_SLAB64=0 restores the
// 8-leaf slabs; M = 8 (gate/up of a 2048 hidden) is the same kernel either way.
inline constexpr strix::lever::Decl exact_grouped_tile_slab_lever{
    .name = "moe_exact_grouped_tile_slab64", .env = "STRIX_MOE_EXACT_TILE_SLAB64", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "moe_exact_grouped_selftest grouped == serial bytes with both slab plans"};
}  // namespace
#if STRIX_MOE_EXPERTS_IN(0)
bool moe_experts_tu::exact_grouped_tile_wide_slab() {
    static const bool on = strix::lever::select(exact_grouped_tile_slab_lever, {}).on;
    return on;
}
#endif
namespace {
using moe_experts_tu::exact_grouped_tile_wide_slab;

template <typename In>
void exact_grouped_project_tile(WeightKind kind, ExactAddr<const In> input, std::uint32_t K, std::uint32_t E, const void* w,
    std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets, const std::uint32_t* pairs, ExactAddr<float> out,
    std::uint32_t out_offset, std::uint32_t out_group, const std::uint32_t* status, hipStream_t stream) {
    if (!moe_core::exact_tile_width(width) || outs % moe_core::exact_tile_outputs || !exact_tile_kind(kind))
        throw std::invalid_argument("exact grouped tile projection: geometry or weight kind");
    const bool wide = exact_grouped_tile_wide_slab();
    const auto lds = static_cast<unsigned>(moe_core::exact_tile_lds_bytes(width, wide));
    const dim3 grid(outs / moe_core::exact_tile_outputs, E), block(moe_core::exact_tile_threads);
    const auto terms = width / moe_core::exact_tile_leaves;
#define STRIX_EXACT_TILE_TERMS(kind_name, n, leaves) \
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_tiled_expert_projection_kernel<In, WeightKind::kind_name, n, leaves>), grid, \
        block, lds, stream, input, K, w, outs, offsets, pairs, out, out_offset, out_group, status)
#define STRIX_EXACT_TILE_CASE(kind_name) \
    if (terms == 8U) STRIX_EXACT_TILE_TERMS(kind_name, 8U, 8U); \
    else if (terms == 4U && wide) STRIX_EXACT_TILE_TERMS(kind_name, 4U, 16U); \
    else if (terms == 4U) STRIX_EXACT_TILE_TERMS(kind_name, 4U, 8U); \
    else if (wide) STRIX_EXACT_TILE_TERMS(kind_name, 2U, 32U); \
    else STRIX_EXACT_TILE_TERMS(kind_name, 2U, 8U)
    switch (kind) {
    case WeightKind::f32: STRIX_EXACT_TILE_CASE(f32); break;
    case WeightKind::f16: STRIX_EXACT_TILE_CASE(f16); break;
    case WeightKind::bf16: STRIX_EXACT_TILE_CASE(bf16); break;
    case WeightKind::q8_0: STRIX_EXACT_TILE_CASE(q8_0); break;
    case WeightKind::iq4_nl: STRIX_EXACT_TILE_CASE(iq4_nl); break;
    case WeightKind::iq4_xs: STRIX_EXACT_TILE_CASE(iq4_xs); break;
    case WeightKind::q5_1: STRIX_EXACT_TILE_CASE(q5_1); break;
    case WeightKind::q4_k: STRIX_EXACT_TILE_CASE(q4_k); break;
    case WeightKind::q5_k: STRIX_EXACT_TILE_CASE(q5_k); break;
#define STRIX_GGML_KIND_CASE(k, type) case WeightKind::k: STRIX_EXACT_TILE_CASE(k); break;
    STRIX_GGML_KINDS_GSQ(STRIX_GGML_KIND_CASE)
#undef STRIX_GGML_KIND_CASE
        default: break;
    }
#undef STRIX_EXACT_TILE_CASE
#undef STRIX_EXACT_TILE_TERMS
    check_hip(hipGetLastError(), "exact grouped tile projection");
}
// Parts that do not launch an input type forward its dispatch: FP32 input is part 4's, BF16 input part 5's.
#define STRIX_MOE_EXPERTS_ELSEWHERE(In) \
    template <> void exact_grouped_project_tile<In>(WeightKind kind, ExactAddr<const In> input, std::uint32_t K, std::uint32_t E, \
        const void* w, std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets, const std::uint32_t* pairs, \
        ExactAddr<float> out, std::uint32_t out_offset, std::uint32_t out_group, const std::uint32_t* status, hipStream_t stream) { \
        moe_experts_tu::exact_grouped_project_tile<In>(kind, input.base, input.row, input.slot, K, E, w, width, outs, offsets, pairs, \
            out.base, out.row, out.slot, out_offset, out_group, status, stream); \
    }
#if STRIX_MOE_EXPERTS_OUT(4)
STRIX_MOE_EXPERTS_ELSEWHERE(float)
#endif
#if STRIX_MOE_EXPERTS_OUT(5)
STRIX_MOE_EXPERTS_ELSEWHERE(std::uint16_t)
#endif
#undef STRIX_MOE_EXPERTS_ELSEWHERE

// Whole grouped chain of `count` rows (gate/up, activation, down and merge all grouped): the serial chain's values
// (known-window exact rows on the serial chain, exact_serial_rows_enqueue, and moe_exact_grouped_selftest). The status
// word is sticky across consecutive row chunks: only the first chunk clears it with the counts.
#if STRIX_MOE_EXPERTS_OUT(6)
template <typename Storage>
void enqueue_exact_grouped_moe(const HipMoeExpertsLauncherConfig& c, std::uint32_t count,
    ExactAddr<const Storage> inputs, ExactAddr<const std::uint32_t> routes, ExactAddr<const float> route_weights,
    ExactAddr<Storage> outputs, WeightKind gate_kind, const void* gate, WeightKind up_kind, const void* up, bool fused,
    WeightKind down_kind, const void* down, void* workspace, std::uint64_t workspace_bytes, hipStream_t stream,
    bool clear_status = true, int tile_mode = -1) {
    moe_experts_tu::enqueue_exact_grouped_moe<Storage>(c, count, inputs.base, inputs.row, inputs.slot, routes.base, routes.row,
        routes.slot, route_weights.base, route_weights.row, route_weights.slot, outputs.base, outputs.row, outputs.slot,
        gate_kind, gate, up_kind, up, fused, down_kind, down, workspace, workspace_bytes, stream, clear_status, tile_mode);
}
#else
template <typename Storage>
void enqueue_exact_grouped_moe(const HipMoeExpertsLauncherConfig& c, std::uint32_t count,
    ExactAddr<const Storage> inputs, ExactAddr<const std::uint32_t> routes, ExactAddr<const float> route_weights,
    ExactAddr<Storage> outputs, WeightKind gate_kind, const void* gate, WeightKind up_kind, const void* up, bool fused,
    WeightKind down_kind, const void* down, void* workspace, std::uint64_t workspace_bytes, hipStream_t stream,
    bool clear_status = true, int tile_mode = -1) {
    static_assert(sizeof(Storage) <= sizeof(float), "the tiled input copy lives in the down dots' region");
    const std::uint32_t H = c.hidden_size, I = c.intermediate_size, E = c.expert_count, K = c.top_k;
    if (H % kExactOut || I % kExactOut || (2U * I) % kExactOut || count == 0U ||
        static_cast<std::uint64_t>(count) * K > moe_core::exact_grouped_max_pairs || workspace_bytes < exact_grouped_workspace_bytes(count, c))
        throw std::invalid_argument("exact grouped routed experts: geometry or workspace");
    const std::uint32_t P = count * K;
    auto* status = static_cast<std::uint32_t*>(workspace);
    auto* counts = status + 4;           // E
    auto* cursor = counts + E;           // E
    auto* offsets = cursor + E;          // E + 1
    auto* pairs = offsets + E + 1U;      // P
    auto* slots = reinterpret_cast<float*>(pairs + P);   // P x [gate | up]
    auto* dots = slots + static_cast<std::uint64_t>(P) * 2U * I;  // P x H
    check_hip(clear_status ? hipMemsetAsync(status, 0, (4U + E) * sizeof(std::uint32_t), stream) :
        hipMemsetAsync(counts, 0, E * sizeof(std::uint32_t), stream), "exact grouped clear");
    exact_grouped_lists(count, K, E, routes, route_weights, status, counts, cursor, offsets, pairs, stream);
    const ExactAddr<float> slot_addr{slots, 2ULL * I * K, 2ULL * I};
    const bool tile = (tile_mode < 0 ? exact_grouped_tile_enabled() : tile_mode != 0) && moe_core::exact_tile_chain(H, I) &&
        (tile_mode > 0 || moe_core::exact_tile_step(P, E)) && inputs.slot == 0U && exact_tile_kind(gate_kind) && exact_tile_kind(up_kind) && exact_tile_kind(down_kind);
    if (tile) {
        // Tile trait: the routed rows copied into tile order in the dots region (count x H <= P x H floats; dead until
        // the down projection writes it), gate/up slots stored in the intermediate's tile order (the activation is
        // elementwise), down reads them as they are and stores dots in natural order for the unchanged merge.
        auto* tiled = reinterpret_cast<Storage*>(dots);
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_tile_permute_rows_kernel<Storage>), dim3((H + kThreads - 1U) / kThreads, count),
            dim3(kThreads), 0, stream, inputs, tiled, H, status);
        check_hip(hipGetLastError(), "exact grouped tile rows");
        const ExactAddr<const Storage> rows{tiled, H, 0U};
        if (fused) exact_grouped_project_tile<Storage>(gate_kind, rows, K, E, gate, H, 2U * I, offsets, pairs, slot_addr, 0U, I, status, stream);
        else {
            exact_grouped_project_tile<Storage>(gate_kind, rows, K, E, gate, H, I, offsets, pairs, slot_addr, 0U, I, status, stream);
            exact_grouped_project_tile<Storage>(up_kind, rows, K, E, up, H, I, offsets, pairs, slot_addr, I, I, status, stream);
        }
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_activation_kernel<ExactAddr>, dim3((I + kThreads - 1U) / kThreads, P), dim3(kThreads), 0, stream,
            slot_addr, K, I, status);
        check_hip(hipGetLastError(), "exact grouped activation");
        exact_grouped_project_tile<float>(down_kind, {slots, slot_addr.row, slot_addr.slot}, K, E, down, I, H, offsets, pairs,
            {dots, static_cast<std::uint64_t>(K) * H, H}, 0U, 0U, status, stream);
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_grouped_merge_kernel<Storage>), dim3((H + kThreads - 1U) / kThreads, count), dim3(kThreads), 0, stream,
            ExactAddr<const float>{dots, static_cast<std::uint64_t>(K) * H, H}, route_weights, outputs, K, H, status);
        check_hip(hipGetLastError(), "exact grouped merge");
        return;
    }
    if (fused) exact_grouped_project<Storage>(gate_kind, inputs, K, E, gate, H, 2U * I, offsets, pairs, slot_addr, 0U, status, stream);
    else if (gate_kind == up_kind)   // one paired launch: gate strips write slot [0, I), up strips [I, 2I)
        exact_grouped_project<Storage>(gate_kind, inputs, K, E, gate, H, 2U * I, offsets, pairs, slot_addr, 0U, status, stream,
            up, I);
    else {
        exact_grouped_project<Storage>(gate_kind, inputs, K, E, gate, H, I, offsets, pairs, slot_addr, 0U, status, stream);
        exact_grouped_project<Storage>(up_kind, inputs, K, E, up, H, I, offsets, pairs, slot_addr, I, status, stream);
    }
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_activation_kernel<ExactAddr>, dim3((I + kThreads - 1U) / kThreads, P), dim3(kThreads), 0, stream,
        slot_addr, K, I, status);
    check_hip(hipGetLastError(), "exact grouped activation");
    exact_grouped_project<float>(down_kind, {slots, slot_addr.row, slot_addr.slot}, K, E, down, I, H, offsets, pairs,
        {dots, static_cast<std::uint64_t>(K) * H, H}, 0U, status, stream);
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_grouped_merge_kernel<Storage>), dim3((H + kThreads - 1U) / kThreads, count), dim3(kThreads), 0, stream,
        ExactAddr<const float>{dots, static_cast<std::uint64_t>(K) * H, H}, route_weights, outputs, K, H, status);
    check_hip(hipGetLastError(), "exact grouped merge");
}
#endif


#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
#if STRIX_MOE_EXPERTS_IN(0)
// Integer classification avoids finite-math assumptions and never mutates the
// graph aggregate except by OR. Each CTA snapshots the sticky status atomically
// before its barrier; bad producers cannot expose indeterminate scratch values.
__global__ void q4k_a8_validate_finite_kernel(const float* values, std::uint32_t count,
    std::uint32_t* status, std::uint32_t* aggregate, bool bf16_commit) {
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ std::uint32_t initial_status;
    if (threadIdx.x == 0U) initial_status = atomicOr(status,0U);
    __syncthreads();
    if (initial_status != 0U) {
        if (index == 0U && aggregate != nullptr) atomicOr(aggregate, 16U);
        return;
    }
    if (index < count && (__float_as_uint(values[index]) & 0x7fffffffU) >=
        (bf16_commit ? 0x7f7f8000U : 0x7f800000U)) {
        atomicOr(status, 8U);
        if (aggregate != nullptr) atomicOr(aggregate, 16U);
    }
}

// One complete wave owns an output. Eight register leaves represent the
// ORIGINAL256 threads, not a32-leaf reduction. All shuffle participants stay
// active; only complete output waves can return at the output-tail guard.
__global__ void q51_grouped_virtual256_down_probe_kernel(const float* intermediates,
    const std::uint32_t* routes,const float* route_weights,const void* weights,
    std::uint32_t intermediate_size,std::uint32_t hidden_size,std::uint32_t experts,
    std::uint32_t top_k,float* accumulation,const std::uint32_t* status) {
    if(*status!=0U) return; // No writer changes local status during this kernel.
    const auto lane=static_cast<std::uint32_t>(threadIdx.x)%32U;
    const auto wave=static_cast<std::uint32_t>(threadIdx.x)/32U;
    const auto out=static_cast<std::uint32_t>(blockIdx.x)*8U+wave;
    if(out>=hidden_size) return;
    float current=0.0F;
    for(std::uint32_t slot=0;slot<top_k;++slot) {
        const auto expert=routes[slot];
        if(expert>=experts) return; // Same-stream validator already sets bit1.
        const auto row=static_cast<std::uint64_t>(expert)*hidden_size+out;
        const auto input_base=static_cast<std::uint64_t>(slot)*2U*intermediate_size;
        float partial[8]={};
        for(std::uint32_t chunk=0;chunk<intermediate_size;chunk+=256U) {
#pragma unroll
            for(unsigned j=0;j<8;++j) {
                const auto feature=chunk+8U*lane+j;
                if(feature<intermediate_size)
                    partial[j]+=intermediates[input_base+feature]*
                        load_weight<WeightKind::q5_1>(weights,intermediate_size,row,feature);
            }
        }
        virtual256_tree(partial,lane);
        if(lane==0U) current=current+partial[0]*route_weights[slot];
    }
    if(lane==0U) accumulation[out]=current;
}

constexpr unsigned kSlotRows = kThreads / 32U;
constexpr unsigned kSlotWidth = 512U;
constexpr unsigned kSlotBytes = kSlotRows * (kSlotWidth / 32U) * sizeof(Q51Block);

bool slot_line_shape(const void* weights, unsigned width, unsigned rows) {
    return width == kSlotWidth && rows % kSlotRows == 0U &&
        reinterpret_cast<std::uintptr_t>(weights) % 4U == 0U &&
        hip::arch::target_from_name(hip::arch::detail::current_device_caps().arch) == hip::arch::Target::Gfx1151;
}

// Each complete wave owns exactly the incumbent's eight virtual leaves for
// one (slot, output). Store the unweighted dot without arithmetic conversion.
// Ahead > 0 (STRIX_MOE_WAVE_AHEAD, launch admits intermediate_size % 256 == 0): the shared loads-ahead trait of the
// wave rows (hip_moe_wave_rows.inc wave_raw_load / wave_raw_apply). The wave issues the packed qs / qh words, d / m and
// activations of Ahead whole chunks, then applies them chunk by chunk: the same leaf -> feature map, the same
// `a * (d * code + m)` per leaf in ascending chunk order and the same tree, so the same bits. Ahead = 0 keeps the
// per-feature load_weight<q5_1> loop (one load group and one wait per leaf).
template <unsigned Ahead, bool StreamLines = false>
__global__ void q51_slot_parallel_dot_kernel(const float* intermediates,
    const std::uint32_t* routes,const void* weights,
    std::uint32_t intermediate_size,std::uint32_t hidden_size,std::uint32_t experts,
    float* rawdots,const std::uint32_t* status) {
    if(*status!=0U) return;
    const auto lane=static_cast<std::uint32_t>(threadIdx.x)%32U;
    const auto wave=static_cast<std::uint32_t>(threadIdx.x)/32U;
    const auto out=static_cast<std::uint32_t>(blockIdx.x)*8U+wave;
    if(out>=hidden_size) return;
    const auto slot=static_cast<std::uint32_t>(blockIdx.y);
    const auto expert=routes[slot];
    if(expert>=experts) return;
    auto row=static_cast<std::uint64_t>(expert)*hidden_size+out;
    // Admission requires full blocks, so every early exit above is block-uniform.
    if constexpr (StreamLines) {
        __shared__ std::uint32_t tile[kSlotBytes / 4U];
        const auto* src = static_cast<const std::uint32_t*>(weights) + (row - wave) * (kSlotBytes / kSlotRows / 4U);
        ::strix::core::stage_wave32_weight_tile<kSlotBytes / 4U>(src, tile);
        __syncthreads();
        weights = tile;
        row = wave;
    }
    const auto input_base=static_cast<std::uint64_t>(slot)*2U*intermediate_size;
    float partial[8]={};
    if constexpr (Ahead > 0U) {
        const auto chunks=intermediate_size/256U;
        for(std::uint32_t base=0;base<chunks;base+=Ahead) {
            WaveRawChunk<WeightKind::q5_1,float> raw[Ahead];
#pragma unroll
            for(unsigned i=0;i<Ahead;++i)
                wave_raw_load<WeightKind::q5_1>(intermediates+input_base,weights,intermediate_size,row,
                    256U*min(base+i,chunks-1U),lane,raw[i]);
            __builtin_amdgcn_sched_barrier(0);  // every load of the group before the first FMA
#pragma unroll
            for(unsigned i=0;i<Ahead;++i) {
                if(base+i>=chunks) break;
                wave_raw_apply<WeightKind::q5_1>(raw[i],lane,partial);
            }
        }
    } else {
    for(std::uint32_t chunk=0;chunk<intermediate_size;chunk+=256U) {
#pragma unroll
        for(unsigned j=0;j<8;++j) {
            const auto feature=chunk+8U*lane+j;
            if(feature<intermediate_size)
                partial[j]+=intermediates[input_base+feature]*
                    load_weight<WeightKind::q5_1>(weights,intermediate_size,row,feature);
        }
    }
    }
    virtual256_tree(partial,lane);
    if(lane==0U) rawdots[static_cast<std::uint64_t>(slot)*hidden_size+out]=partial[0];
}

// Q5_1 slot-parallel raw dots: Ahead 2 issues one 512-feature row (the Qwen4 down width) in one group; wider rows run
// several groups. Admitted only for whole 256-feature chunks, the loads-ahead trait's precondition.
constexpr unsigned kQ51SlotAhead = 2U;
void launch_q51_slot_parallel_dot(const float* intermediates,const std::uint32_t* routes,const void* weights,
    std::uint32_t intermediate_size,std::uint32_t hidden_size,std::uint32_t experts,std::uint32_t top_k,
    float* rawdots,const std::uint32_t* status,hipStream_t stream) {
    const dim3 grid((hidden_size+7U)/8U,top_k);
    static const bool nt = envcfg::flag("STRIX_HIP_MOE_NT", false, EnvFlagMatch::exact);
    if (nt && !qpf2k::baseline && ::strix::core::mall_stream_weights_enabled() &&
        slot_line_shape(weights, intermediate_size, hidden_size)) {
        if (wave_rows_ahead_enabled())
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(q51_slot_parallel_dot_kernel<kQ51SlotAhead, true>),
                grid,dim3(kThreads),0,stream,intermediates,routes,weights,intermediate_size,hidden_size,experts,rawdots,status);
        else
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(q51_slot_parallel_dot_kernel<0U, true>),
                grid,dim3(kThreads),0,stream,intermediates,routes,weights,intermediate_size,hidden_size,experts,rawdots,status);
        return;
    }
    if(wave_rows_ahead_enabled() && intermediate_size%256U==0U)
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(q51_slot_parallel_dot_kernel<kQ51SlotAhead>),grid,dim3(kThreads),0,stream,
            intermediates,routes,weights,intermediate_size,hidden_size,experts,rawdots,status);
    else
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(q51_slot_parallel_dot_kernel<0U>),grid,dim3(kThreads),0,stream,
            intermediates,routes,weights,intermediate_size,hidden_size,experts,rawdots,status);
}

__global__ void q51_slot_parallel_merge_kernel(const float* rawdots,
    const std::uint32_t* routes,const float* route_weights,
    std::uint32_t hidden_size,std::uint32_t experts,std::uint32_t top_k,
    float* accumulation,const std::uint32_t* status) {
    if(*status!=0U) return;
    const auto out=static_cast<std::uint32_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(out>=hidden_size) return;
    float current=0.0F;
    for(std::uint32_t slot=0;slot<top_k;++slot) {
        if(routes[slot]>=experts) return;
        const float weight=route_weights[slot];
        const float dot=rawdots[static_cast<std::uint64_t>(slot)*hidden_size+out];
        // Actual incumbent merge roles: weight src0, dot src1, accumulator src2.
        // The read/write operand also preserves the positive-zero initial seed.
        asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(current) : "s"(weight), "v"(dot));
    }
    accumulation[out]=current;
}

// One serial row with A8 down (STRIX_MOE_R1_GLUE_FUSE): q51_slot_parallel_merge_kernel, q4k_a8_validate_finite_kernel,
// commit_experts_kernel and publish_deferred_moe_first_error in one CTA. Per output the same ordered v_fmac merge (the
// accumulation word written only where the merge kernel writes it), the same finite threshold over the accumulation,
// status |= 8 when any output fails it (only from a clean status), the commit only from a clean final status, and the
// first-error record merged from the final status. Eager only (no graph aggregate).
template <typename Storage>
__global__ __launch_bounds__(1024) void q4k_a8_serial_tail_kernel(const float* rawdots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, float* accumulation,
    Storage* output, std::uint32_t* status, bool bf16_commit, DeferredMoeFirstError* record, std::uint32_t domain) {
    __shared__ std::uint32_t initial, nonfinite;
    if (threadIdx.x == 0U) { initial = *status; nonfinite = 0U; }
    __syncthreads();
    if (initial == 0U) {
        for (auto out = static_cast<std::uint32_t>(threadIdx.x); out < hidden_size; out += blockDim.x) {
            float current = 0.0F;
            bool written = true;
            for (std::uint32_t slot = 0; slot < top_k; ++slot) {
                if (routes[slot] >= experts) { written = false; break; }
                const float weight = route_weights[slot];
                const float dot = rawdots[static_cast<std::uint64_t>(slot) * hidden_size + out];
                asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(current) : "s"(weight), "v"(dot));
            }
            if (written) accumulation[out] = current;
            const float value = written ? current : accumulation[out];
            if ((__float_as_uint(value) & 0x7fffffffU) >= (bf16_commit ? 0x7f7f8000U : 0x7f800000U)) atomicOr(&nonfinite, 1U);
        }
    }
    __syncthreads();
    const auto final_status = initial | (nonfinite ? 8U : 0U);
    if (final_status == 0U)
        for (auto out = static_cast<std::uint32_t>(threadIdx.x); out < hidden_size; out += blockDim.x)
            store_activation(&output[out], accumulation[out]);
    if (threadIdx.x == 0U) {
        if (nonfinite) atomicOr(status, 8U);
        merge_deferred_moe_first_error(*record, final_status, static_cast<DeferredMoeDomain>(domain));
    }
}
#endif
}  // namespace
#if STRIX_MOE_EXPERTS_IN(0)
// STRIX_MOE_R1_GLUE_FUSE (default on): the serial Q4K A8 experts step with A8 down runs its glue in two launches
// (moe_q4k_a8::enqueue_serial_prologue_probe and q4k_a8_serial_tail_kernel) instead of nine (accumulation/status clear,
// validate_routes_kernel, the probe's route check and quantizer, merge, finite scan, commit and the deferred status
// publication). Eager deferred-status execution only. Off with STRIX_MOE_R1_GLUE_FUSE=0, under the baseline and
// STRIX_QPF2K_DEFAULTS=0.
bool moe_experts_tu::moe_r1_glue_fuse_enabled() {
    static const bool on = qpf2k::long_context_item_enabled("STRIX_MOE_R1_GLUE_FUSE", false);
    return on && !qpf2k::baseline;
}
// STRIX_MOE_R1_TAIL_FOLD (default on, needs the glue fuse): the separate one-CTA tail above goes away; the A8 down
// launch merges its own slot partials (strix/moe_slot_merge.hpp, bitwise the same tail). 48 fewer launches per
// Qwen MoE token. Off with STRIX_MOE_R1_TAIL_FOLD=0 (the two-launch glue), the baseline or STRIX_QPF2K_DEFAULTS=0.
bool moe_experts_tu::moe_r1_tail_fold_enabled() {
    static const bool on = qpf2k::long_context_item_enabled("STRIX_MOE_R1_TAIL_FOLD", false);
    return on && !qpf2k::baseline;
}
#endif
namespace {
using moe_experts_tu::moe_r1_glue_fuse_enabled;
using moe_experts_tu::moe_r1_tail_fold_enabled;
#if STRIX_MOE_EXPERTS_IN(0)
void enqueue_serial_tail_for_test(bool fused, const float* rawdots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k,
    float* accumulation, std::uint16_t* output, std::uint32_t* status, void* record, hipStream_t stream) {
    auto* first_error = reinterpret_cast<DeferredMoeFirstError*>(record);
    if (fused) {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(q4k_a8_serial_tail_kernel<std::uint16_t>), dim3(1), dim3(1024), 0, stream, rawdots, routes,
            route_weights, hidden_size, experts, top_k, accumulation, output, status, true, first_error,
            static_cast<std::uint32_t>(DeferredMoeDomain::q4k_a8));
    } else {
        STRIX_HIP_LAUNCH_GGL(Wave32, q51_slot_parallel_merge_kernel, dim3((hidden_size + kThreads - 1U) / kThreads), dim3(kThreads), 0, stream,
            rawdots, routes, route_weights, hidden_size, experts, top_k, accumulation, status);
        STRIX_HIP_LAUNCH_GGL(Wave32, q4k_a8_validate_finite_kernel, dim3((hidden_size + kThreads - 1U) / kThreads), dim3(kThreads), 0, stream,
            accumulation, hidden_size, status, nullptr, true);
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(commit_experts_kernel<std::uint16_t>), dim3((hidden_size + kThreads - 1U) / kThreads),
            dim3(kThreads), 0, stream, accumulation, output, hidden_size, status, nullptr);
        STRIX_HIP_LAUNCH_GGL(Wave32, publish_deferred_moe_first_error, dim3(1), dim3(1), 0, stream, status,
            reinterpret_cast<std::uint32_t*>(record), static_cast<std::uint32_t>(DeferredMoeDomain::q4k_a8));
    }
    check_hip(hipGetLastError(), "Q4K A8 serial tail test enqueue");
}
#endif
void require_q51_slot_eager_stream(hipStream_t stream) {
    if (hip_graph_status()!=nullptr)
        throw std::invalid_argument("slot-parallel Q5_1 down admits eager execution only");
    hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(stream,&capture),"query slot-parallel Q5_1 capture status");
    if (capture!=hipStreamCaptureStatusNone)
        throw std::invalid_argument("slot-parallel Q5_1 down admits eager execution only");
}

struct Q4kA8Range { std::uintptr_t address; std::uint64_t bytes; };
void validate_q4k_a8_ranges(Q4kA8Range temporary, Q4kA8Range output,
    const std::array<Q4kA8Range, 6>& readonly) {
    const auto end = [](Q4kA8Range r) {
        if (r.address == 0 || r.bytes == 0 || r.bytes > std::numeric_limits<std::uintptr_t>::max() - r.address)
            throw std::invalid_argument("Q4K A8 invalid runtime address range");
        return r.address + static_cast<std::uintptr_t>(r.bytes);
    };
    const auto disjoint = [&](Q4kA8Range a, Q4kA8Range c) {
        if (a.address < end(c) && c.address < end(a))
            throw std::invalid_argument("Q4K A8 runtime writable range aliases another owner");
    };
    (void)end(temporary); (void)end(output);
    if (temporary.address % 256 != 0)
        throw std::invalid_argument("Q4K A8 runtime temporary requires absolute 256-byte alignment");
    disjoint(temporary,output);
    for (const auto r : readonly) { disjoint(temporary,r); disjoint(output,r); }
}

struct PreparedQ4kA8 {
    moe_q4k_a8::RuntimeWorkspace layout;
    moe_q4k_a8::Request request;
    moe_q4k_a8::Bindings bindings;
    bool grouped_q51, slot_parallel_q51, glue_fuse, tail_fold;
    std::optional<moe_q4k_a8::DownRequest> a8_down_request;
    moe_q4k_a8::DownBindings a8_down_bindings;
};

PreparedQ4kA8 prepare_q4k_a8(const HipMoeExpertsLauncherConfig& config,
    const ExecutionBufferAddress& hidden, const ExecutionBufferAddress& route_indices,
    const ExecutionBufferAddress& route_weights, const ExecutionBufferAddress& output,
    const ExecutionBufferAddress& temporary, const RoutedTensors& tensors,
    const std::uint32_t* producer_status) {
    if (!config.q4k_a8_quiescence)
        throw std::invalid_argument("Q4K A8 runtime requires setup completion guard");
    const auto layout = moe_q4k_a8::build_runtime_workspace(config.hidden_size,
        config.intermediate_size, config.expert_count, config.top_k, config.q51_slot_parallel_down,
        config.a8_down_q51 || config.a8_down_q80);
    if (temporary.bytes < layout.total_bytes)
        throw std::invalid_argument("Q4K A8 runtime temporary is undersized");
    const auto gate_type = tensors.gate.manifest->ggml_type;
    if (gate_type == 13U && !config.q5k_a8g32_gate_up)
        throw std::invalid_argument("Q5_K A8 gate/up requires its explicit candidate");
    const auto gate_bytes = required_weight_bytes(weight_kind(gate_type), config.hidden_size,
        config.intermediate_size, config.expert_count);
    // Validate entire runtime owners, not just the exact probe slices. Read-only
    // owners can alias each other; scratch and semantic output cannot alias any.
    validate_q4k_a8_ranges({temporary.address, temporary.bytes},
        {output.address, output.bytes}, {{{hidden.address,hidden.bytes},
        {route_indices.address,route_indices.bytes}, {route_weights.address,route_weights.bytes},
        {tensors.gate.runtime->address,tensors.gate.runtime->bytes}, {tensors.up.runtime->address,tensors.up.runtime->bytes},
        {tensors.down.runtime->address,tensors.down.runtime->bytes}}});
    moe_q4k_a8::Request request;
    request.enabled = true;
    request.approved_numerical_identity = moe_q4k_a8::numerical_identity_for_gate_type(gate_type);
    request.input = config.activation == HipActivationStorage::bf16 ?
        moe_q4k_a8::InputKind::bf16 : moe_q4k_a8::InputKind::fp32;
    request.shape = {config.hidden_size, config.intermediate_size, config.expert_count, config.top_k, 1};
    request.gate_type = tensors.gate.manifest->ggml_type;
    request.up_type = tensors.up.manifest->ggml_type;
    request.fused_gate_up = tensors.fused_gate_up;
    const auto slice = [&](std::uint64_t offset, std::uint64_t bytes) {
        return moe_q4k_a8::DeviceBytes{temporary.address + static_cast<std::uintptr_t>(offset), bytes};
    };
    const auto down_type = tensors.down.manifest->ggml_type;
    const bool integer_down = weight::hip::gsq_integer_down(down_type, config.a8_down_q51, config.a8_down_q80,
        moe_q4k_a8::q20_a8_enabled());
    const bool grouped_q51=config.grouped_exact_q51_down && down_type==7U && !integer_down;
    const bool slot_parallel_q51=grouped_q51 && config.q51_slot_parallel_down;
    // The q4_prof prologue already folds validation into the quantizer and owns
    // adjacent ticket storage. Preserve that plan when it is admitted. The float
    // slot-parallel Q5_1 down writes the same slot-major raw dots as the A8 down, so
    // the same prologue and serial tail serve it (the tail is its merge kernel's
    // ordered v_fmac, finite scan, commit and record: same bits, same status).
    moe_slot_merge::SerialGlueInputs glue_inputs;
    glue_inputs.integer_down = integer_down;
    glue_inputs.float_slot_rawdots = slot_parallel_q51;
    glue_inputs.deferred_status = config.deferred_moe_status;
    glue_inputs.graph_capture = hip_graph_status() != nullptr;
    glue_inputs.status_follows_accumulation = layout.status_offset == layout.accumulation_offset + layout.accumulation_bytes;
    glue_inputs.accumulation_words = layout.accumulation_bytes % 4U == 0U;
    glue_inputs.glue_enabled = moe_r1_glue_fuse_enabled();
    // The slot-merge tickets directly follow the status word, so the same prologue clear zeroes them.
    glue_inputs.tickets_follow_status = layout.ticket_offset == layout.status_offset + 4U;
    glue_inputs.ticket_bytes_match = layout.ticket_bytes == 4ULL * moe_slot_merge::ticket_words(config.hidden_size);
    glue_inputs.top_k = config.top_k;
    glue_inputs.fold_enabled = moe_r1_tail_fold_enabled();
    const auto glue_plan = moe_slot_merge::serial_glue_plan(glue_inputs);
    const bool glue_fuse = glue_plan.glue_fuse;
    const auto status = producer_status && !glue_fuse
        ? moe_q4k_a8::DeviceBytes{reinterpret_cast<std::uintptr_t>(producer_status), sizeof(std::uint32_t)}
        : slice(layout.status_offset, sizeof(std::uint32_t));
    const moe_q4k_a8::Bindings bindings{
        {hidden.address, static_cast<std::uint64_t>(config.hidden_size) * static_cast<std::uint32_t>(config.activation)},
        {tensors.gate.runtime->address,gate_bytes}, {tensors.up.runtime->address,gate_bytes},
        {route_indices.address, static_cast<std::uint64_t>(config.top_k) * sizeof(std::uint32_t)},
        slice(layout.codes_offset,layout.codes_bytes), slice(layout.deltas_offset,layout.deltas_bytes),
        slice(layout.sums_offset,layout.sums_bytes), status,
        slice(layout.gate_up_offset,layout.gate_up_bytes)};
    // All admission is complete before even the initial clear is submitted.
    moe_q4k_a8::validate(request,bindings);
    if (const auto gsq_plan = weight::hip::gsq_gate_needs_integer_down(gate_type, integer_down); !gsq_plan)
        throw std::invalid_argument(gsq_plan.reason);
    if(grouped_q51) {
        const q51_grouped_down::Request q51_request{true,q51_grouped_down::numerical_identity,
            {config.hidden_size,config.intermediate_size,config.expert_count,config.top_k}};
        const auto n=q51_grouped_down::required_bytes(q51_request.shape);
        q51_grouped_down::validate(q51_request,{
            {bindings.output.address,n.intermediates},{tensors.down.runtime->address,n.weights},
            {route_indices.address,n.routes},{route_weights.address,n.route_weights},
            {bindings.status.address,n.status},{temporary.address+layout.accumulation_offset,n.accumulation}});
        if (slot_parallel_q51) {
            const q51_slot_parallel::Request parallel_request{true,q51_slot_parallel::numerical_identity,q51_request.shape};
            q51_slot_parallel::validate(parallel_request,{
                {bindings.output.address,n.intermediates},{tensors.down.runtime->address,n.weights},
                {route_indices.address,n.routes},{route_weights.address,n.route_weights},
                {bindings.status.address,n.status},{temporary.address+layout.accumulation_offset,n.accumulation},
                {temporary.address+layout.rawdots_offset,layout.rawdots_bytes}});
        }
    }
    PreparedQ4kA8 result{layout, request, bindings, grouped_q51, slot_parallel_q51, glue_fuse, glue_plan.tail_fold,
        std::nullopt, {}};
    if (integer_down) {
        const moe_q4k_a8::DownRequest down_request{true,moe_q4k_a8::down_numerical_identity(down_type),
            {config.hidden_size,config.intermediate_size,config.expert_count,config.top_k},down_type};
        const moe_q4k_a8::DownBindings down_bindings{
            bindings.output, {tensors.down.runtime->address,
                required_weight_bytes(weight_kind(down_type),config.intermediate_size,config.hidden_size,config.expert_count)},
            bindings.routes, slice(layout.down_codes_offset,layout.down_codes_bytes),
            slice(layout.down_deltas_offset,layout.down_deltas_bytes),
            slice(layout.down_sums_offset,layout.down_sums_bytes),
            slice(layout.rawdots_offset,layout.rawdots_bytes), bindings.status, {}};
        // Full producer/consumer admission precedes even the local status clear.
        moe_q4k_a8::validate_down(down_request,down_bindings);
        result.a8_down_request = down_request;
        result.a8_down_bindings = down_bindings;
    }
    return result;
}

#if STRIX_MOE_EXPERTS_IN(0)
template <typename Storage>
void launch_q4k_a8_typed(const HipMoeExpertsLauncherConfig& config,
    const ExecutionBufferAddress& route_indices,
    const ExecutionBufferAddress& route_weights, const ExecutionBufferAddress& output,
    const ExecutionBufferAddress& temporary, const RoutedTensors& tensors,
    const PreparedQ4kA8& prepared) {
    const auto& layout = prepared.layout;
    const auto& request = prepared.request;
    const auto& bindings = prepared.bindings;
    const bool grouped_q51 = prepared.grouped_q51;
    const bool slot_parallel_q51 = prepared.slot_parallel_q51;
    auto* workspace = reinterpret_cast<float*>(bindings.output.address);
    auto* accumulation = reinterpret_cast<float*>(temporary.address + layout.accumulation_offset);
    auto* status = reinterpret_cast<std::uint32_t*>(bindings.status.address);
    const auto* routes = reinterpret_cast<const std::uint32_t*>(route_indices.address);
    const auto* weights = reinterpret_cast<const float*>(route_weights.address);
    auto* aggregate = hip_graph_status();
    check_hip(hipPeekAtLastError(), "Q4K A8 runtime pre-enqueue stale error");
    // The accumulation's status word directly follows it (moe_q4k_a8_runtime.cpp layout), so the fused prologue's
    // accumulation clear plus its status write cover the bytes of the clear below.
    const bool producer_status = bindings.status.address != temporary.address + layout.status_offset;
    const bool glue_fuse = prepared.glue_fuse;
    const bool tail_fold = prepared.tail_fold;  // moe_slot_merge::serial_glue_plan (A8 down producer only)
    if (glue_fuse) {
        moe_q4k_a8::enqueue_serial_prologue_probe(request,bindings,accumulation,
            static_cast<unsigned>((layout.accumulation_bytes + (tail_fold ? 4U + layout.ticket_bytes : 0U)) / 4U),
            weights,hip_execution_stream());
    } else {
        check_hip(hipMemsetAsync(accumulation,0,
            static_cast<std::size_t>(layout.accumulation_bytes + (producer_status ? 0U : sizeof(std::uint32_t))),
            hip_execution_stream()), "clear Q4K A8 runtime accumulation/status");
        if (!producer_status) {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(validate_routes_kernel<false>),dim3(1),dim3(kThreads),0,hip_execution_stream(),
                routes,weights,config.top_k,config.expert_count,status,aggregate,nullptr);
            check_hip(hipGetLastError(),"Q4K A8 route/weight validation");
        }
        moe_q4k_a8::enqueue_probe(request,bindings,hip_execution_stream());
    }
    static const bool read_ahead = envcfg::flag("STRIX_HIP_MOE_STEP_READER", false, EnvFlagMatch::exact);
    if (read_ahead && !qpf2k::baseline && slot_parallel_q51 && !prepared.a8_down_request) {
        const auto* down = reinterpret_cast<const void*>(tensors.down.runtime->address);
        if (slot_line_shape(down, config.intermediate_size, config.hidden_size)) {
            const int cache = hip::arch::detail::current_device_caps().l2_bytes;
            if (cache > 0)
                hip::core::enqueue_step_reader<kSlotBytes, 128U>(routes, down, config.hidden_size / kSlotRows,
                    config.top_k, config.expert_count, status, static_cast<unsigned>(cache), hip_execution_stream());
        }
    }
    const auto scan = [&](const float* values,std::uint32_t count,bool bf16_commit=false) {
        STRIX_HIP_LAUNCH_GGL(Wave32, q4k_a8_validate_finite_kernel,
            dim3((count+kThreads-1U)/kThreads),dim3(kThreads),0,hip_execution_stream(),
            values,count,status,aggregate,bf16_commit);
        check_hip(hipGetLastError(),"Q4K A8 finite pipeline validation");
    };
    if (prepared.a8_down_request) {
        moe_q4k_a8::enqueue_down_activation_quantize(*prepared.a8_down_request,
            prepared.a8_down_bindings,hip_execution_stream());
    } else {
    scan(workspace,2U*config.intermediate_size*config.top_k);
    // Slot buffers are independent. Finish all original SiLU kernels before
    // checking their FP32 values, then preserve ascending down accumulation.
    if (config.batched_slot_activation) {
        STRIX_HIP_LAUNCH_GGL(Wave32, batched_routed_activation_kernel,
            dim3((config.intermediate_size+kThreads-1U)/kThreads,config.top_k),dim3(kThreads),0,
            hip_execution_stream(),workspace,config.intermediate_size,status);
        check_hip(hipGetLastError(),"Q4K A8 batched slot SiLU enqueue");
        if (config.q4k_a8_stats) {
            config.q4k_a8_stats->batched_activation_launches.fetch_add(1,std::memory_order_relaxed);
            config.q4k_a8_stats->batched_activation_slots.fetch_add(config.top_k,std::memory_order_relaxed);
        }
    } else {
        for (std::uint32_t slot=0;slot<config.top_k;++slot) {
            auto* slot_workspace=workspace+2ULL*slot*config.intermediate_size;
            STRIX_HIP_LAUNCH_GGL(Wave32, routed_activation_kernel,
                dim3((config.intermediate_size+kThreads-1U)/kThreads),dim3(kThreads),0,
                hip_execution_stream(),slot_workspace,config.intermediate_size,status,nullptr);
            check_hip(hipGetLastError(),"Q4K A8 original SiLU enqueue");
        }
    }
    scan(workspace,2U*config.intermediate_size*config.top_k);
    }
    if (tail_fold) {
        // The ordered slot merge, finite test, commit and record run inside the down launch (bitwise the tail below).
        moe_q4k_a8::SlotMergeTail tail;
        tail.tickets = reinterpret_cast<std::uint32_t*>(temporary.address + layout.ticket_offset);
        tail.route_weights = weights;
        tail.accumulation = accumulation;
        tail.output = reinterpret_cast<void*>(output.address);
        tail.output_bf16 = std::is_same_v<Storage, std::uint16_t>;
        tail.bf16_commit = config.activation == HipActivationStorage::bf16;
        tail.record = hip_deferred_moe_status();
        tail.domain = static_cast<std::uint32_t>(DeferredMoeDomain::q4k_a8);
        moe_q4k_a8::enqueue_down_rawdots(*prepared.a8_down_request,prepared.a8_down_bindings,tail,hip_execution_stream());
        if (config.q4k_a8_stats) {
            auto& counter = prepared.a8_down_request->weight_type == 7U ?
                config.q4k_a8_stats->a8_down_q51_submissions : config.q4k_a8_stats->a8_down_q80_submissions;
            counter.fetch_add(1,std::memory_order_relaxed);
        }
    } else if (glue_fuse) {
        const float* tail_rawdots = nullptr;
        if (prepared.a8_down_request) {
            moe_q4k_a8::enqueue_down_rawdots(*prepared.a8_down_request,
                prepared.a8_down_bindings,hip_execution_stream());
            tail_rawdots = reinterpret_cast<const float*>(prepared.a8_down_bindings.rawdots.address);
        } else {
            // Float slot-parallel Q5_1 down (admitted only with slot_parallel_q51): its raw dots, then the same tail.
            auto* rawdots=reinterpret_cast<float*>(temporary.address+layout.rawdots_offset);
            launch_q51_slot_parallel_dot(workspace,routes,reinterpret_cast<const void*>(tensors.down.runtime->address),
                config.intermediate_size,config.hidden_size,config.expert_count,config.top_k,rawdots,status,
                hip_execution_stream());
            check_hip(hipGetLastError(),"native slot-parallel Q5_1 raw dots (fused tail)");
            tail_rawdots = rawdots;
        }
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(q4k_a8_serial_tail_kernel<Storage>),dim3(1),dim3(1024),0,hip_execution_stream(),
            tail_rawdots,routes,weights,config.hidden_size,
            config.expert_count,config.top_k,accumulation,reinterpret_cast<Storage*>(output.address),status,
            config.activation == HipActivationStorage::bf16,reinterpret_cast<DeferredMoeFirstError*>(hip_deferred_moe_status()),
            static_cast<std::uint32_t>(DeferredMoeDomain::q4k_a8));
        check_hip(hipGetLastError(),"Q4K A8 serial fused merge/commit");
        if (config.q4k_a8_stats && !prepared.a8_down_request) {
            config.q4k_a8_stats->slot_parallel_q51_submissions.fetch_add(1,std::memory_order_relaxed);
        } else if (config.q4k_a8_stats) {
            auto& counter = prepared.a8_down_request->weight_type == 7U ?
                config.q4k_a8_stats->a8_down_q51_submissions : config.q4k_a8_stats->a8_down_q80_submissions;
            counter.fetch_add(1,std::memory_order_relaxed);
        }
    } else {
    if (prepared.a8_down_request) {
        moe_q4k_a8::enqueue_down_rawdots(*prepared.a8_down_request,
            prepared.a8_down_bindings,hip_execution_stream());
        // Same kernel body and operand order as the incumbent Q5_1 merge.
        STRIX_HIP_LAUNCH_GGL(Wave32, q51_slot_parallel_merge_kernel,
            dim3((config.hidden_size+kThreads-1U)/kThreads),dim3(kThreads),0,hip_execution_stream(),
            reinterpret_cast<const float*>(prepared.a8_down_bindings.rawdots.address),routes,weights,
            config.hidden_size,config.expert_count,config.top_k,accumulation,status);
        check_hip(hipGetLastError(),"A8 down incumbent ordered slot merge");
        if (config.q4k_a8_stats) {
            auto& counter = prepared.a8_down_request->weight_type == 7U ?
                config.q4k_a8_stats->a8_down_q51_submissions : config.q4k_a8_stats->a8_down_q80_submissions;
            counter.fetch_add(1,std::memory_order_relaxed);
        }
    } else if(slot_parallel_q51) {
        auto* rawdots=reinterpret_cast<float*>(temporary.address+layout.rawdots_offset);
        launch_q51_slot_parallel_dot(workspace,routes,reinterpret_cast<const void*>(tensors.down.runtime->address),
            config.intermediate_size,config.hidden_size,config.expert_count,config.top_k,rawdots,status,
            hip_execution_stream());
        check_hip(hipGetLastError(),"native slot-parallel Q5_1 raw dots");
        STRIX_HIP_LAUNCH_GGL(Wave32, q51_slot_parallel_merge_kernel,
            dim3((config.hidden_size+kThreads-1U)/kThreads),dim3(kThreads),0,hip_execution_stream(),
            rawdots,routes,weights,config.hidden_size,config.expert_count,config.top_k,accumulation,status);
        check_hip(hipGetLastError(),"native slot-parallel Q5_1 ordered merge");
        if (config.q4k_a8_stats)
            config.q4k_a8_stats->slot_parallel_q51_submissions.fetch_add(1,std::memory_order_relaxed);
    } else if(grouped_q51) {
        STRIX_HIP_LAUNCH_GGL(Wave32, q51_grouped_virtual256_down_probe_kernel,
            dim3((config.hidden_size+7U)/8U),dim3(kThreads),0,hip_execution_stream(),
            workspace,routes,weights,reinterpret_cast<const void*>(tensors.down.runtime->address),
            config.intermediate_size,config.hidden_size,config.expert_count,config.top_k,accumulation,status);
        check_hip(hipGetLastError(),"native grouped exact Q5_1 down");
    } else if (grouped_k_down(weight_kind(tensors.down.manifest->ggml_type), config.intermediate_size, config.top_k)) {
        launch_wave_rows_down(weight_kind(tensors.down.manifest->ggml_type), workspace, routes, weights, config.top_k,
            *tensors.down.runtime, config.intermediate_size, config.hidden_size, config.expert_count, accumulation, status, false);
    } else {
        for (std::uint32_t slot=0;slot<config.top_k;++slot)
            launch_down_by_kind(weight_kind(tensors.down.manifest->ggml_type),
                workspace+2ULL*slot*config.intermediate_size,routes,weights,slot,*tensors.down.runtime,
                config.intermediate_size,config.hidden_size,config.expert_count,accumulation,status);
    }
    scan(accumulation,config.hidden_size,config.activation == HipActivationStorage::bf16);
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(commit_experts_kernel<Storage>),
        dim3((config.hidden_size+kThreads-1U)/kThreads),dim3(kThreads),0,hip_execution_stream(),
        accumulation,reinterpret_cast<Storage*>(output.address),config.hidden_size,status,nullptr);
    check_hip(hipGetLastError(),"Q4K A8 semantic output commit");
    if (config.deferred_moe_status) {
        enqueue_deferred_moe_status(status,DeferredMoeDomain::q4k_a8);
    } else if (aggregate == nullptr) {
        std::uint32_t host_status = 0;
        try {
            check_hip(hipMemcpyAsync(&host_status,status,sizeof(host_status),hipMemcpyDeviceToHost,
                hip_execution_stream()),"Q4K A8 read status");
            check_hip(hipStreamSynchronize(hip_execution_stream()),"Q4K A8 drain status");
        } catch (...) {
            // host_status is still alive until the original device is drained.
            config.q4k_a8_quiescence->recover_or_fail_stop();
            throw;
        }
        if (host_status != 0)
            throw std::invalid_argument("Q4K A8 rejected status bits (route/weight=1,input=2,delta=4,pipeline=8): " +
                std::to_string(host_status));
    }
    }
    if (config.q4k_a8_stats) config.q4k_a8_stats->quantized_submissions.fetch_add(1,std::memory_order_relaxed);
    if (request.gate_type == 13U && config.q4k_a8_stats)
        config.q4k_a8_stats->q5k_a8_gate_up_submissions.fetch_add(1,std::memory_order_relaxed);
    if(grouped_q51 && config.q4k_a8_stats)
        config.q4k_a8_stats->grouped_q51_submissions.fetch_add(1,std::memory_order_relaxed);
    if ((config.a8_down_q51 || config.a8_down_q80) && !prepared.a8_down_request &&
        tensors.down.manifest->ggml_type == 8U && config.q4k_a8_stats)
        config.q4k_a8_stats->a8_down_q80_legacy_submissions.fetch_add(1,std::memory_order_relaxed);
}
#endif
#endif

struct PreparedMoeExperts {
    const HipMoeExpertsLauncherConfig* config;
    ExecutionBufferAddress hidden, route_indices, route_weights, output, temporary;
    RoutedTensors tensors;
    const std::uint32_t* producer_status;
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    std::optional<PreparedQ4kA8> quantized;
#endif
};

void validate_q51_slot_kernel_id(std::string_view id, const HipMoeExpertsLauncherConfig& config);

PreparedMoeExperts prepare_moe_experts(
    const ExecutionDispatchContext& context,
    void* user_data, bool consume_producer_status = false,
    const RoutedTensors* layer_tensors = nullptr) {
    if (context.op !=
        SerialOp::moe_experts) {
        throw std::invalid_argument(
            "HIP routed-expert launcher attached to wrong operator");
    }
    if (context.reads.size() != 3 ||
        context.writes.size() != 1 ||
        context.temporaries.size() != 1) {
        throw std::invalid_argument(
            "HIP routed experts expect hidden/routes/weights, one output and one temporary");
    }
    if (context.logical_rows != 1 ||
        context.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP routed-expert v1 supports only C1 one-row execution");
    }
    if (user_data == nullptr) {
        throw std::invalid_argument(
            "HIP routed experts require configuration");
    }

    const auto& config =
        *static_cast<
            HipMoeExpertsLauncherConfig*>(
                user_data);
    validate_config(config);
    if (config.expansion.active() && (!context.resources || context.resources->distributed_stage ||
        hip_graph_status() || (current_hip_launch_context() && current_hip_launch_context()->graph_capture)))
        throw std::invalid_argument("MoE expansion requires unpartitioned eager expert execution");
    if (config.a8_down_q51 || config.a8_down_q80) {
        if (!config.q4k_a8_quiescence)
            throw std::invalid_argument("A8 down requires retained setup completion guard on every layer");
        if (!context.execution_identity || !context.kernel_id)
            throw std::invalid_argument("A8 down requires a compiled arithmetic selection");
        validate_q51_slot_kernel_id(*context.kernel_id,config);
        const auto* scope = current_hip_launch_context();
        if (!scope || scope->graph_capture || hip_graph_status() != nullptr ||
            scope->status.arena_base || scope->arguments.memory.arena_base ||
            !scope->stream || scope->stream == hipStreamLegacy || scope->stream == hipStreamPerThread)
            throw std::invalid_argument("A8 down admits owned eager C1 execution only");
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        check_hip(hipStreamIsCapturing(scope->stream,&capture),"query A8 down capture status");
        if (capture != hipStreamCaptureStatusNone)
            throw std::invalid_argument("A8 down rejects stream capture");
        if (!context.layer || (!config.uniform_q51.layers && *context.layer >= kA8DownContentLayers) || !context.resources ||
            !context.resources->model_weights || context.resources->distributed_stage)
            throw std::invalid_argument("A8 down requires canonical unpartitioned model resources");
        const auto& content = context.resources->model_weights->model_content_identity;
        if (config.uniform_q51.layers) config.uniform_q51.validate_layer(content, *context.layer);
        else moe_q4k_a8::validate_a8_down_content(content);
    }
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    // A row of a retained union reuses the ordinary tensor/range preflight.
    // The standalone launcher consumes producer status and remains eager.
    if (config.q51_slot_parallel_down &&
        (consume_producer_status || !dist::lockstep::WindowRecording::owns(hip_execution_stream())))
        require_q51_slot_eager_stream(hip_execution_stream());
#endif
    if (config.deferred_moe_status != (hip_deferred_moe_status()!=nullptr))
        throw std::invalid_argument("deferred MoE launcher requires matching owned eager completion scope");

    const auto hidden =
        resolve_dispatch_read(
            context, 0);
    const auto route_indices =
        resolve_dispatch_read(
            context, 1);
    const auto route_weights =
        resolve_dispatch_read(
            context, 2);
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
    const auto route_index_required =
        static_cast<std::uint64_t>(
            config.top_k) *
        sizeof(std::uint32_t);
    const auto route_weight_required =
        static_cast<std::uint64_t>(
            config.top_k) *
        sizeof(float);
    // A8 and moe-wave-rows may both be configured: a layer without the A8 pack falls through to launch_typed, whose
    // wave-row slots follow the incumbent block, so the workspace is the max of both layouts (review P2-1).
    const auto incumbent_required =
        (2ULL * config.intermediate_size + config.hidden_size) * sizeof(float) + sizeof(std::uint32_t);
    const auto a8_required = config.q4k_a8g32_gate_up ?
        moe_q4k_a8::build_runtime_workspace(config.hidden_size, config.intermediate_size,
            config.expert_count, config.top_k, config.q51_slot_parallel_down,
            config.a8_down_q51 || config.a8_down_q80).total_bytes : 0ULL;
    const auto wave_rows_required = config.wave_rows ?
        wave_rows_slots_offset(config.intermediate_size, config.hidden_size) +
            2ULL * config.top_k * config.intermediate_size * sizeof(float) : 0ULL;
    const auto temporary_required = std::max<std::uint64_t>({static_cast<std::uint64_t>(incumbent_required),
        static_cast<std::uint64_t>(a8_required), static_cast<std::uint64_t>(wave_rows_required)});

    if (hidden.bytes <
            hidden_required ||
        output.bytes <
            hidden_required ||
        route_indices.bytes <
            route_index_required ||
        route_weights.bytes <
            route_weight_required ||
        temporary.bytes <
            temporary_required) {
        throw std::invalid_argument(
            "HIP routed-expert buffers are undersized");
    }

    const auto tensors = layer_tensors ? *layer_tensors :
        identify_tensors(context, resolve_dispatch_tensor_access(context, 0), config);

    if (tensors.fused_gate_up) {
        validate_tensor(
            tensors.gate_up,
            config.hidden_size,
            2ULL *
                config.intermediate_size,
            config.expert_count,
            "routed gate-up");
    } else {
        validate_tensor(
            tensors.gate,
            config.hidden_size,
            config.intermediate_size,
            config.expert_count,
            "routed gate");
        validate_tensor(
            tensors.up,
            config.hidden_size,
            config.intermediate_size,
            config.expert_count,
            "routed up");
    }
    validate_tensor(
        tensors.down,
        config.intermediate_size,
        config.hidden_size,
        config.expert_count,
        "routed down");

    if (config.a8_down_q51 || config.a8_down_q80) {
        if (config.uniform_q51.layers) {
            if (tensors.fused_gate_up || tensors.gate.manifest->ggml_type != 12U ||
                tensors.up.manifest->ggml_type != 12U || tensors.down.manifest->ggml_type != 7U)
                throw std::invalid_argument("uniform A8 down layer differs from Q4_K/Q5_1 admission");
        } else {
            weight::hip::gsq_prepare_a8_down(tensors, *context.layer, moe_q4k_a8::q20_a8_enabled());
        }
    }

    if (config.deferred_moe_status) {
        const auto& record=current_hip_launch_context()->deferred_moe_status;
        // A cohort's shared union reports to the record of the owner that enqueues it for all
        // sessions (its completion checks it); every other launch to its own execution's record.
        if (!context.memory || !record.execution_identity || (!known_window_cohort_active() &&
            (record.execution_identity!=context.memory->execution_identity ||
             (context.execution_identity && record.execution_identity!=context.execution_identity))))
            throw std::invalid_argument("deferred MoE record belongs to a different execution");
        const auto disjoint=[&](std::uintptr_t address,std::uint64_t bytes) {
            if (bytes>std::numeric_limits<std::uintptr_t>::max()-address ||
                (record.arena_base<address+bytes && address<record.arena_base+record.arena_bytes))
                throw std::invalid_argument("deferred MoE record aliases execution storage");
        };
        disjoint(context.memory->arena_base,context.memory->arena_bytes);
        for (const auto* pair : {&tensors.gate,&tensors.up,&tensors.gate_up,&tensors.down})
            if (pair->runtime) disjoint(pair->runtime->address,pair->runtime->bytes);
        if (context.session_state_memory) {
            disjoint(context.session_state_memory->device_base,context.session_state_memory->device_bytes);
            disjoint(context.session_state_memory->host_base,context.session_state_memory->host_bytes);
        }
    }

    const auto* validation = context.route_validation;
    const auto status_offset = moe_core::route_status_offset(config.top_k);
    const bool validated = consume_producer_status && validation && context.layer &&
        validation->layer == *context.layer && validation->indices == route_indices.address &&
        validation->weights == route_weights.address && validation->stream == hip_execution_stream() &&
        route_indices.bytes == status_offset + moe_core::route_status_bytes;
    const auto* producer_status = validated
        ? reinterpret_cast<const std::uint32_t*>(route_indices.address + status_offset) : nullptr;
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    std::optional<PreparedQ4kA8> quantized;
#endif
    if (config.q4k_a8g32_gate_up) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
        const bool q20 = weight::hip::gsq_q20_gate(tensors.gate.manifest->ggml_type, moe_q4k_a8::q20_a8_enabled());
        if (tensors.fused_gate_up || tensors.gate.manifest->ggml_type != tensors.up.manifest->ggml_type ||
            (tensors.gate.manifest->ggml_type != 12 && tensors.gate.manifest->ggml_type != 13 && !q20))
            throw std::invalid_argument("Q4K A8 runtime requires separate paired Q4K or Q5K gate/up");
        if (!wave_rows_dot2(config, tensors) &&
            (tensors.gate.manifest->ggml_type == 12 || config.q5k_a8g32_gate_up || q20))
            quantized = prepare_q4k_a8(config, hidden, route_indices, route_weights, output, temporary, tensors, producer_status);
#endif
    }
    return {&config, hidden, route_indices, route_weights, output, temporary, tensors, producer_status
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
        , quantized
#endif
    };
}

void preflight_moe_experts(const ExecutionDispatchContext& context, void* user_data) {
    if (context.logical_rows == 0U) return;
    (void)prepare_moe_experts(context, user_data);
}

#if STRIX_MOE_EXPERTS_OUT(0)
void launch_moe_experts(const ExecutionDispatchContext& context, void* user_data) {
    moe_experts_tu::launch_moe_experts(context, user_data);
}
#else
void launch_moe_experts(const ExecutionDispatchContext& context, void* user_data) {
    if (context.logical_rows == 0U) return;
    const auto prepared = prepare_moe_experts(context, user_data, true);
    const auto& config = *prepared.config;
    const auto h256 = h256_routed_banks(config, prepared.tensors);
    // Also guard direct library bindings, where a registered pack can replace
    // the stored expert banks without going through CLI admission.
    if (config.expansion.active() && (h256 || rot_lut_routed_bound(config, prepared.tensors)))
        throw std::invalid_argument("MoE expansion requires the checkpoint's routed expert banks");
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    // A layer whose three routed banks are a bound rot-lut pack runs the pack (launch_typed: rot_lut_routed_banks)
    // under an A8 configuration too; a bound layer the pack cannot serve keeps the A8 launch (its decline recorded).
    const bool rot_lut = !h256 && rot_lut_routed_bound(config, prepared.tensors) &&
        static_cast<bool>(rot_lut_routed_banks(config, prepared.tensors, prepared.temporary));
    if (prepared.quantized && !h256 && !rot_lut) {
        if (config.activation == HipActivationStorage::bf16)
            launch_q4k_a8_typed<std::uint16_t>(config, prepared.route_indices,
                prepared.route_weights, prepared.output, prepared.temporary, prepared.tensors, *prepared.quantized);
        else launch_q4k_a8_typed<float>(config, prepared.route_indices,
                prepared.route_weights, prepared.output, prepared.temporary, prepared.tensors, *prepared.quantized);
        return;
    }
    if (!h256 && !rot_lut && config.q4k_a8g32_gate_up && config.q4k_a8_stats && !wave_rows_dot2(config, prepared.tensors))
        config.q4k_a8_stats->legacy_q5k_submissions.fetch_add(1,std::memory_order_relaxed);
#endif
    const auto invoke = [&]<typename Storage>() {
        launch_typed<Storage>(config, prepared.hidden, prepared.route_indices,
            prepared.route_weights, prepared.output, prepared.temporary, prepared.tensors, prepared.producer_status, h256);
    };
    switch (config.activation) {
    case HipActivationStorage::bf16: invoke.template operator()<std::uint16_t>(); return;
    case HipActivationStorage::fp32: invoke.template operator()<float>(); return;
    }
    throw std::logic_error("unreachable routed-expert activation storage");
}
#endif

std::string kernel_id(
    const ExecutionBindingRequest& request,
    const HipMoeExpertsLauncherConfig& config) {
    return
        "hip.moe_experts." +
        std::string(
            storage_name(
                config.activation)) +
        ".h" +
        std::to_string(
            config.hidden_size) +
        ".m" +
        std::to_string(
            config.intermediate_size) +
        ".e" +
        std::to_string(
            config.expert_count) +
        ".k" +
        std::to_string(
            config.top_k) + moe::expansion_kernel_tag(config.expansion) +
        ".r" +
        std::to_string(
            request.logical_rows) +
        ".c" +
        std::to_string(
            request.request_concurrency) +
        (config.batched_slot_activation ? ".batched-slot-activation-v1" : "") +
        (config.deferred_moe_status ? ".deferred-status-v1" : "") +
        (config.q5k_a8g32_gate_up ? std::string(moe_q4k_a8::q5k_gate_up_kernel_marker) : "") +
        (config.a8_down_q51 ? std::string(moe_q4k_a8::q51_a8_down_kernel_marker) : "") +
        (config.a8_down_q80 ? std::string(moe_q4k_a8::q80_a8_down_kernel_marker) : "") +
        ((config.a8_down_q51 || config.a8_down_q80) ? std::string(moe_q4k_a8::a8_down_kernel_ending) :
            std::string(config.q51_slot_parallel_down ? ".q51-slot-parallel-v1" : "") +
            (config.grouped_exact_q51_down ? ".grouped-exact-q51-down-v1" : "") +
            (config.q4k_a8g32_gate_up ? std::string(moe_q4k_a8::runtime_kernel_suffix) : ""));
}

std::uint64_t implementation_identity(
    const HipMoeExpertsLauncherConfig& config) noexcept {
    std::uint64_t hash = fnv_offset;
    hash_u64(hash, kLauncherTag);
    hash_u64(hash, config.hidden_size);
    hash_u64(hash, config.intermediate_size);
    hash_u64(hash, config.expert_count);
    hash_u64(hash, config.top_k);
    if (config.expansion.active()) hash_u64(hash, moe::expansion_identity(config.expansion));
    hash_u64(
        hash,
        static_cast<std::uint64_t>(
            config.activation));
    if (config.wave_rows) hash_u64(hash,0x5741564552305731ULL);
    if (config.wave_rows && config.wave_pair) hash_u64(hash,0x5741564550414952ULL);
    if (config.h32_stage) hash_u64(hash,0x4833325354414701ULL);
    if (config.decode_bf16_dot2) hash_u64(hash,0x4246444f54320001ULL);
    if (config.q4k_a8g32_gate_up) hash_u64(hash,0x51344b4138473332ULL);
    if (config.grouped_exact_q51_down) hash_u64(hash,0x5135314752505631ULL);
    if (config.q51_slot_parallel_down) hash_u64(hash,0x5135315350415231ULL);
    if (config.deferred_moe_status) hash_u64(hash,0x4445464d4f453031ULL);
    if (config.batched_slot_activation) hash_u64(hash,0x42415453494c5531ULL);
    if (config.a8_down_q51) hash_u64(hash,0x5135314138445631ULL);
    if (config.a8_down_q80) hash_u64(hash,0x5138304138445631ULL);
    if (config.q5k_a8g32_gate_up) hash_u64(hash,0x51354b4138475531ULL);
    return hash;
}

void validate_q51_slot_kernel_id(std::string_view id, const HipMoeExpertsLauncherConfig& config) {
    const auto q5k_marker = moe_q4k_a8::q5k_gate_up_kernel_marker;
    const auto q5k_position = id.find(q5k_marker);
    if ((q5k_position != std::string_view::npos) != config.q5k_a8g32_gate_up ||
        (config.q5k_a8g32_gate_up && id.find(q5k_marker,q5k_position+q5k_marker.size()) != std::string_view::npos))
        throw std::invalid_argument("Q5_K A8 id has missing, foreign or duplicate gate/up marker");
    if (config.a8_down_q51 || config.a8_down_q80) {
        const auto tail =
            (config.q5k_a8g32_gate_up ? std::string(q5k_marker) : "") +
            (config.a8_down_q51 ? std::string(moe_q4k_a8::q51_a8_down_kernel_marker) : "") +
            (config.a8_down_q80 ? std::string(moe_q4k_a8::q80_a8_down_kernel_marker) : "") +
            std::string(moe_q4k_a8::a8_down_kernel_ending);
        if (!id.ends_with(tail) || id.find(".q51-slot-parallel-v1") != std::string_view::npos ||
            id.find(".grouped-exact-q51-down-v1") != std::string_view::npos)
            throw std::invalid_argument("A8 down id differs from explicit mixed arithmetic configuration");
        for (const auto marker : {moe_q4k_a8::q51_a8_down_kernel_marker,moe_q4k_a8::q80_a8_down_kernel_marker}) {
            const auto pos = id.find(marker);
            const bool expected = marker == moe_q4k_a8::q51_a8_down_kernel_marker ? config.a8_down_q51 : config.a8_down_q80;
            if ((pos != std::string_view::npos) != expected || (expected &&
                id.find(marker,pos+marker.size()) != std::string_view::npos))
                throw std::invalid_argument("A8 down id has missing, foreign or duplicate arithmetic markers");
        }
        return;
    }
    if (id.find(moe_q4k_a8::q51_a8_down_kernel_marker) != std::string_view::npos ||
        id.find(moe_q4k_a8::q80_a8_down_kernel_marker) != std::string_view::npos ||
        id.find(".mixed-a8-down-v1") != std::string_view::npos)
        throw std::invalid_argument("A8 down id cannot select an exact configuration");
    const bool enabled = config.q51_slot_parallel_down;
    constexpr std::string_view marker=".q51-slot-parallel-v1";
    const auto position=id.find(marker);
    const bool present=position!=std::string_view::npos;
    const auto ending=std::string(marker)+std::string(moe_q4k_a8::grouped_q51_kernel_ending);
    if (present!=enabled || (enabled && (!id.ends_with(ending) ||
        id.find(marker,position+marker.size())!=std::string_view::npos)))
        throw std::invalid_argument("slot-parallel Q5_1 id differs from config or marker placement");
}

}  // namespace

#if STRIX_MOE_EXPERTS_IN(0)
bool moe_experts_tu::try_narrow(const NarrowRows& x, WeightKind gate, WeightKind down, unsigned rows,
    unsigned hidden, unsigned intermediate, unsigned top_k, unsigned experts) {
    return launch_narrow_rows(x, gate, down, rows, hidden, intermediate, top_k, experts);
}
#endif

// Cross-part entry points (head of the file): each is defined by the part that owns the launches behind it.
#if STRIX_MOE_EXPERTS_OWNS(0)
template <typename Storage>
void moe_experts_tu::launch_typed(const HipMoeExpertsLauncherConfig& config, const ExecutionBufferAddress& hidden,
    const ExecutionBufferAddress& route_indices, const ExecutionBufferAddress& route_weights,
    const ExecutionBufferAddress& output, const ExecutionBufferAddress& temporary, const RoutedTensors& tensors,
    const std::uint32_t* producer_status, const H256RoutedBanks& h256) {
    ::strix::launch_typed<Storage>(config, hidden, route_indices, route_weights, output, temporary, tensors, producer_status, h256);
}
template void moe_experts_tu::launch_typed<float>(const HipMoeExpertsLauncherConfig&, const ExecutionBufferAddress&, const ExecutionBufferAddress&,
    const ExecutionBufferAddress&, const ExecutionBufferAddress&, const ExecutionBufferAddress&, const RoutedTensors&,
    const std::uint32_t*, const H256RoutedBanks&);
template void moe_experts_tu::launch_typed<std::uint16_t>(const HipMoeExpertsLauncherConfig&, const ExecutionBufferAddress&, const ExecutionBufferAddress&,
    const ExecutionBufferAddress&, const ExecutionBufferAddress&, const ExecutionBufferAddress&, const RoutedTensors&,
    const std::uint32_t*, const H256RoutedBanks&);
void moe_experts_tu::launch_moe_experts(const ExecutionDispatchContext& context, void* user_data) {
    ::strix::launch_moe_experts(context, user_data);
}
void moe_experts_tu::enqueue_deferred_moe_status(const std::uint32_t* local, DeferredMoeDomain domain) {
    ::strix::enqueue_deferred_moe_status(local, domain);
}
template <typename Input>
void moe_experts_tu::launch_projection_by_kind(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t slot,
    const RuntimeTensorBinding& weights, std::uint32_t input_width, std::uint32_t output_width, std::uint32_t experts,
    float* output, const std::uint32_t* status) {
    ::strix::launch_projection_by_kind<Input>(kind, input, routes, slot, weights, input_width, output_width, experts, output, status);
}
template void moe_experts_tu::launch_projection_by_kind<float>(WeightKind, const float*, const std::uint32_t*, std::uint32_t, const RuntimeTensorBinding&,
    std::uint32_t, std::uint32_t, std::uint32_t, float*, const std::uint32_t*);
template void moe_experts_tu::launch_projection_by_kind<std::uint16_t>(WeightKind, const std::uint16_t*, const std::uint32_t*, std::uint32_t, const RuntimeTensorBinding&,
    std::uint32_t, std::uint32_t, std::uint32_t, float*, const std::uint32_t*);
template <typename Output>
void moe_experts_tu::launch_down_by_kind(WeightKind kind, const float* intermediate, const std::uint32_t* routes, const float* route_weights,
    std::uint32_t slot, const RuntimeTensorBinding& weights, std::uint32_t intermediate_size, std::uint32_t hidden_size,
    std::uint32_t experts, Output* output, const std::uint32_t* status) {
    ::strix::launch_down_by_kind<Output>(kind, intermediate, routes, route_weights, slot, weights, intermediate_size, hidden_size, experts, output, status);
}
template void moe_experts_tu::launch_down_by_kind<float>(WeightKind, const float*, const std::uint32_t*, const float*, std::uint32_t,
    const RuntimeTensorBinding&, std::uint32_t, std::uint32_t, std::uint32_t, float*, const std::uint32_t*);
void moe_experts_tu::launch_batched_routed_activation(dim3 grid, hipStream_t stream, float* slots, std::uint32_t intermediate_size,
    const std::uint32_t* status) {
    STRIX_HIP_LAUNCH_GGL(Wave32, batched_routed_activation_kernel, grid, dim3(kThreads), 0, stream, slots, intermediate_size,
        status);
}
#endif
#if STRIX_MOE_EXPERTS_OWNS(1)
template <bool StageH32, typename Input>
void moe_experts_tu::launch_wave_rows_gate_up(WeightKind kind, const Input* input, const std::uint32_t* routes, std::uint32_t top_k,
    const RuntimeTensorBinding& gate, const RuntimeTensorBinding& up, std::uint32_t input_width,
    std::uint32_t output_width, std::uint32_t experts, float* slots, const std::uint32_t* status, bool pair,
    bool dot2, bool fused_activation) {
    ::strix::launch_wave_rows_gate_up<StageH32, Input>(kind, input, routes, top_k, gate, up, input_width, output_width, experts, slots, status, pair, dot2, fused_activation);
}
template void moe_experts_tu::launch_wave_rows_gate_up<true, float>(WeightKind, const float*, const std::uint32_t*, std::uint32_t,
    const RuntimeTensorBinding&, const RuntimeTensorBinding&, std::uint32_t, std::uint32_t, std::uint32_t, float*,
    const std::uint32_t*, bool, bool, bool);
template void moe_experts_tu::launch_wave_rows_gate_up<false, float>(WeightKind, const float*, const std::uint32_t*, std::uint32_t,
    const RuntimeTensorBinding&, const RuntimeTensorBinding&, std::uint32_t, std::uint32_t, std::uint32_t, float*,
    const std::uint32_t*, bool, bool, bool);
template void moe_experts_tu::launch_wave_rows_gate_up<false, std::uint16_t>(WeightKind, const std::uint16_t*, const std::uint32_t*, std::uint32_t,
    const RuntimeTensorBinding&, const RuntimeTensorBinding&, std::uint32_t, std::uint32_t, std::uint32_t, float*,
    const std::uint32_t*, bool, bool, bool);
void moe_experts_tu::launch_wave_rows_down(WeightKind kind, const float* slots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t top_k, const RuntimeTensorBinding& weights,
    std::uint32_t intermediate_size, std::uint32_t hidden_size, std::uint32_t experts, float* output,
    const std::uint32_t* status, bool pair, bool dot2, bool stage_h32) {
    ::strix::launch_wave_rows_down(kind, slots, routes, route_weights, top_k, weights, intermediate_size, hidden_size, experts, output, status, pair, dot2, stage_h32);
}
template <typename Input>
void moe_experts_tu::launch_wave_rows_stage_h32_input(const Input* input, std::uint64_t input_row, std::uint64_t input_slot, float* output,
    std::uint64_t output_row, std::uint64_t output_slot, std::uint32_t width, std::uint32_t rows,
    const std::uint32_t* status) {
    ::strix::launch_wave_rows_stage_h32_input(ExactAddr<const Input>{input, input_row, input_slot},
        ExactAddr<float>{output, output_row, output_slot}, width, rows, status);
}
template void moe_experts_tu::launch_wave_rows_stage_h32_input<float>(const float*, std::uint64_t, std::uint64_t, float*, std::uint64_t,
    std::uint64_t, std::uint32_t, std::uint32_t, const std::uint32_t*);
template void moe_experts_tu::launch_wave_rows_stage_h32_input<std::uint16_t>(const std::uint16_t*, std::uint64_t, std::uint64_t, float*, std::uint64_t,
    std::uint64_t, std::uint32_t, std::uint32_t, const std::uint32_t*);
template <typename Storage>
void moe_experts_tu::launch_h256_routed_rows(const HipMoeExpertsLauncherConfig& c, const H256RoutedBanks& banks,
    const Storage* input, float* activation, const std::uint32_t* routes, const float* route_weights,
    float* slots, float* output, const std::uint32_t* status) {
    ::strix::launch_h256_routed_rows<Storage>(c, banks, input, activation, routes, route_weights, slots, output, status);
}
template void moe_experts_tu::launch_h256_routed_rows<float>(const HipMoeExpertsLauncherConfig&, const H256RoutedBanks&, const float*, float*,
    const std::uint32_t*, const float*, float*, float*, const std::uint32_t*);
template void moe_experts_tu::launch_h256_routed_rows<std::uint16_t>(const HipMoeExpertsLauncherConfig&, const H256RoutedBanks&, const std::uint16_t*, float*,
    const std::uint32_t*, const float*, float*, float*, const std::uint32_t*);
#endif
#if STRIX_MOE_EXPERTS_OWNS(2) || STRIX_MOE_EXPERTS_OWNS(3)
template <typename In>
void moe_experts_tu::exact_grouped_project(WeightKind kind, const In* input, std::uint64_t input_row, std::uint64_t input_slot,
    std::uint32_t K, std::uint32_t E, const void* w, std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets,
    const std::uint32_t* pairs, float* out, std::uint64_t out_row, std::uint64_t out_slot, std::uint32_t out_offset,
    const std::uint32_t* status, hipStream_t stream, const void* w_hi, std::uint32_t split) {
    ::strix::exact_grouped_project<In>(kind, ExactAddr<const In>{input, input_row, input_slot}, K, E, w, width, outs, offsets,
        pairs, ExactAddr<float>{out, out_row, out_slot}, out_offset, status, stream, w_hi, split);
}
#if STRIX_MOE_EXPERTS_OWNS(2)
template void moe_experts_tu::exact_grouped_project<float>(WeightKind, const float*, std::uint64_t, std::uint64_t, std::uint32_t,
    std::uint32_t, const void*, std::uint32_t, std::uint32_t, const std::uint32_t*, const std::uint32_t*, float*, std::uint64_t,
    std::uint64_t, std::uint32_t, const std::uint32_t*, hipStream_t, const void*, std::uint32_t);
#else
template void moe_experts_tu::exact_grouped_project<std::uint16_t>(WeightKind, const std::uint16_t*, std::uint64_t, std::uint64_t, std::uint32_t,
    std::uint32_t, const void*, std::uint32_t, std::uint32_t, const std::uint32_t*, const std::uint32_t*, float*, std::uint64_t,
    std::uint64_t, std::uint32_t, const std::uint32_t*, hipStream_t, const void*, std::uint32_t);
#endif
#endif
#if STRIX_MOE_EXPERTS_OWNS(4) || STRIX_MOE_EXPERTS_OWNS(5)
template <typename In>
void moe_experts_tu::exact_grouped_project_tile(WeightKind kind, const In* input, std::uint64_t input_row, std::uint64_t input_slot,
    std::uint32_t K, std::uint32_t E, const void* w, std::uint32_t width, std::uint32_t outs, const std::uint32_t* offsets,
    const std::uint32_t* pairs, float* out, std::uint64_t out_row, std::uint64_t out_slot, std::uint32_t out_offset,
    std::uint32_t out_group, const std::uint32_t* status, hipStream_t stream) {
    ::strix::exact_grouped_project_tile<In>(kind, ExactAddr<const In>{input, input_row, input_slot}, K, E, w, width, outs,
        offsets, pairs, ExactAddr<float>{out, out_row, out_slot}, out_offset, out_group, status, stream);
}
#if STRIX_MOE_EXPERTS_OWNS(4)
template void moe_experts_tu::exact_grouped_project_tile<float>(WeightKind, const float*, std::uint64_t, std::uint64_t, std::uint32_t,
    std::uint32_t, const void*, std::uint32_t, std::uint32_t, const std::uint32_t*, const std::uint32_t*, float*, std::uint64_t,
    std::uint64_t, std::uint32_t, std::uint32_t, const std::uint32_t*, hipStream_t);
#else
template void moe_experts_tu::exact_grouped_project_tile<std::uint16_t>(WeightKind, const std::uint16_t*, std::uint64_t, std::uint64_t, std::uint32_t,
    std::uint32_t, const void*, std::uint32_t, std::uint32_t, const std::uint32_t*, const std::uint32_t*, float*, std::uint64_t,
    std::uint64_t, std::uint32_t, std::uint32_t, const std::uint32_t*, hipStream_t);
#endif
#endif
#if STRIX_MOE_EXPERTS_OWNS(6)
template <typename Storage>
void moe_experts_tu::enqueue_exact_grouped_moe(const HipMoeExpertsLauncherConfig& c, std::uint32_t count, const Storage* inputs,
    std::uint64_t inputs_row, std::uint64_t inputs_slot, const std::uint32_t* routes, std::uint64_t routes_row,
    std::uint64_t routes_slot, const float* route_weights, std::uint64_t route_weights_row, std::uint64_t route_weights_slot,
    Storage* outputs, std::uint64_t outputs_row, std::uint64_t outputs_slot, WeightKind gate_kind, const void* gate,
    WeightKind up_kind, const void* up, bool fused, WeightKind down_kind, const void* down, void* workspace,
    std::uint64_t workspace_bytes, hipStream_t stream, bool clear_status, int tile_mode) {
    ::strix::enqueue_exact_grouped_moe<Storage>(c, count, ExactAddr<const Storage>{inputs, inputs_row, inputs_slot},
        ExactAddr<const std::uint32_t>{routes, routes_row, routes_slot},
        ExactAddr<const float>{route_weights, route_weights_row, route_weights_slot},
        ExactAddr<Storage>{outputs, outputs_row, outputs_slot}, gate_kind, gate, up_kind, up, fused, down_kind, down, workspace,
        workspace_bytes, stream, clear_status, tile_mode);
}
template void moe_experts_tu::enqueue_exact_grouped_moe<std::uint16_t>(const HipMoeExpertsLauncherConfig&, std::uint32_t, const std::uint16_t*, std::uint64_t,
    std::uint64_t, const std::uint32_t*, std::uint64_t, std::uint64_t, const float*, std::uint64_t, std::uint64_t, std::uint16_t*,
    std::uint64_t, std::uint64_t, WeightKind, const void*, WeightKind, const void*, bool, WeightKind, const void*, void*,
    std::uint64_t, hipStream_t, bool, int);
void moe_experts_tu::launch_exact_grouped_activation_h32(dim3 grid, hipStream_t stream, float* slots, std::uint64_t slots_row,
    std::uint64_t slots_slot, std::uint32_t top_k, std::uint32_t intermediate_size, const std::uint32_t* status) {
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_grouped_activation_kernel<ExactAddr, true>), grid, dim3(kThreads), 0,
        stream, ExactAddr<float>{slots, slots_row, slots_slot}, top_k, intermediate_size, status);
}
#endif

#if STRIX_MOE_EXPERTS_IN(0)

void register_hip_moe_experts_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipMoeExpertsLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification) {
    if (const auto error =
            model.validate();
        !error.empty()) {
        throw std::invalid_argument(
            error);
    }
    validate_config(config);
    if (request.batched_moe_activation != config.batched_slot_activation)
        throw std::invalid_argument("batched routed activation config differs from binding request");
    if (request.batched_moe_activation && (request.device_graph_inputs || request.require_graph_safe))
        throw std::invalid_argument("batched routed activation variant admits eager execution only");
    if(request.grouped_exact_q51_down != config.grouped_exact_q51_down)
        throw std::invalid_argument("grouped exact Q5_1 config differs from binding request");
    if (request.q51_slot_parallel_down != config.q51_slot_parallel_down)
        throw std::invalid_argument("slot-parallel Q5_1 config differs from binding request");
    if (request.q51_slot_parallel_down && (request.device_graph_inputs || request.require_graph_safe))
        throw std::invalid_argument("slot-parallel Q5_1 variant admits eager execution only");
    if (request.deferred_moe_status != config.deferred_moe_status ||
        (config.deferred_moe_status && (request.device_graph_inputs || request.require_graph_safe)))
        throw std::invalid_argument("deferred MoE variant requires matching eager request");
    if (request.q4k_a8g32_gate_up != config.q4k_a8g32_gate_up)
        throw std::invalid_argument("Q4K A8 variant config differs from binding request");
    if (request.a8_down_q51 != config.a8_down_q51 || request.a8_down_q80 != config.a8_down_q80)
        throw std::invalid_argument("A8 down config differs from binding request");
    if (request.q5k_a8g32_gate_up != config.q5k_a8g32_gate_up)
        throw std::invalid_argument("Q5_K A8 gate/up config differs from binding request");
    if ((config.a8_down_q51 || config.a8_down_q80) &&
        (model.hidden_layers == 0U || model.bytes_fp32 != 4U))
        throw std::invalid_argument("A8 down registers FP32 control geometry with routed layers only");
    if ((config.a8_down_q51 || config.a8_down_q80) && (request.device_graph_inputs || request.require_graph_safe))
        throw std::invalid_argument("A8 down registers eager C1 variants only");
    if (config.hidden_size !=
            model.hidden_size ||
        config.intermediate_size !=
            model.moe_intermediate_size ||
        config.expert_count !=
            model.num_experts ||
        config.expansion != request.moe_expansion ||
        config.top_k != moe::execution_top_k(config.expansion, model.num_experts_per_token, model.num_experts) ||
        (config.expansion.active() && (!model.norm_topk_probability || request.require_graph_safe ||
                                      request.device_graph_inputs))) {
        throw std::invalid_argument(
            "HIP routed-expert config does not match model contract");
    }
    if (request.logical_rows != 1 ||
        request.request_concurrency != 1) {
        throw std::invalid_argument(
            "HIP routed-expert v1 registers only C1 one-row variants");
    }
    if (qualification ==
            kernels::QualificationStatus::target_qualified ||
        qualification ==
            kernels::QualificationStatus::production ||
        qualification ==
            kernels::QualificationStatus::rejected) {
        throw std::invalid_argument(
            "unmeasured HIP routed experts may only be experimental or oracle-matched");
    }

    kernels::KernelVariant variant;
    variant.id =
        kernel_id(
            request,
            config);
    variant.family =
        kernels::OperatorFamily::moe_expert;
    variant.phase =
        kernels::ExecutionPhase::decode;
    variant.shape =
        execution_shape_for(
            model,
            SerialOp::moe_experts,
            request);
    variant.wave =
        kernels::WaveSize::wave32;
    variant.resources.workgroup_threads =
        kThreads;
    variant.resources.lds_bytes =
        kThreads * sizeof(float);
    variant.resources.scratch_bytes =
        (2ULL * config.intermediate_size + config.hidden_size) * sizeof(float) + sizeof(std::uint32_t);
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
    variant.graph_safe = !config.deferred_moe_status && !config.q51_slot_parallel_down && !config.expansion.active();
    variant.input_layout =
        "row-major+device-topk";
    variant.output_layout =
        "row-major";
    variant.compiler_identity =
        "hip-gfx1151-moe-experts-v2" + moe::expansion_kernel_tag(config.expansion);
    if (config.q4k_a8g32_gate_up) {
        variant.resources.lds_bytes = 3328;
        variant.resources.scratch_bytes = moe_q4k_a8::build_runtime_workspace(config.hidden_size,
            config.intermediate_size,config.expert_count,config.top_k,config.q51_slot_parallel_down,
            config.a8_down_q51 || config.a8_down_q80).total_bytes;
        variant.numerics.accumulator_precision = std::string(moe_q4k_a8::runtime_numerical_identity);
        variant.compiler_identity = "hip-gfx1151-moe-q4k-a8g32-native-v2-probe-strict-rndiv-legacy-down";
    }
    if(config.grouped_exact_q51_down && !config.a8_down_q51) {
        variant.numerics.accumulator_precision += ";" + std::string(moe_q4k_a8::grouped_q51_numerical_identity);
        variant.compiler_identity += ":grouped-exact-q51-down-v1";
    }
    if(config.deferred_moe_status) variant.compiler_identity += ":deferred-first-error-v1";
    if(config.q51_slot_parallel_down && !config.a8_down_q51) {
        variant.numerics.accumulator_precision += ";" + std::string(q51_slot_parallel::numerical_identity);
        variant.compiler_identity += ":q51-slot-parallel-rawdot-v1";
    }
    if(config.batched_slot_activation) variant.compiler_identity += ":batched-slot-activation-v1";
    if (config.a8_down_q51 || config.a8_down_q80) {
        variant.numerics.accumulator_precision = std::string(moe_q4k_a8::a8_down_gate_up_numerical_identity);
        if (config.a8_down_q51)
            variant.numerics.accumulator_precision += ";" + std::string(moe_q4k_a8::q51_a8_down_numerical_identity);
        else
            variant.numerics.accumulator_precision += ";" + std::string(q51_slot_parallel::numerical_identity);
        if (config.a8_down_q80)
            variant.numerics.accumulator_precision += ";" + std::string(moe_q4k_a8::q80_a8_down_numerical_identity);
        else
            variant.numerics.accumulator_precision += ";four-q4k-q80-legacy-slot-down";
        if (config.q5k_a8g32_gate_up)
            variant.numerics.accumulator_precision += ";" + std::string(moe_q4k_a8::q5k_numerical_identity) +
                ";layer2-q5k-q80-a8:final-scan-bf16-commit-d1";
        else
            variant.numerics.accumulator_precision += ";layer2-q5k-q80-literal-fallback:final-scan-bf16-commit-d1";
        variant.compiler_identity = "hip-gfx1151-moe-a8-down-strict-v1:activation-quantize:integer-rawdots:incumbent-slot-merge:final-scan-commit-d1";
        if (config.a8_down_q51) variant.compiler_identity += ":q51-iu5";
        if (config.a8_down_q80) variant.compiler_identity += ":q80-is8";
        if (config.q5k_a8g32_gate_up) variant.compiler_identity += ":q5k-a8g32-gateup-v1";
        variant.graph_safe = false;
    }
    variant.measured_seconds = 0.0;

    registry.add(
        std::move(variant));
}

ExecutionLauncher
make_hip_moe_experts_launcher(
    std::string kernel_id_value,
    HipMoeExpertsLauncherConfig* config, bool perform_device_setup) {
    if (kernel_id_value.empty() ||
        config == nullptr) {
        throw std::invalid_argument(
            "HIP routed-expert launcher requires id and config");
    }
    validate_config(*config);
    if (!moe::expansion_kernel_matches(kernel_id_value, config->expansion))
        throw std::invalid_argument("MoE expert launcher and expansion kernel ID differ");
    validate_q51_slot_kernel_id(kernel_id_value,*config);
    if ((kernel_id_value.find(".batched-slot-activation-v1")!=std::string::npos)!=config->batched_slot_activation)
        throw std::invalid_argument("batched routed activation launcher id differs from config");
    if ((kernel_id_value.find(".deferred-status-v1")!=std::string::npos)!=config->deferred_moe_status)
        throw std::invalid_argument("deferred MoE launcher id differs from config");
    if(!(config->a8_down_q51 || config->a8_down_q80) &&
        kernel_id_value.ends_with(moe_q4k_a8::grouped_q51_kernel_ending)!=config->grouped_exact_q51_down)
        throw std::invalid_argument("grouped exact Q5_1 launcher id differs from config");
    if (kernel_id_value.ends_with(moe_q4k_a8::runtime_kernel_suffix) != config->q4k_a8g32_gate_up)
        throw std::invalid_argument("Q4K A8 launcher id differs from config");
    if (perform_device_setup && config->q4k_a8g32_gate_up && !config->q4k_a8_quiescence)
        config->q4k_a8_quiescence = std::make_shared<HipSetupQuiescenceGuard>();
    return ExecutionLauncher{
        std::move(kernel_id_value),
        implementation_identity(
            *config),
        &launch_moe_experts,
        config,
        &preflight_moe_experts,
    };
}

void HipMoeExpertsLauncherBundle::
register_for_compiled_execution(
    const CompiledSerialExecution& compiled,
    ExecutionLauncherRegistry& registry, bool perform_device_setup) {
    if (compiled.execution_identity == 0 ||
        compiled.execution.steps.size() !=
            compiled.bindings.bindings.size()) {
        throw std::invalid_argument(
            "HIP routed-expert bundle requires valid compiled execution");
    }

    std::string registered_id;
    for (std::size_t index = 0;
         index < compiled.execution.steps.size();
         ++index) {
        if (compiled.execution.steps[index].op !=
            SerialOp::moe_experts) {
            continue;
        }
        const auto& binding =
            compiled.bindings.bindings[index];
        if (binding.host_or_runtime_step ||
            !binding.kernel_id.has_value() ||
            binding.kernel_id->empty()) {
            throw std::invalid_argument(
                "HIP routed-expert step has no kernel binding");
        }
        validate_q51_slot_kernel_id(*binding.kernel_id,config_);
        if ((binding.kernel_id->find(".deferred-status-v1")!=std::string::npos)!=config_.deferred_moe_status)
            throw std::invalid_argument("deferred MoE bundle mode differs from compiled binding");
        if ((binding.kernel_id->find(".batched-slot-activation-v1")!=std::string::npos)!=config_.batched_slot_activation)
            throw std::invalid_argument("batched routed activation bundle differs from compiled selection");
        if(!(config_.a8_down_q51 || config_.a8_down_q80) &&
            binding.kernel_id->ends_with(moe_q4k_a8::grouped_q51_kernel_ending)!=config_.grouped_exact_q51_down)
            throw std::invalid_argument("grouped exact Q5_1 bundle differs from compiled selection");
        if (binding.kernel_id->ends_with(moe_q4k_a8::runtime_kernel_suffix) != config_.q4k_a8g32_gate_up)
            throw std::invalid_argument("Q4K A8 bundle mode differs from compiled selection");
        if (registered_id.empty()) {
            registered_id =
                *binding.kernel_id;
            registry.add_kernel_launcher(
                make_hip_moe_experts_launcher(
                    registered_id,
                    &config_, perform_device_setup));
        } else if (registered_id !=
                   *binding.kernel_id) {
            throw std::invalid_argument(
                "HIP routed-expert bundle requires one selected kernel id");
        }
    }
}


#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
namespace q51_grouped_down {
namespace {
void enqueue_preflight(const Request& request,const Bindings& b,hipStream_t stream) {
    validate(request,b);
    check_hip(hipPeekAtLastError(),"Q5_1 grouped-down pre-enqueue stale error");
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(validate_routes_kernel<false>),dim3(1),dim3(kThreads),0,stream,
        reinterpret_cast<const std::uint32_t*>(b.routes.address),
        reinterpret_cast<const float*>(b.route_weights.address),request.shape.top_k,
        request.shape.experts,reinterpret_cast<std::uint32_t*>(b.status.address),nullptr,nullptr);
    check_hip(hipGetLastError(),"Q5_1 grouped-down route validation");
}
}
void enqueue_grouped_probe(const Request& request,const Bindings& b,hipStream_t stream) {
    enqueue_preflight(request,b,stream);
    STRIX_HIP_LAUNCH_GGL(Wave32, q51_grouped_virtual256_down_probe_kernel,
        dim3((request.shape.hidden+7U)/8U),dim3(kThreads),0,stream,
        reinterpret_cast<const float*>(b.intermediates.address),
        reinterpret_cast<const std::uint32_t*>(b.routes.address),
        reinterpret_cast<const float*>(b.route_weights.address),reinterpret_cast<const void*>(b.weights.address),
        request.shape.intermediate,request.shape.hidden,request.shape.experts,request.shape.top_k,
        reinterpret_cast<float*>(b.accumulation.address),reinterpret_cast<const std::uint32_t*>(b.status.address));
    check_hip(hipGetLastError(),"Q5_1 grouped virtual256 down probe");
}
void enqueue_original_receipt(const Request& request,const Bindings& b,hipStream_t stream) {
    enqueue_preflight(request,b,stream);
    for(std::uint32_t slot=0;slot<request.shape.top_k;++slot) {
        const auto address=b.intermediates.address+static_cast<std::uintptr_t>(slot)*2U*request.shape.intermediate*sizeof(float);
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_down_accumulate_kernel<float,WeightKind::q5_1>),
            dim3(request.shape.hidden),dim3(kThreads),0,stream,reinterpret_cast<const float*>(address),
            reinterpret_cast<const std::uint32_t*>(b.routes.address),
            reinterpret_cast<const float*>(b.route_weights.address),slot,reinterpret_cast<const void*>(b.weights.address),
            request.shape.intermediate,request.shape.hidden,request.shape.experts,
            reinterpret_cast<float*>(b.accumulation.address),reinterpret_cast<const std::uint32_t*>(b.status.address),nullptr);
        check_hip(hipGetLastError(),"original Q5_1 down receipt");
    }
}
} // namespace q51_grouped_down

namespace q51_slot_parallel {
void enqueue_slot_parallel_probe(const Request& request,const Bindings& b,hipStream_t stream) {
    validate(request,b);
    require_q51_slot_eager_stream(stream);
    const q51_grouped_down::Request original_request{true,q51_grouped_down::numerical_identity,request.shape};
    const q51_grouped_down::Bindings original{b.intermediates,b.weights,b.routes,b.route_weights,b.status,b.accumulation};
    q51_grouped_down::enqueue_preflight(original_request,original,stream);
    launch_q51_slot_parallel_dot(reinterpret_cast<const float*>(b.intermediates.address),
        reinterpret_cast<const std::uint32_t*>(b.routes.address),reinterpret_cast<const void*>(b.weights.address),
        request.shape.intermediate,request.shape.hidden,request.shape.experts,request.shape.top_k,
        reinterpret_cast<float*>(b.rawdots.address),reinterpret_cast<const std::uint32_t*>(b.status.address),stream);
    check_hip(hipGetLastError(),"Q5_1 slot-parallel raw dots probe");
    STRIX_HIP_LAUNCH_GGL(Wave32, q51_slot_parallel_merge_kernel,
        dim3((request.shape.hidden+kThreads-1U)/kThreads),dim3(kThreads),0,stream,
        reinterpret_cast<const float*>(b.rawdots.address),
        reinterpret_cast<const std::uint32_t*>(b.routes.address),reinterpret_cast<const float*>(b.route_weights.address),
        request.shape.hidden,request.shape.experts,request.shape.top_k,
        reinterpret_cast<float*>(b.accumulation.address),reinterpret_cast<const std::uint32_t*>(b.status.address));
    check_hip(hipGetLastError(),"Q5_1 slot-parallel ordered merge probe");
}
} // namespace q51_slot_parallel
#endif

#ifdef STRIX_BUILD_MOE_BATCHED_ACTIVATION_DIAGNOSTIC
namespace moe_batched_activation_diagnostic {
const void* kernel_symbol(Mode mode) {
    switch (mode) {
    case Mode::reference: return reinterpret_cast<const void*>(routed_activation_kernel);
    case Mode::batched: return reinterpret_cast<const void*>(batched_routed_activation_kernel);
    }
    throw std::invalid_argument("invalid routed activation diagnostic mode");
}
void enqueue(Shape shape, const Bindings& bindings, Mode mode, hipStream_t stream) {
    const auto launch = validate(shape, bindings, mode);
    if (!stream || stream == hipStreamPerThread || stream == hipStreamLegacy)
        throw std::invalid_argument("routed activation diagnostic requires an explicitly owned stream");
    check_hip(hipPeekAtLastError(), "routed activation diagnostic stale error");
    auto* workspace = reinterpret_cast<float*>(bindings.workspace.address);
    const auto* status = reinterpret_cast<const std::uint32_t*>(bindings.status.address);
    if (mode == Mode::batched) {
        STRIX_HIP_LAUNCH_GGL(Wave32, batched_routed_activation_kernel,
            dim3(launch.grid_x,launch.grid_y),dim3(launch.block_x),0,stream,
            workspace,shape.intermediate,status);
        check_hip(hipGetLastError(), "routed activation diagnostic batched enqueue");
    } else {
        for (std::uint32_t slot = 0; slot < shape.slots; ++slot) {
            STRIX_HIP_LAUNCH_GGL(Wave32, routed_activation_kernel,
                dim3(launch.grid_x),dim3(launch.block_x),0,stream,
                workspace+2ULL*slot*shape.intermediate,shape.intermediate,status,nullptr);
            check_hip(hipGetLastError(), "routed activation diagnostic original enqueue");
        }
    }
}
} // namespace moe_batched_activation_diagnostic
#endif
#endif  // part 0

}  // namespace strix

namespace strix {
#if STRIX_MOE_EXPERTS_IN(6)
namespace {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
// Window unions of 2/4/8 rows; cohort unions of several sessions' windows of 16 or 32 rows take their row
// tables by value. A wide cohort union (up to 128 rows) keeps them as pointer columns in the union workspace
// (q51_known_rows::ScratchLayout::tables), which the same kernels index like the by-value table.
constexpr std::uint32_t kKnownMoeMaxRows = moe_q4k_a8::known_rows::max_union_rows;
constexpr std::uint32_t kKnownMoeWideRows = moe_q4k_a8::known_rows::max_cohort_union_rows;
template <std::uint32_t N> struct KnownMoeRowPointers {
    const float* intermediates[N]{};
    const std::uint32_t* routes[N]{};
    const float* route_weights[N]{};
    std::uint32_t* status[N]{};
    float* rawdots[N]{};
    float* accumulation[N]{};
    std::uint16_t* output[N]{};
};
struct KnownMoeRowsDevice : KnownMoeRowPointers<kKnownMoeMaxRows> {};
using KnownMoeRowsHost = KnownMoeRowPointers<kKnownMoeWideRows>;
struct KnownMoeRowsTable {
    const float* const* intermediates{};
    const std::uint32_t* const* routes{};
    const float* const* route_weights{};
    std::uint32_t* const* status{};
    float* const* rawdots{};
    float* const* accumulation{};
    std::uint16_t* const* output{};
};
struct KnownMoeCsrDevice {
    std::uint32_t* header; // union status, touched count, batch count
    std::uint32_t* offsets;
    std::uint32_t* touched;
    std::uint32_t* rows;
    std::uint32_t* slots;
    std::uint32_t* batch_experts;
    std::uint32_t* batch_begins;
};

// The incumbent per-output reduction of eight lane leaves (__shfl_down tree
// over 32 lanes, then ((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7)) in lane 0) with
// the same operand pairs, packing two then four leaves per register in DPP
// bank masks. Result in lane 0; every lane must be active.
#define STRIX_KNOWN_MOE_DPP(out, in, control, banks) \
    asm("v_add_f32_dpp %0, %1, %1 " control " row_mask:0xf bank_mask:" banks : "=v"(out) : "v"(in))
#define STRIX_KNOWN_MOE_DPP_INTO(out, in, control, banks) \
    asm("v_add_f32_dpp %0, %1, %1 " control " row_mask:0xf bank_mask:" banks : "+v"(out) : "v"(in))
__device__ __forceinline__ float known_moe_reduce_leaves(float (&leaf)[8]) {
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        const auto bits = __float_as_uint(leaf[j]);
        leaf[j] += __uint_as_float(STRIX_HIP_EXCHANGE16(bits, bits, false, false));
    }
    float pair[4], quad[2];
    // Step 8: pair[p] lanes 0-7 hold leaf first[p], lanes 8-15 leaf first[p]+2.
    constexpr unsigned first[4] = {0U, 1U, 4U, 5U};
#pragma unroll
    for (unsigned p = 0; p < 4U; ++p) {
        STRIX_KNOWN_MOE_DPP(pair[p], leaf[first[p]], "row_shl:8", "0x3");
        STRIX_KNOWN_MOE_DPP_INTO(pair[p], leaf[first[p] + 2U], "row_shr:8", "0xc");
    }
    // Step 4: banks 0..3 of quad[h] hold leaves 4h..4h+3; then steps 2 and 1.
#pragma unroll
    for (unsigned h = 0; h < 2U; ++h) {
        STRIX_KNOWN_MOE_DPP(quad[h], pair[2U * h], "row_shl:4", "0x5");
        STRIX_KNOWN_MOE_DPP_INTO(quad[h], pair[2U * h + 1U], "row_shr:4", "0xa");
        float step;
        STRIX_KNOWN_MOE_DPP(step, quad[h], "row_shl:2", "0xf");
        STRIX_KNOWN_MOE_DPP(quad[h], step, "row_shl:1", "0xf");
    }
    float sum = quad[0] + quad[1], step;
    STRIX_KNOWN_MOE_DPP(step, sum, "row_shl:8", "0xf");
    STRIX_KNOWN_MOE_DPP(sum, step, "row_shl:4", "0xf");
    return sum;
}
#undef STRIX_KNOWN_MOE_DPP_INTO
#undef STRIX_KNOWN_MOE_DPP

// The Q5_1 down body shared by the staged and the singleton forms: chunks outer, outputs inner, rows innermost.
// Per (row, output) the lane leaves, the x * coefficient expression, the ascending chunk order and the +0 seed are
// one expression tree; the row source (the LDS tile or the row itself) only supplies the eight values per chunk.
// A macro, not a function: the staged expansion is token for token the incumbent loop, so the incumbent kernels keep
// their exact machine code (an inline function form changed their schedule). FENCE_ closes each output: empty for
// the staged forms; the singleton form passes a scheduling barrier so the compiler cannot hoist every chunk's
// decoded coefficients ahead of the arithmetic (a barrier changes the schedule only, never an operand or expression).
#define STRIX_KNOWN_MOE_Q51_DOWN_ROWS(G_, ROWS_, HEADER_, PACKED_, X0_, X1_, FENCE_) \
_Pragma("unroll") \
        for (unsigned k = 0; k < chunks; ++k) { \
            const auto feature = 256U * k + 8U * lane; \
            if (feature >= intermediate_size) continue; \
            float xs[G_][8]; \
_Pragma("unroll") \
            for (unsigned a = 0; a < G_; ++a) if (a < ROWS_) { \
                const float4 x0 = X0_; \
                const float4 x1 = X1_; \
                xs[a][0] = x0.x; xs[a][1] = x0.y; xs[a][2] = x0.z; xs[a][3] = x0.w; \
                xs[a][4] = x1.x; xs[a][5] = x1.y; xs[a][6] = x1.z; xs[a][7] = x1.w; \
            } \
_Pragma("unroll") \
            for (unsigned o = 0; o < Outs; ++o) { \
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(HEADER_[o][k].x & 65535U))); \
                const float m = __half2float(__ushort_as_half(static_cast<unsigned short>(HEADER_[o][k].x >> 16U))); \
                const auto high_bits = (HEADER_[o][k].y >> (8U * quarter)) & 255U; \
                float coefficient[8]; \
_Pragma("unroll") \
                for (unsigned j = 0; j < 8U; ++j) { \
                    const auto byte = ((j < 4U ? PACKED_[o][k].x : PACKED_[o][k].y) >> (8U * (j % 4U))) & 255U; \
                    const auto low = (byte >> shift) & 15U, high = (high_bits >> j) & 1U; \
                    coefficient[j] = d * static_cast<float>(low | (high << 4U)) + m; \
                } \
_Pragma("unroll") \
                for (unsigned a = 0; a < G_; ++a) if (a < ROWS_) \
_Pragma("unroll") \
                    for (unsigned j = 0; j < 8U; ++j) partial[a][o][j] += xs[a][j] * coefficient[j]; \
                FENCE_ \
            } \
        }

// One block per (CSR batch, 8*Outs outputs, group of G batch rows); row groups
// are the fastest grid index so siblings re-reading a slice hit L2. Each wave
// loads its Outs packed Q5_1 rows once, decodes every coefficient once and
// applies it to the G rows staged in LDS. Per row/output the lane leaves,
// x*coefficient expression, chunk order, +0 seed and reduction tree are the
// incumbent slot-parallel kernel's. A failing block (0,0,0) folds every
// projection-stage status into the summary (the incumbent status kernel); the
// success path stores nothing before its loads, so batch metadata stays
// scalar and the staged rows are requested ahead of the weights.
// Singleton (single-read only): a batch of one assignment (moe::routed_window_singleton) is not staged. It runs the
// shared body STRIX_KNOWN_MOE_Q51_DOWN_ROWS with one row whose 8 values per chunk come from the row itself, so the
// block has no LDS copy and no barrier; the values and every expression after them are the staged form's by
// construction. The branch comes before the staged form's shared memory, indices and weight loads, and the path
// computes its own: with shared ones ahead of the branch the decode and the addresses were computed once for both paths
// and kept live in the staged loop (249 VGPR, occupancy 5).
template <unsigned G, unsigned Outs, bool SingleRead = false, bool Singleton = false>
__global__ __launch_bounds__(256) void known_moe_q51_union_down_kernel(KnownMoeRowsDevice view, KnownMoeCsrDevice csr,
    std::uint32_t row_count, std::uint32_t groups, const void* weights,
    std::uint32_t intermediate_size, std::uint32_t hidden_size) {
    static_assert(SingleRead || !Singleton, "the singleton form belongs to the single-read batches");
    const bool publish_failure = blockIdx.x == 0U && blockIdx.y == 0U;
    if constexpr (SingleRead) {
        if (blockIdx.y >= csr.header[2] && !publish_failure) return;
    } else if (!publish_failure) {
        // Dead blocks (batch past the live count, or row group past the batch) return before the status scan; they
        // store nothing either way (moe::routed_window_block_live).
        const auto live = csr.header[2];
        if (blockIdx.y >= live) return;
        if (!moe::routed_window_block_live(blockIdx.y, live,
                csr.batch_begins[blockIdx.y] + (static_cast<std::uint32_t>(blockIdx.x) % groups) * G,
                csr.batch_begins[blockIdx.y + 1U])) return;
    }
    std::uint32_t failure = csr.header[0];
    for (std::uint32_t r = 0; r < row_count; ++r) failure |= *view.status[r];
    if (failure) {
        if (publish_failure && threadIdx.x == 0U) csr.header[0] = failure;
        return;
    }
    if (blockIdx.y >= csr.header[2]) return;
    auto tile = static_cast<std::uint32_t>(blockIdx.x);
    std::uint32_t group = 0;
    if constexpr (!SingleRead) {
        group = (tile % groups) * G;
        tile /= groups;
    }
    const auto batch = [&] {
        if constexpr (SingleRead) return moe::unpack_routed_window_batch(csr.batch_experts[blockIdx.y]);
        else {
            const auto begin = csr.batch_begins[blockIdx.y];
            return moe::RoutedWindowBatch{csr.batch_experts[blockIdx.y], begin, csr.batch_begins[blockIdx.y + 1U] - begin};
        }
    }();
    const auto end = batch.begin + batch.count;
    const auto first_group = batch.begin + group;
    if (first_group >= end) return;
    if constexpr (Singleton) {
        if (moe::routed_window_singleton(batch.count)) {
            // One row, before the staged form's shared memory and indices: the path computes its own (the staged
            // expressions) from an opaque copy of the thread index (same value, no instruction), so no index, address
            // or weight is computed once for both paths and kept live in the staged loop.
            unsigned thread = threadIdx.x;
            asm volatile("" : "+v"(thread));
            const auto lane = thread % 32U;
            const auto first = (tile * 8U + thread / 32U) * Outs;
            constexpr unsigned chunks = 3U;
            const auto blocks_per_row = intermediate_size / 32U, quarter = lane % 4U, shift = quarter >= 2U ? 4U : 0U;
            const auto* base = static_cast<const unsigned char*>(weights);
            uint2 header[Outs][chunks], packed[Outs][chunks];
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
                for (unsigned k = 0; k < chunks; ++k) if (256U * k + 8U * lane < intermediate_size) {
                    const auto* block = base + ((static_cast<std::uint64_t>(batch.expert) * hidden_size + first + o) * blocks_per_row + 8U * k + lane / 4U) * 24U;
                    header[o][k] = *reinterpret_cast<const uint2*>(block);
                    packed[o][k] = *reinterpret_cast<const uint2*>(block + 8U + 8U * (quarter & 1U));
                }
            const float* row = view.intermediates[csr.rows[batch.begin]] +
                static_cast<std::uint64_t>(csr.slots[batch.begin]) * 2U * intermediate_size;
            float partial[1][Outs][8] = {};
            STRIX_KNOWN_MOE_Q51_DOWN_ROWS(1U, 1U, header, packed, *reinterpret_cast<const float4*>(row + feature),
                *reinterpret_cast<const float4*>(row + feature + 4U), __builtin_amdgcn_sched_barrier(0);)
            auto* target = view.rawdots[csr.rows[batch.begin]] + static_cast<std::uint64_t>(csr.slots[batch.begin]) * hidden_size + first;
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) {
                const float sum = known_moe_reduce_leaves(partial[0][o]);
                if (lane == 0U) target[o] = sum;
            }
            return;
        }
    }
    __shared__ __align__(16) float staged[G][768]; // intermediate_size <= 768, admitted by the host
    const auto vector = 4U * static_cast<std::uint32_t>(threadIdx.x);
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    // hidden_size % (8*Outs) == 0 is admitted by the host: no wave leaves before the barrier.
    const auto first = (tile * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U) * Outs;
    constexpr unsigned chunks = 3U;
    const auto blocks_per_row = intermediate_size / 32U, quarter = lane % 4U, shift = quarter >= 2U ? 4U : 0U;
    const auto* base = static_cast<const unsigned char*>(weights);
    uint2 header[Outs][chunks], packed[Outs][chunks];
    const auto load_weights = [&] {
#pragma unroll
        for (unsigned o = 0; o < Outs; ++o)
#pragma unroll
            for (unsigned k = 0; k < chunks; ++k) if (256U * k + 8U * lane < intermediate_size) {
                const auto* block = base + ((static_cast<std::uint64_t>(batch.expert) * hidden_size + first + o) * blocks_per_row + 8U * k + lane / 4U) * 24U;
                header[o][k] = *reinterpret_cast<const uint2*>(block);
                packed[o][k] = *reinterpret_cast<const uint2*>(block + 8U + 8U * (quarter & 1U));
            }
    };
    if constexpr (SingleRead) load_weights();
    auto staged_first = first_group;
    // Singleton form only, no instruction: past the branch above the compiler would know count >= 2 and specialize
    // the staged loop; an opaque start keeps it the incumbent loop.
    if constexpr (Singleton) asm volatile("" : "+s"(staged_first));
#pragma unroll 1
    for (auto begin = staged_first; begin < end; begin += G) {
        const auto count = end - begin;
        float4 row_vector[G];
#pragma unroll
        for (unsigned a = 0; a < G; ++a) if (a < count && vector < intermediate_size)
            row_vector[a] = *reinterpret_cast<const float4*>(view.intermediates[csr.rows[begin + a]] +
                static_cast<std::uint64_t>(csr.slots[begin + a]) * 2U * intermediate_size + vector);
        if constexpr (!SingleRead) load_weights();
#pragma unroll
        for (unsigned a = 0; a < G; ++a) if (a < count && vector < intermediate_size)
            *reinterpret_cast<float4*>(&staged[a][vector]) = row_vector[a];
        __syncthreads();
        float partial[G][Outs][8] = {};
        STRIX_KNOWN_MOE_Q51_DOWN_ROWS(G, count, header, packed, *reinterpret_cast<const float4*>(&staged[a][feature]),
            *reinterpret_cast<const float4*>(&staged[a][feature + 4U]), )
#pragma unroll
        for (unsigned a = 0; a < G; ++a) if (a < count) {
            auto* target = view.rawdots[csr.rows[begin + a]] + static_cast<std::uint64_t>(csr.slots[begin + a]) * hidden_size + first;
#pragma unroll
            for (unsigned o = 0; o < Outs; ++o) {
                const float sum = known_moe_reduce_leaves(partial[a][o]);
                if (lane == 0U) target[o] = sum;
            }
        }
        if constexpr (!SingleRead) break;
        // Every wave must finish reading this activation tile before it is reused.
        if (count > G) __syncthreads();
    }
}

#undef STRIX_KNOWN_MOE_Q51_DOWN_ROWS

#include "moe_core/hip_moe_lockstep_a8.inc"

// Incumbent ordered merge and BF16 finite scan for every row in one launch.
// header[0] already holds every pre-merge status (down kernel block (0,0)).
template <class View = KnownMoeRowsDevice>
__global__ void known_moe_rows_merge_kernel(View view, KnownMoeCsrDevice csr,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k) {
    const auto row = blockIdx.y;
    if (csr.header[0] || *view.status[row]) return;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out >= hidden_size) return;
    for (std::uint32_t slot = 0; slot < top_k; ++slot) if (view.routes[row][slot] >= experts) return;
    float current = 0.0F;
    if constexpr (requires { view.sum(out); }) {
        current = view.sum(row * hidden_size + out);
    } else if constexpr (requires { view.valid(top_k); } || requires { view.dot(row, top_k, 0U, hidden_size, out); }) {
        if constexpr (requires { view.valid(top_k); }) {
            if (!view.valid(top_k)) {
                if (!out) atomicOr(view.status[row], 1U);
                return;
            }
        }
        float dots[16];
#pragma unroll
        for (std::uint32_t slot = 0; slot < 16U; ++slot) if (slot < top_k) {
            if constexpr (requires { view.dot(row, top_k, slot, hidden_size, out); })
                dots[slot] = view.dot(row, top_k, slot, hidden_size, out);
            else dots[slot] = view.rawdots[row][static_cast<std::uint64_t>(slot) * hidden_size + out];
        }
#pragma unroll
        for (std::uint32_t slot = 0; slot < 16U; ++slot) if (slot < top_k) {
            const float weight = view.route_weights[row][slot];
            asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(current) : "s"(weight), "v"(dots[slot]));
        }
    } else {
        current = moe_core::ordered_slot_sum(view.rawdots[row], view.route_weights[row], hidden_size, out, top_k);
    }
    view.accumulation[row][out] = current;
    if ((__float_as_uint(current) & 0x7fffffffU) >= 0x7f7f8000U) atomicOr(view.status[row], 8U);
}
// All-row commit admission, summary status and D1 publication in row order.
// After a route/quantizer failure (bits 1|2|4, nothing projected) the summary
// is the planner's fail-closed form: no touched experts, batches or histograms.
template <class View = KnownMoeRowsDevice>
__global__ void known_moe_rows_commit_kernel(View view, KnownMoeCsrDevice csr,
    std::uint32_t row_count, std::uint32_t hidden_size, std::uint32_t* record) {
    std::uint32_t failure = csr.header[0];
    for (std::uint32_t r = 0; r < row_count; ++r) failure |= *view.status[r];
    if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U) {
        csr.header[0] = failure;
        if (failure & 7U) for (const auto word : {1U, 2U, 4U, 5U}) csr.header[word] = 0U;
        if (failure & 7U) for (std::uint32_t word = 8U; word < 24U; ++word) csr.header[word] = 0U;
        for (std::uint32_t r = 0; r < row_count; ++r)
            merge_deferred_moe_first_error(*reinterpret_cast<DeferredMoeFirstError*>(record), *view.status[r], DeferredMoeDomain::q4k_a8);
    }
    if (failure) return;
    const auto out = blockIdx.x * blockDim.x + threadIdx.x;
    if (out < hidden_size) store_activation(view.output[blockIdx.y] + out, view.accumulation[blockIdx.y][out]);
}

// The MoE combine folded into the commit (STRIX_WINDOW_COMMIT_COMBINE=1): each output element's thread also
// stores shared + routed (the routed value just committed, or the existing one after a failure, as the
// separate combine launch would read it) in the combine's output row. The sum is operand-pinned to
// combine_rows_kernel's v_add_f32 shared, routed (src0 shared), so two NaN operands keep the shared payload
// there too; the commit store and the reload are the commit kernel's BF16 transform.
template <std::uint32_t N> struct KnownMoeCombinePointers {
    const std::uint16_t* shared[N]{};
    std::uint16_t* combined[N]{};
};
struct KnownMoeCombineDevice : KnownMoeCombinePointers<kKnownMoeMaxRows> {};
using KnownMoeCombineHost = KnownMoeCombinePointers<kKnownMoeWideRows>;
struct KnownMoeCombineTable {
    const std::uint16_t* const* shared{};
    std::uint16_t* const* combined{};
};
template <bool Combine, class View = KnownMoeRowsDevice, class CombineView = KnownMoeCombineDevice>
__global__ void known_moe_rows_commit_combine_kernel(View view, KnownMoeCsrDevice csr,
    std::uint32_t row_count, std::uint32_t hidden_size, std::uint32_t* record, CombineView combine) {
    std::uint32_t failure = csr.header[0];
    for (std::uint32_t r = 0; r < row_count; ++r) failure |= *view.status[r];
    if (blockIdx.x == 0U && blockIdx.y == 0U && threadIdx.x == 0U) {
        csr.header[0] = failure;
        if (failure & 7U) for (const auto word : {1U, 2U, 4U, 5U}) csr.header[word] = 0U;
        if (failure & 7U) for (std::uint32_t word = 8U; word < 24U; ++word) csr.header[word] = 0U;
        for (std::uint32_t r = 0; r < row_count; ++r)
            merge_deferred_moe_first_error(*reinterpret_cast<DeferredMoeFirstError*>(record), *view.status[r], DeferredMoeDomain::q4k_a8);
    }
    const auto out = blockIdx.x * blockDim.x + threadIdx.x;
    if (out >= hidden_size) return;
    if (!failure) store_activation(view.output[blockIdx.y] + out, view.accumulation[blockIdx.y][out]);
    if constexpr (Combine) {
        const float shared = load_activation(combine.shared[blockIdx.y] + out), routed = load_activation(view.output[blockIdx.y] + out);
        float sum;
        asm volatile("v_add_f32 %0, %1, %2" : "=v"(sum) : "v"(shared), "v"(routed));
        store_activation(combine.combined[blockIdx.y] + out, sum);
    }
}

struct KnownMoeRowsPrepared {
    // Sized to the call's row count: a 128-row union table on every narrow window would cost ~150 KB of stack.
    std::vector<PreparedMoeExperts> rows;
    std::vector<moe_q4k_a8::Bindings> quantized_bindings;
    std::vector<moe_q4k_a8::DownBindings> a8_down;
    q51_known_rows::Workspace workspace;
    KnownMoeRowsHost device;
    KnownMoeCsrDevice csr{};
    // The by-value kernel table of a union of up to kKnownMoeMaxRows rows.
    KnownMoeRowsDevice narrow(std::uint32_t count) const {
        if (count > kKnownMoeMaxRows) throw std::logic_error("known-window routed rows table exceeds the by-value rows");
        KnownMoeRowsDevice out;
        for (std::uint32_t r = 0; r < count; ++r) {
            out.intermediates[r] = device.intermediates[r]; out.routes[r] = device.routes[r];
            out.route_weights[r] = device.route_weights[r]; out.status[r] = device.status[r]; out.rawdots[r] = device.rawdots[r];
            out.accumulation[r] = device.accumulation[r]; out.output[r] = device.output[r];
        }
        return out;
    }
};
struct KnownMoeRange { std::uintptr_t address; std::uint64_t bytes; };
void known_moe_range(KnownMoeRange r) {
    if (!r.address || !r.bytes || r.bytes > UINTPTR_MAX - r.address)
        throw std::invalid_argument("known-window routed rows owner range is invalid");
}
bool known_moe_overlap(KnownMoeRange a, KnownMoeRange b) {
    return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
}
hipStream_t known_moe_rows_stream() {
    const auto* scope = current_hip_launch_context();
    if (!scope || scope->graph_capture || !scope->stream || scope->stream == hipStreamLegacy ||
        scope->stream == hipStreamPerThread || !scope->deferred_moe_status.arena_base)
        throw std::invalid_argument("known-window routed rows require explicit eager D1 scope");
    // The retained union uses a fixed by-value view table and the owner's
    // persistent D1 arena. Ordinary slot launches remain eager only.
    if (!dist::lockstep::WindowRecording::owns(scope->stream))
        require_q51_slot_eager_stream(scope->stream);
    return scope->stream;
}
// striped_weights: the caller checks the row stripes against every weight tensor once.
KnownMoeRowsPrepared prepare_known_moe_rows(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& extra, bool striped_weights = false,
    std::optional<RoutedTensors>* layer_cache = nullptr) {
    if (config.expansion.active())
        throw std::invalid_argument("MoE expansion does not support grouped A8 expert rows");
    // Other row counts are cohort unions across several windows.
    if (rows.size() != 2U && rows.size() != 4U && rows.size() != 8U &&
        !(moe_core::decode_cohort_union_rows(rows.size(), kKnownMoeWideRows) && known_window_cohort_active() &&
          (config.a8_down_q51 || config.a8_down_q80 || moe_experts_known_window_q51_cohort(config, rows.size()))))
        throw std::invalid_argument("known-window routed rows require R2/R4/R8 or an A8 cohort union (4..128 rows)");
    const auto layout = q51_known_rows::scratch_layout(static_cast<std::uint32_t>(rows.size()),
        config.expert_count, config.top_k);
    validate_config(config);
    if (!config.q4k_a8g32_gate_up || !config.grouped_exact_q51_down || !config.q51_slot_parallel_down ||
        !config.deferred_moe_status || config.activation != HipActivationStorage::bf16)
        throw std::invalid_argument("known-window routed rows require BF16 A8 slot-parallel Q5_1 D1 configuration");
    if (config.intermediate_size % 32U || config.intermediate_size > 768U || config.hidden_size % 64U || config.top_k > q51_known_rows::a8_decode_max_top_k)
        throw std::invalid_argument("known-window routed rows union down geometry is unsupported");
    const bool a8 = config.a8_down_q51 || config.a8_down_q80;
    if (a8 && !config.q4k_a8_quiescence)
        throw std::invalid_argument("known-window A8 routed rows require retained setup completion guard");
    (void)known_moe_rows_stream();
    const auto& first = rows.front();
    if (!first.execution_identity || !first.layer || !first.kernel_id || !first.resources ||
        !first.resources->scratch || !first.arena || !first.resources->model_manifest ||
        !first.resources->model_weights || !first.resources->tensor_access)
        throw std::invalid_argument("known-window routed rows require retained execution resources");
    const auto& memory = *first.resources->scratch;
    validate_execution_memory_binding(first.execution_identity, *first.arena, memory);
    // A cohort window's rows belong to the windows of several sessions; the union workspace
    // belongs to the owner that enqueues it, so only its extent is bound to these rows.
    const bool cohort = known_window_cohort_active();
    if (!extra.owner || !moe::routed_window_workspace_identity_admitted(cohort, extra.memory.execution_identity,
            first.execution_identity) ||
        !extra.memory.allocation_generation || extra.memory.arena_base % 256U || extra.memory.arena_bytes != layout.bytes)
        throw std::invalid_argument("known-window routed rows CSR owner identity/extent differs");
    known_moe_range({extra.memory.arena_base, extra.memory.arena_bytes});
    if (first.reads.size() != 3U || first.writes.size() != 1U || first.temporaries.size() != 1U ||
        first.reads_state != PersistentState::none || first.writes_state != PersistentState::none ||
        first.session_state_layout != first.resources->session_state_layout ||
        first.session_state_memory != first.resources->session_state_memory ||
        *first.kernel_id != kernel_id(ExecutionBindingRequest{}, config))
        throw std::invalid_argument("known-window routed rows selected serial kernel/IO differs");
    validate_model_runtime_binding_unless_scoped(*first.resources->model_manifest, *first.resources->model_weights);
    if (a8) {
        // Same admission as the serial A8 launcher on every layer.
        if (*first.layer >= 48U || first.resources->distributed_stage)
            throw std::invalid_argument("known-window A8 routed rows require canonical unpartitioned model resources");
        moe_q4k_a8::validate_a8_down_content(first.resources->model_weights->model_content_identity);
    }
    KnownMoeRowsPrepared out;
    out.rows.resize(rows.size());
    out.quantized_bindings.resize(rows.size());
    out.a8_down.resize(rows.size());
    std::array<KnownMoeRange, 2U * kKnownMoeWideRows> writes{};
    std::array<KnownMoeRange, 3U * kKnownMoeWideRows> reads{};
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto& row = rows[r];
        // Per session segment (the whole window outside a cohort): one scratch arena, state and
        // lookup owner at consecutive positions.
        const auto& head = rows[known_window_segment_start(rows, r) ? r : r - 1U];
        if (!row.resources || !row.resources->scratch || row.resources->scratch != head.resources->scratch ||
            row.resources->model_manifest != first.resources->model_manifest ||
            row.resources->model_weights != first.resources->model_weights ||
            row.resources->tensor_access != first.resources->tensor_access ||
            row.resources->session_state_layout != first.resources->session_state_layout ||
            row.resources->session_state_memory != head.resources->session_state_memory ||
            row.resources->ple_embedding_lookup != head.resources->ple_embedding_lookup ||
            row.resources->ple_history_hash_contract != head.resources->ple_history_hash_contract ||
            row.resources->ple_prefetch != head.resources->ple_prefetch ||
            row.session_state_layout != first.session_state_layout || row.session_state_memory != head.session_state_memory ||
            row.session_state_memory != row.resources->session_state_memory ||
            (row.memory && row.memory != row.resources->scratch) || row.prepared_tensor_views || row.prepared_arena_views ||
            row.execution_identity != head.execution_identity || row.step_id != first.step_id || row.op != SerialOp::moe_experts ||
            row.layer != first.layer || row.kernel_id != first.kernel_id || row.logical_rows != 1U || row.request_concurrency != 1U ||
            row.reads_state != first.reads_state || row.writes_state != first.writes_state ||
            !known_window_row_position_follows(rows, r) ||
            row.reads.size() != 3U || row.writes.size() != 1U || row.temporaries.size() != 1U ||
            !std::equal(row.reads.begin(), row.reads.end(), first.reads.begin()) ||
            row.writes[0] != first.writes[0] || row.temporaries[0] != first.temporaries[0] || !row.arena)
            throw std::invalid_argument("known-window routed rows source/position/owner differs");
        const auto& row_memory = *row.resources->scratch;
        validate_execution_memory_binding(row.execution_identity, *row.arena, row_memory);
        // The row checks above and the caller's chunk checks bind the same layer,
        // step, access plan and immutable model pair. Stage-local resolution stays per row.
        const bool cacheable = layer_cache && !row.resources->distributed_stage;
        out.rows[r] = prepare_moe_experts(row, const_cast<HipMoeExpertsLauncherConfig*>(&config), false,
            cacheable && *layer_cache ? &**layer_cache : nullptr);
        if (cacheable && !*layer_cache) *layer_cache = out.rows[r].tensors;
        const auto& p = out.rows[r];
        const auto gate_type = p.tensors.gate.manifest->ggml_type, down_type = p.tensors.down.manifest->ggml_type;
        // Float profile: Q4K gate/up + slot-parallel Q5_1 down. A8 profile:
        // Q4K (or Q5K) gate/up + the serial Q5_1/Q8_0 A8G32 down request.
        if (!p.quantized || p.tensors.fused_gate_up || p.tensors.up.manifest->ggml_type != gate_type ||
            (a8 ? !p.quantized->a8_down_request || p.quantized->a8_down_request->weight_type != down_type ||
                  !weight::hip::gsq_rows_gate_ok(gate_type, config.q5k_a8g32_gate_up, moe_q4k_a8::q20_a8_enabled()) :
                  !p.quantized->slot_parallel_q51 || gate_type != 12U || down_type != 7U) ||
            gate_type != out.rows[0].tensors.gate.manifest->ggml_type || down_type != out.rows[0].tensors.down.manifest->ggml_type)
            throw std::invalid_argument("known-window routed rows require the serial Q4K/Q5K A8 gate/up and down formats");
        const std::array views{p.hidden, p.route_indices, p.route_weights, p.output, p.temporary};
        const auto& p0 = out.rows[0];
        const std::array base{p0.hidden, p0.route_indices, p0.route_weights, p0.output, p0.temporary};
        for (unsigned v = 0; v < views.size(); ++v) {
            const auto current = views[v]; known_moe_range({current.address, current.bytes});
            if (current.address < row_memory.arena_base || current.address - row_memory.arena_base > row_memory.arena_bytes ||
                current.bytes > row_memory.arena_bytes - (current.address - row_memory.arena_base) ||
                current.allocation_generation != row_memory.allocation_generation || base[v].bytes > UINT64_MAX - 255U)
                throw std::invalid_argument("known-window routed rows view exceeds retained physical allocation");
            // Validate the retained arena's stride, including explicit per-arena policies.
            const auto tight = (base[v].bytes + 255U) / 256U * 256U;
            const std::array row1{out.rows[r ? 1U : 0U].hidden, out.rows[r ? 1U : 0U].route_indices, out.rows[r ? 1U : 0U].route_weights,
                out.rows[r ? 1U : 0U].output, out.rows[r ? 1U : 0U].temporary};
            const auto stride = r && !cohort ? core::retained_row_stride(
                base[v].address, base[v].bytes, row1[v].address, row1[v].bytes) : tight;
            // Rows of different cohort sessions live in different arenas; every union kernel
            // addresses rows through per-row pointers, so only one session's window keeps the stripe.
            if (current.bytes != base[v].bytes || (!cohort && (stride > (UINTPTR_MAX - base[v].address) / rows.size() ||
                current.address != base[v].address + r * stride)))
                throw std::invalid_argument("known-window routed rows stripe differs from serial allocation");
        }
        const std::array tensor_pairs{p.tensors.gate, p.tensors.up, p.tensors.down};
        for (unsigned t = 0; t < tensor_pairs.size(); ++t) {
            const auto& pair = tensor_pairs[t]; const auto& dims = pair.manifest->dimensions;
            const auto width = t == 2U ? config.intermediate_size : config.hidden_size;
            const auto outputs = t == 2U ? config.hidden_size : config.intermediate_size;
            const auto required = required_weight_bytes(weight_kind(pair.manifest->ggml_type),
                width, outputs, config.expert_count);
            if (pair.manifest->layer != row.layer || dims.size() != 3U || dims[0] != width || dims[1] != outputs ||
                dims[2] != config.expert_count || pair.manifest->byte_size != required || !pair.runtime->allocation_generation ||
                pair.runtime->address % 16U)
                throw std::invalid_argument("known-window routed rows selected tensor metadata differs");
        }
        reads[3U*r] = {p.hidden.address, p.hidden.bytes};
        reads[3U*r+1U] = {p.route_indices.address, p.route_indices.bytes};
        reads[3U*r+2U] = {p.route_weights.address, p.route_weights.bytes};
        writes[2U*r] = {p.output.address, p.output.bytes}; writes[2U*r+1U] = {p.temporary.address, p.temporary.bytes};
        const auto& q = *p.quantized;
        out.quantized_bindings[r]=q.bindings;
        out.device.intermediates[r] = reinterpret_cast<const float*>(q.bindings.output.address);
        out.device.routes[r] = reinterpret_cast<const std::uint32_t*>(p.route_indices.address);
        out.device.route_weights[r] = reinterpret_cast<const float*>(p.route_weights.address);
        out.device.status[r] = reinterpret_cast<std::uint32_t*>(q.bindings.status.address);
        out.device.rawdots[r] = reinterpret_cast<float*>(p.temporary.address + q.layout.rawdots_offset);
        out.device.accumulation[r] = reinterpret_cast<float*>(p.temporary.address + q.layout.accumulation_offset);
        out.device.output[r] = reinterpret_cast<std::uint16_t*>(p.output.address);
        if (a8) out.a8_down[r] = q.a8_down_bindings;
    }
    const auto disjoint = [](KnownMoeRange a, KnownMoeRange b) {
        known_moe_range(a); known_moe_range(b);
        if (known_moe_overlap(a,b)) throw std::invalid_argument("known-window routed rows writable owner aliases storage");
    };
    const KnownMoeRange csr_range{extra.memory.arena_base, extra.memory.arena_bytes};
    for (const auto& row : rows) disjoint(csr_range, {row.resources->scratch->arena_base, row.resources->scratch->arena_bytes});
    const auto& d1 = current_hip_launch_context()->deferred_moe_status;
    disjoint(csr_range, {d1.arena_base, d1.arena_bytes});
    // Sorted sweeps over the row views (a 128-row union has 256 writable and 384 read-only views).
    const auto bytes_of = [](std::span<const KnownMoeRange> ranges) {
        std::vector<moe_q4k_a8::DeviceBytes> out;
        out.reserve(ranges.size());
        for (const auto r : ranges) out.push_back({r.address, r.bytes});
        return out;
    };
    const auto writable = bytes_of(std::span<const KnownMoeRange>(writes.data(), 2U * rows.size()));
    if (!striped_weights) {
        std::vector<moe_q4k_a8::DeviceBytes> weights;
        for (const auto& weight : first.resources->model_weights->tensors) {
            if (!weight.address || !weight.bytes) continue;
            known_moe_range({weight.address, weight.bytes});
            disjoint(csr_range, {weight.address, weight.bytes});
            weights.push_back({weight.address, weight.bytes});
        }
        if (moe_q4k_a8::known_rows::ranges_overlap(writable, weights))
            throw std::invalid_argument("known-window routed rows writable owner aliases storage");
    }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (!known_window_segment_start(rows, r)) continue;
        if (const auto* state = rows[r].resources->session_state_memory) {
            for (const auto s : {KnownMoeRange{state->host_base,state->host_bytes}, KnownMoeRange{state->device_base,state->device_bytes}})
                if (s.bytes) { disjoint(csr_range,s); for (std::size_t w=0;w<2U*rows.size();++w) disjoint(writes[w],s); }
        }
    }
    for (std::size_t w = 0; w < 2U*rows.size(); ++w) disjoint(writes[w], {d1.arena_base,d1.arena_bytes});
    // Every read view is range-checked as the former pairwise disjoint() did (null, empty or wrapping views refused).
    for (std::size_t r = 0; r < 3U * rows.size(); ++r) known_moe_range(reads[r]);
    if (moe_q4k_a8::known_rows::ranges_overlap(writable, bytes_of(std::span<const KnownMoeRange>(reads.data(), 3U * rows.size()))) ||
        moe_q4k_a8::known_rows::ranges_alias(writable))
        throw std::invalid_argument("known-window routed rows writable owner aliases storage");
    const auto ptr = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(extra.memory.arena_base+offset); };
    out.csr = {ptr(layout.header),ptr(layout.offsets),ptr(layout.touched),ptr(layout.rows),ptr(layout.slots),
        ptr(layout.batch_experts),ptr(layout.batch_begins)};
    out.workspace=extra;
    moe_q4k_a8::known_rows::preflight(out.rows[0].quantized->request,
        std::span<const moe_q4k_a8::Bindings>(out.quantized_bindings.data(),rows.size()),extra,hip_execution_stream());
    return out;
}

// active (0 = every row): rows from active on stay out of the expert union and are not merged, so their
// routed output is zero (shared expert only); the caller never accepts them.
void known_moe_rows_enqueue(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const KnownMoeRowsPrepared& p,
    const KnownMoeCombineHost* combine = nullptr, const std::function<void()>* before_commit = nullptr,
    std::uint32_t active = 0) {
    const auto stream = hip_execution_stream();
    const auto count = static_cast<std::uint32_t>(rows.size());
    if (!active) active = count;
    if (active > count) throw std::invalid_argument("known-window routed rows active count exceeds the window");
    check_hip(hipPeekAtLastError(), "known-window routed rows stale error");
    moe_q4k_a8::known_rows::WindowRows window;
    for (unsigned r = 0; r < count; ++r) {
        const auto& q = *p.rows[r].quantized;
        window.route_weights[r] = {p.rows[r].route_weights.address, p.rows[r].route_weights.bytes};
        window.clear[r] = {reinterpret_cast<std::uintptr_t>(p.device.accumulation[r]), q.layout.accumulation_bytes};
        if (q.a8_down_request) {
            const auto& d = p.a8_down[r];
            window.down_codes[r] = d.codes; window.down_deltas[r] = d.deltas; window.down_sums[r] = d.sums; window.rawdots[r] = d.rawdots;
        }
    }
    const auto& first = *p.rows[0].quantized;
    if (first.a8_down_request) { window.down_type = first.a8_down_request->weight_type; window.down_weights = p.a8_down[0].weights; }
    // Opt-in (STRIX_MOE_WINDOW_SINGLE_READ=1) for admitted 8/16/32-row float windows until it is qualified on this
    // tree (device identity, then timing); off keeps the G2 grid. Lockstep pairs keep their own local-batch path.
    auto* pair = dist::lockstep::ExecutionScope::checked(stream);
    static const bool single_read = envcfg::flag("STRIX_MOE_WINDOW_SINGLE_READ", false);
    window.single_read = !pair && single_read && first.request.gate_type == 12U && first.request.up_type == 12U &&
        moe::routed_window_single_read_supported(count, !first.a8_down_request, moe_q4k_a8::wmma_window_enabled());
    // Opt-in (STRIX_MOE_WINDOW_SINGLETON=1) until the device identity and timing receipt: single-read batches of one
    // assignment read their row directly (no staged copy, no barrier), same bits.
    static const bool singleton = envcfg::flag("STRIX_MOE_WINDOW_SINGLETON", false);
    window.singleton_direct = window.single_read && singleton;
    std::optional<quantized_pair::Visit> visit;
    if (pair) {
        if (count > 8U || first.a8_down_request || first.request.gate_type != 12U || first.request.up_type != 12U)
            throw std::invalid_argument("lockstep A8 union requires Q4_K gate/up and float Q5_1 down");
        visit.emplace(pair->routed, config, p.narrow(count), active, stream);
        window.local_batches = [&](const auto& all) { return visit->select(all); };
    }

    moe_q4k_a8::known_rows::enqueue_window(first.request,
        std::span<const moe_q4k_a8::Bindings>(p.quantized_bindings.data(), count), p.workspace, window, stream, active);
    const auto weights = reinterpret_cast<const void*>(p.rows[0].tensors.down.runtime->address);
    const bool wide = count > kKnownMoeMaxRows;
    if (!first.a8_down_request) {
    // Float profile: windows only (a cohort union, so every wide one, is A8).
    if (wide) throw std::invalid_argument("known-window routed rows float profile takes at most 32 rows");
    constexpr unsigned down_group = 2U, down_outputs = 4U;
    // The prologue caps float CSR batches at active, including repeated slots.
    // Keep checking status for every physical row, including padding.
    const auto groups = (active + down_group - 1U) / down_group;
    if (window.singleton_direct) {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_q51_union_down_kernel<down_group, down_outputs, true, true>),
            dim3(config.hidden_size / (8U * down_outputs), active * config.top_k), dim3(256), 0, stream,
            p.narrow(count), p.csr, count, 1U, weights, config.intermediate_size, config.hidden_size);
    } else if (window.single_read) {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_q51_union_down_kernel<down_group, down_outputs, true>),
            dim3(config.hidden_size / (8U * down_outputs), active * config.top_k), dim3(256), 0, stream,
            p.narrow(count), p.csr, count, 1U, weights, config.intermediate_size, config.hidden_size);
    } else {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_q51_union_down_kernel<down_group, down_outputs>),
            dim3(config.hidden_size / (8U * down_outputs) * groups, active * config.top_k / (visit ? 2U : 1U)),
            dim3(256), 0, stream, p.narrow(count), visit ? visit->local : p.csr, count, groups,
            weights, config.intermediate_size, config.hidden_size);
    }
    check_hip(hipGetLastError(), "known-window routed rows shared-decode Q5_1 down");
    }
    const auto finish = [&]<class View, class CombineView>(const View& view, const CombineView* combined) {
        const auto merge = [&]<class Source>(const Source& source) {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_rows_merge_kernel<Source>),
                dim3((config.hidden_size + 255U) / 256U, active), dim3(256), 0, stream,
                source, p.csr, config.hidden_size, config.expert_count, config.top_k);
            check_hip(hipGetLastError(), "known-window routed rows ordered merge");
        };
        if (visit) visit->exchange(merge);
        else merge(view);
        if (combined) {
            if (before_commit && *before_commit) (*before_commit)();
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_rows_commit_combine_kernel<true, View, CombineView>),
                dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0,
                stream, view, p.csr, count, config.hidden_size, hip_deferred_moe_status(), *combined);
            check_hip(hipGetLastError(), "known-window routed rows output commit + MoE combine");
        } else {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_rows_commit_kernel<View>), dim3((config.hidden_size + 255U) / 256U, count),
                dim3(256), 0, stream, view, p.csr, count, config.hidden_size, hip_deferred_moe_status());
            check_hip(hipGetLastError(), "known-window routed rows output commit");
        }
    };
    if (!wide) {
        KnownMoeCombineDevice narrow_combine{};
        if (combine)
            for (std::uint32_t r = 0; r < count; ++r) { narrow_combine.shared[r] = combine->shared[r]; narrow_combine.combined[r] = combine->combined[r]; }
        finish(p.narrow(count), combine ? &narrow_combine : nullptr);
    } else {
        // The launcher's columns of the union workspace table (the window's own columns precede them).
        namespace kr = moe_q4k_a8::known_rows;
        const auto layout = q51_known_rows::scratch_layout(count, config.expert_count, config.top_k);
        if (!layout.tables) throw std::logic_error("known-window wide routed rows have no row table region");
        constexpr std::uint32_t columns = 9U;
        static_assert(kr::column_launcher + columns <= q51_known_rows::row_table_columns);
        std::vector<std::uint64_t> host(static_cast<std::size_t>(columns) * count);
        const auto put = [&](std::uint32_t c, std::uint32_t r, const void* pointer) {
            host[static_cast<std::size_t>(c) * count + r] = reinterpret_cast<std::uintptr_t>(pointer);
        };
        for (std::uint32_t r = 0; r < count; ++r) {
            put(0U, r, p.device.intermediates[r]); put(1U, r, p.device.routes[r]); put(2U, r, p.device.route_weights[r]);
            put(3U, r, p.device.status[r]); put(4U, r, p.device.rawdots[r]); put(5U, r, p.device.accumulation[r]);
            put(6U, r, p.device.output[r]);
            if (combine) { put(7U, r, combine->shared[r]); put(8U, r, combine->combined[r]); }
        }
        const auto base = p.workspace.memory.arena_base + layout.tables + static_cast<std::uint64_t>(kr::column_launcher) * count * 8U;
        kr::upload_row_table(base, host.data(), host.size() * sizeof(std::uint64_t), stream);
        const auto column = [&]<class T>(std::uint32_t c) { return reinterpret_cast<T* const*>(base + static_cast<std::uint64_t>(c) * count * 8U); };
        const KnownMoeRowsTable table{column.template operator()<const float>(0U), column.template operator()<const std::uint32_t>(1U),
            column.template operator()<const float>(2U), column.template operator()<std::uint32_t>(3U), column.template operator()<float>(4U),
            column.template operator()<float>(5U), column.template operator()<std::uint16_t>(6U)};
        const KnownMoeCombineTable combine_table{column.template operator()<const std::uint16_t>(7U), column.template operator()<std::uint16_t>(8U)};
        finish(table, combine ? &combine_table : nullptr);
    }
    if (config.q4k_a8_stats) {
        auto& stats = *config.q4k_a8_stats;
        if (config.batched_slot_activation) {
            stats.batched_activation_launches.fetch_add(count, std::memory_order_relaxed);
            stats.batched_activation_slots.fetch_add(count * config.top_k, std::memory_order_relaxed);
        }
        stats.quantized_submissions.fetch_add(count, std::memory_order_relaxed);
        if (first.a8_down_request) {
            (first.a8_down_request->weight_type == 7U ? stats.a8_down_q51_submissions : stats.a8_down_q80_submissions)
                .fetch_add(count, std::memory_order_relaxed);
            if (first.request.gate_type == 13U) stats.q5k_a8_gate_up_submissions.fetch_add(count, std::memory_order_relaxed);
        } else {
            stats.grouped_q51_submissions.fetch_add(count, std::memory_order_relaxed);
            stats.slot_parallel_q51_submissions.fetch_add(count, std::memory_order_relaxed);
        }
    }
}

// Known-prompt prefill over T strided rows (A8 profile).
using moe_q4k_a8::known_rows::StridedRows;
struct KnownMoePrefillDevice {
    StridedRows<const std::uint32_t> routes;
    StridedRows<const float> route_weights;
    StridedRows<std::uint32_t> status;
    StridedRows<float> rawdots, accumulation;
    StridedRows<std::uint16_t> output;
};
template <class T> __device__ __forceinline__ T* known_moe_prefill_row(StridedRows<T> v, std::uint32_t r) {
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(v.base) + static_cast<std::uint64_t>(r) * v.stride);
}
// known_moe_rows_merge_kernel per strided row. header[0] already holds every
// row status of the projection stages; a nonfinite sum also lands there.
__global__ void known_moe_prefill_merge_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k) {
    const auto row = blockIdx.y;
    auto* status = known_moe_prefill_row(view.status, row);
    if (header[0] || *status) return;
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out >= hidden_size) return;
    const auto* routes = known_moe_prefill_row(view.routes, row);
    for (std::uint32_t slot = 0; slot < top_k; ++slot) if (routes[slot] >= experts) return;
    const auto* rawdots = known_moe_prefill_row(view.rawdots, row);
    const auto* route_weights = known_moe_prefill_row(view.route_weights, row);
    const float current = moe_core::ordered_slot_sum(rawdots, route_weights, hidden_size, out, top_k);
    known_moe_prefill_row(view.accumulation, row)[out] = current;
    if ((__float_as_uint(current) & 0x7fffffffU) >= 0x7f7f8000U) { atomicOr(status, 8U); atomicOr(header, 8U); }
}
// qpf2k/moe-mi (STRIX_QPF2K_MOE_ROUTE bit 8): known_moe_prefill_merge_kernel when the routed prologue did not zero the
// accumulation view: the same kernel, plus a zero store on each path where the base returns without a store (the zero the
// prologue would have left there; the prologue clears exactly hidden words per row). Successful rows: identical.
#include "hip_moe_route_bf16.inc"
#include "hip_moe_prefill_commit.inc"
__global__ void known_moe_prefill_merge_kernel_z(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k) {
    moe_prefill_merge_z_body(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); });
}
// GSQ FP16 down with the BF16 slot image (route BF16, FAST): the same scalar chain over the BF16-widened dots.
__global__ void known_moe_prefill_merge_bf16_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k) {
    moe_prefill_merge_z_body<false, false, true>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); });
}
__global__ void known_moe_prefill_commit_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t row_count, std::uint32_t hidden_size, std::uint32_t* record) {
    moe_prefill_commit_body(view, header, row_count, hidden_size, record, blockIdx.x, blockIdx.y,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); },
        [](auto* p, float v) { store_activation(p, v); });
}
// MC entry points only: base wrappers above inline the original statement order.
template <bool Acc>
__global__ void known_moe_prefill_merge_commit_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    moe_prefill_merge_z_body<true, Acc>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); }, unsafe);
}
template <bool Acc>
__global__ void known_moe_prefill_merge_commit_vec4_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    moe_prefill_merge_z_body_vec4<Acc>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); }, unsafe);
}
// STRIX_PREFILL_MOE_MERGE_VEC (default on; "0", the baseline, STRIX_QPF2K_DEFAULTS=0 or a GSQ model turn it off): the MC
// merge with four outputs per thread when every row view is aligned for 16-byte FP32 / 8-byte BF16 vectors.
bool prefill_merge_vec4(const KnownMoePrefillDevice& d, std::uint32_t hidden_size, bool gsq) {
    static const bool enabled = qpf2k::long_context_item_enabled("STRIX_PREFILL_MOE_MERGE_VEC", false);
    if (!enabled || gsq || hidden_size % 4U) return false;
    const auto aligned = [](const auto& v, std::uint64_t a) { return reinterpret_cast<std::uintptr_t>(v.base) % a == 0U && v.stride % a == 0U; };
    return aligned(d.rawdots, 16U) && aligned(d.accumulation, 16U) && aligned(d.output, 8U);
}
__global__ void known_moe_prefill_merge_commit_bf16_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    moe_prefill_merge_z_body<true, false, true>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); }, unsafe);
}
__global__ void known_moe_prefill_merge_commit_vec4_bf16_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    moe_prefill_merge_z_body_vec4<false, true>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); }, unsafe);
}
__global__ void known_moe_prefill_merge_commit_i8_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    moe_prefill_merge_z_body<true, false, true, true>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); }, unsafe);
}
__global__ void known_moe_prefill_merge_commit_vec4_i8_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    moe_prefill_merge_z_body_vec4<false, true, true>(view, header, hidden_size, experts, top_k,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); }, unsafe);
}
// RoutePrune merge+commit (MC mode 1): the kernels above with zero-weight slots skipped.
template <bool Vec4, bool RouteBF16, bool RouteI8>
__global__ void known_moe_prefill_merge_commit_pruned_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k, const unsigned* unsafe) {
    const auto row_at = [](auto v, unsigned r) { return known_moe_prefill_row(v, r); };
    if constexpr (Vec4) moe_prefill_merge_z_body_vec4<false, RouteBF16, RouteI8, true>(view, header, hidden_size, experts, top_k, row_at, unsafe);
    else moe_prefill_merge_z_body<true, false, RouteBF16, RouteI8, true>(view, header, hidden_size, experts, top_k, row_at, unsafe);
}
template <unsigned CTAs>
__global__ void known_moe_prefill_finish_kernel(KnownMoePrefillDevice view, std::uint32_t* header,
    std::uint32_t row_count, std::uint32_t hidden, std::uint32_t* record, const unsigned* unsafe) {
    moe_prefill_finish_body<CTAs>(view, header, row_count, hidden, record, unsafe,
        [](auto v, unsigned r) { return known_moe_prefill_row(v, r); },
        [](auto* p, float v) { store_activation(p, v); });
}
// STRIX_QPF2K_MOE_MC: 0/unset base merge + commit, 1 merge+commit (decoder default), 2 also writes the accumulation.
unsigned prefill_merge_commit(bool gsq) {
    static const unsigned mode = [] {
        const char* v = ::strix::qpf2k::raw("STRIX_QPF2K_MOE_MC");
        const unsigned m = v && (v[0] == '1' || v[0] == '2') && v[1] == '\0' ? static_cast<unsigned>(v[0] - '0') : 0U;
        return m;
    }();
    return qpf2k::suppressed(qpf2k::Item::moe_mc, gsq) ? 0U : mode;
}
// Retained allocations (never freed, so queued work never sees a released word). Different devices/explicit streams
// never share admission state; reuse on one stream is ordered through finish before the next prologue. The mutex only
// guards lookup/allocation: calls on one stream must be submitted serially (the prefill scheduler contract; graph
// capture and per-thread/default streams are rejected before this point).
unsigned* prefill_admission_word(hipStream_t stream) {
    struct Word { int device; hipStream_t stream; unsigned* ptr; };
    static std::mutex mutex;
    static std::vector<Word> words;
    int device=0; check_hip(hipGetDevice(&device), "MC admission device");
    const std::lock_guard<std::mutex> lock(mutex);
    for (const auto& w : words) if (w.device==device && w.stream==stream) return w.ptr;
    void* ptr=nullptr; check_hip(hipMalloc(&ptr, sizeof(unsigned)), "MC admission allocation");
    words.push_back({device,stream,static_cast<unsigned*>(ptr)});
    return static_cast<unsigned*>(ptr);
}
struct KnownMoePrefillPrepared {
    std::shared_ptr<const qwen_moe_prepared::Model> direct_b;
    moe_q4k_a8::known_rows::DirectBOperands direct;
    moe_q4k_a8::Request request;
    moe_q4k_a8::known_rows::PrefillRows rows;
    KnownMoePrefillDevice device;
    std::uint32_t clear_words = 0, down_type = 0;
    const unsigned char *gate = nullptr, *up = nullptr, *down = nullptr;
    const ModelRuntimeBinding* model = nullptr;  // the resident weights of the rows (W4A4 expert images)
};
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
// The integer W4A4 body of a routed prefill step: one decision of the shared expert GEMM table (format x backend x
// regime, explicit override) plus the resident image of the layer; anything missing keeps the incumbent (decline recorded).
static const moe_core::grouped_iu4_g64::LayerImage* routed_w4a4_image(const HipMoeExpertsLauncherConfig& config,
    const ModelRuntimeBinding* model, const unsigned char* gate, const unsigned char* up, const unsigned char* down,
    unsigned experts, unsigned hidden, unsigned intermediate, unsigned rows, const char* incumbent) {
    namespace g = moe_core::expert_gemm;
    if (!config.prompt_moe_w4a4) return nullptr;
    const auto caps = lowprec::capabilities(lowprec::device_for_gfx(hip::arch::detail::current_device_caps().arch));
    const auto body = g::select(g::ExpertWeights::gguf_kquant, caps, rows, g::Tier::fast, g::Override::w4a4);
    const auto* images = model ? model->moe_w4a4.get() : nullptr;
    const auto* image = body == g::Body::grouped_iu4a4 && images
        ? images->find(reinterpret_cast<std::uintptr_t>(gate), reinterpret_cast<std::uintptr_t>(up),
              reinterpret_cast<std::uintptr_t>(down), experts, hidden, intermediate) : nullptr;
    if (!image)
        profile::record_decline({std::string(g::kOverrideEnv), "w4a4", incumbent, profile::DeclineOrigin::backend, "",
                                 std::string("phase=prefill ") + (body != g::Body::grouped_iu4a4 ? "no table row for this backend / row count" :
                                     !images ? "no W4A4 image loaded" : "no image of this layer")},
                                std::cerr);
    return image;
}
#endif
KnownMoePrefillPrepared prepare_known_moe_prefill(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window,
    const q51_known_rows::Workspace& prefill, bool shared_admission = true) {
    const auto count = static_cast<std::uint32_t>(rows.size());
    if (count < 16U || count % 8U || count > q51_known_rows::prefill_max_rows)
        throw std::invalid_argument("known prefill routed rows require T in [16, " + std::to_string(q51_known_rows::prefill_max_rows) +
            "], a multiple of 8");
    if (!config.a8_down_q51 && !config.a8_down_q80)
        throw std::invalid_argument("known prefill routed rows require the A8 down profile");
    // Every view a kernel touches, per row; checked to be row 0 plus r * stride.
    enum View : unsigned { input, routes, route_weights, codes, deltas, sums, status, intermediates, accumulation,
        down_codes, down_deltas, down_sums, rawdots, output, temporary, view_count };
    std::vector<std::array<std::uintptr_t, view_count>> address(count);
    std::array<std::uint64_t, view_count> extent{};
    KnownMoePrefillPrepared out;
    // Interior chunks share the window admission of the first chunk (STRIX_PREFILL_MOE_SHARED_ADMISSION=0
    // admits every chunk): each row is checked to be the same step, source and serial IO as row 0,
    // its five arena views are resolved and checked like the admission does, and its derived views
    // (codes, deltas, sums, status, intermediates, accumulation, A8 down image, raw dots) are row 0's
    // offsets inside its own temporary. The first and last chunks keep the full admission, every view
    // is then checked row-striped below, and the striped writes are checked against the striped reads.
    static const bool shared_env = strix::envcfg::flag("STRIX_PREFILL_MOE_SHARED_ADMISSION", true);
    const bool shared = shared_admission && shared_env;
    enum Derived : unsigned { d_codes, d_deltas, d_sums, d_status, d_intermediates, d_accumulation,
        d_down_codes, d_down_deltas, d_down_sums, d_rawdots, derived_count };
    std::array<std::uint64_t, derived_count> derived_offset{};
    const auto& root = rows.front();
    if (!root.resources || !root.resources->scratch || !root.resources->model_manifest || !root.resources->model_weights)
        throw std::invalid_argument("known prefill routed rows require retained model and scratch");
    const auto& manifest = *root.resources->model_manifest;
    const auto& weights = *root.resources->model_weights;
    std::optional<ValidatedModelBindingScope> local_scope;
    if (!ValidatedModelBindingScope::covers(manifest, weights)) local_scope.emplace(manifest, weights);
    // Launch-local only. No tensor pointer survives a layer launch or a binding reload.
    std::optional<RoutedTensors> layer_cache;
    const auto& memory0 = *root.resources->scratch;
    // Segmented prefill (inside a cohort scope): consecutive rows of one session form a segment over that
    // session's own resources and positions; every segment uses the same block arena (memory0).
    std::vector<std::uint32_t> segment_head(count);
    for (std::uint32_t r = 0; r < count; ++r) segment_head[r] = known_window_segment_start(rows, r) ? r : segment_head[r - 1U];
    // Row views of the compiled prefill arena list the same unique uses in the same order:
    // each row's allocation indices are the previous row's (hinted lookup, no arena search).
    std::array<std::size_t, 5> hint{};
    const auto own_views = [&](std::uint32_t r) {
        const auto& row = rows[r]; const auto& first = rows.front(); const auto& head = rows[segment_head[r]];
        if (!row.resources || row.resources != head.resources || row.resources->scratch != &memory0 ||
            row.resources->model_manifest != &manifest || row.resources->model_weights != &weights ||
            row.resources->tensor_access != first.resources->tensor_access ||
            (row.memory && row.memory != row.resources->scratch) || row.prepared_tensor_views || row.prepared_arena_views ||
            row.session_state_layout != first.session_state_layout || row.session_state_memory != head.session_state_memory ||
            row.execution_identity != first.execution_identity || row.step_id != first.step_id || row.op != SerialOp::moe_experts ||
            row.layer != first.layer || row.kernel_id != first.kernel_id || row.logical_rows != 1U || row.request_concurrency != 1U ||
            row.reads_state != first.reads_state || row.writes_state != first.writes_state ||
            row.position != head.position + (r - segment_head[r]) || row.reads.size() != 3U || row.writes.size() != 1U || row.temporaries.size() != 1U ||
            !std::equal(row.reads.begin(), row.reads.end(), first.reads.begin()) ||
            row.writes[0] != first.writes[0] || row.temporaries[0] != first.temporaries[0] || !row.arena)
            throw std::invalid_argument("known prefill routed rows source/position/owner differs");
        validate_execution_memory_binding(row.execution_identity, *row.arena, memory0);
        const std::array base{resolve_dispatch_read_hinted(row, 0, hint[0]), resolve_dispatch_read_hinted(row, 1, hint[1]),
            resolve_dispatch_read_hinted(row, 2, hint[2]), resolve_dispatch_write_hinted(row, 0, hint[3]), resolve_dispatch_temporary_hinted(row, 0, hint[4])};
        const std::array index{input, routes, route_weights, output, temporary};
        for (unsigned v = 0; v < base.size(); ++v) {
            const auto& current = base[v]; known_moe_range({current.address, current.bytes});
            if (current.address < memory0.arena_base || current.address - memory0.arena_base > memory0.arena_bytes ||
                current.bytes > memory0.arena_bytes - (current.address - memory0.arena_base) ||
                current.allocation_generation != memory0.allocation_generation || current.bytes != extent[index[v]])
                throw std::invalid_argument("known prefill routed row view exceeds retained physical allocation");
            address[r][index[v]] = current.address;
        }
        const std::array derived{codes, deltas, sums, status, intermediates, accumulation, down_codes, down_deltas, down_sums, rawdots};
        for (unsigned d = 0; d < derived_count; ++d) address[r][derived[d]] = base[4].address + derived_offset[d];
    };
    for (std::uint32_t chunk = 0; chunk < count; chunk += 8U) {
        if (shared && chunk && chunk + 8U < count) {
            if (!known_window_row_position_follows(rows, chunk))
                throw std::invalid_argument("known prefill routed rows positions are not consecutive");
            for (std::uint32_t i = 0; i < 8U; ++i) own_views(chunk + i);
            continue;
        }
        // Window admission of each 8-row chunk (positions consecutive inside the chunk).
        const auto& start = rows[chunk];
        if (!start.resources || start.resources->model_manifest != &manifest || start.resources->model_weights != &weights ||
            start.resources->tensor_access != root.resources->tensor_access || start.layer != root.layer || start.step_id != root.step_id)
            throw std::invalid_argument("known prefill routed rows tensor source differs across chunks");
        const auto p = prepare_known_moe_rows(rows.subspan(chunk, 8U), config, window, true, &layer_cache);
        if (chunk && !known_window_row_position_follows(rows, chunk))
            throw std::invalid_argument("known prefill routed rows positions are not consecutive");
        for (std::uint32_t i = 0; i < 8U; ++i) {
            const auto& e = p.rows[i];
            const auto& q = *e.quantized;
            const auto& b = p.quantized_bindings[i];
            const auto& d = p.a8_down[i];
            if (!q.a8_down_request || d.rawdots.address != reinterpret_cast<std::uintptr_t>(p.device.rawdots[i]))
                throw std::invalid_argument("known prefill routed rows require the A8 down image");
            const std::array<moe_q4k_a8::DeviceBytes, view_count> views{
                moe_q4k_a8::DeviceBytes{e.hidden.address, e.hidden.bytes}, {e.route_indices.address, e.route_indices.bytes},
                {e.route_weights.address, e.route_weights.bytes}, b.codes, b.deltas, b.sums, b.status, b.output,
                {reinterpret_cast<std::uintptr_t>(p.device.accumulation[i]), q.layout.accumulation_bytes},
                d.codes, d.deltas, d.sums, d.rawdots, {e.output.address, e.output.bytes},
                {e.temporary.address, e.temporary.bytes}};
            for (unsigned v = 0; v < view_count; ++v) {
                if (chunk + i && views[v].bytes != extent[v])
                    throw std::invalid_argument("known prefill routed rows view extent differs across rows");
                extent[v] = views[v].bytes; address[chunk + i][v] = views[v].address;
            }
        }
        if (!chunk) {
            // Row 0's derived views as offsets inside its own temporary (the layout is per step).
            const std::array derived{codes, deltas, sums, status, intermediates, accumulation, down_codes, down_deltas, down_sums, rawdots};
            const auto temp = address[0][temporary];
            for (unsigned d = 0; d < derived_count; ++d) {
                const auto at = address[0][derived[d]];
                if (at < temp || at - temp > extent[temporary] || extent[derived[d]] > extent[temporary] - (at - temp))
                    throw std::invalid_argument("known prefill routed row derived view lies outside its temporary");
                derived_offset[d] = at - temp;
            }
            const auto& q = *p.rows[0].quantized;
            out.request = q.request;
            out.clear_words = static_cast<std::uint32_t>(q.layout.accumulation_bytes / 4U);
            out.down_type = q.a8_down_request->weight_type;
            out.gate = reinterpret_cast<const unsigned char*>(p.quantized_bindings[0].gate.address);
            out.up = reinterpret_cast<const unsigned char*>(p.quantized_bindings[0].up.address);
            out.down = reinterpret_cast<const unsigned char*>(p.a8_down[0].weights.address);
        } else if (p.quantized_bindings[0].gate.address != reinterpret_cast<std::uintptr_t>(out.gate) ||
            p.quantized_bindings[0].up.address != reinterpret_cast<std::uintptr_t>(out.up) ||
            p.a8_down[0].weights.address != reinterpret_cast<std::uintptr_t>(out.down) ||
            p.rows[0].quantized->request.gate_type != out.request.gate_type ||
            p.rows[0].quantized->a8_down_request->weight_type != out.down_type)
            throw std::invalid_argument("known prefill routed rows weights differ across chunks");
    }
    std::array<std::uint64_t, view_count> stride{};
    for (unsigned v = 0; v < view_count; ++v) {
        stride[v] = address[1][v] - address[0][v];
        if (address[1][v] <= address[0][v] || stride[v] < extent[v])
            throw std::invalid_argument("known prefill routed rows views are not row-striped");
        for (std::uint32_t r = 0; r < count; ++r)
            if (address[r][v] != address[0][v] + static_cast<std::uint64_t>(r) * stride[v])
                throw std::invalid_argument("known prefill routed rows view stride differs");
    }
    if (shared && count > 16U) {
        // Shared rows skipped the per-chunk cross-view checks: the striped writes (output, temporary)
        // must not meet each other or any striped read (input, routes, route weights); interleaved
        // stripes fall back to the per-chunk admission.
        const auto range = [&](View v) { return KnownMoeRange{address[0][v], (count - 1U) * stride[v] + extent[v]}; };
        const std::array<KnownMoeRange, 2> written{range(output), range(temporary)};
        bool apart = !known_moe_overlap(written[0], written[1]);
        for (const auto& w : written)
            for (const auto read : {range(input), range(routes), range(route_weights)}) apart = apart && !known_moe_overlap(w, read);
        if (!apart) return prepare_known_moe_prefill(rows, config, window, prefill, false);
    }
    const auto layout = q51_known_rows::scratch_layout(count, config.expert_count, config.top_k, true);
    const auto& first = rows.front();
    const auto& memory = *first.resources->scratch;
    if (!prefill.owner || prefill.memory.execution_identity != first.execution_identity ||
        !prefill.memory.allocation_generation || prefill.memory.arena_base % 256U ||
        prefill.memory.arena_bytes != layout.bytes || prefill.memory.arena_bytes > UINTPTR_MAX - prefill.memory.arena_base)
        throw std::invalid_argument("known prefill routed rows CSR owner identity/extent differs");
    const KnownMoeRange csr_range{prefill.memory.arena_base, prefill.memory.arena_bytes};
    const auto disjoint = [&](KnownMoeRange other) {
        if (other.bytes && known_moe_overlap(csr_range, other))
            throw std::invalid_argument("known prefill routed rows CSR aliases storage");
    };
    disjoint({memory.arena_base, memory.arena_bytes});
    disjoint({window.memory.arena_base, window.memory.arena_bytes});
    const auto& d1 = current_hip_launch_context()->deferred_moe_status;
    disjoint({d1.arena_base, d1.arena_bytes});
    // The chunks skipped their weight scan: the writable stripes (BF16 output and the
    // temporary holding every other written view) of all T rows against each tensor.
    const std::array<KnownMoeRange, 2> stripes{
        KnownMoeRange{address[0][output], (count - 1U) * stride[output] + extent[output]},
        KnownMoeRange{address[0][temporary], (count - 1U) * stride[temporary] + extent[temporary]}};
    const KnownMoeRange window_csr{window.memory.arena_base, window.memory.arena_bytes};
    const auto aliases_weight = [&](KnownMoeRange range) {
        return ValidatedModelBindingScope::overlaps_weights(manifest, weights, range.address, range.bytes);
    };
    if (aliases_weight(csr_range)) throw std::invalid_argument("known prefill routed rows CSR aliases storage");
    if (aliases_weight(window_csr)) throw std::invalid_argument("known prefill routed rows window CSR aliases weights");
    for (const auto& stripe : stripes) if (aliases_weight(stripe))
        throw std::invalid_argument("known prefill routed rows writable stripe aliases weights");
    if (const auto* state = first.resources->session_state_memory) {
        disjoint({state->host_base, state->host_bytes}); disjoint({state->device_base, state->device_bytes});
    }
    const auto strided = [&]<class T>(View v) { return StridedRows<T>{reinterpret_cast<T*>(address[0][v]), stride[v]}; };
    auto& r = out.rows;
    r.input = strided.template operator()<const void>(input);
    r.routes = strided.template operator()<const unsigned>(routes);
    r.route_weights = strided.template operator()<const float>(route_weights);
    r.codes = strided.template operator()<signed char>(codes);
    r.deltas = strided.template operator()<float>(deltas);
    r.sums = strided.template operator()<int>(sums);
    r.status = strided.template operator()<unsigned>(status);
    r.output = strided.template operator()<float>(intermediates);
    r.clear = strided.template operator()<float>(accumulation);
    r.down_codes = strided.template operator()<signed char>(down_codes);
    r.down_deltas = strided.template operator()<float>(down_deltas);
    r.down_sums = strided.template operator()<int>(down_sums);
    r.rawdots = strided.template operator()<float>(rawdots);
    const auto ptr = [&](std::uint64_t offset) { return reinterpret_cast<unsigned*>(prefill.memory.arena_base + offset); };
    r.csr = {ptr(layout.header), ptr(layout.offsets), ptr(layout.touched), ptr(layout.rows), ptr(layout.slots),
        ptr(layout.batch_experts), ptr(layout.batch_begins)};
    out.model=first.resources->model_weights;
    if (const auto& prepared=first.resources->model_weights->qwen_moe_prepared;
        prepared && prepared->model_hash==first.resources->model_weights->model_content_identity) {
        out.direct_b=prepared;
        namespace qp=qwen_moe_prepared;
        const qp::Spec spec{qp::Format::q4_k,qp::Role::gate,out.request.shape.experts,out.request.shape.rows,out.request.shape.hidden};
        if(out.request.gate_type==12U && out.request.up_type==12U) {
            const auto* g=prepared->find(reinterpret_cast<std::uintptr_t>(out.gate),qp::Role::gate,spec);
            const auto* u=prepared->find(reinterpret_cast<std::uintptr_t>(out.up),qp::Role::up,spec);
            if(g&&u) {
                out.direct.gate=reinterpret_cast<const unsigned char*>(g->allocation->address());
                out.direct.up=reinterpret_cast<const unsigned char*>(u->allocation->address());
            }
        }
    }
    out.device = {strided.template operator()<const std::uint32_t>(routes), strided.template operator()<const float>(route_weights),
        strided.template operator()<std::uint32_t>(status), strided.template operator()<float>(rawdots),
        strided.template operator()<float>(accumulation), strided.template operator()<std::uint16_t>(output)};
    return out;
}
// Measurement only (STRIX_MOE_ROUTE_CENSUS=<file>): appends each prefill MoE call's routes and route weights
// (u32 magic, rows, top_k, experts; then rows*top_k f32 weights and u32 expert ids). Synchronizes the stream.
static void known_moe_route_census(std::uint32_t count, const HipMoeExpertsLauncherConfig& config, const KnownMoePrefillPrepared& p,
                                   hipStream_t stream) {
    static const char* const path = strix::envcfg::text("STRIX_MOE_ROUTE_CENSUS");
    if (!path || !*path || !count) return;
    check_hip(hipStreamSynchronize(stream), "route census sync");
    const std::uint32_t k = config.top_k;
    std::vector<float> w(std::size_t{count} * k); std::vector<std::uint32_t> e(w.size());
    const auto pull = [&](const void* base, std::uint64_t stride, void* out) {
        const std::size_t span = std::size_t{count - 1U} * stride + k * 4U;
        if (stride == k * 4U) { check_hip(hipMemcpy(out, base, span, hipMemcpyDeviceToHost), "route census copy"); return; }
        std::vector<unsigned char> tmp(span);
        check_hip(hipMemcpy(tmp.data(), base, span, hipMemcpyDeviceToHost), "route census copy");
        for (std::uint32_t r = 0; r < count; ++r) std::memcpy(static_cast<char*>(out) + std::size_t{r} * k * 4U, tmp.data() + r * stride, k * 4U);
    };
    pull(p.rows.route_weights.base, p.rows.route_weights.stride, w.data());
    pull(p.rows.routes.base, p.rows.routes.stride, e.data());
    static moe_core::RouteCensusWriter<> writer(path);
    writer.append(count, k, static_cast<std::uint32_t>(config.expert_count), w.data(), e.data());
}
void known_moe_prefill_enqueue(std::uint32_t count, const HipMoeExpertsLauncherConfig& config, const KnownMoePrefillPrepared& p) {
    const auto stream = hip_execution_stream();
    known_moe_route_census(count, config, p, stream);
    const bool gsq = qpf2k::gsq_model || weight::hip::gsq_type_plan(p.request.gate_type).gate;
    check_hip(hipPeekAtLastError(), "known prefill routed rows stale error");
    bool committed = false;
    auto rows = p.rows;
    rows.route_bf16 = config.prefill_moe_route_bf16;
    // GSQ experts: the GSQ FP16 WMMA down stores the same BF16 slot image and the base ordered merge reads it
    // (known_moe_prefill_merge_bf16_kernel). The one-byte I8 plane stays a DA16-writer format.
    const bool gsq_route = rows.route_bf16 && gsq;
    rows.route_i8 = rows.route_bf16 && !gsq && strix::moe_route_i8_enabled();
    if (gsq_route && (!config.prefill_f16wmma || !moe_q4k_a8::gsq_prefill_f16_enabled() ||
        (p.down_type != strix::hip_ggml::type_q2_0 && p.down_type != strix::hip_ggml::type_iq4_nl)))
        throw std::invalid_argument("MoE route BF16 on GSQ experts requires the GSQ FP16 WMMA down (Q2_0 / IQ4_NL)");
    if (rows.route_bf16 && !gsq && (!config.prefill_f16wmma || prefill_merge_commit(gsq)!=1U ||
        (p.down_type != 7U && p.down_type != 8U)))
        throw std::invalid_argument("MoE route BF16 requires the Q5_1/Q8_0 DA16 writer and MC=1");
    if (prefill_merge_commit(gsq)) rows.unsafe = prefill_admission_word(stream);
    // RoutePrune (FAST, default off): supported on the DA16 merge+commit tail only (MC 1), whose merge skips pruned slots.
    const bool prune = config.prefill_moe_route_prune.active();
    if (prune && (!config.prefill_f16wmma || gsq || prefill_merge_commit(gsq) != 1U))
        throw std::invalid_argument("MoE route prune requires fast DA16 prefill and MC=1");
    moe_q4k_a8::known_rows::set_prefill_route_prune(prune ? config.prefill_moe_route_prune : strix::moe_core::RoutePrune{});
    // The integer W4A4 body of the shared expert GEMM table on this route (STRIX_MOE_EXPERT_GEMM=w4a4): a layer with a
    // resident image runs it (raw slot dots as every other form, then the base ordered merge); route BF16 / I8, route
    // prune and a gate / up only image outside the K-quant envelope keep the FP16 kernels.
    const moe_core::grouped_iu4_g64::LayerImage* w4a4 = nullptr;
    if (config.prompt_moe_w4a4 && config.prefill_f16wmma && !gsq && !rows.route_bf16 && !prune) {
        w4a4 = routed_w4a4_image(config, p.model, p.gate, p.up, p.down, p.request.shape.experts, p.request.shape.hidden,
            p.request.shape.rows, count, "fast-prefill FP16 kernels");
        if (w4a4 && !moe_q4k_a8::known_rows::prefill_w4a4_route(p.request, count, p.down_type, 3, w4a4->down_a4)) w4a4 = nullptr;
    }
    try {
        moe_q4k_a8::known_rows::enqueue_prefill(p.request, rows, count, p.clear_words, p.gate, p.up, p.down_type, p.down, stream,
            config.prefill_f16wmma ? 3 : -1, w4a4 ? moe_q4k_a8::known_rows::DirectBOperands{} : p.direct, w4a4);
        // STRIX_QPF2K_SCHED bit 64: a stage hook the call's path did not reach runs here, before the merge.
        moe_q4k_a8::known_rows::prefill_stage_reached(3U, stream);
        if(p.direct_b && !w4a4) {
            const bool ran=moe_q4k_a8::known_rows::prefill_direct_b_ran();
            if(ran)++p.direct_b->engaged;else ++p.direct_b->declined;
            p.direct_b->reason=moe_q4k_a8::known_rows::prefill_direct_b_reason();
            if(!ran) {
                static const bool noted=[&] {
                    strix::profile::all_on::engaged("STRIX_QPF2K_MOE_DIRECT_B",false,p.direct_b->reason,std::cerr);return true;
                }();
                (void)noted;
            }
        }
        // All-on record: the tier split and the down LDS epilogue are organisations of the same call (decisions in
        // strix::moe_tiers_decline / moe_down_lds_decline, prefill_moe_policy.hpp).
        if(!moe_q4k_a8::known_rows::prefill_tiers_ran()) {
            static const bool noted=[&] {
                const char* why=strix::moe_tiers_decline(strix::prefill_moe_policy(),rows.route_i8,moe_q4k_a8::known_rows::prefill_last_tune());
                strix::profile::all_on::engaged("STRIX_QPF2K_MOE_TIERS",false,why?why:"not applicable to this call (format or schedule)",std::cerr);
                return true;
            }();
            (void)noted;
        }
        if(!moe_q4k_a8::known_rows::prefill_down_lds_ran()) {
            static const bool noted=[&] {
                const char* why=strix::moe_down_lds_decline(strix::prefill_moe_policy(),rows.route_i8,
                    reinterpret_cast<std::uintptr_t>(rows.rawdots.base),rows.rawdots.stride);
                strix::profile::all_on::engaged("STRIX_QPF2K_MOE_DOWN_LDS_EPI",false,why?why:"not applicable to this call (format or schedule)",std::cerr);
                return true;
            }();
            (void)noted;
        }
    } catch (...) {
        moe_q4k_a8::known_rows::set_prefill_stage_hook(nullptr, nullptr, 0U); // never leave it armed for a later call
        throw;
    }
    // qpf2k core2 bit 9 (STRIX_QPF2K_MOE): the down already ran the ordered merge (last arrival); its guards and non-finite
    // flag run here instead (same accumulation, status and header bits).
    if (prune && (moe_q4k_a8::known_rows::prefill_fused_merge() || !moe_q4k_a8::known_rows::prefill_certificate_produced()))
        throw std::invalid_argument("MoE route prune: this call did not take the certified merge+commit tail");
    if (rows.route_bf16 && !gsq_route && !moe_q4k_a8::known_rows::prefill_certificate_produced())
        throw std::invalid_argument("MoE route BF16 requires the certified merge+commit tail");
    if (moe_q4k_a8::known_rows::prefill_fused_merge()) {
        // The fused tail writes PrefillRows::clear; the commit reads the accumulation view: they must be the same rows.
        if (reinterpret_cast<std::uintptr_t>(p.rows.clear.base) != reinterpret_cast<std::uintptr_t>(p.device.accumulation.base) ||
            p.rows.clear.stride != p.device.accumulation.stride)
            throw std::logic_error("known prefill fused merge: accumulation view differs from the prologue clear view");
        moe_q4k_a8::known_rows::enqueue_prefill_merge_check(p.rows, count, config.hidden_size, config.expert_count, config.top_k, stream);
    }
    // Only on the default chain whose merge is merge_z (ROUTE bit 8: the prologue left the accumulation unzeroed).
    else if (const auto mc = moe_q4k_a8::known_rows::prefill_certificate_produced() ? prefill_merge_commit(gsq) : 0U) {
        static const bool witness = [mc] { std::fprintf(stderr, "qpf2k moe merge+commit active (mode %u)\n", mc); return true; }();
        (void)witness;
        // The fallback choice is device-side and per call. No host fallback count/witness can observe it
        // without a readback; do not add synchronization or claim a host-observed fallback.
        if (prune) {
            const bool vec4 = prefill_merge_vec4(p.device, config.hidden_size, gsq);
            const dim3 grid(vec4 ? (config.hidden_size / 4U + 127U) / 128U : (config.hidden_size + 255U) / 256U, count), block(vec4 ? 128 : 256);
#define STRIX_PRUNED_MERGE(V, B, I) STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(known_moe_prefill_merge_commit_pruned_kernel<V, B, I>), grid, block, 0, \
                stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe)
            if (rows.route_i8) { if (vec4) STRIX_PRUNED_MERGE(true, true, true); else STRIX_PRUNED_MERGE(false, true, true); }
            else if (rows.route_bf16) { if (vec4) STRIX_PRUNED_MERGE(true, true, false); else STRIX_PRUNED_MERGE(false, true, false); }
            else { if (vec4) STRIX_PRUNED_MERGE(true, false, false); else STRIX_PRUNED_MERGE(false, false, false); }
#undef STRIX_PRUNED_MERGE
        }
        else if (rows.route_i8) {
            if (prefill_merge_vec4(p.device, config.hidden_size, gsq))
                STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_vec4_i8_kernel, dim3((config.hidden_size / 4U + 127U) / 128U, count), dim3(128), 0,
                    stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
            else
                STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_i8_kernel, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0,
                    stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
        }
        else if (rows.route_bf16) {
            if (prefill_merge_vec4(p.device, config.hidden_size, gsq))
                STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_vec4_bf16_kernel, dim3((config.hidden_size / 4U + 127U) / 128U, count), dim3(128), 0,
                    stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
            else
                STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_bf16_kernel, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0,
                    stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
        }
        else if (prefill_merge_vec4(p.device, config.hidden_size, gsq)) {
            static const bool vec_witness = [] { std::fprintf(stderr, "qwen moe merge vec4 active\n"); return true; }();
            (void)vec_witness;
            const dim3 grid((config.hidden_size / 4U + 127U) / 128U, count);
            if (mc == 2U)
                STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_vec4_kernel<true>, grid, dim3(128), 0,
                    stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
            else
                STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_vec4_kernel<false>, grid, dim3(128), 0,
                    stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
        }
        else if (mc == 2U)
            STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_kernel<true>, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0,
                stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
        else
            STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_commit_kernel<false>, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0,
                stream, p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k, rows.unsafe);
        check_hip(hipGetLastError(), "known prefill routed rows ordered merge + commit");
        STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_finish_kernel<32>, dim3(32), dim3(256), 0, stream,
            p.device, p.rows.csr.summary, count, config.hidden_size, hip_deferred_moe_status(), rows.unsafe);
        check_hip(hipGetLastError(), "known prefill routed rows commit record");
        committed = true;
    }
    else {
    if (prefill_merge_commit(gsq)) {
        static const bool witness=[] { std::fprintf(stderr,"qpf2k moe MC base tail (certificate not produced)\n"); return true; }();
        (void)witness;
    }
    if (gsq_route) // GSQ BF16 slot image: the scalar ordered merge reading BF16 words (skip paths store the prologue's zeros)
        STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_bf16_kernel, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0, stream,
            p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k);
    else if (moe_q4k_a8::known_rows::prefill_clear_skipped()) // qpf2k/moe-mi ROUTE bit 8: the zeros move into the merge
        STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_kernel_z, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0, stream,
            p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k);
    else
    STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_merge_kernel, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0, stream,
        p.device, p.rows.csr.summary, config.hidden_size, config.expert_count, config.top_k);
    check_hip(hipGetLastError(), "known prefill routed rows ordered merge");
    }
    if (!committed) {
    STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_prefill_commit_kernel, dim3((config.hidden_size + 255U) / 256U, count), dim3(256), 0, stream,
        p.device, p.rows.csr.summary, count, config.hidden_size, hip_deferred_moe_status());
    check_hip(hipGetLastError(), "known prefill routed rows output commit");
    }
    if (config.q4k_a8_stats) {
        auto& stats = *config.q4k_a8_stats;
        if (config.batched_slot_activation) {
            stats.batched_activation_launches.fetch_add(count, std::memory_order_relaxed);
            stats.batched_activation_slots.fetch_add(count * config.top_k, std::memory_order_relaxed);
        }
        stats.quantized_submissions.fetch_add(count, std::memory_order_relaxed);
        (p.down_type == 7U ? stats.a8_down_q51_submissions : stats.a8_down_q80_submissions).fetch_add(count, std::memory_order_relaxed);
        if (p.request.gate_type == 13U) stats.q5k_a8_gate_up_submissions.fetch_add(count, std::memory_order_relaxed);
        using Form = moe_q4k_a8::known_rows::PrefillKernelForm;
        const auto form = moe_q4k_a8::known_rows::prefill_kernel_form(p.request, p.down_type, config.prefill_f16wmma ? 3 : -1);
        if (form == Form::f16_wmma) stats.prefill_f16wmma_submissions.fetch_add(count, std::memory_order_relaxed);
        if (weight::hip::gsq_type_plan(p.request.gate_type).gate) {
            (form == Form::f16_wmma ? stats.prefill_gsq_f16wmma_submissions : form == Form::iu8_wmma ? stats.prefill_gsq_iu8_submissions
                : stats.prefill_gsq_dot4_submissions).fetch_add(count, std::memory_order_relaxed);
            const bool batch128 = form == Form::f16_wmma && (moe_q4k_a8::known_rows::prefill_effective_tune(p.request, count, p.down_type, 3) &
                moe_q4k_a8::known_rows::gsq_f16_tune_mask & 2U) != 0U;
            if (batch128) stats.prefill_gsq_f16wmma_batch128_submissions.fetch_add(count, std::memory_order_relaxed);
            auto& global = moe_q4k_a8::gsq_prefill_rows();
            (form == Form::f16_wmma ? global.f16wmma : form == Form::iu8_wmma ? global.iu8wmma : global.dot4).fetch_add(count, std::memory_order_relaxed);
            if (batch128) global.f16wmma_batch128.fetch_add(count, std::memory_order_relaxed);
        }
    }
}
#endif
// The routed configuration the rows of a bound rot-lut layer are viewed with under an A8 configuration: the same
// bindings without the A8 operands, slot workspace and down image the pack evaluation never reads.
HipMoeExpertsLauncherConfig rot_lut_row_views(const HipMoeExpertsLauncherConfig& config) {
    HipMoeExpertsLauncherConfig views = config;
    views.q4k_a8g32_gate_up = false;
    views.q5k_a8g32_gate_up = false;
    views.a8_down_q51 = false;
    views.a8_down_q80 = false;
    views.batched_slot_activation = false;
    views.grouped_exact_q51_down = false;
    views.q51_slot_parallel_down = false;
    return views;
}
// q4mtp-moe: known-window routed rows without A8 (moe_exact_window_rows_profile). The serial chain of every row is the
// moe-wave-rows one (gate/up, activation, ordered slot down into the FP32 accumulation, commit); here gate/up run
// grouped by touched expert over the window's (row, slot) pairs (q4pf-P1 lists; exact_rows_gate_up_kernel runs the
// wave-rows leaf chains + virtual256_tree per pair, weights read once per window),
// the activation on every pair's [gate | up] slot, the down as the serial wave_rows_down_accumulate_kernel<1> per row, the commit per
// row. Pairs, slots and accumulations live in the serial owners (each row's temporary: accumulation at 2I floats,
// slots at wave_rows_slots_offset); the union workspace holds the Summary, status and the per-expert pair lists.
template <template <class> class Addr = ExactAddr>
struct ExactKnownRows {
    Addr<const std::uint16_t> hidden;
    Addr<const std::uint32_t> routes;
    Addr<const float> weights;
    Addr<std::uint16_t> output;
    Addr<float> slots, accumulation;
    const unsigned* upstream = nullptr;
    WeightKind gate_kind = WeightKind::f32, up_kind = WeightKind::f32, down_kind = WeightKind::f32;
    const void* gate = nullptr; const void* up = nullptr; const void* down = nullptr;
    q51_known_rows::ExactUnionLayout layout{};
    std::uintptr_t arena = 0;
    // Chain of the layer: moe-wave-rows (wave) or block GEMV (q4pf-P1 grouped in `serial`, else `rows` one by one).
    bool wave = true;
    // A8 envelope union step: declined rows run the serial A8 launcher (a8_serial_rows_enqueue), never the exact chain.
    bool a8_rows = false;
    MoeExactSerialScratch serial{};
    std::vector<PreparedMoeExperts> rows;
};
template <typename T>
ExactAddr<T> exact_rows_from(ExactAddr<T> a, std::uint32_t first) { return {a.base + first * a.row, a.row, a.slot}; }
// prefill: all T rows of a full-T step (block-GEMV chain only); the union workspace stays the 8-row tile's.
// rot_lut: a decode window or cohort step of a layer the bound rot-lut pack serves (rot_lut_window_layer) under a
// configuration outside the exact profile (A8): the rows' views come from an A8-stripped copy, as for the A8 envelope,
// and the union attempts the grouped rot-lut trait (exact_known_rows_enqueue); a late refusal keeps stored weights.
template <bool Cohort = false, template <class> class Addr = ExactAddr>
ExactKnownRows<Addr> prepare_exact_known_rows(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& extra, MoeExactSerialScratch serial,
    bool prefill, bool rot_lut = false) {
    if (config.expansion.active() && (rot_lut || !moe_exact_window_rows_profile(config)))
        throw std::invalid_argument("MoE expansion requires exact grouped BF16 expert rows");
    if constexpr (Cohort) {
        if (prefill || rows.size() < 4U || rows.size() > kCohortOperatorMaxRows || !known_window_cohort_active())
            throw std::invalid_argument("exact routed cohort requires 4..128 rows in a cohort scope");
    } else if (prefill ? rows.size() < 8U || rows.size() % 8U || rows.size() > q51_known_rows::prefill_max_rows :
        (rows.size() != 2U && rows.size() != 4U && rows.size() != 8U) || known_window_cohort_active())
        throw std::invalid_argument("known-window exact routed rows require one R2/R4/R8 window (no cohort union) or a full-T step");
    validate_config(config);
    // A8 envelope union (full-T prompt step only): the rows' views come from an A8-stripped copy (the same bindings,
    // without the per-row A8 setup the envelope never reads); the kernel id check below still binds the serial A8
    // selection, and declined rows run launch_moe_experts with `config` itself.
    const bool a8_envelope = !Cohort && prefill && moe_a8_envelope_prefill_profile(config);
    const bool rot_lut_a8 = rot_lut && !prefill && !moe_exact_window_rows_profile(config);
    if ((!moe_exact_window_rows_profile(config) && !a8_envelope && !rot_lut_a8) || config.hidden_size % kExactOut ||
        config.intermediate_size % kExactOut || (rot_lut_a8 && (!config.deferred_moe_status ||
            config.activation != HipActivationStorage::bf16)))
        throw std::invalid_argument("known-window exact routed rows require the BF16 D1 configuration without A8 "
                                    "(or a full-T A8 envelope step, or a bound rot-lut layer)");
    HipMoeExpertsLauncherConfig views = config;
    if (a8_envelope) {
        views.q4k_a8g32_gate_up = false;
        views.batched_slot_activation = false;
        views.grouped_exact_q51_down = false;
        views.q51_slot_parallel_down = false;
        views.wave_rows = false;
    }
    if (rot_lut_a8) views = rot_lut_row_views(config);
    const auto count = static_cast<std::uint32_t>(rows.size());
    const auto* scope = current_hip_launch_context();
    if (!scope || scope->graph_capture || !scope->stream || scope->stream == hipStreamLegacy ||
        scope->stream == hipStreamPerThread || !scope->deferred_moe_status.arena_base || !hip_deferred_moe_status())
        throw std::invalid_argument("known-window exact routed rows require explicit eager D1 scope");
    const auto& first = rows.front();
    if (!first.execution_identity || !first.kernel_id || !first.resources || !first.resources->scratch || !first.arena ||
        *first.kernel_id != kernel_id(ExecutionBindingRequest{}, config))
        throw std::invalid_argument("known-window exact routed rows selected serial kernel differs");
    const auto summary_rows = Cohort ? count : std::min<std::uint32_t>(count, 8U);
    const auto required = q51_known_rows::required_scratch_bytes(summary_rows, config.expert_count, config.top_k);
    ExactKnownRows<Addr> out;
    out.layout = q51_known_rows::exact_union_layout(summary_rows, config.expert_count, config.top_k);
    // A cohort union's workspace belongs to the owner that enqueues it (prepare_known_moe_rows binds it the same way).
    if (!extra.owner || !moe::routed_window_workspace_identity_admitted(Cohort, extra.memory.execution_identity,
            first.execution_identity) || !extra.memory.allocation_generation ||
        !extra.memory.arena_base || extra.memory.arena_base % 256U || extra.memory.arena_bytes != required ||
        out.layout.bytes > required)
        throw std::invalid_argument("known-window exact routed rows workspace owner identity/extent differs");
    out.arena = extra.memory.arena_base;
    auto& p = out.rows;
    p.resize(count);
    bool h32_prefill = false;
    for (std::uint32_t r = 0; r < count; ++r) {
        const auto& row = rows[r];
        if (row.op != SerialOp::moe_experts || row.layer != first.layer || row.kernel_id != first.kernel_id ||
            row.step_id != first.step_id || !known_window_row_source_follows(rows, r) ||
            row.resources->model_manifest != first.resources->model_manifest || row.resources->model_weights != first.resources->model_weights ||
            !row.arena)
            throw std::invalid_argument("known-window exact routed rows source/position/owner differs");
        validate_execution_memory_binding(row.execution_identity, *row.arena, *row.resources->scratch);
        p[r] = prepare_moe_experts(row, a8_envelope || rot_lut_a8 ? &views : const_cast<HipMoeExpertsLauncherConfig*>(&config));
        p[r].config = &config;  // never the local view copy
        const auto& t = p[r].tensors;
        // The layer's chain is launch_typed's: moe-wave-rows when configured and its kinds admit the layer. A full-T H32
        // union (admitted for the WMMA prompt envelope, no exact grouped scratch) falls back to launch_typed per row:
        // the per-token wave rows of the serial step, the same kernels and bits as the row loop.
        if (r == 0U) {
            h32_prefill = prefill && moe_core::h32::paired(t.gate.manifest->ggml_type, t.up.manifest->ggml_type,
                t.down.manifest->ggml_type);
            // A rot-lut layer under A8 binds only the [gate | up] slots and the accumulation of each row (no wave kernel).
            out.wave = rot_lut_a8 || (!a8_envelope && config.wave_rows && !t.fused_gate_up && !h32_prefill &&
                moe_core::moe_wave_rows_triplet(t.gate.manifest->ggml_type, t.up.manifest->ggml_type, t.down.manifest->ggml_type));
        }
        if (t.fused_gate_up || t.gate.runtime->address != p[0].tensors.gate.runtime->address ||
            t.up.runtime->address != p[0].tensors.up.runtime->address ||
            t.down.runtime->address != p[0].tensors.down.runtime->address)
            throw std::invalid_argument("known-window exact routed rows require separate gate/up of one layer");
        // The H32 per-token fallback runs launch_typed's wave rows on each row's own temporary.
        if (h32_prefill && config.wave_rows && p[r].temporary.bytes < wave_rows_slots_offset(config.intermediate_size,
                config.hidden_size) + 2ULL * config.top_k * config.intermediate_size * sizeof(float))
            throw std::invalid_argument("known-window H32 prefill rows require the wave-rows workspace");
        if constexpr (Cohort) {
            if (!out.wave) throw std::invalid_argument("exact routed cohort requires the wave-row chain");
        }
        if (!out.wave) continue;
        if (prefill ||
            p[r].temporary.bytes < wave_rows_slots_offset(config.intermediate_size, config.hidden_size) +
                2ULL * config.top_k * config.intermediate_size * sizeof(float))
            throw std::invalid_argument("known-window exact routed rows require separate gate/up and the wave-rows workspace");
    }
    // Every view of row r is row 0's plus r times one stride (the retained allocation's row stripe).
    [[maybe_unused]] const auto stripe = [&](auto view, std::uint64_t element) {
        const auto a0 = view(p[0]).address;
        const auto stride = view(p[1]).address - a0;
        for (std::uint32_t r = 0; r < count; ++r)
            if (view(p[r]).address != a0 + r * stride || view(p[r]).bytes != view(p[0]).bytes)
                throw std::invalid_argument("known-window exact routed rows stripe differs from serial allocation");
        if (view(p[1]).address <= a0 || stride % element || a0 % element)
            throw std::invalid_argument("known-window exact routed rows stride is not an element multiple");
        return std::pair<std::uintptr_t, std::uint64_t>{a0, stride / element};
    };

    // The full-T block-GEMV chain needs scratch for one chunk. Native H32 uses its per-row fallback workspace.
    out.a8_rows = a8_envelope;
    if (!out.wave && !h32_prefill && !a8_envelope && (serial.base || prefill)) {
        if (!serial.base || serial.base % moe_core::exact_grouped_workspace_alignment || !serial.chunk_rows ||
            serial.chunk_rows > moe_core::exact_grouped_max_chunk_rows ||
            serial.bytes < exact_grouped_workspace_bytes(std::min(count, serial.chunk_rows), config) ||
            serial.bytes > std::numeric_limits<std::uintptr_t>::max() - serial.base)
            throw std::invalid_argument("known-window exact routed rows serial scratch is missing or too small");
        out.serial = serial;
    }
    // Writes (outputs, temporaries, the union workspace, the serial scratch) never alias each other or the reads.
    std::vector<std::pair<std::uintptr_t, std::uint64_t>> writes{{extra.memory.arena_base, extra.memory.arena_bytes}}, reads;
    if (out.serial.base) writes.push_back({out.serial.base, out.serial.bytes});
    for (std::uint32_t r = 0; r < count; ++r) {
        writes.push_back({p[r].output.address, p[r].output.bytes});
        writes.push_back({p[r].temporary.address, p[r].temporary.bytes});
        reads.push_back({p[r].hidden.address, p[r].hidden.bytes});
        reads.push_back({p[r].route_indices.address, p[r].route_indices.bytes});
        reads.push_back({p[r].route_weights.address, p[r].route_weights.bytes});
    }
    // Sorted sweep (a full-T step has thousands of views): writes pairwise disjoint, then each read against its
    // neighbours among the sorted disjoint writes.
    std::sort(writes.begin(), writes.end());
    for (std::size_t w = 1; w < writes.size(); ++w)
        if (writes[w].first < writes[w - 1U].first + writes[w - 1U].second)
            throw std::invalid_argument("known-window exact routed rows writes alias");
    for (const auto& rd : reads) {
        auto it = std::lower_bound(writes.begin(), writes.end(), std::pair<std::uintptr_t, std::uint64_t>{rd.first + rd.second, 0U});
        if (it != writes.begin() && std::prev(it)->first + std::prev(it)->second > rd.first)
            throw std::invalid_argument("known-window exact routed rows write aliases a read");
    }
    const auto& t = p[0].tensors;
    const auto slots_offset = wave_rows_slots_offset(config.intermediate_size, config.hidden_size);
    const auto accumulation_offset = 2ULL * config.intermediate_size * sizeof(float);
    auto bind = [&]<class T>(Addr<T>& view, auto get, std::uint64_t offset, std::uint64_t slot) {
        if constexpr (Cohort) {
            for (std::uint32_t r = 0; r < count; ++r)
                view.base[r] = reinterpret_cast<T*>(get(p[r]).address + offset);
            view.slot = slot;
        } else {
            const auto [base, stride] = stripe(get, sizeof(T));
            view = {reinterpret_cast<T*>(base + offset), stride, slot};
        }
    };
    bind(out.hidden, [](const PreparedMoeExperts& x) { return x.hidden; }, 0U, 0U);
    bind(out.routes, [](const PreparedMoeExperts& x) { return x.route_indices; }, 0U, 1U);
    bind(out.weights, [](const PreparedMoeExperts& x) { return x.route_weights; }, 0U, 1U);
    bind(out.output, [](const PreparedMoeExperts& x) { return x.output; }, 0U, 0U);
    bind(out.slots, [](const PreparedMoeExperts& x) { return x.temporary; }, slots_offset, 2ULL * config.intermediate_size);
    bind(out.accumulation, [](const PreparedMoeExperts& x) { return x.temporary; }, accumulation_offset, 0U);
    out.gate_kind = weight_kind(t.gate.manifest->ggml_type); out.up_kind = weight_kind(t.up.manifest->ggml_type);
    out.down_kind = weight_kind(t.down.manifest->ggml_type);
    out.gate = reinterpret_cast<const void*>(t.gate.runtime->address);
    out.up = reinterpret_cast<const void*>(t.up.runtime->address);
    out.down = reinterpret_cast<const void*>(t.down.runtime->address);
    return out;
}
// A decode window or cohort step of a layer whose three routed banks the bound rot-lut pack serves, under a
// configuration outside the exact profile (the A8 union profiles): the step runs the grouped rot-lut trait of the exact
// union (one CSR plan, rot_lut_rows_enqueue, single read of every touched expert) instead of the A8 union, as the
// plain step runs the pack instead of the A8 launch. The union workspace is the same retained extent
// (q51_known_rows::required_scratch_bytes of the step's rows); each row's [gate | up] slots and accumulation follow the
// serial temporary block. A shape or temporary the pack cannot take keeps stored-weight serial rows (one decline).
bool rot_lut_window_layer(std::span<const ExecutionDispatchContext> rows, const HipMoeExpertsLauncherConfig& config,
    bool* stored_fallback = nullptr) {
    if (stored_fallback) *stored_fallback = false;
    if (hip_rot_lut::bound_count() == 0U || rows.empty() || moe_exact_window_rows_profile(config)) return false;
    auto views = rot_lut_row_views(config);
    const auto first = prepare_moe_experts(rows.front(), &views);
    if (!rot_lut_routed_bound(config, first.tensors)) return false;
    if (stored_fallback) *stored_fallback = true;
    const auto n = rows.size();
    const char* why = !config.deferred_moe_status || config.activation != HipActivationStorage::bf16 ?
            "phase=window the step is not a BF16 deferred-status step" :
        config.hidden_size % kExactOut || config.intermediate_size % kExactOut ? "phase=window geometry outside the exact union" :
        moe_rot_lut_rows::row_count_refusal(n, known_window_cohort_active());  // any cohort union of 4 .. 128 rows
    if (why) {
        hip_rot_lut::record_site_decline("routed_experts", why);
        return false;
    }
    if (!rot_lut_routed_banks(config, first.tensors, first.temporary)) return false;  // records its own refusal
    // Admission covers the complete window, including rows that this enqueue may leave inactive.
    for (std::size_t r = 1; r < n; ++r) {
        const auto row = prepare_moe_experts(rows[r], &views);
        if (!rot_lut_routed_banks(config, row.tensors, row.temporary)) return false;
    }
    if (stored_fallback) *stored_fallback = false;
    return true;
}
#include "moe_core/hip_moe_exact_rows.inc"
#include "moe_core/hip_moe_lockstep.inc"
#include "moe_core/hip_moe_rot_lut_rows.inc"
// The window union plan (Summary, status, counts / touched list, offsets, pair lists of q51_known_rows::ExactUnionLayout):
// one exact_rows_plan_kernel block, or the clear + count + scan + fill + summary dispatches (STRIX_MOE_EXACT_PLAN_FUSED=0,
// and every step past the block's pair budget or a narrow step over 8 rows). Same plan words either way.
template <bool Wide, template <class> class Addr>
void exact_rows_plan(std::uint32_t list_rows, Addr<const std::uint32_t> routes, Addr<const float> weights, std::uint32_t K,
    std::uint32_t E, std::uint32_t summary_rows, std::uint32_t active, std::uintptr_t arena,
    const q51_known_rows::ExactUnionLayout& layout, hipStream_t stream, const char* clear_what, const char* summary_what) {
    // Packed lockstep rows use direct addresses even beyond eight rows.
    // The last histogram bucket must include all larger expert populations.
    if constexpr (!Wide) {
        if (list_rows > 8U)
            return exact_rows_plan<true>(list_rows, routes, weights, K, E, summary_rows, active, arena,
                                         layout, stream, clear_what, summary_what);
    }
    const auto at = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(arena + offset); };
    auto* status = at(layout.status);
    auto* counts = at(layout.counts);
    auto* summary = reinterpret_cast<q51_known_rows::Summary*>(arena);
    static const bool fused = strix::envcfg::flag("STRIX_MOE_EXACT_PLAN_FUSED", true);
    static const bool fused_wide = strix::envcfg::flag("STRIX_MOE_EXACT_PLAN_FUSED_WIDE", false);
    if (moe_core::exact_plan_fused_admitted(list_rows, K, E, summary_rows, Wide, fused, fused_wide)) {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_plan_kernel<Addr, Wide>), dim3(1), dim3(moe_core::exact_plan_threads),
            0, stream, routes, weights, list_rows, K, E, summary_rows, active, summary, status, counts, at(layout.offsets),
            at(layout.pairs));
        check_hip(hipGetLastError(), summary_what);
        return;
    }
    check_hip(hipMemsetAsync(at(0), 0, layout.offsets, stream), clear_what);
    exact_grouped_lists(list_rows, K, E, routes, weights, status, counts, counts, at(layout.offsets), at(layout.pairs), stream);
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_summary_kernel<Wide>, dim3(1), dim3(32), 0, stream, at(layout.offsets), at(layout.pairs),
        E, K, summary_rows, active, status, summary, counts);
    check_hip(hipGetLastError(), summary_what);
}
// Block-GEMV chain (q4pf-moe): the completion Summary of the last min(count, 8) rows (the 8-row tile's record) in the
// union workspace, then the rows' serial values: the q4pf-P1 grouped chain chunk by chunk in the serial scratch, or
// launch_typed row by row (the serial launcher's own function) without one. Inactive rows get a zero routed output.
void exact_serial_rows_enqueue(const HipMoeExpertsLauncherConfig& config, const ExactKnownRows<>& x, std::uint32_t count,
    std::uint32_t active) {
    const auto stream = hip_execution_stream();
    check_hip(hipPeekAtLastError(), "known-window exact routed rows stale error");
    const std::uint32_t E = config.expert_count, K = config.top_k, H = config.hidden_size;
    const auto at = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(x.arena + offset); };
    auto* status = at(x.layout.status);
    const std::uint32_t summary_first = count > 8U ? count - 8U : 0U;
    const std::uint32_t summary_active = count > 8U ? 8U : active;
    exact_rows_plan<false>(summary_active, exact_rows_from(x.routes, summary_first), exact_rows_from(x.weights, summary_first), K, E,
        count - summary_first, summary_active, x.arena, x.layout, stream, "known-window exact routed rows clear",
        "known-window exact routed rows summary");
    const auto& t0 = x.rows.front().tensors;
    const bool h32 = moe_core::h32::paired(t0.gate.manifest->ggml_type, t0.up.manifest->ggml_type, t0.down.manifest->ggml_type);
    if (x.serial.base && !h32) {
        auto* scratch = reinterpret_cast<void*>(x.serial.base);
        for (std::uint32_t first = 0; first < active; first += x.serial.chunk_rows)
            enqueue_exact_grouped_moe<std::uint16_t>(config, std::min(x.serial.chunk_rows, active - first),
                exact_rows_from(x.hidden, first), exact_rows_from(x.routes, first), exact_rows_from(x.weights, first),
                exact_rows_from(x.output, first), x.gate_kind, x.gate, x.up_kind, x.up, false, x.down_kind, x.down,
                scratch, x.serial.bytes, stream, first == 0U);
        enqueue_deferred_moe_status(static_cast<const std::uint32_t*>(scratch), DeferredMoeDomain::legacy);
    } else {
        for (std::uint32_t r = 0; r < active; ++r) {
            const auto& row = x.rows[r];
            launch_typed<std::uint16_t>(config, row.hidden, row.route_indices, row.route_weights, row.output, row.temporary,
                row.tensors);
        }
    }
    if (active < count) {
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_commit_kernel<ExactAddr>, dim3((H + kThreads - 1U) / kThreads, count - active), dim3(kThreads),
            0, stream, ExactAddr<const float>{x.accumulation.base, x.accumulation.row, 0U}, exact_rows_from(x.output, active), H,
            0U, status);
        check_hip(hipGetLastError(), "known-window exact routed rows inactive commit");
    }
    enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
}
// A8 envelope union step the envelope declines: the union Summary of the last min(count, 8) rows (the 8-row tile's
// record), then every row through the serial A8 launcher (launch_moe_experts with the serial configuration: the row
// loop's function, kernel id and bits).
void a8_serial_rows_enqueue(std::span<const ExecutionDispatchContext> rows, const HipMoeExpertsLauncherConfig& config,
    const ExactKnownRows<>& x, std::uint32_t count) {
    if (!x.a8_rows || rows.size() != count) throw std::logic_error("A8 envelope rows fallback outside its step");
    const auto stream = hip_execution_stream();
    check_hip(hipPeekAtLastError(), "A8 envelope rows stale error");
    const std::uint32_t E = config.expert_count, K = config.top_k;
    const auto at = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(x.arena + offset); };
    auto* status = at(x.layout.status);
    auto* counts = at(x.layout.counts);
    const std::uint32_t summary_first = count > 8U ? count - 8U : 0U, summary_rows = count - summary_first;
    check_hip(hipMemsetAsync(at(0), 0, x.layout.offsets, stream), "A8 envelope rows union clear");
    exact_grouped_lists(summary_rows, K, E, exact_rows_from(x.routes, summary_first), exact_rows_from(x.weights, summary_first),
        status, counts, counts, at(x.layout.offsets), at(x.layout.pairs), stream);
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_summary_kernel<false>, dim3(1), dim3(32), 0, stream, at(x.layout.offsets), at(x.layout.pairs),
        E, K, summary_rows, summary_rows, status, reinterpret_cast<q51_known_rows::Summary*>(x.arena), counts);
    check_hip(hipGetLastError(), "A8 envelope rows summary");
    for (const auto& row : rows) launch_moe_experts(row, const_cast<HipMoeExpertsLauncherConfig*>(&config));
    enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
}
// A window or cohort step of a layer whose banks are a bound rot-lut pack (rot_lut_routed_banks), as the grouped
// rot-lut trait of the exact union (moe_core/hip_moe_rot_lut_rows.inc) on the union plan of the wave chain (same plan
// words and status): one A8 stage of the step's rows; gate, up and the family's activation grouped by touched expert
// in one launch; one A8 stage of the pairs' activation rows; the down of every pair, one block per (64 outputs,
// touched expert), into the step's pair rows; each row's slot-ordered sum and its BF16 commit in one launch. The
// launch count does not depend on the row or expert count, and every touched expert's rows are read once per matrix
// and step (no launch per expert, no walk per pair, no second read for a wide step). Each row's values are the bits
// of its plain step (launch_rot_lut_routed_rows): the same stage, tile step and fold order, the same activation and
// accumulation statements. `count` rows are committed; the rows from `active` on are outside the union (zero).
// fused = false is the schedule before it (STRIX_ROT_LUT_ROWS_FUSED=0, same bits): gate and up in two launches, the
// family's activation kernel, the down that walks the touched experts in every block of a row band, the family's
// commit kernel.
// Any row count the union admits runs these launches: an expert holding more than 32 pairs (a cohort above 32 rows)
// is walked in further 32-pair passes inside the same kernels (strix/moe_rot_lut_rows_plan.hpp states the passes, the
// grids and the scratch; the launches below are that plan).
static_assert(moe_rot_lut_rows::kPass == kRotLutRowsPass && moe_rot_lut_rows::kThreads == kThreads &&
              moe_rot_lut_rows::kDownOutputs == kRotLutRowsDownOutputs && moe_rot_lut_rows::kTile == weight::rot_lut::kTile &&
              moe_rot_lut_rows::kCohortMaxRows == kCohortOperatorMaxRows);
bool rot_lut_rows_fused() {
    static const bool fused = strix::envcfg::flag("STRIX_ROT_LUT_ROWS_FUSED", true);
    return fused;
}
template <template <class> class Addr>
void rot_lut_rows_enqueue(const RotLutRoutedBanks& banks, std::uint32_t H, std::uint32_t I, std::uint32_t E, std::uint32_t K,
    std::uint32_t active, std::uint32_t count, const Addr<const std::uint16_t>& hidden, const Addr<const float>& weights,
    const Addr<float>& slots, const Addr<float>& accumulation, const Addr<std::uint16_t>& output,
    const std::uint32_t* touched_list, const q51_known_rows::Summary* summary, const std::uint32_t* offsets,
    const std::uint32_t* pairs, const std::uint32_t* status, hipStream_t stream, bool fused) {
    const auto step = moe_rot_lut_rows::fused_step(H, I, E, K, active, count);
    const auto grid = [](moe_rot_lut_rows::Grid g) { return dim3(g.x, g.y); };
    // The fused down keeps one FP32 row of H per pair (the plain step's down rows, for every row of the step).
    const auto ws = hip_rot_lut::workspace(stream, step.code_words, step.scales, fused ? step.out_floats : 0U);
    auto* codes = reinterpret_cast<core::iu4r_a8::ActivationWords*>(ws.codes);
    const RotLutRowsInput staged{codes, ws.scales};
    const auto bank = [](const hip_rot_lut::BoundMatrix& m) { return RotLutRowsBank{m.view.tiles, m.view.row_scale, m.tables}; };
    STRIX_HIP_LAUNCH_GGL(Wave32, rot_lut_rows_stage_hidden_kernel<Addr>, grid(step.stage_hidden), dim3(32U), 0,
        stream, hidden, H, codes, ws.scales);
    check_hip(hipGetLastError(), "rot-lut routed rows input stage");
    const dim3 project_grid = grid(step.project);
    if (fused) {
#define STRIX_ROT_LUT_ROWS_GLU(gate_bits, up_bits) \
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_glu_kernel<gate_bits, up_bits, Addr>), project_grid, \
        dim3(kThreads), 0, stream, bank(*banks.gate), bank(*banks.up), staged, H, I, K, touched_list, summary, offsets, pairs, \
        slots, status)
        const bool gate4 = banks.gate->view.bits == 4U, up4 = banks.up->view.bits == 4U;
        if (gate4 && up4) STRIX_ROT_LUT_ROWS_GLU(4U, 4U);
        else if (gate4) STRIX_ROT_LUT_ROWS_GLU(4U, 6U);
        else if (up4) STRIX_ROT_LUT_ROWS_GLU(6U, 4U);
        else STRIX_ROT_LUT_ROWS_GLU(6U, 6U);
#undef STRIX_ROT_LUT_ROWS_GLU
        check_hip(hipGetLastError(), "rot-lut routed rows gate/up activation");
    } else {
        const auto project = [&](const hip_rot_lut::BoundMatrix& m, std::uint32_t role_offset) {
            if (m.view.bits == 4U)
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_project_kernel<4U, Addr>), project_grid, dim3(kThreads),
                    0, stream, bank(m), staged, H, I, K, role_offset, touched_list, summary, offsets, pairs, slots, status);
            else
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_project_kernel<6U, Addr>), project_grid, dim3(kThreads),
                    0, stream, bank(m), staged, H, I, K, role_offset, touched_list, summary, offsets, pairs, slots, status);
        };
        project(*banks.gate, 0U);
        project(*banks.up, I);
        check_hip(hipGetLastError(), "rot-lut routed rows gate/up");
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_activation_kernel<Addr>, dim3((I + kThreads - 1U) / kThreads, active * K),
            dim3(kThreads), 0, stream, slots, K, I, status);
        check_hip(hipGetLastError(), "rot-lut routed rows activation");
    }
    STRIX_HIP_LAUNCH_GGL(Wave32, rot_lut_rows_stage_slots_kernel<Addr>, grid(step.stage_slots), dim3(32U), 0,
        stream, exact_read_view(slots), K, I, codes, ws.scales, status);
    check_hip(hipGetLastError(), "rot-lut routed rows activation stage");
    const dim3 commit_grid = grid(step.commit);
    if (fused) {
        const dim3 down_grid = grid(step.down);
        if (banks.down->view.bits == 4U)
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_down_by_expert_kernel<4U>), down_grid, dim3(kThreads), 0,
                stream, bank(*banks.down), staged, I, H, touched_list, summary, offsets, pairs, ws.out, status);
        else
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_down_by_expert_kernel<6U>), down_grid, dim3(kThreads), 0,
                stream, bank(*banks.down), staged, I, H, touched_list, summary, offsets, pairs, ws.out, status);
        check_hip(hipGetLastError(), "rot-lut routed rows down");
        STRIX_HIP_LAUNCH_GGL(Wave32, rot_lut_rows_accum_commit_kernel<Addr>, commit_grid, dim3(kThreads), 0, stream,
            static_cast<const float*>(ws.out), weights, K, H, active, accumulation, output, status);
        check_hip(hipGetLastError(), "rot-lut routed rows sum and commit");
        return;
    }
    const auto band = exact_down_band_rows(active, K);
    const dim3 down_grid((H + 7U) / 8U, (active + band - 1U) / band);
    const auto sum_bytes = 8U * band * K * static_cast<unsigned>(sizeof(float));
    if (banks.down->view.bits == 4U)
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_down_kernel<4U, Addr>), down_grid, dim3(kThreads), sum_bytes,
            stream, bank(*banks.down), staged, weights, K, I, H, touched_list, summary, offsets, pairs, active, band,
            accumulation, status);
    else
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(rot_lut_rows_down_kernel<6U, Addr>), down_grid, dim3(kThreads), sum_bytes,
            stream, bank(*banks.down), staged, weights, K, I, H, touched_list, summary, offsets, pairs, active, band,
            accumulation, status);
    check_hip(hipGetLastError(), "rot-lut routed rows down");
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_commit_kernel<Addr>, commit_grid, dim3(kThreads), 0, stream,
        exact_read_view(accumulation), output, H, active, status);
    check_hip(hipGetLastError(), "rot-lut routed rows commit");
}
template <template <class> class Addr>
bool exact_rot_lut_rows_enqueue(const HipMoeExpertsLauncherConfig& config, const ExactKnownRows<Addr>& x, std::uint32_t count,
    std::uint32_t active) {
    if (hip_rot_lut::bound_count() == 0U || x.rows.empty() || !rot_lut_routed_bound(config, x.rows.front().tensors)) return false;
    // One layer: every row has the tensors of row 0 (prepare_exact_known_rows); each row owns its slot workspace.
    const auto banks = rot_lut_routed_banks(config, x.rows.front().tensors, x.rows.front().temporary);
    if (!banks) return false;
    const std::uint32_t H = config.hidden_size, I = config.intermediate_size, K = config.top_k, E = config.expert_count;
    const auto slot_bytes = wave_rows_slots_offset(I, H) + 2ULL * K * I * sizeof(float);
    for (std::uint32_t r = 1; r < count; ++r)
        if (x.rows[r].temporary.bytes < slot_bytes) {
            hip_rot_lut::record_site_decline("routed_experts", "a row of the step holds no [gate | up] slots");
            return false;
        }
    const auto stream = hip_execution_stream();
    check_hip(hipPeekAtLastError(), "known-window rot-lut routed rows stale error");
    const auto at = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(x.arena + offset); };
    auto* status = at(x.layout.status);
    constexpr bool wide = std::is_same_v<Addr<float>, ExactCohortAddr<float>>;
    exact_rows_plan<wide>(active, x.routes, x.weights, K, E, count, active, x.arena, x.layout, stream,
        "known-window rot-lut routed rows clear", "known-window rot-lut routed rows summary");
    rot_lut_rows_enqueue<Addr>(banks, H, I, E, K, active, count, x.hidden, x.weights, x.slots, x.accumulation, x.output,
        at(x.layout.counts), reinterpret_cast<const q51_known_rows::Summary*>(x.arena), at(x.layout.offsets), at(x.layout.pairs),
        status, stream, rot_lut_rows_fused());
    enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
    hip_rot_lut::routed_launches.fetch_add(1U, std::memory_order_relaxed);
    return true;
}
template <template <class> class Addr>
bool exact_known_rows_enqueue(const HipMoeExpertsLauncherConfig& config, const ExactKnownRows<Addr>& x, std::uint32_t count,
    std::uint32_t active, bool prefill = false) {
    if (!active) active = count;
    if (active > count) throw std::invalid_argument("known-window routed rows active count exceeds the window");
    // Decode windows and cohorts read a bound rot-lut layer through the grouped trait of this union (the plain step's
    // bits). A full-T prompt step that reaches this chain reads the stored experts: with the pack prompt binding off
    // (the default) every step does; with it on, only a step the binding declined (its own record names why).
    if (prefill) {
        if (hip_rot_lut::bound_count() != 0U && !x.rows.empty() && rot_lut_routed_bound(config, x.rows.front().tensors))
            hip_rot_lut::record_site_decline("routed_experts", config.prompt_rot_lut ?
                "phase=prefill full-T step declined by the pack prompt binding runs the stored experts" :
                "phase=prefill full-T step runs the stored experts");
    } else if (exact_rot_lut_rows_enqueue(config, x, count, active)) {
        return true;
    } else if (!moe_exact_window_rows_profile(config)) {
        // No work has been enqueued on refusal. Let the caller run the stored-weight serial launcher;
        // its per-row temporaries need not have the additional rot-lut [gate | up] extent.
        hip_rot_lut::record_site_decline("routed_experts", "phase=window pack evaluation declined; using stored weights");
        return false;
    }
    if constexpr (std::is_same_v<Addr<float>, ExactAddr<float>>) {
        if (!x.wave) { exact_serial_rows_enqueue(config, x, count, active); return true; }
    }
    const auto stream = hip_execution_stream();
    check_hip(hipPeekAtLastError(), "known-window exact routed rows stale error");
    const std::uint32_t H = config.hidden_size, I = config.intermediate_size, E = config.expert_count, K = config.top_k;
    const auto at = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(x.arena + offset); };
    auto* status = at(x.layout.status);
    auto* counts = at(x.layout.counts);  // the fill cursor after the scan
    auto* offsets = at(x.layout.offsets);
    auto* pairs = at(x.layout.pairs);
    auto* summary = reinterpret_cast<q51_known_rows::Summary*>(x.arena);
    constexpr bool wide = std::is_same_v<Addr<float>, ExactCohortAddr<float>>;
    exact_rows_plan<wide>(active, x.routes, x.weights, K, E, count, active, x.arena, x.layout, stream,
        "known-window exact routed rows clear", "known-window exact routed rows summary");
    std::optional<routed_pair::Visit> visit;
    if constexpr (!wide) {
        if (auto* pair = dist::lockstep::ExecutionScope::checked(stream); !prefill && pair) {
            visit.emplace(pair->routed, x, active, H, K, E, status, stream);
            counts = visit->list;
            summary = &visit->plan->local;
        }
    }
    if constexpr (!wide) {
        if (!prefill && !visit && x.gate_kind == x.up_kind && moe_experts_tu::try_narrow(
                {x.hidden.base, x.routes.base, x.weights.base, x.accumulation.base,
                 x.hidden.row, x.routes.row, x.weights.row, x.accumulation.row, x.gate, x.up, x.down, status},
                x.gate_kind, x.down_kind, active, H, I, K, E)) {
            STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_commit_kernel<Addr>, dim3((H + kThreads - 1U) / kThreads, count),
                dim3(kThreads), 0, stream, exact_read_view(x.accumulation), x.output, H, active, status);
            check_hip(hipGetLastError(), "narrow routed rows commit");
            enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
            return true;
        }
    }
    const bool stage_h32 = wave_rows_stage_h32(config, x.gate_kind, x.up_kind, x.down_kind);
    const dim3 gate_up_grid((I + 7U) / 8U, visit ? visit->touched_cap() : std::min(E, active * K), 2U);
    const bool stage_weights = wide && serve::cohort_exact_weight_reuse("moeweights");
    const auto aligned_weights = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 4U == 0U; };
    const auto gate_up_q4 = [&]<unsigned Ahead>() {
        if constexpr (wide) {
            const auto bytes = moe_core::moe_exact_cohort_weight_tile_bytes(active, I,
                exact_packed_weight_row_bytes<WeightKind::q4_k>(H));
            if (stage_weights && bytes && aligned_weights(x.gate) && aligned_weights(x.up)) {
                STRIX_HIP_LAUNCH_GGL(Wave32,
                    HIP_KERNEL_NAME(exact_rows_gate_up_kernel<WeightKind::q4_k, Addr, WaveLeaf{false, Ahead}, true>),
                    gate_up_grid, dim3(kThreads), bytes, stream, x.hidden, K, x.gate, x.up, H, I,
                    counts, summary, offsets, pairs, x.slots, status);
                return;
            }
        }
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_gate_up_kernel<WeightKind::q4_k, Addr, WaveLeaf{false, Ahead}>),
            gate_up_grid, dim3(kThreads), 0, stream, x.hidden, K, x.gate, x.up, H, I,
            counts, summary, offsets, pairs, x.slots, status);
    };
#define STRIX_EXACT_GATE_UP(kind_name, input_view, stage_value) \
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_gate_up_kernel<WeightKind::kind_name, Addr, WaveLeaf{stage_value, 0U}>), \
        gate_up_grid, dim3(kThreads), 0, stream, input_view, K, x.gate, x.up, H, I, counts, summary, offsets, pairs, \
        x.slots, status)
    // Loads-ahead trait (same bits): Q4_K gate/up of whole 256-feature chunks.
    const bool ahead_gate_up = wave_rows_ahead_enabled() && x.gate_kind == WeightKind::q4_k && H % 256U == 0U;
    switch (x.gate_kind) {
    case WeightKind::q4_k:
        if (ahead_gate_up) gate_up_q4.template operator()<kWaveRowsAhead>();
        else gate_up_q4.template operator()<0U>();
        break;
    case WeightKind::q5_k: STRIX_EXACT_GATE_UP(q5_k, x.hidden, false); break;
    case WeightKind::q8_0: STRIX_EXACT_GATE_UP(q8_0, x.hidden, false); break;
    case WeightKind::iq4_nl: STRIX_EXACT_GATE_UP(iq4_nl, x.hidden, false); break;
    case WeightKind::h32_iq4_nl:
        if (stage_h32) {
            launch_wave_rows_stage_h32_input(x.hidden, x.accumulation, H, active, status);
            STRIX_EXACT_GATE_UP(h32_iq4_nl, exact_read_view(x.accumulation), true);
        } else {
            STRIX_EXACT_GATE_UP(h32_iq4_nl, x.hidden, false);
        }
        break;
    default: throw std::logic_error("known-window exact routed rows gate/up kind outside the wave-rows set");
    }
#undef STRIX_EXACT_GATE_UP
    check_hip(hipGetLastError(), "known-window exact routed rows gate/up");
    const dim3 activation_grid((I + kThreads - 1U) / kThreads, active * K);
    if constexpr (!wide) {
        if (visit) {
            auto& pair = *dist::lockstep::ExecutionScope::checked(stream);
            const bool ahead = wave_rows_ahead_enabled() && I % 256U == 0U;
            if (pair.down_columns) {
                visit->project_columns(x, I, ahead, pair);
            } else {
                STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_activation_kernel<routed_pair::Shard>, activation_grid,
                    dim3(kThreads), 0, stream, visit->shard(x.slots), K, I, status);
                check_hip(hipGetLastError(), "lockstep expert activation");
                visit->down(x, I, ahead);
            }
            STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_commit_kernel<Addr>, dim3((H + kThreads - 1U) / kThreads, count),
                dim3(kThreads), 0, stream, exact_read_view(x.accumulation), x.output, H, active, status);
            check_hip(hipGetLastError(), "lockstep expert commit");
            if (!hip_graph_status()) enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
            return true;
        }
    }
    if (stage_h32) {
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_grouped_activation_kernel<Addr, true>),
            activation_grid, dim3(kThreads), 0, stream, x.slots, K, I, status);
    } else {
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_grouped_activation_kernel<Addr>, activation_grid, dim3(kThreads), 0,
            stream, x.slots, K, I, status);
    }
    check_hip(hipGetLastError(), "known-window exact routed rows activation");
    const auto band = exact_down_band_rows(active, K);
    const dim3 down_grid((H + 7U) / 8U, (active + band - 1U) / band);
    const auto dot_bytes = 8U * band * K * static_cast<unsigned>(sizeof(float));
    const auto down_native = [&]<WeightKind Kind, unsigned Ahead>() {
        if constexpr (wide) {
            const auto bytes = moe_core::moe_exact_cohort_weight_tile_bytes(active, H,
                exact_packed_weight_row_bytes<Kind>(I), dot_bytes);
            if (stage_weights && band == active && bytes && aligned_weights(x.down)) {
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_down_kernel<Kind, Addr, WaveLeaf{false, Ahead}, true>),
                    down_grid, dim3(kThreads), dot_bytes + bytes, stream, exact_read_view(x.slots), x.weights, K,
                    x.down, I, H, counts, summary, offsets, pairs, active, band, x.accumulation, status);
                return;
            }
        }
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_down_kernel<Kind, Addr, WaveLeaf{false, Ahead}>),
            down_grid, dim3(kThreads), dot_bytes, stream, exact_read_view(x.slots), x.weights, K, x.down, I, H,
            counts, summary, offsets, pairs, active, band, x.accumulation, status);
    };
#define STRIX_EXACT_GROUPED_DOWN(kind_name, stage_value) \
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_down_kernel<WeightKind::kind_name, Addr, WaveLeaf{stage_value, 0U}>), \
        down_grid, dim3(kThreads), dot_bytes, stream, exact_read_view(x.slots), x.weights, K, x.down, I, H, \
        counts, summary, offsets, pairs, active, band, x.accumulation, status)
    // Loads-ahead trait (same bits): Q5_1 / Q4_K down of whole 256-feature chunks, two chunks per group (I = 512).
    constexpr unsigned kExactDownAhead = 2U;
    const bool ahead_down = wave_rows_ahead_enabled() && I % 256U == 0U &&
        (x.down_kind == WeightKind::q5_1 || x.down_kind == WeightKind::q4_k);
    switch (x.down_kind) {
    case WeightKind::q5_1:
        if (ahead_down) down_native.template operator()<WeightKind::q5_1, kExactDownAhead>();
        else down_native.template operator()<WeightKind::q5_1, 0U>();
        break;
    case WeightKind::q8_0: STRIX_EXACT_GROUPED_DOWN(q8_0, false); break;
    case WeightKind::q4_k:
        if (ahead_down) down_native.template operator()<WeightKind::q4_k, kExactDownAhead>();
        else down_native.template operator()<WeightKind::q4_k, 0U>();
        break;
    case WeightKind::q5_k: STRIX_EXACT_GROUPED_DOWN(q5_k, false); break;
    case WeightKind::q6_k: STRIX_EXACT_GROUPED_DOWN(q6_k, false); break;
    case WeightKind::iq4_nl: STRIX_EXACT_GROUPED_DOWN(iq4_nl, false); break;
    case WeightKind::h32_iq4_nl:
        if (stage_h32) STRIX_EXACT_GROUPED_DOWN(h32_iq4_nl, true);
        else STRIX_EXACT_GROUPED_DOWN(h32_iq4_nl, false);
        break;
    default: throw std::logic_error("known-window exact routed rows down kind outside the wave-rows set");
    }
#undef STRIX_EXACT_GROUPED_DOWN
    check_hip(hipGetLastError(), "known-window exact routed rows down");
    STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_commit_kernel<Addr>, dim3((H + kThreads - 1U) / kThreads, count), dim3(kThreads), 0, stream,
        exact_read_view(x.accumulation), x.output, H, active, status);
    check_hip(hipGetLastError(), "known-window exact routed rows commit");
    enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
    return true;
}
// A declined pack window still owns its Summary, but its rows may have different temporary extents. Use the serial
// stored-weight launcher rather than a second union with additional geometry/stripe/workspace requirements.
void stored_rot_lut_window_rows(std::span<const ExecutionDispatchContext> rows, const HipMoeExpertsLauncherConfig& config,
    const q51_known_rows::Workspace& workspace, std::uint32_t active, bool enqueue) {
    const auto count = static_cast<std::uint32_t>(rows.size());
    if (!active) active = count;
    if (active > count || !config.deferred_moe_status || config.activation != HipActivationStorage::bf16 ||
        moe_rot_lut_rows::row_count_refusal(rows.size(), known_window_cohort_active()))
        throw std::invalid_argument("stored routed window requires BF16 deferred-status rows");
    const auto* scope = current_hip_launch_context();
    if (!scope || scope->graph_capture || !scope->stream || scope->stream == hipStreamLegacy ||
        scope->stream == hipStreamPerThread || !scope->deferred_moe_status.arena_base || !hip_deferred_moe_status())
        throw std::invalid_argument("stored routed window requires explicit eager D1 scope");
    if (!workspace.owner || !moe::routed_window_workspace_identity_admitted(known_window_cohort_active(),
            workspace.memory.execution_identity, rows.front().execution_identity) || !workspace.memory.allocation_generation ||
        !workspace.memory.arena_base || workspace.memory.arena_base % 256U ||
        workspace.memory.arena_bytes != q51_known_rows::required_scratch_bytes(count, config.expert_count, config.top_k))
        throw std::invalid_argument("stored routed window workspace owner identity/extent differs");
    ExactCohortAddr<const std::uint32_t> routes{};
    ExactCohortAddr<const float> weights{};
    routes.slot = weights.slot = 1U;
    std::vector<PreparedMoeExperts> prepared;
    prepared.reserve(count);
    for (std::uint32_t r = 0; r < count; ++r) {
        if (rows[r].layer != rows.front().layer || rows[r].kernel_id != rows.front().kernel_id ||
            rows[r].step_id != rows.front().step_id || !known_window_row_source_follows(rows, r))
            throw std::invalid_argument("stored routed window source/position differs");
        prepared.push_back(prepare_moe_experts(rows[r], const_cast<HipMoeExpertsLauncherConfig*>(&config)));
        routes.base[r] = reinterpret_cast<const std::uint32_t*>(prepared.back().route_indices.address);
        weights.base[r] = reinterpret_cast<const float*>(prepared.back().route_weights.address);
    }
    if (!enqueue) return;
    const auto layout = q51_known_rows::exact_union_layout(count, config.expert_count, config.top_k);
    auto* status = reinterpret_cast<std::uint32_t*>(workspace.memory.arena_base + layout.status);
    exact_rows_plan<true>(active, routes, weights, config.top_k, config.expert_count, count, active,
        workspace.memory.arena_base, layout, scope->stream,
        "known-window stored routed rows clear", "known-window stored routed rows summary");
    const q6p::iu4::SuspendScope stored_weights;
    for (std::uint32_t r = 0; r < active; ++r)
        launch_moe_experts(rows[r], const_cast<HipMoeExpertsLauncherConfig*>(&config));
    for (std::uint32_t r = active; r < count; ++r)
        check_hip(hipMemsetAsync(reinterpret_cast<void*>(prepared[r].output.address), 0,
            static_cast<std::size_t>(config.hidden_size) * sizeof(std::uint16_t), scope->stream),
            "known-window stored routed rows inactive output");
    enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
}
} // namespace

void dist::lockstep::enqueue_packed_experts(const PackedExpertRows& rows) {
    if (!rows.width || rows.width % 256U || !rows.intermediate || rows.intermediate % 32U ||
        !rows.rows || rows.rows > dist::coop::max_rows || !rows.gate || !rows.up || !rows.down || !rows.input ||
        !rows.routes || !rows.weights || !rows.output || !rows.slots || !rows.accumulation || !rows.plan ||
        (!hip_deferred_moe_status() && (!hip_graph_status() || !ExecutionScope::current())) ||
        (rows.upstream && !ExecutionScope::current()))
        throw std::invalid_argument("invalid packed expert rows");
    if (const auto* pair = ExecutionScope::current()) {
        const auto& w = pair->routed;
        if (w.width != rows.width || w.top_k != rows.top_k || w.experts != rows.experts || w.max_rows < rows.rows)
            throw std::invalid_argument("packed expert rows exceed lockstep geometry");
    }
    HipMoeExpertsLauncherConfig config;
    config.hidden_size = rows.width;
    config.intermediate_size = rows.intermediate;
    config.expert_count = rows.experts;
    config.top_k = rows.top_k;
    config.deferred_moe_status = true;
    config.wave_rows = true;
    ExactKnownRows<> x;
    x.hidden = {rows.input, rows.width};
    x.routes = {rows.routes, rows.top_k, 1U};
    x.weights = {rows.weights, rows.top_k, 1U};
    x.output = {rows.output, rows.width};
    x.slots = {rows.slots, 2ULL * rows.top_k * rows.intermediate, 2ULL * rows.intermediate};
    x.accumulation = {rows.accumulation, rows.width};
    x.upstream = rows.upstream;
    x.gate_kind = x.up_kind = WeightKind::q4_k;
    x.down_kind = WeightKind::q5_1;
    x.gate = rows.gate;
    x.up = rows.up;
    x.down = rows.down;
    x.arena = reinterpret_cast<std::uintptr_t>(rows.plan);
    x.layout = q51_known_rows::exact_union_layout(std::max(rows.rows, 2U), rows.experts, rows.top_k);
    if (!exact_known_rows_enqueue(config, x, rows.rows, rows.rows)) throw std::logic_error("packed expert union declined");
}

// prompt_kquant_wmma (fast component kFastPrefillMoeKQuant, FAST opt-in, unqualified): the same admitted full-T rows on
// the K-quant FP16 WMMA envelope (known_rows::enqueue_kquant_prompt). The union workspace gets the exact chain's
// completion Summary of the last min(count, 8) rows; the envelope's row statuses fold into its status word, published
// as the exact chain publishes it (nonzero fails closed).
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
// The integer W4A4 g64 body of a prompt step: one decision of the shared expert GEMM table (format x backend x regime,
// explicit override) plus the layer's resident image; anything missing keeps the K-quant envelope (decline recorded).
static const moe_core::grouped_iu4_g64::LayerImage* prompt_w4a4_image(const HipMoeExpertsLauncherConfig& config,
    const ModelRuntimeBinding* model, const moe_q4k_a8::known_rows::KQuantPromptRows& p) {
    // The W4A4 body writes FP32 raw slot dots (known_rows enqueue_prefill_w4a4 refuses the compact BF16 slot image): with
    // the envelope's BF16 slot dots resolved on, the layer keeps the envelope (as the fast-prefill site does), by name.
    // (Route prune already keeps the whole step off the envelope: kquant_prompt_selected.)
    if (config.prompt_moe_w4a4 && config.prompt_kquant_wmma_bf16) {
        profile::record_decline({std::string(moe_core::expert_gemm::kOverrideEnv), "w4a4", "K-quant FP16 envelope",
                                 profile::DeclineOrigin::backend, "", "phase=prefill BF16 slot image resolved on"},
                                std::cerr);
        return nullptr;
    }
    return routed_w4a4_image(config, model, p.gate, p.up, p.down, p.experts, p.hidden, p.intermediate, p.rows, "K-quant FP16 envelope");
}
// The load-time H32 IQ4_NL image of a prompt step's layer (kFastPrefillMoeH32Image, TURBO): the envelope reads the image
// as a 201 triplet (moe_core::h32::paired) through the shared H32 FP16 WMMA kernels, with FP32 raw slot dots; a layer
// without an image, or owned by the W4A4 body, keeps its stored tensors (decline recorded once per reason).
static void prompt_h32_image(const HipMoeExpertsLauncherConfig& config, const ModelRuntimeBinding* model,
    moe_q4k_a8::known_rows::KQuantPromptRows& p) {
    if (!config.prompt_moe_h32 || p.w4a4) return;
    const auto* images = model ? model->moe_h32.get() : nullptr;
    const auto* layer = images ? images->find(reinterpret_cast<std::uintptr_t>(p.gate), reinterpret_cast<std::uintptr_t>(p.up),
        reinterpret_cast<std::uintptr_t>(p.down), p.experts, p.hidden, p.intermediate) : nullptr;
    if (!layer) {
        profile::record_decline({"STRIX_MOE_H32_IMAGE", "1", "stored experts", profile::DeclineOrigin::backend, "",
                                 std::string("phase=prefill ") + (!images ? "no H32 image loaded" : "no image of this layer")},
                                std::cerr);
        return;
    }
    p.gate_type = p.up_type = p.down_type = moe_core::h32::gguf_type;
    p.gate = layer->image[0];
    p.up = layer->image[1];
    p.down = layer->image[2];
    p.compact_rawdots = false;
}
// The pack prompt binding (prompt_rot_lut; strix/moe_rot_lut_prompt_plan.hpp): the three routed banks of the step's
// layer when they are a bound rot-lut pack the envelope's FP16 tile can run. False keeps the step on its incumbent
// selection: silently only for a layer outside the pack; a bound layer the binding does not take writes one
// strix-decline/v1 row naming why (moe_rot_lut_prompt::step_decision, the host-tested rule this function walks).
//
// The lookups are the binding's own (hip_rot_lut::find_bound_prompt): a prompt walk runs its rows inside a reference
// scope, where find_bound answers nothing, and declares that scope with hip_rot_lut::PromptWalkScope so this step
// still reaches the pack. An A8 envelope union step (the default prompt organization of an A8 expert configuration)
// is taken like an exact union step: the pack pass reads only the BF16 rows, routes and route weights of the envelope.
static bool prompt_rot_lut_banks(const HipMoeExpertsLauncherConfig& config, const ExactKnownRows<>& x, std::uint32_t count,
    RotLutRoutedBanks& owners, moe_q4k_a8::known_rows::RotLutPromptBanks& banks) {
    if (!config.prompt_rot_lut || x.rows.empty() || hip_rot_lut::bound_count() == 0U) return false;
    const auto& t = x.rows.front().tensors;
    if (t.fused_gate_up) return false;
    const auto find = [&](const RuntimeTensorBinding* b, unsigned rows, unsigned columns) {
        return hip_rot_lut::find_bound_prompt(reinterpret_cast<const void*>(b->address), rows, columns, config.expert_count);
    };
    owners = {find(t.gate.runtime, config.intermediate_size, config.hidden_size),
        find(t.up.runtime, config.intermediate_size, config.hidden_size),
        find(t.down.runtime, config.hidden_size, config.intermediate_size)};
    moe_rot_lut_prompt::Step step;
    step.geometry = {config.hidden_size, config.intermediate_size, config.expert_count, config.top_k};
    step.rows = count;
    step.registered = hip_rot_lut::registered(reinterpret_cast<const void*>(t.gate.runtime->address));
    step.gate_bits = owners.gate ? owners.gate->view.bits : 0U;
    step.up_bits = owners.up ? owners.up->view.bits : 0U;
    step.down_bits = owners.down ? owners.down->view.bits : 0U;
    step.tables = owners.gate && owners.up && owners.down && owners.gate->tables && owners.up->tables && owners.down->tables;
    step.route_prune = config.prefill_moe_route_prune.active();
    step.a8_union = x.a8_rows;
    const auto scope = hip_rot_lut::prompt_scope();
    const auto decision = moe_rot_lut_prompt::step_decision(true, scope, step);
    if (!decision.pack) {
        if (decision.decline)
            hip_rot_lut::record_site_decline("routed_experts", std::string("phase=prefill pack prompt binding: ") + decision.decline +
                moe_rot_lut_prompt::scope_suffix(scope));
        owners = {};
        return false;
    }
    const auto bank = [](const hip_rot_lut::BoundMatrix& m) {
        return moe_q4k_a8::known_rows::RotLutPromptBank{m.view.tiles, m.view.row_scale, m.tables, m.view.bits};
    };
    banks = {bank(*owners.gate), bank(*owners.up), bank(*owners.down)};
    return true;
}
static moe_q4k_a8::known_rows::KQuantPromptRows kquant_prompt_rows(const HipMoeExpertsLauncherConfig& config,
    const ExactKnownRows<>& x, std::uint32_t count) {
    const auto& t = x.rows.front().tensors;
    moe_q4k_a8::known_rows::KQuantPromptRows p;
    p.rows = count; p.hidden = config.hidden_size; p.intermediate = config.intermediate_size;
    p.experts = config.expert_count; p.top_k = config.top_k;
    p.gate_type = t.gate.manifest->ggml_type; p.up_type = t.up.manifest->ggml_type; p.down_type = t.down.manifest->ggml_type;
    p.gate = static_cast<const unsigned char*>(x.gate); p.up = static_cast<const unsigned char*>(x.up);
    p.down = static_cast<const unsigned char*>(x.down);
    p.input = {x.hidden.base, x.hidden.row * sizeof(std::uint16_t)};
    p.routes = {x.routes.base, x.routes.row * sizeof(std::uint32_t)};
    p.route_weights = {x.weights.base, x.weights.row * sizeof(float)};
    p.output = {x.output.base, x.output.row * sizeof(std::uint16_t)};
    p.compact_rawdots = config.prompt_kquant_wmma_bf16;
    if (config.prompt_kquant_bf16_code)
        p.operand = moe_q4k_a8::known_rows::KQuantPromptOperand::Bf16CodeScale;
    else if (config.prompt_kquant_bf16_activation)
        p.operand = config.prompt_kquant_bf16_activation_da16 ? moe_q4k_a8::known_rows::KQuantPromptOperand::Bf16ActivationDa16
                                                              : moe_q4k_a8::known_rows::KQuantPromptOperand::Bf16Activation;
    return p;
}
// One decision for preflight and launch: the envelope runs only when its contract, the reservation made at window setup
// and the route plan (no route prune) admit the step; otherwise the step keeps the exact chain (witness once).
static bool kquant_prompt_selected(const HipMoeExpertsLauncherConfig& config, const moe_q4k_a8::known_rows::KQuantPromptRows& p) {
    const char* why = !moe_q4k_a8::known_rows::kquant_prompt_supported(p) ? "weights/geometry/rows outside the envelope" :
        !moe_q4k_a8::known_rows::kquant_prompt_ready(p) ? "not reserved at setup" :
        config.prefill_moe_route_prune.active() ? "route prune" : nullptr;
    if (why) {
        // The process decline log keeps one row per distinct reason (strix-decline/v1).
        profile::record_decline({"STRIX_QWEN_PROMPT_MOE_WMMA", "on", "exact chain", profile::DeclineOrigin::backend, "",
                                 std::string("phase=prefill ") + why},
                                std::cerr);
    }
    return !why;
}
#endif
void moe_experts_known_prefill_exact_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window, MoeExactSerialScratch serial) {
    (void)prepare_exact_known_rows(rows, config, window, serial, true);
}
void moe_experts_known_prefill_exact_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window, MoeExactSerialScratch serial) {
    const auto count = static_cast<std::uint32_t>(rows.size());
    // PF-2: a merge still pending here was not taken by its HC step; it runs before this step reuses the pass scratch.
    (void)moe_experts_known_prefill_deferred_merge_flush();
    const auto x = prepare_exact_known_rows(rows, config, window, serial, true);
    // A step the envelope does not run keeps its serial arithmetic: the exact chain, or the A8 row launcher for an A8
    // envelope union step.
    const auto declined = [&] {
        if (x.a8_rows) a8_serial_rows_enqueue(rows, config, x, count);
        else exact_known_rows_enqueue(config, x, count, 0U, true);
    };
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    // A8 envelope union step scope (q51_known_rows::a8_envelope_step_in_scope): the plan's recorded scope
    // (CompiledKnownPrefixPrefill::a8_envelope_min_rows, opt-in STRIX_PROMPT_A8_ENVELOPE_MIN_ROWS); a step below it runs
    // the serial A8 row launcher. A scope that differs from the process scope fails closed: the plan identity and the
    // route receipt would name another form.
    if (x.a8_rows) {
        if (config.a8_envelope_min_rows != q51_known_rows::a8_envelope_min_rows_requested())
            throw std::logic_error("A8 envelope union step: the plan's step scope differs from the process scope");
        if (!q51_known_rows::a8_envelope_step_in_scope(count, config.a8_envelope_min_rows)) {
            declined();
            return;
        }
    }
    auto p = kquant_prompt_rows(config, x, count);
    // A layer of a bound rot-lut pack under the pack prompt binding: the envelope's pass, CSR and merge on the pack's
    // own tiles (no stored weight, W4A4 image or H32 image is read; FP16 product operand).
    RotLutRoutedBanks pack_owners;
    moe_q4k_a8::known_rows::RotLutPromptBanks pack_banks;
    const bool pack = prompt_rot_lut_banks(config, x, count, pack_owners, pack_banks);
    if (pack) {
        p.rot_lut = &pack_banks;
        p.operand = moe_q4k_a8::known_rows::KQuantPromptOperand::F16Product;
    } else {
        const bool native_h32 = moe_core::h32::paired(p.gate_type, p.up_type, p.down_type);
        if (!config.prompt_kquant_wmma || !kquant_prompt_runtime_admitted(native_h32, strix::q4k_a8_runtime_enabled())) {
            declined();
            return;
        }
        p.w4a4 = prompt_w4a4_image(config, rows.front().resources->model_weights, p);
        prompt_h32_image(config, rows.front().resources->model_weights, p);
        // The operand is part of the admission (the Q5_1 down triplet has no BF16 code operand): set it before selecting.
        if (config.prompt_kquant_bf16_code)
            p.operand = moe_q4k_a8::known_rows::KQuantPromptOperand::Bf16CodeScale;
        // Compact BF16 slots on the Q5_1 down triplet (STRIX_PREFILL_MOE_KQUANT_BF16): the mi DA16 down writes them where
        // its schedule admits (strix/moe_q51_prompt_plan.hpp); otherwise the step keeps the envelope with FP32 slots and
        // one decline row names why (never the exact chain: the reservation sized the FP32 image for that case).
        if (const char* why = moe_q4k_a8::known_rows::kquant_prompt_q51_route_bf16_refusal(p)) {
            profile::record_decline({"STRIX_PREFILL_MOE_KQUANT_BF16", "1", "FP32 slots", profile::DeclineOrigin::backend, "",
                                     std::string("phase=prefill Q5_1 down triplet: ") + why},
                                    std::cerr);
            p.compact_rawdots = false;
        }
    }
    if (!kquant_prompt_selected(config, p)) {
        if (pack)
            hip_rot_lut::record_site_decline("routed_experts",
                "phase=prefill pack prompt binding: the prompt envelope did not admit the step");
        declined();
        return;
    }
    const auto stream = hip_execution_stream();
    check_hip(hipPeekAtLastError(), "prompt MoE WMMA stale error");
    const std::uint32_t E = config.expert_count, K = config.top_k;
    const auto at = [&](std::uint64_t offset) { return reinterpret_cast<std::uint32_t*>(x.arena + offset); };
    auto* status = at(x.layout.status);
    const std::uint32_t summary_first = count > 8U ? count - 8U : 0U, summary_rows = count - summary_first;
    exact_rows_plan<false>(summary_rows, exact_rows_from(x.routes, summary_first), exact_rows_from(x.weights, summary_first), K, E,
        summary_rows, summary_rows, x.arena, x.layout, stream, "prompt MoE WMMA union clear", "prompt MoE WMMA summary");
    p.status_or = status;
    p.defer_merge = config.prompt_defer_routed_merge;
    moe_q4k_a8::known_rows::enqueue_kquant_prompt(p, stream);
    if (pack) hip_rot_lut::prompt_launches.fetch_add(1U, std::memory_order_relaxed);
    // PF-2: a deferred merge ORs the row statuses into the status word later; its owner publishes then.
    if (moe_q4k_a8::known_rows::kquant_prompt_deferred_merge()) return;
    enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
#else
    declined();
#endif
}
const moe_merge::DeferredMerge* moe_experts_known_prefill_deferred_merge() noexcept {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    return moe_q4k_a8::known_rows::kquant_prompt_deferred_merge();
#else
    return nullptr;
#endif
}
void moe_experts_known_prefill_deferred_merge_fused() {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    const auto* merge = moe_q4k_a8::known_rows::kquant_prompt_deferred_merge();
    if (!merge) return;
    const auto* status = merge->status_or;
    (void)moe_q4k_a8::known_rows::kquant_prompt_deferred_merge_fused();
    if (status) enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
#endif
}
bool moe_experts_known_prefill_deferred_merge_flush() {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    const auto* merge = moe_q4k_a8::known_rows::kquant_prompt_deferred_merge();
    if (!merge) return false;
    const auto* status = merge->status_or;
    (void)moe_q4k_a8::known_rows::kquant_prompt_flush_deferred_merge();
    if (status) enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
    return true;
#else
    return false;
#endif
}
const char* moe_experts_known_prefill_deferred_merge_combine(const void* shared, std::uint64_t shared_stride,
    const void* routed, std::uint64_t routed_stride, void* combined, std::uint64_t combined_stride, std::uint32_t rows) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    const auto* merge = moe_q4k_a8::known_rows::kquant_prompt_deferred_merge();
    if (!merge) return "no merge is pending";
    const auto* status = merge->status_or;
    if (const char* why = moe_q4k_a8::known_rows::kquant_prompt_combine_deferred_merge(shared, shared_stride, routed,
            routed_stride, combined, combined_stride, rows))
        return why;
    // Publishes the step status after the fused combine's merge, as the standalone merge's owner does.
    if (status) enqueue_deferred_moe_status(status, DeferredMoeDomain::legacy);
    return nullptr;
#else
    (void)shared; (void)shared_stride; (void)routed; (void)routed_stride; (void)combined; (void)combined_stride; (void)rows;
    return "the K-quant prompt runtime is not built";
#endif
}
void moe_experts_known_prefill_deferred_merge_drop() noexcept {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    (void)moe_q4k_a8::known_rows::kquant_prompt_drop_deferred_merge();
#endif
}
bool moe_experts_known_window_wmma_q51_cohort(const HipMoeExpertsLauncherConfig& config, std::size_t rows) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    return config.q4k_a8g32_gate_up && config.grouped_exact_q51_down && config.q51_slot_parallel_down &&
        config.deferred_moe_status && config.activation==HipActivationStorage::bf16 &&
        !config.a8_down_q51 && !config.a8_down_q80 && rows<=moe_q4k_a8::known_rows::max_union_rows &&
        rows%2U==0U && moe_q4k_a8::wmma_window_shape(config.hidden_size,config.intermediate_size,
            static_cast<unsigned>(rows)) && moe_q4k_a8::wmma_window_enabled();
#else
    (void)config; (void)rows;
    return false;
#endif
}
bool moe_experts_known_window_q51_cohort(const HipMoeExpertsLauncherConfig& config, std::size_t rows) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    // Opt-in (STRIX_MOE_COHORT_UNION_CSR=1) until the served C8 round is measured again on this tree; off keeps
    // per-chunk routed experts.
    static const bool csr = strix::envcfg::flag("STRIX_MOE_COHORT_UNION_CSR", false, strix::EnvFlagMatch::exact);
    const bool profile = config.q4k_a8g32_gate_up && config.grouped_exact_q51_down && config.q51_slot_parallel_down &&
        config.deferred_moe_status && config.activation==HipActivationStorage::bf16 &&
        !config.a8_down_q51 && !config.a8_down_q80;
    return profile && moe_core::decode_cohort_float_union_body(rows, moe_q4k_a8::known_rows::max_union_rows,
        moe_experts_known_window_wmma_q51_cohort(config, rows), csr) != moe_core::DecodeCohortUnionBody::none;
#else
    (void)config; (void)rows;
    return false;
#endif
}
bool moe_experts_known_window_wmma_q51_layer(const ExecutionDispatchContext& row,
    const HipMoeExpertsLauncherConfig& config) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    const auto p=prepare_moe_experts(row,const_cast<HipMoeExpertsLauncherConfig*>(&config));
    const auto& t=p.tensors;
    return p.quantized && p.quantized->slot_parallel_q51 && !t.fused_gate_up &&
        t.gate.manifest->ggml_type==12U && t.up.manifest->ggml_type==12U && t.down.manifest->ggml_type==7U;
#else
    (void)row; (void)config;
    return false;
#endif
}
bool moe_experts_known_window_exact_cohort_layer(const ExecutionDispatchContext& row,
    const HipMoeExpertsLauncherConfig& config) {
    const auto p = prepare_moe_experts(row, const_cast<HipMoeExpertsLauncherConfig*>(&config));
    const auto& t = p.tensors;
    return !t.fused_gate_up && moe_core::moe_wave_rows_triplet(
        t.gate.manifest->ggml_type, t.up.manifest->ggml_type, t.down.manifest->ggml_type);
}

void moe_experts_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& workspace, MoeExactSerialScratch serial) {
    bool stored_fallback = false;
    const bool rot_lut = rot_lut_window_layer(rows, config, &stored_fallback);
    if (stored_fallback) {
        stored_rot_lut_window_rows(rows, config, workspace, 0U, false);
        return;
    }
    if (rot_lut || moe_exact_window_rows_profile(config)) {
        (void)prepare_exact_known_rows(rows, config, workspace, serial, false, rot_lut);
        return;
    }
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    strix::require_q4k_a8_runtime("known-window routed rows require built A8 runtime");
    (void)prepare_known_moe_rows(rows,config,workspace);
#else
    (void)rows; (void)config; (void)workspace;
    throw std::invalid_argument("known-window routed rows require built A8 runtime");
#endif
}
void moe_experts_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& workspace, std::uint32_t active_rows,
    MoeExactSerialScratch serial) {
    // The exact profile, or a layer the bound rot-lut pack serves under A8 (rot_lut_window_layer): the exact union.
    bool stored_fallback = false;
    const bool rot_lut = rot_lut_window_layer(rows, config, &stored_fallback);
    if (stored_fallback) {
        stored_rot_lut_window_rows(rows, config, workspace, active_rows, true);
        return;
    }
    if (rot_lut || moe_exact_window_rows_profile(config)) {
        const auto count = static_cast<std::uint32_t>(rows.size());
        const auto enqueue = [&]<template <class> class Addr>(const ExactKnownRows<Addr>& x) {
            if (exact_known_rows_enqueue(config, x, count, active_rows)) return;
            stored_rot_lut_window_rows(rows, config, workspace, active_rows, true);
        };
        if (known_window_cohort_active())
            enqueue(prepare_exact_known_rows<true, ExactCohortAddr>(rows, config, workspace, {}, false, rot_lut));
        else
            enqueue(prepare_exact_known_rows(rows, config, workspace, serial, false, rot_lut));
        return;
    }
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    strix::require_q4k_a8_runtime("known-window routed rows require built A8 runtime");
    const auto prepared=prepare_known_moe_rows(rows,config,workspace);
    known_moe_rows_enqueue(rows,config,prepared,nullptr,nullptr,active_rows);
#else
    (void)rows; (void)config; (void)workspace; (void)active_rows;
    throw std::invalid_argument("known-window routed rows require built A8 runtime");
#endif
}
bool moe_experts_known_window_rows_launch_combined(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& workspace,
    std::span<const void* const> combine_shared, std::span<const void* const> combine_routed,
    std::span<void* const> combine_output, const std::function<void()>& before_commit, std::uint32_t active_rows) {
    // The exact rows (and a rot-lut layer's exact union under A8) keep their separate commit.
    bool stored_fallback = false;
    const bool rot_lut = rot_lut_window_layer(rows, config, &stored_fallback);
    if (moe_exact_window_rows_profile(config) || rot_lut || stored_fallback) return false;
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    strix::require_q4k_a8_runtime("known-window routed rows require built A8 runtime");
    const auto prepared=prepare_known_moe_rows(rows,config,workspace);
    const auto count=static_cast<std::uint32_t>(rows.size());
    const auto decline=[](const char* why) {
        if (::strix::levers::raw("STRIX_WINDOW_FOLD_VERBOSE")) std::fprintf(stderr, "window commit + combine fold declined: %s\n", why);
        return false;
    };
    if (combine_shared.size()!=count || combine_routed.size()!=count || combine_output.size()!=count)
        return decline("row counts differ");
    const auto at=[](const void* x){return reinterpret_cast<std::uintptr_t>(x);};
    const std::uint64_t row_bytes=static_cast<std::uint64_t>(config.hidden_size)*2U;
    const auto overlap=[](std::uintptr_t a,std::uint64_t an,std::uintptr_t b,std::uint64_t bn){return a<b+bn && b<a+an;};
    KnownMoeCombineHost combine{};
    for (std::uint32_t t=0;t<count;++t) {
        // The combine reads this step's routed output rows; outputs are BF16 rows.
        if (combine_routed[t]!=prepared.device.output[t]) return decline("the combine does not read the routed output");
        combine.shared[t]=static_cast<const std::uint16_t*>(combine_shared[t]);
        combine.combined[t]=static_cast<std::uint16_t*>(combine_output[t]);
    }
    // Each element's thread reads its shared and routed values and the accumulation before storing the
    // combined value: a combined row may replace its own row's shared or routed row exactly, nothing else.
    for (std::uint32_t t=0;t<count;++t) {
        const auto c=at(combine.combined[t]);
        for (std::uint32_t o=0;o<count;++o) {
            const auto acc=at(prepared.device.accumulation[o]);
            if (overlap(c,row_bytes,acc,static_cast<std::uint64_t>(config.hidden_size)*4U)) return decline("combined row aliases an accumulation");
            for (const auto x:{at(combine.shared[o]),at(prepared.device.output[o]),at(combine.combined[o])}) {
                if (o==t && x==c) continue;
                if (overlap(c,row_bytes,x,row_bytes)) return decline("combined row aliases another row");
            }
        }
    }
    known_moe_rows_enqueue(rows,config,prepared,&combine,&before_commit,active_rows);
    return true;
#else
    (void)rows; (void)config; (void)workspace; (void)combine_shared; (void)combine_routed; (void)combine_output; (void)before_commit; (void)active_rows;
    throw std::invalid_argument("known-window routed rows require built A8 runtime");
#endif
}
void moe_experts_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window, const q51_known_rows::Workspace& prefill) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    strix::require_q4k_a8_runtime("known prefill routed rows require built A8 runtime");
    (void)prepare_known_moe_prefill(rows,config,window,prefill);
#else
    (void)rows; (void)config; (void)window; (void)prefill;
    throw std::invalid_argument("known prefill routed rows require built A8 runtime");
#endif
}
void moe_experts_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipMoeExpertsLauncherConfig& config, const q51_known_rows::Workspace& window, const q51_known_rows::Workspace& prefill) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    strix::require_q4k_a8_runtime("known prefill routed rows require built A8 runtime");
    const auto prepared=prepare_known_moe_prefill(rows,config,window,prefill);
    known_moe_prefill_enqueue(static_cast<std::uint32_t>(rows.size()),config,prepared);
#else
    (void)rows; (void)config; (void)window; (void)prefill;
    throw std::invalid_argument("known prefill routed rows require built A8 runtime");
#endif
}
std::array<double, 2> known_moe_commit_combine_selftest(std::uint32_t rows, std::uint32_t flavor, std::uint32_t seed) {
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
    strix::require_q4k_a8_runtime("commit + combine self-test requires built A8 runtime");
    constexpr std::uint32_t hidden = 2560U, header_words = 64U, half = hidden / 2U;
    if (rows == 0U || rows > 8U || flavor > 8U) throw std::invalid_argument("commit + combine self-test: rows or flavor");
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(seed) << 19U) ^ (static_cast<std::uint64_t>(flavor) << 3U);
    const auto next = [&] { state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U; return state; };
    // NaNs keep payload bits above bit 16 (they survive the BF16 store): quiet and signalling, both signs.
    const auto nan32 = [&] {
        const auto payload = static_cast<std::uint32_t>(next() % 0x7fU + 1U) << 16U | static_cast<std::uint32_t>(next() & 0xffffU);
        return (next() % 2U ? 0x80000000U : 0U) | 0x7f800000U | payload;
    };
    const auto special32 = [&]() -> std::uint32_t {
        switch (next() % 8U) {
        case 0: return 0x7f800000U; case 1: return 0xff800000U; case 2: return static_cast<std::uint32_t>(next() % 0x7fffffU + 1U);
        case 3: return 0x80000000U; case 4: return 0x7f7fffffU; case 5: return 0x7f7f8000U; default: return nan32();
        }
    };
    const auto finite32 = [&] {
        const float v = static_cast<float>(static_cast<double>(next() >> 40U) / 16777216.0 * 16.0 - 8.0);
        std::uint32_t u; std::memcpy(&u, &v, 4); return u;
    };
    const bool specials = flavor != 0U;
    const auto value32 = [&] { return specials && next() % 2U ? special32() : finite32(); };
    const auto value16 = [&] { return static_cast<std::uint16_t>(value32() >> 16U); };
    // Per row: status, accumulation (F32), routed output, shared and combined rows (BF16); then the CSR header and D1.
    const std::uint64_t row_words = 1U + hidden + 3U * half;
    const std::uint64_t words = row_words * rows + header_words + 2U;
    std::vector<std::uint32_t> image(words);
    const auto bad = static_cast<std::uint32_t>(next() % rows);
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto* row = image.data() + r * row_words;
        row[0] = flavor == 3U && r == bad ? 2U : flavor == 5U && r == bad ? 8U : 0U;
        for (std::uint32_t i = 0; i < hidden; ++i) row[1U + i] = value32();
        // Flavor 2: BF16 rounding ties, carries into the exponent and overflow to Inf.
        if (flavor == 2U)
            for (std::uint32_t i = 0; i < hidden; ++i) {
                const auto pick = next() % 4U;
                row[1U + i] = (next() % 2U ? 0x80000000U : 0U) | (pick == 0U ? 0x7f7f8000U : pick == 1U ? 0x3f7fffffU :
                    0x3f808000U + static_cast<std::uint32_t>(next() % 3U) * 0x8000U);
            }
        for (std::uint32_t i = 0; i < 3U * half; ++i) row[1U + hidden + i] = static_cast<std::uint32_t>(value16()) | static_cast<std::uint32_t>(value16()) << 16U;
    }
    auto* header = image.data() + row_words * rows;
    for (std::uint32_t i = 0; i < 24U; ++i) header[i] = i == 0U ? 0U : static_cast<std::uint32_t>(next() % 97U);
    if (flavor == 4U) header[0] = 1U;
    // Flavor 8: every shared and routed element is a NaN pair (shared payload vs routed payload).
    if (flavor == 8U)
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto* row = image.data() + r * row_words;
            for (std::uint32_t i = 0; i < hidden; ++i) row[1U + i] = nan32();
            for (std::uint32_t i = 0; i < half; ++i)
                row[1U + hidden + half + i] = (nan32() >> 16U) | (nan32() & 0xffff0000U);
        }
    std::uint32_t* device[2] = {};
    for (auto& d : device) {
        check_hip(hipMalloc(&d, words * 4U), "commit + combine self-test allocation");
        check_hip(hipMemcpy(d, image.data(), words * 4U, hipMemcpyHostToDevice), "commit + combine self-test upload");
    }
    struct Arm { KnownMoeRowsDevice view{}; KnownMoeCsrDevice csr{}; KnownMoeCombineDevice combine{}; ElementwiseRowsViews views{}; std::uint32_t* record; };
    const auto arm = [&](std::uint32_t* base) {
        Arm a{};
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto* row = base + r * row_words;
            a.view.status[r] = row;
            a.view.accumulation[r] = reinterpret_cast<float*>(row + 1U);
            a.view.output[r] = reinterpret_cast<std::uint16_t*>(row + 1U + hidden);
            auto* shared = reinterpret_cast<std::uint16_t*>(row + 1U + hidden + half);
            // Flavors 6 / 7: the combined row replaces the row's shared / routed row in place.
            auto* combined = flavor == 6U ? shared : flavor == 7U ? a.view.output[r] : reinterpret_cast<std::uint16_t*>(row + 1U + hidden + 2U * half);
            a.combine.shared[r] = shared; a.combine.combined[r] = combined;
            a.views.first[r] = shared; a.views.second[r] = a.view.output[r]; a.views.output[r] = combined;
        }
        a.views.count = rows;
        a.csr.header = base + row_words * rows;
        a.record = a.csr.header + header_words;
        return a;
    };
    const auto off = arm(device[0]), on = arm(device[1]);
    const dim3 grid((hidden + 255U) / 256U, rows);
    STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_rows_commit_kernel<>, grid, dim3(256), 0, nullptr, off.view, off.csr, rows, hidden, off.record);
    check_hip(hipGetLastError(), "commit + combine self-test commit");
    moe_combine_known_window_testing_launch(off.views, hidden);   // no launch scope: the null stream, as the kernels above
    STRIX_HIP_LAUNCH_GGL(Wave32, known_moe_rows_commit_combine_kernel<true>, grid, dim3(256), 0, nullptr, on.view, on.csr, rows, hidden, on.record,
        on.combine);
    check_hip(hipGetLastError(), "commit + combine self-test launch");
    check_hip(hipDeviceSynchronize(), "commit + combine self-test sync");
    std::vector<std::uint32_t> x(words), y(words);
    check_hip(hipMemcpy(x.data(), device[0], words * 4U, hipMemcpyDeviceToHost), "read");
    check_hip(hipMemcpy(y.data(), device[1], words * 4U, hipMemcpyDeviceToHost), "read");
    for (auto* d : device) check_hip(hipFree(d), "free");
    double differing = 0;
    for (std::uint64_t i = 0; i < words; ++i) if (x[i] != y[i]) differing += 1.0;
    return {static_cast<double>(words), differing};
#else
    (void)rows; (void)flavor; (void)seed;
    throw std::invalid_argument("commit + combine self-test requires built A8 runtime");
#endif
}
#endif  // part 6
#if STRIX_MOE_EXPERTS_IN(0)
std::array<double, 4> moe_exact_grouped_selftest(std::uint32_t rows, std::uint32_t down_ggml_type, std::uint32_t seed,
    std::uint32_t chunk_rows, int tile_mode, std::uint32_t top_k) {
    // Qwen4-35B-A3B routed geometry; BF16 streams; separate Q4_K gate/up; Q4_K, Q5_K, Q6_K or Q5_1 down (the Q4_K file).
    HipMoeExpertsLauncherConfig c{};
    c.hidden_size = 2048U; c.intermediate_size = 512U; c.expert_count = 256U; c.top_k = top_k;
    c.expansion = moe::resolve_expansion(8U, top_k, c.expert_count, moe::NormScale::eq4);
    const std::uint32_t H = c.hidden_size, I = c.intermediate_size, E = c.expert_count, K = c.top_k;
    if (rows == 0U || rows > 8192U ||
        (down_ggml_type != 12U && down_ggml_type != 13U && down_ggml_type != 14U && down_ggml_type != 7U))
        throw std::invalid_argument("exact grouped self-test: rows 1..8192, down type 7, 12, 13 or 14");
    if (chunk_rows > 8192U) throw std::invalid_argument("exact grouped self-test: chunk rows 0..8192");
    const auto chunk = moe_core::ExactGroupedGeometry{H, I, E, K}.fit(chunk_rows ? chunk_rows : rows, UINT64_MAX).chunk_rows;
    std::uint64_t state = 0x2545f4914f6cdd1dULL ^ (static_cast<std::uint64_t>(seed) << 21U) ^ rows;
    const auto next = [&] { state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U; return state; };
    const auto kblocks = [&](std::uint64_t blocks, std::uint32_t block_bytes) {
        std::vector<std::uint8_t> b(blocks * block_bytes);
        for (auto& x : b) x = static_cast<std::uint8_t>(next() & 0xffU);
        for (std::uint64_t i = 0; i < blocks; ++i) {
            const auto d = static_cast<std::uint16_t>(0x1400U + next() % 0xc00U), m = static_cast<std::uint16_t>(0x1400U + next() % 0xc00U);
            std::memcpy(&b[i * block_bytes], &d, 2); std::memcpy(&b[i * block_bytes + 2U], &m, 2);
        }
        return b;
    };
    const auto gate = kblocks(static_cast<std::uint64_t>(E) * I * (H / 256U), sizeof(Q4KBlock));
    const auto up = kblocks(static_cast<std::uint64_t>(E) * I * (H / 256U), sizeof(Q4KBlock));
    constexpr std::uint32_t q6k_block = 210U;  // ql[128] qh[64] scales[16] d (FP16 at byte 208)
    // Q5_1: 32-element blocks with FP16 d and m in the first four bytes (kblocks writes both).
    auto down = down_ggml_type == 7U ? kblocks(static_cast<std::uint64_t>(E) * H * (I / 32U), sizeof(Q51Block)) :
        kblocks(static_cast<std::uint64_t>(E) * H * (I / 256U),
            down_ggml_type == 12U ? sizeof(Q4KBlock) : down_ggml_type == 13U ? sizeof(Q5KBlock) : q6k_block);
    if (down_ggml_type == 14U)
        for (std::size_t i = 0; i < down.size(); i += q6k_block) {
            const auto d = static_cast<std::uint16_t>(0x1400U + next() % 0xc00U);
            std::memcpy(&down[i + 208U], &d, 2);
        }
    std::vector<std::uint16_t> input(static_cast<std::size_t>(rows) * H);
    for (auto& x : input) {
        const float v = static_cast<float>(static_cast<double>(next() >> 40U) / 16777216.0 * 6.0 - 3.0);
        std::uint32_t u; std::memcpy(&u, &v, 4); x = static_cast<std::uint16_t>(u >> 16U);
    }
    std::vector<std::uint32_t> route(static_cast<std::size_t>(rows) * K);
    std::vector<float> weight(route.size());
    if (c.expansion.active()) {
        // Different per-row masses and overlapping expert sets across chunk boundaries.
        for (std::uint32_t r = 0; r < rows; ++r) {
            auto* ids = route.data() + r * K;
            auto* ranked = weight.data() + r * K;
            for (std::uint32_t s = 0; s < K; ++s) {
                ids[s] = (r + 37U * s) % E;
                ranked[s] = 0.125F / static_cast<float>(1U + s + r % 5U);
            }
            moe::RouteMass mass;
            if (!moe::finalize_expanded_route(c.expansion, E, ids, ranked, ranked, mass))
                throw std::logic_error("exact grouped self-test: invalid expanded row");
        }
    } else {
        for (std::size_t i = 0; i < route.size(); ++i) {
            route[i] = static_cast<std::uint32_t>(next() % E);
            weight[i] = static_cast<float>(static_cast<double>(next() >> 40U) / 16777216.0 * 0.3);
        }
    }
    std::vector<void*> owned;
    const auto upload = [&](const void* host, std::size_t bytes) {
        void* d = nullptr; check_hip(hipMalloc(&d, bytes), "exact grouped self-test allocation");
        if (host) check_hip(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice), "exact grouped self-test upload");
        owned.push_back(d); return d;
    };
    const auto* dg = upload(gate.data(), gate.size()); const auto* du = upload(up.data(), up.size());
    const auto* dd = upload(down.data(), down.size());
    auto* din = static_cast<std::uint16_t*>(upload(input.data(), input.size() * 2U));
    auto* droute = static_cast<std::uint32_t*>(upload(route.data(), route.size() * 4U));
    auto* dweight = static_cast<float*>(upload(weight.data(), weight.size() * 4U));
    const std::size_t out_bytes = static_cast<std::size_t>(rows) * H * 2U;
    auto* serial_out = static_cast<std::uint16_t*>(upload(nullptr, out_bytes));
    auto* grouped_out = static_cast<std::uint16_t*>(upload(nullptr, out_bytes));
    check_hip(hipMemset(serial_out, 0x5a, out_bytes), "self-test poison"); check_hip(hipMemset(grouped_out, 0xa5, out_bytes), "self-test poison");
    auto* serial_ws = static_cast<float*>(upload(nullptr, (2U * I + H) * 4U + 4U));
    const auto ws_bytes = exact_grouped_workspace_bytes(std::min(rows, chunk), c);  // one chunk, as the full-T prompt step
    void* grouped_ws = upload(nullptr, ws_bytes);
    hipEvent_t ev[3];
    for (auto& e : ev) check_hip(hipEventCreate(&e), "self-test event");
    // Serial: launch_typed's sequence per row (separate gate/up), the kernels and grids of the row loop.
    check_hip(hipEventRecord(ev[0], nullptr), "self-test event");
    const auto down_kind = down_ggml_type == 12U ? WeightKind::q4_k : down_ggml_type == 13U ? WeightKind::q5_k :
        down_ggml_type == 7U ? WeightKind::q5_1 : WeightKind::q6_k;
    for (std::uint32_t r = 0; r < rows; ++r) {
        auto* acc = serial_ws + 2U * I; auto* status = reinterpret_cast<std::uint32_t*>(acc + H);
        check_hip(hipMemsetAsync(acc, 0, H * 4U + 4U, nullptr), "self-test clear");
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(validate_routes_kernel<false>), dim3(1), dim3(kThreads), 0, nullptr, droute + r * K, dweight + r * K, K, E, status,
            static_cast<std::uint32_t*>(nullptr), nullptr);
        for (std::uint32_t s = 0; s < K; ++s) {
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_projection_kernel<std::uint16_t, WeightKind::q4_k>), dim3(I), dim3(kThreads), 0, nullptr,
                din + static_cast<std::size_t>(r) * H, droute + r * K, s, dg, H, I, E, serial_ws, status, nullptr);
            STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_projection_kernel<std::uint16_t, WeightKind::q4_k>), dim3(I), dim3(kThreads), 0, nullptr,
                din + static_cast<std::size_t>(r) * H, droute + r * K, s, du, H, I, E, serial_ws + I, status, nullptr);
            STRIX_HIP_LAUNCH_GGL(Wave32, routed_activation_kernel, dim3((I + kThreads - 1U) / kThreads), dim3(kThreads), 0, nullptr, serial_ws, I, status, nullptr);
            if (down_kind == WeightKind::q4_k)
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_down_accumulate_kernel<float, WeightKind::q4_k>), dim3(H), dim3(kThreads), 0, nullptr,
                    serial_ws, droute + r * K, dweight + r * K, s, dd, I, H, E, acc, status, nullptr);
            else if (down_kind == WeightKind::q6_k)
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_down_accumulate_kernel<float, WeightKind::q6_k>), dim3(H), dim3(kThreads), 0, nullptr,
                    serial_ws, droute + r * K, dweight + r * K, s, dd, I, H, E, acc, status, nullptr);
            else if (down_kind == WeightKind::q5_1)
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_down_accumulate_kernel<float, WeightKind::q5_1>), dim3(H), dim3(kThreads), 0, nullptr,
                    serial_ws, droute + r * K, dweight + r * K, s, dd, I, H, E, acc, status, nullptr);
            else
                STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_down_accumulate_kernel<float, WeightKind::q5_k>), dim3(H), dim3(kThreads), 0, nullptr,
                    serial_ws, droute + r * K, dweight + r * K, s, dd, I, H, E, acc, status, nullptr);
        }
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(commit_experts_kernel<std::uint16_t>), dim3((H + kThreads - 1U) / kThreads), dim3(kThreads), 0, nullptr,
            acc, serial_out + static_cast<std::size_t>(r) * H, H, status, nullptr);
    }
    check_hip(hipGetLastError(), "self-test serial");
    check_hip(hipEventRecord(ev[1], nullptr), "self-test event");
    // Grouped: chunk after chunk of `chunk` rows in one chunk's scratch (exact_serial_rows_enqueue).
    for (std::uint32_t first = 0; first < rows; first += chunk)
        enqueue_exact_grouped_moe<std::uint16_t>(c, std::min(chunk, rows - first),
            {din + static_cast<std::size_t>(first) * H, H, 0}, {droute + static_cast<std::size_t>(first) * K, K, 1},
            {dweight + static_cast<std::size_t>(first) * K, K, 1}, {grouped_out + static_cast<std::size_t>(first) * H, H, 0},
            WeightKind::q4_k, dg, WeightKind::q4_k, du, false, down_kind, dd, grouped_ws, ws_bytes, nullptr, first == 0U,
            tile_mode);
    check_hip(hipEventRecord(ev[2], nullptr), "self-test event");
    check_hip(hipDeviceSynchronize(), "self-test sync");
    float serial_ms = 0.0F, grouped_ms = 0.0F;
    check_hip(hipEventElapsedTime(&serial_ms, ev[0], ev[1]), "self-test time");
    check_hip(hipEventElapsedTime(&grouped_ms, ev[1], ev[2]), "self-test time");
    std::vector<std::uint16_t> x(static_cast<std::size_t>(rows) * H), y(x.size());
    check_hip(hipMemcpy(x.data(), serial_out, out_bytes, hipMemcpyDeviceToHost), "self-test read");
    check_hip(hipMemcpy(y.data(), grouped_out, out_bytes, hipMemcpyDeviceToHost), "self-test read");
    for (auto& e : ev) check_hip(hipEventDestroy(e), "self-test event");
    for (auto* d : owned) check_hip(hipFree(d), "self-test free");
    double differing = 0;
    for (std::size_t i = 0; i < x.size(); ++i) if (x[i] != y[i]) differing += 1.0;
    return {static_cast<double>(x.size()), differing, static_cast<double>(serial_ms), static_cast<double>(grouped_ms)};
}
#endif  // part 0
} // namespace strix

namespace strix {
#if STRIX_MOE_EXPERTS_IN(0)
namespace {
void mtp_moe_range(MtpDeviceView v,std::uint64_t required,unsigned alignment) {
    if(!v.address || !v.allocation_generation || v.bytes<required || v.address%alignment ||
       v.bytes>std::numeric_limits<std::uintptr_t>::max()-v.address)
        throw std::invalid_argument("MTP routed device view is invalid");
}
bool mtp_moe_overlap(MtpDeviceView a,MtpDeviceView b){return a.address<b.address+b.bytes && b.address<a.address+a.bytes;}
HipMtpFfnGeometry mtp_moe_geometry(const ModelContract& m) {
    if(m.hidden_size>4096U || m.moe_intermediate_size>768U || m.num_experts>std::numeric_limits<std::uint32_t>::max() ||
       m.num_experts_per_token>16U)
        throw std::invalid_argument("MTP routed geometry is outside the exact MTP FFN envelope");
    return {static_cast<std::uint32_t>(m.hidden_size),static_cast<std::uint32_t>(m.moe_intermediate_size),
        static_cast<std::uint32_t>(m.num_experts),static_cast<std::uint32_t>(m.num_experts_per_token)};
}
void mtp_moe_prepare(const MtpNativeContext& c) {
    if(!c.model || !c.plan || !c.tensors || !c.resources)throw std::invalid_argument("MTP routed context is incomplete");
    c.resources->validate_stage();
    if(c.model!=&c.resources->model() || c.plan!=&c.resources->plan() || c.tensors!=&c.resources->tensors() ||
       c.position>=c.resources->context_capacity())
        throw std::invalid_argument("MTP routed context is not bound to its actual owner");
    const auto g=mtp_moe_geometry(*c.model);
    if(!hip_mtp_ffn_geometry_valid(g))throw std::invalid_argument("MTP routed geometry is outside the exact MTP FFN envelope");
    const std::uint64_t h=g.hidden,f=g.intermediate,e=g.experts,k=g.top_k;
    const auto& owner=*c.resources;const auto& t=*c.tensors;
    const auto input=owner.view(HipMtpBuffer::hidden0),out=owner.view(HipMtpBuffer::hidden2),
        temp=owner.view(HipMtpBuffer::moe_workspace),routes=owner.view(HipMtpBuffer::routes),
        rw=owner.view(HipMtpBuffer::route_weights),status=owner.view(HipMtpBuffer::status);
    mtp_moe_range(input,h*2U,2U);mtp_moe_range(out,h*2U,2U);mtp_moe_range(temp,hip_mtp_routed_temp_floats(g)*4U,4U);
    mtp_moe_range(routes,k*4U,4U);mtp_moe_range(rw,k*4U,4U);mtp_moe_range(status,4U,4U);
    std::array<MtpDeviceView,3> weights{};const std::array tensors{t.expert_gate,t.expert_up,t.expert_down};
    for(std::size_t i=0;i<tensors.size();++i){const auto pair=tensors[i];const bool down=i==2U;
        const std::vector<std::uint64_t> dims{down?f:h,down?h:f,e};
        const std::uint64_t n=dims[0]/32U*34U*dims[1]*dims[2];
        if(!pair.manifest || !pair.runtime || pair.manifest->ggml_type!=8U || pair.manifest->dimensions!=dims ||
           pair.manifest->byte_size!=n || !runtime_tensor_gpu_visible(pair.runtime->storage))
            throw std::invalid_argument("MTP routed tensors must be separate Q8 gate/up/down with exact expert geometry");
        weights[i]={pair.runtime->address,pair.runtime->bytes,pair.runtime->allocation_generation};mtp_moe_range(weights[i],n,16U);
    }
    const std::array reads{input,routes,rw};const std::array writes{out,temp,status};
    for(std::size_t i=0;i<writes.size();++i){
        for(auto read:reads)if(mtp_moe_overlap(writes[i],read))throw std::invalid_argument("MTP routed writable view aliases input");
        for(auto w:weights)if(mtp_moe_overlap(writes[i],w))throw std::invalid_argument("MTP routed writable view aliases weights");
        for(std::size_t j=0;j<i;++j)if(mtp_moe_overlap(writes[i],writes[j]))throw std::invalid_argument("MTP routed writable views overlap");
    }
}
void mtp_routed_q8_stage(const HipMtpFfnGeometry& g,const std::uint16_t* input,const std::uint32_t* routes,
    const float* rw,const void* gate,const void* up,const void* down,float* temp,std::uint32_t* status,std::uint16_t* output,
    void* raw_stream,const std::uint32_t* halt);
}
void preflight_hip_mtp_routed_experts(const MtpNativeContext& c){mtp_moe_prepare(c);}
void launch_hip_mtp_routed_experts(const MtpNativeContext& c,void* raw_stream) {
    mtp_moe_prepare(c);
    if(!raw_stream || raw_stream!=c.resources->stream())throw std::invalid_argument("MTP routed stream differs from retained owner");
    const auto stream=static_cast<hipStream_t>(raw_stream);hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(stream,&capture),"MTP routed capture query");
    if(capture!=hipStreamCaptureStatusNone)throw std::invalid_argument("MTP routed is eager only");
    check_hip(hipPeekAtLastError(),"MTP routed prior HIP error");
    const auto& o=*c.resources;const auto& t=*c.tensors;
    mtp_routed_q8_stage(mtp_moe_geometry(*c.model),reinterpret_cast<const std::uint16_t*>(o.view(HipMtpBuffer::hidden0).address),
        reinterpret_cast<const std::uint32_t*>(o.view(HipMtpBuffer::routes).address),
        reinterpret_cast<const float*>(o.view(HipMtpBuffer::route_weights).address),
        reinterpret_cast<const void*>(t.expert_gate.runtime->address),reinterpret_cast<const void*>(t.expert_up.runtime->address),
        reinterpret_cast<const void*>(t.expert_down.runtime->address),reinterpret_cast<float*>(o.view(HipMtpBuffer::moe_workspace).address),
        reinterpret_cast<std::uint32_t*>(o.view(HipMtpBuffer::status).address),
        reinterpret_cast<std::uint16_t*>(o.view(HipMtpBuffer::hidden2).address),stream,c.halt);
}
void enqueue_hip_mtp_routed_experts_q8(const std::uint16_t* input,const std::uint32_t* routes,const float* rw,
    const void* gate,const void* up,const void* down,float* temp,std::uint32_t* status,std::uint16_t* output,void* raw_stream) {
    enqueue_hip_mtp_routed_experts_q8(hip_mtp_flash_next_ffn,input,routes,rw,gate,up,down,temp,status,output,raw_stream);
}
// Same kernels for every geometry; for (2560, 640, 512, 10) the grids (640 / 3 / 2560 / 10 blocks) and the arguments
// are those of the former Flash-Next-only body.
void enqueue_hip_mtp_routed_experts_q8(const HipMtpFfnGeometry& g,const std::uint16_t* input,const std::uint32_t* routes,
    const float* rw,const void* gate,const void* up,const void* down,float* temp,std::uint32_t* status,std::uint16_t* output,
    void* raw_stream) {
    mtp_routed_q8_stage(g,input,routes,rw,gate,up,down,temp,status,output,raw_stream,nullptr);
}
namespace {
// Stage gate: `halt` is the draft chain's cut word (nullptr = ungated); every kernel below returns at entry once it is
// set, before its status read. The accumulation clear is a memset (not gated): it only zeroes this stage's scratch.
void mtp_routed_q8_stage(const HipMtpFfnGeometry& g,const std::uint16_t* input,const std::uint32_t* routes,
    const float* rw,const void* gate,const void* up,const void* down,float* temp,std::uint32_t* status,std::uint16_t* output,
    void* raw_stream,const std::uint32_t* halt) {
    if(!hip_mtp_ffn_geometry_valid(g))throw std::invalid_argument("MTP routed geometry is outside the exact MTP FFN envelope");
    const auto stream=static_cast<hipStream_t>(raw_stream);const unsigned h=g.hidden,f=g.intermediate,e=g.experts,k=g.top_k;
    auto* accumulation=temp+2U*f;
    check_hip(hipMemsetAsync(accumulation,0,static_cast<std::size_t>(h)*4U,stream),"MTP routed clear local accumulation");
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(validate_routes_kernel<false>),dim3(1),dim3(kThreads),0,stream,routes,rw,k,e,status,nullptr,halt);
    check_hip(hipGetLastError(),"MTP routed dynamic route validation");
    for(unsigned slot=0;slot<k;++slot){
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_projection_kernel<std::uint16_t,WeightKind::q8_0>),dim3(f),dim3(kThreads),0,stream,
            input,routes,slot,gate,h,f,e,temp,status,halt);
        check_hip(hipGetLastError(),"MTP routed Q8 gate");
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_projection_kernel<std::uint16_t,WeightKind::q8_0>),dim3(f),dim3(kThreads),0,stream,
            input,routes,slot,up,h,f,e,temp+f,status,halt);
        check_hip(hipGetLastError(),"MTP routed Q8 up");
        STRIX_HIP_LAUNCH_GGL(Wave32, routed_activation_kernel,dim3((f+kThreads-1U)/kThreads),dim3(kThreads),0,stream,temp,f,status,halt);
        check_hip(hipGetLastError(),"MTP routed activation");
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(selected_down_accumulate_kernel<float,WeightKind::q8_0>),dim3(h),dim3(kThreads),0,stream,
            temp,routes,rw,slot,down,f,h,e,accumulation,status,halt);
        check_hip(hipGetLastError(),"MTP routed ascending slot down");
    }
    STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(commit_experts_kernel<std::uint16_t>),dim3((h+kThreads-1U)/kThreads),dim3(kThreads),0,stream,
        accumulation,output,h,status,halt);
    check_hip(hipGetLastError(),"MTP routed BF16 final commit");
}
} // namespace
#ifdef STRIX_HAS_EXPERIMENTAL_Q4K_A8_RUNTIME
void enqueue_q4k_a8_serial_tail_for_test(bool fused, const float* rawdots, const std::uint32_t* routes,
    const float* route_weights, std::uint32_t hidden_size, std::uint32_t experts, std::uint32_t top_k,
    float* accumulation, std::uint16_t* output, std::uint32_t* status, void* record, void* stream) {
    enqueue_serial_tail_for_test(fused, rawdots, routes, route_weights, hidden_size, experts, top_k, accumulation, output, status,
        record, static_cast<hipStream_t>(stream));
}
#endif
#endif  // part 0

#if STRIX_MOE_EXPERTS_IN(6)
namespace moe_wave_rows_probe {
namespace {
struct DeviceBytes {
    void* p = nullptr;
    explicit DeviceBytes(std::size_t n) { check_hip(hipMalloc(&p, n == 0 ? 1 : n), "moe-wave-rows probe allocation"); }
    ~DeviceBytes() { if (p) static_cast<void>(hipFree(p)); }
    DeviceBytes(const DeviceBytes&) = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;
    DeviceBytes(DeviceBytes&& other) noexcept : p(std::exchange(other.p, nullptr)) {}
    DeviceBytes& operator=(DeviceBytes&&) = delete;
    [[nodiscard]] std::uintptr_t address() const noexcept { return reinterpret_cast<std::uintptr_t>(p); }
};
struct Rng {
    std::uint64_t s;
    std::uint32_t next() noexcept { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<std::uint32_t>(s >> 33U); }
    float unit() noexcept { return static_cast<float>(next() & 0xFFFFFFU) / 8388608.0F - 1.0F; }
};
std::uint32_t block_bytes(WeightKind k) {
    switch (k) {
    case WeightKind::q8_0: return static_cast<std::uint32_t>(sizeof(Q8Block));
    case WeightKind::iq4_nl:
    case WeightKind::h32_iq4_nl: return static_cast<std::uint32_t>(sizeof(IQ4NLBlock));
    case WeightKind::q5_1: return static_cast<std::uint32_t>(sizeof(Q51Block));
    case WeightKind::q4_k: return static_cast<std::uint32_t>(sizeof(Q4KBlock));
    case WeightKind::q5_k: return static_cast<std::uint32_t>(sizeof(Q5KBlock));
    case WeightKind::q6_k: return 210U;
    default: throw std::invalid_argument("moe-wave-rows probe kind outside the wave set");
    }
}
// Random codes; the FP16 scale fields (d, and m/dmin for Q5_1/K-quants) get finite normal values so no NaN payload
// can hide a difference.
std::vector<std::uint8_t> random_weights(WeightKind k, std::uint64_t bytes, Rng& rng) {
    std::vector<std::uint8_t> w(static_cast<std::size_t>(bytes));
    for (auto& b : w) b = static_cast<std::uint8_t>(rng.next() & 0xFFU);
    const auto block = block_bytes(k);
    const auto halves = k == WeightKind::q8_0 || k == WeightKind::iq4_nl || k == WeightKind::h32_iq4_nl ||
        k == WeightKind::q6_k ? 1U : 2U;
    const std::uint32_t first_half = k == WeightKind::q6_k ? 208U : 0U;  // Q6_K keeps d after ql, qh and scales
    for (std::uint64_t o = 0; o + block <= bytes; o += block)
        for (std::uint32_t h = 0; h < halves; ++h) {
            const auto bits = static_cast<std::uint16_t>(((rng.next() & 1U) << 15U) | (0x2C00U + (rng.next() % 0x0C00U)));
            std::memcpy(w.data() + o + first_half + 2U * h, &bits, 2);
        }
    return w;
}
DeviceBytes upload(const void* data, std::size_t n) {
    DeviceBytes d(n);
    check_hip(hipMemcpy(d.p, data, n, hipMemcpyHostToDevice), "moe-wave-rows probe upload");
    return d;
}
std::vector<std::uint8_t> download(const DeviceBytes& d, std::size_t n) {
    std::vector<std::uint8_t> h(n);
    check_hip(hipMemcpy(h.data(), d.p, n, hipMemcpyDeviceToHost), "moe-wave-rows probe download");
    return h;
}
std::uint64_t differing(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    std::uint64_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1U : 0U;
    return n;
}
template <typename Input>
Result run_typed(const Case& c, Rng& rng) {
    if (!moe_core::moe_wave_rows_triplet(c.gate_up_type, c.gate_up_type, c.down_type) ||
        c.top_k == 0 || c.top_k > c.experts)
        throw std::invalid_argument("moe-wave-rows probe case outside the wave set");
    const auto gk = weight_kind(c.gate_up_type), dk = weight_kind(c.down_type);
    const auto gate_bytes = required_weight_bytes(gk, c.hidden, c.intermediate, c.experts);
    const auto down_bytes = required_weight_bytes(dk, c.intermediate, c.hidden, c.experts);
    const auto gate = random_weights(gk, gate_bytes, rng), up = random_weights(gk, gate_bytes, rng);
    const auto down = random_weights(dk, down_bytes, rng);
    std::vector<Input> input(c.hidden);
    for (auto& v : input) {
        const float f = rng.unit();
        if constexpr (std::is_same_v<Input, float>) v = f;
        else { std::uint32_t bits; std::memcpy(&bits, &f, 4); v = static_cast<std::uint16_t>(bits >> 16U); }
    }
    std::vector<std::uint32_t> routes;
    while (routes.size() < c.top_k) {
        const auto e = rng.next() % c.experts;
        if (std::find(routes.begin(), routes.end(), e) == routes.end()) routes.push_back(e);
    }
    std::vector<float> route_weights(c.top_k);
    for (auto& w : route_weights) w = 0.5F * (rng.unit() + 1.0F);
    const auto slot_floats = 2ULL * c.top_k * c.intermediate;
    std::vector<float> intermediates(slot_floats);
    for (auto& v : intermediates) v = rng.unit();
    const std::uint32_t zero = 0;
    auto d_gate = upload(gate.data(), gate.size()), d_up = upload(up.data(), up.size());
    auto d_down = upload(down.data(), down.size());
    auto d_input = upload(input.data(), input.size() * sizeof(Input));
    auto d_routes = upload(routes.data(), routes.size() * 4U);
    auto d_weights = upload(route_weights.data(), route_weights.size() * 4U);
    auto d_status = upload(&zero, 4U);
    auto d_inter = upload(intermediates.data(), intermediates.size() * 4U);
    const auto slot_bytes = static_cast<std::size_t>(slot_floats * 4ULL), out_bytes = static_cast<std::size_t>(c.hidden) * 4U;
    DeviceBytes ref_slots(slot_bytes), wave_slots(slot_bytes), ref_out(out_bytes), wave_out(out_bytes);
    check_hip(hipMemset(ref_slots.p, 0x7F, slot_bytes), "probe poison");
    check_hip(hipMemset(wave_slots.p, 0xFF, slot_bytes), "probe poison");
    check_hip(hipMemset(ref_out.p, 0, out_bytes), "probe clear accumulation");
    check_hip(hipMemset(wave_out.p, 0xFF, out_bytes), "probe poison");
    RuntimeTensorBinding bg, bu, bd;
    bg.address = d_gate.address(); bg.bytes = gate_bytes;
    bu.address = d_up.address(); bu.bytes = gate_bytes;
    bd.address = d_down.address(); bd.bytes = down_bytes;
    const auto* in = static_cast<const Input*>(d_input.p);
    const auto* r = static_cast<const std::uint32_t*>(d_routes.p);
    const auto* rw = static_cast<const float*>(d_weights.p);
    const auto* st = static_cast<const std::uint32_t*>(d_status.p);
    auto* rs = static_cast<float*>(ref_slots.p);
    for (std::uint32_t slot = 0; slot < c.top_k; ++slot) {
        launch_projection_by_kind(gk, in, r, slot, bg, c.hidden, c.intermediate, c.experts,
            rs + 2ULL * slot * c.intermediate, st);
        launch_projection_by_kind(gk, in, r, slot, bu, c.hidden, c.intermediate, c.experts,
            rs + 2ULL * slot * c.intermediate + c.intermediate, st);
    }
    const auto* inter = static_cast<const float*>(d_inter.p);
    // stage_h32 arm: the production staging sequence (launch_typed wave chain): the token input and each slot's
    // activation are rotated into the H32 basis once, and the staged leaves must give the reference bits.
    const bool stage = c.stage_h32 && gk == WeightKind::h32_iq4_nl && dk == gk &&
        c.hidden % moe_core::h32::width == 0U && c.intermediate % moe_core::h32::width == 0U;
    if (c.stage_h32 && !stage) throw std::invalid_argument("moe-wave-rows probe stage_h32 needs an H32 triplet on K32 widths");
    DeviceBytes staged_in(stage ? out_bytes : 4U), staged_inter(stage ? slot_bytes : 4U);
    if (stage) {
        auto* sin = static_cast<float*>(staged_in.p);
        auto* sinter = static_cast<float*>(staged_inter.p);
        check_hip(hipMemcpy(sinter, inter, slot_bytes, hipMemcpyDeviceToDevice), "probe staged slots");
        launch_wave_rows_stage_h32_input(ExactAddr<const Input>{in, 0U, 0U}, ExactAddr<float>{sin, 0U, 0U}, c.hidden, 1U, st);
        launch_wave_rows_gate_up<true>(gk, static_cast<const float*>(sin), r, c.top_k, bg, bu, c.hidden, c.intermediate,
            c.experts, static_cast<float*>(wave_slots.p), st, c.pair);
        launch_wave_rows_stage_h32_input(ExactAddr<const float>{inter, 2ULL * c.intermediate, 0U},
            ExactAddr<float>{sinter, 2ULL * c.intermediate, 0U}, c.intermediate, c.top_k, st);
        launch_wave_rows_down(dk, sinter, r, rw, c.top_k, bd, c.intermediate, c.hidden, c.experts,
            static_cast<float*>(wave_out.p), st, c.pair, false, true);
    } else {
        launch_wave_rows_gate_up(gk, in, r, c.top_k, bg, bu, c.hidden, c.intermediate, c.experts,
            static_cast<float*>(wave_slots.p), st, c.pair);
        launch_wave_rows_down(dk, inter, r, rw, c.top_k, bd, c.intermediate, c.hidden, c.experts,
            static_cast<float*>(wave_out.p), st, c.pair);
    }
    for (std::uint32_t slot = 0; slot < c.top_k; ++slot)
        launch_down_by_kind<float>(dk, inter + 2ULL * slot * c.intermediate, r, rw, slot, bd, c.intermediate,
            c.hidden, c.experts, static_cast<float*>(ref_out.p), st);
    // Q4_K C8 verifies sixteen rows with top-8. Also exercise the
    // narrower envelope for packs with a larger fan-out.
    const std::uint32_t window = c.window_rows ? c.window_rows : (c.top_k <= 8U ? 16U : 8U);
    if (window > kCohortOperatorMaxRows) throw std::invalid_argument("moe-wave-rows probe window exceeds cohort rows");
    const std::uint32_t K = c.top_k, E = c.experts;
    std::vector<std::uint32_t> window_routes;
    for (std::uint32_t w = 0; w < window; ++w) {
        const auto first = window_routes.size();
        window_routes.push_back(0U);  // force one expert into the saturated 8+ histogram bucket
        while (window_routes.size() < first + K) {
            const auto e = rng.next() % E;
            if (std::find(window_routes.begin() + static_cast<std::ptrdiff_t>(first), window_routes.end(), e) ==
                window_routes.end()) window_routes.push_back(e);
        }
    }
    std::vector<float> window_weights(window * K);
    for (auto& w : window_weights) w = 0.5F * (rng.unit() + 1.0F);
    const auto window_floats = static_cast<std::uint64_t>(window) * slot_floats;
    std::vector<float> window_inter(static_cast<std::size_t>(window_floats));
    for (auto& v : window_inter) v = rng.unit();
    auto d_wroutes = upload(window_routes.data(), window_routes.size() * 4U);
    auto d_wweights = upload(window_weights.data(), window_weights.size() * 4U);
    auto d_winter = upload(window_inter.data(), window_inter.size() * 4U);
    const auto window_out_bytes = static_cast<std::size_t>(window) * out_bytes;
    DeviceBytes serial_out(window_out_bytes), grouped_out(window_out_bytes), segmented_out(window_out_bytes);
    DeviceBytes wstatus(4U), counts((E + 1U) * 4U), offsets((E + 1U) * 4U), pairs(window * K * 4U),
        summary(sizeof(q51_known_rows::Summary));
    check_hip(hipMemset(serial_out.p, 0x7F, window_out_bytes), "probe poison");
    check_hip(hipMemset(grouped_out.p, 0xFF, window_out_bytes), "probe poison");
    check_hip(hipMemset(segmented_out.p, 0xFF, window_out_bytes), "probe poison");
    check_hip(hipMemset(wstatus.p, 0, 4U), "probe clear status");
    check_hip(hipMemset(counts.p, 0, (E + 1U) * 4U), "probe clear counts");
    check_hip(hipMemset(summary.p, 0, sizeof(q51_known_rows::Summary)), "probe clear summary");
    const auto* wr = static_cast<const std::uint32_t*>(d_wroutes.p);
    const auto* ww = static_cast<const float*>(d_wweights.p);
    const auto* wi = static_cast<const float*>(d_winter.p);
    for (std::uint32_t w = 0; w < window; ++w)
        launch_wave_rows_down(dk, wi + w * slot_floats, wr + w * K, ww + w * K, K, bd, c.intermediate, c.hidden, E,
            static_cast<float*>(serial_out.p) + static_cast<std::uint64_t>(w) * c.hidden, st, false);
    const auto band = exact_down_band_rows(window, K);
    const dim3 down_grid((c.hidden + 7U) / 8U, (window + band - 1U) / band);
    const auto dot_bytes = 8U * band * K * static_cast<unsigned>(sizeof(float));
    auto* ws = static_cast<std::uint32_t*>(wstatus.p);
    auto* wc = static_cast<std::uint32_t*>(counts.p);
    auto* wo = static_cast<std::uint32_t*>(offsets.p);
    auto* wp = static_cast<std::uint32_t*>(pairs.p);
    auto* sm = static_cast<q51_known_rows::Summary*>(summary.p);
    const auto stream = hip_execution_stream();
    const auto grouped = [&]<template <class> class Addr>(Addr<const std::uint32_t> route_at,
        Addr<const float> weight_at, Addr<const float> slots_at, Addr<float> output_at) {
        exact_grouped_lists(window, K, E, route_at, weight_at, ws, wc, wc, wo, wp, stream);
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_summary_kernel<true>, dim3(1), dim3(32), 0, stream,
            wo, wp, E, K, window, window, ws, sm, wc);
#define STRIX_PROBE_GROUPED_DOWN(kind_name) \
        STRIX_HIP_LAUNCH_GGL(Wave32, HIP_KERNEL_NAME(exact_rows_down_kernel<WeightKind::kind_name, Addr>), \
            down_grid, dim3(kThreads), dot_bytes, stream, slots_at, weight_at, K, d_down.p, \
            c.intermediate, c.hidden, wc, sm, wo, wp, window, band, output_at, ws)
        switch (dk) {
        case WeightKind::q5_1: STRIX_PROBE_GROUPED_DOWN(q5_1); break;
        case WeightKind::q8_0: STRIX_PROBE_GROUPED_DOWN(q8_0); break;
        case WeightKind::q5_k: STRIX_PROBE_GROUPED_DOWN(q5_k); break;
        case WeightKind::q6_k: STRIX_PROBE_GROUPED_DOWN(q6_k); break;
        case WeightKind::q4_k: STRIX_PROBE_GROUPED_DOWN(q4_k); break;
        case WeightKind::iq4_nl: STRIX_PROBE_GROUPED_DOWN(iq4_nl); break;
        case WeightKind::h32_iq4_nl: STRIX_PROBE_GROUPED_DOWN(h32_iq4_nl); break;
        default: break;
        }
#undef STRIX_PROBE_GROUPED_DOWN
    };
    grouped(ExactAddr<const std::uint32_t>{wr, K, 1U}, ExactAddr<const float>{ww, K, 1U},
        ExactAddr<const float>{wi, slot_floats, 2ULL * c.intermediate},
        ExactAddr<float>{static_cast<float*>(grouped_out.p), c.hidden, 0U});
    check_hip(hipMemsetAsync(wc, 0, (E + 1U) * sizeof(*wc), stream), "probe clear segmented counts");
    check_hip(hipMemsetAsync(sm, 0, sizeof(*sm), stream), "probe clear segmented summary");
    ExactCohortAddr<const std::uint32_t> route_at{};
    ExactCohortAddr<const float> weight_at{}, slots_at{};
    ExactCohortAddr<float> output_at{};
    route_at.slot = weight_at.slot = 1U;
    slots_at.slot = 2ULL * c.intermediate;
    for (std::uint32_t w = 0; w < window; ++w) {
        const auto src = window - 1U - w;
        route_at.base[w] = wr + src * K;
        weight_at.base[w] = ww + src * K;
        slots_at.base[w] = wi + src * slot_floats;
        output_at.base[w] = static_cast<float*>(segmented_out.p) + static_cast<std::uint64_t>(src) * c.hidden;
    }
    grouped(route_at, weight_at, slots_at, output_at);
    check_hip(hipGetLastError(), "moe-wave-rows probe grouped down");
    check_hip(hipDeviceSynchronize(), "moe-wave-rows probe drain");
    Result result;
    result.window_down_bytes = 2U * window_out_bytes;
    const auto expected = download(serial_out, window_out_bytes);
    result.window_down_differing_bytes = differing(expected, download(grouped_out, window_out_bytes)) +
        differing(expected, download(segmented_out, window_out_bytes));
    result.gate_up_bytes = slot_bytes;
    result.gate_up_differing_bytes = differing(download(ref_slots, slot_bytes), download(wave_slots, slot_bytes));
    if (gk == WeightKind::q4_k && c.hidden % 256U == 0U && !c.pair) {
#if STRIX_MOE_EXPERTS_IN(0)
        STRIX_HIP_LAUNCH_GGL(Wave32, batched_routed_activation_kernel,
            dim3((c.intermediate + kThreads - 1U) / kThreads, c.top_k), dim3(kThreads), 0, stream,
            static_cast<float*>(wave_slots.p), c.intermediate, st);
#else  // part 6: the kernel is part 0's
        moe_experts_tu::launch_batched_routed_activation(dim3((c.intermediate + kThreads - 1U) / kThreads, c.top_k), stream,
            static_cast<float*>(wave_slots.p), c.intermediate, st);
#endif
        check_hip(hipGetLastError(), "wave-rows probe separate activation");
        check_hip(hipMemsetAsync(ref_slots.p, 0xFF, slot_bytes, stream), "wave-rows probe poison fused slots");
        launch_wave_rows_gate_up(gk, in, r, c.top_k, bg, bu, c.hidden, c.intermediate, c.experts,
            static_cast<float*>(ref_slots.p), st, false, false, true);
        check_hip(hipStreamSynchronize(stream), "wave-rows probe fused activation drain");
        const auto separate = download(wave_slots, slot_bytes);
        const auto fused = download(ref_slots, slot_bytes);
        const auto active_bytes = static_cast<std::size_t>(c.intermediate) * sizeof(float);
        for (std::uint32_t slot = 0; slot < c.top_k; ++slot) {
            const auto offset = 2U * slot * active_bytes;
            result.fused_activation_bytes += active_bytes;
            for (std::size_t i = offset; i < offset + active_bytes; ++i)
                result.fused_activation_differing_bytes += separate[i] != fused[i];
        }
    }
    result.down_bytes = out_bytes;
    result.down_differing_bytes = differing(download(ref_out, out_bytes), download(wave_out, out_bytes));
    return result;
}
}  // namespace
Result run(const Case& c, std::uint64_t seed) {
    Rng rng{seed};
    return c.bf16_input ? run_typed<std::uint16_t>(c, rng) : run_typed<float>(c, rng);
}
}  // namespace moe_wave_rows_probe

// Grouped rot-lut rows probe (strix/hip_moe_experts_launcher.hpp): random banks, rows and routes on the current
// device; the plain step of every row (launch_rot_lut_routed_rows) against one grouped step of all rows
// (rot_lut_rows_enqueue on the union plan), byte for byte, in both schedules of the grouped step (fused and separate
// launches), and the fused commit against the family's commit kernel.
namespace moe_rot_lut_rows_probe {
namespace {
struct Rng {
    std::uint64_t s;
    std::uint32_t next() noexcept { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<std::uint32_t>(s >> 33U); }
    float unit() noexcept { return static_cast<float>(next() & 0xFFFFFFU) / 8388608.0F - 1.0F; }
};
struct Owned {
    std::vector<void*> blocks;
    Owned() = default;
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
    ~Owned() { for (void* b : blocks) static_cast<void>(hipFree(b)); }
    void* bytes(std::size_t n, int fill) {
        void* d = nullptr;
        check_hip(hipMalloc(&d, n == 0U ? 1U : n), "rot-lut rows probe allocation");
        blocks.push_back(d);
        check_hip(hipMemset(d, fill, n), "rot-lut rows probe fill");
        return d;
    }
    void* upload(const void* host, std::size_t n) {
        void* d = bytes(n, 0);
        check_hip(hipMemcpy(d, host, n, hipMemcpyHostToDevice), "rot-lut rows probe upload");
        return d;
    }
};
std::uint64_t differing(const void* a, const void* b, std::size_t n) {
    std::vector<unsigned char> x(n), y(n);
    check_hip(hipMemcpy(x.data(), a, n, hipMemcpyDeviceToHost), "rot-lut rows probe download");
    check_hip(hipMemcpy(y.data(), b, n, hipMemcpyDeviceToHost), "rot-lut rows probe download");
    std::uint64_t d = 0;
    for (std::size_t i = 0; i < n; ++i) d += x[i] != y[i];
    return d;
}
}  // namespace
Result run(const Case& c, std::uint64_t seed) {
    namespace fmt = weight::rot_lut;
    const std::uint32_t H = c.hidden, I = c.intermediate, E = c.experts, K = c.top_k, R = c.rows;
    const auto bits_ok = [](std::uint32_t b) { return b == 4U || b == 6U; };
    const std::uint32_t up_bits = c.up_bits == 0U ? c.gate_up_bits : c.up_bits;
    if (!bits_ok(c.gate_up_bits) || !bits_ok(up_bits) || !bits_ok(c.down_bits) || !fmt::admits(H) || !fmt::admits(I) || E == 0U || K == 0U ||
        K > E || K > hip_rot_lut::kMaxRoutedSlots || R == 0U || R > kCohortOperatorMaxRows)
        throw std::invalid_argument("rot-lut rows probe case outside the trait's contract");
    Rng rng{seed};
    Owned owned;
    // A bank of random storage: any code, tier and table word is a defined operand, and both arms decode the same bytes.
    const auto bank = [&](std::uint32_t bits, std::uint32_t outputs, std::uint32_t columns) {
        const std::size_t row_bytes = static_cast<std::size_t>(bits == 4U ? fmt::Lut4Storage::row_bytes(columns) :
            fmt::Lut6Storage::row_bytes(columns));
        std::vector<std::uint8_t> tiles(static_cast<std::size_t>(E) * outputs * row_bytes);
        for (auto& b : tiles) b = static_cast<std::uint8_t>(rng.next());
        std::vector<float> scale(static_cast<std::size_t>(E) * outputs);
        for (auto& v : scale) v = 0.0005F * (rng.unit() + 1.5F);
        std::vector<std::uint32_t> tables(static_cast<std::size_t>(E) * hip_rot_lut::kTableWords);
        for (auto& w : tables) w = rng.next() ^ (rng.next() << 16U);
        auto m = std::make_shared<hip_rot_lut::BoundMatrix>();
        m->view.bits = bits;
        m->view.rows = E * outputs;
        m->view.columns = columns;
        m->view.tiles = static_cast<const std::uint8_t*>(owned.upload(tiles.data(), tiles.size()));
        m->view.row_scale = static_cast<const float*>(owned.upload(scale.data(), scale.size() * sizeof(float)));
        for (unsigned i = 0; i < hip_rot_lut::kTableWords; ++i) m->view.table[i] = tables[i];
        m->experts = E;
        m->expert_rows = outputs;
        m->tables = static_cast<const std::uint32_t*>(owned.upload(tables.data(), tables.size() * sizeof(std::uint32_t)));
        return std::shared_ptr<const hip_rot_lut::BoundMatrix>(std::move(m));
    };
    RotLutRoutedBanks banks;
    banks.gate = bank(c.gate_up_bits, I, H);
    banks.up = bank(up_bits, I, H);
    banks.down = bank(c.down_bits, H, I);
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(R) * H);
    for (auto& v : hidden) {
        const float f = rng.unit();
        std::uint32_t pattern;
        std::memcpy(&pattern, &f, sizeof(pattern));
        v = static_cast<std::uint16_t>(pattern >> 16U);
    }
    std::vector<std::uint32_t> routes;
    for (std::uint32_t r = 0; r < R; ++r) {
        const auto first = routes.size();
        while (routes.size() < first + K) {
            const auto e = rng.next() % E;
            if (std::find(routes.begin() + static_cast<std::ptrdiff_t>(first), routes.end(), e) == routes.end()) routes.push_back(e);
        }
    }
    std::vector<float> route_weights(static_cast<std::size_t>(R) * K);
    for (auto& w : route_weights) w = 0.5F * (rng.unit() + 1.0F);
    const std::size_t slot_floats = 2ULL * K * I, slot_bytes = static_cast<std::size_t>(R) * slot_floats * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(R) * H * sizeof(float);
    const auto* d_hidden = static_cast<const std::uint16_t*>(owned.upload(hidden.data(), hidden.size() * sizeof(std::uint16_t)));
    const auto* d_routes = static_cast<const std::uint32_t*>(owned.upload(routes.data(), routes.size() * sizeof(std::uint32_t)));
    const auto* d_weights = static_cast<const float*>(owned.upload(route_weights.data(), route_weights.size() * sizeof(float)));
    auto* ref_slots = static_cast<float*>(owned.bytes(slot_bytes, 0x7F));
    auto* grouped_slots = static_cast<float*>(owned.bytes(slot_bytes, 0xFF));
    auto* ref_out = static_cast<float*>(owned.bytes(out_bytes, 0));  // the plain step adds to its cleared accumulation
    auto* grouped_out = static_cast<float*>(owned.bytes(out_bytes, 0xFF));
    // The separate launches of the grouped step (the off arm of STRIX_ROT_LUT_ROWS_FUSED) and the BF16 commit of each arm.
    const std::size_t commit_bytes = static_cast<std::size_t>(R) * H * sizeof(std::uint16_t);
    auto* separate_slots = static_cast<float*>(owned.bytes(slot_bytes, 0x5F));
    auto* separate_out = static_cast<float*>(owned.bytes(out_bytes, 0xFF));
    auto* grouped_commit = static_cast<std::uint16_t*>(owned.bytes(commit_bytes, 0xFF));
    auto* separate_commit = static_cast<std::uint16_t*>(owned.bytes(commit_bytes, 0x5F));
    auto* status = static_cast<std::uint32_t*>(owned.bytes(sizeof(std::uint32_t), 0));
    auto* counts = static_cast<std::uint32_t*>(owned.bytes((E + 1U) * sizeof(std::uint32_t), 0));
    auto* offsets = static_cast<std::uint32_t*>(owned.bytes((E + 1U) * sizeof(std::uint32_t), 0));
    auto* pairs = static_cast<std::uint32_t*>(owned.bytes(static_cast<std::size_t>(R) * K * sizeof(std::uint32_t), 0));
    auto* summary = static_cast<q51_known_rows::Summary*>(owned.bytes(sizeof(q51_known_rows::Summary), 0));
    const auto stream = hip_execution_stream();
    HipMoeExpertsLauncherConfig config;
    config.hidden_size = H;
    config.intermediate_size = I;
    config.expert_count = E;
    config.top_k = K;
    auto* unfused_slots = static_cast<float*>(owned.bytes(slot_bytes, 0x3F));
    auto* unfused_out = static_cast<float*>(owned.bytes(out_bytes, 0));
    for (std::uint32_t r = 0; r < R; ++r) {
        launch_rot_lut_routed_rows<std::uint16_t>(config, banks, d_hidden + static_cast<std::size_t>(r) * H, d_routes + r * K,
            d_weights + r * K, ref_slots + r * slot_floats, ref_out + static_cast<std::size_t>(r) * H, status);
        launch_rot_lut_routed_rows<std::uint16_t>(config, banks, d_hidden + static_cast<std::size_t>(r) * H, d_routes + r * K,
            d_weights + r * K, unfused_slots + r * slot_floats, unfused_out + static_cast<std::size_t>(r) * H, status, false);
    }
    // One plan, then the grouped step twice: arm 0 fused, arm 1 the separate launches, each on its own slots,
    // accumulations and commits.
    const auto grouped = [&]<template <class> class Addr>(const Addr<const std::uint16_t>& hidden_at,
        const Addr<const std::uint32_t>& route_at, const Addr<const float>& weight_at, const Addr<float> (&slots_at)[2],
        const Addr<float> (&out_at)[2], const Addr<std::uint16_t> (&commit_at)[2]) {
        exact_grouped_lists(R, K, E, route_at, weight_at, status, counts, counts, offsets, pairs, stream);
        STRIX_HIP_LAUNCH_GGL(Wave32, exact_rows_summary_kernel<true>, dim3(1), dim3(32), 0, stream, offsets, pairs, E, K, R, R,
            status, summary, counts);
        check_hip(hipGetLastError(), "rot-lut rows probe plan");
        for (unsigned arm = 0; arm < 2U; ++arm)
            rot_lut_rows_enqueue<Addr>(banks, H, I, E, K, R, R, hidden_at, weight_at, slots_at[arm], out_at[arm], commit_at[arm],
                counts, summary, offsets, pairs, status, stream, arm == 0U);
    };
    float* const arm_slots[2] = {grouped_slots, separate_slots};
    float* const arm_out[2] = {grouped_out, separate_out};
    std::uint16_t* const arm_commit[2] = {grouped_commit, separate_commit};
    if (c.cohort) {
        // Independent row bases in reversed order: the row index of the plan is not the memory order.
        ExactCohortAddr<const std::uint16_t> hidden_at{};
        ExactCohortAddr<const std::uint32_t> route_at{};
        ExactCohortAddr<const float> weight_at{};
        ExactCohortAddr<float> slots_at[2]{}, out_at[2]{};
        ExactCohortAddr<std::uint16_t> commit_at[2]{};
        route_at.slot = weight_at.slot = 1U;
        for (unsigned arm = 0; arm < 2U; ++arm) slots_at[arm].slot = 2ULL * I;
        for (std::uint32_t r = 0; r < R; ++r) {
            const std::size_t source = R - 1U - r;
            hidden_at.base[r] = d_hidden + source * H;
            route_at.base[r] = d_routes + source * K;
            weight_at.base[r] = d_weights + source * K;
            for (unsigned arm = 0; arm < 2U; ++arm) {
                slots_at[arm].base[r] = arm_slots[arm] + source * slot_floats;
                out_at[arm].base[r] = arm_out[arm] + source * H;
                commit_at[arm].base[r] = arm_commit[arm] + source * H;
            }
        }
        grouped(hidden_at, route_at, weight_at, slots_at, out_at, commit_at);
    } else {
        const ExactAddr<float> slots_at[2] = {{arm_slots[0], slot_floats, 2ULL * I}, {arm_slots[1], slot_floats, 2ULL * I}};
        const ExactAddr<float> out_at[2] = {{arm_out[0], H, 0U}, {arm_out[1], H, 0U}};
        const ExactAddr<std::uint16_t> commit_at[2] = {{arm_commit[0], H, 0U}, {arm_commit[1], H, 0U}};
        grouped(ExactAddr<const std::uint16_t>{d_hidden, H, 0U}, ExactAddr<const std::uint32_t>{d_routes, K, 1U},
            ExactAddr<const float>{d_weights, K, 1U}, slots_at, out_at, commit_at);
    }
    check_hip(hipStreamSynchronize(stream), "rot-lut rows probe drain");
    Result result;
    q51_known_rows::Summary plan{};
    std::uint32_t bad = 0;
    check_hip(hipMemcpy(&plan, summary, sizeof(plan), hipMemcpyDeviceToHost), "rot-lut rows probe summary");
    check_hip(hipMemcpy(&bad, status, sizeof(bad), hipMemcpyDeviceToHost), "rot-lut rows probe status");
    result.status = bad;
    result.touched = plan.touched;
    result.maximum_pairs = plan.maximum_assignments;
    result.slot_bytes = slot_bytes;
    result.slot_differing_bytes = differing(ref_slots, grouped_slots, slot_bytes);
    result.output_bytes = out_bytes;
    result.output_differing_bytes = differing(ref_out, grouped_out, out_bytes);
    result.unfused_slot_differing_bytes = differing(ref_slots, unfused_slots, slot_bytes);
    result.unfused_output_differing_bytes = differing(ref_out, unfused_out, out_bytes);
    result.separate_slot_differing_bytes = differing(ref_slots, separate_slots, slot_bytes);
    result.separate_output_differing_bytes = differing(ref_out, separate_out, out_bytes);
    result.commit_bytes = commit_bytes;
    result.commit_differing_bytes = differing(separate_commit, grouped_commit, commit_bytes);
    return result;
}
}  // namespace moe_rot_lut_rows_probe
#endif  // part 6
} // namespace strix
#if defined(STRIX_MOE_EXPERTS_PART)
#pragma clang diagnostic pop
#endif
