#pragma once

#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/expert_activation.hpp"
#include "moe_core/expert_major_plan.hpp"
#include "moe_core/grouped_rows.hpp"
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "moe_core/grouped_calibration.hpp"
#endif
#include "moe_core/grouped_iu4a4_plan.hpp"
#include "moe_core/grouped_mxfp8.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/lowprec/grouped_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profile/moe_prefill.hpp"

#if !defined(__CUDACC__) || defined(__HIPCC__)
#include "moe_core/grouped_microscaled.hpp"
#endif
#if defined(__HIPCC__)
#include "moe_core/grouped_iu4a4.hpp"
#endif

#if !defined(__HIPCC__)
#include "cuda/core/mma_tile.cuh"
#if defined(__CUDACC__)
#include "cuda/core/dense/row_plan.hpp"
#include "cuda/core/grouped_w4a4.hpp"
#include "strix/cuda_core/dense.hpp"
#endif
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <type_traits>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::moe_core::grouped_dispatch {

using device_grouped::ExpertWeights;
using grouped_microscaled::TileRows;

#if !defined(__CUDACC__) || defined(__HIPCC__)
struct HipBackend {
    static constexpr unsigned rows_per_tile = grouped_microscaled::kRowsPerTile;
    static constexpr auto fits = grouped_microscaled::fits;
    static constexpr bool supports_sp3 = true;
    static constexpr bool supports_affine4 = true;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto fits_matrix_tile = grouped_microscaled::fits_tile<Format>;

#if defined(__HIPCC__)
    using Status = hipError_t;
    using Stream = hipStream_t;
    static constexpr auto success = hipSuccess;
    static constexpr auto invalid_value = hipErrorInvalidValue;
    static constexpr auto gather = grouped_rows::gather;
    // Gate-up reads token rows in place (grouped_microscaled::IndirectArgs): one BF16 image instead of top_k copies.
    static constexpr auto token_rows = grouped_rows::token_rows;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_projection = grouped_microscaled::launch<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_activated = grouped_microscaled::launch_activated<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_indirect = grouped_microscaled::launch_indirect<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_activated_indirect = grouped_microscaled::launch_activated_indirect<Format>;
    // Down storing the BF16 image of its sums + the combine reading it (Workspace::nan_seen; same output bits).
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_image = grouped_microscaled::launch_image<Format>;
    static constexpr auto combine_image = grouped_rows::combine_image;
    template<unsigned Experts, unsigned TopK>
    using Planner = device_grouped::Planner<Experts, TopK>;
    template<unsigned Experts, unsigned TopK>
    static constexpr auto materialize = device_grouped::enqueue<Experts, TopK>;
    // Rotated integer A4W4 operand class (moe_core/grouped_iu4a4.hpp; iu4 WMMA).
    static constexpr auto launch_iu4a4 = grouped_iu4a4::launch;
    static constexpr bool small_form = true;  // grouped_microscaled::Form::small_f16
    static constexpr bool register_decode = true;
#endif
};
#endif

#if !defined(__HIPCC__)
struct CudaBackend {
    static constexpr unsigned rows_per_tile = cuda::core::mma::microscaled::kRowsPerTile;
    static constexpr auto fits = cuda::core::mma::microscaled::fits;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto fits_matrix_tile = cuda::core::mma::microscaled::fits_tile<Format>;

#if defined(__CUDACC__)
    using Status = cudaError_t;
    using Stream = cudaStream_t;
    static constexpr auto success = cudaSuccess;
    static constexpr auto invalid_value = cudaErrorInvalidValue;
    static constexpr auto status_message = cudaGetErrorString;
    static constexpr auto gather = grouped_rows::gather;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_projection = cuda::core::mma::microscaled::launch<Format>;
    template<unsigned Experts, unsigned TopK>
    using Planner = device_grouped::Planner<Experts, TopK>;
    template<unsigned Experts, unsigned TopK>
    static constexpr auto materialize = device_grouped::enqueue<Experts, TopK>;
    // FAST W4A4 operand class (moe_core/grouped_w4a4.hpp; sm_120 block-scaled FP4).
    static cudaError_t quantize_w4a4(const grouped_w4a4::QuantizeArgs<float>& a, cudaStream_t s, grouped_w4a4::ScaleRule r) {
        return cuda::core::grouped_w4a4::quantize(a, s, r);
    }
    static cudaError_t quantize_w4a4(const grouped_w4a4::QuantizeArgs<std::uint16_t>& a, cudaStream_t s,
                                     grouped_w4a4::ScaleRule r) {
        return cuda::core::grouped_w4a4::quantize(a, s, r);
    }
    static constexpr auto launch_mxfp8 = cuda::core::grouped_w4a4::launch_mxfp8;
    static constexpr auto native_mxfp8_supported = cuda::core::grouped_w4a4::native_mxfp8_supported;
    static constexpr auto quantize_mxfp8 = cuda::core::grouped_w4a4::quantize_mxfp8;
    static constexpr auto launch_mxfp8_image = cuda::core::grouped_w4a4::launch_mxfp8_image;
    static cudaError_t launch_w4a4(const grouped_w4a4::Args& a, cudaStream_t s) { return cuda::core::grouped_w4a4::launch(a, s); }
#endif
};
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Preserve FP32 router projection accumulation and row order.
template<class Config>
inline cudaError_t cuda_router_logits(const cuda_core::DenseWeight& router, unsigned rows,
                                      std::span<const float> input, std::span<float> logits, cudaStream_t stream) {
    const auto input_elements = std::size_t{rows} * Config::hidden;
    const auto output_elements = std::size_t{rows} * Config::experts;
    if (rows == 0U || rows > Config::max_rows || !router.data ||
        router.in != Config::hidden || router.out != Config::experts ||
        (router.format != cuda_core::WeightFormat::bf16 && router.format != cuda_core::WeightFormat::f32) ||
        input.size() < input_elements || logits.size() < output_elements) return cudaErrorInvalidValue;
    for (unsigned first = 0; first < rows;) {
        const unsigned count = std::min(cuda_core::kFp32GridMaxRows, rows - first);
        const auto status = cuda_core::dense_fp32_rows_grid(
            router, input.data() + std::size_t{first} * Config::hidden,
            logits.data() + std::size_t{first} * Config::experts, count, stream);
        if (status != cudaSuccess) return status;
        first += count;
    }
    return cudaSuccess;
}
#endif

struct ExpertCalibration;

struct Workspace {
    // Gather/activation reuse BF16, gate-up/down reuse FP32, in stream order.
    std::span<std::uint16_t> bf16;
    std::span<float> fp32;
    // Optional separate BF16 activation rows (assignments x intermediate, 16-byte aligned). Where the backend has an
    // activated gate-up and this holds the rows, gate-up stores the activations here as its epilogue (no FP32
    // [gate | up] image, no activation launch) and down reads them here; otherwise the two-step form runs.
    std::span<std::uint16_t> activation{};
    // Optional NVFP4 image of the assignment rows (256-byte aligned, WorkspaceElements::nvfp4 bytes) for the FAST W4A4 operand
    // class (DevicePlan::activations = nvfp4); both projections reuse it in stream order.
    std::span<std::uint8_t> nvfp4{};
    // Optional device word (zero before the first use, then left to the dispatch) for the BF16 down image of the
    // epilogue form (HIP): down stores bf16 sums into the bf16 rows, dead once gate-up has read them, and the combine
    // reads that image (half the bytes of the FP32 rows); a NaN sum is also kept whole in fp32 and raises the word, so
    // the combine reads it there (grouped_rows::combine_image: the output bits of combine for every sum).
    unsigned* nan_seen{};
    const ExpertCalibration* calibration{};
};

struct WorkspaceElements {
    std::size_t bf16;
    std::size_t fp32;
    std::size_t activation{};  // Workspace::activation rows for the epilogue form.
    std::size_t nvfp4{};       // Workspace::nvfp4 bytes for the W4A4 operand class.
};

// `activations` sizes WorkspaceElements::nvfp4 for that operand class (grouped_w4a4::image_bytes): every one-term class (and
// the bf16 default) needs exactly the one-term image; only a two-term class reserves its larger image.
template<class Config>
constexpr WorkspaceElements workspace_requirement(
    unsigned rows, grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16) {
    static_assert(Config::hidden > 0U && Config::intermediate > 0U &&
                  Config::intermediate <= std::numeric_limits<unsigned>::max() / 2U);
    static_assert(Config::top_k > 0U && Config::top_k <= Config::experts);
    constexpr auto fp32_width = std::max(Config::hidden, 2U * Config::intermediate);
    const auto assignments = std::uint64_t{rows} * Config::top_k;
    if (rows == 0U || rows > Config::max_rows || assignments > std::numeric_limits<unsigned>::max() ||
        assignments > std::numeric_limits<std::size_t>::max() / sizeof(float) / fp32_width) {
        return {};
    }
    const auto count = static_cast<std::size_t>(assignments);
    const auto nvfp4_class = grouped_w4a4::for_weight_format(activations, weight::microscaled::MatrixFormat::nvfp4);
    auto image = grouped_w4a4::image_bytes(nvfp4_class, count, Config::hidden, Config::intermediate);
    if (grouped_w4a4::uses_mxfp8(activations))
        image = std::max(image, grouped_w4a4::mxfp8_image_bytes(rows, count, Config::hidden, Config::intermediate));
    return {count * std::max(Config::hidden, Config::intermediate), count * fp32_width, count * Config::intermediate, image};
}

template<class Config>
inline WorkspaceElements workspace_elements(
    unsigned rows, grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16) {
    const auto need = workspace_requirement<Config>(rows, activations);
    if (need.bf16 == 0U) throw std::invalid_argument("grouped MoE: invalid row count");
    return need;
}

// enqueue's image admission for the W4A4 operand class: a 256-byte aligned Workspace::nvfp4 of at least the class's image
// bytes for `rows` (a one-term class admits exactly the one-term image).
template<class Config>
inline bool nvfp4_image_fits(std::span<const std::uint8_t> image, unsigned rows, grouped_w4a4::Activations activations) {
    const auto need = workspace_requirement<Config>(rows, activations).nvfp4;
    return need != 0U && image.size() >= need && reinterpret_cast<std::uintptr_t>(image.data()) % 256U == 0U;
}

template<class Config, class Backend>
inline constexpr bool has_sp3 = requires {
    requires Config::supports_sp3;
    requires Backend::supports_sp3;
};

template<class Config, class Backend>
inline constexpr bool has_affine4 = requires {
    requires Config::supports_affine4;
    requires Backend::supports_affine4;
};

template<class Config, class Backend>
inline bool fits_tile(unsigned layer, typename Config::Projection projection, const TileRows& tile) {
    using Projection = typename Config::Projection;
    using weight::microscaled::MatrixFormat;
    if (layer >= Config::layers || (projection != Projection::gate_up && projection != Projection::down) ||
        tile.weights.row_order != Config::row_order(projection)) return false;
    const bool gate_up = projection == Projection::gate_up;
    const unsigned inputs = gate_up ? Config::hidden : Config::intermediate;
    const unsigned outputs = gate_up ? 2U * Config::intermediate : Config::hidden;
    switch (Config::format(layer)) {
    case MatrixFormat::nvfp4: return Backend::template fits_matrix_tile<MatrixFormat::nvfp4>(tile, inputs, outputs);
    case MatrixFormat::mxfp8: return Backend::template fits_matrix_tile<MatrixFormat::mxfp8>(tile, inputs, outputs);
    case MatrixFormat::sp3:
        if constexpr (has_sp3<Config, Backend>)
            return Backend::template fits_matrix_tile<MatrixFormat::sp3>(tile, inputs, outputs);
        break;
    case MatrixFormat::affine4:
        if constexpr (has_affine4<Config, Backend>)
            return Backend::template fits_matrix_tile<MatrixFormat::affine4>(tile, inputs, outputs);
        break;
    }
    return false;
}

// IndirectArgs (input rows read in place) select the backend's indirect launchers.
template<class A>
inline constexpr bool in_place_rows = std::is_same_v<A, grouped_microscaled::IndirectArgs>;

template<class Config, class Backend, class A = grouped_microscaled::Args>
inline typename Backend::Status project(unsigned layer, const A& args, typename Backend::Stream stream) {
    using weight::microscaled::MatrixFormat;
    switch (Config::format(layer)) {
    case MatrixFormat::nvfp4:
        if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::nvfp4>(args, stream);
        else return Backend::template launch_projection<MatrixFormat::nvfp4>(args, stream);
    case MatrixFormat::mxfp8:
        if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::mxfp8>(args, stream);
        else return Backend::template launch_projection<MatrixFormat::mxfp8>(args, stream);
    case MatrixFormat::sp3:
        if constexpr (has_sp3<Config, Backend>) {
            if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::sp3>(args, stream);
            else return Backend::template launch_projection<MatrixFormat::sp3>(args, stream);
        }
        break;
    case MatrixFormat::affine4:
        if constexpr (has_affine4<Config, Backend>) {
            if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::affine4>(args, stream);
            else return Backend::template launch_projection<MatrixFormat::affine4>(args, stream);
        }
        break;
    }
    return Backend::invalid_value;
}

// A backend with an activated gate-up projection and a configuration whose activation exposes its caps.
template<class Config, class Backend>
inline constexpr bool activation_epilogue = requires {
    Backend::template launch_activated<weight::microscaled::MatrixFormat::nvfp4>;
    Config::Activation::gate_cap;
    Config::Activation::up_cap;
};

template<class Config, class Backend, class A = grouped_microscaled::Args>
inline typename Backend::Status project_activated(unsigned layer, const A& args, typename Backend::Stream stream) {
    using weight::microscaled::MatrixFormat;
    if constexpr (activation_epilogue<Config, Backend>) {
        switch (Config::format(layer)) {
        case MatrixFormat::nvfp4:
            if constexpr (in_place_rows<A>)
                return Backend::template launch_activated_indirect<MatrixFormat::nvfp4>(args, stream);
            else return Backend::template launch_activated<MatrixFormat::nvfp4>(args, stream);
        case MatrixFormat::mxfp8:
            if constexpr (in_place_rows<A>)
                return Backend::template launch_activated_indirect<MatrixFormat::mxfp8>(args, stream);
            else return Backend::template launch_activated<MatrixFormat::mxfp8>(args, stream);
        case MatrixFormat::sp3:
            if constexpr (has_sp3<Config, Backend>) {
                if constexpr (in_place_rows<A>)
                    return Backend::template launch_activated_indirect<MatrixFormat::sp3>(args, stream);
                else return Backend::template launch_activated<MatrixFormat::sp3>(args, stream);
            }
            break;
        case MatrixFormat::affine4:
            if constexpr (has_affine4<Config, Backend>) {
                if constexpr (in_place_rows<A>)
                    return Backend::template launch_activated_indirect<MatrixFormat::affine4>(args, stream);
                else return Backend::template launch_activated<MatrixFormat::affine4>(args, stream);
            }
            break;
        }
    } else {
        (void)layer, (void)args, (void)stream;
    }
    return Backend::invalid_value;
}

struct Bf16Combine;

// A backend whose down stores the BF16 image of its sums for a combine that reads it, with the configuration's
// combine being grouped_rows::combine (the one combine_image reproduces bit for bit).
template<class Config, class Backend>
inline constexpr bool down_image = requires {
    Backend::template launch_image<weight::microscaled::MatrixFormat::nvfp4>;
    Backend::combine_image;
    requires std::is_same_v<typename Config::Combine, Bf16Combine>;
};

template<class Config, class Backend, class A>
inline typename Backend::Status project_image(unsigned layer, const A& args, typename Backend::Stream stream) {
    using weight::microscaled::MatrixFormat;
    if constexpr (down_image<Config, Backend>) {
        switch (Config::format(layer)) {
        case MatrixFormat::nvfp4: return Backend::template launch_image<MatrixFormat::nvfp4>(args, stream);
        case MatrixFormat::mxfp8: return Backend::template launch_image<MatrixFormat::mxfp8>(args, stream);
        case MatrixFormat::sp3:
            if constexpr (has_sp3<Config, Backend>) return Backend::template launch_image<MatrixFormat::sp3>(args, stream);
            break;
        case MatrixFormat::affine4:
            if constexpr (has_affine4<Config, Backend>) return Backend::template launch_image<MatrixFormat::affine4>(args, stream);
            break;
        }
    } else {
        (void)layer, (void)args, (void)stream;
    }
    return Backend::invalid_value;
}

struct HostPlan {
    unsigned physical_layer;
    unsigned rows;
    ExpertMajorPlan routes;
    std::vector<TileRows> gate_up;
    std::vector<TileRows> down;
};

// prepare() for a plan whose projections run in `form`: the small form also admits every expert matrix with
// grouped_microscaled::fits_small_matrix (prepare() itself is the BF16 tile's admission, unchanged).
template<class Config, class Backend>
inline HostPlan prepare_form(unsigned layer, unsigned rows, std::span<const std::uint32_t> experts,
                             std::span<const float> weights, std::span<const ExpertWeights> matrices,
                             Workspace workspace, grouped_microscaled::Form form) {
    using Projection = typename Config::Projection;
    const auto need = workspace_elements<Config>(rows);
    if (layer >= Config::layers || matrices.size() != Config::experts ||
        workspace.bf16.size() < need.bf16 || workspace.fp32.size() < need.fp32) {
        throw std::invalid_argument("grouped MoE: invalid layer, weights or workspace");
    }
    auto routes = build_expert_major_plan({rows, Config::top_k, Config::experts, 0, experts},
                                          weights, Backend::rows_per_tile);
    if (routes.tiles.size() > grouped_microscaled::kMaxTiles) {
        throw std::invalid_argument("grouped MoE: chunk exceeds the backend launch grid");
    }
    HostPlan plan{layer, rows, std::move(routes), {}, {}};
    plan.gate_up.reserve(plan.routes.tiles.size());
    plan.down.reserve(plan.routes.tiles.size());
    constexpr unsigned gate_width = 2U * Config::intermediate;
    for (const auto& tile : plan.routes.tiles) {
        const auto& matrix = matrices[tile.expert];
        const auto first = std::size_t{tile.first_assignment};
        const auto hidden_offset = first * Config::hidden;
        const TileRows gate_up{matrix.gate_up, workspace.bf16.data() + hidden_offset,
                               workspace.fp32.data() + first * gate_width,
                               Config::hidden, gate_width, tile.rows};
        const TileRows down{matrix.down, workspace.bf16.data() + first * Config::intermediate,
                            workspace.fp32.data() + hidden_offset, Config::intermediate, Config::hidden, tile.rows};
        if (!fits_tile<Config, Backend>(layer, Projection::gate_up, gate_up) ||
            !fits_tile<Config, Backend>(layer, Projection::down, down)) {
            throw std::invalid_argument("grouped MoE: incompatible expert descriptor");
        }
        if (form == grouped_microscaled::Form::small_f16 &&
            (!grouped_microscaled::fits_small_matrix(matrix.gate_up, Config::hidden, gate_width) ||
             !grouped_microscaled::fits_small_matrix(matrix.down, Config::intermediate, Config::hidden))) {
            throw std::invalid_argument("grouped MoE: expert descriptor not admitted for the small form");
        }
        plan.gate_up.push_back(gate_up);
        plan.down.push_back(down);
    }
    return plan;
}

template<class Config, class Backend>
inline HostPlan prepare(unsigned layer, unsigned rows, std::span<const std::uint32_t> experts,
                        std::span<const float> weights, std::span<const ExpertWeights> matrices,
                        Workspace workspace) {
    return prepare_form<Config, Backend>(layer, rows, experts, weights, matrices, workspace,
                                         grouped_microscaled::Form::bf16_tile);
}

struct DevicePlan {
    unsigned physical_layer;
    unsigned rows;
    std::span<const std::uint32_t> assignment_rows;
    std::span<const std::uint32_t> combine_rows;
    std::span<const float> assignment_weights;
    std::span<const TileRows> gate_up;
    std::span<const TileRows> down;
    const unsigned* tile_count = nullptr;
    const unsigned* failure = nullptr;
    grouped_microscaled::Decode decode = grouped_microscaled::Decode::reference;  // weight decode form of both projections
    // Activation operand class (FAST trait): a W4A4 class runs NVFP4 layers through the W4A4 tile when the backend has it;
    // Workspace::nvfp4 must hold the class's image (else enqueue refuses, invalid value, nothing enqueued); the caller
    // admits the expert matrices once (admit_w4a4) and passes bf16 for layers it did not admit. MXFP8 layers: BF16 tile.
    grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16;
    // Schedule of both BF16 projections (never changes bits): automatic = the backend's tall slab schedule where it fits.
    grouped_microscaled::Schedule schedule = grouped_microscaled::Schedule::automatic;
    // Rotated integer A4W4 operand class (FAST / TURBO trait, grouped-iu4a4-rot-v1): with the layer's images both projections
    // run on the backend's integer tile (Workspace::nvfp4 holds the activation images, grouped_iu4a4::act_bytes); a backend
    // without it, or images == nullptr: the tiles above.
    grouped_iu4a4::Selection iu4{};
    // Operand form of both projections (FAST trait, grouped_microscaled::Form): small_f16 needs a backend with the small
    // form (Backend::small_form) and BF16 activations; it runs gate-up without the activation epilogue. A row's bits are
    // the same at every plan row count, so a binder selects it per launch class, never per row count.
    grouped_microscaled::Form form = grouped_microscaled::Form::bf16_tile;
    // Per-projection scheduling from compatible measured W4A4 regimes.
    grouped_w4a4::Tile gate_up_tile{}, down_tile{};
    bool native_mxfp8 = false;
    bool block_scaled_decode = false;
    unsigned descriptor_rows = 0U;  // zero: backend default
};

// Load-time admission of the W4A4 operand class for one layer's experts (stage copies need 16-byte code rows and 8-byte scale
// rows; shapes need inputs % 128 and outputs % 128). Bit-changing (FAST): grouped-nvfp4-w4a4-f32-v1.
template<class Config>
inline bool admit_w4a4(unsigned layer, std::span<const ExpertWeights> matrices) {
    using weight::microscaled::MatrixFormat;
    if (layer >= Config::layers || Config::format(layer) != MatrixFormat::nvfp4 || matrices.size() != Config::experts)
        return false;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    const auto fits = [](const weight::microscaled::PackedMatrix& w, unsigned inputs, unsigned outputs) {
        return w.rows == outputs && w.columns == inputs && outputs % grouped_w4a4::kTileOutputs == 0U &&
               inputs % grouped_w4a4::kInputBlock == 0U && w.codes && w.block_scales &&
               reinterpret_cast<std::uintptr_t>(w.codes) % 16U == 0U &&
               reinterpret_cast<std::uintptr_t>(w.block_scales) % 8U == 0U;
    };
    for (const auto& m : matrices)
        if (!fits(m.gate_up, Config::hidden, gate_width) || !fits(m.down, Config::intermediate, Config::hidden)) return false;
    return true;
}

// Admit a resolved profile operand against the resident weight bank before
// publishing the kernel mode. Use the result only for prefill launches.
struct PrefillOperands {
    grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16;
    grouped_iu4a4::Selection iu4{};
};

template<class Config, class Backend>
[[nodiscard]] inline std::optional<PrefillOperands> bind_prefill_operands(
    profile::moe_prefill::Selection selection, unsigned layer, std::span<const ExpertWeights> matrices,
    const grouped_iu4a4::LayerImages* rotated = nullptr) {
    using A = grouped_w4a4::Activations;
    using O = profile::moe_prefill::Operand;
    switch (selection.operand) {
    case O::incumbent: return PrefillOperands{};
    case O::nvfp4:
        if constexpr (requires { &Backend::launch_w4a4; }) {
            if (admit_w4a4<Config>(layer, matrices)) return PrefillOperands{A::nvfp4, {}};
        }
        break;
    case O::iu4:
        if constexpr (requires { &Backend::launch_iu4a4; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
            if (rotated && layer < Config::layers && matrices.size() == Config::experts &&
                Config::hidden % grouped_iu4a4::kInputBlock == 0U &&
                Config::intermediate % grouped_iu4a4::kInputBlock == 0U)
                return PrefillOperands{A::bf16, {rotated}};
        }
        break;
    case O::a8:
        // The K-quant A8 dispatcher consumes its own row image.
        break;
    }
    return std::nullopt;
}

template<class Config>
inline bool admit_mxfp8(unsigned layer, std::span<const ExpertWeights> matrices) {
    using weight::microscaled::MatrixFormat;
    if (layer >= Config::layers || Config::format(layer) != MatrixFormat::mxfp8 || matrices.size() != Config::experts ||
        Config::intermediate % grouped_w4a4::kInputBlock != 0U)
        return false;
    for (const auto& m : matrices)
        if (!grouped_w4a4::fits_mxfp8_matrix(m.gate_up, Config::hidden, 2U * Config::intermediate) ||
            !grouped_w4a4::fits_mxfp8_matrix(m.down, Config::intermediate, Config::hidden))
            return false;
    return true;
}

template <unsigned Layers>
struct BlockScaledDecodeBinding {
    std::array<grouped_w4a4::Activations, Layers> operands{};
    std::size_t workspace_bytes = 0U;
    unsigned nvfp4_layers = 0U, mxfp8_layers = 0U;
};

// Pick a row panel from the mean routed rows per expert. The device CSR
// splits each expert's actual count into panels of this height, so dispatch
// needs one row slice per descriptor regardless of how hot an expert is.
// A narrow reservation can lift the panel height without reallocating.
constexpr unsigned block_scaled_descriptor_rows(unsigned rows, unsigned top_k, unsigned experts,
                                                unsigned capacity, unsigned incumbent) {
    if (rows == 0U || top_k == 0U || experts == 0U) return incumbent;
    const auto mean = 1U + (std::uint64_t{rows} * top_k - 1U) / experts;
    unsigned panel = grouped_w4a4::decode_tile_rows(static_cast<unsigned>(std::min<std::uint64_t>(rows, mean)));
    while (panel < std::min(incumbent, grouped_w4a4::kTileRows) &&
           device_grouped::tile_bound(rows, top_k, experts, panel) > capacity)
        panel = grouped_w4a4::decode_tile_rows(panel + 1U);
    return std::min(panel, incumbent);
}

// Bind the resident banks once. The binder provides the stored format and
// matrices for each physical layer, including any load-time pack substitution.
template <class Config, class Banks, class Format>
[[nodiscard]] inline BlockScaledDecodeBinding<Config::layers> bind_block_scaled_decode(
    lowprec::BlockScaledDecodeCapability caps, unsigned rows, Banks bank, Format stored_format) {
    using A = grouped_w4a4::Activations;
    using MatrixFormat = weight::microscaled::MatrixFormat;
    BlockScaledDecodeBinding<Config::layers> result;
    for (unsigned layer = 0; layer < Config::layers; ++layer) {
        const auto format = Config::format(layer);
        if (!caps.admits(format) || format != stored_format(layer)) continue;
        const auto matrices = bank(layer);
        if (format == MatrixFormat::mxfp8 && admit_mxfp8<Config>(layer, matrices)) {
            result.operands[layer] = A::mxfp8;
            ++result.mxfp8_layers;
        } else if (format == MatrixFormat::nvfp4 && admit_w4a4<Config>(layer, matrices)) {
            result.operands[layer] = A::nvfp4;
            ++result.nvfp4_layers;
        }
    }
    if (result.nvfp4_layers != 0U) result.workspace_bytes = workspace_requirement<Config>(rows, A::nvfp4).nvfp4;
    if (result.mxfp8_layers != 0U)
        result.workspace_bytes = std::max(result.workspace_bytes, workspace_requirement<Config>(rows, A::mxfp8).nvfp4);
    return result;
}

inline bool block_scaled_trace_enabled() {
    static const bool trace = ::strix::env_flag_default_off("STRIX_CUDA_MOE_BLOCK_SCALED_TRACE");
    return trace;
}

inline void trace_incumbent_decode(unsigned layer, unsigned rows, bool packed) {
    if (block_scaled_trace_enabled())
        std::fprintf(stderr, "strix-moe-block-scaled-plan layer=%u rows=%u adaptive=inactive dispatch=%s\n",
                     layer, rows, packed ? "packed" : "grouped");
}

// Load-time admission of the small form (grouped_microscaled::Form::small_f16) for one layer's experts: both banks
// (gate-up and down) of every expert pass fits_small_matrix (shape, 16-byte codes, 4-byte aligned scale plane). A
// caller that uploads its own descriptors (enqueue with DevicePlan::form = small_f16) admits them here or through
// prepare_form(..., Form::small_f16). The resident dispatcher takes separate host metadata for this admission.
template<class Config>
inline bool admit_small(unsigned layer, std::span<const ExpertWeights> matrices) {
    if (layer >= Config::layers || matrices.size() != Config::experts) return false;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    for (const auto& m : matrices)
        if (!grouped_microscaled::fits_small_matrix(m.gate_up, Config::hidden, gate_width) ||
            !grouped_microscaled::fits_small_matrix(m.down, Config::intermediate, Config::hidden)) return false;
    return true;
}

struct RouteBuffers {
    std::span<unsigned> ids, status, scratch;
    std::span<float> weights;
};

enum class LogitExtent { exact, at_least };

template<class Config, class Backend>
inline bool prepare_resident(unsigned layer, unsigned rows, RouteBuffers route,
                             std::span<const ExpertWeights> matrices, device_grouped::CsrTables csr,
                             device_grouped::Output out, Workspace workspace, device_grouped::Args& args,
                             unsigned descriptor_rows = Backend::rows_per_tile) {
    if (layer >= Config::layers || rows == 0U || rows > std::min(Config::max_rows, 65535U) ||
        matrices.size() != Config::experts) return false;
    const device_grouped::Args candidate{
        route.ids.data(), route.weights.data(), route.status.data(), rows, Config::top_k, Config::experts,
        descriptor_rows, matrices.data(), csr, out,
        {workspace.bf16.data(), workspace.fp32.data(), Config::hidden, Config::intermediate},
    };
    if (!device_grouped::fits(candidate)) return false;
    const auto assignments = std::size_t{rows} * Config::top_k;
    const auto need = workspace_elements<Config>(rows);
    if (route.ids.size() < assignments || route.status.size() < rows || route.weights.size() < assignments ||
        workspace.bf16.size() < need.bf16 || workspace.fp32.size() < need.fp32) return false;
    args = candidate;
    return true;
}

namespace detail {

template<class Backend>
inline typename Backend::Status block_scaled_status(
    bool selected, unsigned layer, unsigned rows, grouped_w4a4::Activations operands,
    const char* stage, typename Backend::Status status) {
    if (selected && status != Backend::success) {
        std::string reason = std::string(stage) + ": ";
        if constexpr (requires { Backend::status_message(status); }) reason += Backend::status_message(status);
        else reason += "backend status " + std::to_string(static_cast<int>(status));
        profile::record_decline({std::string(lowprec::kBlockScaledDecodeIdentity), grouped_w4a4::identity(operands), "failed",
            profile::DeclineOrigin::backend, "layer=" + std::to_string(layer) + " rows=" + std::to_string(rows),
            std::move(reason)}, std::cerr);
    }
    return status;
}

struct Visit {
    WorkspaceElements need;
    unsigned assignments;
    grouped_microscaled::Args gate_up, down;
    grouped_w4a4::Args mx_gate_up{}, mx_down{};
};

// Admit the whole visit before any submission. The resident path also does this before routing and planning.
template<class Config, class Backend>
inline bool preflight_visit(
    const DevicePlan& plan, std::span<const float> input, std::span<float> output,
    Workspace workspace, Visit& visit) {
    const auto need = workspace_requirement<Config>(plan.rows);
    if (need.bf16 == 0U) return false;
    const unsigned assignments = plan.rows * Config::top_k;
    const auto row_elements = std::size_t{plan.rows} * Config::hidden;
    if (plan.physical_layer >= Config::layers || input.size() < row_elements || output.size() < row_elements ||
        workspace.bf16.size() < need.bf16 || workspace.fp32.size() < need.fp32 ||
        plan.activations == grouped_w4a4::Activations::mxfp8_r2 ||
        plan.assignment_rows.size() != assignments || plan.combine_rows.size() != assignments ||
        plan.assignment_weights.size() != assignments || plan.gate_up.size() != plan.down.size() ||
        plan.gate_up.empty() || plan.gate_up.size() > grouped_microscaled::kMaxTiles) return false;

    constexpr unsigned gate_width = 2U * Config::intermediate;
    const auto tiles = static_cast<unsigned>(plan.gate_up.size());
    const unsigned descriptor_rows = plan.descriptor_rows ? plan.descriptor_rows : Backend::rows_per_tile;
    const unsigned max_tile_rows = std::min(plan.rows, descriptor_rows);
    grouped_microscaled::Args gate_up{plan.gate_up.data(), tiles, Config::hidden, gate_width,
                                     plan.tile_count, plan.failure, max_tile_rows};
    grouped_microscaled::Args down{plan.down.data(), tiles, Config::intermediate, Config::hidden,
                                  plan.tile_count, plan.failure, max_tile_rows};
    gate_up.mean_tile_rows = down.mean_tile_rows = (assignments + Config::experts - 1U) / Config::experts;
    gate_up.decode = down.decode = plan.decode;
    gate_up.schedule = down.schedule = plan.schedule;
    gate_up.form = down.form = plan.form;
    if (plan.form != grouped_microscaled::Form::bf16_tile) {
        if constexpr (!requires { Backend::small_form; }) return false;
        if (plan.activations != grouped_w4a4::Activations::bf16 || plan.iu4.images) return false;
        if (!grouped_microscaled::fits_small(gate_up) || !grouped_microscaled::fits_small(down))
            return false;
    }
    if (plan.schedule == grouped_microscaled::Schedule::register_decode) {
        if constexpr (!requires { Backend::register_decode; }) return false;
        using enum weight::microscaled::MatrixFormat;
        const auto format = Config::format(plan.physical_layer);
        if ((format != nvfp4 && format != mxfp8) || plan.activations != grouped_w4a4::Activations::bf16 ||
            plan.iu4.images || plan.native_mxfp8 || plan.block_scaled_decode) return false;
    }
    if (!Backend::fits(gate_up) || !Backend::fits(down)) return false;
    if constexpr (requires { Backend::token_rows; })
        if (reinterpret_cast<std::uintptr_t>(workspace.bf16.data()) % 16U != 0U) return false;
    visit = {need, assignments, gate_up, down};
    if (plan.activations == grouped_w4a4::Activations::mxfp8) {
        if constexpr (requires { Backend::quantize_mxfp8; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
            // Decode also binds this image for a single row. The prefill
            // profile retains its existing two-row admission.
            if ((!plan.block_scaled_decode && plan.rows < 2U) || plan.rows > 65535U ||
                Config::format(plan.physical_layer) != weight::microscaled::MatrixFormat::mxfp8 ||
                !nvfp4_image_fits<Config>(workspace.nvfp4, plan.rows, plan.activations))
                return false;
            auto* base = workspace.nvfp4.data();
            const auto tokens = grouped_w4a4::make_mxfp8_image(base, plan.rows, Config::hidden);
            const auto down_offset = grouped_w4a4::mxfp8_layout(plan.rows, Config::hidden).bytes;
            const auto activated = grouped_w4a4::make_mxfp8_image(base + down_offset, assignments, Config::intermediate);
            gate_up.gate_cap = Config::Activation::gate_cap;
            gate_up.up_cap = Config::Activation::up_cap;
            visit.mx_gate_up = {gate_up, workspace.bf16.data(), tokens, plan.assignment_rows.data(), 1U, {}, activated};
            visit.mx_down = {down, workspace.bf16.data(), activated};
            visit.mx_gate_up.adaptive_decode_rows = visit.mx_down.adaptive_decode_rows = plan.block_scaled_decode;
            return grouped_w4a4::fits_mxfp8(visit.mx_gate_up) && grouped_w4a4::fits_mxfp8(visit.mx_down);
        } else {
            return false;
        }
    }
    return true;
}

template<class Config, class Backend>
inline typename Backend::Status enqueue_visit(
    const DevicePlan& plan, std::span<const float> input, std::span<float> output,
    Workspace workspace, const Visit& visit, typename Backend::Stream stream,
    [[maybe_unused]] const unsigned* offsets = nullptr) {
    const auto& [need, assignments, gate_up, down, mx_gate_up, mx_down] = visit;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    [[maybe_unused]] const auto status_at = [&](const char* stage, typename Backend::Status status) {
        return block_scaled_status<Backend>(plan.block_scaled_decode, plan.physical_layer, plan.rows,
                                             plan.activations, stage, status);
    };
    if (workspace.calibration &&
        (!offsets || plan.iu4.images || plan.activations != grouped_w4a4::Activations::bf16 ||
         plan.form != grouped_microscaled::Form::bf16_tile || plan.native_mxfp8))
        return Backend::invalid_value;
    // A backend whose gate-up reads token rows in place writes the rows x hidden BF16 image of the token rows at
    // workspace.bf16 (the base the plan's gathered addresses are relative to) instead of top_k gathered copies; each
    // tile row then reads bf16_encode of the FP32 element the gather would have copied (same operand bits).
    constexpr bool in_place = requires { Backend::token_rows; };
    [[maybe_unused]] const auto rows_in_place = [&](const grouped_microscaled::Args& args) {
        grouped_microscaled::IndirectArgs indirect{args, plan.assignment_rows.data(), workspace.bf16.data()};
        return indirect;
    };
    typename Backend::Status status;
    if constexpr (requires { &Backend::launch_iu4a4; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
        if (plan.iu4.images) {
            status = Backend::launch_iu4a4({input.data(), plan.rows, assignments, Config::hidden, Config::intermediate,
                                            plan.assignment_rows.data(), plan.gate_up.data(), plan.down.data(), gate_up.count,
                                            gate_up.max_tile_rows, plan.tile_count, plan.failure, workspace.bf16.data(),
                                            workspace.fp32.data(), workspace.nvfp4.data(), workspace.nvfp4.size(),
                                            plan.iu4.images, Config::Activation::gate_cap, Config::Activation::up_cap,
                                            // verdict word = the plan's failure word (device memory the planner
                                            // writes): the pass's validation launch sets it before any compute launch
                                            // reads it; the combine skips and the caller's failure check fails
                                            const_cast<unsigned*>(plan.failure),
                                            // down rows in assignment order: the combine's input rows
                                            workspace.fp32.data()},
                                           stream);
            if (status != Backend::success) return status;
            return Config::Combine::launch(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                 plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, stream);
        }
    }
    if constexpr (requires { Backend::quantize_mxfp8; }) {
        if (plan.activations == grouped_w4a4::Activations::mxfp8) {
            status = Backend::quantize_mxfp8({input.data(), Config::hidden, nullptr, plan.rows, Config::hidden,
                                            mx_gate_up.input, plan.failure}, stream);
            if (status != Backend::success) return status_at("MXFP8 token quantization", status);
            status = Backend::launch_mxfp8_image(mx_gate_up, stream);
            if (status != Backend::success) return status_at("MXFP8 gate-up projection", status);
            status = Backend::launch_mxfp8_image(mx_down, stream);
            if (status != Backend::success) return status_at("MXFP8 down projection", status);
            return status_at("expert combine", Config::Combine::launch(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                 plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, stream));
        }
    }
    if constexpr (requires { &Backend::launch_w4a4; }) {
        // FAST W4A4 operand class: quantise each projection input once (the FP32 token rows once per token, then
        // the BF16 activation rows) with the class's scale rule, run the projection(s) of the class on the block-scaled FP4
        // tile (nvfp4_mse_gate_up: the down projection reads the BF16 activation rows as the bf16 class does); plan, tiles
        // and outputs unchanged.
        if (grouped_w4a4::w4a4_gate_up(plan.activations) &&
            Config::format(plan.physical_layer) == weight::microscaled::MatrixFormat::nvfp4) {
            // A selected W4A4 class on an NVFP4 layer binds or is refused before any work is enqueued: a workspace that
            // cannot hold the class's image (a two-term class on a one-term reservation, say) never runs the BF16 tile
            // under the class's name. MXFP8 layers take the deliberate BF16 route below.
            if (!nvfp4_image_fits<Config>(workspace.nvfp4, plan.rows, plan.activations))
                return status_at("NVFP4 activation workspace size or alignment", Backend::invalid_value);
            if (!grouped_w4a4::valid_tile(plan.gate_up_tile) || gate_width % plan.gate_up_tile.outputs != 0U ||
                (grouped_w4a4::w4a4_down(plan.activations) &&
                 (!grouped_w4a4::valid_tile(plan.down_tile) || Config::hidden % plan.down_tile.outputs != 0U)))
                return status_at("NVFP4 tile geometry", Backend::invalid_value);
            const auto rule = grouped_w4a4::scale_rule(plan.activations);
            // Token image: each token row is quantised once (plan.rows <= assignments rows, so the class's image bytes hold
            // it) and the gate/up projection reads it through the assignment -> token map; the rows of a token's
            // assignments are equal, so the image rows they read are the ones a per-assignment image would hold.
            const unsigned gate_up_terms = grouped_w4a4::terms_gate_up(plan.activations);
            const auto hidden_image = grouped_w4a4::make_image(workspace.nvfp4.data(), plan.rows, Config::hidden, gate_up_terms);
            status = Backend::quantize_w4a4(grouped_w4a4::QuantizeArgs<float>{input.data(), Config::hidden, nullptr,
                                                plan.rows, Config::hidden, hidden_image, plan.failure, gate_up_terms},
                                            stream, rule);
            if (status != Backend::success) return status_at("NVFP4 token quantization", status);
            grouped_w4a4::Args gate_args{gate_up, workspace.bf16.data(), hidden_image, plan.assignment_rows.data(),
                                        gate_up_terms, plan.gate_up_tile, {}, plan.block_scaled_decode};
            if constexpr (requires { Config::Activation::form; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
                if (Config::Activation::form == expert_activation::Form::softcapped_swiglu &&
                    plan.block_scaled_decode && plan.activations == grouped_w4a4::Activations::nvfp4 &&
                    plan.gate_up_tile.outputs == grouped_w4a4::kTileOutputs &&
                    (plan.gate_up_tile.stages == 0U ||
                     plan.gate_up_tile.stages == grouped_w4a4::decode_tile_stages(plan.gate_up_tile.rows)) &&
                    expert_activation::fits_form(expert_activation::Form::softcapped_swiglu,
                                                 Config::Activation::gate_cap, Config::Activation::up_cap)) {
                    gate_args.tiles.gate_cap = Config::Activation::gate_cap;
                    gate_args.tiles.up_cap = Config::Activation::up_cap;
                    gate_args.tiles.rebase_to = workspace.bf16.data();
                    gate_args.store_bf16_activation = true;
                }
            }
            status = Backend::launch_w4a4(gate_args, stream);
            if (status != Backend::success) return status_at("NVFP4 gate-up projection", status);
            if (!gate_args.store_bf16_activation) {
                status = Config::Activation::launch({workspace.fp32.data(), workspace.bf16.data(), assignments,
                                                    Config::intermediate, gate_width, Config::intermediate, plan.failure}, stream);
                if (status != Backend::success) return status_at("BF16 expert activation", status);
            }
            if (!grouped_w4a4::w4a4_down(plan.activations)) {
                status = project<Config, Backend>(plan.physical_layer, down, stream);
                if (status != Backend::success) return status_at("BF16 down projection", status);
                return status_at("expert combine", Config::Combine::launch(
                    {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                     plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, stream));
            }
            const unsigned down_terms = grouped_w4a4::terms_down(plan.activations);
            const auto inner_image =
                grouped_w4a4::make_image(workspace.nvfp4.data(), assignments, Config::intermediate, down_terms);
            status = Backend::quantize_w4a4(grouped_w4a4::QuantizeArgs<std::uint16_t>{workspace.bf16.data(),
                                                Config::intermediate, nullptr, assignments, Config::intermediate,
                                                inner_image, plan.failure, down_terms}, stream, rule);
            if (status != Backend::success) return status_at("NVFP4 activation quantization", status);
            status = Backend::launch_w4a4({down, workspace.bf16.data(), inner_image, nullptr, down_terms, plan.down_tile, {},
                                          plan.block_scaled_decode}, stream);
            if (status != Backend::success) return status_at("NVFP4 down projection", status);
            return status_at("expert combine", Config::Combine::launch(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                 plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, stream));
        }
    }
    [[maybe_unused]] bool native_mxfp8 = false;
    if constexpr (requires { Backend::launch_mxfp8; }) {
        native_mxfp8 = plan.native_mxfp8 && plan.rows >= grouped_mxfp8::kRows &&
                       Config::format(plan.physical_layer) == weight::microscaled::MatrixFormat::mxfp8 &&
                       plan.form == grouped_microscaled::Form::bf16_tile && grouped_mxfp8::fits(gate_up) &&
                       grouped_mxfp8::fits(down) && Backend::native_mxfp8_supported();
    }
    const auto project_rows = [&](const grouped_microscaled::Args& args) {
        if constexpr (requires { Backend::launch_mxfp8; }) {
            if (native_mxfp8) return Backend::launch_mxfp8(args, stream);
        }
        return project<Config, Backend>(plan.physical_layer, args, stream);
    };
    if constexpr (in_place) {
        status = Backend::token_rows({input.data(), Config::hidden, nullptr, plan.rows, Config::hidden,
                                      workspace.bf16.data(), Config::hidden, plan.failure}, stream);
    } else {
        status = Backend::gather({input.data(), Config::hidden, plan.assignment_rows.data(), assignments,
                                  Config::hidden, workspace.bf16.data(), Config::hidden, plan.failure}, stream);
    }
    if (status != Backend::success) return status;
#if defined(__CUDACC__) || defined(__HIPCC__)
    if (workspace.calibration)
        workspace.calibration->record_device(false, Config::hidden, Config::experts, assignments, offsets,
            in_place ? plan.assignment_rows.data() : nullptr, workspace.bf16.data(),
            in_place ? plan.rows : assignments, plan.failure, stream);
    const auto capture_down = [&](const std::uint16_t* image) {
        if (workspace.calibration)
            workspace.calibration->record_device(true, Config::intermediate, Config::experts, assignments, offsets,
                nullptr, image, assignments, plan.failure, stream);
    };
#endif
    bool epilogue = false;
    if constexpr (activation_epilogue<Config, Backend>)
        epilogue = plan.form == grouped_microscaled::Form::bf16_tile && workspace.activation.size() >= need.activation &&
                   reinterpret_cast<std::uintptr_t>(workspace.activation.data()) % 16U == 0U;
    if (epilogue) {
        // The plan's down inputs address BF16 activation rows in workspace.bf16: rebased into workspace.activation
        // (gate-up stores there, down reads there), so gate-up never writes over gathered rows still being read.
        auto activated = gate_up;
        activated.pair_rows = plan.down.data();
        activated.rebase_from = workspace.bf16.data();
        activated.rebase_to = workspace.activation.data();
        activated.gate_cap = Config::Activation::gate_cap;
        activated.up_cap = Config::Activation::up_cap;
        if constexpr (requires { Config::Activation::form; })
            activated.activation = Config::Activation::form;
        auto rebased = down;
        rebased.rebase_from = workspace.bf16.data();
        rebased.rebase_to = workspace.activation.data();
        if constexpr (in_place) status = project_activated<Config, Backend>(plan.physical_layer, rows_in_place(activated), stream);
        else status = project_activated<Config, Backend>(plan.physical_layer, activated, stream);
        if (status != Backend::success) return status;
#if defined(__CUDACC__) || defined(__HIPCC__)
        capture_down(workspace.activation.data());
#endif
#if defined(__HIPCC__)
        if constexpr (down_image<Config, Backend>) {
            // The gathered / token rows in workspace.bf16 are dead once gate-up has read them (stream order): down
            // stores the BF16 image of its sums there, at the index of each FP32 sum (down reads workspace.activation).
            // workspace.bf16 holds assignments x max(hidden, intermediate) elements (checked above): every down sum.
            if (workspace.nan_seen) {
                grouped_microscaled::DownImageArgs imaged{};
                static_cast<grouped_microscaled::Args&>(imaged) = rebased;
                imaged.image_from = workspace.fp32.data();
                imaged.image = workspace.bf16.data();
                imaged.nan_seen = workspace.nan_seen;
                status = project_image<Config, Backend>(plan.physical_layer, imaged, stream);
                if (status != Backend::success) return status;
                return Backend::combine_image(
                    {workspace.bf16.data(), workspace.fp32.data(), workspace.nan_seen, Config::hidden,
                     plan.combine_rows.data(), plan.assignment_weights.data(), plan.rows, Config::top_k, Config::hidden,
                     output.data(), Config::hidden, plan.failure}, stream);
            }
        }
#endif
        status = project<Config, Backend>(plan.physical_layer, rebased, stream);
        if (status != Backend::success) return status;
    } else {
        if constexpr (in_place) status = project<Config, Backend>(plan.physical_layer, rows_in_place(gate_up), stream);
        else status = project_rows(gate_up);
        if (status != Backend::success) return status;
        status = Config::Activation::launch({workspace.fp32.data(), workspace.bf16.data(), assignments,
                                            Config::intermediate, gate_width, Config::intermediate, plan.failure}, stream);
        if (status != Backend::success) return status;
#if defined(__CUDACC__) || defined(__HIPCC__)
        capture_down(workspace.bf16.data());
#endif
        status = project_rows(down);
        if (status != Backend::success) return status;
    }
    return Config::Combine::launch(
        {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
         plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, stream);
}

}  // namespace detail

// Upload or build the plan on this stream before launching. Keep all buffers
// alive through completion and check the device failure word before consuming output.
template<class Config, class Backend>
inline typename Backend::Status enqueue(
    const DevicePlan& plan, std::span<const float> input, std::span<float> output,
    Workspace workspace, typename Backend::Stream stream) {
    detail::Visit visit{};
    if (!detail::preflight_visit<Config, Backend>(plan, input, output, workspace, visit)) return Backend::invalid_value;
    return detail::enqueue_visit<Config, Backend>(plan, input, output, workspace, visit, stream);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
template<class Caps>
struct SoftcappedSwigluBf16 {
    static constexpr auto form = expert_activation::Form::softcapped_swiglu;
    static constexpr float gate_cap = Caps::gate;
    static constexpr float up_cap = Caps::up;
    static constexpr auto launch = [](const expert_activation::Args& args, auto stream) {
        return expert_activation::launch(args, Caps::gate, Caps::up, stream);
    };
};

struct GeluTanhBf16 {
    static constexpr auto form = expert_activation::Form::gelu_tanh;
    static constexpr float gate_cap = 0.0F, up_cap = 0.0F;
    static constexpr auto launch = [](expert_activation::Args args, auto stream) {
        args.form = form;
        return expert_activation::launch(args, gate_cap, up_cap, stream);
    };
};

struct Bf16Combine {
    static constexpr auto launch = grouped_rows::combine;
};
#endif

// The route hook owns selection. Its outputs feed the common CSR planner and
// the same execution path used with an uploaded host plan.
// The matrices span addresses device memory. Resolve the activation operand
// against the host bank before uploading it (e.g. bind_block_scaled_decode).
template<class Config, class Backend, class Route, class ProjectionOverride = std::nullptr_t>
inline typename Backend::Status enqueue_resident(
    unsigned layer, unsigned rows, std::span<const float> input, std::span<const float> logits,
    std::span<const float> bias, std::span<float> output, RouteBuffers route,
    std::span<const ExpertWeights> device_matrices, device_grouped::CsrTables csr, device_grouped::Output out,
    Workspace workspace, typename Backend::Stream stream, LogitExtent logit_extent, Route select,
    grouped_microscaled::Decode decode = grouped_microscaled::Decode::reference,
    grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16,
    grouped_microscaled::Schedule schedule = grouped_microscaled::Schedule::automatic,
    grouped_iu4a4::Selection iu4 = {},
    grouped_microscaled::Form form = grouped_microscaled::Form::bf16_tile, bool native_mxfp8 = false,
    ProjectionOverride projection_override = nullptr, bool block_scaled_decode = false,
    std::span<const ExpertWeights> small_host_matrices = {}) {
    using Planner = typename Backend::template Planner<Config::experts, Config::top_k>;
    const auto status_at = [&](const char* stage, typename Backend::Status status) {
        return detail::block_scaled_status<Backend>(block_scaled_decode, layer, rows, activations, stage, status);
    };
    if constexpr (!std::is_same_v<ProjectionOverride, std::nullptr_t>)
        if (schedule == grouped_microscaled::Schedule::register_decode && projection_override)
            return Backend::invalid_value;
    if (form == grouped_microscaled::Form::small_f16 && !admit_small<Config>(layer, small_host_matrices))
        return status_at("small projection bank admission", Backend::invalid_value);
    unsigned descriptor_rows = Backend::rows_per_tile;
    if (block_scaled_decode) {
        using Format = weight::microscaled::MatrixFormat;
        const bool mx = activations == grouped_w4a4::Activations::mxfp8;
        const bool supported = mx ? requires { Backend::quantize_mxfp8; Backend::launch_mxfp8_image; }
                                  : requires { &Backend::launch_w4a4; };
        if (!supported)
            return status_at("backend has no block-scaled projection body", Backend::invalid_value);
        if (layer >= Config::layers ||
            !(mx ? Config::format(layer) == Format::mxfp8 :
              grouped_w4a4::w4a4_gate_up(activations) && Config::format(layer) == Format::nvfp4))
            return status_at("block-scaled operand does not match the resident bank", Backend::invalid_value);
        if (!nvfp4_image_fits<Config>(workspace.nvfp4, rows, activations))
            return status_at("block-scaled activation workspace size or alignment", Backend::invalid_value);
        if (grouped_w4a4::adaptive_decode_rows_enabled())
            descriptor_rows = block_scaled_descriptor_rows(rows, Config::top_k, Config::experts,
                                                           out.tile_capacity, descriptor_rows);
        out.tile_capacity = std::min(out.tile_capacity,
            device_grouped::tile_bound(rows, Config::top_k, Config::experts, descriptor_rows));
    }
    device_grouped::Args args{};
    if (!prepare_resident<Config, Backend>(layer, rows, route, device_matrices, csr, out, workspace, args, descriptor_rows)) {
        return status_at("CSR buffers, descriptor capacity or row geometry", Backend::invalid_value);
    }
    const auto logit_elements = std::size_t{rows} * Config::experts;
    if (logits.size() < logit_elements || (logit_extent == LogitExtent::exact && logits.size() != logit_elements) ||
        input.size() < std::size_t{rows} * Config::hidden || output.size() < std::size_t{rows} * Config::hidden ||
        bias.size() != Config::experts || route.scratch.size() < Planner::scratch_bytes(rows) / sizeof(unsigned)) {
        return status_at("router buffers or CSR scratch size", Backend::invalid_value);
    }
    const auto assignments = std::size_t{rows} * Config::top_k;
    const auto tiles = args.out.tile_capacity;
    DevicePlan plan{layer, rows, {args.csr.rows, assignments}, {args.out.combine_rows, assignments},
                          {args.out.assignment_weights, assignments}, {args.out.gate_up, tiles},
                          {args.out.down, tiles}, args.out.tile_count, args.out.failure, decode, activations, schedule, iu4, form};
    plan.native_mxfp8 = native_mxfp8;
    plan.block_scaled_decode = block_scaled_decode;
    plan.descriptor_rows = descriptor_rows;
    detail::Visit visit{};
    if (!detail::preflight_visit<Config, Backend>(plan, input, output, workspace, visit))
        return status_at("projection geometry or workspace admission", Backend::invalid_value);

    if (block_scaled_decode && block_scaled_trace_enabled()) {
        const bool adaptive = grouped_w4a4::adaptive_decode_rows_enabled();
        const auto gate = grouped_w4a4::select_decode_tile(plan.gate_up_tile, visit.gate_up.max_tile_rows, adaptive);
        const auto down = grouped_w4a4::select_decode_tile(plan.down_tile, visit.down.max_tile_rows, adaptive);
        std::fprintf(stderr, "strix-moe-block-scaled-plan layer=%u rows=%u assignments=%zu mean=%u "
                     "descriptor_rows=%u descriptor_bound=%u tile_rows=%u gate_n=%u gate_k=%u down_n=%u down_k=%u "
                     "operands=%s adaptive=%s dispatch=block-scaled max_tile_rows=%u "
                     "gate_form=M%uN%uS%u down_form=M%uN%uS%u\n",
                     layer, rows, assignments, visit.gate_up.mean_tile_rows, descriptor_rows, tiles, gate.rows,
                     visit.gate_up.outputs, visit.gate_up.inputs, visit.down.outputs, visit.down.inputs,
                     grouped_w4a4::identity(activations), adaptive ? "on" : "off", visit.gate_up.max_tile_rows,
                     gate.rows, gate.outputs, grouped_w4a4::decode_tile_stages(gate.rows),
                     down.rows, down.outputs, grouped_w4a4::decode_tile_stages(down.rows));
    }
    auto status = select(logits, bias, route, rows, stream);
    if (status != Backend::success) return status_at("expert routing", status);
    status = Backend::template materialize<Config::experts, Config::top_k>(args, route.scratch, stream);
    if (status != Backend::success) return status_at("CSR materialization", status);
    if constexpr (!std::is_same_v<ProjectionOverride, std::nullptr_t>)
        if (projection_override) {
            if (workspace.calibration) return Backend::invalid_value;
            return status_at("projection override", projection_override(plan, visit, input, output, workspace, csr, stream));
        }
    return detail::enqueue_visit<Config, Backend>(plan, input, output, workspace, visit, stream, csr.offsets);
}

}  // namespace strix::moe_core::grouped_dispatch
