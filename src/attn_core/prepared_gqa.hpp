#pragma once

#include "core/dense_row_plan.hpp"
#include "core/resident_row_plan.hpp"
#include "core/short_convolution.hpp"
#include "paged_kv_policy.hpp"
#include "prepared_gqa_glue.hpp"
#include "strix/attn/group_pool.hpp"
#include "strix/dist/lockstep_hybrid.hpp"
#include "strix/state/lane_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "core/row_transforms.hpp"
#include "strix/env_flags.hpp"
#endif

namespace strix::attn_core {

enum class PreparedGqaProjection {
    query, key, value, key_taps, value_taps, relative, relative_bias, sink, output_gate, output,
};

struct PreparedGqaHostWeights {
    std::span<const float> query_gain;      // [query_head][head_width]
    std::span<const float> relative_gain;   // [query_head][relative_width]
    std::span<const float> key_lag_weights;   // [lag][KV channel], current first
    std::span<const float> value_lag_weights; // [lag][KV channel], current first
};

template <class Shape>
struct PreparedGqaRow {
    std::array<float, Shape::kQueryWidth> query;
    std::array<float, Shape::kKvWidth> key;
    std::array<float, Shape::kKvWidth> value;
    std::array<float, Shape::kQueryHeads * Shape::kRelativeExtent> relative_logits;
    std::array<float, Shape::kQueryHeads> sinks;
    std::array<float, Shape::kQueryWidth> output_gate;
};

// Convert channel-major taps, earliest first, to lag-major taps, current first.
template <class T>
[[nodiscard]] std::vector<T> short_conv_lag_weights(
    std::span<const T> channel_taps, std::size_t channels, std::size_t taps) {
    if (channels == 0 || taps == 0 || channel_taps.size() % taps != 0 ||
        channel_taps.size() / taps != channels)
        throw std::invalid_argument("invalid static convolution weights");
    std::vector<T> weights(channel_taps.size());
    for (std::size_t channel = 0; channel < channels; ++channel) {
        for (std::size_t lag = 0; lag < taps; ++lag) {
            weights[lag * channels + channel] = channel_taps[channel * taps + taps - 1U - lag];
        }
    }
    return weights;
}

namespace detail {

inline void round_prepared_gqa_row(std::span<float> row) {
    std::ranges::transform(row, row.begin(), attn::group_indexer::bf16_round);
}

inline void clip_prepared_gqa_head(std::span<float> head, std::span<const float> gain, float threshold,
                                   float epsilon) {
    float squared_norm = 0.0F;
    for (std::size_t i = 0; i < head.size(); ++i) {
        const float scaled = gain.empty() ? head[i] : head[i] * gain[i];
        head[i] = scaled;
        squared_norm = std::fma(scaled, scaled, squared_norm);
    }
    const float scale = std::min(1.0F, threshold / (std::sqrt(squared_norm) + epsilon));
    for (float& value : head) value = attn::group_indexer::bf16_round(value * scale);
}

inline void scale_prepared_gqa_heads(std::span<float> rows, std::span<const float> gains, unsigned width,
                                       float threshold, float position_scale, float epsilon) {
    for (std::size_t base = 0; base < rows.size(); base += width) {
        const auto head = rows.subspan(base, width);
        clip_prepared_gqa_head(head, gains.subspan(base, width), threshold, epsilon);
        if (position_scale != 1.0F) {
            for (float& value : head) value = attn::group_indexer::bf16_round(value * position_scale);
        }
    }
}

template <class Shape, class Project>
void prepare_gqa_kv(PreparedGqaProjection projection, PreparedGqaProjection taps, bool full,
                     std::span<const float> input, std::span<const float> lag_weights,
                     std::span<float> history, std::span<float> out, Project& project) {
    std::array<float, Shape::kKvWidth> raw;
    project(projection, input, raw);
    round_prepared_gqa_row(raw);

    std::array<float, Shape::kKvHeads * Shape::kConvTaps> dynamic_weights;
    std::span<const float> dynamic;
    if (full) {
        project(taps, input, dynamic_weights);
        round_prepared_gqa_row(dynamic_weights);
        dynamic = dynamic_weights;
    }
    const core::ShortConvolution plan{
        Shape::kKvWidth, Shape::kConvTaps, full ? Shape::kKvHeads : 0U, 1.0F,
        full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor,
    };
    core::causal_short_convolution(plan, raw, lag_weights, dynamic, history, out);
    round_prepared_gqa_row(out);
}

} // namespace detail

// Inputs are the normalized, BF16-rounded Q/K/V streams from the layer adapter.
// Each visit and sequence owns its own K and V histories of (taps - 1) rows.
// A projection supplies FP32 accumulations; this bridge rounds each layer-local
// activation at the published BF16 boundary and keeps gate sigmoid FP32.
template <class Shape, class Project>
[[nodiscard]] PreparedGqaRow<Shape> prepare_gqa_host(
    bool full, unsigned position, std::span<const float> q_input, std::span<const float> k_input,
    std::span<const float> v_input, const PreparedGqaHostWeights& weights, std::span<float> key_history,
    std::span<float> value_history, Project& project) {
    if (position >= Shape::kMaxContext || q_input.size() != Shape::kHiddenWidth ||
        k_input.size() != Shape::kHiddenWidth || v_input.size() != Shape::kHiddenWidth || weights.query_gain.size() != Shape::kQueryWidth ||
        weights.relative_gain.size() != Shape::kQueryHeads * Shape::kRelativeWidth ||
        weights.key_lag_weights.size() != Shape::kConvTaps * Shape::kKvWidth ||
        weights.value_lag_weights.size() != Shape::kConvTaps * Shape::kKvWidth ||
        key_history.size() != (Shape::kConvTaps - 1U) * Shape::kKvWidth || value_history.size() != key_history.size()) {
        throw std::invalid_argument("invalid prepared GQA attention projection shape");
    }
    using Projection = PreparedGqaProjection;
    PreparedGqaRow<Shape> row;
    const float position_scale = full && position >= Shape::kPositionFloor
        ? 1.0F + Shape::kPositionAlpha * std::log(static_cast<float>(position + 1U) /
                                                  static_cast<float>(Shape::kPositionFloor))
        : 1.0F;

    project(Projection::query, q_input, row.query);
    detail::round_prepared_gqa_row(row.query);
    detail::scale_prepared_gqa_heads(row.query, weights.query_gain, Shape::kHeadWidth, Shape::kQkClip,
                                     position_scale, Shape::kAttentionEpsilon);

    detail::prepare_gqa_kv<Shape>(Projection::key, Projection::key_taps, full, k_input, weights.key_lag_weights,
                            key_history, row.key, project);
    detail::prepare_gqa_kv<Shape>(Projection::value, Projection::value_taps, full, v_input, weights.value_lag_weights,
                            value_history, row.value, project);
    for (std::size_t head = 0; head < Shape::kKvHeads; ++head) {
        const auto key_head = std::span<float>(row.key).subspan(head * Shape::kHeadWidth, Shape::kHeadWidth);
        detail::clip_prepared_gqa_head(key_head, {}, Shape::kQkClip, Shape::kAttentionEpsilon);
        const auto value_head = std::span<float>(row.value).subspan(head * Shape::kHeadWidth, Shape::kHeadWidth);
        const float scale = attn::group_pool::rms_inv(value_head.data(), Shape::kHeadWidth, Shape::kAttentionEpsilon);
        for (float& value : value_head) value = attn::group_indexer::bf16_round(value * scale);
    }

    std::array<float, Shape::kQueryHeads * Shape::kRelativeWidth> relative;
    project(Projection::relative, q_input, relative);
    detail::round_prepared_gqa_row(relative);
    detail::scale_prepared_gqa_heads(relative, weights.relative_gain, Shape::kRelativeWidth,
                                       Shape::kRelativeClip, position_scale, Shape::kAttentionEpsilon);
    for (std::size_t head = 0; head < Shape::kQueryHeads; ++head) {
        const auto input = std::span<const float>(relative).subspan(head * Shape::kRelativeWidth, Shape::kRelativeWidth);
        const auto logits = std::span<float>(row.relative_logits).subspan(head * Shape::kRelativeExtent, Shape::kRelativeExtent);
        project(Projection::relative_bias, input, logits);
        detail::round_prepared_gqa_row(logits);
    }

    project(Projection::sink, q_input, row.sinks);
    detail::round_prepared_gqa_row(row.sinks);
    project(Projection::output_gate, q_input, row.output_gate);
    detail::round_prepared_gqa_row(row.output_gate);
    for (float& value : row.output_gate) value = 1.0F / (1.0F + std::exp(-value));
    return row;
}

// Apply the per-channel gate before the output projection. The attended row is
// stored at BF16, as is the gated input to O and the projected hidden row.
template <class Shape, class Project>
void project_gqa_host_output(std::span<const float> attended, std::span<const float> gate,
                                   Project& project, std::span<float> output) {
    if (attended.size() != Shape::kQueryWidth || gate.size() != Shape::kQueryWidth || output.size() != Shape::kHiddenWidth) {
        throw std::invalid_argument("invalid prepared GQA attention output shape");
    }
    std::array<float, Shape::kQueryWidth> gated;
    for (std::size_t i = 0; i < gated.size(); ++i) {
        gated[i] = attn::group_indexer::bf16_round(attn::group_indexer::bf16_round(attended[i]) * gate[i]);
    }
    project(PreparedGqaProjection::output, gated, output);
    detail::round_prepared_gqa_row(output);
}

struct PreparedGqaInputs {
    const float* query;
    const float* key;
    const float* value;
};

template <class Matrix>
struct PreparedGqaWeightsWith {
    using Role = PreparedGqaProjection;
    static constexpr unsigned role_count = static_cast<unsigned>(Role::output) + 1U;
    std::array<Matrix, role_count> matrix{};
    const std::uint16_t* query_gain{};
    const std::uint16_t* relative_gain{};
    const float* key_convolution{};
    const float* value_convolution{};
    std::size_t output_row_bytes{};  // Zero uses the natural layout.

    const Matrix& projection(Role role) const { return matrix[static_cast<unsigned>(role)]; }
};

using PreparedGqaWeights = PreparedGqaWeightsWith<const std::uint16_t*>;
using ResidentPreparedGqaWeights = PreparedGqaWeightsWith<core::ResidentRowWeight>;

struct PreparedGqaWorkspace {
    float* raw_keys;                      // [row][KvWidth]
    float* raw_values;                    // [row][KvWidth]
    float* dynamic_keys;                  // [row][KvHeads][ConvTaps], full visits only
    float* dynamic_values;                // [row][KvHeads][ConvTaps], full visits only
    float* relative_features;             // [row][QueryHeads][RelativeWidth]
    float* key_history;                   // [ConvTaps - 1][KvWidth], per visit
    float* value_history;                 // [ConvTaps - 1][KvWidth], per visit
    // Optional convolution tapes of a staged append, [row][KvWidth]: each receives the rows its history commit
    // stores (session::VisitCacheRows::tape), so a partial commit rebuilds the history by copies. Null: no tape.
    float* key_tape = nullptr;
    float* value_tape = nullptr;
};

struct PreparedGqaRows {
    float* query;            // [row][QueryWidth]
    float* key;              // [row][KvWidth]
    float* value;            // [row][KvWidth]
    float* relative_logits;  // [row][QueryHeads][RelativeExtent], natural units
    float* sinks;            // [row][QueryHeads], natural units
    float* gate_logits;      // [row][QueryWidth], rounded by the output gate
};

struct PreparedGqaOutputRows {
    float* attended;         // [row][QueryWidth]
    float* gated;            // [row][QueryWidth]
    float* output;           // [row][HiddenWidth]
};

using PreparedGqaLinear = core::Bf16RowProjection;

inline bool prepared_gqa_aligned(const void* pointer) {
    return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 16U == 0;
}

namespace detail {

inline bool projection_aligned(const std::uint16_t* matrix) { return prepared_gqa_aligned(matrix); }

inline bool projection_aligned(const core::ResidentRowWeight& matrix) {
    if (const auto* bits = std::get_if<const std::uint16_t*>(&matrix)) return projection_aligned(*bits);
    return prepared_gqa_aligned(std::get<weight::ResidentMatrixView>(matrix).bytes.data());
}

inline const std::uint16_t* bf16_projection(const std::uint16_t* matrix) { return matrix; }

inline const std::uint16_t* bf16_projection(const core::ResidentRowWeight& matrix) {
    const auto* bits = std::get_if<const std::uint16_t*>(&matrix);
    return bits ? *bits : nullptr;
}

inline PreparedGqaLinear bind_projection(const std::uint16_t* matrix, unsigned outputs, float* output) {
    return {matrix, outputs, output};
}

inline core::ResidentRowProjection bind_projection(const core::ResidentRowWeight& matrix,
                                                    unsigned outputs, float* output) {
    return {matrix, outputs, output};
}

// A backend whose output projection can read the gated rows as the BF16 operand image the gate stores itself. Same
// bits as gate + linear. output_image_plan(width, rows, call, attended, gate_logits): the admission, decided before
// anything is enqueued (the projection reads every projection of the call from the image, and the image shares no
// byte with the gate's inputs, a weight or an output); .admitted() false = the gate + linear sequence runs. gate_image:
// the gate's BF16-valued output stored as that image; linear_image(plan, ...): the projection from it, on the
// admitted plan.
template <class Backend, class Linear>
concept PreparedGqaGateImage = requires(const Backend& backend, const float* rows, unsigned count,
                                        std::span<const Linear> projection) {
    { backend.output_image_plan(count, count, projection, rows, rows).admitted() } -> std::convertible_to<bool>;
    backend.gate_image(rows, rows, std::size_t{});
    backend.linear_image(backend.output_image_plan(count, count, projection, rows, rows), count, count, projection);
};

// A backend whose output projection reads the gate's inputs itself (e.g. a quantising operand class that applies the
// gate while it quantises the rows, core/iu4a4_projections.hpp): gated_linear_admits(width, rows, call), asked before
// anything is enqueued; gated_linear(attended, gate_logits, width, rows, call) projects gate(attended, gate_logits)
// without storing the gated rows. Not admitted: the routes below run. The backend selects it only under a lever that
// declares its own numerics (the gated rows it projects are those of gate()).
template <class Backend, class Linear>
concept PreparedGqaGatedLinear = requires(const Backend& backend, const float* rows, unsigned count,
                                          std::span<const Linear> projection) {
    { backend.gated_linear_admits(count, count, projection) } -> std::convertible_to<bool>;
    backend.gated_linear(rows, rows, count, count, projection);
};

// Opt-in (static constexpr bool kFoldRounds = true, runtime fold_rounds() = its off switch): the backend folds the stage's plain BF16 rounds into their
// producers or consumers with the same bits. Its convolve<RoundOutput, RoundInput> rounds the input rows, the dynamic
// taps and the stored output with round()'s bf16 round, and store_round(rows) is true only when linear() rounds each
// completed FP32 sum in the store (Bf16RowProjection::round_bf16) exactly as round() would round the stored sum.
// Failure-checking rounds are never folded. Each fold removes one elementwise launch.
template <class Backend>
concept PreparedGqaFoldsRounds = requires(const Backend& backend) {
    requires Backend::kFoldRounds;
    { backend.fold_rounds() } -> std::convertible_to<bool>;
};

template <class Backend>
bool folds_rounds(const Backend& backend) {
    if constexpr (PreparedGqaFoldsRounds<Backend>) return backend.fold_rounds();
    return false;
}

// The rows the history commit of a convolution stores, copied into its tape: the rounded reads of a folding
// convolution (scalar_float::bf16_round, the function of the separate round) or the already rounded rows.
template <class Backend>
typename Backend::Status prepared_gqa_record_tape(const Backend& backend, const float* activation,
                                                  std::size_t elements, float* tape, bool round) {
    if (!tape) return Backend::success;
    if constexpr (requires { backend.store_rows(activation, elements, tape, round); }) {
        return backend.store_rows(activation, elements, tape, round);
    } else {
        return Backend::invalid;
    }
}

// round_output (folding backends only): the convolution stores its output rounded, replacing a later plain round.
// tape (optional): receives the input rows the history commit stores (prepared_gqa_record_tape).
template <class Shape, class Backend>
typename Backend::Status prepared_gqa_kv_convolution(
    const Backend& backend, bool full, unsigned rows, const float* convolution, float* activation,
    float* dynamic, float* history, float* output, bool round_output = false, float* tape = nullptr) {
    if constexpr (PreparedGqaFoldsRounds<Backend>) {
        if (folds_rounds(backend)) {
            const core::ShortConvolution plan{Shape::kKvWidth, Shape::kConvTaps, full ? Shape::kKvHeads : 0U, 1.0F,
                                              full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
            const float* taps = full ? dynamic : nullptr;
            if (auto status = prepared_gqa_record_tape(backend, activation, std::size_t{rows} * Shape::kKvWidth,
                                                       tape, true); status != Backend::success) return status;
            return round_output
                ? backend.template convolve<true, true>(plan, rows, activation, convolution, taps, history, output)
                : backend.template convolve<false, true>(plan, rows, activation, convolution, taps, history, output);
        }
    }
    if (round_output) return Backend::invalid;
    if (auto status = backend.round(activation, std::size_t{rows} * Shape::kKvWidth); status != Backend::success)
        return status;
    if (full) {
        if (auto status = backend.round(dynamic, std::size_t{rows} * Shape::kKvHeads * Shape::kConvTaps); status != Backend::success)
            return status;
    }
    if (auto status = prepared_gqa_record_tape(backend, activation, std::size_t{rows} * Shape::kKvWidth, tape, false);
        status != Backend::success) return status;
    const core::ShortConvolution plan{Shape::kKvWidth, Shape::kConvTaps, full ? Shape::kKvHeads : 0U, 1.0F,
                                      full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
    return backend.convolve(plan, rows, activation, convolution, full ? dynamic : nullptr, history, output);
}

// A backend that runs the whole decode glue of a one-row visit (PreparedGqaGlueArgs, prepared_gqa_glue.hpp) as one
// grouped launch with the arithmetic of the separate stages. decode_glue_admitted() is the backend's own decision
// (opt-in, layout); the shared code admits only the visit shape the plan covers. The glue keeps the source operand
// order of every add and multiply where two activations meet (core::ordered_fp: convolution taps and sums, value RMS
// tree and product), so such a backend's rms_values norms with ops::norm::OrderedOperandsOf traits: then the grouped
// launch and the separate stages agree bit for bit, also when NaNs of different payloads meet.
template <class Backend>
concept PreparedGqaGroupedGlue = requires(const Backend& backend, const PreparedGqaGlueArgs& glue) {
    requires Backend::kFoldRounds;
    { backend.decode_glue_admitted() } -> std::convertible_to<bool>;
    { backend.decode_glue(glue) } -> std::same_as<typename Backend::Status>;
};

template <class Backend>
concept PreparedGqaStepLaneBackend = requires(const Backend& backend, const core::ShortConvolution& plan, float* rows,
                                              const float* weights, const std::uint16_t* gain,
                                              state::LaneState<float> history) {
    backend.convolve_lanes(plan, 1U, weights, weights, weights, history, rows);
    backend.clip_rows(rows, gain, 1U, 1U, 1U, 1.0F, true, static_cast<const std::uint32_t*>(nullptr), 1U);
};

// The lane form of prepared_gqa_kv_convolution: the same rounds (element-wise over every lane) and the one-row
// convolution of each lane in one launch.
template <class Shape, class Backend>
typename Backend::Status prepared_gqa_kv_convolution_lanes(
    const Backend& backend, bool full, unsigned rows, const float* convolution, float* activation,
    float* dynamic, state::LaneState<float> history, float* output, bool round_output = false) {
    const core::ShortConvolution plan{Shape::kKvWidth, Shape::kConvTaps, full ? Shape::kKvHeads : 0U, 1.0F,
                                      full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
    if constexpr (PreparedGqaFoldsRounds<Backend>) {
        if (folds_rounds(backend)) {
            const float* taps = full ? dynamic : nullptr;
            return round_output
                ? backend.template convolve_lanes<true, true>(plan, rows, activation, convolution, taps, history, output)
                : backend.template convolve_lanes<false, true>(plan, rows, activation, convolution, taps, history, output);
        }
    }
    if (round_output) return Backend::invalid;
    if (auto status = backend.round(activation, std::size_t{rows} * Shape::kKvWidth); status != Backend::success)
        return status;
    if (full) {
        if (auto status = backend.round(dynamic, std::size_t{rows} * Shape::kKvHeads * Shape::kConvTaps); status != Backend::success)
            return status;
    }
    return backend.convolve_lanes(plan, rows, activation, convolution, full ? dynamic : nullptr, history, output);
}

}  // namespace detail

// Normalized inputs may alias on a local-attention visit. Scratch is disjoint.
template <class Shape, class Backend, class Matrix>
typename Backend::Status enqueue_prepared_gqa(
    const Backend& backend, bool full, unsigned first_position, unsigned rows,
    const PreparedGqaInputs& inputs, const PreparedGqaWeightsWith<Matrix>& weights,
    const PreparedGqaWorkspace& work, const PreparedGqaRows& output, unsigned* failure = nullptr,
    const std::uint32_t* device_position = nullptr, std::span<const PreparedGqaGroup> groups = {},
    const PreparedGqaStepLanes* step_lanes = nullptr, PreparedKvWrite* kv_write = nullptr) {
    using Role = PreparedGqaProjection;
    if (kv_write) {
        kv_write->written = false;
        kv_write->prologue_prepared = false;
    }
    const PreparedGqaGroup single{first_position, rows, work.key_history, work.value_history, work.key_tape,
                                  work.value_tape};
    if (groups.empty()) groups = {&single, 1U};
    if (rows == 0 || rows > 65535U || !weights.query_gain || !weights.relative_gain ||
        !weights.key_convolution || !weights.value_convolution) return Backend::invalid;
    if (step_lanes) {
        if constexpr (!detail::PreparedGqaStepLaneBackend<Backend>) {
            return Backend::invalid;
        } else {
            // Groups are the lanes' windows (one row each in a decode cohort; several rows of one slot in a mixed
            // step, state::lane_continues_window); the device reads the windows from the lane columns.
            if (device_position || step_lanes->lanes.lanes != rows) return Backend::invalid;
        }
    }
    unsigned remaining = rows;
    for (const auto& group : groups) {
        if (!group.rows || group.rows > remaining || group.first_position >= Shape::kMaxContext ||
            group.rows > Shape::kMaxContext - group.first_position ||
            !prepared_gqa_aligned(group.key_history) || !prepared_gqa_aligned(group.value_history))
            return Backend::invalid;
        remaining -= group.rows;
    }
    if (remaining != 0U) return Backend::invalid;
    const std::array<const float*, 12> required{inputs.query, inputs.key, inputs.value, output.query,
        output.key, output.value, output.relative_logits, output.sinks, output.gate_logits, work.raw_keys, work.raw_values,
        work.relative_features};
    if (!std::ranges::all_of(required, prepared_gqa_aligned) ||
        (full && (!prepared_gqa_aligned(work.dynamic_keys) || !prepared_gqa_aligned(work.dynamic_values))))
        return Backend::invalid;
    for (unsigned i = 0; i < weights.matrix.size(); ++i) {
        const auto role = static_cast<Role>(i);
        if (role == Role::output || (!full && (role == Role::key_taps || role == Role::value_taps))) continue;
        if (!detail::projection_aligned(weights.projection(role))) return Backend::invalid;
    }
    const auto* relative_bias = detail::bf16_projection(weights.projection(Role::relative_bias));
    if (!relative_bias) return Backend::invalid;

    const auto project = [&](Role role, float* to) {
        return detail::bind_projection(weights.projection(role), Shape::projection_width(role), to);
    };
    const auto linear = [&](const float* from, const auto& projections) {
        return backend.linear(from, Shape::kHiddenWidth, rows, std::span(projections));
    };
    const std::array q_projections{project(Role::query, output.query), project(Role::relative, work.relative_features),
                                  project(Role::sink, output.sinks), project(Role::output_gate, output.gate_logits)};
    const std::array k_projections{project(Role::key, work.raw_keys), project(Role::key_taps, work.dynamic_keys)};
    const std::array v_projections{project(Role::value, work.raw_values), project(Role::value_taps, work.dynamic_values)};
    using Member = core::InputRowProjection<std::remove_cvref_t<decltype(q_projections[0])>>;
    // A column split retains the native dots. Run replicated KV and side
    // projections under the Q/gate exchange, or keep Q/gate local through
    // attention and join at the gated output.
    bool split = false;
    if constexpr (requires { backend.columns; backend.split_kv; }) {
        if (backend.columns) {
            using dist::lockstep::ColumnProjection;
            const auto part = [&](const float* input, const auto& view, bool replicated) {
                return ColumnProjection{input, detail::bf16_projection(view.weights), view.output,
                                        view.outputs, replicated};
            };
            const std::array members{
                part(inputs.query, q_projections[0], false), part(inputs.query, q_projections[1], true),
                part(inputs.query, q_projections[2], true), part(inputs.query, q_projections[3], false),
                part(inputs.key, k_projections[0], !backend.split_kv),
                part(inputs.value, v_projections[0], !backend.split_kv),
                part(inputs.key, k_projections[1], true), part(inputs.value, v_projections[1], true)};
            const auto heads = backend.columns->policy.heads;
            if (heads && backend.split_kv) return Backend::invalid;
            backend.columns->project(Shape::kHiddenWidth, rows, std::span(members).first(full ? 8U : 6U), heads);
            split = true;
        }
    }
    std::optional<typename Backend::Status> wide_grouped;
    if constexpr (requires(std::span<const Member> members) {
        backend.try_wide_grouped_linear(Shape::kHiddenWidth, rows, members, 6U);
    }) {
        const std::array members{
            Member{inputs.query, q_projections[0]}, Member{inputs.query, q_projections[1]},
            Member{inputs.query, q_projections[2]}, Member{inputs.query, q_projections[3]},
            Member{inputs.key, k_projections[0]}, Member{inputs.value, v_projections[0]},
            Member{inputs.key, k_projections[1]}, Member{inputs.value, v_projections[1]},
        };
        // A wide group writes only the six raw projection destinations. Full-attention taps retain
        // their BF16 linear calls and finish before the first consumer, just as on the split path.
        if (!split) wide_grouped = backend.try_wide_grouped_linear(Shape::kHiddenWidth, rows,
            std::span(members).first(full ? members.size() : 6U), 6U);
    }
    if (split) {
        // Every live member, including taps, was scheduled by the pair.
    } else if (wide_grouped) {
        if (*wide_grouped != Backend::success) return *wide_grouped;
        if (full) {
            if (auto status = linear(inputs.key, std::span(k_projections).last(1U)); status != Backend::success)
                return status;
            if (auto status = linear(inputs.value, std::span(v_projections).last(1U)); status != Backend::success)
                return status;
        }
    } else if (!full && inputs.query == inputs.key && inputs.query == inputs.value) {
        const std::array all{q_projections[0], q_projections[1], q_projections[2], q_projections[3],
                             k_projections[0], v_projections[0]};
        if (auto status = linear(inputs.query, all); status != Backend::success) return status;
    } else {
        std::optional<typename Backend::Status> grouped;
        if constexpr (requires(std::span<const Member> members) { backend.try_grouped_linear(Shape::kHiddenWidth, members); }) {
            if (rows == 1U) {
                const std::array members{
                    Member{inputs.query, q_projections[0]}, Member{inputs.query, q_projections[1]},
                    Member{inputs.query, q_projections[2]}, Member{inputs.query, q_projections[3]},
                    Member{inputs.key, k_projections[0]}, Member{inputs.value, v_projections[0]},
                    Member{inputs.key, k_projections[1]}, Member{inputs.value, v_projections[1]},
                };
                const auto count = full ? members.size() : members.size() - 2U;
                grouped = backend.try_grouped_linear(Shape::kHiddenWidth, std::span(members).first(count));
            }
        }
        if (grouped) {
            if (*grouped != Backend::success) return *grouped;
        } else {
            if (auto status = linear(inputs.query, q_projections); status != Backend::success) return status;
            if (!full && inputs.key == inputs.value) {
                const std::array kv{ k_projections[0], v_projections[0] };
                if (auto status = linear(inputs.key, kv); status != Backend::success) return status;
            } else {
                const std::size_t count = full ? 2U : 1U;
                if (auto status = linear(inputs.key, std::span(k_projections).first(count)); status != Backend::success)
                    return status;
                if (auto status = linear(inputs.value, std::span(v_projections).first(count)); status != Backend::success)
                    return status;
            }
        }
    }

    // Publish every projection before the first KV consumer in any request group.
    if constexpr (requires { backend.finish_projections(); }) {
        if (auto status = backend.finish_projections(); status != Backend::success) return status;
    }

    const bool solo = rows == 1U && groups.size() == 1U && !step_lanes &&
                      !groups[0].key_tape && !groups[0].value_tape;
    const bool write_kv = solo && kv_write && kv_write->destination.admits(groups[0].first_position);
    [[maybe_unused]] const auto bind_glue = [&](bool image, float rms_epsilon) {
        PreparedGqaGlueArgs glue{};
        glue.full = full;
        glue.relative_image = image;
        glue.position = groups[0].first_position;
        glue.device_position = groups.size() == 1U ? device_position : nullptr;
        glue.query = output.query;
        glue.query_gain = weights.query_gain;
        glue.raw_keys = work.raw_keys;
        glue.raw_values = work.raw_values;
        glue.dynamic_keys = full ? work.dynamic_keys : nullptr;
        glue.dynamic_values = full ? work.dynamic_values : nullptr;
        glue.key_convolution = weights.key_convolution;
        glue.value_convolution = weights.value_convolution;
        glue.key_history = groups[0].key_history;
        glue.value_history = groups[0].value_history;
        glue.key = output.key;
        glue.value = output.value;
        glue.relative_features = work.relative_features;
        glue.relative_gain = weights.relative_gain;
        glue.relative_bias = relative_bias;
        glue.relative_logits = output.relative_logits;
        glue.sinks = output.sinks;
        glue.failure = failure;
        glue.value_rms_epsilon = rms_epsilon;
        if (write_kv) glue.kv = kv_write->destination;
        return glue;
    };

    if constexpr (requires(const PreparedGqaGlueArgs& glue) {
        backend.try_prologue(glue, rows, groups, step_lanes, kv_write);
    }) {
        bool image = true;
        if constexpr (requires { { backend.relative_bias_in_attention(rows) } -> std::convertible_to<bool>; })
            image = !backend.relative_bias_in_attention(rows);
        if (const auto status = backend.try_prologue(bind_glue(image, Shape::kAttentionEpsilon), rows, groups,
                                                     step_lanes, kv_write))
            return *status;
    }

    // The full preparation glue owns the cache store when it can write the
    // slot itself. If this path declines, keep the same per-stage preparation.
    if constexpr (detail::PreparedGqaGroupedGlue<Backend>) {
        if (solo && detail::folds_rounds(backend) && backend.decode_glue_admitted()) {
            bool image = true;
            if constexpr (requires { { backend.relative_bias_in_attention(rows) } -> std::convertible_to<bool>; })
                image = !backend.relative_bias_in_attention(rows);
            auto glue = bind_glue(image, backend.value_rms_epsilon());
            if constexpr (paged_kv::hip_packed_store(Shape::kHeadWidth) &&
                          requires(PreparedPagedKvDestination paged) { backend.decode_glue(glue, paged); }) {
                if (kv_write && kv_write->paged) {
                    glue.kv = kv_write->destination;
                    const auto status = backend.decode_glue(glue, kv_write->paged);
                    kv_write->written = status == Backend::success;
                    return status;
                }
            }
            // Deferred to the attention step (PreparedGqaGlueDeferral): the same arguments, the clipped query and
            // relative features to the caller's separate outputs; nothing is enqueued here.
            if (auto* deferral = write_kv ? kv_write->glue_deferral : nullptr;
                deferral && deferral->query_out && deferral->relative_out) {
                static_cast<PreparedGqaGlueArgs&>(deferral->glue) = glue;
                deferral->glue.query_out = deferral->query_out;
                deferral->glue.relative_out = deferral->relative_out;
                deferral->deferred = true;
                kv_write->written = true;
                return Backend::success;
            }
            const auto status = backend.decode_glue(glue);
            if (write_kv && status == Backend::success) kv_write->written = true;
            return status;
        }
    }

    bool kv_prepared = false;
    if constexpr (requires(const PreparedGqaGlueArgs& glue) { backend.decode_kv_write(glue); }) {
        if (write_kv) {
            const auto status = backend.decode_kv_write(bind_glue(false, Shape::kAttentionEpsilon));
            if (status != Backend::success) return status;
            kv_prepared = true;
            kv_write->written = true;
        }
    }

    // A device position (graph replay) applies to the one single-lane group only.
    const auto clip_query = [&](float* values, const std::uint16_t* gain, unsigned group_rows, unsigned width,
                                float threshold, unsigned group_first) {
        if constexpr (requires { backend.clip(values, gain, group_rows, Shape::kQueryHeads, width, threshold,
                                               full, group_first, device_position); }) {
            return backend.clip(values, gain, group_rows, Shape::kQueryHeads, width, threshold, full, group_first,
                                full && groups.size() == 1U ? device_position : nullptr);
        } else {
            return backend.clip(values, gain, group_rows, Shape::kQueryHeads, width, threshold, full, group_first);
        }
    };

    // Lane mode: every per-group stateful stage is one launch over the lanes (positions on the device).
    [[maybe_unused]] const auto clip_lanes = [&](float* values, const std::uint16_t* gain, unsigned width, float threshold) {
        if constexpr (detail::PreparedGqaStepLaneBackend<Backend>) {
            return backend.clip_rows(values, gain, rows, Shape::kQueryHeads, width, threshold, full,
                                     step_lanes->lanes.position, step_lanes->lanes.stride);
        } else {
            static_cast<void>(values);
            static_cast<void>(gain);
            static_cast<void>(width);
            static_cast<void>(threshold);
            return Backend::invalid;
        }
    };
    if (step_lanes) {
        if constexpr (detail::PreparedGqaStepLaneBackend<Backend>) {
            if (auto status = detail::prepared_gqa_kv_convolution_lanes<Shape>(backend, full, rows, weights.key_convolution,
                    work.raw_keys, full ? work.dynamic_keys : nullptr,
                    state::LaneState<float>{step_lanes->lanes, step_lanes->key_history, step_lanes->key_tape}, output.key);
                status != Backend::success) return status;
            if (auto status = detail::prepared_gqa_kv_convolution_lanes<Shape>(backend, full, rows, weights.value_convolution,
                    work.raw_values, full ? work.dynamic_values : nullptr,
                    state::LaneState<float>{step_lanes->lanes, step_lanes->value_history, step_lanes->value_tape},
                    output.value,
                    detail::folds_rounds(backend));
                status != Backend::success) return status;
            if (auto status = clip_lanes(output.query, weights.query_gain, Shape::kHeadWidth, Shape::kQkClip);
                status != Backend::success) return status;
        }
    }
    std::size_t base = 0;
    for (const auto& group : groups) {
        if (step_lanes) break;
        if (!kv_prepared) {
            const auto kv = base * Shape::kKvWidth;
            const auto taps = base * Shape::kKvHeads * Shape::kConvTaps;
            if (auto status = detail::prepared_gqa_kv_convolution<Shape>(backend, full, group.rows, weights.key_convolution,
                    work.raw_keys + kv, full ? work.dynamic_keys + taps : nullptr, group.key_history, output.key + kv,
                    false, group.key_tape);
                status != Backend::success) return status;
            if (auto status = detail::prepared_gqa_kv_convolution<Shape>(backend, full, group.rows, weights.value_convolution,
                    work.raw_values + kv, full ? work.dynamic_values + taps : nullptr, group.value_history, output.value + kv,
                    detail::folds_rounds(backend), group.value_tape);
                status != Backend::success) return status;
        }

        if (auto status = clip_query(output.query + base * Shape::kQueryWidth, weights.query_gain,
                group.rows, Shape::kHeadWidth, Shape::kQkClip, group.first_position);
            status != Backend::success) return status;
        base += group.rows;
    }
    if (!kv_prepared) {
        if (auto status = backend.clip(output.key, nullptr, rows, Shape::kKvHeads, Shape::kHeadWidth,
                Shape::kQkClip, false, 0); status != Backend::success) return status;
        if (!detail::folds_rounds(backend)) {  // folded: each value convolution stored it rounded
            if (auto status = backend.round(output.value, std::size_t{rows} * Shape::kKvWidth); status != Backend::success)
                return status;
        }
        if (auto status = backend.rms_values(output.value, rows); status != Backend::success) return status;
    }
    base = 0;
    if (step_lanes) {
        if (auto status = clip_lanes(work.relative_features, weights.relative_gain, Shape::kRelativeWidth,
                                     Shape::kRelativeClip); status != Backend::success) return status;
    }
    for (const auto& group : groups) {
        if (step_lanes) break;
        if (auto status = clip_query(work.relative_features + base * Shape::kQueryHeads * Shape::kRelativeWidth,
                weights.relative_gain, group.rows, Shape::kRelativeWidth,
                Shape::kRelativeClip, group.first_position);
            status != Backend::success) return status;
        base += group.rows;
    }
    // A backend whose attention projects the relative bias from the clipped features (dense::DenseProjectedBias)
    // skips the [row][head][distance] image; its flash computes the same logits and flags them as this stage does.
    bool image = true;
    if constexpr (requires { { backend.relative_bias_in_attention(rows) } -> std::convertible_to<bool>; })
        image = !backend.relative_bias_in_attention(rows);
    if (image) {
        if (auto status = backend.relative_logits(work.relative_features, relative_bias,
                output.relative_logits, rows, failure); status != Backend::success) return status;
    }
    return backend.round(output.sinks, std::size_t{rows} * Shape::kQueryHeads, failure);
}

template <class Shape, class Backend, class Matrix, class Attended>
typename Backend::Status enqueue_prepared_gqa_output(
    const Backend& backend, unsigned rows, const Matrix& output_weight, const Attended* attended,
    const float* gate_logits, float* gated, float* output, std::size_t output_row_bytes = 0U, bool pregated = false) {
    if (rows == 0 || rows > Shape::kMaxContext || !attended || !gate_logits || !prepared_gqa_aligned(gated) ||
        !detail::projection_aligned(output_weight) || !prepared_gqa_aligned(output) || gated == output)
        return Backend::invalid;
    auto linear = detail::bind_projection(output_weight, Shape::kHiddenWidth, output);
    if constexpr (requires { linear.row_bytes; }) linear.row_bytes = output_row_bytes;
    else if (output_row_bytes != 0U) return Backend::invalid;
    bool rounded = false;  // folded: the projection stores each completed sum rounded
    if constexpr (detail::PreparedGqaFoldsRounds<Backend> && requires { linear.round_bf16; linear.round_separate; }) {
        rounded = detail::folds_rounds(backend) && backend.store_round(rows);
        linear.round_bf16 = rounded;
        linear.round_separate = rounded;  // the store of the separate Bf16Round pass (core::RoundStore::separate)
    }
    const std::array projection{linear};
    if constexpr (requires { backend.columns->policy.output; }) {
        if (backend.columns && (backend.columns->policy.output || backend.columns->policy.heads)) {
            const auto* matrix = detail::bf16_projection(output_weight);
            if (!matrix) return Backend::invalid;
            if (!pregated) {
                if (auto status = backend.gate(attended, gate_logits, gated, std::size_t{rows} * Shape::kQueryWidth);
                    status != Backend::success) return status;
            }
            const std::array parts{dist::lockstep::ColumnProjection{
                gated, matrix, output, Shape::kHiddenWidth, false, output_row_bytes}};
            const auto policy = backend.columns->policy;
            if (policy.heads) backend.columns->join_heads(Shape::kQueryWidth, rows, gated, parts[0]);
            if (policy.output) {
                backend.columns->project(Shape::kQueryWidth, rows, parts);
                if (policy.rounded) return Backend::success;
            } else if (!policy.partial) {
                if (auto status = backend.linear(gated, Shape::kQueryWidth, rows, projection);
                    status != Backend::success) return status;
                if (rounded) return Backend::success;
            }
            return backend.round(output, std::size_t{rows} * Shape::kHiddenWidth);
        }
    }
    if constexpr (std::is_same_v<Attended, float> && detail::PreparedGqaGatedLinear<Backend, decltype(linear)>) {
        const std::span<const decltype(linear)> call(projection);
        if (backend.gated_linear_admits(Shape::kQueryWidth, rows, call)) {
            if (auto status = backend.gated_linear(attended, gate_logits, Shape::kQueryWidth, rows, call);
                status != Backend::success) return status;
            if (rounded) return Backend::success;
            return backend.round(output, std::size_t{rows} * Shape::kHiddenWidth);
        }
    }
    if constexpr (std::is_same_v<Attended, float> && detail::PreparedGqaGateImage<Backend, decltype(linear)>) {
        const std::span<const decltype(linear)> call(projection);
        if (const auto plan = backend.output_image_plan(Shape::kQueryWidth, rows, call, attended, gate_logits);
            plan.admitted()) {
            if (auto status = backend.gate_image(attended, gate_logits, std::size_t{rows} * Shape::kQueryWidth);
                status != Backend::success) return status;
            if (auto status = backend.linear_image(plan, Shape::kQueryWidth, rows, call); status != Backend::success)
                return status;
            if (rounded) return Backend::success;
            return backend.round(output, std::size_t{rows} * Shape::kHiddenWidth);
        }
    }
    // pregated: `gated` already holds gate(attended, gate_logits) (the attention step's output epilogue).
    if (!pregated) {
        if (auto status = backend.gate(attended, gate_logits, gated, std::size_t{rows} * Shape::kQueryWidth);
            status != Backend::success) return status;
    }
    if (auto status = backend.linear(gated, Shape::kQueryWidth, rows, projection); status != Backend::success) return status;
    if (rounded) return Backend::success;
    return backend.round(output, std::size_t{rows} * Shape::kHiddenWidth);
}

// The output stage when the attention producer already stored the gated rows (fused output gate, e.g. the CUDA
// planned split merge under STRIX_CUDA_ATTN_FUSED_GATE): the linear + round of enqueue_prepared_gqa_output over the
// same gated bits. Only for a backend whose output entry runs the gate + linear sequence (no gated linear, no gate
// image): any other backend gets invalid, so a producer must not fuse the gate for it.
template <class Shape, class Backend, class Matrix>
typename Backend::Status enqueue_prepared_gqa_output_gated(
    const Backend& backend, unsigned rows, const Matrix& output_weight, const float* gated, float* output,
    std::size_t output_row_bytes = 0U) {
    if (rows == 0 || rows > Shape::kMaxContext || !prepared_gqa_aligned(gated) ||
        !detail::projection_aligned(output_weight) || !prepared_gqa_aligned(output) || gated == output)
        return Backend::invalid;
    auto linear = detail::bind_projection(output_weight, Shape::kHiddenWidth, output);
    if constexpr (requires { linear.row_bytes; }) linear.row_bytes = output_row_bytes;
    else if (output_row_bytes != 0U) return Backend::invalid;
    if constexpr (detail::PreparedGqaGatedLinear<Backend, decltype(linear)> ||
                  detail::PreparedGqaGateImage<Backend, decltype(linear)>)
        return Backend::invalid;
    bool rounded = false;
    if constexpr (detail::PreparedGqaFoldsRounds<Backend> && requires { linear.round_bf16; linear.round_separate; }) {
        rounded = detail::folds_rounds(backend) && backend.store_round(rows);
        linear.round_bf16 = rounded;
        linear.round_separate = rounded;
    }
    const std::array projection{linear};
    if (auto status = backend.linear(gated, Shape::kQueryWidth, rows, projection); status != Backend::success) return status;
    if (rounded) return Backend::success;
    return backend.round(output, std::size_t{rows} * Shape::kHiddenWidth);
}

// The same output stage for one decode row with a per-channel consumer of the rounded output (Tail: the
// moe_core::r1_tail stage / finish contract, e.g. the post convolution and the residual add): where the stage above
// would run gate + linear + round (no gated linear, no gate image, no folded store round) and the backend has a
// linear_tail for this projection, it runs gate + linear_tail: the projection, the separate round's store and the
// tail in one launch (same output bits). nullopt: not admitted, nothing enqueued (the caller runs the stage above and
// its own consumers). pregated: `gated` already holds gate(attended, gate_logits) (the attention step's output
// epilogue, dense::PreparedBf16StepEpilogue), so the gate launch is skipped.
template <class Shape, class Backend, class Matrix, class Tail>
std::optional<typename Backend::Status> enqueue_prepared_gqa_output_tail(
    const Backend& backend, unsigned rows, const Matrix& output_weight, const float* attended,
    const float* gate_logits, float* gated, float* output, std::size_t output_row_bytes, const Tail& tail,
    bool pregated = false) {
    if constexpr (requires { backend.columns->policy.output; })
        if (backend.columns && (backend.columns->policy.output || backend.columns->policy.heads))
            return std::nullopt;
    if (rows != 1U || !attended || !gate_logits || !prepared_gqa_aligned(gated) ||
        !detail::projection_aligned(output_weight) || !prepared_gqa_aligned(output) || gated == output)
        return std::nullopt;
    auto linear = detail::bind_projection(output_weight, Shape::kHiddenWidth, output);
    if constexpr (requires { linear.row_bytes; }) linear.row_bytes = output_row_bytes;
    else if (output_row_bytes != 0U) return std::nullopt;
    if constexpr (detail::PreparedGqaFoldsRounds<Backend> && requires { linear.round_bf16; }) {
        if (detail::folds_rounds(backend) && backend.store_round(rows)) return std::nullopt;
    }
    const std::array projection{linear};
    const std::span<const decltype(linear)> call(projection);
    if constexpr (!requires { backend.linear_tail(gated, Shape::kQueryWidth, rows, call, tail); }) {
        return std::nullopt;
    } else {
        if constexpr (detail::PreparedGqaGatedLinear<Backend, decltype(linear)>) {
            if (backend.gated_linear_admits(Shape::kQueryWidth, rows, call)) return std::nullopt;
        }
        if constexpr (detail::PreparedGqaGateImage<Backend, decltype(linear)>) {
            if (backend.output_image_plan(Shape::kQueryWidth, rows, call, attended, gate_logits).admitted())
                return std::nullopt;
        }
        if (!backend.linear_tail_admits(gated, Shape::kQueryWidth, rows, call)) return std::nullopt;
        if (!pregated) {
            if (auto status = backend.gate(attended, gate_logits, gated, std::size_t{rows} * Shape::kQueryWidth);
                status != Backend::success) return status;
        }
        return backend.linear_tail(gated, Shape::kQueryWidth, rows, call, tail);
    }
}

// The post-convolution plan and its BF16 output rounding, shared with fused consumers that fold it into a producer.
template <class Shape>
constexpr core::ShortConvolution prepared_gqa_post_convolution_plan() {
    return {Shape::kHiddenWidth, Shape::kConvTaps, 0U, 1.0F, Shape::kLocalConvDivisor};
}
inline constexpr bool kPreparedGqaPostConvolutionRound = true;

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace detail {

// The residual add of a post convolution store (one definition: core::causal_conv::ResidualStore).
template <bool ConvolutionFirst, bool RoundSum>
using PostConvolutionResidual = core::causal_conv::ResidualStore<ConvolutionFirst, RoundSum>;

}  // namespace detail

// The convolution's intermediate is consumed at its BF16 store boundary.
// The residual add keeps its own rounding, including its nonfinite handling.
// Sum may exactly alias residual. Input, lag weights and history are separate planes.
template <class Shape>
std::optional<core::pointwise::Status> try_prepared_gqa_prefill_post_residual(
    bool prefill, const float* weights, std::span<const float> input, std::span<float> history,
    std::span<const float> residual, std::span<float> sum, bool convolution_first, bool round_sum,
    core::pointwise::Stream stream) {
    if (!prefill || input.size() <= Shape::kHiddenWidth) return std::nullopt;
    static const bool enabled = envcfg::flag("STRIX_PREFILL_POST_CONV_RESIDUAL", false);
    if (!enabled) return std::nullopt;
    constexpr auto plan = prepared_gqa_post_convolution_plan<Shape>();
    const auto rows = input.size() / plan.channels;
    if (input.size() % plan.channels != 0U || rows > Shape::kMaxContext ||
        history.size() != (plan.taps - 1U) * plan.channels || residual.size() != input.size() || sum.size() != input.size())
        return core::pointwise::invalid;
    const core::causal_conv::Args args{rows, input.data(), weights, nullptr, history.data(), sum.data()};
    const auto launch = [&]<bool ConvolutionFirst, bool RoundSum>() {
        return core::causal_conv::launch_prefill_store<kPreparedGqaPostConvolutionRound, core::causal_conv::OrderedOps>(
            plan, args, detail::PostConvolutionResidual<ConvolutionFirst, RoundSum>{residual.data()}, stream);
    };
    if (convolution_first)
        return round_sum ? launch.template operator()<true, true>() : launch.template operator()<true, false>();
    return round_sum ? launch.template operator()<false, true>() : launch.template operator()<false, false>();
}

// Visit cut, site conv_window (exec/visit_cut_switch.hpp): the post convolution of a decode window of one sequence
// with its row-local neighbours as ONE launch (core::causal_conv::launch_window_store): the tape copy of the input
// rows (`tape`, empty = none), the convolution with the stage's rounded store, the history commit and, with a
// `residual`, the residual add of the split chain (operand order and rounding of PostConvolutionResidual = the
// separate add). The same inline functions in the same per-element order as enqueue_prepared_gqa_post_convolution
// followed by the add, so the stored bits are those of the separate launches. nullopt: not admitted, nothing enqueued.
template <class Shape>
std::optional<core::pointwise::Status> try_prepared_gqa_window_post_convolution(
    bool admitted, const float* weights, std::span<const float> input, std::span<float> history, std::span<float> tape,
    std::span<const float> residual, std::span<float> output, bool convolution_first, bool round_sum,
    core::pointwise::Stream stream) {
    constexpr auto plan = prepared_gqa_post_convolution_plan<Shape>();
    if (!admitted || plan.dynamic_groups != 0U || input.size() % plan.channels != 0U) return std::nullopt;
    const auto rows = input.size() / plan.channels;
    if (rows < 2U || rows > Shape::kMaxContext) return std::nullopt;
    if (!weights || history.size() != (plan.taps - 1U) * plan.channels || output.size() != input.size() ||
        (!tape.empty() && tape.size() != input.size()) || (!residual.empty() && residual.size() != input.size()))
        return core::pointwise::invalid;
    const core::causal_conv::Args args{rows, input.data(), weights, nullptr, history.data(), output.data()};
    float* const taped = tape.empty() ? nullptr : tape.data();
    using Ops = core::causal_conv::OrderedOps;
    constexpr bool round = kPreparedGqaPostConvolutionRound;
    if (residual.empty())
        return core::causal_conv::launch_window_store<round, Ops>(plan, args, taped,
                                                                  core::causal_conv::detail::StoreOutput{}, stream);
    const auto launch = [&]<bool ConvolutionFirst, bool RoundSum>() {
        return core::causal_conv::launch_window_store<round, Ops>(
            plan, args, taped, detail::PostConvolutionResidual<ConvolutionFirst, RoundSum>{residual.data()}, stream);
    };
    if (convolution_first)
        return round_sum ? launch.template operator()<true, true>() : launch.template operator()<true, false>();
    return round_sum ? launch.template operator()<false, true>() : launch.template operator()<false, false>();
}
#endif

template <class Shape, class Backend>
typename Backend::Status enqueue_prepared_gqa_post_convolution(
    const Backend& backend, unsigned rows, const float* weights, const float* input,
    float* history, float* output) {
    if (rows == 0 || rows > Shape::kMaxContext || !weights || !input || !history || !output || input == output)
        return Backend::invalid;
    constexpr core::ShortConvolution plan = prepared_gqa_post_convolution_plan<Shape>();
    return backend.template convolve<kPreparedGqaPostConvolutionRound>(plan, rows, input, weights, nullptr, history,
                                                                       output);
}

// One decode row per lane of a replayed step, each with its own history (PreparedGqaStepLanes): the one-row
// post convolution of every lane in one launch.
template <class Shape, class Backend>
typename Backend::Status enqueue_prepared_gqa_post_convolution_lanes(
    const Backend& backend, unsigned lanes, const float* weights, const float* input,
    state::LaneState<float> history, float* output) {
    if (lanes == 0 || lanes > 65535U || !weights || !input || !output || input == output)
        return Backend::invalid;
    constexpr core::ShortConvolution plan{Shape::kHiddenWidth, Shape::kConvTaps, 0U, 1.0F, Shape::kLocalConvDivisor};
    return backend.template convolve_lanes<true>(plan, lanes, input, weights, nullptr, history, output);
}

// The backend admits the cache and workspace before any preparation writes.
template <class Shape, class Backend, class Matrix, class Append>
typename Backend::Status enqueue_prepared_gqa_forward(
    const Backend& backend, bool full, unsigned first_position, unsigned rows, const PreparedGqaInputs& inputs,
    const PreparedGqaWeightsWith<Matrix>& weights, const PreparedGqaWorkspace& work, const PreparedGqaRows& prepared,
    const PreparedGqaOutputRows& output, unsigned* operand_failure, Append&& append,
    const std::uint32_t* device_position = nullptr) {
    const auto& output_weight = weights.projection(PreparedGqaProjection::output);
    if (!detail::projection_aligned(output_weight) || !prepared_gqa_aligned(output.gated) ||
        !prepared_gqa_aligned(output.output) || output.gated == output.output) return Backend::invalid;
    if (auto status = enqueue_prepared_gqa<Shape>(backend, full, first_position, rows, inputs, weights, work,
                                                  prepared, operand_failure, device_position); status != Backend::success) return status;
    if (auto status = append(); status != Backend::success) return status;
    return enqueue_prepared_gqa_output<Shape>(
        backend, rows, output_weight, output.attended, prepared.gate_logits, output.gated, output.output,
        weights.output_row_bytes);
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// Bind static convolution weights once before any row uses the tables.
inline auto enqueue_bind_convolution_weights(std::span<const std::uint16_t> source, float* lag_weights,
                                             unsigned width, unsigned taps, bool channel_taps,
                                             core::row_transforms::Stream stream) {
    namespace prep = core::row_transforms;
    if (!lag_weights || width == 0U || taps == 0U || source.size() != std::size_t{width} * taps)
        return prep::invalid;
    return prep::elements(source.size(), prep::WidenConvolutionBf16{source.data(), lag_weights, width, taps, channel_taps},
                          stream);
}

// One HIP/CUDA implementation for all prepared elementwise stages. Backends
// supply their dense and RMS launch adapters. The convolutions take the ordered
// operation set (causal_conv::OrderedOps), as the grouped glue does: a channel
// convolved here, in a lane step or in the glue launch has the same bits, NaN
// payloads included.
template<class Shape, class Stream>
struct PreparedGqaRowsDevice {
    Stream stream;

    template <bool RoundOutput = false, bool RoundInput = false>
    auto convolve(const core::ShortConvolution& plan, unsigned rows, const float* input, const float* lag_weights,
                  const float* dynamic, float* history, float* output) const {
        return core::causal_conv::launch_with_store<RoundOutput, RoundInput, core::causal_conv::OrderedOps>(
            plan, {rows, input, lag_weights, dynamic, history, output}, stream);
    }

    // Lanes of a replayed step (PreparedGqaStepLanes): the one-row decode convolution of every lane.
    template <bool RoundOutput = false, bool RoundInput = false, class History>
    auto convolve_lanes(const core::ShortConvolution& plan, unsigned lanes, const float* input, const float* lag_weights,
                        const float* dynamic, History history, float* output) const {
        return core::causal_conv::launch_lanes<RoundOutput, RoundInput, core::causal_conv::OrderedOps>(
            plan, core::causal_conv::LaneArgs<History>{lanes, input, lag_weights, dynamic, history, output}, stream);
    }

    // Copy of `elements` floats; `round` stores scalar_float::bf16_round of each (the function of the separate round).
    auto store_rows(const float* input, std::size_t elements, float* output, bool round) const {
        namespace prep = core::row_transforms;
        if (round) return prep::elements(elements, prep::CopyBf16Round{input, output}, stream);
        return prep::elements(elements, prep::Copy{input, output}, stream);
    }
    auto round(float* row, std::size_t elements, unsigned* failure = nullptr) const {
        namespace prep = core::row_transforms;
        if (failure) return prep::elements(elements, prep::CheckedBf16Round{row, failure}, stream);
        return prep::elements(elements, prep::Bf16Round{row}, stream);
    }
    auto clip(float* row, const std::uint16_t* gain, unsigned rows, unsigned heads, unsigned width,
              float threshold, bool position_scale, unsigned first_position,
              const std::uint32_t* device_position = nullptr) const {
        namespace prep = core::row_transforms;
        const auto scale = position_scale
            ? prep::LogPositionScale{first_position, Shape::kPositionFloor, Shape::kPositionAlpha}
            : prep::LogPositionScale{};
        return prep::l2_clip_bf16({row, gain, row, rows, heads, width, Shape::kAttentionEpsilon, threshold, scale},
                                 stream, device_position);
    }
    // One row per lane, row r at the device position positions[r * stride] (exactly clip() of that row alone).
    auto clip_rows(float* row, const std::uint16_t* gain, unsigned rows, unsigned heads, unsigned width,
                   float threshold, bool position_scale, const std::uint32_t* positions, unsigned stride) const {
        namespace prep = core::row_transforms;
        const auto scale = position_scale
            ? prep::LogPositionScale{0U, Shape::kPositionFloor, Shape::kPositionAlpha}
            : prep::LogPositionScale{};
        return prep::l2_clip_bf16_rows({row, gain, row, rows, heads, width, Shape::kAttentionEpsilon, threshold, scale},
                                      stream, positions, stride);
    }
    template <bool ReverseOrder = false>
    auto relative_logits(const float* input, const std::uint16_t* weights, float* output, unsigned rows,
                         unsigned* failure) const {
        namespace prep = core::row_transforms;
        const auto lines = std::size_t{rows} * Shape::kQueryHeads;
        const auto size = lines * Shape::kRelativeExtent;
        // Four adjacent outputs per element where the layout admits it: the same per-output chain (same bits).
        using Wide = prep::ShortBf16Projection<Shape::kRelativeWidth, true, 4U, ReverseOrder>;
        if (Wide::fits(input, weights, output, Shape::kRelativeExtent)) {
            if (failure) return prep::elements(Wide::launch_size(lines, Shape::kRelativeExtent),
                Wide{input, weights, output, Shape::kRelativeExtent, failure}, stream);
            return prep::elements(Wide::launch_size(lines, Shape::kRelativeExtent),
                prep::ShortBf16Projection<Shape::kRelativeWidth, false, 4U, ReverseOrder>{input, weights, output, Shape::kRelativeExtent},
                stream);
        }
        if (failure) return prep::elements(size,
            prep::ShortBf16Projection<Shape::kRelativeWidth, true, 1U, ReverseOrder>{input, weights, output, Shape::kRelativeExtent, failure},
            stream);
        return prep::elements(size,
            prep::ShortBf16Projection<Shape::kRelativeWidth, false, 1U, ReverseOrder>{input, weights, output, Shape::kRelativeExtent}, stream);
    }
    auto gate(const float* input, const float* logits, float* output, std::size_t elements) const {
        namespace prep = core::row_transforms;
        return prep::elements(elements, prep::Bf16SigmoidProduct{input, logits, output}, stream);
    }
    auto gate(const std::uint16_t* input, const float* logits, float* output, std::size_t elements) const {
        namespace prep = core::row_transforms;
        return prep::elements(elements, prep::Bf16SigmoidProductFromImage{input, logits, output}, stream);
    }
};

#endif

}  // namespace strix::attn_core
