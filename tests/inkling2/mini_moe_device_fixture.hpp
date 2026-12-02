#pragma once

#include "core/linear_microscaled_reference.hpp"
#include "inkling2/inkling2_mini_moe.hpp"
#include "inkling2/inkling2_mini_moe_dispatch.hpp"
#include "moe_core/microscaled_grouped_decode.hpp"
#include "strix/moe/combine.hpp"
#include "strix/weight/host_lowbit.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace strix::tests::mini_moe {

namespace model = strix::inkling2;
namespace packed = strix::weight::microscaled;
using model::kExpertWidth;
using model::kHiddenWidth;
constexpr unsigned tokens = 2;

template <class Device, class T>
struct Managed {
    T* data;
    std::size_t size;
    explicit Managed(std::size_t count) : data(static_cast<T*>(Device::allocate(count * sizeof(T)))), size(count) {}
    ~Managed() { Device::release(data); }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
    std::span<T> span() { return {data, size}; }
};

struct Math {
    __host__ __device__ static float exp(float value) { return ::expf(value); }
    __host__ __device__ static float tanh(float value) { return ::tanhf(value); }
};

template <class Device, bool Nvfp4>
struct Matrices {
    static constexpr unsigned code_ratio = Nvfp4 ? 2U : 1U;
    static constexpr unsigned block = Nvfp4 ? 16U : 32U;
    Managed<Device, std::uint8_t> gate_codes{std::size_t{kHiddenWidth} * kHiddenWidth / code_ratio};
    Managed<Device, std::uint8_t> gate_scales{std::size_t{kHiddenWidth} * kHiddenWidth / block};
    Managed<Device, std::uint8_t> down_codes{std::size_t{kExpertWidth} * kHiddenWidth / code_ratio};
    Managed<Device, std::uint8_t> down_scales{std::size_t{kExpertWidth} * kHiddenWidth / block};

    static void set(std::uint8_t* codes, unsigned row, unsigned inputs, unsigned col, bool negative) {
        const auto offset = std::size_t{row} * inputs / code_ratio + col / code_ratio;
        codes[offset] = Nvfp4 ? static_cast<std::uint8_t>((negative ? 10U : 2U) << (4U * (col % 2U)))
                              : static_cast<std::uint8_t>(negative ? 0xb8U : 0x38U);
    }

    explicit Matrices(bool negative) {
        constexpr auto scale = std::uint8_t{Nvfp4 ? 0x38U : 127U};
        std::ranges::fill(gate_codes.span(), std::uint8_t{0});
        std::ranges::fill(down_codes.span(), std::uint8_t{0});
        std::ranges::fill(gate_scales.span(), scale);
        std::ranges::fill(down_scales.span(), scale);
        for (unsigned col = 0; col < kExpertWidth; ++col) {
            set(gate_codes.data, 2U * col, kHiddenWidth, col, false);
            set(gate_codes.data, 2U * col + 1U, kHiddenWidth, col + kExpertWidth, false);
        }
        for (unsigned col = 0; col < kHiddenWidth; ++col)
            set(down_codes.data, col, kExpertWidth, col % kExpertWidth, negative);
    }

    model::MiniMoeExpert view() {
        return {{gate_codes.data, gate_scales.data, kHiddenWidth, kHiddenWidth, 1.0F,
                 packed::RowOrder::interleaved_halves},
                {down_codes.data, down_scales.data, kHiddenWidth, kExpertWidth, 1.0F, packed::RowOrder::contiguous}};
    }
};

template <class Device, bool Nvfp4>
bool run(typename Device::Stream stream) {
    constexpr unsigned layer = Nvfp4 ? model::kMxFp8First - 1U : model::kMxFp8First;
    constexpr unsigned assignments = tokens * model::kExpertsPerToken;
    const std::array<std::uint32_t, assignments> experts{6, 0, 7, 1, 5, 2, 4, 3, 8, 4, 9, 5, 7, 2, 6, 3};
    std::array<float, assignments> weights;
    for (unsigned i = 0; i < assignments; ++i)
        weights[i] = static_cast<float>((i % model::kExpertsPerToken) + 1U) * 0.125F;
    Matrices<Device, Nvfp4> positive(false), negative(true);
    std::array<model::MiniMoeExpert, model::kExperts> matrices;
    for (unsigned i = 0; i < matrices.size(); ++i) matrices[i] = i % 2U ? negative.view() : positive.view();

    Managed<Device, float> input(tokens * kHiddenWidth), output(tokens * kHiddenWidth);
    for (unsigned i = 0; i < input.size; ++i)
        input.data[i] = static_cast<float>(static_cast<int>((i + i / kHiddenWidth) % 23U) - 11) * 0.1234567F;

    const auto scratch = model::mini_moe_workspace_elements(tokens);
    Managed<Device, std::uint16_t> bf16(scratch);
    Managed<Device, float> fp32(scratch);
    const model::MiniMoeWorkspace workspace{bf16.span(), fp32.span()};
    const auto plan = model::prepare_mini_moe<typename Device::MoeBackend>(layer, tokens, experts, weights, matrices, workspace);
    Managed<Device, std::uint32_t> assignment_rows(assignments), combine_rows(assignments);
    Managed<Device, float> assignment_weights(assignments);
    using Tile = strix::moe_core::grouped_microscaled::TileRows;
    Managed<Device, Tile> gate_up(plan.gate_up.size()), down(plan.down.size());
    std::ranges::copy(plan.routes.grouping.assignment_rows, assignment_rows.data);
    std::ranges::copy(plan.routes.combine_rows, combine_rows.data);
    std::ranges::copy(plan.routes.assignment_weights, assignment_weights.data);
    std::ranges::copy(plan.gate_up, gate_up.data);
    std::ranges::copy(plan.down, down.data);
    const model::MiniMoeDevicePlan device{layer, tokens, assignment_rows.span(), combine_rows.span(),
                                             assignment_weights.span(), gate_up.span(), down.span()};
    const auto short_output = output.span().first(kHiddenWidth);
    if (model::enqueue_mini_moe<typename Device::MoeBackend>(device, input.span(), short_output, workspace, stream) !=
        Device::MoeBackend::invalid_value) return false;
    Device::require(model::enqueue_mini_moe<typename Device::MoeBackend>(
        device, input.span(), output.span(), workspace, stream));
    Device::sync(stream);

    for (unsigned row = 0; row < tokens; ++row) {
        for (unsigned col = 0; col < kHiddenWidth; ++col) {
            using strix::moe::combine_round_bf16;
            const unsigned index = row * kHiddenWidth + col % kExpertWidth;
            const float gate = combine_round_bf16(input.data[index]);
            const float up = combine_round_bf16(input.data[index + kExpertWidth]);
            const float active = combine_round_bf16(model::kMiniExpertActivation<Math>(gate, up));
            float expected = 0.0F;
            for (unsigned expert = 0; expert < model::kExperts; ++expert) {
                for (unsigned slot = 0; slot < model::kExpertsPerToken; ++slot) {
                    const unsigned assignment = row * model::kExpertsPerToken + slot;
                    if (experts[assignment] == expert)
                        expected += weights[assignment] * (expert % 2U ? -active : active);
                }
            }
            if (output.data[row * kHiddenWidth + col] != combine_round_bf16(expected)) {
                std::cerr << "Mini MoE mismatch at row " << row << " and column " << col << '\n';
                return false;
            }
        }
    }
    // The gate-up epilogue form (a separate activation region; HIP) stores the same bits as the two-step form.
    Managed<Device, std::uint16_t> activation(model::mini_moe_activation_elements(tokens));
    Managed<Device, float> epilogue_output(tokens * kHiddenWidth);
    const model::MiniMoeWorkspace epilogue_workspace{bf16.span(), fp32.span(), activation.span()};
    Device::require(model::enqueue_mini_moe<typename Device::MoeBackend>(
        device, input.span(), epilogue_output.span(), epilogue_workspace, stream));
    Device::sync(stream);
    for (std::size_t i = 0; i < output.size; ++i) {
        if (std::bit_cast<std::uint32_t>(output.data[i]) != std::bit_cast<std::uint32_t>(epilogue_output.data[i])) {
            std::cerr << "Mini MoE epilogue form differs from the two-step form at " << i << '\n';
            return false;
        }
    }
    return true;
}

template <class Device>
bool run_resident(typename Device::Stream stream) {
    namespace grouped = strix::moe_core::device_grouped;
    // Multiple CSR chunks and a partial router block; expert 0 spans two tiles (131 rows with 128-row tiles).
    constexpr unsigned tile_rows = Device::MoeBackend::rows_per_tile;
    constexpr unsigned rows = tile_rows + 3U;
    constexpr unsigned assignments = rows * model::kExpertsPerToken;
    constexpr unsigned tile_capacity = grouped::tile_bound(rows, model::kExpertsPerToken, model::kExperts, tile_rows);
    constexpr unsigned layer = model::kMxFp8First - 1U;
    constexpr float sentinel = -171.0F;

    Managed<Device, float> input(rows * kHiddenWidth), output(rows * kHiddenWidth);
    for (std::size_t i = 0; i < input.size; ++i) input.data[i] = (i % 3U == 0U) ? -1.0F : 0.5F;
    Managed<Device, float> logits(rows * model::kExperts), bias(model::kExperts);
    std::ranges::fill(logits.span(), -12.0F);
    std::ranges::fill(bias.span(), 0.0F);
    bias.data[0] = 0.25F;  // Changes order, but does not appear in the mixture weights.
    for (unsigned row = 0; row < rows; ++row) {
        auto* values = logits.data + std::size_t(row) * model::kExperts;
        values[0] = -0.5F;  // This expert spans more than one tile for both backends.
        for (unsigned slot = 1; slot < model::kExpertsPerToken; ++slot) {
            values[1U + (row * 7U + slot * 13U) % (model::kExperts - 1U)] = 0.0F;
        }
    }
    const auto oracle_route = model::select_mini_routes(logits.span(), bias.span());
    const auto oracle = strix::moe_core::build_expert_major_plan(
        {rows, model::kExpertsPerToken, model::kExperts, 0, oracle_route.experts}, oracle_route.weights, tile_rows);

    Matrices<Device, true> positive(false), negative(true);
    Managed<Device, model::MiniMoeExpert> matrices(model::kExperts);
    for (unsigned e = 0; e < model::kExperts; ++e) matrices.data[e] = (e % 2U) ? negative.view() : positive.view();
    const auto work_elements = model::mini_moe_workspace_elements(rows);
    Managed<Device, std::uint16_t> bf16(work_elements);
    Managed<Device, float> fp32(work_elements);
    const model::MiniMoeWorkspace workspace{bf16.span(), fp32.span()};
    using Planner = grouped::Planner<model::kExperts, model::kExpertsPerToken>;
    Managed<Device, unsigned> ids(assignments), route_status(rows), scratch(Planner::scratch_bytes(rows) / sizeof(unsigned));
    Managed<Device, float> weights(assignments), assignment_weights(assignments);
    Managed<Device, unsigned> offsets(model::kExperts + 1U), touched(model::kExperts), experts(tile_capacity);
    Managed<Device, unsigned> begins(tile_capacity + 1U), row_ids(assignments), slots(assignments);
    Managed<Device, unsigned> combine_rows(assignments), tile_count(1), failure(1);
    Managed<Device, grouped::TileRows> gate_up(tile_capacity), down(tile_capacity);
    const model::MiniMoeResidentRouteBuffers route{ids.span(), route_status.span(), scratch.span(), weights.span()};
    const grouped::CsrTables csr{offsets.data, touched.data, experts.data, begins.data, row_ids.data, slots.data};
    const grouped::Output out{assignment_weights.data, combine_rows.data, gate_up.data, down.data,
                              tile_count.data, failure.data, tile_capacity};
    const auto enqueue = [&] {
        Device::require(Device::enqueue_resident(layer, rows, input.span(), logits.span(), bias.span(), output.span(),
                                                route, matrices.span(), csr, out, workspace, stream, nullptr));
        Device::sync(stream);
    };
    enqueue();
    if (*failure.data != 0U || *tile_count.data != oracle.tiles.size() ||
        !std::ranges::all_of(route_status.span(), [](unsigned value) { return value == 0U; }) ||
        !std::ranges::equal(ids.span(), oracle_route.experts) ||
        !std::ranges::equal(row_ids.span(), oracle.grouping.assignment_rows) ||
        !std::ranges::equal(slots.span(), oracle.grouping.assignment_slots) ||
        !std::ranges::equal(offsets.span(), oracle.grouping.expert_offsets) ||
        !std::ranges::equal(combine_rows.span(), oracle.combine_rows)) return false;
    for (unsigned i = 0; i < assignments; ++i) {
        if (!(std::abs(weights.data[i] - oracle_route.weights[i]) <= 1e-6F) ||
            !(std::abs(assignment_weights.data[i] - oracle.assignment_weights[i]) <= 1e-6F)) return false;
    }
    for (unsigned i = 0; i < *tile_count.data; ++i) {
        const auto& tile = oracle.tiles[i];
        if (experts.data[i] != tile.expert || begins.data[i] != tile.first_assignment ||
            gate_up.data[i].rows != tile.rows || down.data[i].rows != tile.rows) return false;
    }

    // Compare the grouped computation with scalar activation and combination.
    // Use device route weights here since the normalization is checked above.
    using strix::moe::combine_round_bf16;
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned col = 0; col < kHiddenWidth; ++col) {
            const auto base = std::size_t(row) * kHiddenWidth + col % kExpertWidth;
            const float active = combine_round_bf16(model::kMiniExpertActivation<Math>(
                input.data[base], input.data[base + kExpertWidth]));
            float expected = 0.0F;
            for (unsigned rank = 0; rank < model::kExpertsPerToken; ++rank) {
                const auto index = std::size_t(row) * model::kExpertsPerToken + rank;
                const auto grouped_row = oracle.combine_rows[index];
                const auto slot = oracle.grouping.assignment_slots[grouped_row];
                const bool neg = oracle_route.experts[std::size_t(row) * model::kExpertsPerToken + slot] % 2U != 0;
                expected += assignment_weights.data[grouped_row] * (neg ? -active : active);
            }
            if (output.data[std::size_t(row) * kHiddenWidth + col] != combine_round_bf16(expected)) return false;
        }
    }

    // A nonfinite route on reuse must neither consume old descriptors nor write output.
    // Put the invalid input on a different lane to exercise the wave vote.
    logits.data[33] = std::numeric_limits<float>::quiet_NaN();
    std::ranges::fill(output.span(), sentinel);
    enqueue();
    return route_status.data[0] == 1U &&
           std::ranges::all_of(route_status.span().subspan(1), [](unsigned value) { return value == 0U; }) &&
           std::ranges::all_of(ids.span().first(model::kExpertsPerToken),
                               [](unsigned id) { return id == model::kExperts; }) &&
           std::ranges::all_of(weights.span().first(model::kExpertsPerToken),
                               [](float weight) { return weight == 0.0F; }) &&
           *failure.data != 0U && *tile_count.data == 0U &&
           std::ranges::all_of(output.span(), [](float v) { return v == sentinel; });
}

template <class Device, bool Nvfp4>
bool run_r1(typename Device::Stream stream) {
    namespace r1 = strix::moe_core::microscaled_r1;
    constexpr unsigned top_k = model::kExpertsPerToken;
    constexpr auto format = Nvfp4 ? packed::MatrixFormat::nvfp4 : packed::MatrixFormat::mxfp8;
    constexpr std::array order{6U, 2U, 0U, 5U, 3U, 4U, 7U, 1U};
    Matrices<Device, Nvfp4> positive(false), negative(true);
    Managed<Device, model::MiniMoeExpert> matrices(top_k);
    Managed<Device, unsigned> ids(top_k), failure(1);
    Managed<Device, float> weights(top_k), input(kHiddenWidth), output(kHiddenWidth);
    Managed<Device, std::uint16_t> activation(std::size_t(top_k) * kExpertWidth);
    std::ranges::copy(order, ids.data);
    for (unsigned slot = 0; slot < top_k; ++slot) {
        matrices.data[slot] = slot % 2U ? negative.view() : positive.view();
        weights.data[slot] = static_cast<float>(slot + 1U) / 8.0F;
    }
    for (unsigned i = 0; i < kHiddenWidth; ++i) input.data[i] = (i % 5U == 0U) ? -1.0F : 0.5F;
    failure.data[0] = 0;
    const r1::Args args{matrices.data, ids.data, weights.data, failure.data, input.data, activation.data, output.data,
                        top_k, kHiddenWidth, kExpertWidth, model::kMlpGateSoftcap, model::kMlpUpSoftcap};
    const auto launch = [&] {
        Device::require(r1::launch<format, top_k>(args, stream));
        Device::sync(stream);
    };
    launch();
    using strix::moe::combine_round_bf16;
    for (unsigned col = 0; col < kHiddenWidth; ++col) {
        const auto from = col % kExpertWidth;
        const float active = combine_round_bf16(model::kMiniExpertActivation<Math>(
            input.data[from], input.data[from + kExpertWidth]));
        float expected = 0.0F;
        for (unsigned expert = 0; expert < top_k; ++expert) {
            const auto slot = std::ranges::find(order, expert) - order.begin();
            expected += weights.data[slot] * (expert % 2U ? -active : active);
        }
        if (output.data[col] != combine_round_bf16(expected)) return false;
    }

    constexpr float sentinel = -171.0F;
    failure.data[0] = 1U;
    std::ranges::fill(output.span(), sentinel);
    launch();
    return std::ranges::all_of(output.span(), [](float v) { return v == sentinel; });
}

// Several routed rows in one R1 launch: every row's activations and output are bitwise those of a one-row launch on
// that row (rows share experts and differ in inputs, route order and weights). Rows = 8 (r1::kUnionMinRows on HIP)
// runs the decode plan's expert union.
template <class Device, bool Nvfp4, unsigned Rows = 3U>
bool run_r1_rows(typename Device::Stream stream) {
    namespace r1 = strix::moe_core::microscaled_r1;
    constexpr unsigned top_k = model::kExpertsPerToken, rows = Rows;
    constexpr auto format = Nvfp4 ? packed::MatrixFormat::nvfp4 : packed::MatrixFormat::mxfp8;
    Matrices<Device, Nvfp4> positive(false), negative(true);
    Managed<Device, model::MiniMoeExpert> matrices(top_k);
    Managed<Device, unsigned> ids(rows * top_k), failure(rows);
    Managed<Device, float> weights(rows * top_k), input(rows * kHiddenWidth), output(rows * kHiddenWidth),
        single(kHiddenWidth);
    Managed<Device, std::uint16_t> activation(std::size_t(rows) * top_k * kExpertWidth),
        single_activation(std::size_t(top_k) * kExpertWidth);
    for (unsigned e = 0; e < top_k; ++e) matrices.data[e] = e % 3U ? negative.view() : positive.view();
    for (unsigned a = 0; a < rows * top_k; ++a) {
        ids.data[a] = (a * 5U + a / top_k) % top_k;
        weights.data[a] = static_cast<float>(a % 7U + 1U) / 9.0F;
    }
    for (unsigned i = 0; i < rows * kHiddenWidth; ++i)
        input.data[i] = static_cast<float>(static_cast<int>((i * 37U + i / kHiddenWidth) % 23U) - 11) / 8.0F;
    std::ranges::fill(failure.span(), 0U);
    const r1::Args args{matrices.data, ids.data, weights.data, failure.data, input.data, activation.data, output.data,
                        top_k, kHiddenWidth, kExpertWidth, model::kMlpGateSoftcap, model::kMlpUpSoftcap};
    if (r1::launch<format, top_k>(args, stream, 0U) == Device::MoeBackend::success ||
        r1::launch<format, top_k>(args, stream, r1::kMaxLaunchRows + 1U) == Device::MoeBackend::success) return false;
    constexpr bool wide = rows > r1::kMaxLaunchRows;
    Device::require(r1::launch_rows<format, top_k>(args, stream, rows, rows,
                                                  wide || r1::expert_union_selected(), wide));
    Device::sync(stream);
    for (unsigned row = 0; row < rows; ++row) {
        r1::Args one = args;
        one.ids += row * top_k;
        one.weights += row * top_k;
        one.input += std::size_t(row) * kHiddenWidth;
        one.failure += row;
        one.activation = single_activation.data;
        one.output = single.data;
        Device::require(r1::launch<format, top_k>(one, stream));
        Device::sync(stream);
        if (std::memcmp(single.data, output.data + std::size_t(row) * kHiddenWidth, kHiddenWidth * sizeof(float)) ||
            std::memcmp(single_activation.data, activation.data + std::size_t(row) * top_k * kExpertWidth,
                        std::size_t(top_k) * kExpertWidth * sizeof(std::uint16_t))) return false;
    }
    // A failed route row stops only that row.
    constexpr float sentinel = -171.0F;
    failure.data[1] = 1U;
    std::ranges::fill(output.span(), sentinel);
    Device::require(r1::launch_rows<format, top_k>(args, stream, rows, rows, false, wide));
    Device::sync(stream);
    for (unsigned i = 0; i < rows * kHiddenWidth; ++i)
        if ((output.data[i] == sentinel) != (i / kHiddenWidth == 1U)) return false;
    return true;
}

// Compare packed arithmetic, including a split expert, short expert tails, a
// replayed duplicate, an invalid id, and a failed row in a healthy batch.
template <class Device, bool Nvfp4, unsigned TopK = model::kExpertsPerToken>
bool run_r1_grouped(typename Device::Stream stream, unsigned rows) {
    namespace r1 = strix::moe_core::microscaled_r1;
    constexpr unsigned top_k = TopK, experts = model::kExperts;
    constexpr auto format = Nvfp4 ? packed::MatrixFormat::nvfp4 : packed::MatrixFormat::mxfp8;
    const unsigned assignments = rows * top_k;
    Matrices<Device, Nvfp4> positive(false), negative(true);
    Managed<Device, model::MiniMoeExpert> matrices(experts);
    Managed<Device, unsigned> ids(assignments), status(rows);
    Managed<Device, float> weights(assignments), input(std::size_t{rows} * kHiddenWidth),
        output(input.size), reference(input.size);
    Managed<Device, std::uint16_t> activation(std::size_t{assignments} * kExpertWidth),
        reference_activation(activation.size);

    for (unsigned e = 0; e < experts; ++e) matrices.data[e] = e % 3U ? negative.view() : positive.view();
    for (unsigned r = 0; r < rows; ++r) {
        ids.data[r * top_k] = 0U;
        for (unsigned slot = 1U; slot < top_k; ++slot) {
            ids.data[r * top_k + slot] = 1U + (r * 13U + slot * 17U) % (experts - 1U);
        }
    }
    for (unsigned a = 0; a < assignments; ++a) weights.data[a] = static_cast<float>(a % 17U + 1U) / 29.0F;
    for (std::size_t i = 0; i < input.size; ++i)
        input.data[i] = static_cast<float>(static_cast<int>((i * 37U + i / kHiddenWidth) % 23U) - 11) / 8.0F;

    std::ranges::fill(status.span(), 0U);
    if (rows >= 4U) {
        status.data[1] = 1U;
        ids.data[2U * top_k + 1U] = ids.data[2U * top_k];
        ids.data[3U * top_k + 1U] = experts;
    }
    std::ranges::fill(output.span(), -171.0F);
    std::ranges::fill(reference.span(), -171.0F);
    std::ranges::fill(activation.span(), std::uint16_t{0xDEAD});
    std::ranges::fill(reference_activation.span(), std::uint16_t{0xDEAD});

    r1::Args args{matrices.data, ids.data, weights.data, status.data, input.data, reference_activation.data, reference.data,
                  experts, kHiddenWidth, kExpertWidth, model::kMlpGateSoftcap, model::kMlpUpSoftcap};
    for (unsigned r = 0; r < rows; ++r) {
        auto row = r1::rows_chunk<top_k>(args, r);
        row.activation += std::size_t{r} * top_k * kExpertWidth;
        Device::require(r1::launch<format, top_k>(row, stream));
    }
    args.activation = activation.data;
    args.output = output.data;
    Device::require(r1::launch_grouped_decode<format, top_k>(args, rows, activation.size, stream));
    Device::sync(stream);
    if (std::memcmp(reference.data, output.data, output.span().size_bytes()) ||
        std::memcmp(reference_activation.data, activation.data, activation.span().size_bytes())) {
        std::cerr << "Packed grouped decode differs at width " << rows << ", NVFP4 " << Nvfp4 << '\n';
        return false;
    }

    // HIP supports both formats. The CUDA resident dispatch uses the compact
    // form for its NVFP4 banks.
#if defined(__HIPCC__)
    constexpr bool compact_supported = true;
#else
    constexpr bool compact_supported = Nvfp4;
#endif
    if constexpr (compact_supported) {
        namespace grouped = strix::moe_core::grouped_decode;
        Managed<Device, unsigned> plan(grouped::compact_tile_bytes(rows, top_k, experts) / sizeof(unsigned));
        Managed<Device, float> projections(std::size_t{assignments} * kHiddenWidth / 2U);
        const r1::GroupedDecodeWorkspace scratch{activation.size, plan.span(), projections.span()};
        if (r1::try_launch_staged_grouped_decode<format, experts, top_k>(
                args, rows, {activation.size, plan.span().first(plan.size - 1U), projections.span()}, stream) ||
            r1::try_launch_staged_grouped_decode<format, experts, top_k>(
                args, rows, {activation.size, plan.span(), projections.span().first(projections.size - 1U)}, stream))
            return false;
        std::ranges::fill(output.span(), -171.0F);
        std::ranges::fill(activation.span(), std::uint16_t{0xDEAD});
        const auto staged = [&] {
#if defined(__HIPCC__)
            // A nine-row cohort must build the compact plan even with the short batch option on.
            if (rows == 9U && grouped::staged_decode_selected() &&
                grouped::admit_packed_rows(rows, grouped::packed_rows_mode())) {
                plan.data[0] = 0U;
                return grouped::try_launch<experts, top_k>(format, rows, args, scratch, stream);
            }
#endif
            return r1::try_launch_staged_grouped_decode<format, experts, top_k>(args, rows, scratch, stream);
        }();
        if (!staged) return false;
        Device::require(*staged);
        Device::sync(stream);
        if (std::memcmp(reference.data, output.data, output.span().size_bytes()) ||
            std::memcmp(reference_activation.data, activation.data, activation.span().size_bytes())) {
            std::cerr << "Staged grouped decode differs at width " << rows << ", NVFP4 " << Nvfp4 << '\n';
            return false;
        }
#if defined(__HIPCC__)
        if (rows == 9U && plan.data[0] == 0U) {
            std::cerr << "Nine-row cohort did not launch the compact MoE plan, NVFP4 " << Nvfp4 << '\n';
            return false;
        }
        if (rows > grouped::kTileAssignments) {
            std::ranges::fill(output.span(), -171.0F);
            std::ranges::fill(activation.span(), std::uint16_t{0xDEAD});
            const auto whole = r1::try_launch_whole_decode_tiles<format, experts, top_k>(
                args, rows, scratch, stream);
            if (!whole) return false;
            Device::require(*whole);
            Device::sync(stream);
            if (std::memcmp(reference.data, output.data, output.span().size_bytes()) ||
                std::memcmp(reference_activation.data, activation.data, activation.span().size_bytes())) {
                std::cerr << "Whole grouped decode differs at width " << rows << ", NVFP4 " << Nvfp4 << '\n';
                return false;
            }
            std::cout << "PASS whole grouped decode format=" << (Nvfp4 ? "nvfp4" : "mxfp8")
                      << " rows=" << rows << " top_k=" << top_k << '\n';
        }
#endif
    }
#if defined(__HIPCC__)
    namespace grouped_decode = strix::moe_core::grouped_decode;
    if (rows <= strix::moe::expert_union::max_rows) {
        const bool test_dispatch = grouped_decode::admit_hip_whole_expert_verify(
            rows, grouped_decode::packed_rows_mode(), true, grouped_decode::grouped_verify_mode(),
            grouped_decode::short_hip_batch_selected());
        std::ranges::fill(output.span(), -171.0F);
        std::ranges::fill(activation.span(), std::uint16_t{0xDEAD});
        const auto whole = test_dispatch ? grouped_decode::try_launch<experts, top_k>(
            format, rows, args, {activation.size, {}, {}}, stream, true) :
            r1::try_launch_hip_whole_expert<format, top_k>(args, rows, stream, true);
        if (!whole) return false;
        Device::require(*whole);
        Device::sync(stream);
        if (std::memcmp(reference.data, output.data, output.span().size_bytes()) ||
            std::memcmp(reference_activation.data, activation.data, activation.span().size_bytes())) {
            std::cerr << "Whole-expert verify differs at width " << rows << ", NVFP4 " << Nvfp4 << '\n';
            return false;
        }
    }
#endif

    return true;
}

// Check the FP32 R1 dot before BF16 epilogues can hide a projection error.
template <packed::MatrixFormat Format, unsigned Outputs, unsigned Columns, class Input>
__global__ void r1_fixture_dot(packed::PackedMatrix matrix, unsigned columns, const Input* input, float* output) {
    namespace r1 = strix::moe_core::microscaled_r1::detail;
    const unsigned col = blockIdx.x * Columns;
    const unsigned lane = threadIdx.x;
    const unsigned live = columns - col;
    float dot[Outputs];
    r1::dot_rows<Format, Columns>(matrix, col, columns, live, input, static_cast<unsigned>(matrix.columns), lane, dot);
    if (lane == 0U) {
        for (unsigned i = 0; i < Outputs; ++i) {
            if (i % Columns < live) output[col + i % Columns + (i / Columns) * columns] = dot[i];
        }
    }
}

template <class Device, packed::MatrixFormat Format, class Input, unsigned Columns, unsigned Groups>
bool run_r1_dot(typename Device::Stream stream, unsigned width) {
    using Operand = packed::PackedOperand<Format>;
    namespace codec = strix::weight::scalar_float;
    constexpr unsigned columns = 5;
    constexpr unsigned rows = columns * Groups;
    constexpr auto order = Groups == 2U ? packed::RowOrder::interleaved_halves : packed::RowOrder::contiguous;
    constexpr std::array<std::uint8_t, 5> fp4_scales{0x30U, 0x38U, 0x3aU, 0x42U, 0x47U};
    constexpr std::array<std::uint8_t, 6> fp8_codes{0x01U, 0x30U, 0x35U, 0x3fU, 0x9bU, 0xbcU};
    using Sp3 = strix::weight::sp::SP3Storage;
    constexpr bool sp3 = Format == packed::MatrixFormat::sp3;
    constexpr bool affine = Format == packed::MatrixFormat::affine4;
    constexpr unsigned ratio = (Operand::kNvfp4 || affine) ? 2U : 1U;
    const auto tag_bytes = std::size_t{rows} * width / Operand::kBlockColumns;
    const auto aux_bytes = sp3 ? 4U : tag_bytes + (affine ? 2U * rows + packed::kAffine4TableBytes : 0U);
    Managed<Device, std::uint8_t> codes(sp3 ? rows * Sp3::row_bytes(width) : std::size_t{rows} * width / ratio);
    Managed<Device, std::uint8_t> scales(aux_bytes);
    Managed<Device, Input> input(width);
    Managed<Device, float> output(rows + 1U);
    const packed::PackedMatrix matrix{codes.data, scales.data, rows, width, sp3 ? -10.0F : 13.0F / 31.0F, order};
    const Operand operand{matrix};
    if constexpr (sp3) {
        const auto table = strix::weight::sp::default_table<3>();
        std::copy_n(table.begin(), Sp3::levels, scales.data);
        for (unsigned row = 0; row < rows; ++row) {
            auto* bytes = codes.data + row * Sp3::row_bytes(width);
            for (unsigned k = 0; k < width; k += Sp3::elements) {
                std::array<unsigned, Sp3::elements> indices{};
                std::array<std::uint8_t, Sp3::groups> steps{};
                for (unsigned j = 0; j < indices.size(); ++j) indices[j] = (j + j / 3U + row + k / 128U) % 8U;
                for (unsigned g = 0; g < steps.size(); ++g) steps[g] = static_cast<std::uint8_t>((5U * row + g) % 21U);
                strix::weight::sp::pack_block<Sp3>(indices.data(), steps.data(), bytes + k / Sp3::elements * Sp3::bytes);
            }
        }
    } else {
        if constexpr (affine) {
            std::ranges::fill(scales.span(), 0U);
            // Distinct row factors and tag factors in the affine sidecar.
            auto* row_scales = scales.data + tag_bytes;
            auto* table = row_scales + 2U * rows;
            for (unsigned row = 0; row < rows; ++row)
                row_scales[2U * row + 1U] = static_cast<std::uint8_t>(0x34U + row % 5U);
            for (unsigned tag = 0; tag < fp4_scales.size(); ++tag) {
                table[4U * tag + 1U] = static_cast<std::uint8_t>(0x30U + tag);
                table[4U * tag + 3U] = static_cast<std::uint8_t>(0xbcU - tag);
            }
        }
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned byte = 0; byte < width / ratio; ++byte) {
                const auto index = std::size_t{row} * (width / ratio) + byte;
                const auto seed = 11U * row + 7U * byte + byte / 3U;
                if constexpr (Operand::kNvfp4 || affine) codes.data[index] = static_cast<std::uint8_t>(seed & 0xffU);
                else codes.data[index] = fp8_codes[seed % fp8_codes.size()];
            }
            for (unsigned block = 0; block < width / Operand::kBlockColumns; ++block) {
                const auto index = row * (width / Operand::kBlockColumns) + block;
                const auto variation = (row + 3U * block) % fp4_scales.size();
                if constexpr (Operand::kNvfp4) scales.data[index] = fp4_scales[variation];
                else if constexpr (affine) scales.data[index] = static_cast<std::uint8_t>(variation);
                else scales.data[index] = static_cast<std::uint8_t>(125U + variation);
            }
        }
    }
    std::vector<float> rounded(width);
    for (unsigned k = 0; k < width; ++k) {
        const float value = static_cast<float>(static_cast<int>((k + k / 13U) % 37U) - 18) / 13.0F;
        const auto bf16 = codec::bf16_encode(value);
        rounded[k] = std::bit_cast<float>(std::uint32_t{bf16} << 16U);
        if constexpr (std::is_same_v<Input, float>) input.data[k] = value;
        else input.data[k] = bf16;
    }
    constexpr float sentinel = -171.0F;
    std::ranges::fill(output.span(), sentinel);
    const auto launch = [&] {
        r1_fixture_dot<Format, Columns * Groups, Columns><<<(columns - 1U) / Columns + 1U, 32U, 0, stream>>>(
            matrix, columns, input.data, output.data);
        Device::sync(stream);
    };
    launch();
    std::array<float, rows> reference{};
    strix::core::microscaled_matvec_reference<Format>(matrix, rounded, reference);
    std::array<std::uint32_t, rows> first{};
    for (unsigned row = 0; row < rows; ++row) {
#if defined(__HIPCC__)
        if constexpr (Operand::kNvfp4) {
            // Replay the register-budget kernel's lane partition using the
            // original pair decoder, then reproduce the DPP tree for lane zero.
            constexpr unsigned lanes = 32U;
            const unsigned chunk = width % 32U == 0U ? 32U : 2U;
            const auto address = operand.tile16_address(row, 0);
            std::array<float, lanes> sums{};
            for (unsigned lane = 0; lane < lanes; ++lane) {
                for (unsigned start = chunk * lane; start < width; start += chunk * lanes) {
                    for (unsigned k = start; k < start + chunk; k += 2U) {
                        const auto scale = Operand::decode_scale(address.scale_code[k / Operand::kBlockColumns]);
                        const auto pair = operand.decode_pair(address.codes + k / 2U, scale);
                        sums[lane] = std::fma(std::bit_cast<float>(pair << 16U), rounded[k], sums[lane]);
                        sums[lane] = std::fma(std::bit_cast<float>(pair & 0xffff0000U), rounded[k + 1U], sums[lane]);
                    }
                }
            }
            for (unsigned mask = lanes / 2U; mask != 0U; mask /= 2U) {
                for (unsigned lane = 0; lane < mask; ++lane) sums[lane] += sums[lane | mask];
            }
            if (std::bit_cast<std::uint32_t>(output.data[row]) != std::bit_cast<std::uint32_t>(sums[0])) {
                std::cerr << "NVFP4 R1 dot bits differ at width " << width << ", row " << row << '\n';
                return false;
            }
        }
#endif
        float magnitude = 0.0F;
        for (unsigned k = 0; k < width; k += 16U) {
            std::uint32_t weights[8];
            operand.decode_bf16(operand.load_tile16(row, k), weights);
            for (unsigned pair = 0; pair < 8U; ++pair) {
                const float lo = std::bit_cast<float>(weights[pair] << 16U);
                const float hi = std::bit_cast<float>(weights[pair] & 0xffff0000U);
                magnitude += std::abs(lo * rounded[k + 2U * pair]) + std::abs(hi * rounded[k + 2U * pair + 1U]);
            }
        }
        // Scale the tolerance by the term magnitudes even when the sum cancels.
        constexpr float tolerance = 0x1p-15F;
        if (!(std::abs(output.data[row] - reference[row]) <= tolerance * magnitude)) {
            std::cerr << "R1 dot differs from serial reference at width " << width << ", row " << row << '\n';
            return false;
        }
        first[row] = std::bit_cast<std::uint32_t>(output.data[row]);
    }
    if (output.data[rows] != sentinel) return false;
    std::ranges::fill(output.span(), sentinel);
    launch();
    for (unsigned row = 0; row < rows; ++row) {
        if (std::bit_cast<std::uint32_t>(output.data[row]) != first[row]) return false;
    }
    return output.data[rows] == sentinel;
}

template <class Device>
bool verify_dispatch(typename Device::Stream stream) {
    return run<Device, true>(stream) && run<Device, false>(stream) && run_resident<Device>(stream);
}

template <class Device>
bool verify_r1(typename Device::Stream stream) {
    using packed::MatrixFormat;
    namespace r1 = strix::moe_core::microscaled_r1::detail;
    return run_r1<Device, true>(stream) && run_r1<Device, false>(stream) &&
           run_r1_rows<Device, true>(stream) && run_r1_rows<Device, false>(stream) &&
           run_r1_rows<Device, true, 8U>(stream) && run_r1_rows<Device, false, 8U>(stream) &&
           run_r1_rows<Device, false, 32U>(stream) &&
           run_r1_grouped<Device, true>(stream, 2U) && run_r1_grouped<Device, false>(stream, 2U) &&
           run_r1_grouped<Device, true>(stream, 4U) && run_r1_grouped<Device, false>(stream, 4U) &&
           run_r1_grouped<Device, true>(stream, 7U) && run_r1_grouped<Device, false>(stream, 7U) &&
           run_r1_grouped<Device, true>(stream, 8U) && run_r1_grouped<Device, false>(stream, 8U) &&
           run_r1_grouped<Device, true>(stream, 17U) && run_r1_grouped<Device, false>(stream, 17U) &&
#if defined(__HIPCC__)
           run_r1_grouped<Device, true>(stream, 9U) && run_r1_grouped<Device, false>(stream, 9U) &&
           run_r1_grouped<Device, true>(stream, 32U) && run_r1_grouped<Device, false>(stream, 32U) &&
           run_r1_grouped<Device, true, 6U>(stream, 32U) && run_r1_grouped<Device, false, 6U>(stream, 32U) &&
#endif
           run_r1_grouped<Device, true>(stream, 64U) && run_r1_grouped<Device, false>(stream, 64U) &&
           run_r1_dot<Device, MatrixFormat::nvfp4, float, r1::kGateColumns, 2U>(stream, kHiddenWidth) &&
           run_r1_dot<Device, MatrixFormat::mxfp8, float, r1::kGateColumns, 2U>(stream, kHiddenWidth) &&
           run_r1_dot<Device, MatrixFormat::nvfp4, std::uint16_t, r1::kDownColumns, 1U>(stream, kExpertWidth) &&
           run_r1_dot<Device, MatrixFormat::mxfp8, std::uint16_t, r1::kDownColumns, 1U>(stream, kExpertWidth) &&
           run_r1_dot<Device, MatrixFormat::nvfp4, float, r1::kGateColumns, 2U>(stream, 48U);
}

template <class Device>
int verify() {
    const auto stream = Device::create_stream();
    const bool passed = verify_dispatch<Device>(stream) && verify_r1<Device>(stream);
    Device::destroy_stream(stream);
    return passed ? 0 : 1;
}

}  // namespace strix::tests::mini_moe
