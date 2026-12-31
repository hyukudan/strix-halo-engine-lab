#pragma once

#include "core/trellis_format.hpp"
#include "strix/weight/types.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace strix::hy4::exl3 {

// Checkpoint metadata only. In particular K3.5 cannot be passed to an integer-bit decoder.
enum class Pack { bpw365, bpw418 };
enum class Role {
    expert_gate, expert_up, expert_down, q_a, kv_a_with_mqa, linear_gate, o_proj,
    q_b, kv_b, indexer_query, dense, shared_expert, latent_up, latent_down, lm_head, draft, vision
};

using core::trellis::Format;
enum class Rate : unsigned { k35 = 7, k4 = 8, k5 = 10, k6 = 12, k8 = 16 }; // twice K

// .trellis [inputs/16, outputs/16, words] I16, .suh/.svh F16, .mul1 scalar I32.
struct Linear {
    Rate rate;
    static constexpr auto mul1 = core::trellis::Mul1Constants::kMultiplier;
    constexpr unsigned tile_words_i16() const {
        return static_cast<unsigned>(Format::tile_bytes(static_cast<int>(rate))) / 4U;
    }
};

// Zero-based layer within the corresponding stack. The single head uses index zero.
constexpr std::optional<Linear> linear(Pack pack, Role role, unsigned layer) {
    if (pack != Pack::bpw365 && pack != Pack::bpw418) return {};
    if (layer >= 42) return {};
    const bool small = pack == Pack::bpw365;
    const bool sparse = layer == 0 || layer % 4 == 1;
    switch (role) {
    case Role::expert_down:
        for (unsigned override_layer : {1U, 2U, 21U, 25U, 36U, 41U})
            if (layer == override_layer) return Linear{small ? Rate::k4 : Rate::k5};
        [[fallthrough]];
    case Role::expert_gate:
    case Role::expert_up:
        if (!layer) return {};
        return Linear{small ? Rate::k35 : Rate::k4};
    case Role::o_proj: return Linear{small && !sparse ? Rate::k6 : Rate::k8};
    case Role::draft:
        if (layer >= 5) return {};
        return Linear{Rate::k6};
    case Role::vision:
        if (layer >= 27) return {};
        return Linear{Rate::k6};
    case Role::q_a:
    case Role::kv_a_with_mqa:
    case Role::linear_gate: return Linear{Rate::k6};
    case Role::indexer_query:
        if (!sparse) return {};
        return Linear{Rate::k8};
    case Role::dense:
    case Role::lm_head:
        if (layer) return {};
        return Linear{Rate::k8};
    case Role::shared_expert:
    case Role::latent_up:
    case Role::latent_down:
        if (!layer) return {};
        [[fallthrough]];
    case Role::q_b:
    case Role::kv_b: return Linear{Rate::k8};
    }
    return {};
}

// exl3_ngram_trellis v1, stored target, mul1. Each layer has its own file.
// Unlike a linear, .trellis is I16 [rows,31] including one extra word per row.
struct Engram {
    unsigned layer;
    std::uint64_t rows;
    std::uint64_t data_start; // after safetensors length and padded JSON
    static constexpr unsigned dim = 96;
    static constexpr unsigned bits = 5;
    static constexpr unsigned row_bytes = dim * bits / 8 + 2;
    // F16 head_bias[16,96], I64 head_offsets[16], head_vocab_sizes[16], layer_multipliers[3].
    static constexpr unsigned prefix_bytes = 16 * dim * 2 + (16 + 16 + 3) * 8;

    constexpr std::optional<weight::ByteRange> row(std::uint64_t index, std::uint64_t file_bytes) const {
        if (index >= rows || data_start > file_bytes || file_bytes - data_start < prefix_bytes ||
            rows > (file_bytes - data_start - prefix_bytes) / row_bytes) return {};
        return weight::ByteRange{data_start + prefix_bytes + index * row_bytes, row_bytes};
    }
};

inline constexpr std::array<Engram, 4> tables{{
    {1, 164994380, 880}, {11, 164999008, 888}, {21, 165004086, 888}, {31, 165008942, 888}
}};

constexpr const Engram* engram(unsigned layer) {
    for (const auto& table : tables)
        if (table.layer == layer) return &table;
    return nullptr;
}

} // namespace strix::hy4::exl3
