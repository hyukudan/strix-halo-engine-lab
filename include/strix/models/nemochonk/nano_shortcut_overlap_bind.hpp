#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/shortcut_side_queue.hpp"
#include "strix/hip/wgp_stream_mask_policy.hpp"
#include "strix/model_data/nemochonk_nano_95b.hpp"

#include <array>
#include <cstdint>

namespace strix::nemochonk::shortcut {

namespace params = model_data::nemochonk_nano_95b::params;

enum class Block { dense, standalone, attention_moe, gdp_moe };

inline constexpr auto blocks = [] {
    std::array<Block, params::n_layers> result{};
    auto pattern = params::hybrid_layer_pattern;
    for (auto& block : result) {
        const char mixer = pattern.at(0);
        pattern.remove_prefix(1);
        if (pattern.starts_with('E')) {
            block = mixer == '*' ? Block::attention_moe : Block::gdp_moe;
            pattern.remove_prefix(1);
        } else if (pattern.starts_with('-')) {
            block = Block::dense;
            pattern.remove_prefix(1);
        } else {
            block = Block::standalone;
        }
    }
    if (!pattern.empty()) throw "extra Nano layers";
    return result;
}();

// One allocation for the maximum single-slot verify width. Side ops view
// routed.data as SideArena and use only its x16 for projection staging.
// Main waits for latent_up before HC, then records the next shortcut_ready
// after HC, so all 28 routed blocks can reuse these same buffers.
struct alignas(256) SideArena {
    static constexpr unsigned rows = 4;
    static constexpr unsigned picks = rows * params::moe::num_experts_per_tok;
    alignas(256) std::uint16_t x16[rows * params::dim];
    alignas(256) float logits[rows * params::moe::num_experts];
    alignas(256) float latent[rows * params::moe::expert_latent_dim];
    alignas(256) unsigned ids[picks];
    alignas(256) float weights[picks];
    alignas(256) float act[picks * params::moe::expert_hidden_dim];
    alignas(256) float slots[picks * params::moe::expert_latent_dim];
    alignas(256) float mixed[rows * params::moe::expert_latent_dim];
    alignas(256) float up[rows * params::dim];
};

struct Binding {
    bool enabled = envcfg::nano_shortcut_overlap();

    // Create the side stream with this logical mask before probing the pair.
    hip::WgpStreamMask mask(std::string_view arch, unsigned reported) const {
        if (!enabled) return {};
        return hip::plan_wgp_stream_mask(arch, reported, hip::StreamPhase::decode);
    }

    // Pass the full pf.hip_x16_tmp allocation even when outside mixer.
    // False leaves this block to the incumbent main-stream implementation.
    template<class Stream, class Event, class Probe, class Ops>
    [[nodiscard]] bool try_layer(unsigned layer, unsigned slots, unsigned tokens,
                                 const exec::ShortcutSideQueue<Stream, Event>& queue,
                                 exec::ShortcutScratch main_x16, const Probe& probe,
                                 const float* shortcut, Ops& ops) const {
        if (!enabled || layer >= blocks.size() ||
            (blocks[layer] != Block::attention_moe && blocks[layer] != Block::gdp_moe) ||
            tokens > SideArena::rows || queue.routed.bytes < sizeof(SideArena) ||
            reinterpret_cast<std::uintptr_t>(queue.routed.data) % alignof(SideArena) != 0 ||
            !queue.routed.isolated_from(main_x16))
            return false;
        return queue.try_enqueue(slots, tokens, probe, shortcut, ops);
    }
};

} // namespace strix::nemochonk::shortcut
