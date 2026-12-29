#pragma once

#include "strix/env_flags.hpp"
#include "strix/exec/shortcut_side_queue.hpp"
#include "strix/hip/wgp_stream_mask_policy.hpp"
#include "strix/model_data/nemochonk_flash_422b.hpp"
#include "strix/models/nemochonk/shortcut_arena.hpp"

#include <cstdint>

namespace strix::nemochonk::flash_shortcut {

namespace params = model_data::nemochonk_flash_422b::params;

// Flash indexes the uncompressed pattern. E is consumed by its preceding
// mixer, while dense '-' entries retain their own layer indices.
inline constexpr auto pattern = params::hybrid_layer_pattern;
static_assert(pattern.size() == params::n_layers);

constexpr bool is_moe(unsigned layer) noexcept {
    return layer < pattern.size() - 1 && pattern[layer + 1] == 'E' &&
           (pattern[layer] == 'M' || pattern[layer] == '*');
}

using SideArena = ShortcutArena<params::dim, params::moe::num_experts,
                                params::moe::num_experts_per_tok, params::moe::expert_hidden_dim,
                                params::moe::expert_latent_dim>;

struct Binding {
    bool enabled = envcfg::flash_shortcut_overlap();

    // Create the side stream with this logical mask before probing the pair.
    hip::WgpStreamMask mask(std::string_view arch, unsigned reported) const {
        if (!enabled) return {};
        return hip::plan_wgp_stream_mask(arch, reported, hip::StreamPhase::decode);
    }

    // Call after wide_read_rms_norm has produced T rows of d_shortcut_ on main.
    // The side queue reads those rows until the join. Keep its arena private
    // through HC, including when main projection staging is outside mixer.
    // False leaves this block to the incumbent main-stream implementation.
    template<class Stream, class Event, class Probe, class Ops>
    [[nodiscard]] bool try_layer(unsigned layer, unsigned slots, unsigned tokens,
                                 const exec::ShortcutSideQueue<Stream, Event>& queue,
                                 exec::ShortcutScratch main_x16, const Probe& probe,
                                 float* d_shortcut_, Ops& ops) const {
        if (!enabled || !is_moe(layer) ||
            tokens > SideArena::rows || queue.routed.bytes < sizeof(SideArena) ||
            reinterpret_cast<std::uintptr_t>(queue.routed.data) % alignof(SideArena) != 0 ||
            !queue.routed.isolated_from(main_x16) ||
            !queue.routed.isolated_from({d_shortcut_, tokens * params::dim * sizeof(float)}))
            return false;
        return queue.try_enqueue(slots, tokens, probe, d_shortcut_, ops);
    }
};

} // namespace strix::nemochonk::flash_shortcut
