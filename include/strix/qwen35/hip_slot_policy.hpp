#pragma once

#include "strix/core/profile_name.hpp"
#include "strix/exec/graph_runner.hpp"
#include "strix/qwen35/hip_engine.hpp"

namespace strix::qwen35 {

// FAST scratch is selected above the native row limit. Only a lone linear
// prompt may cross that limit, including when a draft is loaded.
inline bool slot_precision_allowed(const HipEngineOptions& opt, bool split) {
    return opt.wide_exact || (!split && !opt.packed_paged_kv && opt.prefill_rows == 512U &&
        opt.packed_rows == HipEngine::max_rows() && !opt.slot_group_rows &&
        opt.decode_kv == DecodeKv::exact && !opt.decode_attn_core);
}

inline void bind_fast_slot_window(HipEngineOptions& opt, profile::Name tier, unsigned width, bool pair) {
    auto candidate = opt;
    candidate.wide_exact = false;
    candidate.prefill_rows = width;
    if (tier != profile::Name::fast || !slot_precision_allowed(candidate, pair))
        throw std::invalid_argument("FAST slot prefill requires --profile fast, --wide 512, --linear-kv, "
                                    "--packed-rows 16, exact decode and no pair or grouped window");
    opt = candidate;
}

inline constexpr bool use_decode_programs(std::string_view arch, unsigned groups, bool draft, int override_value) {
    using namespace ::strix::exec;
    return resolve_graph_mode({"hip", arch.substr(0, arch.find(':')), groups ? groups : 1U,
        draft ? GraphDraftMode::speculative : GraphDraftMode::target_only, true,
        override_value < 0 ? GraphMode::automatic : override_value ? GraphMode::graph : GraphMode::eager}).enabled();
}

}  // namespace strix::qwen35
