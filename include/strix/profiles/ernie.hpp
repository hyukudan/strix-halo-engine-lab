#pragma once

#include "strix/engine_profile.hpp"

#include <charconv>
#include <optional>
#include <stdexcept>
#include "strix/ernie/inventory.hpp"
#include "strix/lowprec/a4_policy.hpp"
#include "strix/model_data/ernie_5_5_flash_preview.hpp"
#include "strix/moe/expert_gemm_override.hpp"
#include <string_view>
#include <cstdint>

namespace strix::ernie {

inline const profile::Name kDefaultProfile = profile::parse(model_data::ernie_5_5_flash_preview::presets::default_);
// The prefill tiles (decoded_tile, prompt_e4m3_f16, index_bf16) are FAST / TURBO cells of this table (value 1,
// `provisional`). The shared ladder rule runs a bit-changing cell only where a timing receipt of this engine covers
// the regime: Engine::ladder holds none, so every tier still resolves the checkpoint-order prefill and records one
// decline per cell; --allow-pending (STRIX_ERNIE_PROFILE_ALLOW_PENDING=1) runs them to collect that receipt. EXACT
// never selects them and refuses an explicit 1; each keeps its option and environment off switch (0). A route that
// needs the incumbent rows declines admitted provisional cells by name (pair::decline_provisional_prefill). Set
// `ready` (and drop `provisional`) with the gate v2 and timing receipts of the tree being merged.
inline constexpr profile::Lever kProfileRows[] = {
    {.name = "decoded_tile", .env = "STRIX_DECODED_TILE", .option = "--decoded-tile",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "Shared decoded linear, grouped MXFP4 and flash attention; ERNIE quality and timing gates pending",
     .provisional = {false, true, false, true},
     .identity = {{{"0", "ernie-checkpoint-order-v1"}, {"1", "ernie-decoded-tile-v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = "prompt_e4m3_f16", .env = "STRIX_ERNIE_PROMPT_E4M3_F16", .option = "--prompt-e4m3-f16",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "Explicit E4M3 projection tiles (rank-local, layer cut and TP; both ranks agree its program word); "
               "quality and timing pending",
     .provisional = {false, true, false, true},
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "e4m3-prompt-f16-v1"}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
    {.name = "index_bf16", .env = "STRIX_ERNIE_HIP_INDEX_BF16", .option = "--index-bf16",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "BF16 tensor scores of the MLA sparse index on prefill launches that take the flash attend "
               "(decoded_tile); quality and timing pending",
     .provisional = {false, true, false, true},
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "ernie-index-bf16-tensor-v1"}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
    {.name = "expert_grouping", .env = "STRIX_ERNIE_EXPERT_GROUPING", .option = "--expert-grouping",
     .value = {}, .builtin = "1", .kind = profile::Kind::bit_changing, .target = "", .off = "0",
     .source = "Controls the grouped MXFP4 candidate only when decoded_tile and its shape gate are active",
     .identity = {{{"1", "ernie-mxfp4-group-auto-v1"}, {"0", "ernie-mxfp4-row-sweep-v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
    {.name = "prefill_window", .env = "", .option = "--prefill-window", .value = {}, .builtin = "2048", .kind = profile::Kind::exact,
     .target = "", .off = "",
     .source = "Shared layer pipeline; the fixed width is the fallback when no window calibration selects a width",
     .identity = {{{"2048", "ernie-prefill-window-v1"}}}},
    {.name = "draft", .env = "", .option = "--draft", .value = {}, .builtin = model_data::ernie_5_5_flash_preview::drafter::policy::default_arm,
     .kind = profile::Kind::exact, .target = "", .off = "off", .source = "Shared lane speculation and target verification",
     .identity = {{{"auto", "ernie-draft-auto-v1"}, {"dspark", "ernie-draft-dspark-v1"},
                   {"lookup", "ernie-draft-lookup-v1"}, {"off", "ernie-draft-off-v1"}}}},
    {.name = "draft_depth", .env = "STRIX_ERNIE_DRAFT_DEPTH", .option = "--draft-depth",
     .value = {}, .builtin = "7", .kind = profile::Kind::exact, .target = "", .off = "0",
     .source = "Shared lane verify budget; 0 disables drafts",
     .identity = {{{"7", "ernie-draft-depth-v1"}, {"0", "ernie-draft-off-v1"}}}},
    {.name = "hca_group_sweep", .env = "", .option = "--hca-group-sweep",
     .value = {}, .builtin = "0", .kind = profile::Kind::exact, .target = "", .off = "0",
     .source = "Group disjoint HCA E4M3 row sweeps by bucket. Same-build HIP comparison pending",
     .identity = {{{"0", "ernie-hca-serial-v1"}, {"1", "ernie-hca-group-sweep-v1"}}}},
    {.name = "compact_head", .env = "", .option = "--compact-head",
     .value = {}, .builtin = "0", .kind = profile::Kind::exact, .target = "", .off = "0",
     .source = "Read requested scores and resident raw picks. Same-build HIP comparison pending",
     .identity = {{{"0", "ernie-head-full-v1"}, {"1", "ernie-compact-head-v1"}}}},
    {.name = "greedy_id_only", .env = "STRIX_ERNIE_GREEDY_ID_ONLY", .option = "--greedy-id-only",
     .value = {}, .builtin = "1", .kind = profile::Kind::exact, .target = "", .off = "0",
     .source = "Serve uses the native pair ID path for greedy requests (the follower picks the first maximum of the "
               "same score row); 0 restores the score wire. Device A/B pending",
     .identity = {{{"0", "ernie-pair-score-wire-v1"}, {"1", "ernie-pair-id-wire-v1"}}},
     .env_flag_match = EnvFlagMatch::exact},
};
inline constexpr profile::Engine kProfileEngine{"ernie", "STRIX_ERNIE_PROFILE_ALLOW_PENDING", kProfileRows,
                                                 false, "ernie-turbo-v1"};

// The layers whose routed prefill runs the shared rotated IU4 class (W4A4), as bit masks over the layer index.
// gate_up: gate and up at A4; down: the down projection at A4 too (the policy keeps either at A8 per layer). No image of
// the experts stays resident: each layer keeps its step table and encodes its codes into the owner's scratch per pass.
struct PrefillIu4 {
    std::uint64_t gate_up = 0, down = 0;
    [[nodiscard]] constexpr bool any() const noexcept { return gate_up != 0U; }
    [[nodiscard]] constexpr bool gate_up_on(unsigned layer) const noexcept { return layer < 64U && ((gate_up >> layer) & 1U) != 0U; }
    [[nodiscard]] constexpr bool down_on(unsigned layer) const noexcept { return layer < 64U && ((down >> layer) & 1U) != 0U; }
};
static_assert(kLayerCount <= 64U);

// STRIX_MOE_EXPERT_GEMM=w4a4 (the shared switch) selects every routed layer the model's A4 policy leaves at A4, on fast and
// turbo only; EXACT never selects it. STRIX_ERNIE_PREFILL_IU4_LAYER=<layer> restricts the set to that one layer (and, set
// alone, selects it); off / empty = no restriction.
[[nodiscard]] inline PrefillIu4 prefill_iu4_layers(profile::Name tier, moe_core::expert_gemm::Override gemm,
                                                    std::string_view only_layer) {
    constexpr auto policy = STRIX_A4_POLICY(model_data::ernie_5_5_flash_preview::moe);
    const bool restricted = !only_layer.empty() && only_layer != "off";
    if ((tier != profile::Name::fast && tier != profile::Name::turbo) ||
        (!restricted && gemm != moe_core::expert_gemm::Override::w4a4))
        return {};
    std::optional<unsigned> only;
    if (restricted) {
        unsigned layer = 0;
        const auto [end, err] = std::from_chars(only_layer.data(), only_layer.data() + only_layer.size(), layer);
        if (err != std::errc{} || end != only_layer.data() + only_layer.size() || !layer_has_moe(layer))
            throw std::invalid_argument("STRIX_ERNIE_PREFILL_IU4_LAYER must be off or a routed layer index");
        only = layer;
    }
    if (policy.gate_up.rotation != 128 || policy.gate_up.group != 32 || policy.down.rotation != 128 || policy.down.group != 32 ||
        policy.gate_up.smooth != lowprec::a4::Smooth::off || policy.down.smooth != lowprec::a4::Smooth::off)
        throw std::invalid_argument("ERNIE W4A4 prefill implements the rotation-128 / group-32 class without smoothing; the model's a4_policy differs");
    PrefillIu4 out;
    for (unsigned layer = 0; layer < kLayerCount; ++layer) {
        if (!layer_has_moe(layer) || (only && *only != layer) ||
            policy.act_class(layer, lowprec::a4::Projection::gate_up) != lowprec::a4::ActClass::a4)
            continue;
        out.gate_up |= std::uint64_t{1} << layer;
        if (policy.act_class(layer, lowprec::a4::Projection::down) == lowprec::a4::ActClass::a4) out.down |= std::uint64_t{1} << layer;
    }
    if (only && !out.gate_up_on(*only))
        throw std::invalid_argument("STRIX_ERNIE_PREFILL_IU4_LAYER names a layer the model's a4_policy keeps at A8");
    return out;
}

// Weight rule of the step search (the policy's, per projection).
[[nodiscard]] constexpr lowprec::a4::WeightRule prefill_iu4_weight_rule(lowprec::a4::Projection p) {
    constexpr auto policy = STRIX_A4_POLICY(model_data::ernie_5_5_flash_preview::moe);
    return policy.of(p).weight;
}

[[nodiscard]] constexpr bool permits_expert_sidecar(profile::Name tier) {
    namespace packs = model_data::ernie_5_5_flash_preview::weights::expert_pack;
    switch (tier) {
    case profile::Name::standard: return packs::exact == "sp2_explicit";
    case profile::Name::fast: return packs::fast == "sp2_explicit";
    case profile::Name::turbo: return packs::turbo == "sp2_explicit";
    default: return false;
    }
}

} // namespace strix::ernie
