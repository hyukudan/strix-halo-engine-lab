#pragma once
#include "strix/moe/wave_rows.hpp"

// Capability of a Qwen-family checkpoint for the decode lever set, from its described contract and its tensor types.
// Backend-neutral: every predicate is the existing whole-model admission of that lever (the same function the decode
// startup runs before residency), so a lever is admitted here exactly when its startup admission would accept the file.
// EXACT levers are bitwise the lever-off arithmetic (each has a device test against its off path); the A8 routed set is
// a separate numerical identity (int8 activations) and is reported apart so that only an explicit FAST request uses it.

#include "strix/decode_numerical_profile.hpp"
#include "strix/gdn_output_admission.hpp"
#include "strix/hip_model_residency.hpp"
#include "strix/known_window_geometry.hpp"
#include "strix/lane_chain_hyper_output.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/model_manifest.hpp"
#include "strix/moe/expansion.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/moe_q4k_a8_runtime.hpp"
#include "strix/q8_weight_projection_manifest.hpp"
#include "strix/qsa_input_prefetch.hpp"
#include "strix/shared_expert_prefetch.hpp"
#include "strix/wave_router_contract.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::qwen_lever {

enum class Mode : std::uint8_t { off, exact, fast };

// STRIX_QWEN_LEVER_CAPABILITY overrides the tier default (tier_mode below): 0/off = no capability levers (the tester's
// off switch: only the qualified Flash Next content gets the automatic profile), exact = capability-admitted EXACT
// levers, fast = exact + the A8 routed set. Unset (or empty) = the tier decides. Any other value is refused; the CLI and
// the server read it once at startup (decode_cli::parse_options), never per resolve.
[[nodiscard]] inline std::optional<Mode> parse_switch(const char* value) {
    if (value == nullptr) return std::nullopt;
    const std::string_view v(value);
    if (v.empty()) return std::nullopt;
    if (v == "0" || v == "off") return Mode::off;
    if (v == "exact" || v == "1") return Mode::exact;
    if (v == "fast") return Mode::fast;
    throw std::invalid_argument("STRIX_QWEN_LEVER_CAPABILITY must be 0, exact or fast (got '" + std::string(v) + "')");
}
// STRIX_QWEN_LEVER_EXT (default all, read once at startup like the switch above): EXACT extensions of the set, each
// bitwise its incumbent path (device memcmp tests), applied only with the capability set (exact or fast):
//   hc-q8-inject   typed HC projections also take a Q8_0 injection tensor (Qwen4 packs; the generic path decodes
//                  the same Q8_0 block), which unlocks hc-typed, hc-q8-output and hc-lane-chain on those packs
//   hc-lane-proj   HC down/inject projections as one ascending lane chain per output (typed projections only)
//   moe-wave-rows  routed experts with one wave per output row (the 256 virtual leaves + tree of the block GEMV)
// Value: unset = all (the default), 0/off/empty = none (tester's off switch), all, or a comma list of the names.
// Anything else is a startup refusal.
struct Extensions {
    bool hc_q8_inject = false;
    bool hc_lane_projection = false;
    bool moe_wave_rows = false;
    [[nodiscard]] bool any() const noexcept { return hc_q8_inject || hc_lane_projection || moe_wave_rows; }
};
[[nodiscard]] inline Extensions parse_extensions(const char* value) {
    Extensions e;
    if (value == nullptr) return Extensions{true, true, true};
    const std::string_view v(value);
    if (v.empty() || v == "0" || v == "off") return e;
    if (v == "all") return Extensions{true, true, true};
    std::size_t begin = 0;
    while (begin <= v.size()) {
        const auto end = std::min(v.find(',', begin), v.size());
        const auto name = v.substr(begin, end - begin);
        if (name == "hc-q8-inject") e.hc_q8_inject = true;
        else if (name == "hc-lane-proj") e.hc_lane_projection = true;
        else if (name == "moe-wave-rows") e.moe_wave_rows = true;
        else throw std::invalid_argument("STRIX_QWEN_LEVER_EXT must be 0, all or a comma list of hc-q8-inject, "
            "hc-lane-proj, moe-wave-rows (got '" + std::string(v) + "')");
        begin = end + 1U;
    }
    return e;
}
[[nodiscard]] constexpr std::string_view mode_name(Mode m) noexcept {
    return m == Mode::exact ? "exact" : m == Mode::fast ? "fast" : "off";
}
// Default lever set of a quality tier (same rule for every model, AGENTS.md tiers): EXACT and quality take only the
// levers bitwise equal to their off path; FAST takes the A8 routed set only once the contract holds a gate v2 PASS
// (`fast_gate_v2`), else the EXACT set; TURBO takes the A8 routed set (lossy, TURBO's own warning and gate).
enum class Tier : std::uint8_t { exact, quality, fast, turbo };
// STRIX_QWEN_PROMPT_CAPABILITY: unset/empty/1 = on (default), 0 = off. Any other value is refused at startup. On only
// lets a contract whose rows families the capability admits take the tiled prompt route (capability_prompt_candidate);
// every admitted rows family is bitwise its serial kernel, so the default keeps EXACT.
[[nodiscard]] inline bool parse_prompt_switch(const char* value) {
    if (!value || !*value || std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument("STRIX_QWEN_PROMPT_CAPABILITY must be 0 or 1");
}
// STRIX_QWEN_PROMPT_GROUPED_MOE (1 = grouped exact union, 0 = serial row loop).
// Absent (unset/empty) = no override; the resolver then takes the default (on). An explicit 0 also suppresses WMMA.
[[nodiscard]] inline std::optional<bool> parse_grouped_moe_switch(const char* value) {
    if (!value || !*value) return std::nullopt;
    if (std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument("STRIX_QWEN_PROMPT_GROUPED_MOE must be 0 or 1");
}
// STRIX_QWEN_PROMPT_MOE_WMMA=1 (explicit override): the grouped prompt MoE runs on the
// K-quant FP16 WMMA envelope. FAST and TURBO tiers only; EXACT and quality keep the grouped exact chain.
[[nodiscard]] constexpr bool prompt_moe_wmma(bool requested, bool grouped_moe, Tier tier) noexcept {
    return requested && grouped_moe && (tier == Tier::fast || tier == Tier::turbo);
}
// Which expert files take the grouped prompt MoE. moe-wave-rows is a decode-step form (one wave per output row,
// bitwise the block GEMV): the known prefill window runs its prompt rows on the grouped chain and keeps wave rows for
// the decode step only (it drops wave_rows where the prefill plan binds the grouped workspace), so a K-quant / GSQ /
// Q8 expert file groups with or without the decode lever. H32 joins the grouped prompt only with the WMMA envelope,
// and its per-token fallback is the wave-rows step, so the H32 union also needs moe-wave-rows.
[[nodiscard]] constexpr bool prompt_grouped_moe_kind(bool h32, bool tier_admits_wmma, bool moe_wave_rows) noexcept {
    return h32 ? tier_admits_wmma && moe_wave_rows : true;
}
// An A8 decode set (FAST column / TURBO) vetoes the grouped prompt MoE unless the K-quant FP16 WMMA envelope owns the
// prompt step: the envelope reads the BF16 rows, routes and K-quant / Q5_1 weights only (no A8 operand), and a step it
// declines runs the serial A8 launcher per row (the row loop's bits). It needs the A8 union configuration (A8 gate/up
// with the grouped Q5_1 slot-parallel down), the envelope weight set and a tier that admits WMMA; H32 has no A8 set.
// The envelope arithmetic under the A8 column changes FAST/TURBO prompt bits: the union runs by default only on a
// contract that holds its gate v2 receipt (prompt_a8_envelope_gated); elsewhere it is an unqualified candidate and runs
// only under the shared pending admission (--allow-pending / STRIX_QWEN_PROFILE_ALLOW_PENDING=1); without either the
// A8 column keeps its per-row prompt route (the incumbent bits). `pending_admitted` is that admission or the receipt.
[[nodiscard]] constexpr bool prompt_grouped_moe_a8_envelope_eligible(bool a8_q51_down, bool tier_admits_wmma,
    bool kquant_envelope, bool h32) noexcept {
    return a8_q51_down && tier_admits_wmma && kquant_envelope && !h32;
}
[[nodiscard]] constexpr bool prompt_grouped_moe_a8_admitted(bool a8, bool a8_q51_down, bool tier_admits_wmma,
    bool kquant_envelope, bool h32, bool pending_admitted) noexcept {
    return !a8 || (pending_admitted && prompt_grouped_moe_a8_envelope_eligible(a8_q51_down, tier_admits_wmma,
        kquant_envelope, h32));
}
// The contract's gate v2 receipt of the A8 envelope union ([gates] fast_v2_a8_envelope, model data) admits the union by
// default in FAST and in TURBO (TURBO keeps every FAST lever). EXACT and quality never run the A8 set.
[[nodiscard]] constexpr bool prompt_a8_envelope_gated(Tier tier, bool fast_receipt) noexcept {
    return fast_receipt && (tier == Tier::fast || tier == Tier::turbo);
}
// STRIX_QWEN_PROMPT_MOE_WMMA: 1 = on, 0 = off, unset/empty = the regime auto-select below. Any other value is refused.
[[nodiscard]] inline std::optional<bool> parse_prompt_moe_wmma_switch(const char* value) {
    if (!value || !*value) return std::nullopt;
    if (std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument("STRIX_QWEN_PROMPT_MOE_WMMA must be 0 or 1");
}
// Regime auto-select for K-quant weights: FAST and TURBO prompts (CLI prompt length, or the serving context bound)
// of at least kPromptMoeWmmaAutoMinTokens. Receipt at the upper band: allin50-q4 (Qwen4 35B-A3B K-quant, gfx1151,
// p8192 FAST, all-on 14672 ms vs all-on minus the envelope 31935 ms). Longer prompts run the same per-pass kernels in
// more passes of kquant_prompt_pass_rows() rows. The bound is the shortest pass whose tiles are filled: at 256 experts /
// top-8 a 1,024-row pass averages 32 rows per expert on the 64-row tile (moe_prompt_pass::tile_rows; the 128-row tile
// starts at 3,072 rows), the same tile and kernels the A8 envelope union already runs at every length. Below 8,192 the
// evidence is a same-device p1031 TURBO pair of two packs of one model (envelope pack 496 ms, a pack held on the exact
// grouped chain by the former 8,192 bound 1373 ms), not a one-switch A/B; STRIX_QWEN_PROMPT_MOE_WMMA=0 restores the
// exact grouped chain. Shorter prompts (under half a tile per expert) have no receipt and keep the exact grouped chain.
inline constexpr std::uint64_t kPromptMoeWmmaAutoMinTokens = 1024U;
// kquant_experts: every routed expert layer is a K-quant triplet the envelope admits (gate == up in Q4_K|Q5_K, down
// Q4_K|Q5_K|Q6_K). Native H32 has a separate default in prompt_moe_wmma_requested.
[[nodiscard]] constexpr bool prompt_moe_wmma_auto(Tier tier, std::uint64_t max_prompt_tokens, bool kquant_experts) noexcept {
    return (tier == Tier::fast || tier == Tier::turbo) && kquant_experts && max_prompt_tokens >= kPromptMoeWmmaAutoMinTokens;
}
// The served form (--http-serve) auto-selects at load against the serving context bound (the owners are sized for it)
// and each request takes the envelope only when its own prompt would have auto-selected it on the CLI: a shorter
// request withdraws the auto-selected envelope and runs the exact grouped chain, so CLI and HTTP resolve one prompt
// alike. An explicit switch or an operand request is never withdrawn.
[[nodiscard]] constexpr bool prompt_moe_wmma_request_withdrawn(bool auto_selected, std::uint64_t request_prompt_tokens) noexcept {
    return auto_selected && request_prompt_tokens < kPromptMoeWmmaAutoMinTokens;
}
// Prompt length the auto-select judges. On the A8 envelope union (prompt_grouped_moe_a8_admitted) a declined step runs
// the per-token A8 row loop, which re-reads each row's top-k experts per token (2K Qwen4: ~1.3 TB of weight reads vs
// <= 20 GB for the envelope), so the envelope is selected at every length: the CLI and the serving bound both resolve
// it, and the served form never withdraws it (the caller leaves auto_selected off for that union).
[[nodiscard]] constexpr std::uint64_t prompt_moe_wmma_auto_tokens(std::uint64_t prompt_tokens, bool a8_union_envelope) noexcept {
    return a8_union_envelope && prompt_tokens < kPromptMoeWmmaAutoMinTokens ? kPromptMoeWmmaAutoMinTokens : prompt_tokens;
}
static_assert(!prompt_moe_wmma_request_withdrawn(false, 1U) && prompt_moe_wmma_request_withdrawn(true, 1023U) &&
                  !prompt_moe_wmma_request_withdrawn(true, 1024U) && !prompt_moe_wmma_request_withdrawn(true, 8192U),
              "an auto-selected served envelope holds exactly for requests the CLI rule selects");

// STRIX_PREFILL_QSA_EIGHT_HEADS: 1 = on, 0 = off, unset/empty = the tier default below. Any other value is refused.
[[nodiscard]] inline std::optional<bool> parse_prompt_qsa_eight_heads_switch(const char* value) {
    if (!value || !*value) return std::nullopt;
    if (std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument("STRIX_PREFILL_QSA_EIGHT_HEADS must be 0 or 1");
}
// Tier default of the FP16 eight-head prefill attention (no explicit switch): TURBO on; FAST on when the contract holds
// a FAST gate v2 PASS of its lever column (fast_gate_v2, ModelContract::fast_gate_v2); EXACT and quality off.
// Cause: the fused union attend groups G x (16 / TR) query heads per KV head (12 at the default tile), so a model with
// eight query heads per KV head (Qwen4 35B-A3B: 16 / 2) is declined by the fused route and runs the exact score /
// softmax / value groups; the eight-head form (TR 4, G 2) is the only fused attend that covers it. Receipt: allin54 mx
// (Qwen4 35B-A3B UD-Q4_K_XL, gfx1151, p8192 TURBO, cluster1) ref 9361.6 ms -> eight heads 5220.3 ms prefill, generated
// ids identical over the 8 decode steps, logits changed (lossy). FAST takes it with the contract's gate v2 receipt.
[[nodiscard]] constexpr bool prompt_qsa_eight_heads_auto(Tier tier, bool fast_gate_v2) noexcept {
    return tier == Tier::turbo || (tier == Tier::fast && fast_gate_v2);
}

// A request for an operand on a compatible pack can select its grouped
// envelope. The explicit envelope-off and prefill master switches win.
// Native H32 (a TURBO-only pack): TURBO selects the envelope at any prompt length, because the only other H32 prompt
// route is the per-token wave-rows step (receipt k-h32fix t1, same entry on its own build, C1 TURBO prefill:
// 891-961 ms per-token vs 271-435 ms envelope). FAST and the other tiers keep it an explicit request until gate v2.
[[nodiscard]] constexpr bool prompt_moe_wmma_h32_auto(Tier tier, bool native_h32) noexcept {
    return native_h32 && tier == Tier::turbo;
}
[[nodiscard]] constexpr bool prompt_moe_wmma_requested(std::optional<bool> requested, Tier tier,
    std::uint64_t prompt_tokens, bool kquant_experts, bool operand_requested, bool native_h32 = false) noexcept {
    return requested.value_or(prompt_moe_wmma_h32_auto(tier, native_h32) ||
        (kquant_experts && (operand_requested || prompt_moe_wmma_auto(tier, prompt_tokens, kquant_experts))));
}

[[nodiscard]] constexpr bool prompt_moe_bf16_code_requested(std::optional<bool> requested,
    Tier tier, bool child_requested) noexcept {
    return requested.value_or(tier == Tier::turbo && child_requested);
}

[[nodiscard]] constexpr bool prompt_q8_bf16_requested(std::optional<bool> requested,
    Tier tier, bool epoch_requested) noexcept {
    return requested.value_or(tier == Tier::turbo && epoch_requested);
}

struct PromptHcRequests {
    bool down_i8;
    bool inject_norm;
};

// fast_f16_selected: the FAST tier already runs the gated FP16 prompt program (prompt_f16 with its gate v2 receipt), so
// the HC family is on the FP16 route the fold reads.
[[nodiscard]] constexpr PromptHcRequests prompt_hc_requests(std::optional<bool> down_i8,
    std::optional<bool> inject_norm, Tier tier, bool next_inject_requested, bool fast_f16_selected = false) noexcept {
    // inject_norm keeps the incumbent HC arithmetic (one schedule): the TURBO default on its own, and the FAST default
    // where FAST already selected the FP16 HC route (never a reason to select that route: the fold rides it). The Q8 down
    // fold stays implied only by the next-injection request with neither member explicitly off.
    const bool imply_fold = tier == Tier::turbo && next_inject_requested &&
        down_i8 != false && inject_norm != false;
    return {down_i8.value_or(imply_fold),
            inject_norm.value_or(tier == Tier::turbo || (tier == Tier::fast && fast_f16_selected))};
}
static_assert(prompt_hc_requests({}, {}, Tier::fast, false, true).inject_norm &&
                  !prompt_hc_requests({}, {}, Tier::fast, false, false).inject_norm &&
                  !prompt_hc_requests({}, false, Tier::fast, false, true).inject_norm &&
                  !prompt_hc_requests({}, {}, Tier::fast, true, true).down_i8 &&
                  !prompt_hc_requests({}, {}, Tier::exact, false, true).inject_norm,
              "HC inject+norm: FAST default only on its selected FP16 HC route; no Q8 down fold outside TURBO");

[[nodiscard]] constexpr std::uint32_t prompt_moe_components(bool envelope, bool code, Tier tier) noexcept {
    if (!prompt_moe_wmma(envelope, true, tier)) return 0U;
    return kFastPrefillMoeKQuant | (code ? kFastPrefillMoeBf16Code : 0U);
}

// STRIX_QWEN_CAPABILITY_PROMPT_F16 (1 = on, 0 = off; unset/empty = the tier default). Any other value is refused.
[[nodiscard]] inline std::optional<bool> parse_prompt_f16_switch(const char* value) {
    if (!value || !*value) return std::nullopt;
    if (std::string_view(value) == "1") return true;
    if (std::string_view(value) == "0") return false;
    throw std::invalid_argument("STRIX_QWEN_CAPABILITY_PROMPT_F16 must be 0 or 1");
}
// The capability prompt route's FP16 WMMA prompt arithmetic (FP16 operand rounding vs the serial rows: a lossy
// numerical identity). TURBO takes it by default (record value); FAST by default when the contract holds a FAST
// gate v2 PASS of its lever column (fast_gate_v2), else only on the explicit 1; EXACT and quality never (their explicit
// 1 is declined in the receipt); an explicit 0 turns it off under every tier.
[[nodiscard]] constexpr bool prompt_f16(std::optional<bool> requested, Tier tier, bool fast_gate_v2) noexcept {
    if (tier == Tier::exact || tier == Tier::quality) return false;
    return requested.value_or(tier == Tier::turbo || (tier == Tier::fast && fast_gate_v2));
}

[[nodiscard]] constexpr Mode tier_mode(Tier tier, bool fast_gate_v2) noexcept {
    switch (tier) {
    case Tier::exact:
    case Tier::quality: return Mode::exact;
    case Tier::fast: return fast_gate_v2 ? Mode::fast : Mode::exact;
    case Tier::turbo: return Mode::fast;
    }
    return Mode::exact;
}
// FAST prompt column (contract receipt [gates] fast_v2_prompt, ModelContract::fast_gate_v2_prompt): the capability FP16
// prompt program, the FP16 eight-head prefill attention and split-K HC decode WITHOUT the A8 routed set. The FAST tier
// takes it by default on a file the whole gate v2 column does not admit (no A8 Q5_1 down, e.g. UD-Q4_K_XL), so the routed
// MoE keeps its exact prompt routes (grouped union / K-quant envelope) while the dense, HC and attention families take the
// gated FP16 forms. A file admitted whole takes the whole column; an explicit STRIX_QWEN_LEVER_CAPABILITY set wins.
[[nodiscard]] constexpr bool fast_prompt_column(Tier tier, bool explicit_set, bool column_admitted_whole,
                                                bool prompt_receipt) noexcept {
    return tier == Tier::fast && !explicit_set && !column_admitted_whole && prompt_receipt;
}
// Split-K HC decode (16 tile chains + an ordered tile sum instead of one ascending chain: a FAST identity). Default on in
// Mode::fast and in the FAST prompt column (its qualified receipts); STRIX_HC_SPLITK_DECODE=1 outside those is an
// unqualified candidate and runs only under the shared pending admission (--allow-pending /
// STRIX_QWEN_PROFILE_ALLOW_PENDING=1); =0 is the off switch everywhere; EXACT and quality never take it.
[[nodiscard]] constexpr bool hc_splitk(std::optional<bool> requested, Tier tier, Mode mode, bool prompt_column,
                                       bool pending_admitted) noexcept {
    if (tier == Tier::exact || tier == Tier::quality || requested == false) return false;
    return (requested == true && pending_admitted) || mode == Mode::fast || prompt_column;
}
static_assert(fast_prompt_column(Tier::fast, false, false, true) && !fast_prompt_column(Tier::fast, false, true, true) &&
                  !fast_prompt_column(Tier::fast, true, false, true) && !fast_prompt_column(Tier::exact, false, false, true) &&
                  !fast_prompt_column(Tier::turbo, false, false, true) && !fast_prompt_column(Tier::fast, false, false, false),
              "the FAST prompt column is a FAST-tier default only, on a file the whole column does not admit, with its receipt");
static_assert(!hc_splitk(true, Tier::exact, Mode::exact, false, true) && !hc_splitk(std::nullopt, Tier::quality, Mode::fast, true, true) &&
                  hc_splitk(std::nullopt, Tier::fast, Mode::exact, true, false) && !hc_splitk(std::nullopt, Tier::fast, Mode::exact, false, true) &&
                  hc_splitk(true, Tier::fast, Mode::exact, false, true) && !hc_splitk(true, Tier::fast, Mode::exact, false, false) &&
                  !hc_splitk(true, Tier::turbo, Mode::exact, false, false) && !hc_splitk(false, Tier::turbo, Mode::fast, true, true) &&
                  hc_splitk(std::nullopt, Tier::turbo, Mode::fast, false, false),
              "split-K HC: never EXACT/quality, =0 always off, default with Mode::fast or the prompt column, =1 elsewhere only pending-admitted");
// EXACT and quality stay exact by construction: an explicit A8 routed set (switch = fast, lossy) under those tiers is one
// startup refusal, never a silent override of the tier. off/exact are admitted under every tier.
inline void check_switch_tier(std::optional<Mode> explicit_mode, Tier tier) {
    if (explicit_mode == Mode::fast && (tier == Tier::exact || tier == Tier::quality))
        throw std::invalid_argument(std::string("STRIX_QWEN_LEVER_CAPABILITY=fast (A8 routed set, lossy) is refused under --profile ") +
            (tier == Tier::exact ? "exact" : "quality") + "; use the FAST or TURBO tier");
}

struct Capability {
    // EXACT hyper-connection chain (parallel -> staged -> fused -> typed -> prefetch rows -> Q8 output -> lane chain).
    bool hyper_parallel = false;       // parallel + staged + fused projections: runtime hc/rank/hidden
    bool hyper_typed = false;          // typed projection + typed row prefetch: Q8_0 down, F32 inject
    bool hyper_q8_output = false;      // Q8_0 up, rank % 32
    bool hyper_lane_chain = false;     // >= 1 lane-chain eligible mixer
    // EXACT router.
    bool router_parallel = false;
    bool router_wave = false;          // no expert groups / selection bias, E <= 512, K <= 32
    // EXACT Q8 projection views.
    bool lm_head_q8 = false;           // virtual Q8 head (single Q8_0 head)
    bool lm_head_wave8 = false;        // prefetch + wave8 head
    bool gdn_input_q8 = false;         // virtual + prefetch GDN input
    bool gdn_input_wave8 = false;
    bool gdn_output_q8 = false;
    bool gdn_output_wave8 = false;
    bool qsa_input_prefetch = false;
    bool qsa_output_wave8 = false;
    bool shared_expert_prefetch = false;
    // A8 routed identity (FAST unless the content is the qualified one): Q4_K gate/up A8, grouped exact Q5_1 down,
    // slot-parallel Q5_1 down, batched activation.
    bool a8_gate_up = false;
    bool a8_q51_down = false;
    // STRIX_QWEN_LEVER_EXT (Extensions, default all): EXACT, admitted unless the ext switch is 0.
    bool hyper_lane_projection = false;  // hc-lane-proj: typed, width % 256, rank <= 512
    bool moe_wave_rows = false;          // moe-wave-rows: routed kinds in the wave set
    std::string first_missing;         // first lever the file cannot take, with the admission's reason

    std::string a8_k_down_inventory;  // Diagnostic only, outside the admission digest.

    [[nodiscard]] bool exact_complete() const noexcept {
        return hyper_parallel && hyper_typed && hyper_q8_output && hyper_lane_chain && router_parallel && router_wave &&
            lm_head_q8 && lm_head_wave8 && gdn_input_q8 && gdn_input_wave8 && gdn_output_q8 && gdn_output_wave8 &&
            qsa_input_prefetch && qsa_output_wave8 && shared_expert_prefetch;
    }
    // Stable digest of the admitted set (both pair ranks must print the same one).
    [[nodiscard]] std::uint32_t digest() const noexcept {
        const bool bits[] = {hyper_parallel, hyper_typed, hyper_q8_output, hyper_lane_chain, router_parallel,
            router_wave, lm_head_q8, lm_head_wave8, gdn_input_q8, gdn_input_wave8, gdn_output_q8, gdn_output_wave8,
            qsa_input_prefetch, qsa_output_wave8, shared_expert_prefetch, a8_gate_up, a8_q51_down,
            hyper_lane_projection, moe_wave_rows};
        std::uint32_t d = 0;
        for (std::uint32_t i = 0; i < sizeof(bits) / sizeof(bits[0]); ++i) d |= (bits[i] ? 1U : 0U) << i;
        return d;
    }
    [[nodiscard]] std::string admitted_list() const {
        std::string s;
        const auto add = [&](bool on, const char* name) { if (on) { if (!s.empty()) s += ','; s += name; } };
        add(hyper_parallel, "hc-parallel"); add(hyper_typed, "hc-typed"); add(hyper_q8_output, "hc-q8-output");
        add(hyper_lane_chain, "hc-lane-chain"); add(router_parallel, "router-parallel"); add(router_wave, "router-wave");
        add(lm_head_q8, "head-q8"); add(lm_head_wave8, "head-wave8"); add(gdn_input_q8, "gdn-in-q8");
        add(gdn_input_wave8, "gdn-in-wave8"); add(gdn_output_q8, "gdn-out-q8"); add(gdn_output_wave8, "gdn-out-wave8");
        add(qsa_input_prefetch, "qsa-in-prefetch"); add(qsa_output_wave8, "qsa-out-wave8");
        add(shared_expert_prefetch, "shared-prefetch"); add(a8_gate_up, "a8-gate-up"); add(a8_q51_down, "a8-q51-down");
        add(hyper_lane_projection, "hc-lane-proj"); add(moe_wave_rows, "moe-wave-rows");
        return s.empty() ? std::string("none") : s;
    }
};

using moe_core::moe_wave_rows_kinds;
using moe_core::moe_wave_rows_triplet;

namespace detail {
template <typename F>
bool admits(F&& admission, std::string& first_missing, const char* lever) {
    try {
        admission();
        return true;
    } catch (const std::exception& e) {
        if (first_missing.empty()) first_missing = std::string(lever) + ": " + e.what();
        return false;
    }
}
inline bool hc_tensor(std::string_view name, std::string_view kind) {
    // blk.N.hc_{attn,ffn}_<kind>.weight and output_hc_<kind>.weight (the final mixer has no injection).
    const std::string attn = "hc_attn_" + std::string(kind) + ".", ffn = "hc_ffn_" + std::string(kind) + ".";
    return name.find(attn) != std::string_view::npos || name.find(ffn) != std::string_view::npos ||
        name.starts_with("output_hc_" + std::string(kind) + ".");
}
} // namespace detail

// Trunk tensors only: the MTP layer (layer >= hidden_layers) has its own sidecar admission.
[[nodiscard]] inline Capability capability(const ModelContract& model, const ModelManifest& manifest,
    const gguf::FileInfo& info, bool has_a8_runtime, Extensions ext = {}, moe::Expansion expansion = {}) {
    Capability c;
    auto& miss = c.first_missing;
    if (const auto error = model.validate(); !error.empty()) {
        miss = "contract: " + error;
        return c;
    }
    if (!manifest.layout_identity || model_manifest_layout_identity(manifest) != manifest.layout_identity) {
        miss = "manifest: layout identity";
        return c;
    }
    const auto trunk = [&](const ManifestTensor& t) { return !t.layer || *t.layer < model.hidden_layers; };
    // Hyper-connection chain: the launcher's bounds (hc <= 8, rank <= 512) and per-tensor formats.
    c.hyper_parallel = detail::admits([&] {
        if (model.hc_count < 2 || model.hc_count > 8 || model.hc_lowrank == 0 || model.hc_lowrank > 512 ||
            model.hidden_size % 32U)
            throw std::invalid_argument("hc count 2..8, rank 1..512, hidden % 32");
    }, miss, "hc-parallel");
    c.hyper_typed = c.hyper_parallel && detail::admits([&] {
        std::uint32_t downs = 0;
        for (const auto& t : manifest.tensors) {
            if (!trunk(t)) continue;
            if (detail::hc_tensor(t.name, "down")) {
                ++downs;
                if (t.ggml_type != 8U) throw std::invalid_argument("hc down " + t.name + " is not Q8_0");
            }
            if (detail::hc_tensor(t.name, "inject") && t.ggml_type != 0U && !(ext.hc_q8_inject && t.ggml_type == 8U))
                throw std::invalid_argument("hc inject " + t.name + (ext.hc_q8_inject ? " is not F32 or Q8_0" : " is not F32"));
        }
        if (downs == 0) throw std::invalid_argument("no hc down tensor");
    }, miss, "hc-typed");
    c.hyper_q8_output = c.hyper_typed && detail::admits([&] {
        if (model.hc_lowrank % 32U) throw std::invalid_argument("hc rank % 32");
        for (const auto& t : manifest.tensors)
            if (trunk(t) && detail::hc_tensor(t.name, "up") && t.ggml_type != 8U)
                throw std::invalid_argument("hc up " + t.name + " is not Q8_0");
    }, miss, "hc-q8-output");
    c.hyper_lane_chain = c.hyper_q8_output && detail::admits([&] {
        HipModelResidencyPolicy policy;  // registered file mapping: the only residency the automatic profile admits
        (void)lane_chain_hyper_output_steps(model, manifest, policy);
    }, miss, "hc-lane-chain");
    c.hyper_lane_projection = ext.hc_lane_projection && c.hyper_typed && detail::admits([&] {
        if ((model.hidden_size * model.hc_count) % 256U) throw std::invalid_argument("hc width % 256");
    }, miss, "hc-lane-proj");
    c.moe_wave_rows = ext.moe_wave_rows && detail::admits([&] {
        // Per layer, as the launcher decides (wave_rows_kinds / H32 paired on each layer's own tensors): a layer whose
        // kinds are in the wave set (or all three the rotated H32 basis) runs the wave chain, the other layers keep the
        // incumbent launches. The lever is admitted when at least one trunk layer qualifies.
        struct Kinds { std::uint32_t gate = ~0U, up = ~0U, down = ~0U; };
        std::vector<Kinds> layers(model.hidden_layers);
        for (const auto& t : manifest.tensors) {
            if (!t.layer || *t.layer >= model.hidden_layers) continue;
            auto& k = layers[*t.layer];
            if (t.name.ends_with(".ffn_gate_exps.weight")) k.gate = t.ggml_type;
            else if (t.name.ends_with(".ffn_up_exps.weight")) k.up = t.ggml_type;
            else if (t.name.ends_with(".ffn_down_exps.weight")) k.down = t.ggml_type;
        }
        std::uint32_t separate = 0, admitted = 0;
        for (const auto& k : layers) {
            if (k.gate == ~0U) continue;
            ++separate;
            if (k.up == ~0U || k.down == ~0U) continue;
            if (moe_wave_rows_triplet(k.gate, k.up, k.down)) ++admitted;
        }
        if (separate == 0U) throw std::invalid_argument("no separate routed gate/up tensors");
        if (admitted == 0U) throw std::invalid_argument("routed kinds outside the wave set");
    }, miss, "moe-wave-rows");
    // Router: parallel bounds (E <= 512, K <= 16), then the wave contract.
    const auto top_k = moe::execution_top_k(expansion, model.num_experts_per_token, model.num_experts);
    c.router_parallel = detail::admits([&] {
        if (model.num_experts == 0 || model.num_experts > 512 || top_k == 0 ||
            top_k > moe::kMaxExpandedTopK || top_k > model.num_experts)
            throw std::invalid_argument("parallel router E 1..512, K 1..16");
    }, miss, "router-parallel");
    c.router_wave = c.router_parallel && detail::admits([&] {
        validate_wave_router_model_inputs(info);
        validate_wave_router_manifest(manifest);
        validate_wave_router_selection_contract(model.num_experts, top_k, true, false);
    }, miss, "router-wave");
    // Q8 projection views: the startup admissions of hip_decode_token_main (single Q8_0 head; >= 1 Q8_0 GDN input).
    c.lm_head_q8 = detail::admits([&] {
        std::uint32_t heads = 0;
        for (const auto& t : manifest.tensors) {
            if (t.role != TensorRole::output_head) continue;
            ++heads;
            if (t.ggml_type != 8U || model.hidden_size % 32U) throw std::invalid_argument("output head is not aligned Q8_0");
        }
        if (heads != 1U) throw std::invalid_argument("not exactly one output head");
    }, miss, "head-q8");
    c.lm_head_wave8 = c.lm_head_q8 && detail::admits([&] {
        (void)q8_weight_projection_organization::build_manifest_plan(model, manifest, true, false, false, false);
    }, miss, "head-wave8");
    c.gdn_input_q8 = detail::admits([&] {
        if (model.full_attention_interval == 0U || model.hidden_size % 32U)
            throw std::invalid_argument("GDN interval / hidden alignment");
        for (const auto& t : manifest.tensors)
            if (t.role == TensorRole::attention_projection && t.layer && trunk(t) &&
                ((*t.layer + 1U) % model.full_attention_interval) != 0U && t.ggml_type == 8U &&
                (t.name.ends_with(".attn_qkv.weight") || t.name.ends_with(".attn_gate.weight")))
                return;
        throw std::invalid_argument("no Q8_0 GDN input projection");
    }, miss, "gdn-in-q8");
    c.gdn_input_wave8 = c.gdn_input_q8 && detail::admits([&] {
        (void)q8_weight_projection_organization::build_manifest_plan(model, manifest, false, true, false, false);
    }, miss, "gdn-in-wave8");
    c.gdn_output_q8 = detail::admits([&] { validate_virtual_q8_gdn_output_manifest(model, manifest); },
        miss, "gdn-out-q8");
    c.gdn_output_wave8 = c.gdn_output_q8 && detail::admits([&] {
        (void)q8_weight_projection_organization::build_manifest_plan(model, manifest, false, false, true, false);
    }, miss, "gdn-out-wave8");
    c.qsa_input_prefetch = detail::admits([&] { (void)qsa_input_prefetch::build_plan(model, manifest); },
        miss, "qsa-in-prefetch");
    c.qsa_output_wave8 = detail::admits([&] {
        (void)q8_weight_projection_organization::build_manifest_plan(model, manifest, false, false, false, true);
    }, miss, "qsa-out-wave8");
    c.shared_expert_prefetch = detail::admits([&] { (void)shared_expert_prefetch::build_plan(model, manifest); },
        miss, "shared-prefetch");
    // A8 routed identity: the runtime's own classification (paired Q4_K/Q5_K gate/up, >= 1 Q4_K layer, H/I/E/K
    // envelope), then the grouped Q5_1 down needs >= 1 Q4_K layer with Q5_1 down and the slot-parallel admission.
    if (expansion.active()) {
        if (miss.empty()) miss = "a8-gate-up: expanded MoE requires reference expert arithmetic";
    } else if (has_a8_runtime) {
        std::string a8_miss;
        moe_q4k_a8::RuntimeLayerClassification layers;
        c.a8_gate_up = detail::admits([&] { layers = moe_q4k_a8::classify_runtime_manifest(model, manifest); },
            a8_miss, "a8-gate-up");
        if (!layers.q4k_with_q5k_down_layers.empty() || !layers.q4k_with_q6k_down_layers.empty() ||
            !layers.q5k_with_q6k_down_layers.empty()) {
            c.a8_k_down_inventory = " layers 12/12/13=" + std::to_string(layers.q4k_with_q5k_down_layers.size()) +
                " 12/12/14=" + std::to_string(layers.q4k_with_q6k_down_layers.size()) +
                " 13/13/14=" + std::to_string(layers.q5k_with_q6k_down_layers.size());
        }
        // Q6_K down is inventory-only. Preserve the pre-classification capability refusal.
        if (!layers.q4k_with_q6k_down_layers.empty() || !layers.q5k_with_q6k_down_layers.empty()) {
            c.a8_gate_up = false;
            a8_miss = "a8-gate-up: Q6_K down has no grouped A8 route";
        }
        c.a8_q51_down = c.a8_gate_up && detail::admits([&] {
            if (layers.q4k_with_q51_down_layers.empty()) throw std::invalid_argument("no Q4_K layer with Q5_1 down");
            moe_q4k_a8::validate_slot_parallel_manifest(model, layers, true);
        }, a8_miss, "a8-q51-down");
        if (miss.empty()) miss = a8_miss;
    } else if (miss.empty()) {
        miss = "a8-gate-up: build lacks the Q4K A8 runtime";
    }
    return c;
}

[[nodiscard]] inline std::string receipt(Mode mode, const Capability& c) {
    char digest[16];
    static constexpr char hex[] = "0123456789abcdef";
    const auto d = c.digest();
    for (int i = 0; i < 8; ++i) digest[i] = hex[(d >> (28 - 4 * i)) & 0xFU];
    digest[8] = '\0';
    return "qwen lever capability: " + std::string(mode_name(mode)) + " digest " + digest + " admitted " +
        c.admitted_list() + c.a8_k_down_inventory + " missing " + (c.first_missing.empty() ? std::string("none") : c.first_missing);
}


// Tiled prompt route capability (STRIX_QWEN_PROMPT_CAPABILITY): which known-window rows families the file admits at its
// contract geometry. Each rule is the window planner's own operand rule (compiled_speculative_verify.cpp, the same
// KnownWindowGeometry), so a family admitted here is planned as rows; any step not admitted runs the serial kernel per
// row (bitwise by construction). EXACT: every rows family is bitwise its serial kernel (device-tested per family); the
// A8 routed-expert union is NOT part of this capability until a pack holds a gate v2 PASS for that set; without A8 the
// route takes the EXACT union (moe=grouped-exact, STRIX_QWEN_PROMPT_GROUPED_MOE), else MoE = serial kernel per row. The tiled route needs gdn_rows (the GDN wave8 projection pair the window requires).
struct PromptCapability {
    bool gdn_rows = false;     // Q8_0 qkv/gate/out, F32 or Q8_0 beta/alpha, decode wave8 GDN pair
    bool qsa_rows = false;     // Q8_0 q/k/v/out, Q8_0 or BF16 indexer
    bool shared_rows = false;  // Q8_0 shared gate/up/down + F32 scalar gate
    bool hyper_rows = false;   // typed Q8 hyper-connection projections with Q8 output
    bool head_rows = false;    // single Q8_0 head, decode virtual Q8 head
    std::string first_missing;
    [[nodiscard]] bool admitted() const noexcept { return gdn_rows; }
    [[nodiscard]] std::uint32_t digest() const noexcept {
        return (gdn_rows ? 1U : 0U) | (qsa_rows ? 2U : 0U) | (shared_rows ? 4U : 0U) | (hyper_rows ? 8U : 0U) |
            (head_rows ? 16U : 0U);
    }
};

namespace detail {
struct ManifestIndex {
    std::unordered_map<std::string_view, const ManifestTensor*> by_name;
    explicit ManifestIndex(const ModelManifest& m) { for (const auto& t : m.tensors) by_name.emplace(t.name, &t); }
    [[nodiscard]] const ManifestTensor* find(const std::string& name) const {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : it->second;
    }
};
inline bool shaped(const ManifestTensor* t, std::uint64_t width, std::uint64_t rows) {
    return t && t->dimensions == std::vector<std::uint64_t>{width, rows};
}
inline bool q8_weight_grid(const ManifestTensor* t, std::uint64_t width, std::uint64_t rows) {
    return shaped(t, width, rows) && t->ggml_type == 8U && width % 32U == 0U &&
        t->byte_size == KnownWindowGeometry::q8_bytes(width, rows);
}
inline void require(bool ok, const std::string& what) { if (!ok) throw std::invalid_argument(what); }
} // namespace detail

// Expansion is defined for the trained single softmax plane only. Refuse
// checkpoint overrides that would require another selector or mixture.
inline void validate_expansion_inputs(const ModelContract& model, const gguf::FileInfo& info,
                                      const ModelManifest& manifest) {
    validate_wave_router_model_inputs(info);
    validate_wave_router_manifest(manifest);
    for (const auto& entry : info.metadata) {
        const auto& key = entry.key;
        if ((key.ends_with(".expert_weights_norm") && entry.boolean_value != true) ||
            (key.ends_with(".expert_weights_scale") && entry.floating_value != 1.0) ||
            (key.ends_with(".expert_gating_func") && entry.string_value != "softmax") ||
            (key.ends_with(".expert_used_count") && entry.unsigned_value != model.num_experts_per_token) ||
            (key.ends_with(".expert_count") && entry.unsigned_value != model.num_experts))
            throw std::invalid_argument("--moe-topk requires the trained normalized softmax router at " + key);
    }
    for (const auto& t : manifest.tensors) {
        if (t.layer && *t.layer >= model.hidden_layers) continue;
        if ((t.role == TensorRole::moe_router && !t.name.ends_with(".ffn_gate_inp.weight")) ||
            (t.role == TensorRole::moe_expert && !t.name.ends_with(".ffn_gate_exps.weight") &&
             !t.name.ends_with(".ffn_up_exps.weight") && !t.name.ends_with(".ffn_down_exps.weight")))
            throw std::invalid_argument("--moe-topk unsupported additional routing or expert tensor at " + t.name);
    }
}

// The prompt envelope and expanded target rows inspect the same checkpoint
// tensors. The prompt's packed WMMA format and width limits are specific to it.
[[nodiscard]] inline bool routed_expert_triplets(const ModelContract& model, const ModelManifest& manifest,
                                                moe::Expansion expansion, std::string* missing = nullptr) {
    const auto top_k = moe::execution_top_k(expansion, model.num_experts_per_token, model.num_experts);
    if (!expansion.active() && (model.hidden_size > moe_q4k_a8::max_hidden ||
        model.moe_intermediate_size > moe_q4k_a8::c1_max_rows || model.num_experts > moe_q4k_a8::max_experts ||
        top_k > moe_q4k_a8::c1_max_top_k || !moe_q4k_a8::kquant_f16_geometry_supported({
            static_cast<unsigned>(model.hidden_size), static_cast<unsigned>(model.moe_intermediate_size),
            static_cast<unsigned>(model.num_experts), static_cast<unsigned>(top_k)}))) return false;
    const detail::ManifestIndex index(manifest);
    const std::vector<std::uint64_t> gate_shape{model.hidden_size, model.moe_intermediate_size, model.num_experts};
    const std::vector<std::uint64_t> down_shape{model.moe_intermediate_size, model.hidden_size, model.num_experts};
    for (std::uint64_t layer = 0; layer < model.hidden_layers; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
        if (expansion.active()) {
            const auto* router = index.find(prefix + "gate_inp.weight");
            if (!detail::shaped(router, model.hidden_size, model.num_experts) || router->role != TensorRole::moe_router ||
                (router->ggml_type != 0U && router->ggml_type != 1U && router->ggml_type != 8U && router->ggml_type != 30U)) {
                if (missing) *missing = prefix + "gate_inp.weight";
                return false;
            }
        }
        const auto* gate = index.find(prefix + "gate_exps.weight");
        const auto* up = index.find(prefix + "up_exps.weight");
        const auto* down = index.find(prefix + "down_exps.weight");
        const auto admitted = [&] {
            if (!gate || !up || !down || gate->dimensions != gate_shape || up->dimensions != gate_shape ||
                down->dimensions != down_shape) return false;
            if (!expansion.active())
                return moe_q4k_a8::kquant_f16_weights_supported(gate->ggml_type, up->ggml_type, down->ggml_type);
            // The serial reference and wave-row implementation both handle
            // Q8_0 or K-quant gate/up and Q5_1, Q8_0 or K-quant down.
            return gate->role == TensorRole::moe_expert && up->role == TensorRole::moe_expert &&
                down->role == TensorRole::moe_expert &&
                moe_core::moe_expanded_triplet(gate->ggml_type, up->ggml_type, down->ggml_type);
        };
        if (!admitted()) {
            if (missing) *missing = prefix + "experts";
            return false;
        }
    }
    return model.hidden_layers != 0U;
}

[[nodiscard]] inline bool kquant_prompt_triplets(const ModelContract& model, const ModelManifest& manifest) {
    return routed_expert_triplets(model, manifest, {});
}

[[nodiscard]] inline PromptCapability prompt_capability(const ModelContract& model, const ModelManifest& manifest,
    const Capability& decode) {
    PromptCapability p;
    const auto g = KnownWindowGeometry::of(model);
    const detail::ManifestIndex index(manifest);
    const auto blk = [](std::uint64_t layer, const char* suffix) {
        return "blk." + std::to_string(layer) + "." + suffix;
    };
    const bool envelope = model.validate().empty() && g.hidden % 256U == 0U && g.gdn_key_dim == 128U &&
        g.gdn_value_dim == 128U && g.gdn_key_heads && g.gdn_value_heads % g.gdn_key_heads == 0U && g.head_dim == 256U &&
        model.full_attention_interval >= 2U && g.hc >= 2U && g.hc <= 8U;
    const auto gdn_layer = [&](std::uint64_t l) { return (l + 1U) % model.full_attention_interval != 0U; };
    p.gdn_rows = detail::admits([&] {
        detail::require(envelope, "contract outside the row-kernel envelope");
        detail::require(decode.gdn_input_q8 && decode.gdn_input_wave8 && decode.gdn_output_q8 && decode.gdn_output_wave8,
            "decode wave8 GDN input/output pair not admitted");
        for (std::uint64_t l = 0; l < model.hidden_layers; ++l) {
            if (!gdn_layer(l)) continue;
            const auto at = "layer " + std::to_string(l);
            detail::require(detail::q8_weight_grid(index.find(blk(l, "attn_qkv.weight")), g.hidden, g.gdn_qkv_rows()) &&
                detail::q8_weight_grid(index.find(blk(l, "attn_gate.weight")), g.hidden, g.gdn_value_width()) &&
                detail::q8_weight_grid(index.find(blk(l, "ssm_out.weight")), g.gdn_value_width(), g.hidden),
                at + ": Q8_0 qkv/gate/out at the contract shape");
            for (const char* gate : {"ssm_beta.weight", "ssm_alpha.weight"}) {
                const auto* t = index.find(blk(l, gate));
                detail::require(detail::q8_weight_grid(t, g.hidden, g.gdn_value_heads) ||
                    (detail::shaped(t, g.hidden, g.gdn_value_heads) && t->ggml_type == 0U &&
                        t->byte_size == g.gdn_f32_gate_bytes()), at + ": beta/alpha Q8_0 or F32 at the contract shape");
            }
        }
    }, p.first_missing, "gdn-rows");
    p.qsa_rows = detail::admits([&] {
        detail::require(envelope, "contract outside the row-kernel envelope");
        for (std::uint64_t l = 0; l < model.hidden_layers; ++l) {
            if (gdn_layer(l)) continue;
            const auto at = "layer " + std::to_string(l);
            detail::require(detail::q8_weight_grid(index.find(blk(l, "attn_q.weight")), g.hidden, g.qsa_q_rows()) &&
                detail::q8_weight_grid(index.find(blk(l, "attn_k.weight")), g.hidden, g.qsa_kv_rows()) &&
                detail::q8_weight_grid(index.find(blk(l, "attn_v.weight")), g.hidden, g.qsa_kv_rows()) &&
                detail::q8_weight_grid(index.find(blk(l, "attn_output.weight")), g.qsa_out_width(), g.hidden),
                at + ": Q8_0 attention q/k/v/out at the contract shape");
            const auto* q = index.find(blk(l, "indexer.q_proj.weight"));
            const auto* k = index.find(blk(l, "indexer.k_proj.weight"));
            const bool q8 = detail::q8_weight_grid(q, g.hidden, g.index_q_rows()) && detail::q8_weight_grid(k, g.hidden, g.index_k_rows());
            const bool bf16 = detail::shaped(q, g.hidden, g.index_q_rows()) && q->ggml_type == 30U &&
                detail::shaped(k, g.hidden, g.index_k_rows()) && k->ggml_type == 30U;
            detail::require(q8 || bf16, at + ": indexer Q8_0 or BF16 at the contract shape");
        }
    }, p.first_missing, "qsa-rows");
    p.shared_rows = detail::admits([&] {
        detail::require(envelope, "contract outside the row-kernel envelope");
        for (std::uint64_t l = 0; l < model.hidden_layers; ++l) {
            const auto at = "layer " + std::to_string(l);
            const auto* scalar = index.find(blk(l, "ffn_gate_inp_shexp.weight"));
            detail::require(detail::q8_weight_grid(index.find(blk(l, "ffn_gate_shexp.weight")), g.hidden, g.shared_intermediate) &&
                detail::q8_weight_grid(index.find(blk(l, "ffn_up_shexp.weight")), g.hidden, g.shared_intermediate) &&
                detail::q8_weight_grid(index.find(blk(l, "ffn_down_shexp.weight")), g.shared_intermediate, g.hidden) &&
                scalar && scalar->dimensions == std::vector<std::uint64_t>{g.hidden} && scalar->ggml_type == 0U &&
                scalar->byte_size == 4U * g.hidden, at + ": Q8_0 shared expert and F32 scalar gate at the contract shape");
        }
    }, p.first_missing, "shared-rows");
    p.hyper_rows = detail::admits([&] {
        detail::require(envelope, "contract outside the row-kernel envelope");
        detail::require(decode.hyper_parallel && decode.hyper_typed && decode.hyper_q8_output,
            "decode typed Q8 hyper-connection chain not admitted");
    }, p.first_missing, "hyper-rows");
    p.head_rows = detail::admits([&] {
        detail::require(decode.lm_head_q8, "decode virtual Q8 head not admitted");
        detail::require(detail::q8_weight_grid(index.find("output.weight"), g.hidden, model.vocab_size),
            "Q8_0 head at the contract shape");
    }, p.first_missing, "head-rows");
    return p;
}

[[nodiscard]] inline std::string prompt_receipt(bool on, const PromptCapability& p, bool grouped_moe = false) {
    const auto yn = [](bool b) { return b ? "1" : "0"; };
    return "qwen prompt capability: " + std::string(on ? "on" : "off") + " digest " + std::to_string(p.digest()) +
        " gdn_rows=" + yn(p.gdn_rows) + " qsa_rows=" + yn(p.qsa_rows) + " shared_rows=" + yn(p.shared_rows) +
        " hyper_rows=" + yn(p.hyper_rows) + " head_rows=" + yn(p.head_rows) + " moe=" + (grouped_moe ? "grouped-exact" : "serial-row-loop") + " missing " +
        (p.first_missing.empty() ? std::string("none") : p.first_missing);
}

// The wide HC geometry forms of the HIP hyper-mix launcher (src/hip_hc_geometries.hpp, bound from the same model
// descriptions; strix-qwen-prompt-capability-tests checks the two lists agree): the fast path (split-K + lane-chain wide
// rows and their FP16 WMMA prompt forms) or a prompt-only WMMA geometry (the WMMA projection and outputs alone).
enum class HcPromptForm : std::uint8_t { none, fast_path, prompt_wmma };
[[nodiscard]] constexpr HcPromptForm hc_prompt_form(std::uint64_t hidden, std::uint64_t streams, std::uint64_t rank) noexcept {
    namespace fn = model_data::qwen3_8_flash_next;
    namespace q4 = model_data::qwen4_35b_a3b;
    const auto is = [&](std::int64_t h, std::int64_t c, std::int64_t r) {
        return hidden == static_cast<std::uint64_t>(h) && streams == static_cast<std::uint64_t>(c) &&
            rank == static_cast<std::uint64_t>(r);
    };
    if (is(fn::dims::hidden, fn::hc::count, fn::hc::lowrank)) return HcPromptForm::fast_path;
    if (is(q4::dims::hidden, q4::hc::count, q4::hc::lowrank)) return HcPromptForm::prompt_wmma;
    return HcPromptForm::none;
}

// Per-family admission of the FP16 WMMA prompt arithmetic (prompt_f16 selected) at the contract geometry. A dense
// launcher family (GDN, QSA, shared expert) is engaged only when its rows family is on the prompt route, every one of
// its dense widths is one launch_dense_f16 takes (q8_rows::dense_a8_width: a positive multiple of 64, at most 8192) and
// each of its sites reaches that form on this route (no dense A8): the QSA output needs the decode wave8 Q8_0 output
// organization (otherwise its rows run the 8-row exact slices). An engaged family runs launch_dense_f16 (or the
// same-bits STRIX_QPF2K_DENSE tiled form) on every whole 32-row group of the prompt at any row count, whatever the dense
// A8 row width or STRIX_QPF2K_DENSE; the 8..24-row remainder keeps the exact rows, as in the fast prefill profile. The
// HC family is admitted for the geometries the launcher compiles WMMA forms for (hc_prompt_form), which then gates it
// at run time (fast path: split-K + lane-chain wide rows; prompt-only: hc_prompt_wmma_rows) and otherwise runs its
// generic path.
struct PromptF16 {
    std::uint32_t families = 0;  // kFastPrefillCap* bits
    std::string receipt;         // one "family=engaged|declined:reason" entry per dense site, then HC
};
[[nodiscard]] constexpr bool prompt_f16_width(std::uint64_t width) noexcept {
    return width != 0U && width % 64U == 0U && width <= 8192U;
}
[[nodiscard]] inline PromptF16 prompt_f16_families(const ModelContract& model, const PromptCapability& p,
    const Capability& decode) {
    PromptF16 r;
    const auto g = KnownWindowGeometry::of(model);
    // missing: the site's own route requirement that is not met (nullptr = none).
    struct Site { const char* name; std::uint64_t width; const char* missing = nullptr; };
    const auto family = [&](std::uint32_t bit, bool rows, const char* rows_name, std::initializer_list<Site> sites) {
        bool widths = true, reached = true;
        for (const auto& s : sites) { widths = widths && prompt_f16_width(s.width); reached = reached && !s.missing; }
        if (rows && widths && reached) r.families |= bit;
        for (const auto& s : sites)
            r.receipt += std::string(" ") + s.name + "=" + (!rows ? std::string("declined:") + rows_name + "-not-admitted" :
                !prompt_f16_width(s.width) ? "declined:width-" + std::to_string(s.width) :
                s.missing ? std::string("declined:") + s.missing : !widths ? std::string("declined:family-width") :
                !reached ? std::string("declined:family-site") : std::string("engaged"));
    };
    family(kFastPrefillCapGdn, p.gdn_rows, "gdn-rows", {{"gdn_in", g.hidden}, {"gdn_out", g.gdn_value_width()}});
    family(kFastPrefillCapQsa, p.qsa_rows, "qsa-rows", {{"qsa_qkv", g.hidden},
        {"qsa_out", g.qsa_out_width(), decode.qsa_output_wave8 ? nullptr : "qsa-out-wave8-not-admitted"}});
    family(kFastPrefillCapShared, p.shared_rows, "shared-rows",
        {{"shared_expert_gate_and_up", g.hidden}, {"shared_down", g.shared_intermediate}});
    const auto hc = hc_prompt_form(model.hidden_size, model.hc_count, model.hc_lowrank);
    if (p.hyper_rows && hc != HcPromptForm::none) r.families |= kFastPrefillCapHc;
    r.receipt += !p.hyper_rows ? " hc=declined:hyper-rows-not-admitted" :
        hc == HcPromptForm::fast_path ? " hc=launcher-gated:fast-path-geometry+split-k+lane-chain" :
        hc == HcPromptForm::prompt_wmma ? " hc=launcher-gated:prompt-wmma-geometry+q8-packs+out16-or-output2" :
        " hc=declined:no-wmma-geometry";
    return r;
}

} // namespace strix::qwen_lever
