#pragma once

// Prefill arithmetic options that change bits relative to the FP16 prefill identity (fast-prefill-f16wmma-v1 with
// the exact HC output chains, the token-serial GDN recurrence and the ordered FP32 indexer chains). Every READY option is ON by
// default and individually switchable off; one master switch restores the plain FP16 identity at once.
//   environment: STRIX_PREFILL_EXACT_FP16=1 (all off), STRIX_PREFILL_<NAME>=0 (one off), e.g. STRIX_PREFILL_HC_OUTPUT_WMMA=0
//   command line: --prefill-exact-fp16, --prefill-disable <name>[,<name>...] (names as below, lower case)
// Environment and startup restrictions combine monotonically. The active set names the prefill identity (prefill_identity_name/hash),
// which receipts and the serving capability endpoint report.

#include "strix/env_flags.hpp"
#include "strix/decode_numerical_profile.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include "strix/qsa_prefill_budget.hpp"
#include "strix/moe_route_prune.hpp"
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include "strix/levers.hpp"

namespace strix {

struct RequestPrefillPolicy {
    unsigned option_mask = 0U;
    std::uint32_t qsa_budget = 0U;
    bool moe_route_bf16 = false;
    // false: this request withdraws the load-admitted K-quant FP16 WMMA prompt MoE (a served prompt shorter than the
    // auto-select bound) and runs the exact grouped chain.
    bool moe_kquant_wmma = true;

    friend bool operator==(const RequestPrefillPolicy&, const RequestPrefillPolicy&) = default;
};

// Bound on the thread issuing a tiled prompt launch, including worker launches.
// Decode, other requests and startup readers keep their own arithmetic.
class RequestPrefillScope {
public:
    explicit RequestPrefillScope(const RequestPrefillPolicy* policy) noexcept : previous_(active_) { active_ = policy; }
    ~RequestPrefillScope() { active_ = previous_; }
    RequestPrefillScope(const RequestPrefillScope&) = delete;
    RequestPrefillScope& operator=(const RequestPrefillScope&) = delete;
    static const RequestPrefillPolicy* get() noexcept { return active_; }

private:
    inline static thread_local const RequestPrefillPolicy* active_ = nullptr;
    const RequestPrefillPolicy* previous_;
};

enum class PrefillOption : unsigned {
    hc_output_wmma,     // HC output: FP16 low values and coefficients, WMMA accumulation (was ordered FP32 chains)
    index_proj_wmma,    // Candidate BF16 indexer projections; explicit opt-in until qualified
    gdn_fp16_chunk,     // Candidate chunked GDN prefill on FP16 WMMA (qwen-gdn-fp16-chunk rev 2/3/4); explicit opt-in until qualified
    index_score_wmma,   // Candidate FAST BF16 index scores; explicit opt-in until qualified
    ple_rows_f16,       // Candidate FAST PLE key/value rows on the shared FP16 dense core (q8_rows::tiled); explicit opt-in until qualified
    gdn_gates_f16,      // Candidate FAST GDN beta/alpha gates on the shared FP16 dense core (f16_dense_tall); needs gdn_fp16_chunk
    qsa_attend_tr8,     // Candidate eight-head QSA with eight prompt rows per tile
    prompt_packet,      // FAST off-grid prompt remainder as one partial T-owner block (gate v2 FAST/TURBO PASS); the profile applies it
    qsa_threshold,      // Sampled threshold selection for staged BF16 panel index scores
    qsa_kv_f16v,        // Candidate block-tiled attend image with FP16 V (attn_core/selected_flash_kv_tiled.hpp); explicit opt-in
    count
};

struct PrefillOptionInfo {
    std::string_view name;  // command line / config name
    std::string_view env;   // STRIX_PREFILL_<NAME>
    std::string_view tag;   // identity name component
};

inline constexpr std::array<PrefillOptionInfo, static_cast<unsigned>(PrefillOption::count)> kPrefillOptions{{
    {"hc_output_wmma", "STRIX_PREFILL_HC_OUTPUT_WMMA", "hcout16"},
    {"index_proj_wmma", "STRIX_PREFILL_INDEX_PROJ_WMMA", "idxproj16"},
    {"gdn_fp16_chunk", "STRIX_QPF2K_GDN_FP16_CHUNK", "gdnchunk16"},
    {"index_score_wmma", "STRIX_PREFILL_INDEX_SCORE_WMMA", "idxscore16"},
    {"ple_rows_f16", "STRIX_PREFILL_PLE_ROWS_F16", "plef16"},
    {"gdn_gates_f16", "STRIX_PREFILL_GDN_GATES_F16", "gatef16"},
    {"qsa_attend_tr8", "STRIX_PREFILL_QSA_ATTEND_TR8", "qsa-tr8-v1"},
    {"prompt_packet", "STRIX_PREFILL_PROMPT_PACKET", "pkt-v1"},
    {"qsa_threshold", "STRIX_PREFILL_QSA_THRESHOLD", "qsa-threshold-v1"},
    {"qsa_kv_f16v", "STRIX_PREFILL_QSA_KV_F16V", "qsa-kvf16v-v1"},
}};

// Bit 6 is part of the existing GDN rev 3 identity and must stay reserved.
inline constexpr unsigned kPrefillGdnChunkRev3 = 1U << 6U;
inline constexpr unsigned kPrefillGdnChunkRev4 = 1U << 30U;
inline constexpr unsigned kPrefillIndexScoreTall = 1U << 31U;
// Variant bits of governed candidates (never set without their option bit; normalize_prefill_options clears them):
// STRIX_PREFILL_INDEX_SCORE_WMMA=3 (panel) / 4 (tall): native C-chained K16 WMMA accumulation, identity idxscore16c-v1
// (FAST/TURBO candidate); STRIX_PREFILL_QSA_THRESHOLD=2: per-row mixed-band threshold slices, qsa-threshold-mixed-v1
// (same selections as the dense route; a candidate of the qsa_threshold option).
inline constexpr unsigned kPrefillIndexScoreChain = 1U << 29U;
inline constexpr unsigned kPrefillQsaThresholdMixed = 1U << 28U;
inline constexpr unsigned gdn_chunk_revision(unsigned mask) {
    if (mask & kPrefillGdnChunkRev4) return 4U;
    return mask & kPrefillGdnChunkRev3 ? 3U : 2U;
}
inline constexpr unsigned prefill_option_bit(unsigned index) {
    return 1U << (index < 6U ? index : index + 1U);
}
inline constexpr unsigned prefill_option_bit(PrefillOption option) {
    return prefill_option_bit(static_cast<unsigned>(option));
}
static_assert(prefill_option_bit(PrefillOption::qsa_attend_tr8) == (1U << 7U));
static_assert(prefill_option_bit(PrefillOption::prompt_packet) == (1U << 8U));
static_assert(static_cast<unsigned>(PrefillOption::count) < 27U); // option bits stay below the variant bits 28..31
// Only qualified options join the default mask. Candidates require an explicit opt-in.
inline constexpr unsigned kPrefillOptionsReady = prefill_option_bit(PrefillOption::hc_output_wmma);
inline constexpr unsigned kPrefillOptionsCandidates = prefill_option_bit(PrefillOption::index_proj_wmma) |
    prefill_option_bit(PrefillOption::gdn_fp16_chunk) |
    prefill_option_bit(PrefillOption::index_score_wmma) |
    prefill_option_bit(PrefillOption::ple_rows_f16) |
    prefill_option_bit(PrefillOption::gdn_gates_f16) |
    prefill_option_bit(PrefillOption::qsa_attend_tr8) |
    prefill_option_bit(PrefillOption::prompt_packet) |
    prefill_option_bit(PrefillOption::qsa_threshold) |
    prefill_option_bit(PrefillOption::qsa_kv_f16v);

// Options a governed MTP owner (explicit sidecar, verified bundle, automatic YaRN profile) does not run: each was
// gated without MTP. The single-request resolver and the serving resolver both take this one list. An option leaves
// it with its MTP gate; a new option must be classified here (the assertion below).
[[nodiscard]] constexpr unsigned governed_mtp_prefill_exclusion(unsigned mask) noexcept {
    return prefill_option_bit(PrefillOption::hc_output_wmma) | prefill_option_bit(PrefillOption::index_proj_wmma) |
        prefill_option_bit(PrefillOption::gdn_fp16_chunk) | prefill_option_bit(PrefillOption::index_score_wmma) |
        prefill_option_bit(PrefillOption::qsa_attend_tr8) | prefill_option_bit(PrefillOption::ple_rows_f16) |
        prefill_option_bit(PrefillOption::gdn_gates_f16) | prefill_option_bit(PrefillOption::prompt_packet) |
        prefill_option_bit(PrefillOption::qsa_threshold) | prefill_option_bit(PrefillOption::qsa_kv_f16v) |
        (mask & kPrefillGdnChunkRev3);
}
static_assert(governed_mtp_prefill_exclusion(0U) == (kPrefillOptionsReady | kPrefillOptionsCandidates));

// Candidate index arithmetic is not qualified for MTP or nested scheduling.
inline constexpr bool index_wmma_unqualified_route(unsigned mask, unsigned fast_components) {
    return (fast_components & kFastPrefillQsa) &&
        (mask & (prefill_option_bit(PrefillOption::index_proj_wmma) |
                 prefill_option_bit(PrefillOption::index_score_wmma)));
}

// Admission of the BF16 WMMA indexer scorer (index_score_wmma) in one prefill part: ordinary prefill (mode 0), a
// FAST-class QSA attend route (the fast QSA component or the eight-head FP16 component; the scorer is indexer
// arithmetic, independent of the attend form), the option active and the indexer rows not suppressed. The option is
// never in the EXACT mask and only an explicit opt-in in FAST, so neither changes. Before this rule the admission read
// the fast QSA component only: the eight-head route published idxscore16 yet ran the exact scorer.
[[nodiscard]] constexpr bool index_score_wmma_admitted(unsigned prefill_mode, bool fast_attention, bool option_active,
    bool index_rows_suppressed) noexcept {
    return prefill_mode == 0U && fast_attention && option_active && !index_rows_suppressed;
}

namespace detail {
struct PrefillIdentityOverride {
    bool set = false;
    bool exact = false;
    unsigned disabled = 0U;
    std::optional<std::uint32_t> qsa_budget;
};
inline PrefillIdentityOverride& prefill_identity_override() {
    static PrefillIdentityOverride o;
    return o;
}
}  // namespace detail

// Apply after resolving controls or removing route options, before publishing an identity.
inline unsigned normalize_prefill_options(unsigned mask) {
    if (!(mask & prefill_option_bit(PrefillOption::gdn_fp16_chunk)))
        mask &= ~(kPrefillGdnChunkRev3 | kPrefillGdnChunkRev4 | prefill_option_bit(PrefillOption::gdn_gates_f16));
    if (!(mask & prefill_option_bit(PrefillOption::index_score_wmma)))
        mask &= ~(kPrefillIndexScoreTall | kPrefillIndexScoreChain | prefill_option_bit(PrefillOption::qsa_threshold));
    if (mask & kPrefillIndexScoreTall) mask &= ~prefill_option_bit(PrefillOption::qsa_threshold);
    if (!(mask & prefill_option_bit(PrefillOption::qsa_threshold))) mask &= ~kPrefillQsaThresholdMixed;
    return mask & (kPrefillOptionsReady | kPrefillOptionsCandidates | kPrefillGdnChunkRev3 | kPrefillGdnChunkRev4 |
        kPrefillIndexScoreTall | kPrefillIndexScoreChain | kPrefillQsaThresholdMixed);
}

// Command line: --prefill-exact-fp16 and --prefill-disable a,b. Call before the first prefill (the mask is read per call).
inline void set_prefill_identity_override(bool exact, unsigned disabled,
                                          std::optional<std::uint32_t> qsa_budget = std::nullopt) {
    auto& o = detail::prefill_identity_override();
    o.set = true;
    o.exact = o.exact || exact;
    o.disabled |= disabled;
    if (qsa_budget) o.qsa_budget = qsa_budget;
}
inline unsigned parse_prefill_option_list(std::string_view list) {
    if (list.empty() || list.back() == ',')
        throw std::invalid_argument("prefill option list must contain names without a trailing comma");
    unsigned mask = 0U;
    while (!list.empty()) {
        const auto comma = list.find(',');
        const auto item = list.substr(0, comma);
        bool found = false;
        for (unsigned i = 0; i < kPrefillOptions.size(); ++i)
            if (item == kPrefillOptions[i].name) { mask |= prefill_option_bit(i); found = true; }
        if (!found) throw std::invalid_argument("unknown prefill option '" + std::string(item) + "'");
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return mask;
}

// Resolve only the supplied environment and restrictions; no process-global state.
template<class Get>
inline unsigned resolve_prefill_options(Get get, bool exact = false, unsigned disabled = 0U) {
    const char* master = get("STRIX_PREFILL_EXACT_FP16");
    if (exact || envcfg::parse_flag(master, false, EnvFlagMatch::exact)) return 0U;
    unsigned mask = kPrefillOptionsReady & ~disabled;
    // STRIX_QPF2K_SCHED bit 256 is the historical spelling of the prompt packet: it requests the candidate (the same
    // admission, identity and OFF controls apply; STRIX_PREFILL_PROMPT_PACKET=0 or the master still win).
    if (const char* sched = get("STRIX_QPF2K_SCHED"); sched && (std::strtoul(sched, nullptr, 0) & 256UL) != 0UL &&
        !(disabled & prefill_option_bit(PrefillOption::prompt_packet)))
        mask |= prefill_option_bit(PrefillOption::prompt_packet);
    for (unsigned i = 0; i < kPrefillOptions.size(); ++i) {
        const char* value = get(kPrefillOptions[i].env.data());
        const auto bit = prefill_option_bit(i);
        const bool gdn = i == static_cast<unsigned>(PrefillOption::gdn_fp16_chunk);
        const bool rev3 = gdn && value && std::string_view(value) == "3";
        const bool rev4 = gdn && value && std::string_view(value) == "4";
        const bool score = i == static_cast<unsigned>(PrefillOption::index_score_wmma) && value;
        const bool tall = score && (std::string_view(value) == "2" || std::string_view(value) == "4");
        const bool chain = score && (std::string_view(value) == "3" || std::string_view(value) == "4");
        const bool mixed = i == static_cast<unsigned>(PrefillOption::qsa_threshold) && value && std::string_view(value) == "2";
        if (value && (std::string_view(value) == "1" || rev3 || rev4 || tall || chain || mixed) && (kPrefillOptionsCandidates & bit) &&
            !(disabled & bit)) {
            mask |= bit;
            if (rev3) mask |= kPrefillGdnChunkRev3;
            if (rev4) mask |= kPrefillGdnChunkRev4;
            if (tall) mask |= kPrefillIndexScoreTall;
            if (chain) mask |= kPrefillIndexScoreChain;
            if (mixed) mask |= kPrefillQsaThresholdMixed;
        }
        if (!envcfg::parse_flag(value, true, EnvFlagMatch::exact)) mask &= ~bit;
    }
    return normalize_prefill_options(mask);
}

// The active set: environment, then the command line override.
inline unsigned prefill_options_active() {
    if (const auto* policy = RequestPrefillScope::get()) return policy->option_mask;
    unsigned mask = resolve_prefill_options([](const char* name) { return envcfg::lookup_unrecorded(name); });
    const auto& o = detail::prefill_identity_override();
    if (o.set) mask = o.exact ? 0U : mask & ~o.disabled;
    return normalize_prefill_options(mask);
}
inline bool prefill_option_enabled(PrefillOption option) { return (prefill_options_active() & prefill_option_bit(option)) != 0U; }
// The prompt packet (a bit-changing option the FAST and TURBO profile columns apply where its timing row covers the
// regime) is also route-gated: it runs only on a FAST prompt arithmetic (some fast prefill component), never on the
// exact prompt arithmetic, whose reference is the tail ladder. The drivers read this admission (resolved where the
// numerical pair is final), never the raw STRIX_QPF2K_SCHED bit 256, which stays an alias.
[[nodiscard]] constexpr bool prompt_packet_admitted(unsigned fast_components, unsigned mask) noexcept {
    return fast_components != 0U && (mask & prefill_option_bit(PrefillOption::prompt_packet)) != 0U;
}
inline bool prompt_packet_admitted(unsigned fast_components) {
    return prompt_packet_admitted(fast_components, prefill_options_active());
}

// Explicit draft outside READY; restart to change it. Zero keeps the old identity bytes.
inline std::uint32_t parse_qsa_union_cap(std::string_view text) {
    if (text.empty()) return 0U;
    std::uint32_t value = 0U;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("STRIX_QPF2K_QSA_UNION_CAP requires a nonnegative decimal uint32");
    return value;
}
inline std::uint32_t qsa_union_cap_active() {
    static const auto cap = [] {
        const char* value = ::strix::levers::raw("STRIX_QPF2K_QSA_UNION_CAP");
        return parse_qsa_union_cap(value ? value : "");
    }();
    static const bool exact = envcfg::flag("STRIX_PREFILL_EXACT_FP16", false, EnvFlagMatch::exact);
    return exact || detail::prefill_identity_override().exact ? 0U : cap;
}

inline std::uint32_t qsa_prefill_budget_active() {
    if (const auto* policy = RequestPrefillScope::get()) return policy->qsa_budget;
    const auto& override = detail::prefill_identity_override();
    if (override.exact) return 0U;
    if (override.qsa_budget) return *override.qsa_budget;
    if (envcfg::flag("STRIX_PREFILL_EXACT_FP16", false, EnvFlagMatch::exact)) return 0U;
    static const auto budget = [] {
        const char* value = ::strix::levers::raw("STRIX_QPF2K_QSA_BUDGET");
        return parse_qsa_prefill_budget(value ? value : "");
    }();
    return budget;
}

// One effective draft policy for both arithmetic binding and native submission.
inline moe_core::RoutePrune prefill_route_prune_active() {
    static const bool exact = envcfg::flag("STRIX_PREFILL_EXACT_FP16", false, EnvFlagMatch::exact);
    return exact || detail::prefill_identity_override().exact ? moe_core::RoutePrune{} : moe_core::route_prune_active();
}

// Budget and union cap are explicit drafts outside READY. Bind their values after the governed tags; zero preserves old bytes.
inline std::string prefill_identity_name(unsigned mask, std::uint32_t qsa_budget = qsa_prefill_budget_active(),
    std::uint32_t union_cap = qsa_union_cap_active()) {
    std::string name = "fp16-v1";
    for (unsigned i = 0; i < kPrefillOptions.size(); ++i)
        if (mask & prefill_option_bit(i)) {
            name += '+';
            if (i == static_cast<unsigned>(PrefillOption::gdn_fp16_chunk) && (mask & kPrefillGdnChunkRev4))
                name += "gdnchunk16c64-v1";
            else if (i == static_cast<unsigned>(PrefillOption::gdn_fp16_chunk) && (mask & kPrefillGdnChunkRev3))
                name += "gdnchunk16r3";
            else if (i == static_cast<unsigned>(PrefillOption::index_score_wmma) && (mask & kPrefillIndexScoreChain))
                name += mask & kPrefillIndexScoreTall ? "idxscore16c-tall-v1" : "idxscore16c-v1";
            else if (i == static_cast<unsigned>(PrefillOption::index_score_wmma) && (mask & kPrefillIndexScoreTall))
                name += "idxscore16-tall-v1";
            else if (i == static_cast<unsigned>(PrefillOption::qsa_threshold) && (mask & kPrefillQsaThresholdMixed))
                name += "qsa-threshold-mixed-v1";
            else name += kPrefillOptions[i].tag;
        }
    if (qsa_budget) name += "+qsab" + std::to_string(qsa_budget);
    if (union_cap) name += "+qsauc" + std::to_string(union_cap);
    // RoutePrune draft: its spec is part of the identity; off preserves the old bytes.
    if (const auto prune = moe_core::route_prune_tag(prefill_route_prune_active()); !prune.empty())
        name += "+rp" + prune;
    return name;
}
inline std::string prefill_identity_name() { return prefill_identity_name(prefill_options_active()); }
// FNV-1a 64 of the identity name.
inline std::uint64_t prefill_identity_hash(unsigned mask, std::uint32_t qsa_budget = qsa_prefill_budget_active(),
    std::uint32_t union_cap = qsa_union_cap_active()) {
    return host_fnv::text(prefill_identity_name(mask, qsa_budget, union_cap), 14695981039346656037ULL);
}
inline std::uint64_t prefill_identity_hash() { return prefill_identity_hash(prefill_options_active()); }

// Bind the enabled set into compiled execution, then inherited tiled/lineage identities.
inline std::uint64_t bind_prefill_option_identity(std::uint64_t arithmetic, unsigned mask,
    std::uint32_t qsa_budget = qsa_prefill_budget_active(), std::uint32_t union_cap = qsa_union_cap_active()) {
    for (const std::uint64_t word : {UINT64_C(0x5052464f50545331),
             static_cast<std::uint64_t>(mask), prefill_identity_hash(mask, qsa_budget, union_cap)})
        for (unsigned i = 0; i < 8; ++i) {
            arithmetic ^= (word >> (8U * i)) & 0xffU;
            arithmetic *= UINT64_C(1099511628211);
        }
    return arithmetic;
}
// One arithmetic builder for host compilation and native execution. GSQ is
// supplied from the model contract, never inferred from unrelated process state.
inline std::uint64_t prefill_arithmetic_identity(const NumericalProfilePair& pair, unsigned mask, bool gsq,
    std::uint32_t qsa_budget = qsa_prefill_budget_active(), std::uint32_t union_cap = qsa_union_cap_active()) {
    if (!numerical_profile_fast_prefill(pair.prefill) && !qsa_budget && !union_cap && !prefill_route_prune_active().active())
        return numerical_profile_pair_identity(pair);
    auto identity = bind_prefill_option_identity(numerical_profile_pair_identity(pair), mask, qsa_budget, union_cap);
    if (gsq && (pair.fast_components & kFastPrefillMoe))
        for (const std::uint64_t word : {UINT64_C(0x4753514d4f455046), moe_q4k_a8::gsq_fast_prefill_moe_identity()})
            for (unsigned i = 0; i < 8; ++i) {
                identity ^= (word >> (8U * i)) & 0xffU;
                identity *= UINT64_C(1099511628211);
            }
    return identity;
}
// Legacy selector shares the public arithmetic controls. Explicit fixture kernel IDs are separate.
inline unsigned governed_hc_output_kernel(unsigned requested, unsigned mask) {
    return requested == 2U && !(mask & prefill_option_bit(PrefillOption::hc_output_wmma)) ? 1U : requested;
}

}  // namespace strix
