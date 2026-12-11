#pragma once

#include "strix/env_flags.hpp"
#include "strix/fnv.hpp"
#include "strix/levers.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profile/quality.hpp"
#include "strix/turbo.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Product profiles of an engine: one switch '--profile default|fast|quality|turbo' selects every lever's value.
//   default  today's exact defaults (exports nothing: the plain invocation, byte for byte)
//   fast     default + every QUALIFIED bit-changing lever of the engine (and any marked provisional, stamped so)
//   quality  a quality pack where the engine has one, else default plus one notice
//   turbo    automatically selects qualified TURBO levers in their measured regimes (strix/turbo.hpp). An
//            empty turbo cell takes the lever's fast cell (value and admission); a cell equal to `off` keeps the lever
//            out. Its versioned name (Engine::turbo_version) and the weight toggle enter the rank agreement and the
//            cache namespace even with every lever off. An engine without a versioned name refuses turbo.
// Each lever is one table row (the engine's *_profile_table.hpp). A profile column that is not qualified yet
// (`ready = false`) is pending: it is never applied and never makes the profile refuse; the builtin keeps
// running, the receipt lists the row with its declared target and one stderr line says so. '--allow-pending'
// (or the engine's ..._PROFILE_ALLOW_PENDING=1) applies a pending column whose implementation exists in this
// build (`runnable`), for benchmarks only, and stamps the receipt "unqualified: <rows>". A `provisional` column
// runs its runnable code ahead of qualification without --allow-pending, stamped "qualification in progress: <rows>"
// with one stderr line per row; it is never "qualified". Precedence per lever:
// CLI option > environment variable > profile > builtin; an explicit setting is recorded as explicit (or `off`).
// Header-only and host-only (no HIP/CUDA, no JSON library): shared by the two-node engines' apps.
namespace strix::profile {

inline constexpr std::size_t kProfileColumns = 4;  // default, fast, quality, turbo
enum class Kind { exact, bit_changing, pack };

// One declared implementation identity: the value a row can run and the versioned implementation it runs
// ("fast4" -> "nvfp4-tile-mma-f32-v1"). Unused entries are empty.
struct ValueIdentity {
    std::string_view value, identity;
};
inline constexpr std::size_t kIdentityValues = 6;
using Identities = std::array<ValueIdentity, kIdentityValues>;

struct DecodeWidthBand;

struct Lever {
    std::string_view name;                  // receipt key
    std::string_view env;                   // switch the profile exports (empty: CLI-only lever)
    std::string_view option;                // CLI option that overrides the lever (empty: none)
    std::array<std::string_view, kProfileColumns> value;  // per profile (default, fast, quality, turbo); empty: left alone
    std::string_view builtin;               // behaviour of this build with the switch unset
    Kind kind = Kind::exact;
    std::array<bool, kProfileColumns> ready{};     // qualified (qualification receipt) and present; false: pending
    std::array<bool, kProfileColumns> runnable{};  // a pending column's implementation exists in this build
    std::string_view target;                // declared target of a pending column; empty: the value
    std::string_view off;                   // explicit value that switches the lever off
    std::string_view source;                // qualification receipt, or what a pending column waits for
    bool native_option = false;            // an adapter's native CLI parser owns validation/export
    std::array<bool, kProfileColumns> provisional{};  // selected ahead of qualification; still requires `runnable`; wins over `ready` until the row is flipped
    bool omit_builtin_fingerprint = false;  // additive governed rows preserve the legacy identity at builtin
    // Comma list of values measured to compute the same bits as each other (receipt in `source`), e.g. window widths of
    // a window-invariant prefill: choosing among them is scheduling, so an explicit member shares the qualification of a
    // ready column whose value is in the list. Empty: every value is its own class. Not part of the fingerprint.
    std::string_view same_bits{};
    // Declared implementation identity of every value this row can run: the builtin, every non-empty column value and
    // `off` at least (identity_defect()); an explicit alternative the list does not name is not identified. Timing
    // receipts bind these identities (LadderArms::over()): a changed implementation under the same value is a new
    // identity here, and no receipt of the old one decides it. Not part of the fingerprint.
    Identities identity{};
    // An exact schedule (kind exact) whose non-builtin FAST / TURBO cell applies only where a matching timing receipt
    // shows a gain, judged in the shared chain like a lossy cell (ladder_judged()).
    bool timed = false;
    // For 0/1 environment switches, match the runtime flag parser with `builtin` as its default.
    std::optional<EnvFlagMatch> env_flag_match{};
    // An additive opt-in whose builtin is identical to the execution before the row existed.
    bool omit_builtin_ladder = false;
    const DecodeWidthBand* decode_width = nullptr;  // optional resident image admission
    // Comma list of explicit values, besides the EXACT cell (the builtin when empty) and `off`, that are the EXACT
    // reference arithmetic of a supported route; the route admission that owns each value refuses it elsewhere
    // (explicit_admission()). Not part of the fingerprint.
    std::string_view exact_reference{};
};

// True when `value` is one whole item of the comma list `list`.
[[nodiscard]] constexpr bool bit_class_member(std::string_view list, std::string_view value) {
    while (!value.empty() && !list.empty()) {
        const auto comma = list.find(',');
        if (list.substr(0, comma) == value) return true;
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1U);
    }
    return false;
}

// Column of `lever` that `profile` reads: an empty turbo cell takes the fast cell (TURBO includes every FAST lever
// unless its turbo cell says otherwise); a direct query for an absent column is rejected. Shared by
// every adapter whose rows carry `value` per profile.
template <class Row>
inline unsigned value_column(const Row& lever, Name profile) {
    const auto column = static_cast<unsigned>(profile);
    // Legacy adapters have only default/fast/quality columns and refuse TURBO.
    if (column >= std::size(lever.value)) throw std::invalid_argument("profile column is not available on this adapter");
    if (profile == Name::turbo && lever.value[column].empty())
        return static_cast<unsigned>(Name::fast);
    return column;
}

// Ladder rule: TURBO is never slower than FAST, FAST never slower than EXACT, in any regime. A lossy cell applies in a
// regime only where a measured ladder row shows its tier faster than the tier below beyond the row's stated noise
// margin; in every other regime (no row, a row within noise, a slower row) it resolves to the tier below, and the route
// line says why. A regime is the phase, the context (prefill: prompt tokens; decode: resident context of the step), the
// lane count and the device class. Rows are data next to the engine's lever table (Engine::ladder); the same predicate
// gates weight-load decision rows (strix/weight/levers.hpp WeightLoadEvidence).
enum class Phase : std::uint8_t { prefill, decode };
inline constexpr std::uint64_t kNoContextBound = ~std::uint64_t{0};
inline constexpr std::uint32_t kNoLaneBound = ~std::uint32_t{0};

// A resident decode image can be loaded once and selected as the live width
// changes. An explicit trial may run a provisional band; ordinary tiers need
// completed quality and workload timing evidence for the band.
struct DecodeWidthBand {
    std::string_view image, device;
    // Member initializers keep an empty constexpr std::array of bands a constant expression on every
    // standard library (nvcc with the MSVC library reads the zero-size array's placeholder element).
    std::uint32_t first_lane_count = 0, last_lane_count = 0;
    bool qualified = false;

    constexpr bool admits(Name tier, std::string_view device_class, std::uint32_t lanes,
                          bool explicit_trial = false) const noexcept {
        return (tier == Name::fast || tier == Name::turbo) && device_class == device &&
            lanes >= first_lane_count && lanes <= last_lane_count && (qualified || explicit_trial);
    }
};

struct Regime {
    Phase phase = Phase::decode;
    std::uint64_t context = 0;  // 0: not known (never inside a row's band)
    std::uint32_t lanes = 1;
    std::string_view device{};  // device class of the run ("sm_120", "gfx1151")
    // The effective execution outside the lever table that a timing receipt depends on, spelled by the adapter with
    // ladder_execution(): backend, device product identity, priced workload and the effective timing settings. Part of
    // every ordinary timing reference (LadderArms::over); empty: not known, and no ordinary timing row decides.
    std::string_view execution{};
    bool require_measured_receipts = false;
    // The promotion key of the same run (ladder_promotion_execution()): the execution with the full device product and
    // the run scope (pack content identity, route, rank count) first in its settings. Only a sealed promotion row
    // (LadderRow::promotion) binds through it; every other row keeps `execution`. Empty: no promotion row decides.
    std::string_view promotion_execution{};
    std::string_view backend{}, startup_device{};  // device resolved before loading resident images
    // At a resident arithmetic bind, lanes is the admitted capacity. The
    // selected image must serve every width from one lane to that capacity.
    bool resident_cohort = false;
};

// At startup a server often knows its capacity but cannot resolve per request before a real prompt arrives.
[[nodiscard]] constexpr Regime startup_prefill_regime(std::string_view device = {}) {
    return {Phase::prefill, 0, 1, device};
}

// Joint receipts bind the complete workload and both executions, beyond a timing band's coarse bounds.
struct JointWorkload {
    std::uint64_t prompt_tokens = 0, context_capacity = 0;
    std::uint32_t lanes = 0, prefill_chunk = 0, prefill_rows = 0, decode_rows = 0,
                  verify_rows = 0, generated_tokens = 0;
    bool operator==(const JointWorkload&) const = default;
};

// What an ordinary timing receipt was measured on besides the lever values (Regime::execution): the backend, the device
// product (device/{hip,cuda}_cost_identity.hpp: architecture, product, compute units, memory, clocks, runtime; a device
// class alone is not enough), the priced workload and the adapter's effective timing settings outside the table
// (weight format, route, schedules), each spelled once after the dispatch precedence resolved them.
// The scope of a run a sealed promotion row must equal besides the workload: the content identity of the weight pack
// that ran (pack_content_identity(): 64 lowercase hex), the route ("cli", "serve", ...) and the rank count.
struct LadderScope {
    std::string_view pack_sha256{}, route{};
    std::uint32_t ranks = 0;
    std::string_view drafter{};  // decode: off, or SHA-256 of the resolved drafter and its policy
};
struct LadderExecution {
    std::string_view backend, device;
    JointWorkload workload{};
    std::string_view settings{};
    LadderScope scope{};
};
// How a promotion key spells the context capacity: the number (fixed), the prompt (a prefill whose capacity and
// prefill rows both equal the prompt), or the request (an adapter that sizes the capacity from each request, at least
// the prompt: a command line reserving prompt + generation budget, or a decode regime over the resident positions).
enum class PromotionCapacity { fixed, prompt_sized, request_sized };

namespace detail {
// The spelling of `execution` (empty when the backend, the device product, the prompt tokens, the context capacity,
// the lanes or the prefill chunk is not known: no ordinary timing row decides such a run).
[[nodiscard]] inline std::string format_ladder_execution(const LadderExecution& execution, PromotionCapacity capacity) {
    const auto& w = execution.workload;
    if (execution.backend.empty() || execution.device.empty() || w.prompt_tokens == 0 || w.context_capacity == 0 ||
        w.lanes == 0 || w.prefill_chunk == 0)
        return {};
    const bool prompt_sized = capacity == PromotionCapacity::prompt_sized;
    if (prompt_sized && (w.context_capacity != w.prompt_tokens || w.prefill_rows != w.prompt_tokens)) return {};
    const bool request_sized = capacity == PromotionCapacity::request_sized;
    if (request_sized && w.context_capacity < w.prompt_tokens) return {};
    const std::string context = prompt_sized    ? std::string("prompt")
                                : request_sized ? std::string("request")
                                                : std::to_string(w.context_capacity);
    // A request-sized decode pass (no prefill rows) prices no prefill chunk; the command line sizes that chunk from the
    // request too (min(configured, prompt)), so the key spells it `request` and every request of the band shares it.
    const std::string chunk = request_sized && w.prefill_rows == 0U ? std::string("request")
                                                                     : std::to_string(w.prefill_chunk);
    std::string out = "exec/v1 backend=" + std::string(execution.backend) + " device=" + std::string(execution.device);
    out += " prompt=" + std::to_string(w.prompt_tokens) + " context=" + context +
           " lanes=" + std::to_string(w.lanes) + " chunk=" + chunk +
           " prefill_rows=" + (prompt_sized ? "prompt" : std::to_string(w.prefill_rows)) + " decode_rows=" + std::to_string(w.decode_rows) +
           " verify_rows=" + std::to_string(w.verify_rows) + " generated=" + std::to_string(w.generated_tokens);
    if (!execution.settings.empty()) out += " settings=" + std::string(execution.settings);
    return out;
}
}  // namespace detail

[[nodiscard]] inline std::string ladder_execution(const LadderExecution& execution) {
    return detail::format_ladder_execution(execution, PromotionCapacity::fixed);
}

// The digits of a product field "<prefix><number>" (a leading zero only where `zero` allows a zero value).
[[nodiscard]] constexpr bool product_number(std::string_view field, std::string_view prefix, bool zero) noexcept {
    if (!field.starts_with(prefix) || field.size() == prefix.size()) return false;
    field.remove_prefix(prefix.size());
    if (!zero && field.front() == '0') return false;
    return std::all_of(field.begin(), field.end(), [](char c) { return c >= '0' && c <= '9'; });
}
// A full device product identity of `backend` (device/{hip,cuda}_cost_identity.hpp spelling):
// "<arch>[:<feature>]|<name>|cu<N>|mem<N>|clk<N>|<backend><N>|drv<N>". A device class alone is not a product.
[[nodiscard]] constexpr bool full_device_product(std::string_view backend, std::string_view device) noexcept {
    std::string_view fields[7];
    std::size_t count = 0;
    for (std::size_t start = 0;;) {
        const auto bar = device.find('|', start);
        if (count == 7) return false;
        fields[count++] = device.substr(start, bar == device.npos ? device.npos : bar - start);
        if (bar == device.npos) break;
        start = bar + 1U;
    }
    const auto arch = fields[0].substr(0, fields[0].find(':'));
    return count == 7 && !arch.empty() && !fields[1].empty() && device.find(';') == device.npos &&
           product_number(fields[2], "cu", false) && product_number(fields[3], "mem", false) &&
           product_number(fields[4], "clk", false) && product_number(fields[5], backend, true) &&
           product_number(fields[6], "drv", true);
}
// First defect of a run scope; empty: complete (pack 64 lowercase hex, route a token, at least one rank).
[[nodiscard]] constexpr std::string_view ladder_scope_defect(const LadderScope& scope) noexcept {
    const auto sha256 = [](std::string_view text) {
        return text.size() == 64U && std::all_of(text.begin(), text.end(),
            [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    };
    if (!sha256(scope.pack_sha256))
        return "pack is not a SHA-256 content identity";
    if (scope.route.empty() || scope.route.find_first_of("{},;|= \t\n") != scope.route.npos)
        return "route is not a token";
    if (scope.ranks == 0U) return "rank count is not known";
    if (!scope.drafter.empty() && scope.drafter != "off" && !sha256(scope.drafter))
        return "drafter is not off or a SHA-256 execution identity";
    return {};
}
// True when `settings` already names a scope field (a "pack=", "route=" or "ranks=" item between '|' / ','): the
// promotion key spells each scope field once, from the scope.
[[nodiscard]] constexpr bool settings_name_scope(std::string_view settings) noexcept {
    for (std::size_t start = 0; start <= settings.size();) {
        const auto end = settings.find_first_of("|,", start);
        const auto item = settings.substr(start, end == settings.npos ? settings.npos : end - start);
        const auto eq = item.find('=');
        if (eq != item.npos) {
            const auto name = item.substr(0, eq);
            if (name == "pack" || name == "route" || name == "ranks" || name == "drafter") return true;
        }
        if (end == settings.npos) break;
        start = end + 1U;
    }
    return false;
}
// The promotion key of a run (Regime::promotion_execution): ladder_execution() with settings
// "pack=<sha256>|route=<route>|ranks=<n>[|<settings>]". Empty (no promotion row decides) when the ordinary execution
// is not known, the device is not a full product identity, the scope is incomplete, or the settings carry a ';' or
// a scope field of their own (the scope would be ambiguous). The ordinary execution keeps its own spelling, so every
// row recorded over it still binds. A prefill adapter can declare context and prefill capacity both equal to the
// request length. Such a promotion key spells both as `prompt` and compares only to keys with the same declaration.
// An adapter that sizes the capacity from each request (request_sized, any phase) spells `context=request`; its
// prefill rows stay numeric, and it too compares only to keys with the same declaration.
[[nodiscard]] inline std::string ladder_promotion_execution(const LadderExecution& execution,
                                                             PromotionCapacity capacity = PromotionCapacity::fixed) {
    if (!full_device_product(execution.backend, execution.device) || !ladder_scope_defect(execution.scope).empty() ||
        execution.settings.find(';') != execution.settings.npos || settings_name_scope(execution.settings))
        return {};
    std::string settings = "pack=" + std::string(execution.scope.pack_sha256) + "|route=" +
        std::string(execution.scope.route) + "|ranks=" + std::to_string(execution.scope.ranks);
    if (!execution.scope.drafter.empty()) settings.append("|drafter=").append(execution.scope.drafter);
    if (!execution.settings.empty()) settings.append("|").append(execution.settings);
    auto scoped = execution;
    scoped.settings = settings;
    return detail::format_ladder_execution(scoped, capacity);
}

// The last value of `name` among repeated `key=value` settings: the dispatch precedence of every CLI parser that
// appends repeatable options (the reference of a timing receipt and the execution read the same value).
template <class Pairs>
[[nodiscard]] inline const std::string* last_setting(const Pairs& pairs, std::string_view name) {
    const std::string* out = nullptr;
    for (const auto& [key, value] : pairs) if (key == name) out = &value;
    return out;
}

// The implementation identity `list` (Lever::identity) declares for `value`: exact equality of the value, no prefix rule;
// empty when the list does not declare it.
// The empty value (a switch left unset: an empty builtin) is a value too and is declared like any other.
[[nodiscard]] constexpr std::string_view declared_identity(const Identities& list, std::string_view value) noexcept {
    for (const auto& item : list)
        if (item.value == value && !item.identity.empty()) return item.identity;
    return {};
}
// An identity token is non-empty and free of the reference spelling's separators.
[[nodiscard]] constexpr bool identity_token(std::string_view identity) noexcept {
    return !identity.empty() && identity.find_first_of("{},;|= ") == std::string_view::npos;
}
// First value of `lever` (its builtin, even an empty one, every non-empty column value and a non-empty `off`) without a
// well-formed declared identity; empty:
// the row is completely identified. A row type without an `identity` member is a compile-time error.
template <class Row>
[[nodiscard]] std::string identity_defect(const Row& lever) {
    const auto missing = [&](std::string_view value) { return !identity_token(declared_identity(lever.identity, value)); };
    // One identity per value: a second entry for the same value would be unreachable (declared_identity() reads the first).
    for (std::size_t i = 0; i < lever.identity.size(); ++i)
        for (std::size_t j = i + 1U; j < lever.identity.size(); ++j)
            if (!lever.identity[i].value.empty() && lever.identity[i].value == lever.identity[j].value &&
                lever.identity[i].identity != lever.identity[j].identity)
                return std::string(lever.name) + "=" + std::string(lever.identity[i].value) + " (two identities)";
    if (missing(lever.builtin)) return std::string(lever.name) + "=" + std::string(lever.builtin);
    for (const auto value : lever.value)
        if (!value.empty() && missing(value)) return std::string(lever.name) + "=" + std::string(value);
    if constexpr (requires { lever.off; })
        if (!lever.off.empty() && missing(lever.off)) return std::string(lever.name) + "=" + std::string(lever.off);
    return {};
}
// A cell the ladder judges: a lossy cell, or an exact schedule declared as timed (Lever::timed).
template <class Row>
[[nodiscard]] constexpr bool ladder_judged(const Row& lever) noexcept {
    if constexpr (requires { lever.timed; })
        if (lever.timed) return true;
    return lever.kind != decltype(lever.kind)::exact;
}

struct JointLadderScope {
    std::string_view device{}, reference{}, candidate_base{}, first_identity{}, second_identity{};
    JointWorkload workload{};
    std::string_view partner_value{};
    bool operator==(const JointLadderScope&) const = default;
    [[nodiscard]] constexpr bool complete() const {
        return !device.empty() && !reference.empty() && !candidate_base.empty() &&
               !first_identity.empty() && !second_identity.empty() && !partner_value.empty() &&
               workload.prompt_tokens != 0 && workload.context_capacity != 0 && workload.lanes != 0 &&
               workload.prefill_chunk != 0 && workload.prefill_rows != 0 && workload.decode_rows != 0;
    }
};

// One measured regime of one lossy cell: `speedup` = throughput of `tier` / throughput of the tier below on the same
// build, device and regime (an ABAB receipt), `noise` its stated margin.
struct BandEvidence {
    // Zero entries are unused. Timing points can just miss the nominal edge when CLI and serving count the
    // same fixture differently. Gate lengths record held-out workloads, independently of timing.
    std::array<std::uint64_t, 4> timed{};
    std::array<std::uint64_t, 4> gated{};
    std::string_view gate_scope{};
    // The lower edge has no timing within kBandEdgeTolerance tokens (EDGE-TIMING PENDING in the band inventory).
    bool lower_edge_unproven = false;
    // Edge state, data: true narrows an unproven band to its first in-band timing point. False (every row until the
    // device edge timings report) keeps the nominal band, so a pending edge never removes a tier default unmeasured.
    bool narrow_to_floor = false;
};

struct LadderRow {
    std::string_view lever;  // profile row name (or weight-load policy key)
    std::string_view value;  // the measured value of the cell (empty: every value)
    Name tier = Name::fast;  // fast | turbo: the column the value runs in
    Phase phase = Phase::decode;
    std::string_view device;  // measured device class (never empty)
    std::uint64_t min_context = 1, max_context = kNoContextBound;
    std::uint32_t min_lanes = 1, max_lanes = kNoLaneBound;
    double speedup = 0.0;
    double noise = 0.0;
    std::string_view receipt;
    // Incumbent grant: a cell a resolver already applied before the ladder rule, kept with the receipt that qualified
    // it (or made it provisional). It covers every regime, so the cell keeps running exactly where its own readiness
    // (unchanged by the ladder) admits it in compatibility mode. Where a timing row covers the regime, the timing row
    // decides. Measured-receipt policy does not admit grants. Phase, device, bands, speedup and noise are unused.
    bool incumbent = false;
    // Paired decision: names the partner lever. The row was measured on the combined operation of this cell and the
    // partner's cell (one complete workload against the effective arm of the tier below) and decides only that pair
    // (ladder_judge with the same `joint`). A plain judge never reads it, so two separately timed cells cannot admit
    // a pair. Empty: an ordinary single-cell row.
    std::string_view joint{};
    JointLadderScope joint_scope{};
    // The complete key of an ordinary row: the reference execution it was measured over (its denominator) and its
    // candidate, spelled as LadderArms::over() spells them: kLadderArmVersion; the execution outside the table
    // (Regime::execution: backend, device product, priced workload, effective settings); "lever=value{identity}" for
    // EVERY lever of the table in table order with its declared implementation identity (Lever::identity; builtin
    // values, exact schedules and explicit settings included): the levers before this one at the row's tier, this one
    // at the tier below, the later ones at their incumbent value of the row's tier; then "candidate=" this lever at
    // `value` with its identity; then ";tier=" and the row's tier. The row decides a cell only on exact equality of
    // that whole key (with lever, value,
    // tier, phase, device class and band: ladder_receipt_matches()); any other run is outside the row, which then has
    // no effect at all there. Paired rows bind through `joint_scope` instead.
    std::string_view over{};
    // The implementation identity the incumbent grant or band receipt covers (Lever::identity of the candidate value).
    // A changed implementation under the same value needs its own receipt. Required for grants and band receipts.
    std::string_view identity{};
    // Band receipt: the row was timed at representative workloads of its band on its device class. A literal `over`
    // freezes the measured scope, including all external settings and the lower arm. Historical band rows with no
    // recorded key still have a per-run compatibility reference, which measured-receipt policy ignores.
    bool band_bound = false;
    BandEvidence band_evidence{};
    std::string_view compatibility_over{};  // populated only on resolver-owned copies of historical rows
    // Manifest entry for a recaptured execution. Only prompt length and lanes may vary across its band.
    std::string_view promotion{};
    // A resident image is fixed at startup. Its receipt can qualify a backend, or a backend and its bound architecture.
    // These rows do not depend on a request's shape or an execution key assembled after loading the weights.
    std::string_view startup_backends{};
    bool serial_only = false;  // workload receipt for a serial executor, outside resident cohort admission
    // Band refinement (FAST only): the value of the row's own tier column the receipt was measured over (its
    // denominator) instead of the tier below. Inside the band, where that column cell runs, `value` runs in its place
    // (ladder_refinement()). `value` must be the lever's TURBO column value, so TURBO still contains the FAST set.
    // Empty: an ordinary row measured over the tier below.
    std::string_view refines{};
};

// Whether an adapter spells the promotion key (Regime::promotion_execution; it costs the pack content identity, a
// metadata read once the persistent digest cache is warm): when its timing rows hold a sealed promotion row, or when
// the run asks for it (`request` is the value of STRIX_PROMOTION_KEY: "1" on the captures of a promotion,
// tools/strix-gate/promote.py).
inline constexpr std::string_view kPromotionKeySwitch = "STRIX_PROMOTION_KEY";
[[nodiscard]] constexpr bool promotion_key_wanted(std::span<const LadderRow> rows, std::string_view request) noexcept {
    return request == "1" ||
        std::any_of(rows.begin(), rows.end(), [](const LadderRow& row) { return !row.promotion.empty(); });
}

#include "strix/profile/promotion_receipts.inc"

// Bound the rounding allowance to three tokens (the same fixture can differ by a few tokens by entry point).
inline constexpr std::uint64_t kBandEdgeTolerance = 3;

[[nodiscard]] constexpr bool band_edge_timed(const LadderRow& row) noexcept {
    return std::any_of(row.band_evidence.timed.begin(), row.band_evidence.timed.end(), [&](std::uint64_t tokens) {
        return tokens != 0 && tokens <= row.max_context &&
               (tokens >= row.min_context ? tokens - row.min_context : row.min_context - tokens) <= kBandEdgeTolerance;
    });
}

// The configured band is retained for the device campaign. An unproven edge keeps the nominal band until its row sets
// narrow_to_floor; then it starts at the first winning measurement inside it. A band with missing or inconsistent
// evidence (no timing at a proven edge, no in-band timing for an unproven one) cannot match any request.
[[nodiscard]] constexpr std::uint64_t ladder_min_context(const LadderRow& row) noexcept {
    if (!row.band_bound) return row.min_context;
    if (!row.band_evidence.lower_edge_unproven) return band_edge_timed(row) ? row.min_context : 0;
    std::uint64_t first = 0;
    for (const auto tokens : row.band_evidence.timed)
        if (tokens != 0 && tokens >= row.min_context && tokens <= row.max_context && (first == 0 || tokens < first))
            first = tokens;
    return first == 0 || row.band_evidence.narrow_to_floor ? first : row.min_context;
}

// Receipts of incumbent grants for cells that ran before the ladder rule without a quality gate of their own.
inline constexpr std::string_view kProvisionalBeforeLadder =
    "provisional cell selected before the ladder rule; the row's source names the qualification in progress";
// An incumbent grant row (LadderRow::incumbent). `value` empty: the tier's cell. `identity`: the declared implementation
// identity of the granted value (LadderRow::identity).
[[nodiscard]] constexpr LadderRow incumbent_cell(std::string_view lever, std::string_view value, Name tier,
                                                 std::string_view receipt, std::string_view identity) noexcept {
    LadderRow row{};
    row.lever = lever;
    row.value = value;
    row.tier = tier;
    row.receipt = receipt;
    row.incumbent = true;
    row.identity = identity;
    return row;
}

[[nodiscard]] constexpr Name tier_below(Name tier) noexcept {
    return tier == Name::turbo ? Name::fast : Name::standard;
}
// Ladder rule for runtime policy (not lever cells): TURBO nests FAST, so every FAST-admitted serving policy (selector
// pricing, depth calibration, schedules) also binds under TURBO; a TURBO run that dropped one serves slower than FAST.
[[nodiscard]] constexpr bool includes_fast(Name tier) noexcept {
    return tier == Name::fast || tier == Name::turbo;
}
[[nodiscard]] constexpr bool valid_ladder_measurement(double speedup, double noise) noexcept {
    return speedup > 0.0 && speedup <= std::numeric_limits<double>::max() && noise >= 0.0 && noise < 1.0;
}
template <class Context, class Lanes>
[[nodiscard]] constexpr bool ladder_band(Context context, Context min_context, Context max_context,
                                         Lanes lanes, Lanes min_lanes, Lanes max_lanes) noexcept {
    return min_context > 0 && min_lanes > 0 && context >= min_context && context <= max_context &&
           lanes >= min_lanes && lanes <= max_lanes;
}
// Strictly faster than the tier below beyond the noise margin (a zero or unmeasured speedup never is).
[[nodiscard]] constexpr bool ladder_gain(double speedup, double noise) noexcept {
    return valid_ladder_measurement(speedup, noise) && speedup > 1.0 + noise;
}
[[nodiscard]] constexpr bool ladder_names(const LadderRow& row, std::string_view lever, std::string_view value,
                                          Name tier) noexcept {
    return row.lever == lever && (row.value.empty() || row.value == value) && row.tier == tier;
}
// The key a timing receipt must equal to decide one cell in one regime. `reference` is the complete ordinary key
// (LadderArms::over()); `joint` / `joint_scope` the complete paired key. Empty reference or incomplete scope: no
// receipt matches. `identity` is the declared implementation identity of `value` (Lever::identity): an incumbent grant
// keeps the cell only for exactly that identity (LadderRow::identity); empty: no grant applies.
struct ReceiptKey {
    std::string_view lever, value;
    Name tier = Name::fast;
    const Regime* regime = nullptr;
    std::string_view reference{};
    std::string_view joint{};
    const JointLadderScope* joint_scope = nullptr;
    std::string_view identity{};
    // The same key over the promotion execution (LadderArms::promotion_over()): what a sealed promotion row must equal.
    std::string_view promotion_reference{};
};
// The capture records one actual execution. Prompt length and lane count are the measured band coordinates.
// A prompt-sized prefill binds both capacities to the prompt coordinate. Fixed capacities and the prefill chunk,
// pack and route are part of the equality check.
inline constexpr std::string_view kLadderArmVersion = "ladder-arm/v4";

struct BandReference {
    std::string_view product, capacity, remainder;
    std::uint64_t prompt = 0, lanes = 0;
};

[[nodiscard]] constexpr std::uint64_t band_coordinate(std::string_view number) noexcept {
    std::uint64_t value = 0;
    for (const char digit : number) {
        if (digit < '0' || digit > '9') return 0;
        const auto units = static_cast<std::uint64_t>(digit - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - units) / 10) return 0;
        value = value * 10 + units;
    }
    return value;
}

[[nodiscard]] constexpr BandReference band_reference(std::string_view key) noexcept {
    if (!key.starts_with(kLadderArmVersion) || !key.substr(kLadderArmVersion.size()).starts_with(";exec/v1 backend="))
        return {};
    const auto execution_end = key.find(';', key.find(';') + 1);
    const auto prompt = key.find(" prompt=");
    if (execution_end == key.npos || prompt >= execution_end) return {};
    const auto context = key.find(" context=", prompt + 8);
    if (context >= execution_end) return {};
    const auto lanes = key.find(" lanes=", context + 9);
    if (lanes >= execution_end) return {};
    const auto chunk = key.find(" chunk=", lanes + 7);
    if (chunk >= execution_end) return {};
    return {key.substr(0, prompt), key.substr(context, lanes - context), key.substr(chunk),
            band_coordinate(key.substr(prompt + 8, context - prompt - 8)),
            band_coordinate(key.substr(lanes + 7, chunk - lanes - 7))};
}

[[nodiscard]] constexpr bool ladder_covers_band(const LadderRow& row, const Regime& regime) noexcept {
    if (regime.resident_cohort && (row.serial_only || row.min_lanes != 1U)) return false;
    return row.phase == regime.phase && !row.device.empty() && row.device == regime.device &&
        ladder_band(regime.context, ladder_min_context(row), row.max_context, regime.lanes, row.min_lanes, row.max_lanes);
}

// A recaptured band uses measured admission by default in its declared regime. Historical
// grants and synthetic references remain available elsewhere while those bands await capture.
[[nodiscard]] constexpr bool recaptured_band(std::span<const LadderRow> rows, const ReceiptKey& key) noexcept {
    return key.regime != nullptr && key.joint.empty() && std::any_of(rows.begin(), rows.end(), [&](const LadderRow& row) {
        return !row.promotion.empty() && ladder_names(row, key.lever, key.value, key.tier) &&
            ladder_covers_band(row, *key.regime);
    });
}

// Execution-key entries of retired levers (off when the receipt was sealed, so the execution is unchanged). A sealed
// or ordinary recorded key keeps its literal spelling; the comparison skips these entries.
inline constexpr std::array<std::string_view, 2> kRetiredExecutionEntries{
    ",inkling2-mini-lowbit-turbo@1=0{v1}",  // STRIX_INK_LOWBIT_TURBO, retired 12-05
    ",kda_state16=0{v1}",                   // STRIX_GLM_PF_KDA_STATE16, never executed (no consumer), retired 12-11
};

[[nodiscard]] constexpr bool remainder_matches(std::string_view recorded, std::string_view actual) noexcept {
    if (recorded == actual) return true;
    for (const auto entry : kRetiredExecutionEntries) {
        const auto at = recorded.find(entry);
        if (at == recorded.npos) continue;
        const auto tail = recorded.substr(at + entry.size());
        if (actual.size() == recorded.size() - entry.size() && actual.substr(0, at) == recorded.substr(0, at) &&
            actual.substr(at) == tail)
            return true;
    }
    return false;
}

[[nodiscard]] constexpr bool promoted_band_matches(const LadderRow& row, const ReceiptKey& key) noexcept {
    const auto recorded = band_reference(row.over);
    const auto actual = band_reference(key.promotion_reference);
    const auto& regime = *key.regime;
    return ladder_band(recorded.prompt, ladder_min_context(row), row.max_context, recorded.lanes,
                       std::uint64_t{row.min_lanes}, std::uint64_t{row.max_lanes}) &&
           actual.prompt == regime.context && actual.lanes == regime.lanes &&
           (recorded.capacity != " context=prompt" || row.phase == Phase::prefill) &&
           recorded.product == actual.product && recorded.capacity == actual.capacity &&
           remainder_matches(recorded.remainder, actual.remainder);
}

[[nodiscard]] constexpr bool startup_scope_matches(const LadderRow& row, const Regime& regime) noexcept {
    return bit_class_member(row.startup_backends, regime.backend) &&
           (row.device.empty() || row.device == regime.startup_device);
}

// All timing receipts name the lever, value and tier. Startup receipts also bind the implementation and startup
// scope. Request-band receipts bind the phase, device class, coordinates and full execution key (ordinary or paired).
// Incumbent grants are handled separately.
[[nodiscard]] constexpr bool ladder_receipt_matches(const LadderRow& row, const ReceiptKey& key) noexcept {
    if (row.incumbent || key.regime == nullptr || row.value.empty() || row.lever != key.lever ||
        row.value != key.value || row.tier != key.tier || row.joint != key.joint)
        return false;
    const auto& regime = *key.regime;
    if (!row.startup_backends.empty())
        return row.identity == key.identity && startup_scope_matches(row, regime);
    if (!ladder_covers_band(row, regime)) return false;
    if (key.joint.empty()) {
        if (row.band_bound && row.identity != key.identity) return false;
        if (!row.promotion.empty())
            return row.band_bound && !regime.promotion_execution.empty() && !key.promotion_reference.empty() &&
                promoted_band_matches(row, key);
        const auto over = row.band_bound && row.over.empty() && !regime.require_measured_receipts
            ? row.compatibility_over : row.over;
        return !key.reference.empty() && !regime.execution.empty() && remainder_matches(over, key.reference);
    }
    return key.joint_scope != nullptr && key.joint_scope->complete() && row.joint_scope == *key.joint_scope;
}

enum class Rung : std::uint8_t { applies, unmeasured, within_noise, slower, incumbent };
[[nodiscard]] constexpr std::string_view rung_name(Rung rung) noexcept {
    return rung == Rung::applies ? "applies" : rung == Rung::unmeasured ? "unmeasured regime"
        : rung == Rung::within_noise ? "within noise" : rung == Rung::slower ? "slower" : "incumbent";
}
// No measurement decides the regime: the only rung --allow-pending may run as a benchmark arm. A measured slower or
// within-noise verdict is never overridden.
[[nodiscard]] constexpr bool rung_unmeasured(Rung rung) noexcept { return rung == Rung::unmeasured; }
// The cell runs in its own tier (a measured gain or an incumbent grant).
[[nodiscard]] constexpr bool rung_runs(Rung rung) noexcept { return rung == Rung::applies || rung == Rung::incumbent; }
struct LadderVerdict {
    Rung rung = Rung::unmeasured;
    const LadderRow* row = nullptr;  // the deciding row: the least favourable matching receipt, or the grant
    Name resolved = Name::standard;  // the tier whose cell the regime runs
};

// The verdict over the receipts matching `key` (ladder_receipt_matches()): applies only when every matching receipt
// shows a gain. With no matching receipt, compatibility mode can keep a historical grant (Rung::incumbent) and
// measured-receipt policy resolves to the tier below. A grant matches the lever, value, tier, receipt and the declared
// implementation identity of the value (ReceiptKey::identity).
[[nodiscard]] constexpr LadderVerdict ladder_verdict(std::span<const LadderRow> rows, const ReceiptKey& key) noexcept {
    const LadderRow* worst = nullptr;
    const LadderRow* grant = nullptr;
    const bool require_recapture = recaptured_band(rows, key);
    const bool allow_grants = !require_recapture && (key.regime == nullptr || !key.regime->require_measured_receipts);
    for (const auto& row : rows) {
        if (row.incumbent) {
            if (allow_grants && !grant && key.joint.empty() && !row.receipt.empty() && !row.identity.empty() &&
                row.identity == key.identity && ladder_names(row, key.lever, key.value, key.tier))
                grant = &row;
            continue;
        }
        if (require_recapture && row.promotion.empty()) continue;
        if (!ladder_receipt_matches(row, key)) continue;
        if (row.receipt.empty() || !valid_ladder_measurement(row.speedup, row.noise))
            return {Rung::unmeasured, nullptr, tier_below(key.tier)};
        if (!worst || row.speedup - row.noise < worst->speedup - worst->noise) worst = &row;
    }
    if (!worst)
        return grant ? LadderVerdict{Rung::incumbent, grant, key.tier}
                     : LadderVerdict{Rung::unmeasured, nullptr, tier_below(key.tier)};
    if (ladder_gain(worst->speedup, worst->noise)) return {Rung::applies, worst, key.tier};
    const bool slower = worst->speedup < 1.0 - worst->noise;
    return {slower ? Rung::slower : Rung::within_noise, worst, tier_below(key.tier)};
}
// The verdict of `value` of `lever` in `tier` for `regime` over `arm`, the complete reference of the execution that runs
// (LadderArms::over(); required: an empty arm matches no timing receipt, so only an incumbent grant can run the cell)
// and `identity` the declared implementation identity of `value` (Lever::identity; only a grant of that identity runs).
// `promotion_arm` is the same key over the promotion execution (LadderArms::promotion_over(); empty: no sealed
// promotion row decides).
[[nodiscard]] constexpr LadderVerdict ladder_judge(std::span<const LadderRow> rows, std::string_view lever,
                                                   std::string_view value, Name tier, const Regime& regime,
                                                   std::string_view arm, std::string_view identity,
                                                   std::string_view promotion_arm = {}) noexcept {
    return ladder_verdict(rows, {lever, value, tier, &regime, arm, {}, nullptr, identity, promotion_arm});
}
// The verdict of a paired cell (LadderRow::joint): only receipts of the same pair with the same complete scope match;
// grants never admit a pair.
[[nodiscard]] constexpr LadderVerdict ladder_judge_pair(std::span<const LadderRow> rows, std::string_view lever,
                                                        std::string_view value, Name tier, const Regime& regime,
                                                        std::string_view joint,
                                                        const JointLadderScope& joint_scope) noexcept {
    if (joint.empty()) return {Rung::unmeasured, nullptr, tier_below(tier)};
    return ladder_verdict(rows, {lever, value, tier, &regime, {}, joint, &joint_scope});
}

// Legacy identity-variant API. These selections are explicit arithmetic levers, not permission for a separate
// serving identity. CLI and HTTP must resolve the same default and selected values for each model/backend/tier.
// A load, slot or cohort-width decision may change the schedule only with a bitwise identity proof.
// The legacy API below still admits an explicit named route (another reduction/grouping order or packed MoE pass): it
// runs only when requested by name ('--identity-variant ID[@VERSION]' or the variant's own option, a model TOML key, a
// serve config) THROUGH resolve(), which admits it on a declared backend under a tier its row admits. EXACT admits only
// a variant that is itself bitwise-defined (deterministic and batch invariant against its named reference) and declared
// as an EXACT identity variant (`exact_identity`). An admitted variant prints "identity <id>@<version>" in the receipt,
// the effective config and the startup line, and enters the rank fingerprint; with none admitted every output stays the
// existing default's, byte for byte. This compatibility rule does not qualify CLI/server equality; divergent defaults
// must be migrated with served A/B evidence. Engines read the decision only through Resolution::selected(id).
struct IdentityVariant {
    std::string_view id;                        // "inkling2-mini-moe-packed"
    unsigned version = 0;                       // bumped when the arithmetic changes; a request may pin "id@version"
    std::string_view changes;                   // what differs from the incumbent identity
    std::string_view reference;                 // what the variant is qualified against
    std::string_view backends;                  // comma list of the backends it is declared for ("hip", "hip,cuda")
    std::array<bool, kProfileColumns> tiers{};  // tiers that may admit it (default, fast, quality, turbo)
    bool exact_identity = false;                // bitwise-defined identity of its own: the only kind EXACT admits
    std::string_view option{};                  // CLI alias of '--identity-variant <id>' (empty: none)
    std::string_view toml_key{};                // model TOML / serve config key that requests it (empty: none)
    std::string_view source{};                  // required qualification receipt
};
inline constexpr std::string_view kIdentityVariantOption = "--identity-variant";

// Declaration rules, checked at compile time by the engine table and again by resolve().
[[nodiscard]] constexpr bool valid_variants(std::span<const IdentityVariant> variants,
                                            std::span<const Lever> levers = {}) {
    for (std::size_t i = 0; i < variants.size(); ++i) {
        const auto& v = variants[i];
        if (v.id.empty() || v.version == 0U || v.changes.empty() || v.reference.empty() || v.backends.empty() ||
            v.source.empty())
            return false;
        if (v.id.find_first_of("@, =") != std::string_view::npos) return false;
        // CLI aliases must not consume existing profile/lever options before their own parser.
        if (!v.option.empty()) {
            if (!v.option.starts_with("--") || v.option.size() == 2U ||
                v.option.find_first_of("@, =\t\r\n") != std::string_view::npos ||
                v.option == "--profile" || v.option == "--allow-pending" || v.option == kIdentityVariantOption ||
                v.option == turbo::kWeightsOption || v.option == turbo::kBitsOption || v.option == turbo::kPackOption ||
                v.option == turbo::kProfilePackOption)
                return false;
            for (const auto& lever : levers) if (v.option == lever.option) return false;
        }
        if (v.toml_key.find_first_of("@, =\t\r\n") != std::string_view::npos) return false;
        if (v.tiers[0] && !v.exact_identity) return false;  // EXACT admits only an exact identity variant
        bool admitted = false;
        for (const bool tier : v.tiers) admitted = admitted || tier;
        if (!admitted) return false;
        for (std::size_t j = 0; j < i; ++j) {
            const auto& w = variants[j];
            if (w.id == v.id || (!v.option.empty() && w.option == v.option) ||
                (!v.toml_key.empty() && w.toml_key == v.toml_key) ||
                v.id == w.option || w.id == v.option || v.id == w.toml_key || w.id == v.toml_key)
                return false;
        }
    }
    return true;
}

// One engine: its receipt tag, the allow-pending variable and the table.
struct Engine {
    std::string_view tag;                   // "deepseek41-pair", "glm-pair", "minimax-pair"
    std::string_view allow_env;             // e.g. STRIX_DS41_PROFILE_ALLOW_PENDING
    std::span<const Lever> table;
    bool quality_rows = false;              // false: 'quality' runs default with one notice
    std::string_view turbo_version{};       // versioned TURBO name ("ds41-turbo-v1"); empty: turbo refused
    turbo::WeightCaps weight_caps{};        // weight sources / widths this build can load under turbo
    std::span<const IdentityVariant> variants{};  // declared identity variants (empty: the incumbent identity only)
    std::span<const LadderRow> ladder{};    // measured regimes of the lossy cells (ladder rule above)
};

// Tier words: exact | fast | turbo; `exact` is the default column (spelled "default" in receipts, kept as an alias).
inline Name parse(std::string_view value) {
    if (value == "default" || value == "exact") return Name::standard;
    if (value == "fast") return Name::fast;
    if (value == "quality") return Name::quality;
    if (value == "turbo") return Name::turbo;
    throw std::invalid_argument("--profile must be exact (default), fast, quality or turbo (got '" + std::string(value) + "')");
}
inline bool is_name(std::string_view value) {
    return value == "default" || value == "exact" || value == "fast" || value == "quality" || value == "turbo";
}
enum class Status { set, explicit_env, explicit_cli, builtin, pending, unqualified, off, provisional };
// Shared column admission; adapters retain asset, route and baseline policies.
inline Status admit_column(bool ready, bool runnable, bool allow_pending, bool provisional = false) {
    if (!ready && !((provisional || allow_pending) && runnable)) return Status::pending;
    return provisional ? Status::provisional : ready ? Status::set : Status::unqualified;
}
inline const char* status_name(Status value) {
    switch (value) {
    case Status::set: return "profile";
    case Status::explicit_env: return "explicit-env";
    case Status::explicit_cli: return "explicit-cli";
    case Status::builtin: return "builtin";
    case Status::pending: return "pending";
    case Status::unqualified: return "unqualified";
    case Status::off: return "off";
    case Status::provisional: return "provisional";
    }
    return "unknown";
}
inline const char* kind_name(Kind value) {
    switch (value) {
    case Kind::exact: return "exact";
    case Kind::bit_changing: return "bit-changing";
    case Kind::pack: return "pack";
    }
    return "unknown";
}

inline std::string json_string(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20U) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                out += buf;
            } else out += c;
        }
    }
    return out + "\"";
}

struct Entry {
    const Lever* lever = nullptr;
    std::string value;   // effective value (explicit, profile or builtin)
    Status status = Status::builtin;
    std::string target;  // pending: the declared target that is not applied
    bool cli_override = false;  // adapter provenance; does not enter the rank fingerprint
    std::string reason;         // adapter admission explanation
    std::string requested{};    // what the profile column or the explicit setting asked for (empty: builtin)
    std::string ladder{};       // effective tier decision for this regime
    bool ladder_lowered = false;  // the ladder ran a lower cell than the column's (its route line is a notice)
    std::string ladder_reference{};  // the reference the deciding timing rows must name (LadderRow::over)
    std::string promotion_reference{};  // the same over the promotion execution (what a sealed promotion row records)
    bool explicit_outside_startup_scope = false;
};

// True when the entry's column (not an explicit setting) asked for a value this regime does not run, or the column
// is pending. A lower ladder tier can supply the same requested value (e.g. TURBO inheriting FAST): its route notice
// remains, but it is not a decline. Resolution::declines() records actual refusals.
[[nodiscard]] inline bool entry_declined(const Entry& entry) {
    if (entry.status == Status::pending) return true;
    return entry.status != Status::explicit_cli && entry.status != Status::explicit_env && !entry.requested.empty() &&
           entry.requested != entry.value;
}
// The reason a declined entry states: its route line, the pending target, the adapter's reason, else the resolver's.
[[nodiscard]] inline std::string entry_decline_reason(const Entry& entry) {
    if (!entry.ladder.empty()) return entry.ladder;
    if (entry.status == Status::pending) return "pending column: " + entry.target + " is not admitted for this tier";
    if (!entry.reason.empty()) return entry.reason;
    return "no ladder row decides this regime for the column's value; the tier below runs";
}

// Adapters with their own app/option schemas bind the same qualification rule to their value columns.
template <class Row>
[[nodiscard]] bool explicit_value_qualified(const Row& lever, std::string_view value, std::string_view off,
                                             std::span<const bool> provisional = {}, std::string_view same_bits = {}) {
    if (lever.kind != decltype(lever.kind)::bit_changing) return true;
    if (value == lever.builtin || (!off.empty() && value == off)) return true;
    const bool in_class = bit_class_member(same_bits, value);
    for (std::size_t c = 0; c < lever.value.size(); ++c)
        if (lever.ready[c] && (provisional.empty() || !provisional[c]) && !lever.value[c].empty() &&
            (value == lever.value[c] || (in_class && bit_class_member(same_bits, lever.value[c]))))
            return true;
    return false;
}

template <class ResolvedEntry>
[[nodiscard]] Status qualification_status(const ResolvedEntry& entry, std::string_view off,
                                           std::span<const bool> provisional = {}, std::string_view same_bits = {}) {
    using EntryStatus = decltype(entry.status);
    if constexpr (requires { EntryStatus::provisional; }) {
        if (entry.status == EntryStatus::provisional) return Status::provisional;
    }
    if constexpr (requires { entry.explicit_outside_startup_scope; }) {
        if (entry.explicit_outside_startup_scope) return Status::unqualified;
    }
    if (entry.status == EntryStatus::unqualified ||
        ((entry.status == EntryStatus::explicit_cli || entry.status == EntryStatus::explicit_env) &&
         !explicit_value_qualified(*entry.lever, entry.value, off, provisional, same_bits)))
        return Status::unqualified;
    return Status::builtin;
}

[[nodiscard]] inline Status qualification_status(const Entry& entry) {
    return qualification_status(entry, entry.lever->off, entry.lever->provisional, entry.lever->same_bits);
}

template <class ResolvedEntry, class StatusOf>
[[nodiscard]] std::string qualification_summary(const std::vector<ResolvedEntry>& entries, StatusOf status_of) {
    std::string provisional, unqualified;
    for (const auto& entry : entries) {
        const auto status = status_of(entry);
        auto* rows = status == Status::provisional ? &provisional : status == Status::unqualified ? &unqualified : nullptr;
        if (rows != nullptr) *rows += (rows->empty() ? "" : ",") + std::string(entry.lever->name);
    }
    std::string out;
    if (!provisional.empty()) out = "qualification in progress: " + provisional;
    if (!unqualified.empty()) out += (out.empty() ? "" : "; ") + std::string("unqualified: ") + unqualified;
    return out.empty() ? "qualified" : out;
}

[[nodiscard]] inline std::string qualification_summary(const std::vector<Entry>& entries) {
    return qualification_summary(entries, [](const Entry& entry) { return qualification_status(entry); });
}

struct Inputs;
struct Resolution;
inline Resolution resolve(const Engine&, const Inputs&);

struct Resolution {
    const Engine* engine = nullptr;
    Name profile = Name::standard;
    bool allow_pending = false;
    std::vector<Entry> entries;
    turbo::Weights weights{};             // weight toggle (native outside turbo)
    // Bit-changing switches outside the lever table that the engine applied and can attest ("name=value"). The tier
    // notice names them and then never claims the exact column.
    std::vector<std::string> engine_overrides;
    // The regime resolve() decided in (decline_regime spelling), and the declines the adapter recorded after the
    // resolver (load, memory, conflict, backend: decline()). Neither enters the fingerprint.
    std::string decision_regime{};
    std::vector<Decline> adapter_declines{};
    bool projected_quality = false;  // receipt provenance only, outside the numerical fingerprint
    ProfileContract::Depth depth = ProfileContract::Depth::none;
    // Every lever this run asked for and does not run, in table order then adapter order (strix/profile/decline.hpp):
    // a ladder row that lowered the column in this regime, a pending column, and each decline() the adapter recorded.
    // The receipt (json "declined", describe, receipt_lines) states exactly these.
    [[nodiscard]] std::vector<Decline> declines() const {
        std::vector<Decline> out;
        for (const auto& entry : entries)
            if (entry_declined(entry))
                out.push_back({std::string(entry.lever->name),
                               entry.status == Status::pending ? entry.target : entry.requested, entry.value,
                               DeclineOrigin::resolver, decision_regime, entry_decline_reason(entry)});
        out.insert(out.end(), adapter_declines.begin(), adapter_declines.end());
        return out;
    }
    // Records a decline decided after the resolver (an empty regime takes the resolution's): writes its line to `out`,
    // adds it to the process log and to this receipt.
    void decline(Decline row, std::ostream& out) {
        if (row.regime.empty()) row.regime = decision_regime;
        add_decline(row);
        record_decline(std::move(row), out);
    }
    [[nodiscard]] std::vector<std::string> decline_lines() const {
        std::vector<std::string> out;
        for (const auto& row : declines()) out.push_back(decline_line(row));
        return out;
    }
    // Pure resolution can be inspected before startup commits to a route.
    void add_decline(Decline row) {
        if (row.regime.empty()) row.regime = decision_regime;
        require_recordable(row);
        if (std::find(adapter_declines.begin(), adapter_declines.end(), row) == adapter_declines.end())
            adapter_declines.push_back(std::move(row));
    }
    void publish_declines(std::ostream& out) const {
        for (auto& row : declines()) record_decline(std::move(row), out);
    }
    [[nodiscard]] std::string declined_levers_json() const { return declines_json(declines()); }
    // Identity variants resolve() admitted, in declaration order; each points into engine->variants.
    [[nodiscard]] const std::vector<const IdentityVariant*>& identity_variants() const {
        if (!admitted_.empty() && (engine != admitted_engine_ || profile != admitted_profile_))
            throw std::logic_error("the resolution was changed after admission (admitted for " +
                                   std::string(admitted_engine_->tag) + " --profile " +
                                   std::string(admitted_profile_ == Name::standard ? "exact" : name(admitted_profile_)) +
                                   ")");
        return admitted_;
    }

    [[nodiscard]] bool incumbent_identity() const { return identity_variants().empty(); }
    // True when the declared variant `id` was requested and admitted. An id the engine does not declare is a defect of
    // the caller (a route switch with no declaration), never a quiet false; so is a resolution whose engine or tier
    // was changed after admission (the admitted set belongs to the engine and the tier resolve() checked).
    [[nodiscard]] bool selected(std::string_view id) const {
        const auto& variants = identity_variants();
        const IdentityVariant* declared = nullptr;
        if (engine != nullptr)
            for (const auto& variant : engine->variants) if (variant.id == id) declared = &variant;
        if (declared == nullptr)
            throw std::logic_error("identity variant '" + std::string(id) + "' is not declared by " +
                                   (engine != nullptr ? std::string(engine->tag) : std::string("an unresolved profile")));
        for (const auto* variant : variants) if (variant == declared) return true;
        return false;
    }
    // "identity incumbent" or "identity <id>@<version>[ <id>@<version>...]": the startup line's identity field.
    [[nodiscard]] std::string identity() const {
        const auto& variants = identity_variants();
        if (variants.empty()) return "identity incumbent";
        std::string out = "identity";
        for (const auto* variant : variants)
            out += ' ' + std::string(variant->id) + '@' + std::to_string(variant->version);
        return out;
    }

    [[nodiscard]] bool is_turbo() const { return profile == Name::turbo; }
    // Versioned product name: the turbo name under turbo, else the profile name.
    [[nodiscard]] std::string versioned() const {
        return is_turbo() ? std::string(engine->turbo_version) : std::string(name(profile));
    }
    // Namespace the cache-key builders append (empty outside turbo: legacy namespaces unchanged).
    [[nodiscard]] std::string cache_namespace() const {
        return is_turbo() ? turbo::cache_namespace(engine->turbo_version, fingerprint(), weights.identity()) : std::string();
    }

    [[nodiscard]] const Entry* find(std::string_view key) const {
        for (const auto& entry : entries) if (entry.lever->name == key) return &entry;
        return nullptr;
    }
    [[nodiscard]] Name base_profile() const { return quality_fallback() ? Name::standard : profile; }
    [[nodiscard]] ProfileContract contract() const {
        return {projected_quality ? Name::quality : profile, base_profile(),
                projected_quality && depth == ProfileContract::Depth::none ? ProfileContract::Depth::native : depth};
    }
    [[nodiscard]] bool quality_fallback() const { return profile == Name::quality && !engine->quality_rows; }
    // True when the profile column changed at least one lever (set, provisional or unqualified); false when every lever
    // is builtin, pending, off or explicit. Display only: not part of the fingerprint.
    [[nodiscard]] bool profile_applied() const {
        for (const auto& entry : entries)
            if (entry.status == Status::set || entry.status == Status::provisional || entry.status == Status::unqualified)
                return true;
        return false;
    }
    // An explicit setting (CLI or environment) of a bit-changing lever keeps the run qualified only when its value is
    // the builtin, the lever's off value, or the value of a column the table marks ready and not provisional (or a
    // member of that value's same_bits class): the table's qualification data, one rule for every engine.
    [[nodiscard]] static bool explicit_value_qualified(const Entry& entry) {
        const Lever& lever = *entry.lever;
        return ::strix::profile::explicit_value_qualified(lever, entry.value, lever.off, lever.provisional, lever.same_bits);
    }
    // "qualified"; else "qualification in progress: <rows>" for provisional columns and/or "unqualified: <rows>"
    // when --allow-pending ran pending columns or an explicit setting chose a bit-changing value no qualified column
    // has, separated by "; ".
    [[nodiscard]] std::string qualification() const {
        return qualification_summary(entries);
    }
    // One stderr line per pending, provisional or unqualified row (and the quality fallback note).
    [[nodiscard]] std::vector<std::string> notices() const {
        std::vector<std::string> out;
        const std::string head = std::string(engine->tag) + " profile " + name(profile) + ": ";
        if (quality_fallback() && depth == ProfileContract::Depth::none) out.push_back(head + "no quality rows for this model, using default");
        if (!weights.honoured()) out.push_back(head + weights.describe().substr(0, weights.describe().size() - 1U));
        for (const auto& entry : entries) if (entry.ladder_lowered) out.push_back(entry.ladder);
        for (const auto& entry : entries) if (entry.status == Status::provisional)
            out.push_back(head + std::string(entry.lever->name) + "=" + entry.value + " is bit-changing; qualification in progress");
        for (const auto& entry : entries) if (entry.status == Status::pending)
            out.push_back(head + std::string(entry.lever->name) + " pending " + entry.target + " (" + entry.value + " runs)");
        for (const auto& entry : entries) if (entry.status == Status::unqualified)
            out.push_back(head + std::string(entry.lever->name) + "=" + entry.value + " UNQUALIFIED (--allow-pending, benchmarks only)");
        return out;
    }
    // {"profile":...,"engine":...,"qualification":...,"levers":{...},"pending":[...],"unqualified":[...],"provisional":[...]}
    [[nodiscard]] std::string json() const {
        const auto& variants = identity_variants();
        std::string levers, pending, unqualified, provisional;
        for (const auto& entry : entries) {
            const auto& lever = *entry.lever;
            if (!levers.empty()) levers += ',';
            levers += json_string(lever.name) + ":{\"value\":" + json_string(entry.value) +
                ",\"status\":" + json_string(status_name(entry.status)) +
                ",\"switch\":" + json_string(lever.env.empty() ? lever.option : lever.env) +
                ",\"kind\":" + json_string(kind_name(lever.kind)) +
                ",\"source\":" + json_string(lever.source);
            if (!entry.ladder.empty()) levers += ",\"ladder\":" + json_string(entry.ladder);
            // The promotion key of this cell (tools/strix-gate/promote.py reads it into the manifest draft).
            if (!entry.promotion_reference.empty())
                levers += ",\"promotion_reference\":" + json_string(entry.promotion_reference);
            levers += "}";
            if (entry.status == Status::pending) {
                if (!pending.empty()) pending += ',';
                pending += "{\"lever\":" + json_string(lever.name) + ",\"target\":" + json_string(entry.target) +
                    ",\"runs\":" + json_string(entry.value) + "}";
            }
            if (qualification_status(entry) == Status::unqualified) {
                if (!unqualified.empty()) unqualified += ',';
                unqualified += json_string(lever.name);
            }
            if (entry.status == Status::provisional) {
                if (!provisional.empty()) provisional += ',';
                provisional += json_string(lever.name);
            }
        }
        std::string out = "{\"profile\":" + json_string(name(profile)) + ",\"engine\":" + json_string(engine->tag) +
            ",\"qualification\":" + json_string(qualification());
        if (is_turbo())
            out += ",\"turbo\":{\"version\":" + json_string(engine->turbo_version) +
                ",\"weights_requested\":" + json_string(weights.requested_text()) +
                ",\"weights\":" + json_string(weights.identity()) + ",\"weights_origin\":" + json_string(weights.origin) +
                ",\"weights_reason\":" + json_string(weights.reason) +
                ",\"cache_namespace\":" + json_string(cache_namespace()) + "}";
        if (contract().reports_quality()) out += contract().fields();
        if (quality_fallback() && depth == ProfileContract::Depth::none) out += ",\"note\":\"quality: no quality rows for this model, using default\"";
        if (!variants.empty()) {  // absent for the incumbent identity: legacy JSON unchanged
            out += ",\"identity\":[";
            for (std::size_t i = 0; i < variants.size(); ++i) {
                const auto& variant = *variants[i];
                out += std::string(i == 0U ? "" : ",") + "{\"id\":" + json_string(variant.id) +
                    ",\"version\":" + std::to_string(variant.version) +
                    ",\"exact_identity\":" + (variant.exact_identity ? "true" : "false") +
                    ",\"reference\":" + json_string(variant.reference) + ",\"changes\":" + json_string(variant.changes) +
                    ",\"source\":" + json_string(variant.source) + "}";
            }
            out += "]";
        }
        if (const auto rows = declines(); !rows.empty()) {
            const auto list = declines_json(rows);
            out += ",\"declined_levers\":" + list + ",\"declined\":" + list;
        }
        return out + ",\"levers\":{" + levers + "},\"pending\":[" + pending + "],\"unqualified\":[" + unqualified +
            "],\"provisional\":[" + provisional + "]}";
    }
    // Tier word as the CLI spells it (exact | fast | quality | turbo).
    [[nodiscard]] const char* word() const { return profile == Name::standard ? "exact" : name(profile); }
    // The one summary line every engine prints: "profile <word> levers <name=value ...|none>". It lists each lever
    // whose effective value differs from this build's builtin (profile column or explicit setting), in table order.
    [[nodiscard]] std::string summary() const {
        std::string out = std::string("profile ") + word() + " levers";
        bool any = false;
        for (const auto& entry : entries) {
            if (entry.value == entry.lever->builtin) continue;
            out += ' ' + std::string(entry.lever->name) + '=' + entry.value;
            any = true;
        }
        return any ? out : out + " none";
    }
    // A requested FAST or TURBO tier that applied no QUALIFIED lever is never left silent: one line states the count
    // (0 levers qualified on this device) and what runs instead. Levers that ran anyway (an unqualified or provisional
    // column row under --allow-pending, or an explicit CLI / environment value that differs from the builtin) are named
    // as overrides and the line then does not claim the exact column. Empty for exact/quality or when at least one
    // profile row is qualified. Kept out of notices() so the per-row notice contract is unchanged.
    [[nodiscard]] std::string tier_notice() const {
        const auto& variants = identity_variants();
        if (profile != Name::fast && profile != Name::turbo) return {};
        std::size_t pending = 0, qualified = 0;
        std::string overrides;
        for (const auto& entry : entries) {
            pending += entry.status == Status::pending ? 1U : 0U;
            qualified += entry.status == Status::set ? 1U : 0U;
            const bool ran_anyway = entry.status == Status::provisional || entry.status == Status::unqualified;
            const bool explicit_value = (entry.status == Status::explicit_cli || entry.status == Status::explicit_env) &&
                                        entry.value != entry.lever->builtin;
            if (ran_anyway || explicit_value)
                overrides += (overrides.empty() ? "" : ",") + std::string(entry.lever->name) + '=' + entry.value;
        }
        if (qualified != 0U) return {};
        for (const auto& extra : engine_overrides) overrides += (overrides.empty() ? "" : ",") + extra;
        for (const auto* variant : variants)  // an admitted variant never runs "the exact column"
            overrides += (overrides.empty() ? "identity " : ",identity ") + std::string(variant->id) + '@' +
                std::to_string(variant->version);
        // TURBO may change weight representation even when its speed-lever column is empty.
        // Never describe a low-bit run as identical to the native-weight EXACT column.
        const bool nonnative_weights = is_turbo() && weights.effective != turbo::Source::native;
        std::string run_description;
        if (!overrides.empty()) {
            run_description = "runs with unqualified or explicit overrides (" + overrides + "), not the exact column";
            if (nonnative_weights) run_description += "; uses " + weights.identity() + " weights";
        } else {
            run_description = nonnative_weights ? "uses " + weights.identity() + " weights (not the exact column)"
                                                : "runs the exact column";
        }
        std::string out = std::string(engine->tag) + " profile " + word() + ": " +
            (profile == Name::fast ? "FAST" : "TURBO") + " requested, 0 levers qualified on this device; " + run_description;
        if (pending != 0U) out += " (" + std::to_string(pending) + " pending)";
        return out;
    }
    // Receipt lines in print order: summary, then the tier notice when there is one.
    [[nodiscard]] std::vector<std::string> receipt_lines() const {
        std::vector<std::string> out{summary()};
        if (contract().reports_quality()) out.push_back(contract().receipt_line());
        if (auto notice = tier_notice(); !notice.empty()) out.push_back(std::move(notice));
        if (!incumbent_identity()) out.push_back(identity());  // the incumbent's receipt lines are unchanged
        for (auto& line : decline_lines()) out.push_back(std::move(line));
        return out;
    }
    // Line form for line-oriented --print-effective-config outputs (appended after the engine's own lines).
    [[nodiscard]] std::string describe() const {
        const auto& variants = identity_variants();
        std::string out = std::string("profile ") + name(profile) + "\nprofile qualification " + qualification() + "\n";
        if (contract().reports_quality()) out += contract().receipt_line() + "\n";
        if (quality_fallback() && depth == ProfileContract::Depth::none) out += "profile note quality: no quality rows for this model, using default\n";
        if (is_turbo())
            out += "profile version " + versioned() + "\n" + weights.describe() + "turbo cache namespace " + cache_namespace() + "\n";
        for (const auto& entry : entries) {
            const auto& lever = *entry.lever;
            out += "profile lever " + std::string(lever.name) + " " + entry.value + " (" + status_name(entry.status) + ", " +
                kind_name(lever.kind) + ", " + std::string(lever.env.empty() ? lever.option : lever.env) + ")";
            if (entry.status == Status::pending) out += " pending " + entry.target;
            if (is_turbo() && !entry.requested.empty() && entry.requested != entry.value)
                out += " requested " + entry.requested;
            if (is_turbo() && !entry.reason.empty()) out += " reason " + entry.reason;
            out += "\n";
            if (!entry.ladder.empty()) out += entry.ladder + "\n";
        }
        for (const auto* variant : variants)
            out += "identity " + std::string(variant->id) + '@' + std::to_string(variant->version) + " (" +
                (variant->exact_identity ? "exact identity" : "bit-changing") + "; reference " +
                std::string(variant->reference) + "; changes " + std::string(variant->changes) + ")\n";
        for (const auto& line : decline_lines()) out += line + "\n";
        return out;
    }
    // FNV-1a 64 of what the ranks of a pair must share: the profile name, the qualification and every lever's
    // effective value (not how it was set: an explicit value equal to the profile's is the same run).
    [[nodiscard]] std::uint64_t fingerprint() const {
        const auto& variants = identity_variants();
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&h](std::string_view s) {
            h = host_fnv::byte(host_fnv::text(s, h), 0xFFU);  // preserve legacy seed and separator
        };
        mix(name(profile));
        mix(qualification());
        if (is_turbo()) {  // the versioned name and the weight identity: never equal to a non-turbo run
            mix(engine->turbo_version);
            mix(weights.identity());
        }
        for (const auto& entry : entries) {
            if (entry.lever->omit_builtin_fingerprint && entry.value == entry.lever->builtin) continue;
            mix(entry.lever->name);
            mix(entry.value);
        }
        for (const auto* variant : variants) {  // nothing mixed for the incumbent: legacy fingerprints unchanged
            mix("identity");
            mix(variant->id);
            mix(std::to_string(variant->version));
        }
        return h;
    }

private:
    friend Resolution resolve(const Engine&, const Inputs&);
    static std::vector<const IdentityVariant*> resolve_variants(const Engine&, const Inputs&, const Resolution&);
    std::vector<const IdentityVariant*> admitted_;  // written only by resolve()
    const Engine* admitted_engine_ = nullptr;       // the engine and tier the set was admitted for
    Name admitted_profile_ = Name::standard;
};

// Rank agreement: both ranks of a pair must run the same resolved profile (a bit-changing row on one rank only
// desynchronizes the exchanges). `exchange` swaps 32 host bytes with the peer (the app's control channel, both ranks
// at the same point of the startup); a mismatch throws, naming both profiles.
using HostExchange = std::function<void(std::span<const std::byte>, std::span<std::byte>)>;
inline void check_peer(const Resolution& resolution, const HostExchange& exchange) {
    struct Hello {
        std::uint32_t magic = 0x31465250U;  // "PRF1"
        std::uint32_t reserved = 0;
        std::uint64_t fingerprint = 0;
        char profile[16] = {};
    };
    static_assert(sizeof(Hello) == 32U);
    Hello mine, peer;
    mine.fingerprint = resolution.fingerprint();
    std::snprintf(mine.profile, sizeof mine.profile, "%s", name(resolution.profile));
    std::array<std::byte, sizeof(Hello)> out{}, in{};
    std::memcpy(out.data(), &mine, sizeof mine);
    exchange(out, in);
    std::memcpy(&peer, in.data(), sizeof peer);
    peer.profile[sizeof peer.profile - 1U] = '\0';
    if (peer.magic != mine.magic)
        throw std::runtime_error("product profile check: the peer did not send its profile (different engine build?)");
    if (peer.fingerprint != mine.fingerprint) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%016llx vs %016llx", static_cast<unsigned long long>(mine.fingerprint),
                      static_cast<unsigned long long>(peer.fingerprint));
        throw std::runtime_error(std::string("product profile differs between the ranks: this rank '") + name(resolution.profile) +
            "' (" + resolution.qualification() + "), peer '" + peer.profile + "' (fingerprint " + buf +
            "); run both ranks with the same --profile, --allow-pending and lever switches");
    }
}

using Lookup = std::function<const char*(const char*)>;
inline const char* environment(const Lookup& env, std::string_view key);

// Shared defaults row; adapters retain application-specific admission and exports.
enum class DefaultEvidence { unspecified, incumbent, policy, pending };
struct DefaultItem {
    const char* name;
    const char* env;
    const char* on;
    const char* off;
    const char* receipt;
    bool app_sets = true;
    bool in_baseline = true;
    DefaultEvidence evidence = DefaultEvidence::unspecified;
};
enum class DefaultSource { on, baseline, env, cli };
struct DefaultValue {
    std::string value;
    DefaultSource source = DefaultSource::on;
};
inline DefaultValue resolve_default(const DefaultItem& row, bool baseline, const Lookup& env,
                                    std::optional<std::string_view> cli = std::nullopt) {
    if (cli) return {std::string(*cli), DefaultSource::cli};
    if (const char* value = environment(env, row.env))
        return {value, DefaultSource::env};
    if (baseline && row.in_baseline) return {row.off, DefaultSource::baseline};
    return {row.on, DefaultSource::on};
}
template <class Visit>
void for_each_default(std::span<const DefaultItem> rows, bool baseline, const Lookup& env, Visit&& visit) {
    for (const auto& row : rows) visit(row, resolve_default(row, baseline, env));
}
using Pairs = std::vector<std::pair<std::string, std::string>>;
// Where an identity-variant request came from (receipt provenance only: every origin is admitted by the same rule).
enum class VariantOrigin { cli, toml, serve };
struct VariantRequest {
    std::string id;        // declared id (request_variant canonicalizes aliases)
    unsigned version = 0;  // 0: any; else must equal the declared version
    VariantOrigin origin = VariantOrigin::cli;
};

struct Inputs {
    std::optional<Name> profile;  // --profile; none: default
    Pairs cli;                    // levers set by their own CLI option: {lever name, value}
    Lookup env;                   // environment lookup; empty: the process environment
    bool allow_pending = false;   // --allow-pending
    turbo::WeightsRequest weights{};  // --turbo-weights / --turbo-weight-bits / --turbo-weights-pack
    Regime regime{};
    std::vector<VariantRequest> variants{};  // explicit identity-variant requests (request_variant)
    std::string backend{};        // backend the run resolves to ("hip", "cuda"); required when a variant is requested
    std::string startup_device{}; // actual architecture, when bound before selecting resident images
};

// Records an explicit identity-variant request: `token` is "id" or "id@version" from any origin, the variant's option
// (cli) or its TOML key (toml). Every entry point (app CLI, take_options, server launcher, model TOML) goes through
// this one function, so the same request selects the same variant everywhere. An undeclared token is refused here.
inline void request_variant(const Engine& engine, Inputs& inputs, std::string_view token, VariantOrigin origin) {
    if (!valid_variants(engine.variants, engine.table))
        throw std::logic_error(std::string(engine.tag) + ": malformed identity variant declaration");
    std::string_view id = token;
    unsigned version = 0;
    if (const auto at = token.find('@'); at != std::string_view::npos) {
        id = token.substr(0, at);
        const auto digits = token.substr(at + 1U);
        for (const char c : digits) {
            if (c < '0' || c > '9' || version > 100000U)
                throw std::invalid_argument(std::string(engine.tag) + ": bad identity variant version in '" +
                                            std::string(token) + "'");
            version = version * 10U + static_cast<unsigned>(c - '0');
        }
        if (digits.empty() || version == 0U)
            throw std::invalid_argument(std::string(engine.tag) + ": bad identity variant version in '" +
                                        std::string(token) + "'");
    }
    const IdentityVariant* match = nullptr;
    for (const auto& variant : engine.variants)
        if (variant.id == id || (origin == VariantOrigin::cli && !variant.option.empty() && variant.option == id) ||
            (origin == VariantOrigin::toml && !variant.toml_key.empty() && variant.toml_key == id))
            match = &variant;
    if (match == nullptr) {
        std::string declared;
        for (const auto& variant : engine.variants)
            declared += (declared.empty() ? "" : ", ") + std::string(variant.id) + '@' + std::to_string(variant.version);
        throw std::invalid_argument(std::string(engine.tag) + ": unknown identity variant '" + std::string(token) +
                                    "' (declared: " + (declared.empty() ? "none" : declared) + ")");
    }
    inputs.variants.push_back({std::string(match->id), version, origin});
}

inline const char* environment(const Lookup& env, std::string_view key) {
    const std::string k(key);
    if (env) return env(k.c_str());
    return envcfg::lookup_unrecorded(k.c_str());
}

inline constexpr char kPresetEnv[] = "STRIX_INTERNAL_MODEL_PRESET";
inline constexpr char kStrictReceiptsEnv[] = "STRIX_PROFILE_STRICT_RECEIPTS";

[[nodiscard]] inline Regime measured_receipt_regime(Regime regime, const Lookup& env) {
    const auto* value = environment(env, kStrictReceiptsEnv);
    regime.require_measured_receipts |= value && std::string_view(value) == "1";
    return regime;
}

// Model presets automatically admit qualified cells. Provisional experiments require an explicit opt-in, except a
// provisional column a matching startup-scope row admits (resolve(): startup_admitted_column).
inline Status admit_profile_column(bool ready, bool runnable, bool allow_pending, bool provisional,
                                   bool preset) {
    if (preset && !allow_pending && provisional) return Status::pending;
    return admit_column(ready, runnable, allow_pending, provisional);
}

inline bool projected_quality_preset() {
    const char* value = environment({}, kPresetEnv);
    return value && std::string_view(value) == "quality";
}

inline bool model_preset() {
    const char* value = environment({}, kPresetEnv);
    return value && (std::string_view(value) == "1" || std::string_view(value) == "quality");
}

// The statuses the profile itself applies (an explicit setting is the app's own).
inline bool applied(Status status) {
    return status == Status::set || status == Status::unqualified || status == Status::provisional;
}

// Column readiness is supplied by the adapter (including asset and quality qualification).
template <class Row>
[[nodiscard]] inline Status column_admission(const Row& lever, unsigned column, bool allow_pending, bool preset) {
    if constexpr (requires { lever.decode_width; }) {
        const auto* band = lever.decode_width;
        const auto value = lever.value[column];
        if (band && !value.empty() && value != lever.builtin && (!band->qualified || value != band->image))
            return Status::pending;
    }
    bool provisional = false;
    if constexpr (requires { lever.provisional[column]; }) provisional = lever.provisional[column];
    return admit_profile_column(lever.ready[column], lever.runnable[column], allow_pending, provisional, preset);
}

struct LadderCell {
    std::string_view value;
    Name tier = Name::standard;
    std::string route;
    bool benchmark = false;
    std::string reference{};  // LadderArms::over() of the highest judged step (what its timing rows must name)
    bool measured = false;    // a timing row decided the cell (applies, slower or within noise)
    // The lever's judged value has band rows and the regime lies outside every one of them: the cell keeps the tier
    // below by design (a decided out-of-band state, not a pending qualification). Adapters may report it as builtin.
    bool out_of_band = false;
    // LadderArms::promotion_over() of the same step (the key a sealed promotion row of this cell records; empty: the
    // regime has no promotion execution).
    std::string promotion_reference{};
};

// Version of the reference spelling (LadderRow::over). Bumped when the spelling rule changes, so a receipt written
// under another rule never matches.

// The effective executions of a regime (ladder_arms()): the cell every lever of the table runs in EXACT, FAST and
// TURBO, in table order (builtin values, exact schedule levers and explicit settings included), the incumbent value
// of every lever per tier, and the execution outside the table (Regime::execution).
struct LadderArms {
    std::string execution;
    std::string promotion_execution;  // Regime::promotion_execution (empty: no promotion key)
    std::vector<std::string> levers;                    // table order
    std::vector<Identities> identities;                 // Lever::identity per lever (table order)
    std::array<std::vector<std::string>, 3> values;     // standard, fast, turbo; values[t][i] = what lever i runs in t
    std::array<std::vector<std::string>, 3> incumbent;  // what lever i runs in t without any ordinary timing row
    std::array<std::vector<LadderCell>, 3> cells;       // the resolved cell of lever i in t
    std::vector<std::string> omitted_builtins;          // opt-in rows with an identical incumbent

    [[nodiscard]] static constexpr std::size_t slot(Name tier) noexcept {
        return tier == Name::turbo ? 2U : tier == Name::fast ? 1U : 0U;
    }
    [[nodiscard]] std::size_t index(std::string_view lever) const {
        for (std::size_t i = 0; i < levers.size(); ++i)
            if (levers[i] == lever) return i;
        return levers.size();
    }
    // "lever=value{identity}" with the identity the row declares for that value; false (nothing appended) when the
    // row declares none (an explicit alternative the table does not identify): the arm is not completely identified.
    [[nodiscard]] bool spell(std::string& out, std::size_t i, std::string_view value) const {
        const auto identity = declared_identity(identities[i], value);
        if (!identity_token(identity)) return false;
        out.append(levers[i]).append("=").append(value).append("{").append(identity).append("}");
        return true;
    }
    // True when lever i at `value` is a dormant additive row left out of ladder keys.
    [[nodiscard]] bool omitted(std::size_t i, std::string_view value) const noexcept {
        return i < omitted_builtins.size() && !omitted_builtins[i].empty() && omitted_builtins[i] == value;
    }
    [[nodiscard]] bool spell_state(std::string& out, std::size_t i, std::string_view value, bool& first,
                                   bool omit_builtin = true) const {
        if (omit_builtin && omitted(i, value)) return true;
        if (!first) out.append(",");
        first = false;
        return spell(out, i, value);
    }
    // The complete key of an ordinary receipt of `candidate` for `lever` in `tier` (LadderRow::over):
    // kLadderArmVersion; the execution outside the table (Regime::execution); then every lever of the table in table
    // order with its declared identity: the levers before `lever` at the value they run in `tier`, `lever` at its
    // resolved cell of the tier below, every later lever at its incumbent value in `tier` (incumbent grants, exact
    // schedules and explicit settings included, no timing receipt); then "candidate=" and the candidate with its
    // identity. Dormant additive levers are omitted, except for the candidate's own denominator entry.
    // A timed change therefore extends the complete execution that runs under it, and a later timed change
    // extends that one in turn: the cells a tier exports are one measured chain from its incumbent execution. Empty
    // (no receipt matches) when the execution is not known, `lever` is not in the table these arms were built from, or
    // any spelled value has no declared identity. Ends with ";tier=<tier>": a key compares one pair of executions for
    // one tier only.
    [[nodiscard]] std::string over(Name tier, std::string_view lever, std::string_view candidate) const {
        return over_execution(execution, tier, lever, candidate);
    }
    // The same key over the promotion execution (Regime::promotion_execution): what a sealed promotion row records
    // (LadderRow::over of a promotion row) and the "promotion_reference" a receipt reports. Empty without that key.
    [[nodiscard]] std::string promotion_over(Name tier, std::string_view lever, std::string_view candidate) const {
        return over_execution(promotion_execution, tier, lever, candidate);
    }
    // `denominator` (non-empty: a band refinement, LadderRow::refines) replaces `lever`'s cell of the tier below.
    [[nodiscard]] std::string over_execution(std::string_view execution_key, Name tier, std::string_view lever,
                                             std::string_view candidate, std::string_view denominator = {}) const {
        const auto at = index(lever);
        const auto& upper = values[slot(tier)];
        const auto& lower = values[slot(tier_below(tier))];
        const auto& later = incumbent[slot(tier)];
        if (execution_key.empty() || at == levers.size() || upper.size() < at || lower.size() != levers.size() ||
            later.size() != levers.size())
            return {};
        std::string out(kLadderArmVersion);
        out.append(";").append(execution_key).append(";");
        bool first = true;
        for (std::size_t i = 0; i < levers.size(); ++i)
            if (!spell_state(out, i,
                             i < at ? std::string_view(upper[i])
                                    : i == at ? (denominator.empty() ? std::string_view(lower[i]) : denominator)
                                              : std::string_view(later[i]),
                             first, i != at))
                return {};
        out.append(";candidate=");
        if (!spell(out, at, candidate)) return {};
        out.append(";tier=").append(name(tier));
        return out;
    }
    // The whole execution of `tier` (receipts and fixtures): the execution outside the table, every lever at `tier`
    // with its identity; empty when a value has no declared identity.
    [[nodiscard]] std::string arm(Name tier) const {
        std::string out(kLadderArmVersion);
        out.append(";").append(execution).append(";");
        const auto& at = values[slot(tier)];
        bool first = true;
        for (std::size_t i = 0; i < levers.size() && i < at.size(); ++i)
            if (!spell_state(out, i, at[i], first)) return {};
        return out;
    }
};
// The execution segment of a reference spelling (LadderArms::over()); empty when `over` is not a current, complete
// spelling (version, execution, levers, candidate).
[[nodiscard]] inline std::string_view ladder_reference_execution(std::string_view over) {
    if (!over.starts_with(kLadderArmVersion) || over.size() <= kLadderArmVersion.size() ||
        over[kLadderArmVersion.size()] != ';')
        return {};
    over.remove_prefix(kLadderArmVersion.size() + 1U);
    const auto end = over.find(';');
    if (end == 0 || end == std::string_view::npos || over.find(";candidate=", end) == std::string_view::npos) return {};
    return over.substr(0, end);
}
// No explicit setting (adapters without CLI / env overrides of lossy levers).
struct NoExplicitSetting {
    std::optional<std::string_view> operator()(const auto&) const noexcept { return std::nullopt; }
};

// `value` of `lever` has band-bound timing rows in `tier` and `regime` lies in none of them (phase, device, context and
// lanes): the regime is out of band, which the cell reports as its tier-below value, not as a pending row.
[[nodiscard]] constexpr bool outside_every_band(std::span<const LadderRow> rows, std::string_view lever,
                                                std::string_view value, Name tier, const Regime& regime) noexcept {
    bool banded = false;
    for (const auto& row : rows) {
        if (row.incumbent || !row.band_bound || !row.joint.empty() || !ladder_names(row, lever, value, tier)) continue;
        banded = true;
        if (ladder_covers_band(row, regime)) return false;
    }
    return banded;
}

// The longest context a band-bound timing row of `lever` covers in `phase` on `device`, or 0. Literal rows, joint
// rows and incumbent grants do not count. A route that admits scoped receipts separately can exclude promotions
// from its ordinary timing bands because promotions carry their own pack and route.
[[nodiscard]] constexpr std::uint64_t band_max_context(std::span<const LadderRow> rows, std::string_view lever,
                                                       Phase phase, std::string_view device,
                                                       bool include_promotions = true) noexcept {
    std::uint64_t edge = 0;
    for (const auto& row : rows)
        if (!row.incumbent && row.band_bound && (include_promotions || row.promotion.empty()) && row.joint.empty() &&
            row.lever == lever && row.phase == phase && !row.device.empty() && row.device == device && row.max_context > edge)
            edge = row.max_context;
    return edge;
}

// Band refinement of a running FAST cell `base` (LadderRow::refines): the first refinement row value whose own receipts,
// keyed over `base` (LadderArms::over_execution with `base` as denominator), show a gain in `regime` runs in its place.
// The value must be the lever's TURBO column value, admitted and runnable (under measured-receipt policy: qualified,
// as the column itself), so the TURBO cell judged over the refined FAST cell still contains it. No refinement row, or
// none applying: std::nullopt, the column cell runs unchanged.
template <class Row, class Admission>
[[nodiscard]] inline std::optional<LadderCell> ladder_refinement(const Row& lever, std::span<const LadderRow> rows,
                                                                 Name tier, const Regime& regime, const Admission& admit,
                                                                 bool allow_pending, const LadderArms& arms,
                                                                 std::string_view base) {
    constexpr auto above = static_cast<unsigned>(Name::turbo);
    if (tier != Name::fast || above >= std::size(lever.value)) return std::nullopt;
    const auto value = lever.value[above];
    if (value.empty() || value == base || value == lever.builtin || !lever.runnable[above]) return std::nullopt;
    const bool refined = std::any_of(rows.begin(), rows.end(), [&](const LadderRow& row) {
        return !row.incumbent && row.lever == lever.name && row.tier == tier && row.value == value && row.refines == base;
    });
    if (!refined) return std::nullopt;
    const auto admission = admit(above);
    const bool measured_only = regime.require_measured_receipts || recaptured_band(rows, {lever.name, value, tier, &regime});
    if (!applied(admission) || (measured_only && !allow_pending && admission != Status::set)) return std::nullopt;
    const std::string reference = arms.over_execution(regime.execution, tier, lever.name, value, base);
    const std::string promotion_reference =
        arms.over_execution(regime.promotion_execution, tier, lever.name, value, base);
    std::string_view identity{};
    if constexpr (requires { lever.identity; }) identity = declared_identity(lever.identity, value);
    const auto verdict = ladder_judge(rows, lever.name, value, tier, regime, reference, identity, promotion_reference);
    if (verdict.rung != Rung::applies || verdict.row == nullptr || verdict.row->refines != base) return std::nullopt;
    char ratio[64];
    std::snprintf(ratio, sizeof ratio, " x%.3f noise %.3f", verdict.row->speedup, verdict.row->noise);
    std::string step = " " + std::string(name(tier)) + "=" + std::string(value) + " refines " + std::string(base) + " " +
        std::string(rung_name(verdict.rung)) + ratio + " (" + std::string(verdict.row->receipt) + ")";
    return LadderCell{value, tier, std::move(step), false, reference, true, false, promotion_reference};
}

// The cell `lever` runs in `tier` over `lower`, its resolved cell of the tier below (the same cell the tier below
// exports, an unqualified benchmark cell included: a fallback never drops what the reference was spelled over).
template <class Row, class Admission>
[[nodiscard]] inline LadderCell ladder_cell(const Row& lever, std::span<const LadderRow> rows, Name tier,
                                            const Regime& regime, const Admission& admit, bool allow_pending,
                                            const LadderArms& arms, LadderCell lower) {
    const auto column = value_column(lever, tier);
    const auto wanted = lever.value[column];
    const bool judged = ladder_judged(lever) && (tier == Name::fast || tier == Name::turbo);
    const auto admission = wanted.empty() || wanted == lever.builtin ? Status::builtin : admit(column);
    // A cell spelling the builtin runs without a qualification of its own (resolve() treats it as builtin).
    // A speed receipt alone cannot promote a provisional column under measured-receipt policy.
    const bool measured_only = judged && (regime.require_measured_receipts ||
        recaptured_band(rows, {lever.name, wanted, tier, &regime}));
    const bool qualified = !measured_only || allow_pending || admission == Status::set;
    const bool eligible = !wanted.empty() && (wanted == lever.builtin || (qualified && applied(admission)));
    if (!judged)
        return {eligible ? wanted : lever.builtin, tier, {}};

    lower.measured = false;  // the lower step's own verdict is not this tier's
    lower.out_of_band = false;
    if (!wanted.empty() && !eligible) {
        // TURBO nests FAST: a TURBO proposal its column does not admit (pending, or not runnable in this build) leaves
        // the cell FAST resolved, whatever value the proposal spells (a companion setting of the proposal stays
        // pending in its own row); it never drops an admitted FAST member. FAST falls back to the builtin.
        if (tier == Name::turbo) {
            if (lower.value != lever.builtin || !qualified)
                lower.route = " turbo=" + std::string(wanted) + " refused by column admission" + lower.route;
            return lower;
        }
        return {lever.builtin, Name::standard,
                qualified ? std::string{} : " fast=" + std::string(wanted) + " refused by column admission"};
    }
    if (!eligible || (tier == Name::turbo && column == static_cast<unsigned>(Name::fast)) ||
        wanted == lower.value) return lower;
    std::string step = " " + std::string(name(tier)) + "=" + std::string(wanted) + " ";
    // The complete key of the execution that runs under this cell (the lower cell of this lever included): only a
    // receipt of exactly that key decides; any other receipt has no effect here.
    const std::string reference = arms.over_execution(regime.execution, tier, lever.name, wanted);
    const std::string promotion_reference = arms.over_execution(regime.promotion_execution, tier, lever.name, wanted);
    std::string_view identity{};
    if constexpr (requires { lever.identity; }) identity = declared_identity(lever.identity, wanted);
    const auto verdict = ladder_judge(rows, lever.name, wanted, tier, regime, reference, identity, promotion_reference);
    step += rung_name(verdict.rung);
    if (verdict.row) {
        if (!verdict.row->incumbent) {
            char ratio[64];
            std::snprintf(ratio, sizeof ratio, " x%.3f noise %.3f", verdict.row->speedup, verdict.row->noise);
            step += ratio;
        }
        if (!verdict.row->startup_backends.empty()) {
            step += " startup " + std::string(regime.backend);
            if (!regime.startup_device.empty()) step += "/" + std::string(regime.startup_device);
        }
        step += " (" + std::string(verdict.row->receipt) + ")";
    }
    const bool measured = verdict.row != nullptr && !verdict.row->incumbent;
    if (rung_runs(verdict.rung)) {
        if (auto refined = ladder_refinement(lever, rows, tier, regime, admit, allow_pending, arms, wanted)) {
            refined->route = step + refined->route;
            return *std::move(refined);
        }
        return {wanted, tier, step, false, reference, measured, false, promotion_reference};
    }
    // The explicit benchmark arm can collect the evidence the default needs where no measurement decides the regime.
    // It never claims qualification, and never runs a cell measured slower or within noise.
    if (tier == Name::fast && allow_pending && !regime.resident_cohort && lever.runnable[column] &&
        rung_unmeasured(verdict.rung))
        return {wanted, tier, step + " (unqualified benchmark opt-in)", true, reference, false, false,
                promotion_reference};
    lower.route = step + lower.route;
    lower.reference = reference;
    lower.promotion_reference = promotion_reference;
    lower.measured = measured;
    lower.out_of_band = verdict.rung == Rung::unmeasured && outside_every_band(rows, lever.name, wanted, tier, regime);
    return lower;
}

// The effective EXACT, FAST and TURBO executions in `regime`: the cell of every lever of `table` (in table order,
// exact schedule levers and builtin values included) per tier. `admit_of(lever, column)` is the adapter's column
// admission and `explicit_of(lever)` its explicit CLI / env setting of the lever (std::nullopt: none; a repeated
// option is its last value, the dispatch precedence: last_setting()), which runs in every tier; the "off" alias is
// spelled as the lever's off value. Tiers resolve bottom up; a tier falls back to the cells the tier below resolved.
// Within a tier the incumbent execution comes first (no timing receipt: grants, exact schedules, explicit settings);
// then the cells in table order, each judged over the complete key of the execution it would extend
// (LadderArms::over()). A receipt that does not match a key has no effect, so a cell without a matching receipt runs
// exactly its incumbent value and the chain is final after one judged pass. `allow_pending` is the run's
// --allow-pending: an unqualified benchmark cell it runs is part of the reference, and the tier above falls back to it.
// A table read with timing receipts must declare every row's identities (identity_defect(); std::logic_error at load).
struct DefaultLeverRegime {
    constexpr const Regime& operator()(const auto&, const Regime& fallback) const noexcept { return fallback; }
};

template <class Row, class AdmitOf, class ExplicitOf = NoExplicitSetting, class RegimeOf = DefaultLeverRegime>
[[nodiscard]] inline LadderArms ladder_arms(std::span<const Row> table, std::span<const LadderRow> rows,
                                            const Regime& regime, const AdmitOf& admit_of,
                                            const ExplicitOf& explicit_of = {}, bool allow_pending = false, const RegimeOf& regime_of = {}) {
    LadderArms arms;
    arms.execution = std::string(regime.execution);
    arms.promotion_execution = std::string(regime.promotion_execution);
    // A timing row of a lever this table does not have decides nothing and asks no identities of it.
    const bool timed = std::any_of(rows.begin(), rows.end(), [&](const LadderRow& row) {
        return !row.incumbent && std::any_of(table.begin(), table.end(), [&](const auto& lever) { return lever.name == row.lever; });
    });
    for (const auto& lever : table) {
        if (timed)
            if (const auto defect = identity_defect(lever); !defect.empty())
                throw std::logic_error("profile ladder: " + defect + " has no declared implementation identity");
        arms.levers.emplace_back(lever.name);
        arms.identities.emplace_back(lever.identity);
        auto& omitted = arms.omitted_builtins.emplace_back();
        if constexpr (requires { lever.omit_builtin_ladder; })
            if (lever.omit_builtin_ladder) omitted = lever.builtin;
    }
    std::vector<LadderRow> grants;
    for (const auto& row : rows) {
        if (row.incumbent) grants.push_back(row);
        else if (!row.promotion.empty()) {
            auto scope = row;
            scope.over = {};
            grants.push_back(scope);
        }
    }
    const auto n = arms.levers.size();
    for (const Name tier : {Name::standard, Name::fast, Name::turbo}) {
        const auto t = LadderArms::slot(tier);
        auto& values = arms.values[t];
        auto& cells = arms.cells[t];
        const auto cell_of = [&](std::size_t i, std::span<const LadderRow> judged) -> LadderCell {
            const auto& lever = table[i];
            if (const auto set = explicit_of(lever)) {
                std::string_view value = *set;
                // The "off" alias switches the lever off: it runs the lever's own off value.
                if constexpr (requires { lever.off; })
                    if (value == "off" && !lever.off.empty()) value = lever.off;
                return {value, tier, {}};
            }
            const auto lower = tier == Name::standard ? LadderCell{} : arms.cells[LadderArms::slot(tier_below(tier))][i];
            // Legacy adapters still build the common arms to resolve FAST. They cannot select TURBO.
            if (tier == Name::turbo && static_cast<unsigned>(tier) >= std::size(lever.value)) return lower;
            return ladder_cell(lever, judged, tier, regime_of(lever, regime), [&](unsigned c) { return admit_of(lever, c); },
                               allow_pending, arms, lower);
        };
        const auto run = [&](std::span<const LadderRow> judged) {
            values.clear();
            cells.clear();
            for (std::size_t i = 0; i < n; ++i) {
                auto cell = cell_of(i, judged);
                values.emplace_back(cell.value);
                cells.push_back(std::move(cell));
            }
        };
        run(grants);  // the incumbent execution: no timing receipt decides any cell
        arms.incumbent[t] = values;
        run(rows);
    }
    return arms;
}

// A synthetic execution for probing the band and candidate identity checks without an adapter.
inline constexpr std::string_view kBandProbeExecution = "exec/v1 band-probe";
// Computes compatibility references for historical band rows that lack a recorded key. The measured `over` is
// immutable. `storage` owns the spellings (views remain valid) and must outlive the rows. A later lever's compatibility
// reference extends the cells the earlier rows admitted, so callers repeat bind + arms until the chain settles.
inline bool bind_band_receipts(std::vector<LadderRow>& rows, const LadderArms& arms, std::deque<std::string>& storage) {
    bool changed = false;
    for (auto& row : rows) {
        if (!row.band_bound || row.incumbent || !row.joint.empty() || !row.over.empty() || !row.promotion.empty()) continue;
        const auto at = arms.index(row.lever);
        const bool measured_candidate = identity_token(row.identity) && at < arms.identities.size() &&
            declared_identity(arms.identities[at], row.value) == row.identity;
        auto over = measured_candidate
            ? arms.over_execution(arms.execution, row.tier, row.lever, row.value, row.refines) : std::string{};
        if (over == row.compatibility_over) continue;
        if (over.empty()) row.compatibility_over = {};
        else {
            storage.push_back(std::move(over));
            row.compatibility_over = storage.back();
        }
        changed = true;
    }
    return changed;
}

// Binds the band receipts until the chain settles: a chain of k band-bound levers settles in at most k + 1 passes (each
// pass binds the next lever over the cells the previous pass admitted); the bound keeps a defective table from looping.
// Every resolver that builds ladder arms calls this one loop (`build_arms` rebuilds the arms over the bound rows).
template <class BuildArms>
void settle_band_receipts(std::vector<LadderRow>& rows, LadderArms& arms, std::deque<std::string>& storage,
                          BuildArms&& build_arms) {
    for (std::size_t pass = 0; pass <= rows.size() && bind_band_receipts(rows, arms, storage); ++pass)
        arms = build_arms();
}

// Route line of one lever in one regime: 'strix-ladder/v1 <lever> <phase> ctx=<n> lanes=<n> dev=<device>:<steps>
// -> <tier>=<value>'. Says which cell runs and why every higher cell does not.
[[nodiscard]] inline std::string ladder_route(std::string_view lever, const Regime& regime, const LadderCell& cell) {
    std::string out = "strix-ladder/v1 " + std::string(lever) +
                      (regime.phase == Phase::prefill ? " prefill ctx=" : " decode ctx=") + std::to_string(regime.context) +
                      " lanes=" + std::to_string(regime.lanes) + " dev=" + std::string(regime.device);
    if (regime.resident_cohort) out += " scope=resident-cohort";
    out += ":" + cell.route;
    out += " -> " + std::string(name(cell.tier)) + "=" + std::string(cell.value);
    return out;
}

// Resolve a profile-owned FAST/TURBO cell before any adapter can export it.
template <class Row, class Admission>
inline LadderCell select_profile_cell(const Row& lever, std::span<const LadderRow> rows, Name tier,
                                      const Regime& regime, const Admission& admit, bool allow_pending,
                                      const LadderArms& arms) {
    const auto column = value_column(lever, tier);
    if (!ladder_judged(lever) || (tier != Name::fast && tier != Name::turbo))
        return {lever.value[column], tier, {}};
    // The cell the arms resolved (the one their references were spelled over). A lever outside those arms is judged
    // over its own lower cells, and no ordinary row matches it (LadderArms::over()).
    const auto at = arms.index(lever.name);
    const auto& resolved = arms.cells[LadderArms::slot(tier)];
    auto cell = at < resolved.size() ? resolved[at] : [&] {
        auto lower = ladder_cell(lever, rows, Name::standard, regime, admit, allow_pending, arms, {});
        if (tier == Name::turbo) lower = ladder_cell(lever, rows, Name::fast, regime, admit, allow_pending, arms, lower);
        return ladder_cell(lever, rows, tier, regime, admit, allow_pending, arms, lower);
    }();
    if (!cell.route.empty()) cell.route = ladder_route(lever.name, regime, cell);
    return cell;
}

// Prepare the ladder and select its profile cell once, in table order. Adapters bind launch precedence
// (including the arm value of their explicit switches) and write their established receipt schema.
template <class Row, class Admission, class ArmValue, class Active, class Emit, class RegimeOf = DefaultLeverRegime>
void resolve_rows(std::span<const Row> table, Name tier, const Regime& regime, bool allow_pending,
                  std::span<const LadderRow> registered, std::span<const LadderRow> additional,
                  const Admission& admit, const ArmValue& explicit_arm, const Active& active, const Emit& emit,
                  bool bind_bands = true, const RegimeOf& regime_of = {}) {
    std::vector<LadderRow> rows(registered.begin(), registered.end());
    rows.insert(rows.end(), additional.begin(), additional.end());
    const auto build_arms = [&] {
        return ladder_arms(table, std::span<const LadderRow>(rows), regime, admit, explicit_arm, allow_pending, regime_of);
    };
    auto arms = build_arms();
    std::deque<std::string> band_references;
    if (bind_bands) settle_band_receipts(rows, arms, band_references, build_arms);
    for (const auto& lever : table) {
        if (!active(lever)) continue;
        const auto column = value_column(lever, tier);
        const auto admit_column = [&](unsigned c) { return admit(lever, c); };
        emit(lever, column, admit_column, select_profile_cell(lever, rows, tier, regime_of(lever, regime), admit_column,
                                                             allow_pending, arms));
    }
}

inline void apply_ladder(Entry& entry, Name tier, const auto& admit, LadderCell cell) {
    const auto& lever = *entry.lever;
    if (!ladder_judged(lever) || (tier != Name::fast && tier != Name::turbo)) return;
    entry.ladder = std::move(cell.route);
    entry.ladder_reference = std::move(cell.reference);
    entry.promotion_reference = std::move(cell.promotion_reference);
    entry.ladder_lowered = !entry.ladder.empty() && cell.tier != tier;
    if (cell.benchmark) {
        entry.value = cell.value;
        entry.status = Status::unqualified;
        entry.target.clear();
        return;
    }
    // The ladder kept the value the profile column resolved: its admission status stands as resolved.
    if (cell.value == entry.value) return;
    entry.value = cell.value;
    if (cell.value != lever.builtin || (cell.tier == Name::turbo && !entry.ladder.empty())) {
        entry.status = admit(value_column(lever, cell.tier));
        entry.target.clear();
    } else if (!entry.ladder.empty()) {
        entry.status = Status::pending;
        entry.target = entry.requested;
    } else if (applied(entry.status)) {
        entry.status = Status::builtin;
    }
}

// A front end may interpret an environment value (or disregard its own inherited export).
// Keep the requested spelling separate from the effective value for receipts.
struct SwitchSetting {
    std::string_view value, requested;
    bool from_cli = false;
};

// The main table schema allows adapters to preserve their existing receipt and export contracts.
struct SwitchPolicy {
    bool omit_unselected = false;
    bool keep_cli_provenance = false;
    bool refuse_unrunnable_explicit = false;
    bool admit_builtin_column = false;
    // Pass every explicit value through explicit_admission() (refuse_explicit_admission()).
    bool admit_explicit = false;
    std::string_view pending_hint = "--allow-pending";
};

// The one admission of an explicit (CLI option or environment) value of a governed row, shared by the resolver
// (SwitchPolicy::admit_explicit) and by the later readers of a final value (the Qwen numerical recipe and the prefill
// candidate mask). Only bit-changing rows are judged; exact schedules and packs keep their own admission.
//   EXACT class (default/exact and quality, a requested tier): the value must be the reference of the tier: the tier
//     cell (the builtin when the cell is empty), the declared `off`, or a member of `exact_reference`. Anything else
//     changes bits and is refused with or without pending admission.
//   FAST / TURBO: the builtin, `off`, and the tier cell when its column admits it (ready, regime-qualified or
//     provisional) are admitted; any other value is an unqualified candidate that runs only under pending admission.
//     A native option row (`native_option`) keeps its adapter's own FAST / TURBO admission.
enum class ExplicitAdmission { admitted, exact_refused, needs_pending };
[[nodiscard]] constexpr bool exact_class(Name tier) noexcept { return tier == Name::standard || tier == Name::quality; }
template <class Row>
[[nodiscard]] inline ExplicitAdmission explicit_admission(const Row& lever, Name tier, std::string_view value,
                                                          bool column_admitted) {
    if (lever.kind != Kind::bit_changing || value.empty() || (!lever.off.empty() && value == lever.off))
        return ExplicitAdmission::admitted;
    const auto cell = lever.value[value_column(lever, tier)];
    if (exact_class(tier))
        return value == (cell.empty() ? lever.builtin : cell) || bit_class_member(lever.exact_reference, value)
            ? ExplicitAdmission::admitted : ExplicitAdmission::exact_refused;
    if (lever.native_option || value == lever.builtin || (value == cell && column_admitted))
        return ExplicitAdmission::admitted;
    return ExplicitAdmission::needs_pending;
}
// Whether the tier column of `lever` admits its own cell without pending admission (`status`: the adapter's column
// admission; a provisional column is selected ahead of qualification and admits an explicit spelling of its cell).
template <class Row>
[[nodiscard]] inline bool column_admits_cell(const Row& lever, unsigned column, Status status) {
    return status == Status::set || status == Status::provisional || lever.provisional[column];
}
// Throws std::invalid_argument naming the switch, the value and the admission it lacks.
template <class Row>
inline void refuse_explicit_admission(const Row& lever, Name tier, std::string_view value, bool column_admitted,
                                      bool allow_pending, std::string_view pending_hint) {
    const auto verdict = explicit_admission(lever, tier, value, column_admitted);
    if (verdict == ExplicitAdmission::admitted || (verdict == ExplicitAdmission::needs_pending && allow_pending)) return;
    const std::string spelled = std::string(lever.env.empty() ? lever.option : lever.env) + "=" + std::string(value);
    if (verdict == ExplicitAdmission::exact_refused)
        throw std::invalid_argument(spelled + " (" + std::string(lever.name) + ") changes bits versus the EXACT "
            "reference; --profile " + (tier == Name::quality ? "quality" : "exact") + " keeps the reference arithmetic "
            "(it requires --profile fast|turbo)");
    throw std::invalid_argument(spelled + " (" + std::string(lever.name) + ") is a candidate whose qualification is "
        "pending under --profile " + (tier == Name::turbo ? "turbo" : "fast") + "; it runs only with " +
        std::string(pending_hint));
}

// TURBO nests FAST: the one rule of every engine and entry point (CLI, server, pair ranks: every adapter resolves its
// table through resolve_switches()). A lever that the FAST resolution of the same table, regime and settings runs at a
// live value runs under TURBO at that value, unless TURBO resolved a live value of its own (an admitted replacement,
// judged by the ladder for a lossy cell), a TURBO timing row of this regime selected the builtin over the TURBO
// execution (measured_turbo_builtin: the measured faster cell, named by its ladder route) or an explicit setting chose
// the lever's value (an explicit off included). A TURBO cell that is pending, not runnable, refused by its route
// admission or spelled builtin / off without such a timing row never drops a FAST member. The kept entry records the
// TURBO request, so the receipt names the decline.
[[nodiscard]] inline bool live_entry(const Entry& entry) {
    const auto& lever = *entry.lever;
    return applied(entry.status) && entry.value != lever.builtin && entry.value != "off" &&
           (lever.off.empty() || entry.value != lever.off);
}
[[nodiscard]] inline bool explicit_entry(const Entry& entry) {
    return entry.status == Status::explicit_cli || entry.status == Status::explicit_env || entry.status == Status::off;
}
// The TURBO ladder decided the builtin at its own tier from a timing row (apply_ladder: route kept, not lowered).
[[nodiscard]] inline bool measured_turbo_builtin(const Entry& entry) {
    return entry.status == Status::builtin && !entry.ladder.empty() && !entry.ladder_lowered;
}
inline void nest_turbo_over_fast(std::vector<Entry>& turbo, const std::vector<Entry>& fast) {
    for (auto& entry : turbo) {
        if (explicit_entry(entry) || live_entry(entry) || measured_turbo_builtin(entry)) continue;
        const auto kept = std::find_if(fast.begin(), fast.end(), [&](const Entry& f) { return f.lever == entry.lever; });
        if (kept == fast.end() || !live_entry(*kept)) continue;
        Entry nested = *kept;
        const std::string asked = entry.requested.empty() ? std::string(entry.lever->builtin) : entry.requested;
        nested.requested = asked == nested.value ? nested.value : entry.requested;
        nested.ladder_lowered = true;
        nested.reason = "TURBO nests FAST: turbo=" + asked + " (" + status_name(entry.status) +
                        ") does not run; the FAST value " + nested.value + " runs" +
                        (entry.reason.empty() ? std::string() : "; " + entry.reason);
        entry = std::move(nested);
    }
}

template <class RegimeOf = DefaultLeverRegime>
inline std::vector<Entry> resolve_switches(std::span<const Lever> table, Name tier, const Regime& regime,
                                           bool allow_pending, std::span<const LadderRow> registered,
                                           std::span<const LadderRow> additional, const auto& admit,
                                           const auto& setting, SwitchPolicy policy = {}, const RegimeOf& regime_of = {}) {
    std::vector<Entry> entries;
    resolve_rows(table, tier, regime, allow_pending, registered, additional, admit,
        [&](const Lever& lever) -> std::optional<std::string_view> {
            if (const auto chosen = setting(lever)) return chosen->value;
            return std::nullopt;
        }, [](const Lever&) { return true; },
        [&](const Lever& lever, unsigned column, const auto& admit_column, LadderCell cell) {
            const auto wanted = lever.value[column];
            Entry entry{&lever, std::string(lever.builtin), Status::builtin, {}, false, {}, std::string(wanted)};
            if (const auto chosen = setting(lever)) {
                entry.cli_override = policy.keep_cli_provenance && chosen->from_cli;
                entry.value = chosen->value;
                entry.requested = chosen->requested;
                entry.status = chosen->from_cli ? Status::explicit_cli : Status::explicit_env;
                if ((!lever.off.empty() && entry.value == lever.off) || entry.value == "off") entry.status = Status::off;
                if (policy.refuse_unrunnable_explicit && entry.status != Status::off && entry.value != lever.builtin &&
                    std::none_of(lever.runnable.begin(), lever.runnable.end(), [](bool available) { return available; }))
                    throw std::invalid_argument(std::string(lever.env.empty() ? lever.option : lever.env) + "=" +
                        entry.value + " is not in this build (" + std::string(lever.source) + ")");
                if (policy.admit_explicit && entry.status != Status::off)
                    refuse_explicit_admission(lever, tier, entry.value,
                        column_admits_cell(lever, column, admit_column(column)), allow_pending, policy.pending_hint);
            } else {
                if (wanted.empty() && policy.omit_unselected) return;
                if (!wanted.empty() && (policy.admit_builtin_column || wanted != lever.builtin)) {
                    entry.status = admit_column(column);
                    if (entry.status == Status::pending) {
                        entry.target = lever.target.empty() ? wanted : lever.target;
                    } else {
                        entry.value = wanted;
                        if (entry.status == Status::set && wanted == lever.builtin) entry.status = Status::builtin;
                    }
                }
                apply_ladder(entry, tier, admit_column, std::move(cell));
            }
            entries.push_back(std::move(entry));
        }, true, regime_of);
    if (tier == Name::turbo) {
        // The FAST resolution of the same request: explicit values are recorded, not re-admitted (TURBO admitted them).
        auto fast_policy = policy;
        fast_policy.admit_explicit = false;
        fast_policy.refuse_unrunnable_explicit = false;
        fast_policy.omit_unselected = false;
        nest_turbo_over_fast(entries, resolve_switches(table, Name::fast, regime, allow_pending, registered, additional,
                                                       admit, setting, fast_policy, regime_of));
    }
    return entries;
}

// Identity-variant admission, the one rule for every engine and entry point: each request names a declared variant
// (and its version when pinned), the run's backend is one the variant declares, and the tier column admits it (EXACT
// only for an exact identity variant). Anything else refuses the run before any work; nothing falls back silently.
inline std::vector<const IdentityVariant*> Resolution::resolve_variants(const Engine& engine, const Inputs& inputs,
                                                                         const Resolution& out) {
    if (!valid_variants(engine.variants, engine.table))
        throw std::logic_error(std::string(engine.tag) + ": malformed identity variant declaration");
    for (const auto& request : inputs.variants) {  // a hand-built request must still name a declared variant
        bool declared = false;
        for (const auto& variant : engine.variants) declared = declared || request.id == variant.id;
        if (!declared)
            throw std::invalid_argument(std::string(engine.tag) + ": unknown identity variant '" + request.id + "'");
    }
    std::vector<const IdentityVariant*> admitted;
    for (const auto& variant : engine.variants) {
        bool requested = false;
        for (const auto& request : inputs.variants) {
            if (request.id != variant.id) continue;
            if (request.version != 0U && request.version != variant.version)
                throw std::invalid_argument(std::string(engine.tag) + ": identity variant " + request.id + '@' +
                                            std::to_string(request.version) + " is not built (this build declares @" +
                                            std::to_string(variant.version) + ")");
            requested = true;
        }
        if (!requested) continue;
        const std::string label = std::string(engine.tag) + ": identity variant " + std::string(variant.id) + '@' +
                                  std::to_string(variant.version);
        if (inputs.backend.empty()) throw std::invalid_argument(label + " requires a resolved backend");
        if (!bit_class_member(variant.backends, inputs.backend))
            throw std::invalid_argument(label + " is not declared for backend " + inputs.backend + " (declared: " +
                                        std::string(variant.backends) + ")");
        const auto column = static_cast<std::size_t>(out.base_profile());
        if (!variant.tiers[column] || (out.base_profile() == Name::standard && !variant.exact_identity)) {
            std::string admits;
            for (std::size_t c = 0; c < kProfileColumns; ++c)
                if (variant.tiers[c])
                    admits += (admits.empty() ? "" : ",") + std::string(c == 0U ? "exact" : name(static_cast<Name>(c)));
            throw std::invalid_argument(label + " is not admitted under --profile " + out.word() + " (admitted: " +
                                        admits + ")");
        }
        admitted.push_back(&variant);
    }
    return admitted;
}

// A startup-scope row (LadderRow::startup_backends) records main's decision for one backend: under a model preset it
// admits the provisional column it names (lever, column value, tier, declared identity) on the backend and startup
// device it matches. The ladder still judges the cell; every other provisional column waits for its gate.
[[nodiscard]] constexpr bool startup_admitted_column(std::span<const LadderRow> rows, const Lever& lever,
                                                     unsigned column, const Regime& regime) noexcept {
    const auto value = lever.value[column];
    if (value.empty() || regime.backend.empty()) return false;
    const auto identity = declared_identity(lever.identity, value);
    return std::ranges::any_of(rows, [&](const LadderRow& row) {
        return !row.incumbent && !row.startup_backends.empty() && row.joint.empty() && row.lever == lever.name &&
               row.value == value && static_cast<unsigned>(row.tier) == column && row.identity == identity &&
               startup_scope_matches(row, regime);
    });
}

inline Resolution resolve(const Engine& engine, const Inputs& inputs) {
    Resolution out;
    out.engine = &engine;
    out.profile = inputs.profile.value_or(Name::standard);
    const char* allow = engine.allow_env.empty() ? nullptr : environment(inputs.env, engine.allow_env);
    out.allow_pending = inputs.allow_pending || (allow != nullptr && std::string_view(allow) == "1");
    if (out.is_turbo() && engine.turbo_version.empty())
        throw std::invalid_argument(std::string(engine.tag) + ": --profile turbo is not declared for this engine");
    out.weights = turbo::resolve_weights(out.is_turbo(), inputs.weights,
        [&inputs](const char* key) { return environment(inputs.env, key); }, engine.weight_caps);
    // 'quality' without quality rows is the default column; an empty turbo cell is the fast cell.
    const auto profile_column = out.base_profile();
    out.projected_quality = projected_quality_preset();
    const bool preset = model_preset();
    const auto effective_env_value = [](const Lever& lever, const char* raw) -> std::string_view {
        if (!lever.env_flag_match) return raw;
        return envcfg::parse_flag(raw, lever.builtin == "1", *lever.env_flag_match) ? "1" : "0";
    };
    auto regime = measured_receipt_regime(inputs.regime, inputs.env);
    if (!inputs.backend.empty()) regime.backend = inputs.backend;
    if (!inputs.startup_device.empty()) regime.startup_device = inputs.startup_device;
    const auto admit = [&](const Lever& lever, unsigned column) {
        return column_admission(lever, column, out.allow_pending,
                                preset && !startup_admitted_column(engine.ladder, lever, column, regime));
    };
    out.decision_regime =
        decline_regime(regime.phase == Phase::prefill ? "prefill" : "decode", regime.context, regime.lanes, regime.device);
    out.entries = resolve_switches(engine.table, profile_column, regime, out.allow_pending,
        engine.ladder, {}, admit, [&](const Lever& lever) -> std::optional<SwitchSetting> {
            if (const auto* cli = last_setting(inputs.cli, lever.name)) return SwitchSetting{*cli, *cli, true};
            if (const char* env = lever.env.empty() ? nullptr : environment(inputs.env, lever.env))
                return SwitchSetting{effective_env_value(lever, env), env};
            return std::nullopt;
        });
    for (auto& entry : out.entries) {
        if (entry.status != Status::explicit_cli && entry.status != Status::explicit_env) continue;
        auto scopes = engine.ladder | std::views::filter([&](const LadderRow& row) {
            return !row.startup_backends.empty() && row.lever == entry.lever->name && row.value == entry.value;
        });
        const auto identity = declared_identity(entry.lever->identity, entry.value);
        if (!scopes.empty() && std::ranges::none_of(scopes, [&](const LadderRow& row) {
                return row.identity == identity && startup_scope_matches(row, regime);
            })) {
            entry.explicit_outside_startup_scope = true;
            entry.reason = "explicit selection outside the qualified startup scope";
        }
    }
    out.admitted_ = Resolution::resolve_variants(engine, inputs, out);
    out.admitted_engine_ = &engine;
    out.admitted_profile_ = out.profile;
    return out;
}

// Weight residency is not per-request selection. An instance keeps the image of a lever's value resident when SOME
// request inside its extent may select it: the extent's own regime resolves to `value`, or a ladder row of the lever
// for the device and phase meets [1, max_context] x [1, max_lanes] (max_context 0: not bounded; max_lanes 0: left to
// the memory budget, any lane count) and its probe at the met band's lower corner resolves to `value`. Each request
// then resolves in its own regime and runs the value only where a row decides; elsewhere it declines for that request
// (DeclineOrigin::request), never because of how the process started. `resolve_at(context, lanes)` returns the
// instance's Resolution in that regime (the adapter spells Regime::execution for the probe).
struct Residency {
    bool resident = false;
    std::string reason;  // resident: the regimes that may select it; not resident: the decline reason
};

template <class ResolveAt>
[[nodiscard]] Residency may_select(const Engine& engine, std::string_view lever, std::string_view value, Phase phase,
                                   std::string_view device, std::uint64_t max_context, std::uint32_t max_lanes,
                                   ResolveAt&& resolve_at) {
    const auto selects = [&](std::uint64_t context, std::uint32_t lanes) {
        const Resolution resolution = resolve_at(context, lanes);
        const auto* entry = resolution.find(lever);
        return entry != nullptr && entry->value == value;
    };
    const auto bound = [](std::uint64_t v) { return v == 0U ? std::string("any") : std::to_string(v); };
    const std::string extent = "context<=" + bound(max_context) + " lanes<=" + (max_lanes == 0U ? "auto" : bound(max_lanes));
    const std::string what = std::string(lever) + "=" + std::string(value);
    // The extent's own regime as the instance resolves it (max_lanes 0 = lanes left to the memory budget, the regime the
    // load decided in); a lane count inside it that a row decides is found by the row probes below.
    if (selects(max_context, max_lanes)) return {true, what + " selected in the extent's own regime (" + extent + ")"};
    std::string rows, met;
    for (const auto& row : engine.ladder) {
        if (row.lever != lever || row.incumbent || row.device != device || row.phase != phase) continue;
        if (!row.value.empty() && row.value != value) continue;
        const auto edge = ladder_min_context(row);
        const std::string band = std::to_string(row.min_context) + ".." + std::to_string(row.max_context) + " x " +
                                 std::to_string(row.min_lanes) + ".." + std::to_string(row.max_lanes);
        rows += (rows.empty() ? "" : ", ") + band;
        if (edge == 0U || (max_context != 0U && edge > max_context) || (max_lanes != 0U && row.min_lanes > max_lanes))
            continue;
        if (selects(edge, row.min_lanes)) met += (met.empty() ? "" : ", ") + band;
    }
    if (!met.empty()) return {true, what + " resident: requests in " + met + " (" + extent + ") select it"};
    return {false, "no " + std::string(device) + " " + (phase == Phase::prefill ? "prefill" : "decode") + " row of " +
                       what + " meets the extent " + extent + (rows.empty() ? std::string(" (no row)") : " (rows: " + rows + ")")};
}

// First defect of an engine's ladder rows (empty: none). With any timing receipt, every row of the table declares its
// implementation identities (identity_defect()). Every row names a judged lever of the table (lossy, or an exact
// schedule declared timed), a fast or turbo
// column whose cell is the row's value, a device, a receipt, a finite positive speedup, a noise margin in
// [0, 1) and ordered bands starting at context >= 1.
[[nodiscard]] inline std::string ladder_defect(const Engine& engine) {
    const std::string tag(engine.tag);
    for (const auto& lever : engine.table)
        if (lever.kind == Kind::bit_changing && lever.builtin == "1" && lever.omit_builtin_fingerprint)
            return tag + "/" + std::string(lever.name) + ": enabled bit-changing builtin must contribute to the fingerprint";
    // A table read with timing receipts declares the implementation identity of every value of every row.
    if (std::any_of(engine.ladder.begin(), engine.ladder.end(), [](const LadderRow& row) { return !row.incumbent; }))
        for (const auto& lever : engine.table)
            if (const auto defect = identity_defect(lever); !defect.empty())
                return tag + "/" + defect + ": no declared implementation identity";
    for (const auto& row : engine.ladder) {
        const std::string where = tag + "/" + std::string(row.lever) + "=" + std::string(row.value) + " " +
                                  std::string(name(row.tier)) + " (" + std::string(row.receipt) + ")";
        const Lever* lever = nullptr;
        for (const auto& candidate : engine.table)
            if (candidate.name == row.lever) lever = &candidate;
        if (lever == nullptr) return where + ": ladder row names no lever of the table";
        if (!ladder_judged(*lever)) return where + ": ladder row on an exact lever (not a timed schedule)";
        if (row.tier != Name::fast && row.tier != Name::turbo) return where + ": ladder rows are fast or turbo";
        const auto cell = lever->value[value_column(*lever, row.tier)];
        if (!row.refines.empty()) {
            // A band refinement refines the FAST column cell to the TURBO column value (TURBO still contains it).
            constexpr auto above = static_cast<unsigned>(Name::turbo);
            if (row.tier != Name::fast || row.refines != cell || above >= std::size(lever->value) ||
                row.value.empty() || row.value != lever->value[above] || row.value == cell || row.incumbent ||
                !row.joint.empty() || !row.promotion.empty() || !row.startup_backends.empty() || !row.band_bound)
                return where + ": band refinement must refine the FAST cell to the TURBO cell in a measured band";
        } else if (cell.empty() || (!row.value.empty() && row.value != cell))
            return where + ": ladder row value is not the tier's cell";
        if (row.serial_only && (row.incumbent || !row.startup_backends.empty() ||
                                row.min_lanes != 1U || row.max_lanes != 1U))
            return where + ": serial receipt requires a one-lane workload band";
        if (row.incumbent) {
            if (!row.promotion.empty()) return where + ": incumbent grant cannot be a promotion";
            if (row.receipt.empty()) return where + ": incumbent grant without a receipt";
            if (row.identity.empty()) return where + ": incumbent grant without the implementation identity it granted";
            if (!row.joint.empty()) return where + ": incumbent grant cannot be a paired row";
            continue;
        }
        if (!row.startup_backends.empty()) {
            if (row.value.empty() || row.receipt.empty() || !ladder_gain(row.speedup, row.noise) ||
                row.identity != declared_identity(lever->identity, row.value) || row.identity.empty() ||
                row.band_bound || !row.over.empty() || !row.joint.empty() || !row.promotion.empty())
                return where + ": malformed startup receipt";
            continue;
        }
        if (!row.joint.empty()) {
            if (row.value.empty() || !row.joint_scope.complete()) return where + ": paired row requires a complete execution scope";
            const auto same = [&](const Lever& candidate) { return candidate.name == row.joint; };
            const auto partner = std::find_if(engine.table.begin(), engine.table.end(), same);
            if (partner == engine.table.end() || partner->kind == Kind::exact || row.joint == row.lever)
                return where + ": paired row names no other lossy lever of the table";
        }
        if (row.joint.empty() && row.value.empty()) return where + ": timing row names no measured value";
        if (!row.promotion.empty()) {
            const auto capture = band_reference(row.over);
            if (!row.band_bound || !identity_token(row.promotion) || capture.prompt == 0 || capture.lanes == 0 ||
                capture.remainder.find(" settings=") == std::string_view::npos)
                return where + ": promotion requires a measured band and a complete captured execution";
        }
        if (row.band_bound && (!row.joint.empty() || !identity_token(row.identity)))
            return where + ": band receipt requires a single measured candidate and its implementation identity";
        const bool fixed_reference = row.joint.empty() && (!row.band_bound || !row.over.empty());
        if (fixed_reference && ladder_reference_execution(row.over).empty())
            return where + ": timing row without a versioned reference execution (LadderArms::over spelling)";
        if (fixed_reference && !row.over.ends_with(std::string(";tier=") + name(row.tier)))
            return where + ": timing row key names another tier";
        if (row.device.empty() || row.receipt.empty()) return where + ": ladder row without device or receipt";
        if (!valid_ladder_measurement(row.speedup, row.noise)) return where + ": invalid speedup or noise";
        if (row.min_context < 1 || row.min_context > row.max_context || row.min_lanes < 1 || row.min_lanes > row.max_lanes)
            return where + ": ladder row band empty or unordered";
        if (row.band_bound && (ladder_min_context(row) == 0 ||
                               row.band_evidence.lower_edge_unproven == band_edge_timed(row)))
            return where + ": band has no timing receipt at its lower edge or an explicitly narrowed measured floor";
    }
    return {};
}

// Probe regimes of an engine's ladder: every row's band corners and the regime just outside each edge, per device and
// phase, on the execution the row was measured on. A walker resolves every lossy lever of every tier there (strix ladder host test). Incumbent grants cover every
// regime: they add a fixed grid (both phases, unknown / short / long contexts, one and eight lanes, unknown device and
// the two device classes of this repository).
[[nodiscard]] inline std::vector<Regime> ladder_probes(const Engine& engine) {
    std::vector<Regime> out;
    if (std::any_of(engine.ladder.begin(), engine.ladder.end(), [](const LadderRow& row) { return row.incumbent; }))
        for (const auto phase : {Phase::prefill, Phase::decode})
            for (const std::uint64_t context : {0ULL, 1ULL, 4096ULL, 8192ULL, 8193ULL, 32768ULL, 131072ULL})
                for (const std::uint32_t lanes : {1U, 8U})
                    for (const std::string_view device : {std::string_view{}, std::string_view{"gfx1151"},
                                                          std::string_view{"sm_120"}})
                        out.push_back({phase, context, lanes, device});
    for (const auto& row : engine.ladder) {
        if (row.incumbent) continue;
        if (!row.startup_backends.empty()) {
            auto backends = row.startup_backends;
            while (!backends.empty()) {
                const auto comma = backends.find(',');
                out.push_back({.backend = backends.substr(0, comma), .startup_device = row.device});
                if (comma == backends.npos) break;
                backends.remove_prefix(comma + 1U);
            }
            continue;
        }
        const auto floor = ladder_min_context(row);
        if (floor == 0) continue;
        const std::uint64_t contexts[] = {row.min_context, floor, floor - 1, row.max_context, row.min_context - 1,
                                          row.max_context == kNoContextBound ? row.max_context : row.max_context + 1};
        const std::uint32_t lanes[] = {row.min_lanes, row.max_lanes, row.min_lanes - 1,
                                       row.max_lanes == kNoLaneBound ? row.max_lanes : row.max_lanes + 1};
        for (const auto context : contexts)
            for (const auto lane : lanes)
                if (lane >= 1) out.push_back({row.phase, context, lane, row.device,
                    row.band_bound && row.over.empty() ? kBandProbeExecution : ladder_reference_execution(row.over)});
    }
    return out;
}

// FAST gate ledger: one passing FAST quality-gate receipt for one lever value of one engine, kept as data next to the
// engine's profile table. The ledger, not the row's cell, is what says a value passed its gate, so a checker can see
// "gated but not selected": the resolved `fast` set must apply every ledger value, and every bit-changing fast cell
// marked qualified must have a ledger receipt (or belong to a word-qualified FAST bundle, strix/fast_profile.hpp
// Bundle::profile_receipt). Engines qualified per regime keep a regime ledger of RegimeGate rows (below).
struct FastGate {
    std::string_view lever;    // row name
    std::string_view value;    // the fast value the gate passed
    std::string_view receipt;  // gate receipt (public docs anchor)
};

// Regime ledger row: a FastGate receipt that holds only for prompts of [min_prompt_tokens, max_prompt_tokens] tokens
// (the longest prefill of the run). Inside a row's range the lever's fast cell reads as qualified; outside every row the
// engine table's own ready / provisional flags apply. The default lower bound 1 keeps "prompt length not known before
// load" (0) outside the row; a row with lower bound 0 also covers it. An empty value covers every value of the cell.
// Engines that qualify per weights / route / device / topology hold this row beside those keys
// (strix/profiles/qwen_dense_cuda.hpp, strix/profiles/hy4.hpp); the range and value test is regime_covers, shared.
inline constexpr std::uint64_t kNoPromptBound = ~std::uint64_t{0};
struct RegimeGate {
    std::string_view lever;
    std::string_view value;
    std::uint64_t min_prompt_tokens = 1;
    std::uint64_t max_prompt_tokens = kNoPromptBound;
    std::string_view receipt;
};
[[nodiscard]] constexpr bool regime_covers(const RegimeGate& row, std::string_view lever, std::string_view value,
                                           std::uint64_t prompt_tokens) {
    return row.lever == lever && (row.value.empty() || row.value == value) && prompt_tokens >= row.min_prompt_tokens &&
           prompt_tokens <= row.max_prompt_tokens;
}
[[nodiscard]] inline const RegimeGate* regime_gate(std::span<const RegimeGate> rows, std::string_view lever,
                                                   std::string_view value, std::uint64_t prompt_tokens) {
    for (const auto& row : rows)
        if (regime_covers(row, lever, value, prompt_tokens)) return &row;
    return nullptr;
}
// "" or " / prompt >= N" / " / prompt <= N" / " / prompt N..M": the range part of a receipt line.
[[nodiscard]] inline std::string regime_range_text(const RegimeGate& row) {
    const bool lo = row.min_prompt_tokens > 1, hi = row.max_prompt_tokens != kNoPromptBound;
    if (lo && hi) return " / prompt " + std::to_string(row.min_prompt_tokens) + ".." + std::to_string(row.max_prompt_tokens);
    if (lo) return " / prompt >= " + std::to_string(row.min_prompt_tokens);
    if (hi) return " / prompt <= " + std::to_string(row.max_prompt_tokens);
    return {};
}

// First ledger defect of `engine` (empty: none). `covered`: row names qualified by a word-qualified bundle receipt.
inline std::string fast_gate_defect(const Engine& engine, std::span<const FastGate> ledger,
                                    std::span<const std::string_view> covered = {}) {
    const std::string tag(engine.tag);
    for (const auto& gate : ledger) {
        const std::string where = tag + "/" + std::string(gate.lever) + "=" + std::string(gate.value);
        if (gate.receipt.empty()) return where + ": FAST gate ledger row without a receipt";
        const auto fast = static_cast<unsigned>(Name::fast);
        const Lever* lever = nullptr;
        for (const auto& row : engine.table)
            if (row.name == gate.lever) lever = &row;
        if (!lever) return where + ": FAST gate receipt names no profile row";
        if (lever->value[fast] != gate.value || !applied(column_admission(*lever, fast, false, false)))
            return where + ": gated but not registered for --profile fast (" + std::string(gate.receipt) + ")";
    }
    constexpr auto fast = static_cast<unsigned>(Name::fast);
    for (const auto& row : engine.table) {
        if (row.kind == Kind::exact || !row.ready[fast] || row.provisional[fast] || row.value[fast].empty() ||
            row.value[fast] == row.builtin)
            continue;
        bool receipted = false;
        for (const auto& gate : ledger) receipted = receipted || (gate.lever == row.name && gate.value == row.value[fast]);
        for (const auto name : covered) receipted = receipted || name == row.name;
        if (!receipted)
            return tag + "/" + std::string(row.name) + ": bit-changing fast cell marked qualified without a FAST gate receipt";
    }
    return {};
}

// TURBO nests FAST, table form: over a FAST cell that selects a value (not empty, not the builtin, not off) the TURBO cell
// is empty (it reads the FAST cell), the FAST value, a replacement that is neither the builtin nor off, or a builtin /
// off cell that a TURBO timing row of the engine's ladder measures (the regimes where it beats the FAST value). The
// resolver form is nest_turbo_over_fast(); this check names a table that spells the drop.
[[nodiscard]] inline std::string turbo_superset_table_defect(const Engine& engine) {
    constexpr auto fast = static_cast<unsigned>(Name::fast);
    constexpr auto turbo = static_cast<unsigned>(Name::turbo);
    for (const auto& row : engine.table) {
        const auto f = row.value[fast];
        const auto t = row.value[turbo];
        const auto drops = [&](std::string_view v) { return v == row.builtin || v == "off" || (!row.off.empty() && v == row.off); };
        if (f.empty() || drops(f) || t.empty() || t == f) continue;
        const bool measured = std::any_of(engine.ladder.begin(), engine.ladder.end(), [&](const LadderRow& l) {
            return l.lever == row.name && l.value == t && l.tier == Name::turbo;
        });
        if (drops(t) && !measured)
            return std::string(engine.tag) + "/" + std::string(row.name) + ": the TURBO cell '" + std::string(t) +
                   "' drops the FAST value '" + std::string(f) + "' (TURBO nests FAST)";
    }
    return {};
}

// Variables an adapter exports after resolution: every applied profile column, plus every row whose value the
// resolver canonicalized (`canonical`: e.g. a FAST bundle's expanded members, strix/fast_profile.hpp), so the
// execution readers see the same values as the receipt, the rank agreement and the cache identity.
template <class Keys>
inline std::vector<std::pair<std::string, std::string>> exports(const Resolution& resolution, const Keys& canonical) {
    std::vector<std::pair<std::string, std::string>> out;
    // Pure proposal: inspection may describe a pending weight request. Execution uses apply().
    for (const auto& e : resolution.entries)
        if (!e.lever->env.empty() && (applied(e.status) || canonical.contains(std::string(e.lever->env))))
            out.emplace_back(std::string(e.lever->env), e.value);
    // Under turbo: the cache namespace every cache-key builder appends (strix/turbo.hpp).
    if (resolution.is_turbo()) out.emplace_back(std::string(turbo::kCacheNamespaceEnv), resolution.cache_namespace());
    return out;
}

using Export = std::function<bool(const char*, const char*)>;
// Publishes the resolved value in the process LeverSet (strix/levers.hpp, read by strix::levers::raw) and, as the
// compatibility shim for read sites not yet converted, exports it to the process environment.
inline bool export_environment(const char* key, const char* value) { return ::strix::levers::publish_and_export(key, value); }
// Exports the switches the profile sets (status set / unqualified / provisional, env levers only; CLI-only levers:
// profile_args).
// Call right after argument parsing, before anything reads (and caches) those switches. Default exports nothing.
// Under turbo it also exports the cache namespace (turbo::kCacheNamespaceEnv) that every cache-key builder of the
// process appends, and refuses a weight request this build cannot honour (after --print-effective-config printed it).
inline void apply(const Resolution& resolution, const Export& put = export_environment) {
    resolution.weights.require_honoured();
    for (const auto& entry : resolution.entries) {
        const auto& lever = *entry.lever;
        if (lever.env.empty() || !applied(entry.status)) continue;
        if (!put(std::string(lever.env).c_str(), entry.value.c_str()))
            throw std::runtime_error("cannot export profile switch " + std::string(lever.env));
    }
    if (resolution.is_turbo() &&
        !put(std::string(turbo::kCacheNamespaceEnv).c_str(), resolution.cache_namespace().c_str()))
        throw std::runtime_error("cannot export " + std::string(turbo::kCacheNamespaceEnv));
}

// Options the profile adds to the app's arguments for CLI-only levers it sets ({option, value} each; put them
// in front of the user's arguments). Default adds none.
inline std::vector<std::string> profile_args(const Resolution& resolution) {
    std::vector<std::string> out;
    for (const auto& entry : resolution.entries) {
        const auto& lever = *entry.lever;
        if (!lever.env.empty() || lever.option.empty() || !applied(entry.status)) continue;
        out.emplace_back(lever.option);
        out.push_back(entry.value);
    }
    return out;
}

// Removes '--profile default|fast|quality|turbo' ('--profile=NAME'), '--allow-pending' and the turbo weight options
// (--turbo-weights, --turbo-weight-bits, --turbo-weights-pack), '--identity-variant ID[@V]' and each declared variant's
// own option (request_variant) from `args` into `inputs` and records
// (without removing) the table's lever options as explicit CLI values. Any other '--profile' token ('--profile' followed
// by something that is not a profile name, '--profile=OTHER') stays in `args` untouched, for the app's own parser: an
// older meaning (GLM kernel timing, MiniMax timed session) or a value of another option keeps working. Only a second
// profile name is an error.
inline void take_options(const Engine& engine, std::vector<std::string>& args, Inputs& inputs) {
    if (!valid_variants(engine.variants, engine.table))
        throw std::logic_error(std::string(engine.tag) + ": malformed identity variant declaration");
    std::vector<std::string> kept;
    kept.reserve(args.size());
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto equal = a.find('=');
        const std::string key = a.substr(0, equal);
        if (a == "--allow-pending") { inputs.allow_pending = true; continue; }
        if (key == kIdentityVariantOption) {  // consumed: the app never sees a variant switch, only the resolution
            std::string value;
            if (equal != std::string::npos) value = a.substr(equal + 1U);
            else if (i + 1 < args.size()) value = args[++i];
            if (value.empty()) throw std::invalid_argument(key + " requires a value");
            request_variant(engine, inputs, value, VariantOrigin::cli);
            continue;
        }
        bool alias = false;
        for (const auto& variant : engine.variants) alias = alias || (!variant.option.empty() && a == variant.option);
        if (alias) {
            request_variant(engine, inputs, a, VariantOrigin::cli);
            continue;
        }
        if (key == turbo::kWeightsOption || key == turbo::kBitsOption || key == turbo::kPackOption ||
            key == turbo::kProfilePackOption) {
            std::string value;
            if (equal != std::string::npos) value = a.substr(equal + 1U);
            else if (i + 1 < args.size()) value = args[++i];
            if (value.empty()) throw std::invalid_argument(key + " requires a value");
            auto& slot = key == turbo::kWeightsOption ? inputs.weights.source :
                key == turbo::kBitsOption ? inputs.weights.bits :
                key == turbo::kPackOption ? inputs.weights.pack : inputs.weights.profile_pack;
            slot = value;
            continue;
        }
        if (key == "--profile") {
            std::string value;
            if (equal != std::string::npos) value = a.substr(equal + 1U);
            else if (i + 1 < args.size()) value = args[i + 1];
            // '--profile WORD' with a plain word that is not a profile name is a typo ('--profile fastt'); a path, a
            // NAME:... session, an option ('--profile --x') or a '--profile=...' token belongs to the app.
            if (equal == std::string::npos && !value.empty() && !is_name(value) && value.find_first_of("-:/.=") == std::string::npos)
                throw std::invalid_argument("--profile must be exact (default), fast, quality or turbo (got '" + value + "')");
            if (is_name(value)) {
                if (inputs.profile) throw std::invalid_argument("duplicate --profile");
                inputs.profile = parse(value);
                if (equal == std::string::npos) ++i;
                continue;
            }
        }
        kept.push_back(a);
        const Lever* lever = nullptr;
        for (const auto& row : engine.table) if (!row.option.empty() && key == row.option) lever = &row;
        if (lever == nullptr) continue;
        // The app parses its own option too (it stays in args); the last spelling wins, as in the app's parser.
        std::string value;
        if (equal != std::string::npos) value = a.substr(equal + 1U);
        else if (i + 1 < args.size()) kept.push_back(value = args[++i]);
        inputs.cli.emplace_back(std::string(lever->name), value);
    }
    args = std::move(kept);
}

inline std::string hex_identity(std::uint64_t value) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(value));
    return buf;
}

// Numerical compatibility and execution provenance are deliberately independent.
// Empty fields mean unknown, never a proof that two executions are compatible.
struct NumericalIdentity {
    std::string arithmetic_contract;
    std::string model_sha256;
    std::string pack_hash;
    std::string table_hash;
    std::string state_format;
    std::string prefill_lineage;
    std::string reduction_plan;

    [[nodiscard]] std::uint64_t id() const {
        auto h = host_fnv::field(host_fnv::offset64, "strix-numerical-identity/v1");
        for (const auto* value : {&arithmetic_contract, &model_sha256, &pack_hash, &table_hash,
                                  &state_format, &prefill_lineage, &reduction_plan})
            h = host_fnv::field(h, *value);
        return h;
    }
    [[nodiscard]] std::string json() const {
        return "{\"id\":" + json_string(hex_identity(id())) +
            ",\"arithmetic_contract\":" + json_string(arithmetic_contract) +
            ",\"model_sha256\":" + json_string(model_sha256) +
            ",\"pack_hash\":" + json_string(pack_hash) +
            ",\"table_hash\":" + json_string(table_hash) +
            ",\"state_format\":" + json_string(state_format) +
            ",\"prefill_lineage\":" + json_string(prefill_lineage) +
            ",\"reduction_plan\":" + json_string(reduction_plan) + "}";
    }
};

struct ExecutionReceipt {
    std::string engine;
    NumericalIdentity identity;
    std::string implementation;
    std::string build;
    std::string kernel;
    std::string device;
    std::string topology;
    std::string command;  // canonical invocation when supplied by the harness
    // Ordered named digests; duplicate names are rejected rather than ambiguous JSON.
    std::vector<std::pair<std::string, std::string>> digests;

    [[nodiscard]] std::string json() const {
        std::string hashes;
        for (std::size_t i = 0; i < digests.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j)
                if (digests[j].first == digests[i].first)
                    throw std::invalid_argument("duplicate receipt digest: " + digests[i].first);
            if (!hashes.empty()) hashes += ',';
            hashes += json_string(digests[i].first) + ':' + json_string(digests[i].second);
        }
        return "{\"schema\":\"strix-engine-receipt/v1\",\"engine\":" + json_string(engine) +
            ",\"identity\":" + identity.json() +
            ",\"implementation\":" + json_string(implementation) +
            ",\"build\":" + json_string(build) + ",\"kernel\":" + json_string(kernel) +
            ",\"device\":" + json_string(device) + ",\"topology\":" + json_string(topology) +
            ",\"command\":" + json_string(command) +
            ",\"digests\":{" + hashes + "}}";
    }
    [[nodiscard]] std::string witness() const { return "strix-engine-witness " + json() + "\n"; }
};

}  // namespace strix::profile
