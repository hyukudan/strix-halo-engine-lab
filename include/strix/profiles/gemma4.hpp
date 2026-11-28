#pragma once

#include "strix/engine_profile.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Product profiles: one name selects every lever's switch.
//   default  exact g4-v1 decode, MTP drafter (auto), exact prefill
//   fast     named bit-changing identities (int8 activations, WMMA prefill) + drafter, once qualified
//   quality  EXL3 pack route + drafter
//   turbo    inherits fast until a faster composition has a measured regime
// Each lever is one table row (profile.cpp). A profile column that is not qualified yet
// (`ready = false`: owner branch not merged, gate not passed, promotion open) is pending: it is never
// applied and never makes the profile refuse; the builtin keeps running, the receipt lists the row with
// its declared target and one stderr line says so. The profile applies every ready row. `--allow-pending`
// (or STRIX_G4_PROFILE_ALLOW_PENDING=1) applies a pending column whose implementation exists in this
// build (`runnable`) for benchmarking only, and stamps receipts "unqualified: <rows>". An explicit
// environment variable or CLI option always wins over the profile and is recorded as explicit (or `off`).
// Refusals: a required asset that is missing (QUALITY without --exl3-arm), an explicit request for a
// value whose code is not in this build, and a bench whose only fallback is itself unqualified.
namespace strix::gemma4::profile {

using strix::profile::Name;
using strix::profile::name;
enum class App : unsigned { engine = 1, decode_bench = 2, prefill_bench = 4 };
using strix::profile::Kind;
using strix::profile::kind_name;

struct Lever {
    std::string_view name{};               // receipt key
    std::string_view env{};                // switch the profile sets (or reads only, see `off`)
    std::string_view option{};             // CLI option that overrides the lever
    std::array<std::string_view, strix::profile::kProfileColumns> value{}; // default, fast, quality, turbo
    std::string_view builtin{};            // behaviour of this build with the switch unset
    std::array<bool, strix::profile::kProfileColumns> required{}; // asset levers: refuse when the asset is missing
    std::array<bool, strix::profile::kProfileColumns> ready{};    // qualified and present; false: pending
    std::array<bool, strix::profile::kProfileColumns> runnable{}; // a pending column's implementation exists in this build
    Kind kind = Kind::exact;
    unsigned apps = 0;                     // mask of App values the lever concerns
    bool asset = false;                    // the value is a path the app supplies (option or discovery)
    bool builtin_unqualified = false;      // the build's fallback is itself unqualified: a pending column refuses
    std::string_view target{};             // declared target of a pending column (receipt, stderr); empty: the value
    std::string_view off{};                // value of `env` (or the option) that switches the lever off;
                                           // such an env is only read, never exported
    std::string_view source{};             // owner commit/branch and, when pending, what it waits for
    strix::profile::Identities identity{}; // declared identity per value (strix::profile::Lever::identity)
};
[[nodiscard]] std::span<const Lever> levers();

enum class Status { set, explicit_env, explicit_cli, builtin, pending, unqualified, absent, off };
[[nodiscard]] const char* status_name(Status status);

struct Entry {
    const Lever* lever = nullptr;
    std::string value{};  // effective value (explicit, profile, discovered asset or builtin)
    Status status = Status::set;
    std::string target{}; // pending: the declared target that is not applied yet
    std::string ladder{};
    std::string ladder_reference{};  // the reference its timing rows must name (LadderRow::over)
};
struct Resolution {
    Name name = Name::standard;
    App app = App::engine;
    bool allow_pending = false;
    std::vector<Entry> entries;
    [[nodiscard]] const Entry* find(std::string_view lever) const;
    // True when the lever is on with a non-builtin value from the profile or an explicit setting.
    [[nodiscard]] bool active(std::string_view lever) const;
    // {"profile":...,"app":...,"qualification":...,"drafter":...,"levers":{...},"pending":[...],"unqualified":[...]}
    [[nodiscard]] std::string json() const;
    // Receipt summary of the `draft` lever: "on (<path>)", "absent", "off (switch)", "pending (...)".
    [[nodiscard]] std::string drafter() const;
    // One line per pending row: "profile fast: prefill_route pending g4-wmma-pf-v2 (exact runs)".
    [[nodiscard]] std::vector<std::string> notices() const;
    // "qualified", or "unqualified: <rows>" when --allow-pending ran pending columns.
    [[nodiscard]] std::string qualification() const;
};

[[nodiscard]] Name parse(std::string_view value); // shared tier words
[[nodiscard]] const char* app_name(App app);

using strix::profile::Lookup;
using strix::profile::Pairs;
struct Inputs {
    Pairs cli;                  // levers set on the command line: {lever name, value}
    Pairs assets;               // discovered assets for asset levers: {lever name, path}
    Lookup env;                 // environment lookup; empty: the process environment
    bool allow_pending = false; // --allow-pending; STRIX_G4_PROFILE_ALLOW_PENDING=1 also enables it
    strix::profile::Regime regime{};
    std::span<const strix::profile::LadderRow> ladder{};
};
// Throws std::invalid_argument naming the pending piece when a required column is unavailable.
[[nodiscard]] Resolution resolve(Name profile, App app, const Inputs& inputs = {}, std::span<const Lever> table = levers());
// The server (prepare_serve) resolves at start with no decode regime (decode_attention = its builtin, exact); the
// TURBO band rows of decode_attention then decide per request: the coordinator binds each stream with the request's
// prompt length and the live lane count and the stream reads its own form (the shared attention pass dispatches per
// row), through the same resolve() call and regime the one-prompt CLI uses (runtime.cpp server_decode_bands).
inline constexpr std::string_view dattn_form_value = "g4-dattn-f2";
inline constexpr std::string_view dattn_band_text = "TURBO, gfx1151, 8,192..65,536 prompt tokens, one live request";
// Whether a run spells the promotion key (Regime::promotion_execution): this engine's ladder rows hold a sealed promotion
// row, or `request` (the value of STRIX_PROMOTION_KEY) is "1". Only then the run reads its pack content identity.
[[nodiscard]] bool promotion_key_wanted(std::string_view request);
// Exports the switches of entries with status `set` or `unqualified` to the process environment
// (never asset or off-switch levers). Call before anything reads (and caches) those switches.
void apply(const Resolution& resolution);

// Partial profile receipt: preserves the caller's numerical identity verbatim; unknown fields stay empty.
// No execution owner is resolved here, so no DEFAULT/FAST contract or device implementation is inferred.
// contracts/g4_identity.hpp declares base g4-v1 (separate mul/add, gradual underflow);
// callers may bind it explicitly when it is the actual admitted contract. This adapter executes no reference.
[[nodiscard]] strix::profile::ExecutionReceipt host_receipt(strix::profile::NumericalIdentity known = {});

// Prompt prefill route for STRIX_G4_PREFILL_IDENTITY (exact|v1|v2|a8|fast) and the pack: "fast" (the fast
// profile's value) runs g4-wmma-pf-v1 only on a GGUF pack whose general.file_type is 15 (MOSTLY_Q4_K_M), the
// pack type its held-out qualification covers, and prefill-exact on any other pack (Q4_K_S, BF16, ...); EXL3
// packs keep their own route. Returns "exact", "v1", "v2" or "a8"; throws on an unknown value.
inline constexpr std::int32_t gguf_file_type_q4_k_m = 15;
[[nodiscard]] std::string_view prefill_route(std::string_view requested, std::int32_t gguf_file_type, bool exl3_pack);
struct PrefillRouteChoice { std::string_view route; std::string notice; };
// A8 prefill requires g4-a8-v1 decode; empty decode identity means g4-v1. (Under a FAST decode attention such as
// g4-dattn-f2 the route still runs, but its prompt rows no longer equal the decode rows: prefill_matches_decode is false.)
[[nodiscard]] PrefillRouteChoice prefill_route_for_decode(std::string_view route, std::string_view decode_identity);

// Argument helper for apps whose legacy bare `--profile` means kernel profiling:
// `--profile default|fast|quality` consumes the value and returns true; a bare
// `--profile` (followed by another option or nothing) returns false.
[[nodiscard]] bool take_option(int argc, char** argv, int& i, std::optional<Name>& out);

} // namespace strix::gemma4::profile
