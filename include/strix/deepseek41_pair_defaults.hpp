#pragma once
#include <strix/weight/family.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "strix/engine_profile.hpp"
#include "strix/profile/decline.hpp"
#include "strix/session/kv_precision.hpp"

// Two-node (TP2 pair) defaults of the deepseek41 apps: the plain invocation resolves to the measured production
// command of the 2026-10-26 qualification run, so nobody has to
// pass the production environment or flags by hand.
//
//   strix-deepseek41-{rank,batch,serve} MODEL.gguf --rank R --transport usb4auto     (prefill: --transport usb4-auto)
//
// resolves, before any argument or environment variable is read, to:
//   environment (every app but prefill): STRIX_DS41_OVERLAY=<packs>/c-u6.gguf STRIX_DS41_CB4=1
//     STRIX_DS41_TRELLIS=<packs>/ours-K4 STRIX_DS41_TRELLIS_MIX=head=<packs>/ours-K5 STRIX_DS41_TRELLIS_SITES=all
//     STRIX_DS41_TRELLIS_DENSE_FULL=1 STRIX_DS41_TRELLIS_HEADOUT=1
//   prefill: STRIX_DS41_OVERLAY + STRIX_DS41_CB4 as above and STRIX_DS41_EXPERT_TP=0 (the EP prefill, no trellis sites)
//   rank / batch on two ranks: --tp-attention --engram-direct
//   serve: --peer-timeout 120 --prefill-path device --slots 8 --prefill-rows auto (largest piece both ranks admit)
//     --dspark <model dir>/*-DSpark-MXFP4.gguf --dspark-vocab auto:<packs>/vocab
// Overlay discovery is independent: missing c-u6.gguf does not disable mix-B.
// mix-B requires both trellis directories and a linked dense_r1 library.
// --print-effective-config states the source of each (discovered / explicit / off / missing / baseline) and the reason.
// <packs> is STRIX_DS41_PACKS when set, else <model dir>/packs, else the model's directory.
//
// The defaults go in front of the user's arguments, so any flag given on the command line wins (the parsers keep
// the last value); an environment variable that is already set is never changed. Off switches, one per item:
//   STRIX_DS41_OVERLAY=0 (overlay + CB4), STRIX_DS41_TRELLIS=0 (every trellis variable), STRIX_DS41_PACKS=0 (both),
//   --no-tp-attention, --engram-mapped, serve --no-dspark / --dspark-vocab full / explicit --slots, --prefill-rows,
//   --peer-timeout, --prefill-path; and the code defaults of the same gates, each with its own =0 (see
//   baseline_off_items()).
// Master switch STRIX_DS41_BASELINE=1: nothing above is added and every item adopted on 2026-10-25/26 is switched off
// (=0, unless set explicitly): the plain invocation runs as it did before, without those items.
// A precondition that does not hold (a pack, the draft or the vocabulary not found, a build without the dense_r1
// trellis library, one rank) drops that item with one notice line on stderr; it never fails the run.
// Automatic serving sessions require a GPU-qualified route and memory/disk admission. The qualification
// allowlist is empty. STRIX_SESSION_CACHE=0, --session-cache off and STRIX_DS41_BASELINE disable sessions.
// One-shot rank commands remain explicit.
// --print-effective-config prints the resolved environment and arguments and exits before any device work.
//
// Product profile (every app): '--profile exact|fast|turbo' (strix/engine_profile.hpp). Both ranks must agree
// on the tier and its explicit switches. Prefill admission waits for an eligible request and rank agreement.
namespace strix::deepseek41 { struct PrefillOptions; }
namespace strix::serve { struct PrefillGroupPolicy; }

namespace strix::deepseek41::pair_defaults {
// KV precision (--kv, strix/session/kv_precision.hpp): the model defines its KV numerics (FP8 sliding-window ring, FP4
// compressed cache; strix/ds41_attention.hpp). fp8 is native in every tier; no other precision has a path.
inline constexpr ::strix::session::kv_precision::Caps kKvCaps{"deepseek41-pair", ::strix::session::kv_precision::Precision::fp8, 0U,
    "ds41-fp8-ring+fp4-compressed (model-defined)", {}, "the KV format is defined by the model"};

enum class App { rank, batch, prefill, serve };

struct DsparkSettings {
    bool copy_rows8 = false;
    bool arbiter = false;
};
// Device-independent switch registration, also used before inspection exits.
// Lookup admission still controls whether BatchSpeculator applies these settings.
DsparkSettings resolve_dspark_settings();

struct Build {
    bool trellis_dense_r1 = false;  // linked against a trellis library with the dense-r1 API (STRIX_DS41_TRELLIS_API)
};
// The app's own build (STRIX_DS41_PAIR_DENSE_R1 comes with strix_ds41_trellis_hip when it links dense_r1).
inline Build this_build() {
#if defined(STRIX_DS41_PAIR_DENSE_R1)
    return Build{true};
#else
    return Build{false};
#endif
}

// Filesystem questions of the resolver (a fake in the unit test).
struct Probe {
    std::function<bool(const std::string&)> file, dir;
    std::function<std::uint64_t()> available_memory;
    // MemAvailable less the shared host floor (strix/host_memory.hpp floor_bytes); unset = no floor (fakes, Windows).
    std::function<std::uint64_t()> usable_memory;
    // Creates/probes a private cache directory; zero means unavailable.
    std::function<std::uint64_t(const std::string&)> writable_space;
    std::function<std::vector<std::string>(const std::string&)> list;  // file names in a directory
    // Optional checkpoint revision probes (empty when unset or unreadable; Effective wires real file readers).
    std::function<std::string(const std::string&)> gguf_source_revision;
    std::function<std::string(const std::string&)> trellis_source_revision;
};

struct SessionDefaults {
    bool enabled = false, disk = false;
    std::uint64_t ram_bytes = 0, disk_bytes = 0, max_parked = 8;
    std::string directory, reason;
};

struct Resolved {
    SessionDefaults session;
    std::vector<std::string> args;                            // argv[1..] after the defaults
    std::vector<std::pair<std::string, std::string>> set_env;  // set (they were unset)
    std::vector<std::string> unset_env;                        // a path variable given as =0: removed
    std::vector<std::string> notices;                          // one line each
    // Provenance of the production packs, printed as "packs ..." by describe(): one "overlay source=..." and one
    // "trellis source=..." line (discovered | explicit | off | missing | baseline) with the path or the reason.
    std::vector<std::string> packs;
    // Set switches of shared multipliers this engine does not bind (strix/family_unbound_levers.hpp); empty when unset.
    std::vector<strix::profile::Decline> declines;
    bool print_only = false;                                   // --print-effective-config (removed from args)
    std::optional<strix::profile::Resolution> profile;         // --profile (removed from args); always resolved
    strix::session::kv_precision::Resolution kv;
    // STRIX_DS41_DECODE_XPORT as BatchForward resolves it (strix/ds41_decode_xport.hpp): "communicator" / "channel",
    // then the origin ("default" / "explicit"). One rule for CLI, serve and engine; both ranks also agree at load.
    std::string decode_xport;
    std::string serve_prefill_group;
    std::shared_ptr<const strix::weight::FamilyPlans> weight_plans{};
};

using Getenv = std::function<const char*(const char*)>;

// Explicit session requests use the native server until the cohort supports
// the same persisted state contract.
[[nodiscard]] bool serve_sessions_requested(std::span<const std::string> args, const char* setting);
[[nodiscard]] strix::serve::PrefillGroupPolicy serve_prefill_group_policy(bool cohort, const Getenv& env);

const char* app_name(App app);
// The product-profile table of the pair apps (deepseek41_pair_profile_table.hpp).
const strix::profile::Engine& profile_engine();
// JSON of this process's resolved profile ("" before Effective ran): the serve's capabilities and receipts.
const std::string& profile_json();
// This process's resolved profile (Effective ran first): two-rank apps check it against the peer
// (strix::profile::check_peer) on their control channel right after the communicator exists.
const strix::profile::Resolution& profile_resolution();
// Resolves this process's profile at `tier` from the process environment and records it, like Effective but without
// the rest of it: no environment, argument, session or notice changes. For a measurement app that keeps its own
// configuration and asks DevicePrefill::run_full_prompt for the tier's voted band route (the prefill quality runner).
const strix::profile::Resolution& use_profile(strix::profile::Name tier);
// The ordinary execution (ladder_execution) and the promotion key (PrefillOptions::promotion known: pack / route /
// ranks first in its settings; else empty) of one pair prefill request, over the same device product.
struct PrefillExecutions {
    std::string execution, promotion;
};
[[nodiscard]] PrefillExecutions prefill_executions(const PrefillOptions& options, std::uint64_t prompt_tokens, std::uint32_t lanes,
                                                   std::string_view device_product);
// Fresh whole-prompt device prefill only. The adapter supplies its measured reference route, the live lane count of
// the pass (sequences in one prefill forward) and runtime device facts; the band rows bound the lanes.
// A drafter seed (options.draft_rows, the serve's DSpark: 128 rows) is admitted up to the replay bound when the band
// also resolves a decoder_replay bound R >= draft_rows: plan_bounded_replay runs every decoder row from the cut, which
// holds any seed <= R, so the seed adds no row and the logits and state stay the CLI's bits.
// Without a replay row the seed widens the exact cone by its rows (the captured last layers) and D1 still applies; a
// replay bound below the seed declines.
std::optional<strix::profile::Resolution> resolve_prefill_profile(const strix::profile::Resolution& startup,
    const PrefillOptions& options, std::uint64_t prompt_tokens, std::uint32_t lanes, std::string_view device_product,
    bool measured_reference);
// The first term of the measured composition a request misses (empty: resolve_prefill_profile resolves the band rows).
// Every decline is named: the device prefill's route line, the served receipt and the serve's startup band line.
[[nodiscard]] std::string prefill_profile_decline(const strix::profile::Resolution& startup, const PrefillOptions& options,
    std::uint64_t prompt_tokens, std::string_view device_product, bool measured_reference);
// The decoder_replay bound R a value / a resolution sets: 0 when off ("0") or absent; otherwise the bound the run
// executes (a multiple of 128, at least ds41::bounded_replay_min_rows). Any other value throws std::invalid_argument.
// The drafter seed bound is this R (seed <= R), never a separate literal.
[[nodiscard]] std::uint32_t replay_rows_from_value(std::string_view value);
[[nodiscard]] std::uint32_t resolved_replay_rows(const strix::profile::Resolution& resolution);
// The prompt lengths the startup tier's whole-prompt band rows cover (d1_prefill, ladder_rows): FAST and TURBO (which
// nests FAST) without an explicit or switched-off profile entry, else {0, 0}. Startup facts only: the device, the
// live lanes and both ranks still decide each request in DevicePrefill::run_full_prompt.
struct PromptBand {
    std::uint32_t min = 0, max = 0;
    [[nodiscard]] constexpr bool covers(std::uint32_t tokens) const noexcept { return max != 0U && tokens >= min && tokens <= max; }
};
PromptBand whole_prompt_band(const strix::profile::Resolution& startup);
// Whether a run spells the promotion key (Regime::promotion_execution): this table holds a sealed promotion row, or
// `request` (STRIX_PROMOTION_KEY) is "1". Only then the binary reads its pack content identity (PrefillOptions::promotion).
[[nodiscard]] bool promotion_key_wanted(const char* request);
// The largest whole prompt the band asks the served device prefill to hold in one piece (0: none).
[[nodiscard]] constexpr std::uint32_t whole_prompt_capacity(PromptBand band, std::uint32_t context) noexcept {
    return band.max != 0U && band.min <= context ? (band.max < context ? band.max : context) : 0U;
}
// A versioned D1 prefix may be resumed only on a single text run. The whole prompt must fit the
// mirrors. An explicit reach bound can split the run, and parked sessions also contain decoded rows.
[[nodiscard]] constexpr bool served_d1_prefix(PromptBand band, std::uint32_t prompt_tokens, std::uint32_t capacity,
    std::uint32_t block, bool inrun, std::uint32_t reach, bool session_disk) noexcept {
    return band.covers(prompt_tokens) && prompt_tokens <= capacity / 8U * 8U && block != 0U && block % 8U == 0U &&
           inrun && reach == 0U && !session_disk;
}
// A fresh whole prompt or the entire remaining suffix of a D1 prefix. A prefix directory is safe
// only with the pinned route. The unversioned session disk and virtual image rows stay outside it.
[[nodiscard]] constexpr bool served_full_prompt(std::uint32_t at, std::uint32_t end, std::uint32_t prompt_tokens,
    bool image_rows, bool disk_state, bool pinned = false) noexcept {
    return at < end && end == prompt_tokens && !image_rows && (pinned || (at == 0U && !disk_state));
}
// Only capacity cuts of cold text can start a piece chain. Later pieces inherit the
// first paired vote, including a short tail outside the standalone D1 band.
inline constexpr std::uint32_t kD1PieceMinRows = 2048U;
[[nodiscard]] constexpr bool served_d1_piece(PromptBand band, bool turbo, std::uint32_t at, std::uint32_t end,
    std::uint32_t total, std::uint32_t capacity, bool previous_d1, bool image_rows, bool disk_state,
    std::uint32_t budget) noexcept {
    return turbo && band.covers(total) && total > capacity && capacity >= kD1PieceMinRows &&
           !image_rows && !disk_state && budget == 0U && (at == 0U || previous_d1) &&
           at < end && end <= total && end - at <= capacity && (end == total || end % 8U == 0U);
}
// In-run checkpoints widen the decoder cone without cutting a piece. The no-capture planner also
// uses this limit as an absolute block boundary, so round the full length even on a suffix hit.
[[nodiscard]] constexpr std::uint32_t served_piece_rows(std::uint32_t piece_rows, std::uint32_t capacity_rows,
    std::uint32_t prompt_tokens, PromptBand band, std::uint32_t resume, bool image_rows, bool disk_state,
    bool capture, bool pinned = false) noexcept {
    if (!band.covers(prompt_tokens) || prompt_tokens > capacity_rows || (capture && !pinned) ||
        !served_full_prompt(resume, prompt_tokens, prompt_tokens, image_rows, disk_state, pinned)) return piece_rows;
    const auto rows = prompt_tokens > 0xFFFFFFF7U ? 0U : (prompt_tokens + 7U) / 8U * 8U;
    return rows <= capacity_rows && rows > piece_rows ? rows : piece_rows;
}
// Why a served request inside the band does not reach run_full_prompt. A task may stop mid-piece.
[[nodiscard]] constexpr const char* served_route_decline(std::uint32_t at, std::uint32_t end, std::uint32_t prompt_tokens,
    PromptBand band, bool image_rows, bool disk_state, bool task, bool pinned = false) noexcept {
    if (!band.covers(prompt_tokens)) return nullptr;
    if (at != 0U && !pinned) return "served route: resumed from the prefix cache";
    if (image_rows) return "served route: image rows";
    if (disk_state && !pinned) return "served route: disk tier";
    if (task) return "served route: phase-B unit task";
    if (end != prompt_tokens) return "served route: prompt cut into pieces (capacity or cache capture)";
    return nullptr;
}
// The wire decision is made before enabling D1. Zero is a decline, including a rank unable to allocate mirrors.
inline bool paired_d1(std::uint64_t local, std::uint64_t peer) noexcept { return local != 0 && local == peer; }
// The code defaults adopted on 2026-10-25/26 that STRIX_DS41_BASELINE=1 switches off (variable, value).
const std::vector<std::pair<std::string, std::string>>& baseline_off_items();
// Empty ON means leave the app/kernel builtin untouched; OFF is baseline export.
std::span<const strix::profile::DefaultItem> default_items();
// Host provenance only, never a complete startup execution witness. The execution
// owner supplies the admitted numerical contract (e.g. ds41-exact-v1 versus
// ds41-expert-tp2-i1152-v1), assets and lineage; unresolved fields stay empty.
strix::profile::ExecutionReceipt host_receipt(App app, const Resolved& resolved,
                                             strix::profile::NumericalIdentity identity = {});
// The tier strix-deepseek41-serve resolves with no --profile word: models/deepseek-v4.1-flash.toml presets.default.
// The measurement apps (rank, batch, prefill) keep the exact tier without a word.
inline constexpr strix::profile::Name kImplicitServeProfile = strix::profile::Name::fast;
// implicit_profile: the tier of a run with no --profile word and no STRIX_DS41_BASELINE (unset: the exact tier).
Resolved resolve(App app, const std::vector<std::string>& args, const Getenv& env, const Probe& probe, const Build& build,
                 const strix::session::kv_precision::Request& kv_request = {},
                 std::optional<strix::profile::Name> implicit_profile = {});
// The printed form of --print-effective-config: "app", then every set/unset variable and argument, one per line.
std::string describe(App app, const Resolved& r);

// Process side: resolve against the real environment and filesystem, apply the environment, print the notices
// (--print-effective-config: print and exit 0) and replace argc / argv (storage owned by the returned object).
class Effective {
public:
    Effective(App app, int& argc, char**& argv, const Build& build);

private:
    std::vector<std::string> storage_;
    std::vector<char*> ptrs_;
};

}  // namespace strix::deepseek41::pair_defaults
