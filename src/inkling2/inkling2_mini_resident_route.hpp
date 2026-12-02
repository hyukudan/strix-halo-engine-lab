#pragma once

#include "strix/env_flags.hpp"
#include "strix/model_data/inkling2_mini.hpp"

#include "strix/exec/descriptor.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/moe_route_prune.hpp"
#include "strix/graph/rows_plan.hpp"
#include "strix/serve/decode_form.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2 {

inline constexpr unsigned kMiniMaxVerifyRows = 8U;
inline constexpr unsigned kMiniWideVerifyRows = graph::kVerifyRowsMax;

constexpr unsigned mini_verify_limit(bool requested, bool packed) noexcept {
    return requested && packed ? kMiniWideVerifyRows : kMiniMaxVerifyRows;
}

inline unsigned mini_verify_limit(bool packed) {
    return mini_verify_limit(envcfg::flag("STRIX_INKLING_VERIFY16", false), packed);
}

// Decode expert form default of the command line (and of a server running its route through the served route lever,
// kMiniServedCliRoute): the packed one-row form (moe_core::microscaled_r1), whose row bits equal a one-row launch at any
// cohort width. --grouped-decode selects the grouped tile kernel on the command line and on a CUDA server
// (mini_served_packed_decode); a HIP server without the lever or an explicit form keeps its incumbent grouped decode.
inline constexpr bool kMiniPackedDecodeDefault = true;

// The same value from the two flags, through the resolver the command line also calls (serve::resolve_decode_form).
constexpr bool mini_packed_decode(bool packed_flag, bool grouped_flag) {
    return ::strix::serve::resolve_decode_form(packed_flag, grouped_flag, kMiniPackedDecodeDefault);
}

constexpr const char* mini_decode_form_name(bool packed_decode) noexcept { return packed_decode ? "packed" : "grouped"; }

// Served decode expert form, fixed at decoder construction. HIP: the packed form only with the admitted served route
// lever (`cli_route`, which also packs cohort rows); without it the incumbent grouped form. CUDA: the packed form, as the
// command line (RTX q36, origin/main: CLI grouped 66.3 vs packed 89.1 tok/s, served C1 66.5 = the grouped form): every
// decode row runs the packed one-row body at any cohort width (mini_packed_cohort_rows), so every lane's bits equal its
// lone packed run (cohort-lanes fixture, widths 2..17), and prefill rows keep the grouped tile (mini_resident_chunk_route
// with grouped_prefill). The CUDA server takes the command line's flags through the same resolver (--grouped-decode = the grouped form for a lone
// lane too; naming both is refused). HIP admits an explicit form through the server resolver.
constexpr bool mini_served_packed_decode(bool hip, bool cli_route, bool packed_flag = false, bool grouped_flag = false) {
    return ::strix::serve::resolve_decode_form(packed_flag, grouped_flag, !hip || cli_route);
}

inline constexpr auto kMiniGroupedDecodeMinSlots =
    static_cast<unsigned>(model_data::inkling2_mini::moe::grouped_decode_min_slots);

constexpr bool mini_packed_decode_for_slots(bool hip, unsigned slots) noexcept {
    return hip && slots < kMiniGroupedDecodeMinSlots;
}

using MiniAppendKind = serve::ResidentAppendKind;

namespace mini_route_prune_data = model_data::inkling2_mini::moe::route_prune;
inline constexpr auto kMiniRoutePruneFirst = model::narrow<unsigned>(mini_route_prune_data::first_visit);
inline constexpr auto kMiniRoutePruneEnd = model::narrow<unsigned>(mini_route_prune_data::end_visit);
inline constexpr auto kMiniRoutePruneKeep = model::narrow<unsigned>(mini_route_prune_data::keep);
static_assert(kMiniRoutePruneFirst < kMiniRoutePruneEnd);
static_assert(kMiniRoutePruneKeep > 0U && kMiniRoutePruneKeep < model_data::inkling2_mini::dims::top_k);

constexpr moe_core::RoutePrune mini_route_prune_for_visit(bool enabled, MiniAppendKind kind, unsigned logical_visit) {
    if (!enabled || kind == MiniAppendKind::prefill ||
        logical_visit < kMiniRoutePruneFirst || logical_visit >= kMiniRoutePruneEnd) return {};
    return {moe_core::RoutePrune::cap, static_cast<float>(kMiniRoutePruneKeep),
            mini_route_prune_data::renorm ? 1U : 0U};
}

inline void require_mini_route_prune_decode(bool selected, bool packed) {
    if (selected && !packed)
        throw std::invalid_argument("STRIX_INK_ROUTE_PRUNE=1 requires packed Inkling decode");
}

struct MiniResidentRoute {
    unsigned attention_rows;
    bool packed_moe;
    bool step_graph;
};

// With packed decode a lone decode row and every verify row run the packed expert form. A multi-row decode (a cohort
// of more than kMiniMaxVerifyRows lanes) runs it only with packed cohort rows (the served route lever; every packed CUDA
// decoder, mini_packed_cohort_rows); prefill chunks of more than one row keep the grouped tile kernel (CUDA: every
// prefill chunk, mini_resident_chunk_route).
constexpr MiniResidentRoute mini_resident_route(MiniAppendKind kind, unsigned rows,
                                                bool packed_decode, bool allow_graph, bool cohort_rows = false) {
    const bool verify = kind == MiniAppendKind::verify;
    return {
        verify ? 1U : rows,
        packed_decode && (rows == 1U || verify || (cohort_rows && kind == MiniAppendKind::decode)),
        allow_graph && rows == 1U && kind != MiniAppendKind::prefill,
    };
}

// Row cap of one batched cohort decode pass of the served route lever (decode_slots_served; 0 = the whole cohort in one
// pass, serve::plan_cohort_passes). Packed decode promises that a lane's bits do not depend on the cohort width, so it
// runs passes of at most the backend's one-row cap (the dense rows family keeps its one-row body up to that many rows).
constexpr unsigned mini_cohort_pass_cap(bool packed_decode, unsigned backend_one_row_cap) noexcept {
    return packed_decode ? backend_one_row_cap : 0U;
}

// Lane mode of one served cohort pass (HIP, decode_slots_served): the lane-stateful stages (K / V and post convolutions,
// position-scaled clips, cache store + attention) run as ONE launch over the pass's lanes, each lane reading its own
// slot, position and id from the step block (the shared lane forms the CUDA cohort programs and the HIP eager lanes
// run; each lane keeps the bits of its one-row step). A lone lane keeps the one-row step; a pass wider than a step
// block or with host taps recorded keeps the per-lane launches. `selected` = STRIX_INKLING_HIP_LANES (default on).
constexpr bool mini_served_pass_lanes(bool selected, unsigned rows, bool host_taps_off) noexcept {
    return selected && host_taps_off && rows > 1U && rows <= exec::kStepMaxRows;
}

// Head of a served cohort pass (HIP, decode_slots_served): the pass picks through the lanes form of the EXACT screened
// head (one plane read for its lanes, each lane with the token and status of its one-row pick) when the decoder sized
// its screen for lanes (`lanes_pick`: the screened head's HIP binding), nothing reads the cohort's scores, the pass keeps the decode weights
// (`lowbit` off), the whole cohort is this one pass (the skipped score rows are recomputed on a read from hidden_, which
// keeps only the last pass's head inputs) and the screen holds its rows. Otherwise the pitched rows head.
constexpr bool mini_served_pass_screened(bool lanes_pick, bool reads_scores, bool lowbit, unsigned rows, unsigned lanes,
                                         unsigned screen_lanes) noexcept {
    return lanes_pick && !reads_scores && !lowbit && rows > 1U && rows == lanes && rows <= screen_lanes;
}

// Lanes the HIP BF16 screen is sized for (admit_lanes_pick). `group` = the lanes one pass-1 block stages on the device
// (screened_head_plan::pass1_lanes); fewer than two declines the lanes pick (0). Verify windows screen at most `group`
// rows. The served route sizes the screen for its cohort width (`cohort`, at most `cap` = screened_head_plan::kMaxLanes)
// when `wide` is selected (STRIX_INKLING_SERVED_HEAD_WIDE, default on): a pass wider than a group runs its pass-1 groups
// as the fastest grid dimension, so the groups read each plane row together instead of the full BF16 head once per pass;
// every lane keeps its one-row pick (EXACT).
constexpr unsigned mini_screen_lanes(bool served, bool wide, unsigned group, unsigned cohort, unsigned cap) noexcept {
    if (group < 2U || cap < 2U) return 0U;
    const unsigned held = group < cap ? group : cap;
    if (!served || !wide) return held;
    const unsigned width = cohort < cap ? cohort : cap;
    return width > held ? width : held;
}

// HIP targets the exact down-image lever (inkling2-mini-combine-down-image@1) is qualified on: the NaN identity fixture and
// the model receipts cover gfx1151 only; the resident device policy admits more targets for the rest of the model.
// `arch` is the gcnArchName up to the first ':'.
constexpr bool mini_combine_image_arch(std::string_view arch) { return arch == "gfx1151"; }

// Where the prepared-attention round fold (inkling2-mini-prepared-round-fold@1) runs: the HIP prepared attention on the
// qualified target (the fold fixture and the model receipts cover gfx1151 only). The CUDA preparation has no fold, so a
// selection there is declined; `arch` is the gcnArchName up to the first ':' (ignored off HIP).
constexpr bool mini_prepared_round_fold_admitted(bool hip_backend, std::string_view arch) {
    return hip_backend && arch == "gfx1151";
}

// The greedy head a resident decoder runs (screened-head lever, inkling2-mini-screened-head@1). Screened: a greedy pick
// that returns no score row runs the shared EXACT screened head (same token and status as the full head); a step that
// returns or reads scores keeps the full head. `reason` says why: lever_off (unset or 0), lever (selected and built),
// build_refused (selected; the plane could not be built: unsupported shape, non-finite weight, no device memory),
// kv_slot (served: the plane would cost a KV slot and was released), hip_binding (HIP keeps its own binding).
enum class MiniHeadReason : unsigned char { lever_off, lever, build_refused, kv_slot, hip_binding };
struct MiniHead {
    bool screened = false;
    MiniHeadReason reason = MiniHeadReason::lever_off;
    friend constexpr bool operator==(MiniHead, MiniHead) = default;
};

// The lever decides; `build()` (the plane) runs only when the lever selects the screened head, and a plane it cannot
// build keeps the full head.
template <class Build>
MiniHead mini_select_head(bool selected, Build&& build) {
    if (!selected) return {};
    return build() ? MiniHead{true, MiniHeadReason::lever} : MiniHead{false, MiniHeadReason::build_refused};
}

// The startup "head" field, the same text in the command line, the gate and the server: "screened lever",
// "full lever-off", "full build-refused", "full kv-slot", "screened hip-binding" or "full hip-binding".
constexpr std::string_view mini_head_reason_name(MiniHeadReason reason) noexcept {
    switch (reason) {
    case MiniHeadReason::lever_off: return "lever-off";
    case MiniHeadReason::lever: return "lever";
    case MiniHeadReason::build_refused: return "build-refused";
    case MiniHeadReason::kv_slot: return "kv-slot";
    case MiniHeadReason::hip_binding: return "hip-binding";
    }
    return "unknown";
}
inline std::string mini_head_field(MiniHead head) {
    return std::string(head.screened ? "screened " : "full ") + std::string(mini_head_reason_name(head.reason));
}

// Lanes the CUDA screened head's scratch serves: a whole verify window (the lanes pick of append) and a whole cohort
// pass (one row per decode slot).
constexpr unsigned mini_screen_lanes(unsigned max_verify_rows, unsigned decode_rows) noexcept {
    const unsigned lanes = max_verify_rows > decode_rows ? max_verify_rows : decode_rows;
    return lanes == 0U ? 1U : lanes;
}

// The one prompt-row rule of an opted-in W4A4 expert class, shared by the CLI session and the served lanes: every
// prefill-kind row runs the class whatever the chunk geometry, and decode / verify rows keep the BF16 tile. A one-row
// prefill chunk therefore takes the grouped route (the packed one-row route has no W4A4 class).
constexpr bool mini_w4a4_rows(bool w4a4_bound, MiniAppendKind kind) {
    return w4a4_bound && kind == MiniAppendKind::prefill;
}

// `grouped_prefill` (the CUDA served held-back route, MiniForwardBackend::keep_prefill_grouped): every prefill row
// keeps the grouped tile, a one-row prefill chunk included, so a served prompt row's bits do not depend on where the
// admitted chunk or the pieces cut it (RTX q34: a one-row chunk on the packed body after 128 or 2048 rows changed the
// scores, KV and the next steps; remainders of 16 or more rows on the grouped tile were equal). The command line keeps
// its one-row route (its EXACT bits at a one-token prompt and at 1 mod chunk remainders are unchanged).
constexpr MiniResidentRoute mini_resident_chunk_route(MiniAppendKind kind, unsigned rows, bool packed_decode,
                                                      bool w4a4_bound, bool cohort_rows = false,
                                                      bool grouped_prefill = false) {
    const bool grouped_row = mini_w4a4_rows(w4a4_bound, kind) || (grouped_prefill && kind == MiniAppendKind::prefill);
    return mini_resident_route(kind, rows, packed_decode && !grouped_row, false, cohort_rows);
}

// Packed cohort rows of a resident backend: the served route lever (HIP), and every packed CUDA decoder, so a CUDA cohort
// of more than kMiniMaxVerifyRows lanes runs each lane on the one-row packed body (per-row launches) like a lone lane and
// the verify-kind cohorts of up to kMiniMaxVerifyRows lanes; a lane's bits do not depend on the cohort width.
constexpr bool mini_packed_cohort_rows(bool hip, bool packed_decode, bool served_route_rows) noexcept {
    return packed_decode && (served_route_rows || !hip);
}

// Grouped prompt service (HIP and CUDA, the served route lever): waiting whole prompts run as ONE grouped work, their rows
// concatenated in passes of at most one call chunk. A prompt of at most kMiniGroupSoloRows rows runs alone: dense BF16
// rows up to core::gemv_rows::max_rows take the tight-rows body, a pass of more rows the tile body, so the member's own
// row count decides its bits and only a member the tile body serves in its solo call may share a pass. A member also
// has to be ONE solo call chunk (rows <= the call chunk), which no tail rule splits.
inline constexpr unsigned kMiniGroupSoloRows = 16U;
// Sub-passes of one group work while no lane decodes (serve::PrefillGroupCapacity::passes): a burst of up to eight whole
// prompts (each at most one call chunk) starts decoding together. With fewer passes the members left out of the first
// group meet decoding lanes and fall back to bounded pieces one prompt at a time (two passes at a 4096-row chunk left
// two of eight burst prompts there). The trade: the burst's first ids arrive together, after the whole group work.
inline constexpr unsigned kMiniGroupPasses = 8U;

// Route class of a prompt of `rows` rows for grouping: 1 = alone only (tight-rows body), 0 = groupable.
constexpr unsigned mini_group_route_class(unsigned long long rows) noexcept { return rows <= kMiniGroupSoloRows ? 1U : 0U; }

// What decides whether a decoder may group whole prompts (both backends): the served route lever with the emits-first
// prompt route, a cohort of at least two lanes, and every prompt row being the EXACT BF16 row of the solo call.
struct MiniGroupFacts {
    bool emits_first_route = false;       // served route lever admitted and the prompt route emits first
    unsigned decode_rows = 0;             // cohort lanes
    bool lowbit_timing = false;           // per-chunk low-bit arithmetic choice
    bool compact_prompt_weights = false;  // compact weights serve prompt rows
    bool integer_class = false;           // a lossy integer prefill class is selected (HIP IU4, CUDA W4A4)
    bool narrow_expert_image = false;
    bool draft_taps = false;
};

// Why grouped prompt prefill is off (nullptr: it may group). Same reasons and order on HIP and CUDA.
constexpr const char* mini_group_refusal(const MiniGroupFacts& facts) noexcept {
    if (!facts.emits_first_route) return "held-back-route";
    if (facts.decode_rows < 2U) return "one-slot";
    if (facts.lowbit_timing) return "per-chunk-lowbit-arithmetic";
    if (facts.compact_prompt_weights) return "compact-prompt-weights";
    if (facts.integer_class) return "integer-prefill-class";
    if (facts.narrow_expert_image) return "narrow-expert-image";
    if (facts.draft_taps) return "draft-taps";
    return nullptr;
}

// Whole members, in order, packed into passes of at most `chunk` rows: the member count of each pass (a pass never
// splits a member; a member of more than `chunk` rows is refused with an empty result).
inline std::vector<unsigned> mini_group_pass_members(std::span<const std::size_t> rows, unsigned chunk) {
    std::vector<unsigned> passes;
    std::size_t used = 0;
    unsigned count = 0;
    for (const auto n : rows) {
        if (n == 0U || n > chunk) return {};
        if (count != 0U && used + n > chunk) {
            passes.push_back(count);
            used = 0;
            count = 0;
        }
        used += n;
        ++count;
    }
    if (count != 0U) passes.push_back(count);
    return passes;
}

}  // namespace strix::inkling2
