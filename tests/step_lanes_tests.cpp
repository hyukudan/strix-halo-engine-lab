// Multi-request decode programs per width (strix/exec/step_lanes.hpp, strix/exec/width_replay.hpp,
// strix/state/lane_view.hpp):
// the width class of a request set, the X3 step block of one cohort step (valid rows in caller order, padded
// rows repeating row 0 with every flag clear, refusals), the device-side lane resolution evaluated on a host
// directory (slot directory state-major then slot-major, plane offset in bytes, padded rows never write), the
// strided position column, and the per-width capture/replay policy.
#include "strix/device/capture_detail.hpp"
#include "strix/exec/cohort_programs.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_replay.hpp"
#include "strix/state/lane_view.hpp"
#include "strix/serve/resident_decode_step.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ex = strix::exec;
namespace st = strix::state;

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void width_classes() {
    CHECK(ex::cohort_width_class(0, 32) == 0U);
    CHECK(ex::cohort_width_class(1, 32) == 2U);
    CHECK(ex::cohort_width_class(2, 32) == 2U);
    CHECK(ex::cohort_width_class(3, 32) == 4U);
    CHECK(ex::cohort_width_class(4, 32) == 4U);
    CHECK(ex::cohort_width_class(5, 32) == 8U);
    CHECK(ex::cohort_width_class(8, 32) == 8U);
    CHECK(ex::cohort_width_class(9, 32) == 16U);
    CHECK(ex::cohort_width_class(16, 32) == 16U);
    CHECK(ex::cohort_width_class(17, 32) == 32U);
    CHECK(ex::cohort_width_class(32, 32) == 32U);
    CHECK(ex::cohort_width_class(33, 64) == 0U);
    // The class must fit the engine's rows: 5 lanes on 6 rows has no class (eager), on 8 rows it is 8.
    CHECK(ex::cohort_width_class(5, 6) == 0U);
    CHECK(ex::cohort_width_class(5, 8) == 8U);
    CHECK(ex::cohort_width_class(9, 12) == 0U);
    const std::array<std::uint32_t, 2> narrow{4U, 8U};
    CHECK(ex::cohort_width_class(1, 32, narrow) == 4U);
    CHECK(ex::cohort_width_class(9, 32, narrow) == 0U);
    const std::array<std::uint32_t, 2> unsorted{8U, 4U};
    const std::array<std::uint32_t, 2> odd{3U, 8U};
    const std::array<std::uint32_t, 1> wide{64U};
    CHECK(!ex::valid_width_classes(unsorted) && ex::cohort_width_class(2, 32, unsorted) == 0U);
    CHECK(!ex::valid_width_classes(odd) && !ex::valid_width_classes(wide));
    CHECK(ex::valid_width_classes(ex::kCohortWidthClasses));
    static_assert(ex::cohort_width_class(3, 8) == 4U);
    // Program width: exact request counts by default, classes on request; a lone lane runs at width 1.
    using W = ex::CohortWidths;
    CHECK(ex::cohort_program_width(0, 32, W::exact) == 0U && ex::cohort_program_width(1, 32, W::classes) == 1U);
    CHECK(ex::cohort_program_width(5, 32, W::exact) == 5U && ex::cohort_program_width(5, 32, W::classes) == 8U);
    CHECK(ex::cohort_program_width(5, 4, W::exact) == 0U && ex::cohort_program_width(33, 64, W::exact) == 0U);
    CHECK(ex::cohort_program_width(5, 6, W::classes) == 0U && ex::cohort_program_width(6, 6, W::exact) == 6U);
    using Mode = ex::CohortWidthMode;
    const ex::CohortProgramPolicy off{false, Mode::exact};
    const ex::CohortProgramPolicy classes{true, Mode::classes};
    CHECK(off.width(4, 32) == 0U && classes.width(3, 32) == 4U && ex::CohortProgramPolicy{}.width(3, 32) == 3U);
    CHECK(classes.width(5, 6) == 5U && classes.width(7, 6) == 0U);
}

// STRIX_SERVE_FIXED_ROUND composes the step (ResidentDecodeStepPlan::resolve `implied`): the unset control reads 1, the
// step's W8A8 head defaults off and the model's fixed A16 tensor head ("1") is bound; explicit settings win; the plan
// carries the CUDA wide-verify identity. Not implied, the unset control keeps the incumbent (no step).
void resident_decode_step_fixed_round() {
    using strix::profile::Name;
    using strix::serve::ResidentDecodeStepPlan;
    using strix::serve::ResidentDecodeStepSettings;
    const ResidentDecodeStepSettings settings{"group", "block", "coda", "head", "attention", "draft", "pack", "split"};
    const auto unset = [](const char*) -> const char* { return nullptr; };
    CHECK(!ResidentDecodeStepPlan::resolve(Name::fast, true, unset).enabled);
    CHECK(!ResidentDecodeStepPlan::resolve(Name::fast, true, unset, false).enabled);
    CHECK(!ResidentDecodeStepPlan::resolve(Name::standard, true, unset, true).enabled);
    CHECK(!ResidentDecodeStepPlan::resolve(Name::fast, false, unset, true).enabled);
    const auto fast = ResidentDecodeStepPlan::resolve(Name::fast, true, unset, true);
    CHECK(fast.enabled && fast.moe && fast.attention && fast.graphs && fast.draft && !fast.head && fast.fixed_round_head);
    CHECK(fast.wide_verify_identity(true) && !fast.wide_verify_identity(false));
    const auto env = fast.bind(unset, settings);
    CHECK(std::string_view(env("head")) == "1" && std::string_view(env("group")) == "all");
    CHECK(std::string_view(env("split")) == "1" && std::string_view(env("attention")) == "1");
    const auto turbo = ResidentDecodeStepPlan::resolve(Name::turbo, true, unset, true);
    CHECK(turbo.enabled && !turbo.head && turbo.fixed_round_head && turbo.block_scaled());
    // An explicit control 0 wins over the round.
    const auto off = [](const char* key) -> const char* {
        return std::string_view(key) == strix::serve::kResidentDecodeStepControl ? "0" : nullptr;
    };
    CHECK(!ResidentDecodeStepPlan::resolve(Name::fast, true, off, true).enabled);
    // An explicit step head keeps the step's own W8A8 head.
    const auto step_head = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_RESIDENT_DECODE_STEP_HEAD" ? "1" : nullptr;
    };
    const auto own = ResidentDecodeStepPlan::resolve(Name::fast, true, step_head, true);
    CHECK(own.enabled && own.head && !own.fixed_round_head);
    CHECK(std::string_view(own.bind(step_head, settings)("head")) == "w8a8");
    // An explicit model head value is left alone (no binding, no override).
    const auto model_head = [](const char* key) -> const char* {
        return std::string_view(key) == "head" ? "0" : nullptr;
    };
    const auto keep = ResidentDecodeStepPlan::resolve(Name::fast, true, model_head, true);
    CHECK(keep.enabled && keep.fixed_round_head);
    CHECK(std::string_view(keep.bind(model_head, settings)("head")) == "0");
}

void resident_decode_step() {
    using strix::profile::Name;
    using strix::serve::ResidentDecodeStepPlan;
    using strix::serve::ResidentDecodeStepSettings;
    const auto on = [](const char* key) -> const char* {
        return std::string_view(key) == strix::serve::kResidentDecodeStepControl ? "1" : nullptr;
    };
    const ResidentDecodeStepSettings settings{"group", "block", "coda", "head", "attention", "draft", "pack", "split"};
    const auto exact = ResidentDecodeStepPlan::resolve(Name::standard, true, on);
    const auto hip = ResidentDecodeStepPlan::resolve(Name::fast, false, on);
    CHECK(!exact.enabled && !hip.enabled);
    CHECK(!exact.packed_decode(false) && !hip.packed_decode(false));
    CHECK(exact.programs({}).decode_width(47U, 64U) == 47U);
    const auto fast = ResidentDecodeStepPlan::resolve(Name::fast, true, on);
    const auto fast_env = fast.bind(on, settings);
    CHECK(fast.enabled && fast.moe && fast.attention && fast.draft && !fast.block_scaled());
    CHECK(fast.packed_decode(false));
    CHECK(std::string_view(fast_env("group")) == "all" && std::string_view(fast_env("block")) == "0");
    CHECK(std::string_view(fast_env("head")) == "w8a8" && std::string_view(fast_env("split")) == "1");
    CHECK(fast_env("coda") == nullptr);
    const auto programs = fast.programs({});
    for (unsigned rows : {1U, 8U, 32U, 64U, 128U, 256U, 512U})
        CHECK(programs.decode_width(rows, 512U) == rows);
    CHECK(programs.decode_width(47U, 64U) == 64U && programs.decode_width(65U, 512U) == 128U);
    CHECK(programs.decode_width(47U, 63U) == 47U && programs.decode_width(513U, 512U) == 0U);
    CHECK(programs.capture_decode_output(47U, 64U, true) && !programs.capture_decode_output(47U, 64U, false));
    CHECK(programs.capture_decode_output(32U, 32U, false) && !programs.capture_decode_output(0U, 32U, true));

    // A bucket key has two output consumers. Fill and drain reuse each one, even when the head
    // uses the current TURBO A16 route and the epilogue has to execute after the graph.
    for (unsigned rows = 1U; rows <= 512U; ++rows) {
        const auto width = programs.decode_width(rows, 512U);
        for (const bool tensor : {false, true}) {
            const auto greedy = programs.decode_key(rows, width, tensor, false, false, false, true);
            const auto scored = programs.decode_key(rows, width, tensor, false, true, false, false);
            CHECK(greedy == programs.decode_key(width, width, tensor, false, false, false, false));
            CHECK(scored == programs.decode_key(width, width, tensor, false, true, false, false));
            CHECK(greedy.epilogue == ex::CohortEpilogue::picks && scored.epilogue == ex::CohortEpilogue::scores);
            CHECK(greedy.capture_output == (tensor || width == 1U));
        }
    }
    CHECK(programs.last_warm_bucket(33U, 64U) == 64U && programs.last_warm_bucket(64U, 16U) == 16U);
    CHECK(programs.last_warm_bucket(5U, 6U) == 6U && hip.programs({}).last_warm_bucket(16U, 16U) == 0U);
    const auto baseline = exact.programs({.capture_output = true});
    CHECK(baseline.decode_key(4U, 4U, false, true, false, false, false) !=
          baseline.decode_key(3U, 4U, false, true, false, false, false));

    std::ostringstream conflicts;
    const auto conflicting = [&](const char* key) -> const char* {
        return std::string_view(key) == "head" ? "0" : on(key);
    };
    CHECK(std::string_view(fast.bind(conflicting, settings, &conflicts)("head")) == "w8a8");
    CHECK(conflicts.str().find("lever=head requested=0 effective=w8a8 origin=conflict") != std::string::npos);

    strix::serve::ResidentDecodeStepMembers members{};
    members.scan = "contiguous-row-block64-split-bf16@2";
    members.expert_bank = "checkpoint";
    members.tensors.head = strix::lowprec::TensorWeight::int8_row;
    members.tensors.head_activation = strix::lowprec::TensorActivationPolicy::fixed_int8;
    members.tensors.qkvr = members.tensors.wo = strix::lowprec::TensorWeight::e4m3_row;
    members.tensors.cuda_attention = true;
    members.tensors.attention_activation = strix::lowprec::TensorActivationPolicy::fixed_bf16;
    members.graphs = members.async = members.paged = true;
    members.kv_form = strix::kv::Form::bf16;
    std::ostringstream config, gate, ablation, inactive;
    fast.report(config, members, "config");
    fast.report(gate, members, "gate");
    const auto digest = [](const std::string& receipt) {
        const auto offset = receipt.find("digest=");
        return offset == std::string::npos ? std::string{} : receipt.substr(offset + 7U, 16U);
    };
    CHECK(config.str().starts_with("strix-resident-decode-step/v2 plan=resident-cuda-batched-step@2"));
    CHECK(!digest(config.str()).empty() && digest(config.str()) == digest(gate.str()));
    CHECK(config.str().find("head=resident-int8-head-cuda-fixed-w8a8@1") != std::string::npos);
    CHECK(config.str().find("attention_activation=bf16") != std::string::npos);
    members.scan = "ordered-four-rows@1";
    fast.report(ablation, members, "config");
    CHECK(digest(config.str()) != digest(ablation.str()));
    exact.report(inactive, members, "config");
    hip.report(inactive, members, "config");
    CHECK(inactive.str().empty());

    const auto turbo = ResidentDecodeStepPlan::resolve(Name::turbo, true, on);
    const auto turbo_env = turbo.bind(on, settings);
    CHECK(turbo.block_scaled() && std::string_view(turbo_env("group")) == "0");
    CHECK(std::string_view(turbo_env("block")) == "1" && std::string_view(turbo_env("coda")) == "optimal21");
    CHECK(std::string_view(turbo_env("head")) == "w8a8");
    using namespace strix::session::kv_precision;
    Request request;
    set(request, "nvfp4");
    CHECK(fast.paged_default({}) && !fast.paged_default(request) && turbo.paged_default(request));
    Resolution kv;
    kv.precision = Precision::nvfp4;
    kv.source = Source::explicit_option;
    CHECK(throws([&] { fast.bind_kv(kv, true); }) && !turbo.compact_kv(kv, false));
    turbo.bind_kv(kv, true);
    CHECK(kv.form == strix::kv::name(strix::kv::Form::nvfp4_g16_paged));

    const auto diagnose = [&](const char* key) -> const char* {
        const std::string_view name = key;
        if (name == "STRIX_RESIDENT_DECODE_STEP_GRAPHS" || name == "STRIX_RESIDENT_DECODE_STEP_ASYNC" ||
            name == "STRIX_RESIDENT_DECODE_STEP_DRAFT" || name == "STRIX_RESIDENT_DECODE_STEP_MOE") return "0";
        return on(key);
    };
    const auto diagnostic = ResidentDecodeStepPlan::resolve(Name::turbo, true, diagnose);
    CHECK(!diagnostic.programs({}).enabled && !diagnostic.target_graphs(true) && !diagnostic.async_output(true));
    CHECK(!diagnostic.block_scaled() && diagnostic.head && diagnostic.attention);
    CHECK(std::string_view(diagnostic.bind(on, settings)("draft")) == "0");
    // STEP_MOE=0 is the packed control: the plan binds the grouped setting to "0" (never a default or switch image).
    CHECK(std::string_view(diagnostic.bind(on, settings)("group")) == "0");
}

void step_block() {
    const std::vector<ex::CohortLane> lanes{{5, 100, 11}, {2, 7, 12}, {0, 0, 13}};
    const auto block = ex::make_cohort_step(lanes, 8, 6, 4096, 9);
    CHECK(block.h.rows == 8U && block.h.step == 9U && block.h.valid_mask == 0x7U);
    for (std::uint32_t i = 0; i < 3; ++i) {
        CHECK(block.row[i].slot == lanes[i].slot && block.row[i].position == lanes[i].position &&
              block.row[i].token == lanes[i].token);
        CHECK(ex::step_row_valid(block, i) && (block.row[i].flags & ex::step_sample) != 0U);
        CHECK(block.row[i].parent == ex::kStepNoParent && block.row[i].ancestors == 0U);
    }
    for (std::uint32_t i = 3; i < 8; ++i) {
        CHECK(!ex::step_row_valid(block, i) && block.row[i].flags == 0U);
        CHECK(block.row[i].slot == 5U && block.row[i].position == 100U && block.row[i].token == 11U);
    }
    for (std::uint32_t i = 8; i < ex::kStepMaxRows; ++i) CHECK(!ex::step_row_valid(block, i));
    // The exact width: no padding.
    const auto full = ex::make_cohort_step(std::span(lanes).first(2), 2, 6, 4096);
    CHECK(full.h.rows == 2U && full.h.valid_mask == 0x3U);

    CHECK(throws([&] { (void)ex::make_cohort_step({}, 4, 6, 4096); }));
    CHECK(throws([&] { (void)ex::make_cohort_step(lanes, 2, 6, 4096); }));   // wider than the program
    CHECK(ex::make_cohort_step(lanes, 6, 6, 4096).h.rows == 6U);              // an exact width
    CHECK(throws([&] { (void)ex::make_cohort_step(lanes, 0, 6, 4096); }));   // no width
    CHECK(throws([&] { (void)ex::make_cohort_step(lanes, ex::kStepMaxRows + 1U, 6, 4096); }));  // past the step ABI
    CHECK(throws([&] { (void)ex::make_cohort_step(lanes, 4, 5, 4096); }));   // slot 5 outside 5 slots
    CHECK(throws([&] { (void)ex::make_cohort_step(lanes, 4, 6, 100); }));    // position 100 at the context
    const std::vector<ex::CohortLane> shared{{1, 3, 1}, {1, 9, 2}};
    CHECK(throws([&] { (void)ex::make_cohort_step(shared, 2, 6, 4096); }));  // one slot, two lanes
}

void lane_resolution() {
    // Directory of 2 states x 4 slots over host storage; the same arithmetic runs on the device.
    constexpr std::uint32_t kSlots = 4;
    std::vector<std::uint8_t> storage(2U * kSlots * 4096U);
    std::vector<strix::state::SlotEntry> entries(2U * kSlots);
    for (std::uint32_t state = 0; state < 2; ++state) {
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
            entries[state * kSlots + slot].base =
                reinterpret_cast<std::uint64_t>(storage.data() + (std::size_t{state} * kSlots + slot) * 4096U);
        }
    }
    const std::vector<ex::CohortLane> lanes{{3, 70, 1}, {1, 5, 2}};
    const auto block = ex::make_cohort_step(lanes, 4, kSlots, 4096);
    const auto view = ex::step_lane_view(&block, entries.data(), kSlots, 4);
    CHECK(view.stride == ex::kStepRowWords && view.slots == kSlots && view.lanes == 4U && view.entries == entries.data());
    const st::LanePlane history{1U, 256U};
    CHECK(st::lane_plane<std::uint8_t>(view, history, 0) == storage.data() + (kSlots + 3U) * 4096U + 256U);
    CHECK(st::lane_plane<std::uint8_t>(view, history, 1) == storage.data() + (kSlots + 1U) * 4096U + 256U);
    CHECK(st::lane_plane<std::uint8_t>(view, {0U, 0U}, 1) == storage.data() + 1U * 4096U);
    // A padded row reads the slot it repeats but never writes.
    CHECK(st::lane_plane<std::uint8_t>(view, history, 3) == st::lane_plane<std::uint8_t>(view, history, 0));
    const st::LaneState<float> state{view, history};
    CHECK(state.writes(0) && state.writes(1) && !state.writes(2) && !state.writes(3));
    CHECK(reinterpret_cast<std::uint8_t*>(state(1)) == storage.data() + (kSlots + 1U) * 4096U + 256U);
    CHECK(st::lane_position(view, 0) == 70U && st::lane_position(view, 1) == 5U && st::lane_position(view, 2) == 70U);
    // The columns are the X3 row fields at row r * kStepRowWords.
    for (std::uint32_t r = 0; r < 4; ++r) {
        const auto at = std::size_t{r} * ex::kStepRowWords;
        CHECK(view.position[at] == block.row[r].position && view.slot[at] == block.row[r].slot &&
              view.flags[at] == block.row[r].flags);
    }
    // clip_rows_kernel: first = position - row, then clip_body adds row back (wrapping unsigned arithmetic).
    for (const std::uint32_t position : {0U, 1U, 5U, 4095U, 70000U}) {
        for (const std::uint32_t row : {0U, 1U, 7U, 31U}) CHECK((position - row) + row == position);
    }
}

void wide_table() {
    using E = ex::CohortEpilogue;
    using W = ex::CohortWidths;
    for (const auto width : {16U, 32U, 64U, 96U, 128U, 256U, 512U, 1024U}) {
        CHECK(ex::cohort_table_width(width, width, W::exact) == width);
        CHECK(ex::cohort_table_width(width - 1U, width, W::classes) == width);
        CHECK(ex::cohort_table_width(width + 1U, width, W::exact) == 0U);
        std::vector<ex::CohortTableRow> table(width);
        std::vector<std::uint32_t> ids(width, 32U);
        const std::uint64_t generations[] = {8U, 9U, 10U};
        ex::CohortTableWindow windows[] = {{2U, 62U, 0U, 2U, 10U, E::picks},
                                          {1U, 50U, 3U, 1U, 9U, E::scores},
                                          {0U, 60U, width - 4U, 4U, 8U, E::sampled}};
        auto h = ex::fill_cohort_table(table, windows, ids, generations, 64U);
        CHECK(h.version == ex::kCohortTableVersion && h.width == width && h.active_rows == 7U && h.windows == 3U);
        CHECK(table[0].slot == 2U && table[0].position == 62U && table[0].generation == 10U);
        CHECK(table[1].window_row == 1U && table[2].flags == 0U && table[3].flags == ex::step_valid);
        CHECK(table.back().window == 2U && table.back().position == 63U);
        windows[2].generation = 7U;
        CHECK(throws([&] { (void)ex::fill_cohort_table(table, windows, ids, generations, 64U); }));
        CHECK(table.back().generation == 8U);
        windows[2].slot = 2U;
        windows[2].generation = 10U;
        CHECK(throws([&] { (void)ex::fill_cohort_table(table, windows, ids, generations, 64U); }));
        windows[2].slot = 0U;
        windows[2].generation = 8U;
        windows[2].position = 61U;
        CHECK(throws([&] { (void)ex::fill_cohort_table(table, windows, ids, generations, 64U); }));
    }
    CHECK(ex::cohort_table_width(1025U, 1025U, W::exact) == 0U);
}

void wide_decode_table() {
    auto policy = ex::CohortProgramPolicy{};
    CHECK(policy.width(64U, 512U) == 0U);
    CHECK(policy.decode_width(33U, 512U) == 33U);
    CHECK(policy.decode_width(512U, 512U) == 512U);
    CHECK(policy.decode_width(513U, 1024U) == 513U);
    policy.widths = ex::CohortWidthMode::classes;
    CHECK(policy.decode_width(33U, 512U) == 64U);
    CHECK(policy.decode_width(65U, 512U) == 96U);
    CHECK(policy.decode_width(97U, 512U) == 128U);
    CHECK(policy.decode_width(129U, 512U) == 256U);
    CHECK(policy.decode_width(257U, 512U) == 512U);
    CHECK(policy.decode_width(513U, 1024U) == 1024U);
    CHECK(policy.decode_width(513U, 1023U) == 513U);
    CHECK(policy.decode_width(33U, 63U) == 33U);
    CHECK(policy.decode_width(63U, 63U) == 63U);
    CHECK(policy.decode_width(64U, 63U) == 0U);
    CHECK(policy.limit_padding(37U, 48U) == 48U);

    policy.widths = ex::CohortWidthMode::automatic;
    CHECK(policy.decode_width(0U, 64U) == 0U);
    CHECK(policy.decode_width(1U, 64U) == 1U);
    CHECK(policy.decode_width(5U, 64U) == 8U);
    CHECK(policy.decode_width(5U, 6U) == 5U);
    for (std::uint32_t rows = 17U; rows <= 32U; ++rows) {
        CHECK(policy.decode_width(rows, 64U) == 32U);
    }
    // A partial wide table pads to the next multiple of 8 rows (bounded waste, one program per step).
    for (std::uint32_t rows = 33U; rows <= 64U; ++rows) {
        CHECK(policy.decode_width(rows, 64U) == (rows + 7U) / 8U * 8U);
    }
    CHECK(policy.decode_width(37U, 64U) == 40U);
    CHECK(policy.decode_width(40U, 64U) == 40U);
    CHECK(policy.decode_width(47U, 64U) == 48U);
    CHECK(policy.decode_width(58U, 64U) == 64U);
    CHECK(policy.decode_width(64U, 63U) == 0U);
    CHECK(policy.decode_width(65U, 512U) == 72U);
    CHECK(policy.decode_width(129U, 512U) == 136U);
    CHECK(policy.limit_padding(37U, 48U) == 40U);
    CHECK(policy.limit_padding(37U, 37U) == 37U);  // a live-width class is never padded
    CHECK(policy.decode_width(1025U, 1025U) == 0U);
    CHECK(policy.limit_padding(23U, 32U) == 32U);
    // No class fits a 63-row capacity above 32 rows: the live width, never padded.
    CHECK(policy.decode_width(37U, 63U) == 37U);
    CHECK(policy.decode_width(50U, 63U) == 50U);
    CHECK(policy.decode_width(70U, 96U) == 72U);  // class 96: padded to the step
    CHECK(policy.limit_padding(33U, 0U) == 0U);
    // Power-of-two buckets in automatic mode must still respect limit_padding() above kStepMaskRows.
    policy.power_of_two_widths = true;
    CHECK(policy.decode_width(5U, 64U) == 8U);
    CHECK(policy.decode_width(17U, 64U) == 32U);
    CHECK(policy.decode_width(33U, 64U) == 40U);
    CHECK(policy.decode_width(47U, 64U) == 48U);
    CHECK(policy.decode_width(64U, 64U) == 64U);
    CHECK(policy.decode_width(65U, 512U) == 72U);
    CHECK(policy.decode_width(33U, 63U) == 33U);
    policy.widths = ex::CohortWidthMode::classes;
    CHECK(policy.decode_width(33U, 64U) == 64U);
    CHECK(policy.decode_width(65U, 512U) == 128U);
    policy.power_of_two_widths = false;
    policy.widths = ex::CohortWidthMode::automatic;
    policy.enabled = false;
    CHECK(policy.decode_width(64U, 512U) == 0U);

    const auto split = ex::cohort_decode_capacity(64U, 32U, true);
    CHECK(split.rows == 32U && split.slots == 64U);
    const auto automatic = ex::cohort_decode_capacity(64U, 32U, false);
    CHECK(automatic.rows == 32U && automatic.slots == 32U);
    const auto wide = ex::cohort_decode_capacity(1024U, 512U, true);
    CHECK(wide.rows == 512U && wide.slots == 1024U);

    for (const auto width : {64U, 128U, 256U, 512U}) {
        std::vector<ex::CohortTableRow> table(width);
        std::vector<ex::CohortLane> lanes;
        for (std::uint32_t i = 0; i + 1U < width; ++i)
            lanes.push_back({width - 1U - i, i, 1000U + i});
        const auto submission = ex::fill_cohort_decode_table(table, lanes, width, width);
        CHECK(submission.header.width == width && submission.header.active_rows == width - 1U &&
              submission.header.windows == width - 1U && submission.rows.data() == table.data());
        const auto view = ex::cohort_table_lane_view(table.data(), nullptr, width, width);
        for (std::uint32_t row = 0; row + 1U < width; ++row) {
            CHECK(st::lane_writes(view, row) && st::lane_slot(view, row) == lanes[row].slot &&
                  st::lane_position(view, row) == row && table[row].token == lanes[row].token);
        }
        CHECK(!st::lane_writes(view, width - 1U) && st::lane_slot(view, width - 1U) == lanes.front().slot);
        lanes.back().slot = lanes.front().slot;
        CHECK(throws([&] { (void)ex::fill_cohort_decode_table(table, lanes, width, width); }));
        CHECK(table[width - 2U].slot == 1U && st::lane_writes(view, width - 2U));
    }

    std::array<ex::CohortWindow, 256U> windows{};
    std::array<std::uint32_t, 512U> tokens{};
    for (std::uint32_t slot = 0; slot < windows.size(); ++slot) {
        windows[slot] = {slot, 3U + slot, 2U, slot % 2U == 0U};
        tokens[2U * slot + 1U] = 100U + slot;
    }
    std::array<ex::CohortTableRow, 1024U> mixed{};
    const auto submission = ex::fill_cohort_window_table(mixed, windows, tokens, 256U, 512U);
    CHECK(submission.header.width == 1024U && submission.header.active_rows == 512U &&
          submission.header.windows == 256U);
    const auto view = ex::cohort_table_lane_view(mixed.data(), nullptr, 256U, 1024U);
    for (std::uint32_t slot = 0; slot < windows.size(); ++slot) {
        const auto row = 2U * slot;
        CHECK(!st::lane_continues_window(view, row) && st::lane_continues_window(view, row + 1U));
        CHECK((mixed[row + 1U].flags & ex::step_tape) == (windows[slot].tape ? ex::step_tape : 0U));
        CHECK(mixed[row + 1U].token == tokens[row + 1U] && st::lane_position(view, row + 1U) == 4U + slot);
    }
    CHECK(!st::lane_writes(view, 512U) && !st::lane_continues_window(view, 512U));
    CHECK(!st::lane_writes(view, 1023U));
    windows.back().slot = 0U;
    CHECK(throws([&] { (void)ex::fill_cohort_window_table(mixed, windows, tokens, 256U, 512U); }));
    CHECK(mixed[511].slot == 255U && mixed[512].flags == 0U);
}

void width_policy() {
    ex::WidthReplayPolicy policy;
    static_assert(ex::WidthReplayPolicy::kWidths == 32U);
    CHECK(ex::WidthReplayPolicy::index(1) == 0U && ex::WidthReplayPolicy::index(32) == 31U);
    CHECK(ex::WidthReplayPolicy::index(3) == 2U && ex::WidthReplayPolicy::index(0) == ex::WidthReplayPolicy::kWidths);
    CHECK(ex::WidthReplayPolicy::index(33) == ex::WidthReplayPolicy::kWidths);
    CHECK(policy.select(true, 0, true) == ex::WidthReplayAction::eager);
    CHECK(policy.select(true, 3, true) == ex::WidthReplayAction::capture);
    CHECK(policy.select(true, 64, true) == ex::WidthReplayAction::eager);
    CHECK(policy.select(true, 4, true) == ex::WidthReplayAction::capture);
    policy.captured(4);
    CHECK(policy.ready(4) && policy.select(true, 4, true) == ex::WidthReplayAction::replay);
    // Widths are independent.
    CHECK(policy.select(true, 8, true) == ex::WidthReplayAction::capture);
    policy.fail(8);
    CHECK(policy.failed(8) && policy.select(true, 8, true) == ex::WidthReplayAction::eager);
    CHECK(policy.select(true, 4, true) == ex::WidthReplayAction::replay);
    // Off or unstable: eager and the width must capture again.
    CHECK(policy.select(false, 4, true) == ex::WidthReplayAction::eager && !policy.ready(4));
    CHECK(policy.select(true, 4, true) == ex::WidthReplayAction::capture);
    policy.captured(4);
    CHECK(policy.select(true, 4, false) == ex::WidthReplayAction::eager);
    policy.captured(4);
    policy.captured(16);
    policy.invalidate();
    CHECK(!policy.ready(4) && !policy.ready(16) && policy.failed(8));
    policy.reset();
    CHECK(!policy.failed(8) && policy.select(true, 8, true) == ex::WidthReplayAction::capture);
}

// Mixed step windows: the block of make_cohort_window_step and the window structure the lane kernels read from it.
void window_step() {
    const std::array windows{ex::CohortWindow{3U, 10U, 3U, true}, ex::CohortWindow{1U, 4U, 1U, false},
                             ex::CohortWindow{5U, 20U, 2U, false}};
    const std::array<std::uint32_t, 6> ids{11U, 12U, 13U, 14U, 15U, 16U};
    const auto block = ex::make_cohort_window_step(windows, ids, 8U, 6U, 64U);
    CHECK(block.h.rows == 8U && block.h.valid_mask == 0x3fU);
    CHECK(block.row[0].slot == 3U && block.row[2].position == 12U && block.row[2].token == 13U);
    CHECK((block.row[0].flags & ex::step_tape) != 0U && (block.row[3].flags & ex::step_tape) == 0U);
    CHECK(block.row[1].parent == 0U && block.row[3].parent == ex::kStepNoParent && block.row[5].parent == 4U);
    CHECK(block.row[6].flags == 0U && block.row[6].slot == 3U);
    std::vector<st::SlotEntry> directory(6U);
    const auto view = ex::step_lane_view(&block, directory.data(), 6U, 8U);
    // The host evaluates the device view on a host block: rows are read through the same strided columns.
    CHECK(!st::lane_continues_window(view, 0U) && st::lane_continues_window(view, 1U) && st::lane_continues_window(view, 2U));
    CHECK(!st::lane_continues_window(view, 3U) && !st::lane_continues_window(view, 4U) && st::lane_continues_window(view, 5U));
    CHECK(!st::lane_continues_window(view, 6U) && !st::lane_continues_window(view, 7U));
    CHECK(st::lane_window_rows(view, 0U) == 3U && st::lane_window_rows(view, 3U) == 1U && st::lane_window_rows(view, 4U) == 2U);
    CHECK(st::lane_window_rows(view, 6U) == 1U && st::lane_window_rows(view, 7U) == 1U);
    const st::LaneState<float> taped{view, {0U, 0U}, {1U, 0U}};
    CHECK(taped.tapes(0U) && !taped.tapes(3U) && !taped.tapes(6U) && taped.window_head(4U) && !taped.window_head(5U));
    const st::LaneState<float> untaped{view, {0U, 0U}};
    CHECK(!untaped.tapes(0U));
    // A set of one-row windows is the decode cohort block.
    const std::array ones{ex::CohortWindow{2U, 7U, 1U, false}, ex::CohortWindow{0U, 9U, 1U, false}};
    const std::array lanes{ex::CohortLane{2U, 7U, 11U}, ex::CohortLane{0U, 9U, 12U}};
    const auto a = ex::make_cohort_window_step(ones, std::span<const std::uint32_t>(ids).first(2U), 4U, 6U, 64U);
    const auto b = ex::make_cohort_step(lanes, 4U, 6U, 64U);
    CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
    // Refusals: two windows of one slot, an empty window, rows past the width or the context, a slot outside.
    CHECK(throws([&] {
        const std::array w{ex::CohortWindow{1U, 0U, 1U, false}, ex::CohortWindow{1U, 1U, 1U, false}};
        (void)ex::make_cohort_window_step(w, std::span<const std::uint32_t>(ids).first(2U), 4U, 6U, 64U);
    }));
    CHECK(throws([&] {
        const std::array w{ex::CohortWindow{1U, 0U, 0U, false}};
        (void)ex::make_cohort_window_step(w, std::span<const std::uint32_t>{}, 4U, 6U, 64U);
    }));
    CHECK(throws([&] { (void)ex::make_cohort_window_step(windows, ids, 4U, 6U, 64U); }));
    CHECK(throws([&] { (void)ex::make_cohort_window_step(windows, ids, 8U, 6U, 21U); }));
    CHECK(throws([&] { (void)ex::make_cohort_window_step(windows, ids, 8U, 4U, 64U); }));
}

void wide_mixed_graph_rows() {
    const std::array windows{ex::CohortWindow{5U, 101U, 257U, true}, ex::CohortWindow{1U, 20U, 7U, false}};
    constexpr unsigned active_rows = 264U;
    std::array<std::uint32_t, active_rows> tokens{};
    for (unsigned row = 0U; row < tokens.size(); ++row) tokens[row] = row + 11U;
    std::array<ex::CohortTableRow, 512U> rows{};
    const auto submission = ex::fill_cohort_window_table(rows, windows, tokens, 6U, 512U);
    CHECK(submission.header.width == 512U && submission.header.active_rows == active_rows && submission.header.windows == 2U);
    CHECK(rows[256].position == 357U && rows[256].slot == 5U && rows[256].window_row == 256U);
    CHECK(rows[257].window == 1U && rows[257].window_row == 0U);
    CHECK(rows[263].token == tokens[263] && rows[263].position == 26U && rows[263].slot == 1U);
    const auto view = ex::cohort_table_lane_view(rows.data(), nullptr, 6U, submission.header.width);
    CHECK(st::lane_window_rows(view, 0U) == 257U && st::lane_window_rows(view, 257U) == 7U);
    CHECK((rows[256].flags & ex::step_tape) != 0U && (rows[257].flags & ex::step_tape) == 0U);
    for (unsigned row = active_rows; row < rows.size(); ++row)
        CHECK(rows[row].flags == 0U && !st::lane_writes(view, row));
    const auto before = rows;
    CHECK(throws([&] { (void)ex::fill_cohort_window_table(rows, windows, tokens, 6U, 128U); }));
    CHECK(std::memcmp(before.data(), rows.data(), sizeof(rows)) == 0);
}

}  // namespace

// The step receipt names the head that is bound: an INT8 row head under the fixed round's A16 activation is the fixed
// A16 head (not the row-banded wide W8A8 one), explicit W8A8 is the fixed W8A8 head.
void resident_head_identity_receipt() {
    using strix::lowprec::TensorActivationPolicy;
    using strix::lowprec::TensorWeight;
    using strix::serve::resident_head_identity;
    CHECK(resident_head_identity(TensorWeight::int8_row, TensorActivationPolicy::fixed_bf16, false) ==
          strix::serve::kResidentCudaFixedA16HeadIdentity);
    CHECK(resident_head_identity(TensorWeight::int8_row, TensorActivationPolicy::fixed_int8, false) ==
          strix::serve::kResidentFixedInt8HeadIdentity);
    CHECK(resident_head_identity(TensorWeight::int8_row, TensorActivationPolicy::by_rows, true) ==
          strix::serve::kResidentInt8HeadIdentity);
    CHECK(resident_head_identity(TensorWeight::bf16, TensorActivationPolicy::fixed_bf16, true) ==
          strix::serve::kResidentWideBf16HeadIdentity);
    CHECK(resident_head_identity(TensorWeight::bf16, TensorActivationPolicy::by_rows, false) == "incumbent");
}

// A body that throws during a capture keeps its text for the capture-failed receipt: quote-safe, one line, bounded.
void capture_failure_detail() {
    using strix::device::capture_exception_text;
    CHECK(capture_exception_text(nullptr).empty());
    CHECK(capture_exception_text(std::make_exception_ptr(std::runtime_error("device copy: operation not permitted"))) ==
          "device copy: operation not permitted");
    CHECK(capture_exception_text(std::make_exception_ptr(std::logic_error("a \"b\"\\c\nd"))) == "a 'b''c d");
    CHECK(capture_exception_text(std::make_exception_ptr(42)) == "non-standard exception");
    const std::string longer(400U, 'x');
    CHECK(capture_exception_text(std::make_exception_ptr(std::runtime_error(longer))).size() ==
          strix::device::kCaptureDetailMax);
}

// The drafter's dense input widths staged before its first capture: zero and non-multiples of 32 dropped, sorted,
// unique (the widest one sizes the planes).
void capture_dense_width_list() {
    using strix::device::capture_dense_widths;
    const std::array widths{3072U, 2048U, 0U, 8192U, 2048U, 100U, 12288U};
    const auto out = capture_dense_widths(widths);
    CHECK((out == std::vector<unsigned>{2048U, 3072U, 8192U, 12288U}));
    CHECK(capture_dense_widths(std::span<const unsigned>{}).empty());
}

int main() {
    width_classes();
    resident_decode_step();
    resident_decode_step_fixed_round();
    resident_head_identity_receipt();
    capture_failure_detail();
    capture_dense_width_list();
    step_block();
    lane_resolution();
    width_policy();
    wide_table();
    wide_decode_table();
    window_step();
    wide_mixed_graph_rows();
    if (failures != 0) {
        std::fprintf(stderr, "step-lanes-tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("step-lanes-tests: PASS\n");
    return 0;
}
