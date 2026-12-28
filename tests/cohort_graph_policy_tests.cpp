#include "strix/exec/cohort_programs.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/resident_kv.hpp"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

void check(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string_view(argv[1]) == "hip-full-step") {
        namespace serve = strix::serve;
        namespace exec = strix::exec;
        using enum strix::kv::Form;
        const bool requested = std::string_view(argv[2]) == "on";
        const bool enabled = std::string_view(argv[3]) == "on";
        check(serve::hip_full_step_graph_requested() == requested, "HIP full-step request lost");
        check(serve::hip_full_step_graph_enabled() == enabled, "HIP full-step capture setting changed");
        check(serve::resolve_hip_resident_step_replay(false, bf16) ==
                  (std::string_view(argv[4]) == "on"), "HIP full-step scalar binding changed");

        exec::RouteCounters counts;
        const exec::RouteCounterScope owner(&counts);
        serve::HipFullStepReceipt receipt;
        receipt.decline("test", exec::FullStepDecline::binding_mismatch, 8U);
        receipt.decline("test", exec::FullStepDecline::binding_mismatch, 8U);
        const auto at = static_cast<std::size_t>(exec::FullStepDecline::binding_mismatch);
        check(counts.full_step_declines[at] == (requested ? 2U : 0U), "full-step decline accounting changed");
        return 0;
    }
    if (argc == 8 && std::string_view(argv[1]) == "hip-resident") {
        const auto on = [&](int arg) { return std::string_view(argv[arg]) == "on"; };
        using strix::serve::resolve_hip_resident_step_replay;
        using strix::serve::resident_kv_windows_supported;
        using enum strix::kv::Form;
        check(resolve_hip_resident_step_replay(false, bf16) == on(2), "scalar HIP replay setting changed");
        check(resolve_hip_resident_step_replay(true, bf16) == on(3), "resident request overrode the scalar setting");
        check(resolve_hip_resident_step_replay(false, int8_token) == on(4),
              "binding without paged KV admission changed scalar replay");
        check(strix::serve::resolve_forward_graph_opt_in("STRIX_DSPARK_GRAPH") == on(5),
              "standalone DSpark graph setting changed");
        for (const auto form : {int4_g16, int8_token}) {
            const auto admitted = resident_kv_windows_supported(form, true, false);
            check(resolve_hip_resident_step_replay(false, form, admitted) == on(6),
                  "admitted paged KV did not follow the scalar replay policy");
            const auto host_tail = resident_kv_windows_supported(form, true, true);
            check(resolve_hip_resident_step_replay(false, form, host_tail) == on(4),
                  "automatic replay admitted paged KV with a host tail");
        }
        check(strix::serve::hip_resident_decode_advance_enabled() == on(7), "local HIP advance setting changed");
        return 0;
    }
    check(argc == 8, "expected width, graph, cohort, mixed, DFlash, Hy4 and output settings");
    const std::string_view widths = argv[1];
    const bool new_graphs = std::string_view(argv[2]) == "on";
    const bool cohort = std::string_view(argv[3]) == "on";
    const bool mixed = std::string_view(argv[4]) == "on";
    const bool dflash = std::string_view(argv[5]) == "on";
    const bool hy4 = std::string_view(argv[6]) == "on";
    const bool output = std::string_view(argv[7]) == "on";

    constexpr auto capacity = strix::exec::cohort_decode_capacity(
        64U, strix::exec::cuda_cohort_default_rows(true), false);
    check(capacity.rows == 64U && capacity.slots == 64U, "record single-pass C64 admission changed");
    const auto policy = strix::exec::resolve_cohort_programs(true);
    check(policy.enabled == cohort, "legacy cohort switch changed");
    check(policy.capture_enabled(true, false) == cohort, "legacy CUDA cohort capture changed");
    check(policy.capture_enabled(true, true) == cohort, "explicit HIP cohort capture changed");
    check(policy.capture_enabled(false, true) == (new_graphs && cohort), "automatic HIP cohort capture changed");
    check(!policy.capture_enabled(false, false), "cohort captured without an enabled backend");
    check(strix::exec::cohort_widths_name(policy.widths) == widths, "packed cohort width policy changed");
    check(policy.decode_width(11U, 64U) == (cohort ? (widths == "exact" ? 11U : 16U) : 0U),
          "narrow cohort lost its replay or changed physical width");
    check(policy.decode_width(33U, 64U) ==
              (cohort ? (widths == "classes" ? 64U : widths == "auto" ? 40U : 33U) : 0U),
          "partial wide cohort lost its replay or changed physical width");
    check(policy.decode_width(64U, 64U) == (cohort ? 64U : 0U), "record C64 cohort lost its replay");
    check(policy.capture_output == output, "cohort output capture setting changed");
    check(policy.capture_unpadded_output(32U, 32U) == output, "exact-width output capture setting changed");
    check(!policy.capture_unpadded_output(31U, 32U), "output capture admitted padding");
    check(!policy.capture_unpadded_output(0U, 0U), "empty forward admitted output capture");
    if (widths == "auto") {
        check(strix::exec::resolve_cohort_programs(false).widths == strix::exec::CohortWidthMode::exact,
              "automatic mode padded a binding that does not admit padding");
    }

    check(strix::serve::capture_eligible({}) == new_graphs, "new forward graph capture changed");
    check(!strix::serve::capture_eligible({.profiling = true}), "capture ignored active profiling");
    check(strix::serve::mixed_forward_graphs_enabled(true) == mixed, "packed mixed graph default changed");
    check(strix::serve::resolve_forward_graph_opt_in("STRIX_DFLASH_GRAPH") == dflash,
          "single-lane DFlash graph policy changed");
    check(strix::serve::resolve_forward_graph_opt_in("STRIX_HY4_WIDTH_GRAPHS") == hy4,
          "Hy4 verify graph policy changed");

    // UMA zero-copy graph input gate: admitted only on integrated HIP devices with opt-in enabled.
    check(strix::serve::forward_graph_uma_zero_copy_admitted(true, true, true),
          "UMA zero-copy should be admitted on integrated HIP when enabled");
    check(!strix::serve::forward_graph_uma_zero_copy_admitted(true, false, true),
          "UMA zero-copy must stay off on discrete HIP devices");
    check(!strix::serve::forward_graph_uma_zero_copy_admitted(false, true, true),
          "UMA zero-copy must stay off on non-HIP backends");
    check(!strix::serve::forward_graph_uma_zero_copy_admitted(true, true, false),
          "UMA zero-copy must respect explicit opt-out");
}
