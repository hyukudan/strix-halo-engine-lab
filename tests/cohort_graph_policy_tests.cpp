#include "strix/exec/cohort_programs.hpp"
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
    if (argc == 3 && std::string_view(argv[1]) == "hip-full-step") {
        check(strix::serve::hip_full_step_graph_enabled() == (std::string_view(argv[2]) == "on"),
              "HIP full-step capture setting changed");
        return 0;
    }
    if (argc == 7 && std::string_view(argv[1]) == "hip-resident") {
        const auto on = [&](int arg) { return std::string_view(argv[arg]) == "on"; };
        using strix::serve::resolve_hip_resident_step_replay;
        using strix::serve::resident_kv_windows_supported;
        using enum strix::kv::Form;
        check(resolve_hip_resident_step_replay(false, false, bf16) == on(2), "scalar HIP replay setting changed");
        check(resolve_hip_resident_step_replay(true, false, bf16) == on(3), "resident request overrode the scalar setting");
        check(resolve_hip_resident_step_replay(false, true, bf16) == on(4), "automatic scalar replay overrode HIP run-ahead");
        check(resolve_hip_resident_step_replay(false, false, int8_token) == on(4),
              "binding without paged KV admission changed scalar replay");
        check(strix::serve::resolve_forward_graph_opt_in("STRIX_DSPARK_GRAPH") == on(5),
              "standalone DSpark graph setting changed");
        for (const auto form : {int4_g16, int8_token}) {
            const auto admitted = resident_kv_windows_supported(form, true, false);
            check(resolve_hip_resident_step_replay(false, false, form, admitted) == on(6),
                  "admitted paged KV did not follow the scalar replay policy");
            check(resolve_hip_resident_step_replay(false, true, form, admitted) == on(4),
                  "automatic paged replay overrode HIP run-ahead");
            const auto host_tail = resident_kv_windows_supported(form, true, true);
            check(resolve_hip_resident_step_replay(false, false, form, host_tail) == on(4),
                  "automatic replay admitted paged KV with a host tail");
        }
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
    check(policy.decode_width(33U, 64U) == (cohort ? (widths == "classes" ? 64U : 33U) : 0U),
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
}
