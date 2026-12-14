// FMA-rows form policy (include/strix/fma_rows_policy.hpp): on the measured part (40 CUs) the CU-scaled rule picks
// exactly the forms of the former fixed rule (fill 80 work groups, 40 CUs) over the whole shape grid; other CU counts
// scale the fill target; the runtime report maps to CUs per architecture family.
#include "strix/fma_rows_policy.hpp"

#include <cstdio>
#include <cstdlib>

namespace F = strix::core::fma_rows;

namespace {

int failures = 0;
void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// The selection as it was before the policy took the CU count (constants of the gfx1151 table).
F::Form fixed_rule(unsigned in, unsigned rows, unsigned blocks, unsigned projections) {
    constexpr unsigned kFill = 80U, kCu = 40U;
    if (in <= F::kXresIn) {
        if (rows < F::kLongRows) return F::Form::Pipe128K16;
        const unsigned tiles = (rows + 63U) / 64U;
        if (tiles * ((blocks + 15U) / 16U) >= kFill) return F::Form::Xres16;
        if (tiles * ((blocks + 7U) / 8U) >= kFill) return F::Form::Xres8;
        return F::Form::Xres4;
    }
    if (rows >= F::kLongRows) return projections > 1U ? F::Form::PipeNp3 : F::Form::Pipe64;
    return ((rows + 127U) / 128U) * blocks < kCu ? F::Form::Pipe64 : F::Form::Pipe128;
}

void test_measured_part_unchanged() {
    const unsigned ins[] = {32U, 64U, 96U, 128U, 160U, 512U, 4096U, 6144U};
    unsigned checked = 0, diffs = 0;
    for (unsigned in : ins)
        for (unsigned rows = 1U; rows <= 16384U; rows += (rows < 512U ? 1U : 61U))
            for (unsigned blocks = 1U; blocks <= 400U; ++blocks)
                for (unsigned p = 1U; p <= F::kGroupMax; ++p) {
                    ++checked;
                    if (F::select_form(in, rows, blocks, p, F::kMeasuredComputeUnits) != fixed_rule(in, rows, blocks, p)) ++diffs;
                }
    std::printf("measured part: %u shapes, %u differences\n", checked, diffs);
    require(checked > 1000000U && diffs == 0U, "40 CUs reproduce the fixed rule on every shape");
}

void test_scaling() {
    require(F::fill_groups(40U) == 80U, "fill target 80 on 40 CUs");
    require(F::fill_groups(20U) == 40U, "fill target scales with the CU count");
    // 4096 rows, 128 inputs: 64 tiles. 16 blocks -> 64 x 1 = 64 groups: below 80 (Xres8 needs 64 x 2 = 128 >= 80),
    // above a 20-CU part's 40.
    require(F::select_form(128U, 4096U, 16U, 1U, 40U) == F::Form::Xres8, "40 CUs: 64 groups do not fill");
    require(F::select_form(128U, 4096U, 16U, 1U, 20U) == F::Form::Xres16, "20 CUs: 64 groups fill");
    // Short chains, 1024 rows: 8 x blocks groups against the CU count.
    require(F::select_form(4096U, 1024U, 4U, 1U, 40U) == F::Form::Pipe64, "40 CUs: 32 groups < 40");
    require(F::select_form(4096U, 1024U, 4U, 1U, 32U) == F::Form::Pipe128, "32 CUs: 32 groups fill");
    require(F::select_form(4096U, 1024U, 4U, 1U, 304U) == F::Form::Pipe64, "304 CUs: 32 groups do not");
}

// One reported count, two named units: RDNA reports WGPs (two CUs each), GCN/CDNA report CUs.
void test_processor_units() {
    namespace arch = strix::hip::arch;
    using Units = arch::ProcessorUnits;
    // The bridge every per-CU planner on the measured part depends on: gfx1151 reports 20 WGPs = 40 CUs.
    static_assert(arch::processor_units_from("gfx1151", 20U) == Units{20U, 20U, 40U});
    static_assert(arch::processor_units_from("gfx1151", 20U).compute_units == arch::caps(arch::Target::Gfx1151).compute_units);
    // The feature suffix of gcnArchName does not change the unit.
    static_assert(arch::processor_units_from("gfx1151:sramecc-:xnack-", 20U) == Units{20U, 20U, 40U});
    static_assert(arch::processor_units_from("gfx1100", 48U) == Units{48U, 48U, 96U});
    static_assert(arch::processor_units_from("gfx1201", 32U) == Units{32U, 32U, 64U});
    static_assert(arch::processor_units_from("gfx1030", 40U) == Units{40U, 40U, 80U});
    // CDNA: the report is CUs and there is no WGP.
    static_assert(arch::processor_units_from("gfx942", 304U) == Units{304U, 0U, 304U});
    static_assert(arch::processor_units_from("gfx90a", 104U) == Units{104U, 0U, 104U});
    // No report, or not a HIP architecture name: neither unit is known; the raw count is kept.
    static_assert(arch::processor_units_from("gfx1151", 0U) == Units{0U, 0U, 0U});
    static_assert(arch::processor_units_from("sm_120", 188U) == Units{188U, 0U, 0U});
    static_assert(arch::processor_units_from("", 20U) == Units{20U, 0U, 0U});
    static_assert(arch::reported_unit_name(arch::processor_units_from("gfx1151", 20U)) == "wgp");
    static_assert(arch::reported_unit_name(arch::processor_units_from("gfx942", 304U)) == "cu");
    static_assert(arch::reported_unit_name(arch::processor_units_from("sm_120", 188U)) == "unknown");
    static_assert(arch::reported_unit_name(arch::processor_units_from("gfx1151", 0U)) == "unknown");
    // Every architecture: compute_units is compute_units_from, and a WGP is never reported together with CUs == WGPs.
    for (const char* name : {"gfx1151", "gfx1150", "gfx1100", "gfx1200", "gfx1201", "gfx1030", "gfx942", "gfx950",
                             "gfx90a", "sm_120", "gfx", ""})
        for (const unsigned reported : {0U, 1U, 20U, 40U, 304U}) {
            const auto units = arch::processor_units_from(name, reported);
            require(units.reported == reported, "the raw report is kept");
            require(units.compute_units == arch::compute_units_from(name, reported), "CUs follow compute_units_from");
            require(units.workgroup_processors == 0U || units.compute_units == 2U * units.workgroup_processors,
                    "a WGP is two CUs");
            require(units.workgroup_processors == 0U || units.workgroup_processors == reported, "RDNA reports WGPs");
        }
}

void test_compute_units_from() {
    require(F::compute_units_from("gfx1151", 20U) == 40U, "gfx1151: 20 WGPs = 40 CUs");
    require(F::compute_units_from("gfx1100", 48U) == 96U, "gfx1100: WGPs");
    require(F::compute_units_from("gfx1201", 32U) == 64U, "gfx1201: WGPs");
    require(F::compute_units_from("gfx1030", 40U) == 80U, "gfx1030: WGPs");
    require(F::compute_units_from("gfx942", 304U) == 304U, "gfx942: CUs");
    require(F::compute_units_from("gfx90a", 104U) == 104U, "gfx90a: CUs");
    require(F::compute_units_from("gfx1151", 0U) == 0U, "no report: unknown");
    require(F::compute_units_from("sm_120", 188U) == 0U, "not a HIP arch name: unknown");
    require(F::compute_units_from("gfx8", 10U) == 0U, "short name: unknown");
    require(F::compute_units_from("gfx803", 64U) == 0U, "unmapped family: unknown");
}

}  // namespace

int main() {
    test_measured_part_unchanged();
    test_scaling();
    test_compute_units_from();
    test_processor_units();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("fma_rows policy tests PASS\n");
    return EXIT_SUCCESS;
}
