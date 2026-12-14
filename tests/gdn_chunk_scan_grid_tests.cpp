// Scan grid of the HIP GDN chunk route (src/ops/recur/gated_delta_chunk_plan.hpp, scan_grid; the kernel pins its LDS and
// waves-per-EU target to the plan with static_asserts in src/core/gdn_chunk_scan.hpp). On gfx1151 (40 CUs = 20 WGPs in
// WGP mode) the one-CTA-per-value-head grid of Qwen4 (32 value heads) already reaches the device's wave floor, and a
// column split of the heads cannot beat it: its CTAs keep the full per-head LDS, so they exceed the WGPs' residency.
#include "ops/recur/gated_delta_chunk_plan.hpp"

#include <cstdio>
#include <initializer_list>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    namespace gc = strix::ops::recur::gdn_chunk;
    constexpr unsigned c32 = gc::scan_lds_bytes<32U>(), c64 = gc::scan_lds_bytes<64U>();
    // qk_raw 2*32*136*2 + KTs 128*40*2 + Ts/Ps 2*32*40*2 + Vs 32*136*2 + Gs 32*8 (the kernel comment's ~40.8 KiB).
    expect(c32 == 17408U + 10240U + 5120U + 8704U + 256U, "C32 scan LDS is 41,728 bytes");
    // qk_raw 2*64*136*2 + KTs 128*72*2 + three one-element FP16 arrays + Gs 64*8 (~52.5 KiB).
    expect(c64 == 34816U + 18432U + 6U + 512U, "C64 scan LDS is 53,766 bytes");
    expect(gc::scan_ctas_per_wgp(c32) == 3U && gc::scan_ctas_per_wgp(c64) == 2U, "3 C32 / 2 C64 scan CTAs per WGP");
    expect(gc::scan_waves_per_simd_target<32U>() == 6U && gc::scan_waves_per_simd_target<64U>() == 4U,
        "waves-per-EU targets 6 (C32) and 4 (C64), as the kernel attribute");

    // Qwen4-35B-A3B: 32 value heads; gfx1151: 20 WGPs.
    constexpr unsigned heads = 32U, wgps = 20U;
    expect(gc::scan_waves_per_simd_floor(heads, wgps) == 4U, "256 column waves over 80 SIMDs: floor of 4 waves per SIMD");
    for (const unsigned lds : {c32, c64}) {
        const auto one = gc::scan_grid(heads, 1U, wgps, lds);
        expect(one.ctas == 32U && one.waves_per_cta == 8U && one.resident == 32U && one.rounds == 1U,
            "one CTA per head: 32 CTAs resident in one round");
        expect(one.peak_waves_per_simd == gc::scan_waves_per_simd_floor(heads, wgps),
            "one CTA per head already reaches the device's wave floor");
        for (const unsigned split : {2U, 4U, 8U}) {
            const auto g = gc::scan_grid(heads, split, wgps, lds);
            expect(g.rounds >= 2U, "a column split exceeds the WGPs' LDS residency (a second dispatch round)");
            expect(g.makespan_units() >= one.makespan_units(), "no column split beats one CTA per head");
        }
    }
    const auto two64 = gc::scan_grid(heads, 2U, wgps, c64);
    expect(two64.ctas == 64U && two64.resident == 40U && two64.rounds == 2U, "C64 split 2: 64 CTAs, 40 resident");
    const auto two32 = gc::scan_grid(heads, 2U, wgps, c32);
    expect(two32.ctas == 64U && two32.resident == 60U && two32.rounds == 2U, "C32 split 2: 64 CTAs, 60 resident");

    // The fused gated norm (row epilogue) needs every column of a row in one CTA.
    expect(gc::scan_split_admitted(1U, true) && !gc::scan_split_admitted(2U, true) && gc::scan_split_admitted(2U, false) &&
        !gc::scan_split_admitted(3U, false) && !gc::scan_split_admitted(0U, false), "split admission");
    // A 16-head model on the same board: split 2 fits one round but its busiest SIMD still carries 2 waves (128 waves
    // over 80 SIMDs), the same peak as one CTA per head.
    const auto small = gc::scan_grid(16U, 2U, wgps, c64);
    expect(small.rounds == 1U && small.makespan_units() == gc::scan_grid(16U, 1U, wgps, c64).makespan_units(),
        "16 heads: split 2 fits one round and ties one CTA per head");
    expect(gc::scan_grid(heads, 3U, wgps, c64).ctas == 0U && gc::scan_grid(heads, 1U, 0U, c64).ctas == 0U,
        "inadmissible geometry yields an empty grid");

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("gdn_chunk_scan_grid_tests: ok");
    return 0;
}
