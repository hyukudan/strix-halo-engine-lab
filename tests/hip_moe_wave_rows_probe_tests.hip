// moe-wave-rows bitwise probe (review P2-2): wave-row gate+up and down chain vs the incumbent per-slot block GEMV
// launches; every case must report differing_bytes 0. Shapes: Flash Next (H 2560, I 640: down width not % 256),
// Qwen4 (H 2048, I 512: Q4_K/Q5_1 whole-chunk paths), Q5_K and Q8_0 packs, widths not % 256, BF16 and FP32 input.
// Each case runs twice: rows=1 (one output row per wave) and rows=2 (STRIX_QWEN_MOE_WAVE_PAIR, two rows per wave);
// H32 cases run both again with stage_h32 (STRIX_MOE_H32_DECODE_STAGE: input and slots rotated once, staged leaves).
#include "strix/hip_moe_experts_launcher.hpp"
#include "strix/moe/h32.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>

int main() {
    using strix::moe_wave_rows_probe::Case;
    constexpr auto h32 = strix::moe_core::h32::gguf_type;
    const Case cases[] = {
        {12U, 7U, 2560U, 640U, 16U, 10U, true},
        {12U, 7U, 2560U, 640U, 16U, 10U, false},
        {12U, 7U, 2048U, 512U, 16U, 8U, true},
        {12U, 8U, 2048U, 512U, 16U, 8U, true},
        {12U, 7U, 2048U, 544U, 16U, 8U, false},
        {12U, 13U, 2048U, 512U, 16U, 8U, false},
        {13U, 13U, 2048U, 512U, 16U, 8U, true},
        {13U, 7U, 2560U, 640U, 16U, 10U, true},
        {8U, 8U, 2080U, 544U, 12U, 4U, false},
        {8U, 7U, 1056U, 160U, 12U, 6U, true},
        {8U, 13U, 1056U, 768U, 12U, 3U, false},
        {13U, 14U, 2048U, 512U, 16U, 8U, true},
        {13U, 14U, 1280U, 768U, 12U, 3U, false},
        {12U, 14U, 2560U, 512U, 16U, 10U, true},
        {12U, 12U, 2048U, 512U, 32U, 8U, true},
        {20U, 20U, 1056U, 160U, 12U, 3U, true},
        {h32, h32, 2048U, 512U, 32U, 8U, true, false, 64U},
        {13U, 14U, 1024U, 256U, 16U, 10U, true, false, 65U},
        {13U, 14U, 2048U, 512U, 16U, 8U, true, false, 128U},
        {12U, 7U, 2560U, 640U, 16U, 10U, true, false, 128U},
        {h32, h32, 1056U, 160U, 12U, 3U, false},
        {20U, 20U, 2048U, 512U, 16U, 8U, false},  // plain IQ4_NL whole chunks (register codebook leaves)
        // Expanded verify, cohort and the large-cohort segmented down path.
        {12U, 7U, 2048U, 512U, 32U, 12U, true, false, 8U},
        {12U, 12U, 2048U, 512U, 32U, 12U, true, false, 48U},
        {8U, 8U, 2048U, 512U, 32U, 16U, true, false, 128U},
        // Odd chunk counts exercise a final single gate chunk and pairs spanning down slots.
        {8U, 8U, 1280U, 768U, 12U, 3U, false},
        {20U, 20U, 1280U, 768U, 12U, 3U, true},
        {13U, 13U, 1280U, 768U, 12U, 3U, false},
    };
    int failures = 0;
    std::uint64_t seed = 0x5741564552535052ULL;
    try {
        for (const auto& base : cases) for (const bool stage : {false, true}) for (const bool pair : {false, true}) {
            // The staged arm needs an H32 triplet on K32 widths (both H32 shapes here are).
            if (stage && base.gate_up_type != h32) continue;
            Case c = base;
            c.pair = pair;
            c.stage_h32 = stage;
            // The staged arm reuses its unstaged twin's data (same seed) and leaves the incumbent seed order intact.
            const auto r = strix::moe_wave_rows_probe::run(c, stage ? seed - 2U + (pair ? 1U : 0U) : seed++);
            const bool fused = c.gate_up_type == 12U && !c.pair;
            const bool ok = r.gate_up_differing_bytes == 0U && r.down_differing_bytes == 0U &&
                r.window_down_differing_bytes == 0U && r.fused_activation_differing_bytes == 0U &&
                ((r.fused_activation_bytes != 0U) == fused);
            failures += ok ? 0 : 1;
            std::printf("fused_activation_bytes=%llu fused_differing_bytes=%llu ",
                static_cast<unsigned long long>(r.fused_activation_bytes),
                static_cast<unsigned long long>(r.fused_activation_differing_bytes));
            std::printf("window_rows=%u window_down_bytes=%llu window_differing_bytes=%llu ", c.window_rows,
                static_cast<unsigned long long>(r.window_down_bytes),
                static_cast<unsigned long long>(r.window_down_differing_bytes));
            std::printf("moe-wave-rows probe gate_up=%u down=%u H=%u I=%u K=%u input=%s rows=%u stage=%d gate_up_bytes=%llu "
                "differing_bytes=%llu down_bytes=%llu differing_bytes=%llu %s\n",
                c.gate_up_type, c.down_type, c.hidden, c.intermediate, c.top_k, c.bf16_input ? "bf16" : "fp32", c.pair ? 2U : 1U, c.stage_h32 ? 1 : 0,
                static_cast<unsigned long long>(r.gate_up_bytes), static_cast<unsigned long long>(r.gate_up_differing_bytes),
                static_cast<unsigned long long>(r.down_bytes), static_cast<unsigned long long>(r.down_differing_bytes),
                ok ? "PASS" : "FAIL");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moe-wave-rows probe error: %s\n", e.what());
        return 2;
    }
    std::printf("moe-wave-rows probe %s (%d failing cases)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
