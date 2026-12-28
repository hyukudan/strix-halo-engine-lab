// Shared expert GEMM table (src/moe_core/expert_gemm_select.hpp): format x backend x M regime selection.
#include "moe_core/expert_gemm_select.hpp"

#include <cstdio>

namespace {
namespace g = strix::moe_core::expert_gemm;
namespace lp = strix::lowprec;
int failures = 0;
void check(bool ok, const char* what, unsigned rows) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s rows=%u\n", what, rows);
}
} // namespace

int main() {
    const auto sm120 = lp::capabilities(lp::Device::sm_120);
    const auto sm90 = lp::capabilities(lp::Device::sm_90);
    const auto rdna35 = lp::capabilities(lp::Device::rdna35);
    unsigned cases = 0;
    for (unsigned rows = 1U; rows <= 512U; ++rows) {
        const auto regime = g::regime_for(rows);
        check(regime == (rows <= 16U ? g::Regime::small_m : rows <= 64U ? g::Regime::mid : g::Regime::prefill), "regime", rows);
        // NVFP4 on sm_120: grouped_w4a4 enabled across small-M (R<=16), mid (R<=64) and prefill in FAST;
        // TURBO selects grouped_fused in small-M and grouped_w4a4 in mid/prefill.
        const bool small = rows <= 64U;
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, true) == g::Body::grouped_w4a4,
              "nvfp4 sm120 table default", rows);
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, g::Tier::fast) == g::Body::grouped_w4a4,
              "nvfp4 sm120 fast tier", rows);
        using F = strix::weight::DecoderFormat;
        for (const auto tier : {g::Tier::exact, g::Tier::fast, g::Tier::turbo}) {
            check(g::select(F::nvfp4, sm120, rows, tier) == g::select(g::ExpertWeights::nvfp4, sm120, rows, tier),
                "typed NVFP4 selection", rows);
            check(g::select(F::mxfp8, sm120, rows, tier) == g::select(g::ExpertWeights::mxfp8, sm120, rows, tier),
                "typed MXFP8 selection", rows);
            check(g::select(F::q4_k, rdna35, rows, tier, g::Override::w4a4) ==
                      g::select(g::ExpertWeights::gguf_kquant, rdna35, rows, tier, g::Override::w4a4),
                "typed GGUF selection", rows);
        }
        const bool fuse = rows <= 16U;
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, g::Tier::turbo) ==
                  (fuse ? g::Body::grouped_fused : g::Body::grouped_w4a4), "nvfp4 turbo table", rows);
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, g::Tier::turbo, g::Override::incumbent) == g::Body::incumbent,
              "nvfp4 turbo override incumbent", rows);
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, g::Tier::exact, g::Override::w4a4) == g::Body::incumbent,
              "nvfp4 exact tier", rows);
        for (const auto caps : {sm90, rdna35})
            check(g::select(g::ExpertWeights::nvfp4, caps, rows, g::Tier::turbo) == g::Body::incumbent, "turbo other backend", rows);
        check(g::select(g::ExpertWeights::mxfp8, sm120, rows, g::Tier::turbo) ==
                  (fuse ? g::Body::grouped_fused : small ? g::Body::grouped_mxfp8 : g::Body::incumbent),
              "mxfp8 turbo table", rows);
        for (const auto weights : {g::ExpertWeights::nvfp4, g::ExpertWeights::mxfp8}) {
            const auto split = weights == g::ExpertWeights::nvfp4 ? g::Body::grouped_w4a4
                             : small ? g::Body::grouped_mxfp8 : g::Body::incumbent;
            check(g::select(weights, sm120, rows, g::Tier::turbo, g::Override::w4a4) == split,
                  "fixed split at all widths", rows);
            check(g::select(weights, sm120, rows, g::Tier::turbo, g::Override::fused) ==
                      (small ? g::Body::grouped_fused : split), "fixed fused through mid", rows);
            check(g::select(weights, sm120, rows, g::Tier::fast, g::Override::fused) == split,
                  "no fused body in FAST", rows);
            for (const auto over : {g::Override::table, g::Override::fused, g::Override::w4a4, g::Override::incumbent})
                check(g::select(weights, sm120, rows, g::Tier::exact, over) == g::Body::incumbent,
                      "EXACT override is inert", rows);
            check(g::select(weights, rdna35, rows, g::Tier::turbo, g::Override::fused) == g::Body::incumbent,
                  "fused override requires block-scaled capability", rows);
        }
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, true, g::Override::w4a4) == g::Body::grouped_w4a4,
              "nvfp4 sm120 override w4a4", rows);
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, true, g::Override::incumbent) == g::Body::incumbent,
              "nvfp4 sm120 override incumbent", rows);
        // EXACT never selects a body, whatever the override.
        check(g::select(g::ExpertWeights::nvfp4, sm120, rows, false, g::Override::w4a4) == g::Body::incumbent, "exact", rows);
        // No body: other backends, and formats without a block-scaled body (MXFP8 coda, GGUF, EXL3).
        check(g::select(g::ExpertWeights::nvfp4, sm90, rows, true, g::Override::w4a4) == g::Body::incumbent, "nvfp4 other backend", rows);
        // RDNA 3.5: NVFP4 / MXFP8 banks take the integer W4A4 body across small_m (R<=16), mid (R<=64) and prefill
        // when explicitly asked (Override::w4a4); default table stays incumbent in FAST/TURBO, and EXACT never selects it.
        for (const auto weights : {g::ExpertWeights::nvfp4, g::ExpertWeights::mxfp8}) {
            check(g::select(weights, rdna35, rows, true, g::Override::w4a4) == g::Body::grouped_iu4a4,
                  "rdna35 integer body: explicit across small_m / mid / prefill", rows);
            check(g::select(weights, rdna35, rows, true) == g::Body::incumbent && g::select(weights, rdna35, rows, g::Tier::turbo) == g::Body::incumbent,
                  "rdna integer body is opt-in in every tier", rows);
            check(g::select(weights, rdna35, rows, false, g::Override::w4a4) == g::Body::incumbent, "rdna exact", rows);
        }
        for (const auto weights : {g::ExpertWeights::gguf_kquant, g::ExpertWeights::gguf_iq, g::ExpertWeights::exl3_trellis})
            check(g::select(weights, sm120, rows, true, g::Override::w4a4) == g::Body::incumbent, "unsupported format", rows);
        // MXFP8 coda banks: small-M / mid enabled in FAST on sm_120, prefill incumbent, never EXACT, never off sm_120.
        check(g::select(g::ExpertWeights::mxfp8, sm120, rows, true) ==
                  (small ? g::Body::grouped_mxfp8 : g::Body::incumbent), "mxfp8 table default", rows);
        check(g::select(g::ExpertWeights::mxfp8, sm120, rows, true, g::Override::incumbent) == g::Body::incumbent,
              "mxfp8 override incumbent", rows);
        check(g::select(g::ExpertWeights::mxfp8, sm120, rows, true, g::Override::w4a4) ==
                  (small ? g::Body::grouped_mxfp8 : g::Body::incumbent), "mxfp8 override", rows);
        check(g::select(g::ExpertWeights::mxfp8, sm120, rows, false, g::Override::w4a4) == g::Body::incumbent, "mxfp8 exact", rows);
        check(g::select(g::ExpertWeights::mxfp8, sm90, rows, true, g::Override::w4a4) == g::Body::incumbent, "mxfp8 sm90", rows);
        ++cases;
    }
    check(g::has_body(g::ExpertWeights::nvfp4, sm120), "has_body nvfp4", 0U);
    using F = strix::weight::DecoderFormat;
    check(g::select(F::nvfp4, sm120, 16U, g::Tier::turbo) == g::Body::grouped_fused &&
              g::select(F::mxfp8, sm120, 32U, g::Tier::turbo) == g::Body::grouped_mxfp8,
          "typed block-scaled banks retain their launch policy", 16U);
    check(g::select(F::q5_k, rdna35, 128U, g::Tier::fast, g::Override::w4a4) == g::Body::grouped_iu4a4 &&
              g::select(F::q5_k, rdna35, 128U, g::Tier::exact, g::Override::w4a4) == g::Body::incumbent,
          "typed RDNA grouped body retains its tier gate", 128U);
    check(g::select_wave_rows(13U, 13U, 14U) == g::Body::wave_rows &&
              g::select_wave_rows(13U, 12U, 14U) == g::Body::incumbent &&
              g::select_wave_rows(13U, 13U, 201U) == g::Body::incumbent,
          "ordered wave rows admit mixed K-quant down formats only with matching gate/up", 1U);
    check(g::has_body(g::ExpertWeights::mxfp8, sm120), "has_body mxfp8", 0U);
    for (const auto weights : {g::ExpertWeights::gguf_kquant, g::ExpertWeights::gguf_iq, g::ExpertWeights::exl3_trellis})
        check(!g::has_body(weights, sm120), "has_body unsupported", 0U);
    check(!g::has_body(g::ExpertWeights::nvfp4, lp::capabilities(lp::Device::cpu_reference)), "has_body cpu", 0U);
    check(g::select(g::ExpertWeights::nvfp4, sm120, 0U, g::Tier::turbo) == g::Body::incumbent, "empty launch", 0U);
    check(g::fused_policy_identity(g::Override::table) == g::kRegimeIdentity &&
              g::fused_policy_identity(g::Override::fused) == g::kFusedIdentity &&
              g::fused_policy_identity(g::Override::w4a4).empty() &&
              g::fused_policy_identity(g::Override::incumbent).empty(), "fused workspace policy", 0U);
    std::printf("expert_gemm_select: %u launch widths, %d failures\n", cases, failures);
    return failures == 0 ? 0 : 1;
}
