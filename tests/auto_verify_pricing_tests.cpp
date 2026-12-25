// Host unit tests for auto_verify_pricing.hpp and CUDA classification in profiles/hy4.hpp.
#include "strix/device/profiles.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/spec/auto_verify_pricing.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

bool near(double a, double b, double tol = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

strix::spec::TargetResidentBytes sample_moe_target_bytes() {
    // Representative sparse MoE target (512 experts, top-16, 41 MoE layers, int4_g128 routed experts).
    strix::spec::TargetResidentBytes b{};
    b.fixed_weight_bytes = 7'154'000'000ULL;
    b.per_row_kv_bytes = 46'000'000ULL;
    b.expert_bytes = 3'758'096ULL;
    b.experts = 512U;
    b.top_k = 16U;
    b.moe_layers = 41U;
    return b;
}

strix::spec::DrafterCostBytes sample_drafter_bytes() {
    return strix::spec::derive_drafter_cost_bytes(1'100'000'000ULL, 45'000'000ULL, 5U, 2U);
}

void test_resident_byte_derivation() {
    using namespace strix::spec;
    const auto b = sample_moe_target_bytes();
    const auto moe = derive_moe_verify_bytes(b);
    check(near(moe.fixed_gb, 7.154, 1e-9), "derive_moe_verify_bytes fixed_gb");
    check(near(moe.per_row_gb, 0.046, 1e-9), "derive_moe_verify_bytes per_row_gb");
    check(near(moe.expert_gb, 0.003758096, 1e-9), "derive_moe_verify_bytes expert_gb");
    check(moe.experts == 512U && moe.top_k == 16U && moe.moe_layers == 41U, "derive_moe_verify_bytes geometry");

    const std::uint64_t total_routed = b.expert_bytes * b.experts * b.moe_layers;
    check(bytes_per_routed_expert(total_routed, b.experts, b.moe_layers) == b.expert_bytes,
          "bytes_per_routed_expert round-trip");
    check(bytes_per_routed_expert(total_routed, 0U, 41U) == 0U &&
              bytes_per_routed_expert(total_routed, 512U, 0U) == 0U,
          "bytes_per_routed_expert zero-guard");

    // Dense model (experts == 0) produces zero expert fields.
    TargetResidentBytes dense{};
    dense.fixed_weight_bytes = 14'000'000'000ULL;
    dense.per_row_kv_bytes = 20'000'000ULL;
    const auto dense_bytes = derive_moe_verify_bytes(dense);
    check(dense_bytes.experts == 0U && dense_bytes.top_k == 0U && dense_bytes.moe_layers == 0U &&
              dense_bytes.expert_gb == 0.0,
          "derive_moe_verify_bytes dense model");

    // Clamping top_k > experts prevents downstream geometry errors.
    TargetResidentBytes clamped = b;
    clamped.experts = 8U;
    clamped.top_k = 32U;
    const auto clamped_bytes = derive_moe_verify_bytes(clamped);
    check(clamped_bytes.top_k == 8U, "derive_moe_verify_bytes clamps top_k <= experts");
}

void test_curve_monotonicity_strix_halo_and_rtx_pro_6000() {
    using namespace strix::spec;
    const auto* halo = strix::device::find_profile("strix-halo-128");
    const auto* rtx = strix::device::find_profile("rtx-pro-6000-blackwell-96");
    check(halo != nullptr && halo->memory_gbytes_ps > 200.0 && halo->memory_gbytes_ps < 300.0,
          "strix-halo-128 profile present (~243 GB/s)");
    check(rtx != nullptr && near(rtx->memory_gbytes_ps, 1792.0, 1e-6),
          "rtx-pro-6000-blackwell-96 profile present (1792 GB/s)");
    if (!halo || !rtx) return;

    const auto moe = derive_moe_verify_bytes(sample_moe_target_bytes());
    const auto drafter = sample_drafter_bytes();

    const auto halo_curve = auto_verify_seed_curve(moe, *halo, 8U);
    const auto rtx_curve = auto_verify_seed_curve(moe, *rtx, 8U);
    check(halo_curve.size() == 8U && rtx_curve.size() == 8U, "curves cover R=1..8");

    for (std::size_t i = 0; i < 8U; ++i) {
        check(std::isfinite(halo_curve[i]) && halo_curve[i] > 0.0, "strix-halo curve positive finite");
        check(std::isfinite(rtx_curve[i]) && rtx_curve[i] > 0.0, "rtx-pro-6000 curve positive finite");
        check(rtx_curve[i] < halo_curve[i], "rtx-pro-6000 faster than strix-halo at every R");
        if (i > 0U) {
            check(halo_curve[i] > halo_curve[i - 1U], "strix-halo curve strictly monotonic R=1..8");
            check(rtx_curve[i] > rtx_curve[i - 1U], "rtx-pro-6000 curve strictly monotonic R=1..8");
        }
    }

    // Drafter seed costs scale inversely with device bandwidth and stay positive/finite.
    const auto halo_draft = auto_drafter_seed_costs(drafter, *halo);
    const auto rtx_draft = auto_drafter_seed_costs(drafter, *rtx);
    check(std::isfinite(halo_draft.flush_ms) && halo_draft.flush_ms > 0.0 &&
              std::isfinite(halo_draft.step_ms) && halo_draft.step_ms > 0.0,
          "strix-halo drafter seeds positive finite");
    check(std::isfinite(rtx_draft.flush_ms) && rtx_draft.flush_ms > 0.0 &&
              std::isfinite(rtx_draft.step_ms) && rtx_draft.step_ms > 0.0,
          "rtx-pro-6000 drafter seeds positive finite");
    check(rtx_draft.flush_ms < halo_draft.flush_ms && rtx_draft.step_ms < halo_draft.step_ms,
          "rtx-pro-6000 drafter seeds faster than strix-halo");

    // Anchoring to a measured R=1 probe absorbs launch/OS overhead cleanly while preserving monotonicity.
    const double probe_rtx_ms = 13.43;
    const auto anchored_rtx = auto_verify_seed_curve(moe, *rtx, 8U, probe_rtx_ms);
    check(near(anchored_rtx[0], probe_rtx_ms, 1e-6), "probe-anchored R=1 matches measured probe");
    for (std::size_t i = 1; i < 8U; ++i) {
        check(anchored_rtx[i] > anchored_rtx[i - 1U], "probe-anchored RTX curve strictly monotonic");
    }

    // Anchoring to a faster-than-nominal probe self-calibrates instead of throwing or going negative.
    const double fast_probe_ms = 2.5;
    const auto self_cal_rtx = auto_verify_seed_curve(moe, *rtx, 8U, fast_probe_ms);
    check(near(self_cal_rtx[0], fast_probe_ms, 1e-6), "fast probe self-calibrates R=1");
    for (std::size_t i = 1; i < 8U; ++i) {
        check(std::isfinite(self_cal_rtx[i]) && self_cal_rtx[i] > self_cal_rtx[i - 1U],
              "fast-probe self-calibrated curve monotonic and finite");
    }

    // Multi-rank TP cuts streaming slope and preserves monotonicity.
    const auto tp2_halo = auto_verify_seed_curve(moe, *halo, 8U, std::nullopt, {}, 2U, 0.25, 4U);
    check(tp2_halo.size() == 8U && tp2_halo[7] < halo_curve[7], "TP2 reduces wide-window verify wall");
    for (std::size_t i = 1; i < 8U; ++i) {
        check(tp2_halo[i] > tp2_halo[i - 1U], "TP2 curve strictly monotonic");
    }
}

void test_unmeasured_and_adversarial_profiles_safe() {
    using namespace strix::spec;
    const auto moe = derive_moe_verify_bytes(sample_moe_target_bytes());
    const auto drafter = sample_drafter_bytes();

    // Every profile in the catalogue (including every unmeasured row and "custom") produces finite positive curves.
    std::size_t unmeasured_checked = 0U;
    for (const auto& prof : strix::device::catalogue()) {
        if (prof.unmeasured || prof.memory_gbytes_ps <= 0.0) ++unmeasured_checked;
        const double gbps = effective_bandwidth_gbps(prof);
        check(std::isfinite(gbps) && gbps > 0.0, "catalogue effective_bandwidth_gbps positive finite");

        const auto curve = auto_verify_seed_curve(moe, prof, 8U);
        check(curve.size() == 8U, "catalogue curve length 8");
        for (std::size_t i = 0; i < curve.size(); ++i) {
            check(std::isfinite(curve[i]) && curve[i] > 0.0, "catalogue curve positive finite");
            if (i > 0U) check(curve[i] >= curve[i - 1U], "catalogue curve non-decreasing");
        }
        const auto dcost = auto_drafter_seed_costs(drafter, prof);
        check(std::isfinite(dcost.flush_ms) && dcost.flush_ms > 0.0 &&
                  std::isfinite(dcost.step_ms) && dcost.step_ms > 0.0,
              "catalogue drafter costs positive finite");
    }
    check(unmeasured_checked >= 5U, "exercised multiple unmeasured profiles from catalogue");

    // Default zero-initialized Profile + adversarial NaN/Inf/negative calibration & byte inputs.
    strix::device::Profile zero_profile{};
    zero_profile.unmeasured = true;
    zero_profile.memory_gbytes_ps = 0.0;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    PricingCalibration bad_cal{};
    bad_cal.bw_efficiency = 0.0;
    bad_cal.launch_overhead_us = -5.0;
    bad_cal.fallback_gbps = qnan;
    bad_cal.min_verify_ms = -1.0;
    bad_cal.min_draft_ms = inf;

    MoeVerifyBytes bad_bytes{};
    bad_bytes.fixed_gb = -10.0;
    bad_bytes.per_row_gb = qnan;
    bad_bytes.expert_gb = inf;
    bad_bytes.experts = 0U;
    bad_bytes.top_k = 16U;
    bad_bytes.moe_layers = 0U;

    const auto safe_curve = auto_verify_seed_curve(bad_bytes, zero_profile, 8U, qnan, bad_cal, 0U, -3.0, 2U);
    check(safe_curve.size() == 8U, "adversarial curve length 8");
    for (std::size_t i = 0; i < safe_curve.size(); ++i) {
        check(std::isfinite(safe_curve[i]) && safe_curve[i] > 0.0, "adversarial curve has no NaN/Inf/negative");
        if (i > 0U) check(safe_curve[i] >= safe_curve[i - 1U], "adversarial curve monotonic");
    }

    DrafterCostBytes bad_draft{qnan, -2.0, 0U, 0U};
    const auto safe_draft = auto_drafter_seed_costs(bad_draft, zero_profile, bad_cal, 0U);
    check(std::isfinite(safe_draft.flush_ms) && safe_draft.flush_ms >= 0.0 &&
              std::isfinite(safe_draft.step_ms) && safe_draft.step_ms >= 0.0,
          "adversarial drafter costs non-negative finite");

    // Unmeasured profile with a measured R=1 probe self-calibrates cleanly.
    const auto probed_unmeasured = auto_verify_seed_curve(moe, zero_profile, 8U, 15.0);
    check(near(probed_unmeasured[0], 15.0, 1e-6), "unmeasured profile honors measured R=1 probe");
    for (std::size_t i = 1; i < 8U; ++i) {
        check(std::isfinite(probed_unmeasured[i]) && probed_unmeasured[i] > probed_unmeasured[i - 1U],
              "unmeasured probed curve strictly monotonic");
    }
}

void test_fit_and_cost_table_cache_integration() {
    using namespace strix::spec;
    const auto* rtx = strix::device::find_profile("rtx-pro-6000-blackwell-96");
    check(rtx != nullptr, "rtx profile available for cache/fit integration");
    if (!rtx) return;

    const auto moe = derive_moe_verify_bytes(sample_moe_target_bytes());
    const auto drafter = sample_drafter_bytes();

    // Cold pricing -> MoeVerifyFit online learning -> record_fit_to_cache -> warm resolve_auto_verify_pricing.
    const auto cold = resolve_auto_verify_pricing(moe, drafter, *rtx, 8U, 13.43);
    check(cold.warm_verify_entries == 0U && cold.warm_draft_entries == 0U, "cold resolution has 0 warm entries");
    check(cold.verify_curve.size() == 8U && near(cold.verify_curve[0], 13.43, 1e-6), "cold pricing anchored to probe");

    auto fit = cold.make_fit();
    fit.observe(1U, 13.5);
    fit.observe(4U, 28.0);
    fit.observe(8U, 46.8);
    check(fit.passes() == 3U, "MoeVerifyFit absorbed 3 passes");

    const auto tmp_dir = std::filesystem::temp_directory_path() / "strix_auto_verify_pricing_test_cache";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    strix::CostTableKey key{"auto-pricing-test", "bin-sha", "sm_120", "moe-model", "fast", 0U};
    strix::CostTableCache cache(tmp_dir, key, verify_cost_table_options());
    const auto recorded = record_fit_to_cache(cache, fit, 8U);
    check(recorded == 8U, "record_fit_to_cache records all 8 verify rows");
    cache.record(draft_cost_entry(1U), {1.20, 10U});
    cache.record(draft_cost_entry(5U), {1.40, 10U});

    const auto warm = resolve_auto_verify_pricing(moe, drafter, *rtx, 8U, std::nullopt, &cache);
    check(warm.warm_verify_entries == 8U && warm.warm_draft_entries == 2U, "warm resolution merges cache entries");
    check(near(warm.draft_costs.step_ms, 0.05, 1e-6) && near(warm.draft_costs.flush_ms, 1.20, 1e-6),
          "warm draft costs recover flush_ms and step_ms from draft.k*");
    for (std::size_t i = 1; i < 8U; ++i) {
        check(warm.verify_curve[i] >= warm.verify_curve[i - 1U], "warm curve stays monotonic");
    }

    // Dense target also constructs MoeVerifyFit cleanly.
    TargetResidentBytes dense{};
    dense.fixed_weight_bytes = 12'000'000'000ULL;
    dense.per_row_kv_bytes = 16'000'000ULL;
    const auto dense_pricing = resolve_auto_verify_pricing(derive_moe_verify_bytes(dense), drafter, *rtx, 8U);
    auto dense_fit = dense_pricing.make_fit();
    dense_fit.observe(1U, dense_pricing.verify_curve[0]);
    dense_fit.observe(4U, dense_pricing.verify_curve[3]);
    check(dense_fit.passes() == 2U && dense_fit.verify_ms(8U) >= dense_fit.verify_ms(1U),
          "dense target integrates cleanly with MoeVerifyFit");

    std::filesystem::remove_all(tmp_dir, ec);
}

void test_hy4_profile_cuda_classification() {
    namespace hp = strix::hy4::profile;
    namespace sp = strix::profile;

    // Preserve exact enum ordinals for existing HIP/unknown callers.
    check(static_cast<std::uint8_t>(hp::Device::unknown) == 0U &&
              static_cast<std::uint8_t>(hp::Device::gfx1151) == 1U,
          "unknown=0 and gfx1151=1 ordinals preserved");

    // Device classification: HIP, Blackwell sm_120/sm_120a/sm_121, general CUDA, unknown.
    check(hp::device_of("gfx1151") == hp::Device::gfx1151 &&
              hp::device_of("gfx1151:sramecc+:xnack-") == hp::Device::gfx1151,
          "gfx1151 classification preserved");
    check(hp::device_of("sm_120") == hp::Device::sm_120 &&
              hp::device_of("sm_120a") == hp::Device::sm_120 &&
              hp::device_of("sm_120f") == hp::Device::sm_120 &&
              hp::device_of("sm_121") == hp::Device::sm_120 &&
              hp::device_of("sm_121a") == hp::Device::sm_120 &&
              hp::device_of("cuda:sm_120a") == hp::Device::sm_120,
          "Blackwell sm_120/sm_120a/sm_121 classification");
    check(hp::device_of("cuda") == hp::Device::cuda &&
              hp::device_of("sm_89") == hp::Device::cuda &&
              hp::device_of("sm_90a") == hp::Device::cuda &&
              hp::device_of("cuda:sm_89") == hp::Device::cuda,
          "general CUDA classification");
    check(hp::device_of("gfx1100") == hp::Device::unknown &&
              hp::device_of("") == hp::Device::unknown &&
              hp::device_of("sm_") == hp::Device::unknown &&
              hp::device_of("sm_abc") == hp::Device::unknown,
          "unknown arch classification preserved");

    check(!hp::is_cuda(hp::Device::unknown) && !hp::is_cuda(hp::Device::gfx1151) &&
              hp::is_cuda(hp::Device::sm_120) && hp::is_cuda(hp::Device::cuda),
          "is_cuda predicate");
    check(hp::backend_name(hp::Device::gfx1151) == "hip" &&
              hp::backend_name(hp::Device::unknown) == "hip" &&
              hp::backend_name(hp::Device::sm_120) == "cuda" &&
              hp::backend_name(hp::Device::cuda) == "cuda",
          "backend_name mapping");
    check(hp::engine().tag == "hy4-hip", "static engine tag preserved for HIP callers");

    const auto resolve_tier = [](hp::Device dev, hp::Topology topo, sp::Name tier, std::uint64_t prompt_tokens = 8192U,
                                 bool tp = false) {
        sp::Inputs in;
        in.profile = tier;
        in.env = [](const char*) -> const char* { return nullptr; };
        hp::Regime r{};
        r.device = dev;
        r.topology = topo;
        r.prompt_tokens = prompt_tokens;
        r.tensor_split = tp;
        return hp::resolve(r, in);
    };

    // CUDA sm_120a and general CUDA do NOT silently decline FAST / TURBO levers.
    for (const auto dev : {hp::Device::sm_120, hp::Device::cuda}) {
        check(hp::prompt_window_band(dev, hp::Topology::one_node) == 32568U, "CUDA prompt_window_band");

        const auto exact = resolve_tier(dev, hp::Topology::one_node, sp::Name::standard);
        check(exact->find("head_q8")->value == "0" && exact->find("prompt_rows")->value == "0" &&
                  exact->find("moe_route_bf16")->value == "0" && exact->find("decode_q6")->value == "off",
              "CUDA EXACT stays at builtins");

        const auto fast = resolve_tier(dev, hp::Topology::one_node, sp::Name::fast);
        check(fast->engine.tag == "hy4-cuda", "CUDA resolved engine tag");
        check(fast->find("prompt_rows")->value == "4096" && fast->find("prompt_rows")->status == sp::Status::set,
              "CUDA FAST admits prompt_rows=4096");
        check(fast->find("head_q8")->value == "1" && fast->find("head_q8")->status == sp::Status::set,
              "CUDA FAST admits head_q8=1");
        check(fast->find("moe_route_bf16")->value == "1" && fast->find("moe_route_bf16")->status == sp::Status::set,
              "CUDA FAST admits moe_route_bf16=1");
        check(fast->find("decode_q6")->value == "off" && fast->find("decode_q6")->status == sp::Status::builtin,
              "CUDA FAST keeps decode_q6 off");

        const auto turbo = resolve_tier(dev, hp::Topology::one_node, sp::Name::turbo);
        check(turbo->find("prompt_rows")->value == "4096" && turbo->find("head_q8")->value == "1" &&
                  turbo->find("moe_route_bf16")->value == "1",
              "CUDA TURBO nests FAST levers");
        check(turbo->find("decode_q6")->value == hp::kTurboDecodeQ6Set &&
                  turbo->find("decode_q6")->status == sp::Status::set,
              "CUDA TURBO admits decode_q6");
        check(turbo->find("decode_iu4")->value == "off" && turbo->find("decode_iu4")->status == sp::Status::pending,
              "CUDA TURBO keeps decode_iu4 pending");

        const auto turbo_tp = resolve_tier(dev, hp::Topology::one_node, sp::Name::turbo, 8192U, true);
        check(turbo_tp->find("decode_q6")->value == "off" && turbo_tp->find("decode_q6")->status == sp::Status::pending,
              "CUDA TURBO declines decode_q6 on tensor-parallel ranks");
    }

    // Existing gfx1151 and unknown behaviors remain 100% intact.
    const auto halo_fast = resolve_tier(hp::Device::gfx1151, hp::Topology::one_node, sp::Name::fast);
    check(halo_fast->engine.tag == "hy4-hip", "gfx1151 resolved engine tag preserved");
    check(halo_fast->find("prompt_rows")->value == "4096" && halo_fast->find("head_q8")->value == "1" &&
              halo_fast->find("pf_mha")->value == "1" &&
              halo_fast->find("moe_route_bf16")->status == sp::Status::pending,
          "gfx1151 FAST behavior preserved");

    const auto halo_turbo = resolve_tier(hp::Device::gfx1151, hp::Topology::one_node, sp::Name::turbo);
    check(halo_turbo->find("decode_q6")->value == hp::kTurboDecodeQ6Set &&
              halo_turbo->find("decode_q6")->status == sp::Status::set,
          "gfx1151 TURBO decode_q6 preserved");

    const auto unk_fast = resolve_tier(hp::Device::unknown, hp::Topology::one_node, sp::Name::fast);
    check(unk_fast->find("prompt_rows")->status == sp::Status::pending &&
              unk_fast->find("head_q8")->status == sp::Status::pending &&
              unk_fast->find("moe_route_bf16")->status == sp::Status::pending,
          "unknown device keeps FAST levers pending");
}

}  // namespace

int main() {
    test_resident_byte_derivation();
    test_curve_monotonicity_strix_halo_and_rtx_pro_6000();
    test_unmeasured_and_adversarial_profiles_safe();
    test_fit_and_cost_table_cache_integration();
    test_hy4_profile_cuda_classification();
    if (failures != 0) {
        std::fprintf(stderr, "auto_verify_pricing_tests: %d failures\n", failures);
        return 1;
    }
    std::puts("auto_verify_pricing_tests: PASS");
    return 0;
}
