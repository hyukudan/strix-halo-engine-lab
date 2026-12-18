#pragma once
// Both dense HIP entry points agree the replicated prefill and compact decode
// contract before any target collectives. File identity is independent of local paths.
#include "strix/model_content_hash.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/qwen35/hip_loop_cli.hpp"
#include "strix/token_penalties.hpp"

#include <bit>
#include <span>
#include <vector>

namespace strix::qwen35 {

[[nodiscard]] inline ModelContentIdentity hip_loop_assets(const std::string& model, const HipLoopLoad& loaded,
                                                           const HipDenseSpecPlan& spec) {
    std::vector<ModelContentFile> files{{"model", model}, {"adapter", loaded.adapter}};
    if (!spec.mtp_source.empty()) files.push_back({"drafter", spec.mtp_source});
    return build_model_content_identity(files);
}

struct HipLoopPair {
    std::span<const double> rates;
    unsigned prompt_rows;
    bool wide_exact, channel, full_logits, drafts;
};

inline void bind_hip_loop_pair(pair::PairHello& hello, const serve::LoopCliSetup& setup,
                               const HipLoopArithmetic& arithmetic, const HipLoopPair& binding) {
    const auto& plan = setup.decision.plan;
    if (!setup.looped() || !plan.valid() || plan.kv != core::LoopKv::per_pass || plan.state != core::LoopState::per_pass ||
        plan.selective() || plan.passes != setup.decision.passes || binding.rates.size() != 2U || !binding.prompt_rows)
        throw std::invalid_argument("looped TP requires two rates and a fixed per-pass schedule");
    const auto pack = [](std::uint32_t a, std::uint32_t b) { return (std::uint64_t{a} << 32U) | b; };
    hello.profile = arithmetic.prefill.fingerprint();
    hello.slots = 1U;
    hello.max_rows = HipEngine::max_rows();
    hello.contract = {
        pack(plan.layers, plan.passes), pack(plan.first, plan.end), pack(setup.think.open, setup.think.close),
        std::bit_cast<std::uint64_t>(setup.omega), pack(setup.spec.adapter_trained_passes, setup.spec.adapter_lora_alpha),
        std::bit_cast<std::uint64_t>(binding.rates[0]), std::bit_cast<std::uint64_t>(binding.rates[1]),
        pack(binding.prompt_rows, static_cast<unsigned>(arithmetic.prefill.base_profile())),
        pack(binding.channel, binding.full_logits) | (std::uint64_t{binding.wide_exact} << 1U) |
            (std::uint64_t{binding.drafts} << 2U),
        pack(envcfg::flag("STRIX_TP_F16_GATHER", true),
             (hip_gdn_rollback() << 1U) | std::uint32_t{envcfg::flag("STRIX_DECODE_FUSE", true)}),
    };
}

// A CLI pair has two independent prompt sources. Reject differences before
// prefill, including a different stop set, last-window cut or sampling policy.
struct HipLoopRequest {
    std::span<const std::uint32_t> prompt, stops;
    const TokenSamplingPolicy& sampling;
    const TokenPenalties& penalties;
    const PrefillFlags& prefill;
    unsigned generate, repeats;
    bool force;
    double trip_us, gap_us;
    HipDenseCostMode costs;  // calibration itself executes discarded collective windows
};

inline void bind_hip_loop_request(pair::PairHello& hello, const HipLoopRequest& request) {
    Sha256Fast hash;
    const auto& policy = request.sampling;
    const auto& penalties = request.penalties;
    const auto& pf = request.prefill;
    const std::uint64_t settings[] = {
        request.prompt.size(), request.stops.size(), request.generate, request.repeats, request.force,
        static_cast<std::uint64_t>(request.costs),
        std::bit_cast<std::uint64_t>(request.trip_us), std::bit_cast<std::uint64_t>(request.gap_us),
        pf.rows, pf.width, pf.exact, pf.dump, pf.dump_window, pf.tf_rows,
        std::bit_cast<std::uint32_t>(policy.temperature), policy.top_k, std::bit_cast<std::uint32_t>(policy.top_p),
        std::bit_cast<std::uint32_t>(policy.min_p), policy.seed, static_cast<std::uint64_t>(policy.identity),
        std::bit_cast<std::uint64_t>(penalties.presence), std::bit_cast<std::uint64_t>(penalties.frequency),
        std::bit_cast<std::uint64_t>(penalties.repetition)};
    hash.update(std::as_bytes(std::span(settings)));
    hash.update(std::as_bytes(request.prompt));
    hash.update(std::as_bytes(request.stops));
    const auto digest = std::bit_cast<std::array<std::uint64_t, 4>>(hash.finalize().bytes);
    hello.route = digest[0];
    hello.placement_reference = digest[1];
}

}  // namespace strix::qwen35
