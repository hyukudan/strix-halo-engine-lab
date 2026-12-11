#pragma once

// The SCL quality lever of the Q-gate runner (strix/serve/qgate_runner.hpp) over the shared SCL decode controller
// (strix/quality/scl_decode.hpp), for any family that binds SCL (SerialGenerationFamily::scl_bound + scl_defaults):
//   Ref        - never called (plain serial decode).
//   Cand       - SCL on: the margin rule picks the level (contrast / lookahead) and its token is emitted.
//   Null-Rand  - a level runs exactly at the runner's seeded selection (QualityStep::forced) and nowhere else.
//   Null-Pass0 - the margin's level runs with no effect (contrast alpha 0, one lookahead branch), never triggers.
// The lever reads the row the plain step returned and leaves the committed state as that step left it (lookahead
// windows are verified with scores and discarded). It never rewrites the row: a window row's logits and NLL stay the
// plain row's; SCL moves the emitted id (top1 / task answers), not the distribution.
// Home: shared (serve layer); an engine binds it with bind_scl_quality_lever and its model data only.

#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "strix/quality/scl_decode.hpp"
#include "strix/serve/qgate_runner.hpp"
#include "strix/serve/serial_generation_cli.hpp"

namespace strix::serve {

// Bind the same tap, drafter and scored windows for CLI generation and every Q-gate arm.
inline quality::scl::Decoder make_scl_decoder(SerialGenerationDecoder& decoder, const quality::scl::Params& params,
                                              std::uint32_t vocab, std::uint64_t capacity, std::uint32_t eos) {
    quality::scl::Hooks hooks;
    hooks.decode = [&decoder](std::uint32_t input, std::span<float> scores) { return decoder.decode(input, scores); };
    if (params.tap_layer != 0U)
        hooks.tap_scores = [&decoder, layer = params.tap_layer](std::span<float> scores) {
            return decoder.scl_tap_scores(layer, scores);
        };
    auto* target = decoder.verify_target();
    if (target && target->supports_scored_windows() &&
        decoder.max_verify_rows(CliSpeculation::verify) + 1U >= params.depth) {
        hooks.target = target;
        hooks.draft = [&decoder](std::uint32_t anchor, std::uint64_t position, std::uint32_t k,
                                 std::vector<std::uint32_t>& drafts) {
            if (auto* chain = decoder.chain_drafter(anchor, static_cast<std::uint32_t>(position)))
                chain->draft({}, k, drafts);
        };
    }
    return {params, vocab, capacity, eos, std::move(hooks)};
}

class SclQualityLever final : public QualityLever {
public:
    SclQualityLever(SerialGenerationDecoder& decoder, const quality::scl::Params& params, std::uint32_t vocab,
                    std::uint64_t capacity, std::uint32_t eos)
        : params_(params), controller_(make_scl_decoder(decoder, params, vocab, capacity, eos)) {}

    [[nodiscard]] std::string describe(QualityArm arm) const override {
        std::ostringstream s;
        s << "strix-scl/v1 arm " << quality_arm_name(arm);
        if (arm == QualityArm::ref) {
            s << " off";
            return s.str();
        }
        const auto& p = params_;
        s << " beta " << p.loopcd_beta << " tau " << p.tau << " tau_branch " << p.tau_branch << " alpha "
          << (arm == QualityArm::null_pass0 ? 0.0f : p.alpha) << " plausible " << p.plausible << " tap " << p.tap_layer
          << " branches " << (arm == QualityArm::null_pass0 ? 1U : p.branches) << " depth " << p.depth << " lookahead "
          << (controller_.lookahead_ready() ? "ready" : "declined");
        if (arm == QualityArm::null_rand) s << " trigger seeded";
        if (arm == QualityArm::null_pass0) s << " trigger none";
        return s.str();
    }

    QualityOutcome step(SerialGenerationDecoder&, const QualityStep& step, std::span<float> row,
                        std::uint32_t pick) override {
        using Mode = quality::scl::Decoder::Mode;
        auto mode = Mode::natural;
        if (step.arm == QualityArm::ref) mode = Mode::never;
        if (step.arm == QualityArm::null_pass0) mode = Mode::structural;
        if (step.arm == QualityArm::null_rand) mode = step.forced.value_or(false) ? Mode::forced : Mode::never;
        const auto choice = controller_.choose(row, pick, step.position, mode, step.positions);
        if (!choice.acted) return {};
        return {true, choice.token};
    }

    [[nodiscard]] const quality::scl::Stats& stats() const noexcept { return controller_.stats(); }

private:
    quality::scl::Params params_;
    quality::scl::Decoder controller_;
};

// Binds the SCL lever on a family that declares SCL (scl_bound, scl_defaults: the model data). The runner resolves the
// arms' parameters (SerialGenerationLoad::scl_params: --scl / STRIX_SCL over the model row, turned on).
inline void bind_scl_quality_lever(SerialGenerationFamily& family) {
    family.quality_lever = [vocab = family.output_vocabulary, eos = family.eos](SerialGenerationDecoder& decoder,
                                                                              const SerialGenerationLoad& load) {
        return std::make_unique<SclQualityLever>(decoder, load.scl_params, vocab, load.positions, eos);
    };
}

}  // namespace strix::serve
