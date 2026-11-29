// The grouped decode glue of the shared prepared GQA stage (attn_core::detail::PreparedGqaGroupedGlue): a one-row
// decode visit of a folding backend that admits the glue receives ONE decode_glue call carrying every buffer of the
// stages it replaces, and none of their launches; every other visit shape (rows > 1, group tapes, a device position,
// step lanes, the fold off, the backend declining) sees exactly the stage-by-stage sequence. The plan covers every
// (role, head) block once.
#include "attn_core/prepared_gqa.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
namespace ac = strix::attn_core;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Shape {
    static constexpr unsigned kMaxContext = 64, kHiddenWidth = 32, kQueryWidth = 32, kHeadWidth = 16, kKvWidth = 16,
                              kQueryHeads = 2, kKvHeads = 1, kConvTaps = 3, kRelativeWidth = 16;
    static constexpr float kQkClip = 1, kRelativeClip = 1, kFullConvDivisor = 1, kLocalConvDivisor = 1;
    static unsigned projection_width(ac::PreparedGqaProjection role) {
        return role == ac::PreparedGqaProjection::sink ? 2U : 16U;
    }
};

struct Probe {
    using Status = bool;
    static constexpr bool success = true, invalid = false;
    static constexpr bool kFoldRounds = true;
    bool fold_on = true;
    bool admit_glue = true;
    bool projected_bias = false;
    mutable unsigned stage_launches = 0;
    mutable std::vector<ac::PreparedGqaGlueArgs> glue;

    bool fold_rounds() const { return fold_on; }
    bool store_round(unsigned) const { return false; }
    bool relative_bias_in_attention(unsigned) const { return projected_bias; }
    bool decode_glue_admitted() const { return admit_glue; }
    float value_rms_epsilon() const { return 1.0e-6F; }
    bool decode_glue(const ac::PreparedGqaGlueArgs& args) const {
        glue.push_back(args);
        return true;
    }
    bool linear(const float*, unsigned, unsigned, std::span<const strix::core::Bf16RowProjection>) const { return true; }
    bool round(float*, std::size_t, unsigned* = nullptr) const { return ++stage_launches, true; }
    bool store_rows(const float*, std::size_t, float*, bool) const { return true; }
    template <bool RoundOutput = false, bool RoundInput = false>
    bool convolve(const strix::core::ShortConvolution&, unsigned, const float*, const float*, const float*, float*,
                  float*) const {
        return ++stage_launches, true;
    }
    template <class... T> bool clip(T&&...) const { return ++stage_launches, true; }
    template <class... T> bool rms_values(T&&...) const { return ++stage_launches, true; }
    template <class... T> bool relative_logits(T&&...) const { return ++stage_launches, true; }
    template <class... T> bool gate(T&&...) const { return true; }
};

struct Buffers {
    alignas(16) float a[24][64]{};
    alignas(16) std::uint16_t w[32 * 32]{};
    ac::PreparedGqaWeights weights{};
    ac::PreparedGqaInputs in{};
    ac::PreparedGqaWorkspace work{};
    ac::PreparedGqaRows out{};
    Buffers() {
        weights.matrix.fill(w);
        weights.query_gain = weights.relative_gain = w;
        weights.key_convolution = weights.value_convolution = a[0];
        in = {a[0], a[0], a[0]};
        work = {a[3], a[4], a[5], a[6], a[7], a[8], a[9]};
        out = {a[10], a[11], a[12], a[13], a[14], a[15]};
    }
};

enum class Variant { glue, rows, tape, position, fold_off, declined };

void run(bool full, Variant variant, bool projected_bias = false) {
    Buffers b;
    Probe probe;
    probe.fold_on = variant != Variant::fold_off;
    probe.admit_glue = variant != Variant::declined;
    probe.projected_bias = projected_bias;
    unsigned failure{};
    unsigned rows = variant == Variant::rows ? 2U : 1U;
    if (variant == Variant::tape) b.work.key_tape = b.a[19];
    const std::uint32_t position = 7U;
    const std::uint32_t* device_position = variant == Variant::position ? &position : nullptr;
    const ac::PreparedGqaGroup group{5U, rows, b.a[21], b.a[22], b.work.key_tape, nullptr};
    check(ac::enqueue_prepared_gqa<Shape>(probe, full, 5U, rows, b.in, b.weights, b.work, b.out, &failure,
              device_position, std::span<const ac::PreparedGqaGroup>(&group, 1U)), "enqueue failed");
    if (variant != Variant::glue) {
        check(probe.glue.empty(), "the glue is grouped only for a one-row folding visit that admits it");
        check(probe.stage_launches > 1U, "the stage-by-stage sequence runs");
        return;
    }
    check(probe.glue.size() == 1U, "one grouped call");
    const auto& g = probe.glue[0];
    check(g.full == full && g.position == 5U && g.relative_image == !projected_bias, "visit flags");
    check(g.query == b.out.query && g.key == b.out.key && g.value == b.out.value && g.sinks == b.out.sinks &&
          g.relative_logits == b.out.relative_logits, "outputs");
    check(g.raw_keys == b.work.raw_keys && g.raw_values == b.work.raw_values &&
          g.dynamic_keys == (full ? b.work.dynamic_keys : nullptr) &&
          g.dynamic_values == (full ? b.work.dynamic_values : nullptr) && g.relative_features == b.work.relative_features,
          "inputs");
    check(g.key_history == b.a[21] && g.value_history == b.a[22] && g.failure == &failure && g.query_gain == b.w &&
          g.relative_gain == b.w && g.relative_bias == b.w, "history, weights, failure word");
    check(probe.stage_launches == 0U, "the stages are not launched separately");
}

// The stage-by-stage launches of the folded one-row visit equal the plan's incumbent count.
void incumbent_count(bool projected_bias) {
    Buffers b;
    Probe probe;
    probe.admit_glue = false;
    probe.projected_bias = projected_bias;
    check(ac::enqueue_prepared_gqa<Shape>(probe, false, 0U, 1U, b.in, b.weights, b.work, b.out), "enqueue failed");
    using Plan = ac::PreparedGqaGluePlan<Shape>;
    check(probe.stage_launches == (projected_bias ? Plan::kIncumbentLaunchesWithoutImage : Plan::kIncumbentLaunches),
          "incumbent launch count of the plan");
    check(Plan::launches_saved(!projected_bias) == probe.stage_launches - Plan::kLaunches, "launches saved");
}

void plan_covers_every_block_once() {
    using Plan = ac::PreparedGqaGluePlan<Shape>;
    std::array<unsigned, 4> heads_seen{};
    std::vector<unsigned> seen[4];
    for (unsigned i = 0; i < Plan::kBlocks; ++i) {
        const auto block = Plan::block(i);
        seen[static_cast<unsigned>(block.role)].push_back(block.head);
    }
    const unsigned expected[4] = {Shape::kQueryHeads, Shape::kKvHeads, Shape::kKvHeads, Shape::kQueryHeads};
    for (unsigned r = 0; r < 4U; ++r) {
        check(seen[r].size() == expected[r], "blocks per role");
        for (unsigned h = 0; h < seen[r].size(); ++h) check(seen[r][h] == h, "every head once, in order");
        heads_seen[r] = static_cast<unsigned>(seen[r].size());
    }
    check(Plan::kBlocks == 2U * Shape::kQueryHeads + 2U * Shape::kKvHeads, "block count");
    check(Plan::kThreads >= Shape::kHeadWidth, "a block holds a head");
}
}  // namespace

int main() {
    try {
        plan_covers_every_block_once();
        for (const bool projected : {false, true}) incumbent_count(projected);
        for (const bool full : {false, true}) {
            run(full, Variant::glue);
            run(full, Variant::glue, true);
            for (const auto v : {Variant::rows, Variant::tape, Variant::position, Variant::fold_off, Variant::declined})
                run(full, v);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL prepared_gqa_glue: %s\n", e.what());
        return 1;
    }
    std::puts("prepared_gqa_glue: PASS");
    return 0;
}
