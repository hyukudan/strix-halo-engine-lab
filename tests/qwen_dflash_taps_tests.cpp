// Which target rows of a Qwen request reach the block drafter's tap plane (apps/qwen_dflash_taps.hpp), host only:
//   - the serial step of each tap row for the three tap points, block-input included (the attention input mix of the
//     layer after a tapped one), on the serial rows, the verify-window rows and the tiled prompt block rows;
//   - the rows of a tiled prompt block that are stored (its last context rows, the sequence start first) for blocks of
//     64 to 16,384 rows, a known prompt length, the plane capacity;
//   - a row that does not have the tapped form stops the taps and is never thrown into the target's execution.
// With the windowed ledger the stored rows leave the plane serving the first anchor after the prompt.
#include "qwen_dflash_taps.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using strix::ExecutionBufferClass;
using strix::ExecutionBufferUse;
using strix::ExecutionDispatchContext;
using strix::SerialOp;
using strix::qwen_dflash::RowTaps;
using strix::qwen_dflash::TapSite;
using strix::spec::TargetTapPoint;
using strix::spec::dflash::PostMixTapLedger;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

constexpr std::array<std::uint32_t, 5U> kTaps{19U, 23U, 27U, 31U, 35U};
constexpr std::uint64_t kHidden = 2048U, kStreams = 4U;

[[nodiscard]] bool tapped(std::uint32_t layer) {
    for (const auto tap : kTaps)
        if (tap == layer) return true;
    return false;
}
[[nodiscard]] TapSite site(TargetTapPoint point) { return TapSite(point, tapped, kHidden, kStreams); }

// The writes of the two tap-carrying steps as the serial plan declares them.
struct Writes {
    std::array<ExecutionBufferUse, 1U> inject{};
    std::array<ExecutionBufferUse, 2U> mix{};
    Writes() {
        inject[0].buffer.buffer_class = ExecutionBufferClass::expanded_hidden;
        mix[0].buffer.buffer_class = ExecutionBufferClass::hidden;
        mix[1].buffer.buffer_class = ExecutionBufferClass::injection_weights;
    }
};
[[nodiscard]] ExecutionDispatchContext context(const Writes& writes, SerialOp op, std::uint32_t layer,
                                               std::uint64_t position) {
    ExecutionDispatchContext c;
    c.op = op;
    c.layer = layer;
    c.position = position;
    c.logical_rows = 1U;
    if (op == SerialOp::mlp_inject) c.writes = writes.inject;
    if (op == SerialOp::attn_hyper_mix) c.writes = writes.mix;
    return c;
}

struct Stored {
    std::uint32_t layer;
    std::uint64_t position;
};
struct Recorder {
    std::vector<Stored>* rows;
    const char* refuse = nullptr;
    [[nodiscard]] const char* operator()(std::uint32_t layer, const ExecutionDispatchContext& c) const {
        if (refuse) return refuse;
        rows->push_back({layer, c.position});
        return nullptr;
    }
};

void site_rules() {
    const Writes writes;
    {
        const auto s = site(TargetTapPoint::post_mix_stream0);
        check(!s.block_input(), "site: stream0 is not the block-input row");
        check(s.capture_layer(SerialOp::mlp_inject, std::optional<std::uint32_t>(23U)) == std::optional<std::uint32_t>(23U),
              "site: stream0 taps the MLP injection of a capture layer");
        check(!s.capture_layer(SerialOp::mlp_inject, std::optional<std::uint32_t>(24U)) &&
              !s.capture_layer(SerialOp::attn_hyper_mix, std::optional<std::uint32_t>(24U)) &&
              !s.capture_layer(SerialOp::mlp_inject, std::optional<std::uint32_t>()),
              "site: stream0 taps no other step");
        check(s.writes_tap_row(context(writes, SerialOp::mlp_inject, 23U, 5U)), "site: the injection writes the tap row");
        check(s.element_bytes(kHidden * kStreams * 2U) == 2U && s.element_bytes(kHidden * kStreams * 4U) == 4U &&
              s.element_bytes(kHidden * 2U) == 0U, "site: a post-mix row is [streams][hidden] of BF16 or FP32");
    }
    {
        const auto s = site(TargetTapPoint::post_mix_stream_mean);
        check(s.capture_layer(SerialOp::mlp_inject, std::optional<std::uint32_t>(35U)) == std::optional<std::uint32_t>(35U),
              "site: the stream mean taps the same step");
    }
    {
        // block-input: the row layer L + 1 feeds its first block is the first write of its attention input mix.
        const auto s = site(TargetTapPoint::block_input);
        check(s.block_input(), "site: block-input");
        check(s.capture_layer(SerialOp::attn_hyper_mix, std::optional<std::uint32_t>(24U)) == std::optional<std::uint32_t>(23U),
              "site: block-input taps the input mix of the layer after a capture layer");
        check(!s.capture_layer(SerialOp::attn_hyper_mix, std::optional<std::uint32_t>(23U)) &&
              !s.capture_layer(SerialOp::mlp_inject, std::optional<std::uint32_t>(23U)) &&
              !s.capture_layer(SerialOp::attn_hyper_mix, std::optional<std::uint32_t>(0U)),
              "site: block-input taps no other step, and layer 0 has no layer before it");
        check(s.writes_tap_row(context(writes, SerialOp::attn_hyper_mix, 24U, 5U)) &&
              !s.writes_tap_row(context(writes, SerialOp::mlp_inject, 24U, 5U)),
              "site: the input mix writes the collapsed row first");
        auto wide = context(writes, SerialOp::attn_hyper_mix, 24U, 5U);
        wide.logical_rows = 8U;
        check(!s.writes_tap_row(wide), "site: a multi-row context is not one tap row");
        check(s.element_bytes(kHidden * 2U) == 2U && s.element_bytes(kHidden * 4U) == 4U &&
              s.element_bytes(kHidden * kStreams * 2U) == 0U && s.element_bytes(kHidden * 2U + 1U) == 0U,
              "site: a block-input row is [hidden] of BF16 or FP32");
    }
    // The tap steps of a 40-layer serial plan: one per capture layer at either point, in ascending order.
    struct Step {
        SerialOp op;
        std::optional<std::uint32_t> layer;
    };
    std::vector<Step> plan;
    plan.push_back({SerialOp::token_embedding, std::nullopt});
    for (std::uint32_t layer = 0U; layer < 40U; ++layer) {
        plan.push_back({SerialOp::attn_hyper_mix, layer});
        plan.push_back({SerialOp::indexed_attention, layer});
        plan.push_back({SerialOp::mlp_inject, layer});
    }
    const auto inject = site(TargetTapPoint::post_mix_stream0).steps(plan);
    const auto input = site(TargetTapPoint::block_input).steps(plan);
    check(inject.size() == kTaps.size() && input.size() == kTaps.size(), "steps: one tap step per capture layer");
    bool placed = true;
    for (std::size_t i = 0U; i < kTaps.size(); ++i) {
        placed = placed && inject[i] == 1U + std::size_t{kTaps[i]} * 3U + 2U;  // the layer's own injection
        placed = placed && input[i] == 1U + std::size_t{kTaps[i] + 1U} * 3U;   // the next layer's input mix
        placed = placed && input[i] == inject[i] + 1U;                          // the step right after it
    }
    check(placed, "steps: block-input is read one step after the injection of the same capture layer");
    // A capture layer that is the target's last has no following layer: the binding refuses the mismatch by count.
    const TapSite last(TargetTapPoint::block_input, [](std::uint32_t layer) { return layer == 39U; }, kHidden, kStreams);
    check(last.steps(plan).empty(), "steps: a last-layer tap has no block-input step");
    bool refused = false;
    try {
        (void)TapSite(TargetTapPoint::block_input, {}, kHidden, kStreams);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "site: a site without a layer predicate is refused");
}

// A known-row owner's tapped step: rows [first, first + rows) of one capture layer.
[[nodiscard]] auto owner_rows(const Writes& writes, SerialOp op, std::uint32_t layer, std::uint64_t first,
                              std::uint32_t session_rows = UINT32_MAX) {
    return [&writes, op, layer, first, session_rows](std::uint32_t r) {
        if (r >= session_rows) throw std::invalid_argument("past the session's rows");
        return context(writes, op, layer, first + r);
    };
}

void row_rules(TargetTapPoint point) {
    const Writes writes;
    const auto s = site(point);
    const SerialOp op = s.block_input() ? SerialOp::attn_hyper_mix : SerialOp::mlp_inject;
    const auto step_layer = [&](std::uint32_t capture) { return s.block_input() ? capture + 1U : capture; };
    constexpr std::uint64_t capacity = 1U << 21U, keep = 2048U;
    {
        // A verify window: every row of the tapped step, in order; an untapped step stores nothing.
        std::vector<Stored> rows;
        RowTaps<Recorder> taps(s, Recorder{&rows}, capacity, keep);
        taps.window(owner_rows(writes, op, step_layer(27U), 100U), 8U);
        bool ok = rows.size() == 8U;
        for (std::size_t r = 0U; ok && r < rows.size(); ++r) ok = rows[r].layer == 27U && rows[r].position == 100U + r;
        check(ok && taps.rows() == 8U && taps.stopped().empty(), "window: every row of a tapped step is stored");
        taps.window(owner_rows(writes, SerialOp::indexed_attention, 27U, 100U), 8U);
        taps.window(owner_rows(writes, op, step_layer(28U), 100U), 8U);
        check(rows.size() == 8U, "window: an untapped step stores nothing");
        // A cohort member's rows end where its session's rows do.
        taps.window(owner_rows(writes, op, step_layer(31U), 200U, 5U), 8U);
        check(rows.size() == 13U && taps.stopped().empty(), "window: rows past the session are not read");
        // The serial row of the target producer.
        taps.tap(context(writes, op, step_layer(35U), 300U));
        check(rows.size() == 14U && rows.back().layer == 35U && rows.back().position == 300U, "serial: one row");
    }
    // Tiled prompt blocks: the rows a later anchor's context can reach, the sequence start first.
    for (const std::uint32_t block : {64U, 256U, 4096U, 16384U}) {
        std::vector<Stored> rows;
        RowTaps<Recorder> taps(s, Recorder{&rows}, capacity, keep);
        taps.block(owner_rows(writes, op, step_layer(19U), 0U), block);
        const std::uint64_t held = std::min<std::uint64_t>(block, keep);
        bool ok = rows.size() == held + (block > keep ? 1U : 0U) && rows.front().position == 0U;
        for (std::size_t r = 0U; ok && r < held; ++r) ok = rows[rows.size() - held + r].position == block - held + r;
        check(ok, "block: the first block stores the sequence start, then its last context rows");
        rows.clear();
        taps.block(owner_rows(writes, op, step_layer(19U), block), block);
        ok = rows.size() == held;
        for (std::size_t r = 0U; ok && r < held; ++r) ok = rows[r].position == 2U * std::uint64_t{block} - held + r;
        check(ok, "block: a later block stores its last context rows only");
        rows.clear();
        taps.block(owner_rows(writes, SerialOp::indexed_attention, 19U, 0U), block);
        check(rows.empty(), "block: an untapped step stores nothing");
    }
    {
        // A drafter that reads its whole context keeps every row.
        std::vector<Stored> rows;
        RowTaps<Recorder> taps(s, Recorder{&rows}, capacity, 0U);
        taps.set_floor(100000U);
        taps.block(owner_rows(writes, op, step_layer(19U), 4096U), 4096U);
        check(rows.size() == 4096U, "block: keep 0 stores every row, whatever the prompt length");
    }
    {
        // A prompt of known length: only its last context rows (and the sequence start) are stored.
        std::vector<Stored> rows;
        RowTaps<Recorder> taps(s, Recorder{&rows}, capacity, keep);
        taps.set_floor(10000U);  // rows below 7952 are never read
        taps.block(owner_rows(writes, op, step_layer(19U), 0U), 4096U);
        check(rows.size() == 1U && rows[0].position == 0U, "floor: an early block stores the sequence start only");
        taps.block(owner_rows(writes, op, step_layer(19U), 4096U), 4096U);
        check(rows.size() == 1U + (8192U - 7952U) && rows[1].position == 7952U && rows.back().position == 8191U,
              "floor: the block that reaches the prompt's last context rows stores those");
    }
    {
        // Positions past the plane are never committed: not stored, and not a failure.
        std::vector<Stored> rows;
        RowTaps<Recorder> taps(s, Recorder{&rows}, 104U, keep);
        taps.window(owner_rows(writes, op, step_layer(19U), 100U), 8U);
        check(rows.size() == 4U && taps.stopped().empty(), "capacity: rows past the plane are skipped");
    }
    {
        // A row without the tapped form stops the taps; nothing is thrown into the target's execution.
        std::vector<Stored> rows;
        RowTaps<Recorder> taps(s, Recorder{&rows}, capacity, keep);
        auto bad = context(writes, op, step_layer(19U), 7U);
        bad.writes = {};
        taps.tap(bad);
        check(!taps.stopped().empty() && rows.empty(), "form: a row without the tapped write stops the taps");
        taps.window(owner_rows(writes, op, step_layer(19U), 100U), 8U);
        taps.block(owner_rows(writes, op, step_layer(19U), 0U), 64U);
        check(rows.empty() && taps.rows() == 0U, "form: stopped taps store nothing more");
        std::vector<Stored> none;
        RowTaps<Recorder> refusing(s, Recorder{&none, "a tap row is neither BF16 nor FP32"}, capacity, keep);
        refusing.window(owner_rows(writes, op, step_layer(19U), 100U), 8U);
        check(refusing.stopped() == "a tap row is neither BF16 nor FP32" && none.empty(), "form: the store's refusal stops the taps");
        RowTaps<Recorder> unreadable(s, Recorder{&none}, capacity, keep);
        unreadable.window([](std::uint32_t) -> ExecutionDispatchContext { throw std::runtime_error("arena"); }, 8U);
        check(!unreadable.stopped().empty(), "form: an unreadable row context stops the taps");
    }
}

// The stored rows of a tiled prompt, through the windowed ledger: the plane serves the first anchor after the prompt
// for every block size, with all five capture layers stored layer-major as the prefill runs them.
void plane_serves_after_prompt(TargetTapPoint point) {
    const Writes writes;
    const auto s = site(point);
    const SerialOp op = s.block_input() ? SerialOp::attn_hyper_mix : SerialOp::mlp_inject;
    constexpr std::uint64_t keep = 2048U;
    for (const std::uint32_t block : {64U, 256U, 4096U, 16384U})
        for (const std::uint64_t prompt : {64ULL, 300ULL, 4096ULL, 20000ULL, 131072ULL})
            for (const unsigned policy : {0U, 1U, 2U, 3U}) {
                const bool known = (policy & 1U) != 0U;
                const bool ring = (policy & 2U) != 0U;
                PostMixTapLedger ledger(static_cast<unsigned>(kTaps.size()), 1U << 21U, ring ? 4096U : 0U);
                std::vector<Stored> rows;
                RowTaps<Recorder> taps(s, Recorder{&rows}, 1U << 21U, keep);
                if (known && ring) taps.begin_prompt(prompt);
                else if (known) taps.set_floor(prompt);
                const auto drain = [&] {
                    for (const auto& row : rows)
                        for (unsigned t = 0U; t < kTaps.size(); ++t)
                            if (kTaps[t] == row.layer) (void)ledger.capture(t, row.position);
                    rows.clear();
                };
                std::uint64_t at = 0U;
                for (; at + block <= prompt; at += block) {
                    for (const auto capture : kTaps)
                        taps.block(owner_rows(writes, op, s.block_input() ? capture + 1U : capture, at), block);
                    drain();
                }
                for (; at < prompt; ++at) {  // the serial suffix
                    for (const auto capture : kTaps) taps.tap(context(writes, op, s.block_input() ? capture + 1U : capture, at));
                    drain();
                }
                const bool ok = ledger.commit_through(prompt, keep) && ledger.closed().empty() && ledger.serves(prompt, keep);
                if (known)
                    check(taps.rows() == kTaps.size() * (prompt > keep ? keep + 1U : prompt),
                          "known prompt: only the marker and readable suffix of each layer");
                if (!ok) std::fprintf(stderr, "  block %u prompt %llu known %d base %llu\n", block,
                                      static_cast<unsigned long long>(prompt), known ? 1 : 0,
                                      static_cast<unsigned long long>(ledger.base()));
                check(ok, "plane: served at the first anchor after a tiled prompt");
            }
}

}  // namespace

int main() {
    site_rules();
    for (const auto point : {TargetTapPoint::post_mix_stream0, TargetTapPoint::post_mix_stream_mean, TargetTapPoint::block_input}) {
        row_rules(point);
        plane_serves_after_prompt(point);
    }
    if (failures != 0) {
        std::fprintf(stderr, "qwen dflash taps tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS qwen dflash taps tests\n");
    return 0;
}
