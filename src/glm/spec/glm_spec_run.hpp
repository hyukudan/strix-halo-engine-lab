#pragma once
// Engine-bound shared runner; the adaptive arithmetic remains HIP-free in glm_spec_host.
#include "glm/spec/glm_spec_host.hpp"
#include "strix/glm/engine.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/drafting.hpp"
#include <array>
#include <chrono>
#include <functional>
#include <span>
#include <memory>
#include <string>
#include <vector>

namespace strix::glm::spec {
enum class BootstrapPolicy { Reference, Chunked };
struct Seed {
    std::uint32_t y0 = 0, draft = 0;
    float confidence = 0;
    const float* hp = nullptr;
    bool flagged = false;
    std::uint64_t p = 0;
};
struct DecodePolicy {
    unsigned kmax = 3;
    bool adaptive = true;
    unsigned fixed_k = 3;
    std::uint64_t capacity = 0;
    // spec_arbiter (resolver row STRIX_SPEC_ARBITER, glm_rank_defaults.hpp): the shared context proposer and arm selector choose per cycle between prompt lookup (up to
    // 7 drafts), the MTP chain (this runner's own adaptive window) and a plain row. Decisions use replicated data only
    // (the merged cost table, emitted tokens), so both ranks decide the same. context: the prompt (null: none).
    bool spec_arbiter = false;
    const std::vector<std::uint32_t>* context = nullptr;
    // Sampled decoding (serve, kRunSample): after each verify both ranks call this with the window's drafts, the rows
    // plain decoding processes (min(K + 1, first flagged row, tokens left), > 0) and the position row 0 decides (p + 1).
    // It overwrites ids[0 .. n) with the decided tokens, the same on both ranks; n <= rows (it stops after the first
    // rejected draft or the first stop id of the request), and returns how many leading drafts the acceptance rule
    // accepted and, when ids[n - 1] is a stop id, that id. The cycle commits exactly those drafts and row `accepted`'s
    // token (accept_decided), never by token equality: a rejected row can keep a token equal to its draft; at a stop
    // id it commits and catches up nothing after that row and the decoder ends. Empty: greedy (merged argmax,
    // accept_greedy).
    struct Picked {
        unsigned accepted = 0;
        std::uint32_t stop = kNoFlag;  // ids[n - 1] when it is a stop id of the request
    };
    std::function<Picked(std::span<const std::uint32_t> drafts, unsigned rows, std::uint64_t first_position,
                         std::span<std::uint32_t> ids)> pick_targets{};
    // Sampled drafts (serve, kRunSampleDrafts): both ranks call this after each drafter call whose row `row` becomes
    // draft `index` of the window (an extension step, or the seed after a catch-up), for the token at `position`; it
    // returns the draft drawn from that row (the same on both ranks). Empty: the merged argmax draft.
    std::function<std::uint32_t(unsigned row, std::uint64_t position, unsigned index)> pick_draft{};
};
struct CycleRecord {
    std::uint64_t p = 0;
    unsigned k = 0, replay = 0, accepted = 0, emitted = 0, rows = 0;
    double extend = 0, verify = 0, commit = 0, catchup = 0, other = 0;
    std::uint32_t table_version = 0, checksum = 0;
};
struct TimingSample { unsigned kind = 0, r = 0, replay = 0; double elapsed = 0; };
struct ControlState {
    unsigned rank = 0;
    std::uint32_t cycle = 0, step = 0;
    CostTable publisher = seeded_cost_table(), merged;
    bool table_valid = false;
    Calibration calibration;
    std::function<void(const CycleRecord&)> on_cycle;
    std::function<void(const TimingSample&)> on_sample;
    engine::Exchange::MergeCtl next(unsigned kind);
    void consume(const engine::Exchange::MergeCtl&);
    void observe(unsigned index, double ms);
};
struct DepthRecord { unsigned offered = 0, reached = 0, accepted = 0; };
struct RunResult {
    std::vector<std::uint32_t> tokens;
    std::array<DepthRecord, 8> depths{};
    std::array<unsigned, 8> histogram{};
    unsigned cycles = 0, offered = 0, accepted = 0;
    double loop_ms = 0, tail_ms = 0;
    std::string spec_stats;  // strix-spec-stats JSON when the arbiter ran (else empty)
};
// pos0 > 0: positions [0, pos0) are already in the slot (an imported state, Engine::restore_state); only prompt[pos0..]
// runs, with the same calls the full prompt makes for those rows.
Seed bootstrap(engine::Engine&, std::uint32_t slot, std::span<const std::uint32_t> prompt,
               BootstrapPolicy, ControlState&, std::uint64_t pos0 = 0);
// Budget includes seed.y0. Always flushes deferred committed rows before returning.
RunResult decode_greedy(engine::Engine&, std::uint32_t slot, Seed, const DecodePolicy&, unsigned budget, ControlState&);
// decode_greedy one verify cycle at a time (the server interleaves control rounds between cycles; decode_greedy is
// this loop run to the end). Between cycles no other engine call may run (the drafter input hp points into the
// engine's MTP hidden rows); finish() flushes the slot's deferred rows and must end every decoder that ran a cycle.
class GreedyDecoder {
public:
    GreedyDecoder(engine::Engine&, std::uint32_t slot, Seed, const DecodePolicy&, unsigned budget, ControlState&);
    // One cycle; false once the budget is reached or the acceptance stopped (then nothing more to run).
    bool cycle();
    void finish();
    [[nodiscard]] bool done() const noexcept { return done_; }
    // The last cycle ended before a flagged row (accept_greedy_held): the caller returns what it has so the request can
    // end at a stop id among it; a request still alive runs the next cycle, which fails on that row as plain greedy.
    [[nodiscard]] bool held() const noexcept { return held_; }
    [[nodiscard]] const RunResult& result() const noexcept { return out_; }
    [[nodiscard]] const CycleRecord& last() const noexcept { return last_; }
    // Next trunk position (the row of the last emitted token).
    [[nodiscard]] std::uint64_t position() const noexcept { return p_; }
private:
    engine::Engine& e_;
    std::uint32_t slot_;
    DecodePolicy policy_;
    unsigned budget_;
    ControlState& control_;
    RunResult out_;
    CycleRecord last_;
    std::vector<std::uint32_t> drafts_;
    std::vector<float> confidences_;
    bool disabled_ = false, done_ = false, finished_ = false, held_ = false;
    const float* hp_ = nullptr;
    std::uint64_t p_ = 0;
    unsigned pending_ = 0;
    std::chrono::steady_clock::time_point start_;
    std::unique_ptr<strix::spec::ContextProposer> proposer_;  // STRIX_SPEC_ARBITER=1 only
    std::unique_ptr<strix::spec::ArmSelector> selector_;
    bool lookup_available_ = false;
    bool plain_available_ = false;
    strix::spec::SpecStats stats_;
};
}  // namespace strix::glm::spec
