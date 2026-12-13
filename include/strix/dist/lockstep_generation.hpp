#pragma once
#include "strix/known_prompt_chunks.hpp"
#include <chrono>
#include <functional>
#include <ostream>
#include <utility>

namespace strix::dist::lockstep {
// Preserve the native prompt (including its terminal selection), then
// submit one checked graph per consumed token using the serial scheduler.
class GreedyContinuation final : public SerialGreedyStepBackend {
public:
    using Advance = std::function<std::uint32_t(std::uint32_t, std::uint64_t)>;
    using Ready = std::function<void(std::uint32_t)>;
    struct PromptResult {
        std::uint32_t pending;
        std::uint64_t position, windows, serial_rows;
    };
    using Prefill = std::function<PromptResult()>;
    GreedyContinuation(SerialGreedyStepBackend& prompt, Advance advance, Ready ready = {})
        : prompt_(prompt), advance_(std::move(advance)), ready_(std::move(ready)) {}

    // The full tiled owner also handles partial blocks and the tail ladder.
    // Copy only the checked selection, never retain a span into the cursor.
    static PromptResult completed_prompt(const KnownPromptChunkCursor& chunks) {
        const auto& p = chunks.progress();
        const auto f = chunks.frontier();
        if (!p.prefill_complete || p.generation_complete || p.cancelled || p.failed || !f.valid ||
            f.selection_emitted || !f.unconsumed_selection || f.state_position != p.consumed_prompt_tokens)
            throw std::logic_error("lockstep requires a complete fresh prompt with an unconsumed selection");
        return {*f.unconsumed_selection, f.state_position, p.windows_executed, p.serial_tail_steps};
    }

    std::vector<float> execute(std::uint32_t token, std::uint64_t position) override {
        return prompt_.execute(token, position);
    }
    void execute_state(std::uint32_t token, std::uint64_t position) override {
        prompt_.execute_state(token, position);
    }
    std::uint32_t prefill_chunk_rows() const noexcept override { return prompt_.prefill_chunk_rows(); }
    std::optional<std::uint32_t> execute_prefill_chunk(std::span<const std::uint32_t> tokens,
        std::uint64_t position, std::uint64_t vocab, bool terminal) override {
        return prompt_.execute_prefill_chunk(tokens, position, vocab, terminal);
    }
    std::uint32_t execute_greedy(std::uint32_t token, std::uint64_t position, std::uint64_t vocab) override {
        if (position < prefix_ || !advance_) return prompt_.execute_greedy(token, position, vocab);
        return advance_(token, position);
    }
    void capture_greedy_prefix(std::span<const std::uint32_t>, std::uint32_t pending, std::uint64_t) override {
        if (ready_) ready_(pending);
        decode_ = Clock::now();
    }
    void run(const SerialGreedyRequest& request, unsigned repeats, const std::function<void()>& rewind,
             std::ostream& out, const Prefill& prefill = {}) {
        if (prefill && (!advance_ || request.emission_hook))
            throw std::invalid_argument("tiled lockstep requires a greedy graph continuation");
        prefix_ = request.prefix_tokens.size();
        for (unsigned pass = 0; pass < repeats; ++pass) {
            if (pass) rewind();
            const auto start = Clock::now();
            decode_.reset();
            SerialGreedyRequestResult result;
            std::optional<PromptResult> tiled;
            if (prefill) {
                tiled = prefill();
                if (tiled->position != prefix_ || tiled->pending >= request.vocab_size)
                    throw std::logic_error("lockstep prompt frontier differs from the request");
                capture_greedy_prefix(request.prefix_tokens, tiled->pending, request.vocab_size);
                result = execute_serial_token_continuation({tiled->pending, tiled->position, request.vocab_size,
                    request.context_capacity, request.max_new_tokens, request.eos_token_id}, advance_);
            } else {
                result = execute_serial_greedy_token_request(request, *this);
            }
            const auto end = Clock::now();
            if (!decode_) throw std::logic_error("missing prompt completion");
            using Millis = std::chrono::duration<double, std::milli>;
            out << "{\"schema\":\"lockstep-generation-v1\",\"pass\":" << pass + 1U;
            if (tiled) out << ",\"prefill_windows\":" << tiled->windows << ",\"serial_tail_rows\":" << tiled->serial_rows;
            out << ",\"prefill_ms\":" << Millis(*decode_ - start).count()
                << ",\"decode_ms\":" << Millis(end - *decode_).count()
                << ",\"final_position\":" << result.final_position << ",\"generated_tokens\":[";
            for (std::size_t i = 0; i < result.generated_tokens.size(); ++i)
                out << (i ? "," : "") << result.generated_tokens[i];
            out << "]}\n";
        }
    }
private:
    using Clock = std::chrono::steady_clock;
    SerialGreedyStepBackend& prompt_;
    Advance advance_;
    Ready ready_;
    std::size_t prefix_ = 0;
    std::optional<Clock::time_point> decode_;
};
} // namespace strix::dist::lockstep
