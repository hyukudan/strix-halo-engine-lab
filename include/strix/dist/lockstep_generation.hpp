#pragma once
#include "strix/serial_request.hpp"
#include <chrono>
#include <functional>
#include <ostream>

namespace strix::dist::lockstep {
// Preserve the native prompt (including its terminal selection), then
// submit one checked graph per consumed token using the serial scheduler.
class GreedyContinuation final : public SerialGreedyStepBackend {
public:
    using Advance = std::function<std::uint32_t(std::uint32_t, std::uint64_t)>;
    GreedyContinuation(SerialGreedyStepBackend& prompt, Advance advance)
        : prompt_(prompt), advance_(std::move(advance)) {}

    std::vector<float> execute(std::uint32_t token, std::uint64_t position) override {
        return prompt_.execute(token, position);
    }
    void execute_state(std::uint32_t token, std::uint64_t position) override {
        prompt_.execute_state(token, position);
    }
    std::uint32_t execute_greedy(std::uint32_t token, std::uint64_t position, std::uint64_t vocab) override {
        if (position < prefix_ || !advance_) return prompt_.execute_greedy(token, position, vocab);
        return advance_(token, position);
    }
    void capture_greedy_prefix(std::span<const std::uint32_t>, std::uint32_t, std::uint64_t) override {
        decode_ = Clock::now();
    }
    void run(const SerialGreedyRequest& request, unsigned repeats, const std::function<void()>& rewind,
             std::ostream& out) {
        prefix_ = request.prefix_tokens.size();
        for (unsigned pass = 0; pass < repeats; ++pass) {
            if (pass) rewind();
            const auto start = Clock::now();
            decode_ = start;
            const auto result = execute_serial_greedy_token_request(request, *this);
            const auto end = Clock::now();
            if (decode_ == start) throw std::logic_error("missing prompt completion");
            using Millis = std::chrono::duration<double, std::milli>;
            out << "{\"schema\":\"lockstep-generation-v1\",\"pass\":" << pass + 1U
                << ",\"prefill_ms\":" << Millis(decode_ - start).count()
                << ",\"decode_ms\":" << Millis(end - decode_).count()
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
    std::size_t prefix_ = 0;
    Clock::time_point decode_;
};
} // namespace strix::dist::lockstep
