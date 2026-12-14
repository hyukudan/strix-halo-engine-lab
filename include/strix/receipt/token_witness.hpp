#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>

namespace strix::receipt {

// A common prefix is diagnostic only. A smoke run has no equality verdict.
struct TokenComparison {
    std::size_t common, actual, expected;

    [[nodiscard]] bool equal() const { return expected != 0U && common == expected && actual == expected; }
    [[nodiscard]] const char* verdict() const {
        return !expected ? "NO-REFERENCE" : equal() ? "EQUAL" : "DIFFER";
    }
};

inline TokenComparison compare_tokens(std::span<const std::uint32_t> actual, std::span<const std::uint32_t> expected) {
    const auto mismatch = std::ranges::mismatch(actual, expected);
    return {static_cast<std::size_t>(mismatch.in1 - actual.begin()), actual.size(), expected.size()};
}

// Independent per-rank witness of raw target decisions. Include the prompt
// pick, verify inputs and picks (including the rejected suffix), and each
// retained length. Sampling decisions made only by the leader are separate.
class TargetWitness {
public:
    void prefill(std::span<const std::uint32_t> prompt, std::uint32_t pick) {
        if (started_ || prompt.empty()) throw std::logic_error("invalid prompt witness");
        add(prompt.size());
        for (const auto token : prompt) add(token);
        add(pick);
        started_ = true;
    }
    void verify(std::span<const std::uint32_t> inputs, std::span<const std::uint32_t> picks) {
        if (!started_ || staged_ || inputs.empty() || inputs.size() != picks.size())
            throw std::logic_error("incomplete target witness");
        staged_ = inputs.size();
        add(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            add(inputs[i]);
            add(picks[i]);
        }
    }
    void commit(std::uint32_t keep) {
        if (!staged_ || keep > staged_) throw std::logic_error("invalid target witness commit");
        add(keep);
        staged_ = 0U;
    }
    [[nodiscard]] std::uint64_t digest(std::uint64_t generated, std::string_view finish) const {
        if (!started_ || staged_ || finish.empty()) throw std::logic_error("missing target witness");
        auto result = *this;
        result.add(0U);  // the empty window is reserved for the end of the trace
        result.add(generated);
        result.add(finish.size());
        for (const char c : finish) result.add(static_cast<unsigned char>(c));
        return result.hash_;
    }
private:
    void add(std::uint64_t value) { hash_ = (hash_ ^ value) * 1099511628211ULL; }
    std::uint64_t hash_ = 14695981039346656037ULL;
    std::size_t staged_ = 0;
    bool started_ = false;
};

}  // namespace strix::receipt
