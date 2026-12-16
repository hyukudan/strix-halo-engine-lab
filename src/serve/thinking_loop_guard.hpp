#pragma once
#include "strix/token_sampling.hpp"
#include <array>
#include <atomic>

namespace strix::serve {
struct LoopMetrics {
    std::atomic<std::uint64_t> thinking{0}, answer{0}, interventions{0};
    std::atomic<float> uniq4{1};
};

class ThinkingLoopGuard final : public SamplingHistory {
public:
    static unsigned budget(unsigned limit, unsigned effort, unsigned requested = 0) noexcept;
    ThinkingLoopGuard(unsigned close, unsigned limit, std::shared_ptr<LoopMetrics> metrics,
                      std::vector<unsigned> boundaries = {}, std::vector<unsigned> breakers = {},
                      std::vector<unsigned> stops = {})
        : close_(close), limit_(limit), metrics_(std::move(metrics)),
          boundaries_(std::move(boundaries)), breakers_(std::move(breakers)), stops_(std::move(stops)) {}
    std::shared_ptr<SamplingHistory> fresh(unsigned limit) const override {
        return std::make_shared<ThinkingLoopGuard>(close_, budget(limit, 75, limit_), metrics_,
                                                   boundaries_, breakers_, stops_);
    }
    void commit(std::uint32_t token) noexcept override;
    LogitPatch patch() const noexcept override;
    std::unique_ptr<SamplingHistory> preview() const override;
    float uniq4() const noexcept;
    const char* closure_reason() const noexcept { return reason_ ? reason_ : "off"; }
private:
    const char* force_reason() const noexcept;
    const char* reason_ = nullptr;
    bool repeating_ = false;
    using Gram = std::array<unsigned, 4>;
    unsigned close_, limit_, count_ = 0, distinct_ = 0, collapsed_ = 0, cycle_ = 0;
    bool closed_ = false, boundary_ = false;
    std::shared_ptr<LoopMetrics> metrics_;
    std::vector<unsigned> boundaries_, breakers_, stops_;
    std::array<unsigned, 128> ring_{}, matches_{};
    std::array<Gram, 125> grams_{};
    DryPenalty dry_;
};

template<class Tokenizer>
std::shared_ptr<ThinkingLoopGuard> make_thinking_guard(const std::shared_ptr<const Tokenizer>& tokenizer,
        unsigned close, unsigned budget, std::shared_ptr<LoopMetrics> metrics, std::vector<unsigned> stops) {
    std::vector<unsigned> boundaries, breakers;
    for (const auto* piece : {"\n", ".", "\n\n", ";", "{", "}"}) {
        const auto ids = tokenizer->encode(piece, false);
        if (ids.size() != 1) continue;
        breakers.push_back(ids.front());
        if (*piece == '\n' || *piece == '.') boundaries.push_back(ids.front());
    }
    return std::make_shared<ThinkingLoopGuard>(close, budget, std::move(metrics),
        std::move(boundaries), std::move(breakers), std::move(stops));
}
} // namespace strix::serve
