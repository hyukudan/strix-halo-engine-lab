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
    void commit(std::uint32_t token) noexcept override;
    LogitPatch patch() const noexcept override;
    std::unique_ptr<SamplingHistory> preview() const override;
    float uniq4() const noexcept;
private:
    using Gram = std::array<unsigned, 4>;
    unsigned close_, limit_, count_ = 0, distinct_ = 0, collapsed_ = 0, cycle_ = 0;
    bool closed_ = false, boundary_ = false;
    std::shared_ptr<LoopMetrics> metrics_;
    std::vector<unsigned> boundaries_, breakers_, stops_;
    std::array<unsigned, 128> ring_{}, matches_{};
    std::array<Gram, 125> grams_{};
    DryPenalty dry_;
};
} // namespace strix::serve
