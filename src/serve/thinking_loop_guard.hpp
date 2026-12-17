#pragma once
#include "strix/token_sampling.hpp"
#include "strix/serve/reasoning_effort.hpp"
#include <array>
#include <bitset>
#include <atomic>
#include <string>
#include <string_view>

namespace strix::serve {
struct LoopMetrics {
    std::atomic<std::uint64_t> thinking{0}, answer{0}, interventions{0};
    std::atomic<float> uniq4{1};
};

class ThinkingLoopGuard final : public SamplingHistory {
public:
    using TokenBytes = std::function<std::string(unsigned)>;
    static unsigned budget(unsigned limit, unsigned effort, unsigned requested = 0) noexcept;
    ThinkingLoopGuard(unsigned close, unsigned limit, std::shared_ptr<LoopMetrics> metrics,
                      std::vector<unsigned> boundaries = {}, std::vector<unsigned> breakers = {},
                      std::vector<unsigned> stops = {}, TokenBytes bytes = {}, unsigned threshold = 3,
                      ThinkGuardPolicy policy = {})
        : close_(close), limit_(limit), metrics_(std::move(metrics)),
          boundaries_(std::move(boundaries)), breakers_(std::move(breakers)), stops_(std::move(stops)),
          bytes_(std::move(bytes)), threshold_(threshold), policy_(policy) {}
    std::shared_ptr<SamplingHistory> fresh(unsigned limit) const override {
        return std::make_shared<ThinkingLoopGuard>(close_, limit_ ? budget(limit, 75, limit_) : 0, metrics_,
                                                   boundaries_, breakers_, stops_, bytes_, threshold_, policy_);
    }
    void commit(std::uint32_t token) noexcept override;
    LogitPatch patch() const noexcept override;
    std::unique_ptr<SamplingHistory> preview() const override;
    bool live() const noexcept { return !closed_ || tail_; }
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
    // A copyable streaming lexer. A marker or identifier can span several BPE pieces.
    TokenBytes bytes_;
    unsigned threshold_;
    ThinkGuardPolicy policy_;
    unsigned tail_ = 0;
    std::bitset<128> echoes_;
    void feed_dry(unsigned token) noexcept;
    struct Rechecks {
        std::array<char, 24> prefix{};
        std::array<char, 64> word{};
        std::array<std::uint64_t, 256> atoms{};
        unsigned prefix_size = 0, word_size = 0, next_atom = 0, ticks = 0, streak = 0;
        bool line_start = true, fenced = false, episode = false, sentence = false;
        void push(std::string_view bytes, bool fence_only) noexcept;
        void finish_word() noexcept;
        void progress() noexcept { episode = false; streak = 0; }
    } checks_;
    unsigned plateau() const noexcept;
};

template<class Tokenizer>
std::shared_ptr<ThinkingLoopGuard> make_thinking_guard(const std::shared_ptr<const Tokenizer>& tokenizer,
        unsigned close, unsigned budget, std::shared_ptr<LoopMetrics> metrics, std::vector<unsigned> stops, unsigned threshold = 3,
        ThinkGuardPolicy policy = {}) {
    std::vector<unsigned> boundaries, breakers;
    for (const auto* piece : {"\n", ".", "\n\n", ";", "{", "}"}) {
        const auto ids = tokenizer->encode(piece, false);
        if (ids.size() != 1) continue;
        breakers.push_back(ids.front());
        if (*piece == '\n' || *piece == '.') boundaries.push_back(ids.front());
    }
    return std::make_shared<ThinkingLoopGuard>(close, budget, std::move(metrics),
        std::move(boundaries), std::move(breakers), std::move(stops),
        [tokenizer](unsigned id) { return tokenizer->token_bytes(id); }, threshold, policy);
}
} // namespace strix::serve
