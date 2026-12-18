#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::spec {

// One stream per arbiter. Commit includes the pending greedy anchor exactly once.
// begin() decides whether to launch. finish() takes only the admitted neural
// prefix (empty on a confidence veto). Returned storage lasts until next begin.
class HybridArbiter {
public:
    using Token = std::uint32_t;
    using Tokens = std::span<const Token>;
    static constexpr unsigned capacity = 1U << 17;
    static constexpr unsigned buckets = 1U << 18;

    void commit(Tokens tokens);
    void copy_history(std::vector<Token>& out) const;
    [[nodiscard]] bool begin(unsigned limit);
    [[nodiscard]] Tokens finish(Tokens neural);
    // Compare complete proposals after neural admission. Seconds include all
    // shared overheads. Entry k prices the anchor plus k drafts.
    struct Prices {
        std::array<double, 8> seconds{};
        double neural_tokens = 1.;
        double neural_draft_seconds = 0.;
        bool prefer_full_copy = false;
    };
    void prepare(unsigned limit);
    [[nodiscard]] bool skip_neural_draft() const noexcept;
    [[nodiscard]] Tokens select(Tokens neural, const Prices& prices);
    void observe(unsigned accepted, Tokens verified = {});
    unsigned neural_count() const { return neural_; }

private:
    using Position = std::uint64_t;
    struct Entry {
        Token token{};
        std::array<Position, 3> prev{};
    };
    struct Match {
        Position at{};
        unsigned length{};
        bool ambiguous{};
    };
    std::vector<Entry> ring_ = std::vector<Entry>(capacity);
    std::array<std::vector<Position>, 3> heads_{
        std::vector<Position>(buckets), std::vector<Position>(buckets), std::vector<Position>(buckets)};
    Position end_{};
    std::array<Token, 7> output_{};
    unsigned size_{}, limit_{}, neural_{}, rejects_{}, cooldown_{};
    struct Evidence { double seen{}, hits{}; };
    std::array<std::array<Evidence, 7>, 5> evidence_{};
    std::array<Token, 7> candidate_{};
    unsigned bucket_{}, available_{}, pause_{};
    double probability(unsigned j) const noexcept;
    bool priced_{}, ambiguous_{};
    double survival_ = 1.;
    bool launch_{};
    Token token(Position p) const { return ring_[p % capacity].token; }
    Match find(unsigned width) const;
    void append(Match match, unsigned count);
    void rescue();
};

} // namespace strix::spec
