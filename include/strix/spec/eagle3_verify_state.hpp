#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_EAGLE3_HD __host__ __device__
#else
#define STRIX_EAGLE3_HD
#endif

namespace strix::spec {

// Logical KV ownership only. Publish the new cursor to readers only after
// retaining the accepted prefix and writing target at target_slot. Never
// promote the candidate KV at that slot or any later speculative row.
class Eagle3VerifyState {
public:
    using Token = std::uint32_t;
    static constexpr std::size_t max_k = 5;

    struct Commit {
        bool ok{};
        std::size_t accept_len{};
        std::size_t target_slot{};
        Token target{};
    };

    STRIX_EAGLE3_HD constexpr Eagle3VerifyState(std::size_t cursor, std::size_t capacity,
                                               Token eos) noexcept
        : cursor_(cursor), capacity_(capacity), eos_(eos) {}

    STRIX_EAGLE3_HD constexpr bool valid() const noexcept { return cursor_ <= capacity_; }
    STRIX_EAGLE3_HD constexpr bool stopped() const noexcept { return ended_ || cursor_ >= capacity_; }
    STRIX_EAGLE3_HD constexpr bool ended() const noexcept { return ended_; }
    STRIX_EAGLE3_HD constexpr std::size_t committed_cursor() const noexcept { return cursor_; }
    STRIX_EAGLE3_HD constexpr std::size_t overlay_size() const noexcept { return count_; }
    STRIX_EAGLE3_HD constexpr bool active() const noexcept { return active_; }

    // Stage up to K candidates at [cursor, cursor + count). The extra
    // verify row is reserved even when only one context slot remains.
    [[nodiscard]] STRIX_EAGLE3_HD constexpr bool begin(const Token* drafts, std::size_t k) noexcept {
        if (active_ || stopped() || !drafts || k == 0 || k > max_k) return false;
        const auto room = capacity_ - cursor_ - 1;
        while (count_ < k && count_ < room) {
            const Token token = drafts[count_];
            overlay_[count_++] = token;
            if (token == eos_) break;
        }
        active_ = true;
        return true;
    }

    STRIX_EAGLE3_HD constexpr void discard() noexcept {
        for (auto& token : overlay_) token = 0;
        count_ = 0;
        active_ = false;
    }

    // target[i] is selected after i drafts. A matching EOS itself is
    // the final target token. A short buffer is valid if a stop or mismatch
    // was reached. Failure leaves the entire round intact for retry.
    [[nodiscard]] STRIX_EAGLE3_HD constexpr Commit verify(const Token* target,
                                                         std::size_t rows) noexcept {
        if (!active_ || !target || rows > max_k + 1) return {};
        for (std::size_t i = 0; i < rows; ++i) {
            const Token token = target[i];
            if (i < count_ && token == overlay_[i] && token != eos_) continue;
            const Commit result{true, i, cursor_ + i, token};
            cursor_ = result.target_slot + 1;
            ended_ = token == eos_;
            discard();
            return result;
        }
        return {};
    }

private:
    std::size_t cursor_;
    std::size_t capacity_;
    Token eos_;
    Token overlay_[max_k]{};
    std::size_t count_{};
    bool active_{};
    bool ended_{};
};

}  // namespace strix::spec

#undef STRIX_EAGLE3_HD
