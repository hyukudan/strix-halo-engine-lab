#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_KV_EPOCH_HD __host__ __device__
#else
#define STRIX_KV_EPOCH_HD
#endif

namespace strix::core {

// Keep one guard per cache lifetime. Serialize changes with page publication and
// reuse. Stamp at creation, then check the stamp alongside the prefix/token key.
// Bump before reload or eviction, even when the identity stays the same.
class KvEpochGuard {
  public:
    struct Identity {
        std::uint64_t model_hash;
        std::uint64_t kv_layout_hash;
        std::uint64_t quant_profile_hash;

        [[nodiscard]] STRIX_KV_EPOCH_HD constexpr bool valid() const noexcept {
            return model_hash != 0 && kv_layout_hash != 0 && quant_profile_hash != 0;
        }
    };

    struct Stamp {
        Identity identity;
        std::uint64_t epoch;
        std::uint64_t active_ctx_cap; // tokens
    };

    enum class Result : std::uint8_t {
        miss, hit, zero_hash, model_mismatch, layout_mismatch, quant_mismatch,
        ctx_cap_shrunk, epoch_mismatch, epoch_exhausted, invalid_length
    };

    // A restored epoch must belong to the same cache. Zero is permanently closed.
    STRIX_KV_EPOCH_HD constexpr KvEpochGuard(Identity identity, std::uint64_t active_ctx_cap,
                                            std::uint64_t epoch = 1) noexcept
        : current_{identity, epoch, active_ctx_cap} {}

    [[nodiscard]] STRIX_KV_EPOCH_HD constexpr Stamp stamp() const noexcept {
        return current_;
    }

    // Never recycle a counter value. After exhaustion discard all stamps and
    // pages before constructing a new guard.
    STRIX_KV_EPOCH_HD constexpr void bump_epoch() noexcept {
        if (current_.epoch != 0) ++current_.epoch;
    }

    // Growth alone preserves compatible pages. Shrink and identity changes
    // invalidate even across a subsequent return to the original configuration.
    STRIX_KV_EPOCH_HD constexpr void configure(Identity next, std::uint64_t active_ctx_cap) noexcept {
        const auto old = current_.identity;
        if (old.model_hash != next.model_hash || old.kv_layout_hash != next.kv_layout_hash ||
            old.quant_profile_hash != next.quant_profile_hash || active_ctx_cap < current_.active_ctx_cap) {
            bump_epoch();
        }
        current_.identity = next;
        current_.active_ctx_cap = active_ctx_cap;
    }

    // prefix_tokens is the full cached prefix length, not a page-local count.
    // Only hit authorizes reuse. Specific configuration failures precede epoch mismatch.
    [[nodiscard]] STRIX_KV_EPOCH_HD constexpr Result lookup(const Stamp* page,
                                                           std::uint64_t prefix_tokens) const noexcept {
        if (!page) return Result::miss;
        const auto live = current_.identity;
        const auto saved = page->identity;
        if (!live.valid() || !saved.valid()) return Result::zero_hash;
        if (current_.epoch == 0) return Result::epoch_exhausted;
        if (saved.model_hash != live.model_hash) return Result::model_mismatch;
        if (saved.kv_layout_hash != live.kv_layout_hash) return Result::layout_mismatch;
        if (saved.quant_profile_hash != live.quant_profile_hash) return Result::quant_mismatch;
        if (page->active_ctx_cap > current_.active_ctx_cap) return Result::ctx_cap_shrunk;
        if (page->epoch != current_.epoch) return Result::epoch_mismatch;
        if (prefix_tokens == 0 || prefix_tokens > page->active_ctx_cap) return Result::invalid_length;
        return Result::hit;
    }

  private:
    Stamp current_;
};

} // namespace strix::core

#undef STRIX_KV_EPOCH_HD
