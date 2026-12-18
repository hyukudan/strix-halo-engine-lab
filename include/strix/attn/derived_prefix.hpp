#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace strix::attn {

// One append-only derived buffer per authoritative KV owner. The buffer
// outlives its exclusive writer. A fork starts empty. Replacing the buffer or
// rewriting committed rows must invalidate it before the next reader.
class DerivedPrefix {
    std::uint64_t valid_ = 0, generation_ = 0;
public:
    [[nodiscard]] std::uint64_t valid() const noexcept { return valid_; }
    void invalidate() noexcept { valid_ = 0; ++generation_; }

    // Transaction-local progress. Dropping an update (including forward or
    // publication failure) leaves all speculative bytes invisible.
    class Update {
        DerivedPrefix* owner_ = nullptr;
        std::uint64_t generation_ = 0, frontier_ = 0, through_ = 0;
    public:
        // Convert [return value, end) before reading. In-order pieces and
        // aliases in this transaction may reuse earlier queued conversions.
        [[nodiscard]] std::uint64_t extend(DerivedPrefix& owner, std::uint64_t frontier, std::uint64_t end) {
            if (end < frontier) throw std::invalid_argument("invalid derived KV interval");
            if (!owner_) {
                if (owner.valid_ > frontier) owner.invalidate();
                owner_ = &owner;
                generation_ = owner.generation_;
                frontier_ = frontier;
                through_ = owner.valid_;
            }
            if (owner_ != &owner || generation_ != owner.generation_ || frontier_ != frontier)
                throw std::logic_error("stale derived KV update");
            const auto from = std::min(through_, end);
            through_ = std::max(through_, end);
            return from;
        }

        // Only after the authoritative write succeeds and its frontier moves.
        void publish(std::uint64_t committed) noexcept {
            if (owner_ && generation_ == owner_->generation_ && committed > frontier_) {
                owner_->valid_ = std::min(through_, committed);
                ++owner_->generation_;
            }
            owner_ = nullptr;
        }
    };
};
} // namespace strix::attn
