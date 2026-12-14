#pragma once

#include "strix/attn/cache_rows.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::spec::dflash {

// A projection fence also covers the preceding publication in the same
// stream. Keep that publication separate from the newly staged reservation.
// Only a successful fence may advance the host frontier and its tag mirror.
template<unsigned Window, unsigned Block>
class ResidentRing {
    static_assert(Block > 0U && Block <= Window);
    struct Range {
        std::uint64_t first = 0;
        unsigned count = 0;
        [[nodiscard]] std::uint64_t end() const { return first + count; }
    };

public:
    ResidentRing() { reset(); }
    void reset() {
        if (poisoned_ || queued_.count) throw std::logic_error("unsettled draft publication");
        tags_.fill(~std::uint64_t{0});
        frontier_ = 0;
        pending_ = {};
    }

    [[nodiscard]] bool idle() const noexcept { return !pending_.count && !queued_.count; }
    [[nodiscard]] bool poisoned() const noexcept { return poisoned_; }
    [[nodiscard]] std::uint64_t frontier() const noexcept { return frontier_; }
    [[nodiscard]] bool contains(std::uint64_t p) const noexcept {
        return p < frontier_ && tags_[p % Window] == p;
    }

    void begin(std::span<const std::uint64_t> positions, std::uint64_t limit) {
        const auto expected = queued_.count ? queued_.end() : frontier_;
        if (poisoned_ || pending_.count || positions.empty() || positions.size() > Block ||
            (expected && positions.front() != expected) || positions.front() >= limit ||
            positions.size() > limit - positions.front())
            throw std::invalid_argument("invalid draft append reservation");
        for (std::size_t i = 0; i < positions.size(); ++i)
            if (positions[i] != positions.front() + i) throw std::invalid_argument("noncontiguous draft append");
        pending_ = {positions.front(), static_cast<unsigned>(positions.size())};
    }

    void confirm() noexcept {
        if (!queued_.count || poisoned_) return;
        for (auto p = queued_.first; p < queued_.end(); ++p) tags_[p % Window] = p;
        frontier_ = queued_.end();
        queued_ = {};
    }

    template<class Write, class CopyTags, class Fence>
    void publish(bool more, Write write, CopyTags copy_tags, Fence fence) {
        if (poisoned_ || queued_.count || !pending_.count) throw std::logic_error("no validated draft append");
        try {
            write(pending_.count);
            const auto spans = attn::cache_rows::slot_spans({1U, Window}, pending_.first, pending_.end());
            unsigned source = 0;
            for (unsigned i = 0; i < spans.count; ++i) {
                const auto count = static_cast<unsigned>(spans.span[i].rows);
                copy_tags(static_cast<unsigned>(spans.span[i].slot), source, count);
                source += count;
            }
            queued_ = pending_;
            pending_ = {};
            if (!more) {
                fence();
                confirm();
            }
        } catch (...) {
            poisoned_ = true;
            throw;
        }
    }

    void discard() noexcept {
        pending_ = {};
        if (queued_.count) poisoned_ = true;
    }

private:
    std::array<std::uint64_t, Window> tags_{};
    Range pending_, queued_;
    std::uint64_t frontier_ = 0;
    bool poisoned_ = false;
};

}  // namespace strix::spec::dflash
