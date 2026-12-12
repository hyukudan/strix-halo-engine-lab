#pragma once
#include "strix/spec/mtp/mtp_draft_head_memory.hpp"
#include <cstddef>
#include <stdexcept>

namespace strix::spec {
// Split only between whole selector blocks. The final reduction sees the
// original ordered partials, including each block's normalizer and runner-up.
struct MtpSelectorSplit {
    unsigned first, rows, left_blocks, blocks;

    [[nodiscard]] static constexpr MtpSelectorSplit make(unsigned count, unsigned rank) {
        if (rank > 1U || count <= mtp_draft_selector_threads)
            throw std::invalid_argument("the split selector needs two nonempty blocks");
        const auto n = (count - 1U) / mtp_draft_selector_threads + 1U;
        const auto left = (n + 1U) / 2U;
        const auto cut = left * mtp_draft_selector_threads;
        return {rank ? cut : 0U, rank ? count - cut : cut, left, n};
    }
    static constexpr std::size_t stamp_bytes = 16U;
    [[nodiscard]] constexpr std::size_t bytes() const noexcept {
        const auto size = stamp_bytes + left_blocks * mtp_draft_selector_partial_bytes;
        return (size + 63U) / 64U * 64U;
    }
};

// The sender writes its block partials directly after a 16-byte header.
// One ordered stream both produces the local partials and consumes the pair.
// Views stay valid until the last consumer on that stream has finished.
class MtpSelectorExchange {
public:
    struct Views {
        void* local;
        const void* remote;
        unsigned* traps;
    };
    virtual ~MtpSelectorExchange() = default;
    [[nodiscard]] virtual unsigned rank() const noexcept = 0;
    [[nodiscard]] virtual Views views(std::size_t bytes) = 0;
    virtual void exchange(const std::uint16_t* hidden, unsigned width, unsigned count,
                          unsigned step, unsigned id_hash, void* stream) = 0;
};
} // namespace strix::spec
