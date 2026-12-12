#pragma once

// A target step lends rows only until its observer returns. Coalesce that step's resolved addresses into
// constant-pitch runs. Record the pitch from the arena, including padding. Never extrapolate an unobserved row.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace strix::spec::dflash {

struct PostMixTapRow {
    std::uint32_t layer;
    std::uint64_t position;
    std::uintptr_t address;
    std::uint64_t bytes;
    unsigned element_bytes;
    std::uint64_t allocation_generation;
    void* producer;
};

struct PostMixTapRun {
    PostMixTapRow first{};
    std::size_t pitch = 0U;  // bytes
    std::uint32_t count = 0U;
};

class PostMixTapBatch {
public:
    // At most one write per physical slot in a launch. A limit of one is the immediate row-at-a-time path.
    explicit PostMixTapBatch(std::uint32_t limit) : limit_(limit) {
        if (limit == 0U) throw std::invalid_argument("post-mix taps: no slots for a capture");
    }

    template <class Emit>
    void push(const PostMixTapRow& row, Emit&& emit) {
        if ((row.element_bytes != 2U && row.element_bytes != 4U) || row.address == 0U ||
            row.address % row.element_bytes || row.bytes == 0U || row.bytes % row.element_bytes ||
            row.bytes > UINTPTR_MAX - row.address)
            throw std::invalid_argument("post-mix taps: invalid source row");
        if (!extend(row)) {
            flush(emit);
            run_ = {row, static_cast<std::size_t>(row.bytes), 1U};
        }
        last_address_ = row.address;
        if (run_.count == limit_) flush(emit);
    }

    // Call before leaving the producing step, including an early end to a shorter cohort lane.
    template <class Emit>
    void flush(Emit&& emit) {
        if (run_.count) emit(std::exchange(run_, PostMixTapRun{}));
    }

private:
    [[nodiscard]] bool extend(const PostMixTapRow& row) noexcept {
        const auto& first = run_.first;
        if (!run_.count || first.layer != row.layer || first.producer != row.producer ||
            first.allocation_generation != row.allocation_generation || first.bytes != row.bytes ||
            first.element_bytes != row.element_bytes || row.position < first.position ||
            row.position - first.position != run_.count || row.address <= last_address_)
            return false;
        const auto pitch = row.address - last_address_;
        if (pitch < first.bytes || (run_.count > 1U && pitch != run_.pitch)) return false;
        run_.pitch = pitch;
        ++run_.count;
        return true;
    }

    std::uint32_t limit_;
    PostMixTapRun run_{};
    std::uintptr_t last_address_ = 0U;
};

}  // namespace strix::spec::dflash
