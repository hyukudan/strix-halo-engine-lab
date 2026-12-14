#pragma once
#include "strix/spec/mtp/mtp_draft_head_memory.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include <cstddef>
#include <initializer_list>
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

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MTP_SELECTOR_HD __host__ __device__
#else
#define STRIX_MTP_SELECTOR_HD
#endif

// Both peers must traverse the same left-to-right sequence, including
// the normalizer and second score. Propagate stamp drift to every fold.
template<class Partial> struct MtpOrderedParts {
    const Partial* left;
    const Partial* right;
    unsigned split;
    bool drift;

    STRIX_MTP_SELECTOR_HD Partial operator[](unsigned i) const {
        auto value = i < split ? left[i] : right[i - split];
        if (drift) value.bad = 1U;
        return value;
    }
};

// Stamp words (stamp_selector): x = digest of the rank's BF16 draft head
// input row, y = compact selector rows, z = chain depth, w = exchange
// sequence ^ admitted-vocabulary hash.
template<class Stamp>
STRIX_MTP_SELECTOR_HD constexpr bool mtp_selector_drift(const Stamp& a, const Stamp& b) {
    return a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w;
}
// Protocol drift: the two packets do not describe the same rows, depth,
// exchange or vocabulary order. Folding them would mix unrelated partials,
// so every partial of the step is marked bad (the chain read fails).
template<class Stamp>
STRIX_MTP_SELECTOR_HD constexpr bool mtp_selector_protocol_drift(const Stamp& a, const Stamp& b) {
    return a.y != b.y || a.z != b.z || a.w != b.w;
}
// Hidden drift alone: each rank scored its own vocabulary half from its own
// replicated draft trunk row, and the rows differ in some bit. Both ranks
// still fold the same exchanged partials in the same order, so the selected
// token and probability are identical on both ranks and the target verifies
// every proposal. This changes acceptance only, never emitted tokens, so it
// is counted, not failed.
template<class Stamp>
STRIX_MTP_SELECTOR_HD constexpr bool mtp_selector_hidden_drift(const Stamp& a, const Stamp& b) {
    return a.x != b.x && !mtp_selector_protocol_drift(a, b);
}
// Counter words behind Views::traps.
inline constexpr unsigned mtp_selector_protocol_trap = 0U, mtp_selector_hidden_trap = 1U,
                          mtp_selector_trap_words = 2U;

// A routed slot keeps its gate and up dots together. Both ranks also run
// the shared slot (including its scalar). Only routed activations cross.
STRIX_MTP_SELECTOR_HD constexpr unsigned mtp_draft_slot(unsigned routed, unsigned rank, unsigned local) {
    return local == routed / 2U ? routed : rank * (routed / 2U) + local;
}

#undef STRIX_MTP_SELECTOR_HD

// The sender writes its block partials directly after a 16-byte header.
// One ordered stream both produces the local partials and consumes the pair.
// Views stay valid until the last consumer on that stream has finished.
class MtpSelectorExchange {
public:
    struct Views {
        void* local;
        const void* remote;
        unsigned* traps; // mtp_selector_trap_words device counters
    };
    virtual ~MtpSelectorExchange() = default;
    [[nodiscard]] virtual unsigned rank() const noexcept = 0;
    [[nodiscard]] virtual DraftTrunk trunk() const noexcept = 0;
    // Agree on the resolved vocabulary before posting size-dependent transfers.
    virtual void agree(std::span<const std::byte> contract) = 0;
    virtual void gather(std::initializer_list<DraftPlane> planes, void* stream) = 0;
    [[nodiscard]] virtual Views views(std::size_t bytes) = 0;
    virtual void exchange(const std::uint16_t* hidden, unsigned width, unsigned count,
                          unsigned step, unsigned id_hash, void* stream) = 0;
};
} // namespace strix::spec
