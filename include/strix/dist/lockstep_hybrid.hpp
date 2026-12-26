#pragma once

#include "strix/dist/lockstep_ep.hpp"

#include <span>
#include <stdexcept>

namespace strix::dist::lockstep {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_LOCKSTEP_HYBRID_HD __host__ __device__
#else
#define STRIX_LOCKSTEP_HYBRID_HD
#endif

// Column parallelism preserves the complete K reduction at every output.
// A row-parallel output sum is a distinct, potentially bit-changing choice.
struct HeadPartition {
    unsigned first, count;
};
constexpr HeadPartition split_heads(unsigned heads, unsigned rank) {
    if (!heads || heads % 2U || rank > 1U) throw std::invalid_argument("unbalanced lockstep heads");
    return {rank * (heads / 2U), heads / 2U};
}

// A Q8_0 output projection. The partial sum exchanges two rank-local
// reductions. The column schedule instead joins input heads in place
// and exchanges complete, independently rounded BF16 output columns.
struct OutputProjection {
    static constexpr unsigned limit = coop::max_rows;
    const void* weights;
    unsigned rows, groups, width, outputs;
    float* input[limit]{};
    std::uint16_t* output[limit]{};

    [[nodiscard]] bool valid() const noexcept {
        if (!weights || !rows || rows > limit || (groups != 1U && groups != 2U) ||
            !width || width % (groups * 512U) || !outputs || outputs > UINT32_MAX / rows)
            return false;
        for (unsigned r = 0; r < rows; ++r)
            if (!input[r] || !output[r] || reinterpret_cast<std::uintptr_t>(input[r]) % 16U) return false;
        return true;
    }
};

struct ColumnProjection {
    const float* input;
    const std::uint16_t* weights;
    float* output;
    unsigned outputs;
    // Small side projections and any unsplit inputs can run under the exchange.
    bool replicated;
    std::size_t row_bytes = 0; // zero denotes contiguous BF16 rows
};

// Fold a mandatory BF16 round into a wire only when the first consumer
// of every split projection reads that rounded value. Replicas stay FP32.
struct ColumnPolicy {
    bool output = false;
    bool rounded = false;
    bool heads = false;
    bool partial = false;
    [[nodiscard]] unsigned joins() const noexcept { return 1U + static_cast<unsigned>(output); }
};

class Bf16Columns {
public:
    const ColumnPolicy policy;
    explicit Bf16Columns(ColumnPolicy p = {}) : policy(p) {}
    virtual ~Bf16Columns() = default;
    [[nodiscard]] virtual unsigned rank() const noexcept = 0;
    virtual void project(unsigned width, unsigned rows, std::span<const ColumnProjection> members,
                         bool keep_local = false) = 0;
    // Q and gate stay local through attention. Exact joins gather whole
    // gated heads. Only the explicit partial mode projects before joining.
    virtual void join_heads(unsigned width, unsigned rows, float* gated, const ColumnProjection& output) = 0;
};

// Each segment is [rows, local_columns] in the outgoing arena and
// [rows, 2 * local_columns] at its final address. Columns are storage
// units (32-bit words, or two packed BF16 values). Order is rank 0, rank 1.
struct ColumnGroup {
    static constexpr unsigned limit = coop::max_rows;
    struct Segment {
        void* output;
        unsigned begin, columns;
    };
    Segment segment[limit]{};
    unsigned count = 0, words = 0;
    // Pack the local half from the final head plane (for strided or grouped rows).
    bool resident = false;
    // Non-null for a producer whose FP32 inputs still need the BF16 round.
    unsigned* encode_status = nullptr;
    unsigned append(void* output, unsigned rows, unsigned local_columns) {
        if (!output || !rows || !local_columns || count == limit ||
            local_columns > (UINT32_MAX / 2U - words) / rows)
            throw std::invalid_argument("invalid lockstep column group");
        const auto begin = words;
        segment[count++] = {output, begin, local_columns};
        words += rows * local_columns;
        return begin;
    }
    [[nodiscard]] std::size_t bytes() const noexcept { return aligned_bytes(std::size_t{words} * 4U); }
};

// The single source of the gather addressing, shared by the kernels and the host tests. `at` is the word index
// inside a segment's outgoing [rows, columns] half. The resident pack reads rank's half of the final
// [rows, 2 * columns] plane; the join writes rank 0's word at the returned offset and rank 1's `columns` later.
STRIX_LOCKSTEP_HYBRID_HD constexpr ColumnGroup::Segment locate_column_segment(const ColumnGroup& group,
                                                                              unsigned word) noexcept {
    unsigned member = 0;
    while (member + 1U < group.count && word >= group.segment[member + 1U].begin) ++member;
    return group.segment[member];
}
STRIX_LOCKSTEP_HYBRID_HD constexpr unsigned resident_column_offset(unsigned at, unsigned columns,
                                                                   unsigned rank) noexcept {
    return at + (at / columns + rank) * columns;
}
STRIX_LOCKSTEP_HYBRID_HD constexpr unsigned joined_column_offset(unsigned at, unsigned columns) noexcept {
    return at + at / columns * columns;
}
#undef STRIX_LOCKSTEP_HYBRID_HD
} // namespace strix::dist::lockstep
