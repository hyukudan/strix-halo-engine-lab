#pragma once

// Shortlist LM head of the block drafter: the packed candidate image and the scalar reference scorer. Home: shared
// (strix::spec::dflash::shortlist). Policy and the hot-rare table: include/strix/spec/dflash/shortlist_head.hpp. The
// top-k epilogue (register lists, workgroup tournament, segment merge) and the score policy contract it consumes:
// shortlist_top_epilogue.hpp.
//
// Image: two contiguous candidate ranges.
//   static  candidate index i < static_rows is token i; its row is row i of the target's BF16 head table, in place.
//   tail    candidate index static_rows + t is tail row t of one packed BF16 image: the control rows first (gathered
//           once at bind), then the dynamic slots (gathered as the hot-rare table changes). tail_ids[t] is the row's
//           token, kNoToken for an empty slot.
// A 16-candidate tile is therefore 16 consecutive weight rows of one buffer, except a tile that straddles the
// static / tail boundary (a GEMM policy aligns static_rows to its tile or splits that one tile).
//
// ScalarReferenceScore is the scalar reference of the score policy contract, not the production scorer:
//   logit(row, id) = fma_dot(hidden[row], W[id]), W the BF16 head rows, a fixed FP32 reduction (eight fma lanes, tail
//   into lane zero, a fixed tree), identical on the host and the device.
// With it the fused result equals the canonical top-k of the candidates' fma_dot logits bit for bit, and equals the
// full-vocabulary top-k of the same statement whenever that top-k is covered. It is not the arithmetic of the
// engine's full head (the target's head or the low-bit selector head), so proposals of a shortlist pass and of a
// full-head pass can differ even when every id is covered; the verifier still decides every emitted token.
// A second LM-head scoring body does not belong here for good: the shared LM-head family supplies the score policy
// over this image (its own bit statement and host oracle), and this file then keeps the image and the reference.
// Until then the head is a default-off prototype and is not benchmarked as the final head.

#include "dflash_rows.hpp"
#include "shortlist_top_epilogue.hpp"
#if defined(__HIPCC__) || defined(__CUDACC__)
#include "core/bf16_lm_head_ordered_hip.hpp"
#endif
#include "strix/spec/dflash/shortlist_head.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SHORTLIST_KERNEL_HD __host__ __device__
#else
#define STRIX_SHORTLIST_KERNEL_HD
#endif

namespace strix::spec::dflash::shortlist {

// The head rows a pass reads: the target's BF16 head table for the static ids and the packed tail image.
struct Image {
    Geometry geometry;
    const std::uint16_t* table;      // BF16 [vocab][hidden], the target's head rows
    const std::uint16_t* tail_rows;  // BF16 [geometry.tail_rows()][hidden]: control rows, then dynamic slots
    const std::uint32_t* tail_ids;   // [geometry.tail_rows()], kNoToken = empty slot
    unsigned hidden;

    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD std::uint32_t id(std::uint32_t index) const {
        return index < geometry.static_rows ? index : tail_ids[index - geometry.static_rows];
    }
    // The candidate's weight row (meaningful only when id(index) != kNoToken).
    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD const std::uint16_t* row(std::uint32_t index) const {
        return index < geometry.static_rows ? table + std::size_t{index} * hidden
                                            : tail_rows + std::size_t{index - geometry.static_rows} * hidden;
    }
};

// One correctly rounded fused multiply-add on the host and on either device.
[[nodiscard]] STRIX_SHORTLIST_KERNEL_HD inline float fused_madd(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return __builtin_fmaf(a, b, c);
#endif
}

// Fixed FP32 reduction with fused multiply-adds: host and device produce the same bits.
[[nodiscard]] STRIX_SHORTLIST_KERNEL_HD inline float fma_dot(const float* hidden_row, const std::uint16_t* weights,
                                                             unsigned width) {
    float partials[8]{};
    unsigned i = 0U;
    const unsigned full = width - width % 8U;
    for (; i < full; i += 8U)
        for (unsigned lane = 0U; lane < 8U; ++lane)
            partials[lane] = fused_madd(row_ops::decode_bf16(weights[i + lane]), hidden_row[i + lane], partials[lane]);
    for (; i < width; ++i) partials[0] = fused_madd(row_ops::decode_bf16(weights[i]), hidden_row[i], partials[0]);
    return ((partials[0] + partials[1]) + (partials[2] + partials[3])) +
           ((partials[4] + partials[5]) + (partials[6] + partials[7]));
}

// Scalar reference of the score policy contract (shortlist_top_epilogue.hpp): fma_dot per candidate.
struct ScalarReferenceScore {
    static constexpr unsigned tile = 16U;
    Image image;
    const float* hidden;  // [rows][image.hidden] proposal rows

    std::uint32_t begin = 0, count = 0;
    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD std::uint32_t candidates() const {
        return count ? count : image.geometry.candidates();
    }
    [[nodiscard]] STRIX_SHORTLIST_KERNEL_HD std::uint32_t id(std::uint32_t index) const { return image.id(begin + index); }
    STRIX_SHORTLIST_KERNEL_HD void score_tile(unsigned row, std::uint32_t first, float* values) const {
        const float* h = hidden + std::size_t{row} * image.hidden;
        const std::uint32_t total = candidates();
        for (unsigned c = 0U; c < tile; ++c) {
            const std::uint32_t index = first + c;
            // An empty slot's row is never read: its bytes are whatever the buffer held.
            values[c] = index < total && id(index) != kNoToken ? fma_dot(h, image.row(begin + index), image.hidden)
                                                                    : 0.0F;
        }
    }
};

// The shortlist head's fused score + top-k with the scalar reference scorer.
using FusedTop = TopEpilogue<ScalarReferenceScore>;

[[nodiscard]] inline FusedTop fused_top(const Image& image, const float* hidden, unsigned segments, float* out_values,
                                        std::uint32_t* out_ids, unsigned* failure) {
    return {ScalarReferenceScore{image, hidden}, segments, out_values, out_ids, failure};
}

// One tail row to rewrite: gather the head row of `token` into tail row `row` (kNoToken: empty the row).
struct TailUpdate {
    std::uint32_t row, token;
};
// The tail row of a hot-rare slot update (HotRareTable::drain_updates).
[[nodiscard]] constexpr TailUpdate tail_update(const Geometry& geometry, const SlotUpdate& update) {
    return {geometry.tail_index(update.slot), update.token};
}
// The control rows of the tail image, gathered once when the image is built: out[i] = {i, control id i}.
template <class Out>
inline void control_updates(const Geometry& geometry, Out& out) {
    for (std::uint32_t i = 0U; i < geometry.control_rows(); ++i) out.push_back(TailUpdate{i, geometry.control_id(i)});
}

// Bring the tail image up to the table: element i copies one BF16 of one updated tail row's head row.
struct GatherTailRows {
    const TailUpdate* updates;  // [count], distinct tail rows
    const std::uint16_t* table;
    std::uint16_t* tail_rows;
    std::uint32_t* tail_ids;
    unsigned hidden;
    STRIX_SHORTLIST_KERNEL_HD void operator()(std::size_t i) const {
        const TailUpdate update = updates[i / hidden];
        const auto column = i % hidden;
        if (column == 0U) tail_ids[update.row] = update.token;
        if (update.token != kNoToken)
            tail_rows[std::size_t{update.row} * hidden + column] = table[std::size_t{update.token} * hidden + column];
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)
// k in [1, row_ops::kMaxTopK]. Output layout [rows][top.segments][k]; a caller with segments > 1 runs top.merge
// over `rows` elements afterwards.
inline device::native::Status launch_fused_top(unsigned k, unsigned rows, const FusedTop& top, device::native::Stream stream) {
    if (!top.score.image.geometry.valid() || top.score.image.hidden == 0U) return device::native::invalid_value;
    const auto size = top.score.image.geometry.candidates();
    if (top.score.begin > size || top.score.candidates() > size - top.score.begin) return device::native::invalid_value;
    return launch_top_epilogue(k, rows, top, stream);
}

struct CandidateWeights {
    Image image;
    unsigned first;
    __device__ const std::uint16_t* operator()(unsigned column) const {
        return image.id(first + column) == kNoToken ? nullptr : image.row(first + column);
    }
};

struct PlaneScore : ScalarReferenceScore {
    static constexpr unsigned tile = 1U;
    const float* logits;
    STRIX_SHORTLIST_KERNEL_HD void score_tile(unsigned row, std::uint32_t column, float* values) const {
        values[0] = id(column) == kNoToken ? 0.0F : logits[std::size_t{row} * candidates() + column];
    }
};

// The caller owns the ordinary head plane, also large enough for an indexed
// pass. Only live candidates are materialized. Keep the existing top-k and
// segment merge, including padding, failures and the total order on ties.
inline device::native::Status launch_ordered_top(unsigned k, unsigned rows, const FusedTop& top, float* logits, device::native::Stream stream) {
    const auto& score = top.score;
    const auto width = score.image.hidden;
    if (k != 16U || width % 8U || !rows) return launch_fused_top(k, rows, top, stream);
    const auto size = score.image.geometry.candidates();
    if (!score.image.geometry.valid() || !top.segments || score.begin > size || score.candidates() > size - score.begin)
        return device::native::invalid_value;
    const auto result = core::head::ordered_bf16_rows(CandidateWeights{score.image, score.begin},
        score.candidates(), width, score.hidden, rows, logits, stream);
    if (result != device::native::success) return result;
    const TopEpilogue<PlaneScore> plane{{score, logits}, top.segments, top.out_values, top.out_ids, top.failure};
    top_epilogue_kernel<16U, PlaneScore><<<dim3(rows, top.segments), kEpilogueThreads, 0, stream>>>(plane);
    return device::native::take_last_error();
}
#endif

}  // namespace strix::spec::dflash::shortlist

#undef STRIX_SHORTLIST_KERNEL_HD
