#pragma once
#include "strix/ctx_exact_memory.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <stdexcept>

namespace strix {
// Up to capacity/64 existing groups per lease, alternating the owner's two slots.
// Tails retain the incumbent 32/16/8-row fallback decomposition.
struct QsaPrefillStagePlan {
    static_assert(QsaScoreRingGeometry::slots == 2U);
    std::uint32_t rows, score_rows, capacity;
    QsaPrefillStagePlan(std::uint32_t count, unsigned call_score_rows, std::uint32_t slot_rows=64U)
        : rows(count), score_rows(call_score_rows), capacity(slot_rows) {
        if (!qsa_score_ring_rows_valid(capacity) || !rows || rows % 8U || (score_rows != 16U && score_rows != 32U && score_rows != 64U))
            throw std::invalid_argument("QSA stage slice geometry");
    }
    std::uint32_t slices() const { return (rows - 1U) / capacity + 1U; }
    std::uint32_t first(std::uint32_t slice) const {
        if (slice >= slices()) throw std::out_of_range("QSA stage slice");
        return slice * capacity;
    }
    std::uint32_t count(std::uint32_t slice) const { return std::min(capacity, rows - first(slice)); }
};
// A tall WMMA CTA owns up to four existing 64-row descriptors in one score lease.
// Keys are staged in four successive 64-block strips to keep the LDS tile bounded.
struct QsaTallScoreTile {
    static constexpr unsigned group_rows = 64U;
    static constexpr unsigned groups = 4U;
    static constexpr unsigned blocks = 256U;
    static constexpr unsigned strip_blocks = 64U;
    static constexpr unsigned k_unroll = 4U;   // K16 steps unrolled per head panel (VGPR <= 256 without spills)
    static constexpr unsigned group_tiles(unsigned count) { return count / groups + (count % groups != 0U); }
    static constexpr unsigned block_tiles(unsigned count) { return count / blocks + (count % blocks != 0U); }
};

// A panel WMMA CTA owns one 16-row query panel of one descriptor and `strips` consecutive
// 64-block key strips. The panel's BF16 query (every head) is staged once per CTA and each
// wave takes its 16-key B fragments straight from the pool, so neither the FP32 query nor the
// keys are re-streamed per 64-key strip. Long calls use four strips; short calls keep one so
// the grid stays as wide as the strip count. Every 16x16 tile and its K16/head order are
// those of the per-strip scorer, so scores and maxima keep their bits.
struct QsaPanelScoreTile {
    static constexpr unsigned panel_rows = 16U;
    static constexpr unsigned strip_blocks = 64U;
    static constexpr unsigned max_strips = 4U;
    static constexpr unsigned fill_strips = 64U; // a CTA takes more strips only past this many per strip
    static constexpr unsigned strip_count(unsigned blocks) { return blocks / strip_blocks + (blocks % strip_blocks != 0U); }
    static constexpr unsigned strips(unsigned blocks) {
        return std::clamp(strip_count(blocks) / fill_strips, 1U, max_strips);
    }
    static constexpr unsigned chunks(unsigned blocks) {
        const unsigned n = strip_count(blocks), s = strips(blocks);
        return n / s + (n % s != 0U);
    }
    // Pool-aware plan. The strip count above is the plan of the packed BF16 pool image: `strips` 64-key strips are
    // the key chunk every CTA of one grid row reads (strips * 64 * 128 values). The FP32 pool container holds the same
    // keys in twice the bytes, so one strip of it is the key chunk of two packed strips. The plan is a byte budget of
    // that chunk: an FP32 pool takes half the packed strips (never below one), which keeps its chunk at the bytes
    // the packed plan has at the same length. From 128 strips (8,129 blocks) the packed plan stages two strips per CTA;
    // the FP32 pool then keeps the one-strip grid of the short calls up to 255 strips (P16384 of a 32K prompt: 8,192
    // blocks, 128 chunks of one strip instead of 64 chunks of two) and takes two strips where packed takes four. Only
    // the grid changes: every 16 x 16 tile, its K16 order and the head order are the same,
    // so scores and maxima keep their bits for either pool image.
    static constexpr unsigned key_value_bytes(bool packed) { return packed ? 2U : 4U; }
    static constexpr unsigned strips(unsigned blocks, bool packed) {
        return std::max(1U, strips(blocks) * key_value_bytes(true) / key_value_bytes(packed));
    }
    static constexpr unsigned chunks(unsigned blocks, bool packed) {
        const unsigned n = strip_count(blocks), s = strips(blocks, packed);
        return n / s + (n % s != 0U);
    }
    // Key bytes one CTA column re-reads per grid row (kDim values per key).
    static constexpr unsigned chunk_key_bytes(unsigned blocks, bool packed, unsigned key_dim) {
        return strips(blocks, packed) * strip_blocks * key_dim * key_value_bytes(packed);
    }
};

// One ordered attend tile keeps four 16-column query groups on one KV head.
struct QsaAttendEightRowTile {
    static constexpr unsigned rows = 8U;
    static constexpr unsigned wave_groups = 4U;
    static constexpr unsigned heads = wave_groups * (16U / rows);
    static constexpr unsigned threads = (2U * wave_groups + 4U) * 32U;
    static constexpr bool admitted(bool eight_heads, bool ordered_batch, unsigned forced_splits, unsigned cap) {
        return eight_heads && ordered_batch && forced_splits <= 1U && cap == 0U;
    }
};

// Union and attend phases of one attend batch (the queued 64-row groups of one prefill call). Every group's union is
// launched once: early, over the groups queued since the last union launch (a capped union ranks indexer scores that
// live only while its score-ring slice is leased), or with the attend. The attend is launched once, over every queued
// group, after the last union. `queued` is the number of groups queued so far.
struct QsaUnionAttendPlan {
    struct Range { std::uint32_t first = 0, count = 0; };
    std::uint32_t unioned = 0;
    // Groups whose union is launched now (count 0: none is pending).
    Range unions(std::uint32_t queued) {
        if (queued < unioned) throw std::logic_error("QSA union plan lost queued groups");
        const Range range{unioned, queued - unioned};
        unioned = queued;
        return range;
    }
    // Groups of the batch's one attend launch; the batch is empty afterwards.
    std::uint32_t attend(std::uint32_t queued) {
        if (queued != unioned) throw std::logic_error("QSA attend launched before the union of every queued group");
        unioned = 0;
        return queued;
    }
};

// Capped union (qsa_fast::union_cap_body): the candidates are ranked by nine radix bytes, most significant first:
// rows - memberships (more selecting rows first), the complemented score key (higher score first), the block ID
// (lower first). Host and device code.
constexpr unsigned qsa_union_cap_passes = 9U;
constexpr unsigned qsa_union_cap_rank_byte(unsigned memberships, unsigned block, unsigned score_key, unsigned pass, unsigned rows) {
    if (!pass) return rows - memberships;
    if (pass < 5U) return (~score_key >> (8U * (4U - pass))) & 255U;
    return (block >> (8U * (8U - pass))) & 255U;
}
// One radix pass over the candidates' histogram of that pass's byte: candidates below `bucket` are kept, those above
// are dropped and `remaining` are still to keep among the candidates of `bucket`. `last`: that bucket holds exactly
// `remaining` candidates (or no byte is left to rank), so they are all kept and no further pass can change the set.
struct QsaUnionCapCut { unsigned bucket = 0, remaining = 0; bool last = false; };
constexpr QsaUnionCapCut qsa_union_cap_cut(const unsigned* histogram, unsigned remaining, unsigned pass) {
    unsigned bucket = 0U;
    while (bucket < 255U && remaining > histogram[bucket]) remaining -= histogram[bucket++];
    return {bucket, remaining, pass + 1U == qsa_union_cap_passes || remaining == histogram[bucket]};
}

inline constexpr unsigned qsa_score_rows_auto = 1U;
inline unsigned qsa_score_rows_mode(const char* value) {
    if (value && std::string_view(value) == "auto") return qsa_score_rows_auto;
    const int n = value ? std::atoi(value) : 16;
    return n == 32 || n == 64 ? static_cast<unsigned>(n) : 16U;
}
inline unsigned qsa_auto_score_rows(std::uint32_t call_max_blocks, bool allow64) {
    if (allow64 && call_max_blocks >= 65536U) return 64U;
    return call_max_blocks > 4096U ? 32U : 16U;
}
} // namespace strix
