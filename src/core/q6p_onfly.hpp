#pragma once
// Load-time Q8_0 -> 6-bit requantisation: the 6-bit trait of the onfly weight family (core/iu4_onfly.hpp is the
// 4-bit trait). FAST decode reads the result through the existing Q6P32 kernels (layout strix/q6p_registry.hpp:
// q6p::to_q6p32 lays a 6-bit-valued Q8_0 tensor out as Q6P32 rows); prefill keeps the Q8_0 original.
//
// Per 32-weight Q8_0 block (f16 d, int8 q, w = d * q):
//  - a block whose codes already lie in [-32, 31] is copied verbatim, so an emulated checkpoint (tools/q6p_quantize.py
//    output) converts to exactly the bytes of its Q6P32 pack;
//  - any other block gets the (d', q') with d' an f16 and q' in [-32, 31] that minimises sum_e w_e^2 (w_e - d' q'_e)^2
//    over the candidate search of tools/q6p_quantize.py quantize_q6 (plain weighting, no imatrix): for each target t
//    of the signed max-abs element m, q = clip(rint(w t / m)), least-squares d, then twice: d <- f16(d),
//    q <- clip(rint(w / d)), keep the best error, d <- least-squares d of the new q.
//  - Q6Weight::uniform (q6p32-mse-v2, the FAST trait) runs the same refinement with weight 1 (plain squared error, the
//    expected output error of a matrix whose inputs have equal power) over the wider target grid |t| in [24, 33.5]
//    (step 0.5), which also tries clipping the block maximum. On the Qwen4 decode dense tensors (row sample, host) it
//    gives 0.93 x the squared error of the w^2 rule on every role (GDN in/out, QSA, shared expert, head).
// Host code, FP32 sums, rounding to nearest even by the 1.5 * 2^23 shift (needs IEEE semantics: no -ffast-math), codes
// from a reciprocal multiply. Blocks are independent: callers split rows across threads.
#include "core/iu4_onfly.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/q8_decode_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>

namespace strix::core::onfly {

inline constexpr std::string_view kQ6Method = "q6p32-wsq-v1";  // identity of the 6-bit rounding (enters receipts)
inline constexpr std::string_view kQ6MethodUniform = "q6p32-mse-v2";
// Error weight of the block search: magnitude2 = w^2 (q6p32-wsq-v1, tools/q6p_quantize.py), uniform = 1 (q6p32-mse-v2).
enum class Q6Weight : unsigned { magnitude2, uniform };
constexpr std::string_view q6_method(Q6Weight rule) { return rule == Q6Weight::uniform ? kQ6MethodUniform : kQ6Method; }
inline constexpr int kQ6Min = -32, kQ6Max = 31;
inline constexpr std::size_t kQ8Block = 34U;  // f16 d + 32 int8

inline bool q6_representable(const std::uint8_t* block) {
    for (unsigned e = 0; e < 32U; ++e) {
        const int q = static_cast<std::int8_t>(block[2U + e]);
        if (q < kQ6Min || q > kQ6Max) return false;
    }
    return true;
}

// clip(rint(x), -32, 31): the clamp first keeps |x| far below 2^22, where the shift rounds to nearest even.
inline float q6_clip_round(float x) {
    x = std::min(std::max(x, -40.0F), 40.0F);  // branch-free minss / maxss
    const float r = (x + 12582912.0F) - 12582912.0F;
    return std::min(std::max(r, -32.0F), 31.0F);
}

// Codes of scale d (inverse inv = 1 / d, 0 for d == 0) and their weighted sums.
struct Q6Sums {
    float err = 0.0F, sxq = 0.0F, sqq = 0.0F;
};
// Eight independent lanes (fixed summation order, no reassociation needed) let the compiler vectorise the block.
inline Q6Sums q6_codes(const float (&w)[32], const float (&wt)[32], float d, float inv, float (&q)[32]) {
    float err[8] = {}, sxq[8] = {}, sqq[8] = {};
    for (unsigned base = 0; base < 32U; base += 8U)
        for (unsigned k = 0; k < 8U; ++k) {
            const unsigned e = base + k;
            q[e] = q6_clip_round(w[e] * inv);
            const float r = w[e] - d * q[e], wq = wt[e] * q[e];
            err[k] += wt[e] * r * r;
            sxq[k] += wq * w[e];
            sqq[k] += wq * q[e];
        }
    Q6Sums s;
    for (unsigned k = 0; k < 8U; ++k) {
        s.err += err[k];
        s.sxq += sxq[k];
        s.sqq += sqq[k];
    }
    return s;
}

// One Q8_0 block in, one Q8_0 block of 6-bit codes out (in != out). Returns true when copied verbatim.
inline bool requantize_q8_0_block_q6(const std::uint8_t* in, std::uint8_t* out, Q6Weight rule = Q6Weight::magnitude2) {
    if (q6_representable(in)) {
        std::memcpy(out, in, kQ8Block);
        return true;
    }
    std::uint16_t dbits;
    std::memcpy(&dbits, in, 2U);
    const float d8 = f16_bits_to_f32(dbits);
    float w[32], wt[32], q[32], best_q[32] = {};
    unsigned arg = 0;
    for (unsigned e = 0; e < 32U; ++e) {
        w[e] = d8 * static_cast<float>(static_cast<std::int8_t>(in[2U + e]));
        wt[e] = rule == Q6Weight::uniform ? 1.0F : w[e] * w[e] + 1e-12F;
        if (std::fabs(w[e]) > std::fabs(w[arg])) arg = e;
    }
    const float m = w[arg];
    float best_err = INFINITY;
    std::uint16_t best_d = 0;
    if (m != 0.0F) {
        // magnitude2: t = -32 + 0.25 s (s = -6..6), then 31 + 0.25 s (s = -4..2).
        // uniform: t = -(24 + 0.5 s) (s = 0..19), then 24 + 0.5 s (s = 0..15).
        const int steps = rule == Q6Weight::uniform ? 36 : 20;
        for (int s = 0; s < steps; ++s) {
            const float t = rule == Q6Weight::uniform
                ? (s < 20 ? -(24.0F + 0.5F * static_cast<float>(s)) : 24.0F + 0.5F * static_cast<float>(s - 20))
                : (s < 13 ? -32.0F + 0.25F * static_cast<float>(s - 6) : 31.0F + 0.25F * static_cast<float>(s - 17));
            auto sums = q6_codes(w, wt, m / t, t / m, q);
            float d = sums.sqq > 0.0F ? sums.sxq / sums.sqq : 0.0F;
            for (int pass = 0; pass < 2; ++pass) {
                const std::uint16_t bits = f32_to_f16_bits(d);
                const float dh = f16_bits_to_f32(bits);
                sums = q6_codes(w, wt, dh, dh != 0.0F ? 1.0F / dh : 0.0F, q);
                if (sums.err < best_err) {
                    best_err = sums.err;
                    best_d = bits;
                    std::memcpy(best_q, q, sizeof(q));
                }
                d = sums.sqq > 0.0F ? sums.sxq / sums.sqq : 0.0F;
            }
        }
    }
    std::memcpy(out, &best_d, 2U);
    for (unsigned e = 0; e < 32U; ++e)
        out[2U + e] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(best_q[e])));
    return false;
}

// Rows [first, last) of a Q8_0 tensor with `cols` inputs (cols % 32 == 0). Returns the verbatim block count.
inline std::uint64_t requantize_q8_0_rows_q6(const std::uint8_t* q8, std::uint64_t cols, std::uint64_t first, std::uint64_t last,
                                             std::uint8_t* out, Q6Weight rule = Q6Weight::magnitude2) {
    const std::uint64_t row_bytes = cols / 32U * kQ8Block;
    std::uint64_t verbatim = 0;
    for (std::uint64_t r = first; r < last; ++r)
        for (std::uint64_t b = 0; b < cols / 32U; ++b) {
            const auto offset = r * row_bytes + b * kQ8Block;
            verbatim += requantize_q8_0_block_q6(q8 + offset, out + offset, rule) ? 1U : 0U;
        }
    return verbatim;
}

// Run the existing conversion and layout on one independent Q6P32 chunk at
// a time. Both spans cover the entire matrix. Workers own disjoint row ranges.
// Only the two intermediate Q8 buffers disappear, never the source or its rule.
inline bool pack_q6p32_rows(q8_decode::Matrix matrix, q8_decode::Layout layout,
                            std::span<const std::uint8_t> source, std::span<std::uint8_t> packed,
                            std::uint64_t first, std::uint64_t last, Q6Weight rule, std::uint64_t& verbatim) {
    constexpr std::uint32_t chunk_blocks = 8;
    constexpr auto packed_block_bytes = q6p::q6p32_bytes(1U, 32U);
    static_assert(kQ8Block == q8_decode::Matrix::block_bytes);
    const auto columns = std::uint64_t{matrix.blocks} * q8_decode::Matrix::codes_per_block;
    if (!columns || columns > UINT32_MAX || first > last || last > matrix.rows ||
        std::uint64_t{matrix.blocks} * matrix.rows > SIZE_MAX / kQ8Block ||
        source.size() != matrix.bytes() || packed.size() != q6p::q6p32_bytes(matrix.rows, columns) ||
        (layout != q8_decode::Layout::native && layout != q8_decode::Layout::planes4)) return false;
    std::uint8_t chunk[chunk_blocks * kQ8Block];
    std::uint8_t native[kQ8Block];
    std::uint64_t copied = 0;
    for (auto r = first; r < last; ++r) {
        for (std::uint32_t base = 0; base < matrix.blocks; base += chunk_blocks) {
            const auto blocks = std::min(matrix.blocks - base, chunk_blocks);
            const auto start = r * matrix.blocks + base;
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const auto* in = source.data() + (start + b) * kQ8Block;
                if (layout == q8_decode::Layout::planes4) {
                    const auto offsets = matrix.planes_block(static_cast<std::uint32_t>(r), base + b);
                    std::memcpy(native, source.data() + offsets.scale, q8_decode::Matrix::scale_bytes);
                    std::memcpy(native + q8_decode::Matrix::scale_bytes, source.data() + offsets.codes,
                                q8_decode::Matrix::codes_per_block);
                    in = native;
                }
                copied += requantize_q8_0_block_q6(in, chunk + b * kQ8Block, rule) ? 1U : 0U;
            }
            // Each full chunk has its own qs/qh/d planes. The final short
            // chunk uses the actual number of blocks, exactly as in a full row.
            if (!q6p::to_q6p32(chunk, 1, blocks * 32U, packed.data() + start * packed_block_bytes)) return false;
        }
    }
    verbatim = copied;
    return true;
}

}  // namespace strix::core::onfly
