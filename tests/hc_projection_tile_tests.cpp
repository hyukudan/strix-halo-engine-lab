// HC full-width recompute projection tiles (core/hc_recompute.hpp, RecomputeProjectionTile; the kernel is
// core/lowprec_hip/hc_recompute_projection.inc), host-pure contracts for the 128-row CTA (RowTiles 8, 512 threads,
// STRIX_QPF2K_HC_PROJ_TILE=128) beside the 16 / 32 / 64-row CTAs:
//  - shape: each wave of the 128-row CTA keeps the 64-row CTA's accumulators (row tile height, column tiles, rows per
//    lane); the stage's weight vectors split over 512 threads; shared memory 63,488 B (two CTAs per WGP, under the
//    64 KiB per-CTA limit); 128 rows is admitted on rank 256 (Qwen4) and falls back to 64 on rank 320;
//  - index model of the kernel, for every row count 1..1090 and every admitted tile of both geometries (2048 / 256,
//    2560 / 320): every staged row cell, inverse and weight cell is written once per stage from the right source
//    (rows clamped to count - 1, the weight pack addresses of the split-column projection), every output (row < count,
//    column) and every injection (row < count, stream) is written exactly once from its own row, nothing else is
//    written, and the double-buffered one-barrier stage schedule has no shared-memory race;
//  - arithmetic: an emulation of the kernel's operand flow (FP16 staging, ascending K chain per accumulator, the
//    injection's per-lane fmaf chain and xor tree, the epilogue) matches a per-row reference bit for bit for the
//    16 / 32 / 64 / 128-row CTAs at edge row counts (1..1090, partial 128-row tiles), at ranks 128 and 320;
//  - negative controls: a wave-to-row-tile map with duplicates, a dropped weight vector, rows per lane ignored in the
//    slot, unclamped row loads, a grid sized from the requested 128 rows on a geometry that runs 64, the single
//    buffer, the K halves swapped and a dropped xor step are each rejected by the same checks.

#include "core/hc_recompute.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace hc = strix::core::hc;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using Qwen4 = hc::WideGeometry<2048U, 4U, 256U>;
using Flash = hc::WideGeometry<2560U, 4U, 320U>;

// ---- static shape --------------------------------------------------------------------------------------------------
using Q64 = hc::RecomputeProjectionTile<Qwen4, 4U>;
using Q128 = hc::RecomputeProjectionTile<Qwen4, 8U>;
static_assert(Q128::threads == 512U && Q128::waves == 16U && Q128::rows == 128U);
// Per wave: the same accumulators and staged rows as the 64-row CTA, half its weight vectors.
static_assert(Q128::waves_per_row_tile == Q64::waves_per_row_tile && Q128::column_tiles == Q64::column_tiles &&
              Q128::rows_per_lane == Q64::rows_per_lane && Q128::column_tiles == 8U && Q128::rows_per_lane == 2U);
static_assert(Q64::weight_vectors_per_thread == 4U && Q128::weight_vectors_per_thread == 2U);
static_assert(hc::RecomputeProjectionTile<Qwen4, 1U>::lds_bytes == 43776U &&
              hc::RecomputeProjectionTile<Qwen4, 2U>::lds_bytes == 46592U && Q64::lds_bytes == 52224U &&
              Q128::lds_bytes == 63488U && Q128::lds_bytes <= 65536U && 131072U / Q128::lds_bytes == 2U &&
              131072U / Q64::lds_bytes == 2U);
static_assert(hc::RecomputeProjectionTile<Flash, 4U>::lds_bytes == 62464U);
// Admission and the row tiles each STRIX_QPF2K_HC_PROJ_TILE value runs.
static_assert(hc::recompute_projection_admits_wide<Qwen4>() && !hc::recompute_projection_admits_wide<Flash>());
static_assert(hc::recompute_projection_row_tiles<Qwen4>(16U) == 1U && hc::recompute_projection_row_tiles<Qwen4>(32U) == 2U &&
              hc::recompute_projection_row_tiles<Qwen4>(64U) == 4U && hc::recompute_projection_row_tiles<Qwen4>(128U) == 8U);
static_assert(hc::recompute_projection_row_tiles<Flash>(16U) == 1U && hc::recompute_projection_row_tiles<Flash>(32U) == 2U &&
              hc::recompute_projection_row_tiles<Flash>(64U) == 4U && hc::recompute_projection_row_tiles<Flash>(128U) == 4U);
// STRIX_QPF2K_HC_PROJ_TILE resolution: unset = 128 with the exact defaults on, 64 under the baseline /
// STRIX_QPF2K_DEFAULTS=0 / GSQ; a set value is honoured (=64 is the rollback), anything else is the column-block form.
static_assert(hc::recompute_projection_tile_rows(false, 0, true) == 128U &&
              hc::recompute_projection_tile_rows(false, 0, false) == 64U);
static_assert(hc::recompute_projection_tile_rows(true, 64, true) == 64U &&
              hc::recompute_projection_tile_rows(true, 128, false) == 128U &&
              hc::recompute_projection_tile_rows(true, 32, true) == 32U &&
              hc::recompute_projection_tile_rows(true, 16, true) == 16U &&
              hc::recompute_projection_tile_rows(true, 0, true) == 0U &&
              hc::recompute_projection_tile_rows(true, 96, true) == 0U);
// The default runs 128 rows on Qwen4 (rank 256) and the 64-row CTA on rank 320.
static_assert(hc::recompute_projection_row_tiles<Qwen4>(hc::recompute_projection_tile_rows(false, 0, true)) == 8U &&
              hc::recompute_projection_row_tiles<Flash>(hc::recompute_projection_tile_rows(false, 0, true)) == 4U &&
              hc::recompute_projection_row_tiles<Qwen4>(hc::recompute_projection_tile_rows(false, 0, false)) == 4U);
static_assert(hc::recompute_projection_blocks(1U, 8U) == 1U && hc::recompute_projection_blocks(128U, 8U) == 1U &&
              hc::recompute_projection_blocks(129U, 8U) == 2U && hc::recompute_projection_blocks(32768U, 8U) == 256U &&
              hc::recompute_projection_blocks(32768U, 4U) == 512U && hc::recompute_projection_blocks(1090U, 4U) == 18U);

enum class Mutation {
    none,
    row_tile_mod,       // rt = wave % RT: two waves of a row tile collide, a tile of outputs is never formed
    short_weights,      // the last weight vector of each thread is not staged
    slot_no_q,          // slot = wave * 4 + rq: rows per lane ignored
    no_clamp,           // row loads not clamped to count - 1
    grid_from_request,  // blocks = ceil(count / 128) while the 64-row CTA runs
    swap_halves,        // K halves h = 1, 0
    tree_skip_4,        // xor tree without the partner-4 step
};

// The kernel's thread / wave map for a tile.
template <class Tile>
struct Map {
    unsigned tid, lane, wave, sub, rq, slot, rt, cw;
    Map(unsigned t, Mutation m) : tid(t), lane(t % 32U), wave(t / 32U), sub(lane % 8U), rq(lane / 8U) {
        slot = m == Mutation::slot_no_q ? wave * 4U + rq : (wave * 4U + rq) * Tile::rows_per_lane;
        rt = m == Mutation::row_tile_mod ? wave % (Tile::rows / 16U) : wave / Tile::waves_per_row_tile;
        cw = wave % Tile::waves_per_row_tile;
    }
};

unsigned load_row(unsigned base, unsigned r, unsigned count, Mutation m) {
    const unsigned row = base + r;
    return m == Mutation::no_clamp ? row : (row < count - 1U ? row : count - 1U);
}

// ---- index model, every row count ----------------------------------------------------------------------------------
// One block's staged rows (source row of each staged slot), checked against the WMMA operand rows and the epilogue.
template <class G, unsigned RT>
bool index_model(unsigned count, Mutation m) {
    using Tile = hc::RecomputeProjectionTile<G, RT>;
    constexpr unsigned T = Tile::threads, R = Tile::rows, Q = Tile::rows_per_lane, CT = Tile::column_tiles;
    const unsigned blocks = m == Mutation::grid_from_request ? (count + 127U) / 128U
                                                             : hc::recompute_projection_blocks(count, RT);
    std::vector<unsigned> out_writes(std::size_t{count} * G::rank, 0U), inj_writes(std::size_t{count} * G::streams, 0U);
    std::vector<int> staged(std::size_t{R} * 32U), inv(std::size_t{R} * G::streams);
    bool ok = true;
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned base = b * R;
        std::fill(staged.begin(), staged.end(), -1);
        std::fill(inv.begin(), inv.end(), -1);
        // Inverses: tid < R * streams loads row min(base + tid / streams, count - 1), stream tid % streams.
        for (unsigned tid = 0; tid < T; ++tid)
            if (tid < R * G::streams) {
                if (inv[tid] != -1) ok = false;
                inv[tid] = static_cast<int>(load_row(base, tid / G::streams, count, m));
            }
        // Row staging of one stage (every stage writes the same slots): thread (wave, rq, sub) stages rows slot + i,
        // halves 4 sub .. + 3, from row min(base + slot + i, count - 1).
        for (unsigned tid = 0; tid < T; ++tid) {
            const Map<Tile> t(tid, m);
            for (unsigned i = 0; i < Q; ++i) {
                const unsigned src = load_row(base, t.slot + i, count, m);
                if (src >= count) ok = false;  // an unclamped load past the last row
                if (t.slot + i >= R) { ok = false; continue; }
                for (unsigned j = 0; j < 4U; ++j) {
                    int& cell = staged[std::size_t{t.slot + i} * 32U + 4U * t.sub + j];
                    if (cell != -1) ok = false;
                    cell = static_cast<int>(src);
                }
                // The inverse the thread multiplies by is its staged row's.
                if (inv[std::size_t{t.slot + i} * G::streams] != static_cast<int>(src)) ok = false;
            }
        }
        for (const int cell : staged)
            if (cell == -1) ok = false;
        // Epilogue: lane holds column N = lane % 16 and rows M = 2 e + lane / 16 of the wave's row tile; the WMMA's
        // A row M is staged row 16 rt + M, its B column N is weight column 16 (cw CT + c) + N.
        for (unsigned wave = 0; wave < Tile::waves; ++wave)
            for (unsigned lane = 0; lane < 32U; ++lane) {
                const Map<Tile> t(wave * 32U + lane, m);
                for (unsigned c = 0; c < CT; ++c)
                    for (unsigned e = 0; e < 8U; ++e) {
                        const unsigned M = 2U * e + lane / 16U, N = lane % 16U;
                        const unsigned r = base + 16U * t.rt + M, col = 16U * (t.cw * CT + c) + N;
                        if (r >= count) continue;
                        if (staged[std::size_t{16U * t.rt + M} * 32U] != static_cast<int>(r)) ok = false;
                        ++out_writes[std::size_t{r} * G::rank + col];
                    }
            }
        // Injection: the sub == 0 lane of each 8-lane group stores rows base + slot + i < count.
        for (unsigned tid = 0; tid < T; ++tid) {
            const Map<Tile> t(tid, m);
            if (t.sub != 0U) continue;
            for (unsigned i = 0; i < Q; ++i)
                if (base + t.slot + i < count) {
                    if (t.slot + i >= R || staged[std::size_t{t.slot + i} * 32U] != static_cast<int>(base + t.slot + i))
                        ok = false;
                    for (unsigned cb = 0; cb < G::streams; ++cb) ++inj_writes[std::size_t{base + t.slot + i} * G::streams + cb];
                }
        }
    }
    for (const unsigned w : out_writes)
        if (w != 1U) ok = false;
    for (const unsigned w : inj_writes)
        if (w != 1U) ok = false;
    return ok;
}

// The weight stage: thread tid stages vectors g = n T + tid, n < NB, from pack vector weight_vector(g, stage) into
// LDS column g / 4, word g % 4. Every cell once, from the split-column projection's pack address.
template <class G, unsigned RT>
bool weight_model(Mutation m) {
    using Tile = hc::RecomputeProjectionTile<G, RT>;
    constexpr unsigned T = Tile::threads, NB = Tile::weight_vectors_per_thread;
    const unsigned nb = m == Mutation::short_weights ? NB - 1U : NB;
    bool ok = true;
    std::vector<unsigned> cells(std::size_t{G::rank} * 4U);
    for (unsigned stage = 0; stage < G::stages; ++stage) {
        std::fill(cells.begin(), cells.end(), 0U);
        for (unsigned tid = 0; tid < T; ++tid)
            for (unsigned n = 0; n < nb; ++n) {
                const unsigned g = n * T + tid, column = g / 4U, word = g % 4U;
                if (column >= G::rank) { ok = false; continue; }
                ++cells[std::size_t{column} * 4U + word];
                const std::uint64_t packed_half =
                    ((std::uint64_t{column / 64U} * G::stages + stage) * 64U + column % 64U) * 32U + word * 8U;
                if (Tile::weight_vector(g, stage) * 8U != packed_half) ok = false;
            }
        for (const unsigned c : cells)
            if (c != 1U) ok = false;
    }
    return ok;
}

// One barrier per stage over `buffers` stage buffers: a wave writes stage s into buffer s % buffers before barrier s
// and reads it after. A wave past barrier s writes stage s + 1 while a slower wave may still read stage s (it has
// not reached barrier s + 1), so the schedule is race free iff consecutive stages never share a buffer.
bool schedule_race_free(unsigned buffers) {
    for (unsigned s = 0; s < 8U; ++s)
        if ((s + 1U) % buffers == s % buffers) return false;
    return true;
}

// ---- arithmetic emulation ------------------------------------------------------------------------------------------
std::uint16_t to_half(float f) {
    const std::uint32_t x = std::bit_cast<std::uint32_t>(f);
    const std::uint32_t sign = (x >> 16U) & 0x8000U;
    const std::uint32_t ax = x & 0x7fffffffU;
    if (ax >= 0x7f800000U) return static_cast<std::uint16_t>(sign | 0x7c00U | (ax > 0x7f800000U ? 0x200U : 0U));
    if (ax >= 0x477ff000U) return static_cast<std::uint16_t>(sign | 0x7c00U);  // rounds to infinity
    if (ax < 0x38800000U) {                                                     // subnormal half or zero
        const float scaled = std::bit_cast<float>(ax) * 16777216.0F;           // 2^24: exact
        return static_cast<std::uint16_t>(sign | static_cast<std::uint32_t>(std::nearbyint(scaled)));
    }
    std::uint32_t mant = ax + 0xc8000000U;  // rebias exponent 127 -> 15 (in place)
    mant += 0x0fffU + ((mant >> 13U) & 1U);
    return static_cast<std::uint16_t>(sign | (mant >> 13U));
}
float from_half(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t{h} & 0x8000U) << 16U, e = (h >> 10U) & 0x1fU, mant = h & 0x3ffU;
    if (e == 0U) return std::bit_cast<float>(sign) + (sign ? -1.0F : 1.0F) * static_cast<float>(mant) * 5.9604645e-08F;
    if (e == 31U) return std::bit_cast<float>(sign | 0x7f800000U | (mant << 13U));
    return std::bit_cast<float>(sign | ((e + 112U) << 23U) | (mant << 13U));
}
float from_bf16(std::uint16_t b) { return std::bit_cast<float>(std::uint32_t{b} << 16U); }
float sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }

template <class G>
struct Problem {
    unsigned count;
    std::vector<std::uint16_t> input;  // count x width BF16
    std::vector<float> inverse;        // count x streams
    std::vector<float> norm;           // width
    std::vector<float> inject;         // streams x width
    std::vector<std::uint16_t> pack;   // FP16, the split-column pack (rank x width halves)
};

template <class G>
Problem<G> make_problem(unsigned count, std::uint32_t seed) {
    Problem<G> p{count, {}, {}, {}, {}, {}};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F), pos(0.25F, 2.0F);
    p.input.resize(std::size_t{count} * G::width);
    for (auto& v : p.input) v = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(u(rng) * 3.0F) >> 16U);
    p.inverse.resize(std::size_t{count} * G::streams);
    for (auto& v : p.inverse) v = pos(rng);
    p.norm.resize(G::width);
    for (auto& v : p.norm) v = pos(rng);
    p.inject.resize(std::size_t{G::streams} * G::width);
    for (auto& v : p.inject) v = u(rng) * 0.05F;
    p.pack.resize(std::size_t{G::rank} * G::width);
    for (unsigned column = 0; column < G::rank; ++column)
        for (unsigned stage = 0; stage < G::stages; ++stage)
            for (unsigned k = 0; k < 32U; ++k)
                p.pack[((std::size_t{column / 64U} * G::stages + stage) * 64U + column % 64U) * 32U + k] =
                    to_half(u(rng) * 0.1F);
    return p;
}

struct Outputs {
    std::vector<std::uint32_t> normalized;  // count x rank FP32 low bits
    std::vector<std::uint16_t> low16;       // count x rank
    std::vector<std::uint32_t> injection;   // count x streams FP32 bits
    std::vector<unsigned char> written;     // count x rank
};

// n = (inverse * x) * w: the kernel's qpf2k_mul(qpf2k_mul(inverse, stream), weight), one rounding per multiply.
template <class G>
float normalized_value(const Problem<G>& p, unsigned row, unsigned k) {
    const float x = from_bf16(p.input[std::size_t{row} * G::width + k]);
    const float a = p.inverse[std::size_t{row} * G::streams + k / G::hidden] * x;
    return a * p.norm[k];
}

// Per-row reference: per (row, column) the stages ascend, h = 0, 1, k ascending inside each K16 half; per row and
// stream eight lane partials (k = 32 stage + 4 sub + j, fmaf, stages ascending), then the xor tree over sub.
template <class G>
Outputs reference(const Problem<G>& p) {
    Outputs o{std::vector<std::uint32_t>(std::size_t{p.count} * G::rank), std::vector<std::uint16_t>(std::size_t{p.count} * G::rank),
              std::vector<std::uint32_t>(std::size_t{p.count} * G::streams), {}};
    const float divisor = static_cast<float>(G::streams);
    std::vector<std::uint16_t> a(G::width);
    for (unsigned r = 0; r < p.count; ++r) {
        for (unsigned k = 0; k < G::width; ++k) a[k] = to_half(normalized_value(p, r, k));
        for (unsigned col = 0; col < G::rank; ++col) {
            float acc = 0.0F;
            for (unsigned stage = 0; stage < G::stages; ++stage)
                for (unsigned h = 0; h < 2U; ++h)
                    for (unsigned k = 0; k < 16U; ++k) {
                        const unsigned kk = 16U * h + k;
                        const float b = from_half(p.pack[((std::size_t{col / 64U} * G::stages + stage) * 64U + col % 64U) * 32U + kk]);
                        acc = acc + from_half(a[32U * stage + kk]) * b;
                    }
            const float scaled = acc / divisor, low = scaled * sigmoid(scaled);
            o.normalized[std::size_t{r} * G::rank + col] = std::bit_cast<std::uint32_t>(low);
            o.low16[std::size_t{r} * G::rank + col] = to_half(low);
        }
        for (unsigned cb = 0; cb < G::streams; ++cb) {
            float part[8];
            for (unsigned sub = 0; sub < 8U; ++sub) {
                float v = 0.0F;
                for (unsigned stage = 0; stage < G::stages; ++stage)
                    for (unsigned j = 0; j < 4U; ++j) {
                        const unsigned k = 32U * stage + 4U * sub + j;
                        v = std::fma(normalized_value(p, r, k), p.inject[std::size_t{cb} * G::width + k], v);
                    }
                part[sub] = v;
            }
            const float v = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
            o.injection[std::size_t{r} * G::streams + cb] = std::bit_cast<std::uint32_t>(2.0F * sigmoid(v / divisor));
        }
    }
    return o;
}

// The kernel's operand flow for tile RT: per block, per stage, the rows and weights staged by the thread map into
// LDS images, each wave's accumulators fed from the staged rows / columns its fragments read, the injection partials
// per lane, the xor tree per 8-lane group, and the epilogue's stores.
template <class G, unsigned RT>
Outputs emulate(const Problem<G>& p, Mutation m) {
    using Tile = hc::RecomputeProjectionTile<G, RT>;
    constexpr unsigned T = Tile::threads, R = Tile::rows, Q = Tile::rows_per_lane, CT = Tile::column_tiles,
                       NB = Tile::weight_vectors_per_thread, P = G::stage_pitch;
    const unsigned count = p.count;
    Outputs o{std::vector<std::uint32_t>(std::size_t{count} * G::rank), std::vector<std::uint16_t>(std::size_t{count} * G::rank),
              std::vector<std::uint32_t>(std::size_t{count} * G::streams), std::vector<unsigned char>(std::size_t{count} * G::rank)};
    const float divisor = static_cast<float>(G::streams);
    const unsigned blocks = m == Mutation::grid_from_request ? (count + 127U) / 128U : hc::recompute_projection_blocks(count, RT);
    std::vector<std::uint16_t> as(std::size_t{R} * P), bs(std::size_t{G::rank} * P);
    std::vector<float> acc(std::size_t{T} * CT * 8U), injection(std::size_t{T} * Q * G::streams);
    const unsigned nb = m == Mutation::short_weights ? NB - 1U : NB;
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned base = b * R;
        std::fill(acc.begin(), acc.end(), 0.0F);
        std::fill(injection.begin(), injection.end(), 0.0F);
        for (unsigned stage = 0; stage < G::stages; ++stage) {
            std::fill(as.begin(), as.end(), std::uint16_t{0x7e00U});  // NaN poison: an unstaged cell shows
            std::fill(bs.begin(), bs.end(), std::uint16_t{0x7e00U});
            for (unsigned tid = 0; tid < T; ++tid) {
                const Map<Tile> t(tid, m);
                for (unsigned i = 0; i < Q; ++i) {
                    unsigned src = load_row(base, t.slot + i, count, m);
                    if (src >= count) src = count - 1U;  // the model reads in bounds; index_model flags the load
                    if (t.slot + i >= R) continue;
                    for (unsigned j = 0; j < 4U; ++j) {
                        const unsigned k = 32U * stage + 4U * t.sub + j;
                        const float n = normalized_value(p, src, k);
                        as[std::size_t{t.slot + i} * P + 4U * t.sub + j] = to_half(n);
                        for (unsigned cb = 0; cb < G::streams; ++cb) {
                            float& v = injection[(std::size_t{tid} * Q + i) * G::streams + cb];
                            v = std::fma(n, p.inject[std::size_t{cb} * G::width + k], v);
                        }
                    }
                }
                for (unsigned n = 0; n < nb; ++n) {
                    const unsigned g = n * T + tid;
                    const std::uint64_t v = Tile::weight_vector(g, stage);
                    for (unsigned h = 0; h < 8U; ++h)
                        bs[std::size_t{g / 4U} * P + (g % 4U) * 8U + h] = p.pack[v * 8U + h];
                }
            }
            for (unsigned tid = 0; tid < T; ++tid) {
                const Map<Tile> t(tid, m);
                for (unsigned hh = 0; hh < 2U; ++hh) {
                    const unsigned h = m == Mutation::swap_halves ? 1U - hh : hh;
                    for (unsigned c = 0; c < CT; ++c)
                        for (unsigned e = 0; e < 8U; ++e) {
                            const unsigned M = 2U * e + t.lane / 16U, N = t.lane % 16U;
                            const std::uint16_t* arow = &as[std::size_t{16U * t.rt + M} * P + 16U * h];
                            const std::uint16_t* bcol = &bs[std::size_t{16U * (t.cw * CT + c) + N} * P + 16U * h];
                            float& a = acc[(std::size_t{tid} * CT + c) * 8U + e];
                            for (unsigned k = 0; k < 16U; ++k) a = a + from_half(arow[k]) * from_half(bcol[k]);
                        }
                }
            }
        }
        for (unsigned tid = 0; tid < T; ++tid) {
            const Map<Tile> t(tid, m);
            for (unsigned c = 0; c < CT; ++c)
                for (unsigned e = 0; e < 8U; ++e) {
                    const unsigned r = base + 16U * t.rt + 2U * e + t.lane / 16U, col = 16U * (t.cw * CT + c) + t.lane % 16U;
                    if (r >= count) continue;
                    const float scaled = acc[(std::size_t{tid} * CT + c) * 8U + e] / divisor, low = scaled * sigmoid(scaled);
                    o.normalized[std::size_t{r} * G::rank + col] = std::bit_cast<std::uint32_t>(low);
                    o.low16[std::size_t{r} * G::rank + col] = to_half(low);
                    ++o.written[std::size_t{r} * G::rank + col];
                }
            if (t.sub != 0U) continue;
            const unsigned group = tid - t.sub;
            for (unsigned i = 0; i < Q; ++i)
                for (unsigned cb = 0; cb < G::streams; ++cb) {
                    const auto part = [&](unsigned s) { return injection[(std::size_t{group + s} * Q + i) * G::streams + cb]; };
                    // Lane-wise xor tree: v += partner(1), v += partner(2), v += partner(4), read at sub 0.
                    float v1[8], v2[8];
                    for (unsigned s = 0; s < 8U; ++s) v1[s] = part(s) + part(s ^ 1U);
                    for (unsigned s = 0; s < 8U; ++s) v2[s] = v1[s] + v1[s ^ 2U];
                    const float v = m == Mutation::tree_skip_4 ? v2[0] : v2[0] + v2[4];
                    if (base + t.slot + i < count)
                        o.injection[std::size_t{base + t.slot + i} * G::streams + cb] = std::bit_cast<std::uint32_t>(2.0F * sigmoid(v / divisor));
                }
        }
    }
    return o;
}

bool same(const Outputs& a, const Outputs& ref) {
    if (a.normalized != ref.normalized || a.low16 != ref.low16 || a.injection != ref.injection) return false;
    for (const unsigned char w : a.written)
        if (w != 1U) return false;
    return true;
}

template <class G, unsigned RT>
bool arithmetic(const Problem<G>& p, const Outputs& ref, Mutation m = Mutation::none) {
    return same(emulate<G, RT>(p, m), ref);
}

}  // namespace

int main() {
    // Index model: every row count 1..1090, every admitted tile, both geometries.
    for (unsigned count = 1U; count <= 1090U; ++count) {
        bool ok = index_model<Qwen4, 1U>(count, Mutation::none) && index_model<Qwen4, 2U>(count, Mutation::none) &&
                  index_model<Qwen4, 4U>(count, Mutation::none) && index_model<Qwen4, 8U>(count, Mutation::none) &&
                  index_model<Flash, 1U>(count, Mutation::none) && index_model<Flash, 2U>(count, Mutation::none) &&
                  index_model<Flash, 4U>(count, Mutation::none);
        if (!ok) {
            std::fprintf(stderr, "index model failed at count %u\n", count);
            expect(false, "index model: every output / injection once, from its own row");
            break;
        }
    }
    expect(weight_model<Qwen4, 8U>(Mutation::none) && weight_model<Qwen4, 4U>(Mutation::none) &&
               weight_model<Qwen4, 1U>(Mutation::none) && weight_model<Flash, 4U>(Mutation::none) &&
               weight_model<Flash, 2U>(Mutation::none),
           "weight stage: every cell once, split-column pack addresses");
    expect(schedule_race_free(2U), "two stage buffers, one barrier per stage: race free");

    // Arithmetic: rank 128 (admits 128 rows: CT 4 per wave) and rank 320 (falls back to 64), hidden 256.
    using Toy = hc::WideGeometry<256U, 4U, 128U>;
    using Toy320 = hc::WideGeometry<256U, 4U, 320U>;
    static_assert(hc::recompute_projection_admits_wide<Toy>() && !hc::recompute_projection_admits_wide<Toy320>());
    static_assert(hc::RecomputeProjectionTile<Toy, 8U>::column_tiles == hc::RecomputeProjectionTile<Toy, 4U>::column_tiles);
    const unsigned counts[] = {1U, 2U, 15U, 16U, 17U, 63U, 64U, 65U, 127U, 128U, 129U, 200U, 255U, 256U, 257U, 1089U, 1090U};
    for (const unsigned count : counts) {
        const auto p = make_problem<Toy>(count, 0x51ed0000U + count);
        const auto ref = reference(p);
        if (!arithmetic<Toy, 8U>(p, ref) || !arithmetic<Toy, 4U>(p, ref)) {
            std::fprintf(stderr, "arithmetic 128 / 64 rows differs at count %u\n", count);
            expect(false, "arithmetic: 128- and 64-row CTAs match the per-row reference");
        }
        if (count <= 257U && (!arithmetic<Toy, 2U>(p, ref) || !arithmetic<Toy, 1U>(p, ref))) {
            std::fprintf(stderr, "arithmetic 32 / 16 rows differs at count %u\n", count);
            expect(false, "arithmetic: 32- and 16-row CTAs match the per-row reference");
        }
    }
    for (const unsigned count : {1U, 65U, 129U, 300U}) {
        const auto p = make_problem<Toy320>(count, 0x320U + count);
        const auto ref = reference(p);
        constexpr unsigned rt = hc::recompute_projection_row_tiles<Toy320>(128U);
        expect(rt == 4U && arithmetic<Toy320, rt>(p, ref), "arithmetic: rank 320 at 128 requested runs 64 rows, exact");
    }

    // Negative controls: each sabotage is rejected by the check that guards it.
    {
        bool caught = false;
        for (unsigned count = 1U; count <= 300U && !caught; ++count) caught = !index_model<Qwen4, 8U>(count, Mutation::row_tile_mod);
        expect(caught, "negative: wave-to-row-tile collision rejected");
        caught = false;
        for (unsigned count = 1U; count <= 300U && !caught; ++count) caught = !index_model<Qwen4, 8U>(count, Mutation::slot_no_q);
        expect(caught, "negative: slot without rows per lane rejected");
        caught = false;
        for (unsigned count = 1U; count <= 300U && !caught; ++count) caught = !index_model<Qwen4, 8U>(count, Mutation::no_clamp);
        expect(caught, "negative: unclamped row load rejected");
        caught = false;
        for (unsigned count = 1U; count <= 300U && !caught; ++count) caught = !index_model<Flash, 4U>(count, Mutation::grid_from_request);
        expect(caught, "negative: grid sized from the requested 128 rows on the 64-row fallback rejected");
        expect(!weight_model<Qwen4, 8U>(Mutation::short_weights), "negative: dropped weight vector rejected");
        expect(!schedule_race_free(1U), "negative: single stage buffer with one barrier rejected");
        const auto p = make_problem<Toy>(129U, 7U);
        const auto ref = reference(p);
        expect(!arithmetic<Toy, 8U>(p, ref, Mutation::short_weights), "negative: dropped weight vector changes bits");
        expect(!arithmetic<Toy, 8U>(p, ref, Mutation::swap_halves), "negative: K halves swapped change bits");
        expect(!arithmetic<Toy, 8U>(p, ref, Mutation::tree_skip_4), "negative: xor tree step dropped changes bits");
        expect(!arithmetic<Toy, 8U>(p, ref, Mutation::row_tile_mod), "negative: row tile collision changes bits");
        expect(!arithmetic<Toy, 8U>(p, ref, Mutation::slot_no_q), "negative: slot without rows per lane changes bits");
        const auto p300 = make_problem<Toy320>(300U, 9U);
        expect(!arithmetic<Toy320, 4U>(p300, reference(p300), Mutation::grid_from_request),
               "negative: 128-row grid on the 64-row CTA leaves rows unwritten");
    }

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("hc projection tile tests passed");
    return 0;
}
