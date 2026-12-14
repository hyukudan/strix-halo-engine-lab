// Host check of the run form of exl3_rot_kernel pass 1 (moe_core/exl3_rot_source.hpp pass1_runs), MSVC / any C++20 host:
//  1. states: for every trellis width 2..8, every output tile column, every run index r and every (wave, lane, j) of the
//     kernel's pass 1, the shared Fragment reader's state (core/trellis_codec.hpp Fragment / Norm: kNL loaded words from
//     word wb of the tile ring, one funnel shift by sh, then alignbit(N[g(r) - 1], N[g(r)], shift(r)) & 0xffff) equals
//     the element decoder decoded() of the replaced form (two ring words, the conditional ring wrap) and the format's
//     reference Format::state, for every 16-bit pattern class: random words, all-ones, all-zeros, alternating, one-hot,
//     on matrices whose edge tiles end the stream (non-zero block offsets ob, b; in != out), so the ring wrap of the
//     first and last tiles is exercised;
//  2. the plan: (wave, lane, j, r) -> (row kk, output n) covers the 128 x 128 block once per block, every run sits in one
//     input tile (b * 8 + wave) and one output tile, and the LDS addresses n * 128 + (kk ^ (n & 31)) are a bijection;
//  3. end to end: the decoded floats (mul1 value, RN16 emulated), the pass-1 tile image and the pass-2 4-bit codes and
//     steps of whole blocks are bitwise those of the element form (host transforms stand in for the lane transforms and
//     are the same function for both forms: what differs is only where the 16-bit states come from and which wave
//     handles a row);
//  4. source tie: the reader formulas modelled here and the kernel's call site are read from the sources (argv[1] or
//     STRIX_SOURCE_DIR), so a drift of either fails this test; an overlay directory with a changed line fails it too;
//  5. negative controls that must fail: no ring wrap, normalizing shift + 1, one word fewer, element-order run deltas,
//     rows kk = wave + 8 r (the element form's rows) against the run's tile, column = lane, output tile + j (not + 2 j).
#include "core/iu4a4_rot.hpp"
#include "core/trellis_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef STRIX_SOURCE_DIR
#define STRIX_SOURCE_DIR "."
#endif

namespace {
namespace tr = strix::core::trellis;
namespace rot = strix::core::iu4a4_rot;
namespace im = strix::core::integer_math;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
}
std::uint32_t fbits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4U);
    return u;
}
float from_bits(std::uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4U);
    return x;
}

// ---- the element form (exl3_rot_source.hpp decoded(), its state before Mul1::value)
std::uint32_t element_state(const std::uint32_t* trellis, unsigned bits, unsigned outputs, unsigned k, unsigned n) {
    const unsigned count = 8U * bits;
    const std::uint32_t* ring = trellis + tr::Format::tile(k / 16U, n / 16U, outputs / 16U, static_cast<int>(bits));
    const unsigned pos = tr::Format::position(k % 16U, n % 16U);
    const unsigned end = (pos + 1U) * bits + 256U * bits, start = end - 16U;
    unsigned ia = start / 32U, ib = (end - 1U) / 32U;
    ia = ia >= count ? ia - count : ia;
    ib = ib >= count ? ib - count : ib;
    const std::uint64_t pair = (static_cast<std::uint64_t>(ring[ia]) << 32U) | ring[ib];
    return static_cast<std::uint32_t>(pair >> ((32U - (end & 31U)) & 31U)) & 65535U;
}

// ---- the shared Fragment reader (core/trellis_codec.hpp Window::delta, Norm, Fragment), modelled with the device
// funnel shift v_alignbit_b32 (hi:lo >> (s & 31), low 32 bits). The formulas are tied to the source text below.
std::uint32_t alignbit(std::uint32_t hi, std::uint32_t lo, unsigned s) {
    return static_cast<std::uint32_t>(((static_cast<std::uint64_t>(hi) << 32U) | lo) >> (s & 31U));
}
enum class Sabotage { none, no_wrap, shift_plus_one, one_word_fewer, element_deltas };
struct Reader {
    int bits;
    Sabotage sab;
    int kWords() const { return bits * 8; }
    int kNL() const { return ((47 + 27 * bits) >> 5) + 2 - (sab == Sabotage::one_word_fewer ? 1 : 0); }
    int delta(int r) const { return sab == Sabotage::element_deltas ? r : 8 * ((r & 7) >> 1) + (r & 1) + 2 * (r >> 3); }
    int e(int r) const { return 48 + delta(r) * bits; }
    int g(int r) const { return (e(r) - 1) >> 5; }
    unsigned shift(int r) const { return static_cast<unsigned>((32 - (e(r) & 31)) & 31); }
    // Fragment(column): wb, sh; word(i) = (wb + i) % kWords.
    void run(const std::uint32_t* tile, std::size_t tile_room, int column, std::uint32_t (&states)[16]) const {
        const int base = 32 * (column & 7) + 4 * (column >> 3);
        const int S = (base + 1) * bits - 16 + 256 * bits - 32;
        const int d = S & 31;
        const int wb = (S >> 5) - (d == 0 ? 1 : 0);
        unsigned sh = static_cast<unsigned>((32 - d) & 31);
        if (sab == Sabotage::shift_plus_one) sh = (sh + 1U) & 31U;
        std::uint32_t raw[16] = {}, nrm[16] = {};
        for (int i = 0; i < kNL(); ++i) {
            const int w = sab == Sabotage::no_wrap ? wb + i : (wb + i) % kWords();
            raw[i] = static_cast<std::size_t>(w) < tile_room ? tile[w] : 0xdeadbeefU;  // past the stream: poison
        }
        for (int i = 0; i + 1 < kNL(); ++i) nrm[i] = alignbit(raw[i], raw[i + 1], sh);
        for (int r = 0; r < 16; ++r) {
            const int gr = g(r);
            // a state past the loaded words reads a zero register (the sabotaged short window)
            const std::uint32_t lo = gr < kNL() - 1 ? nrm[gr] : 0U;
            states[r] = alignbit(nrm[gr - 1], lo, shift(r)) & 65535U;
        }
    }
};

// ---- the kernel's pass-1 plan (pass1_runs; tied to the source below)
enum class Plan { kernel, element_rows, column_is_lane, tile_plus_j };
struct RunPlace {
    std::size_t tile_k, tile_n;  // input tile, output tile of the run
    int column;                  // tile column (Fragment's column)
};
RunPlace run_place(Plan p, unsigned ob, unsigned b, unsigned wave, unsigned lane, unsigned j) {
    RunPlace rp{};
    rp.tile_k = b * 8U + wave;
    rp.tile_n = p == Plan::tile_plus_j ? ob * 8U + lane / 16U + j : ob * 8U + lane / 16U + 2U * j;
    rp.column = static_cast<int>(p == Plan::column_is_lane ? lane : lane % 16U);
    return rp;
}
unsigned row_of(Plan p, unsigned wave, unsigned r) { return p == Plan::element_rows ? wave + 8U * r : 16U * wave + r; }

// ---- mul1 value (Mul1::value: RN16(fmaf(1024 + bytesum(s * M), F16(kScale), F16(kBias))) widened), host RN16
float half_to_float(std::uint16_t h) {
    const std::uint32_t s = static_cast<std::uint32_t>(h >> 15U) << 31U, e = (h >> 10U) & 31U, m = h & 1023U;
    if (e == 0U) return (h >> 15U ? -1.0F : 1.0F) * std::ldexp(static_cast<float>(m), -24);
    if (e == 31U) return from_bits(s | 0x7f800000U | (m << 13U));
    return from_bits(s | ((e + 112U) << 23U) | (m << 13U));
}
std::uint16_t float_to_half_rn(float f) {  // round to nearest even, normal / subnormal / overflow
    const std::uint32_t u = fbits(f), sign = (u >> 16U) & 0x8000U;
    const float a = std::fabs(f);
    if (!(a < 65520.0F)) return static_cast<std::uint16_t>(sign | (a != a ? 0x7e00U : 0x7c00U));
    if (a < 6.103515625e-05F) {  // subnormal half: multiples of 2^-24
        const float q = a * 16777216.0F;
        const float r = std::nearbyint(q);  // default rounding mode: nearest even
        return static_cast<std::uint16_t>(sign | static_cast<std::uint32_t>(r));
    }
    const std::uint32_t au = fbits(a);
    std::uint32_t mant = au & 0x7fffffU, exp = (au >> 23U) - 112U;
    const std::uint32_t rest = mant & 0x1fffU;
    mant >>= 13U;
    if (rest > 0x1000U || (rest == 0x1000U && (mant & 1U))) {
        if (++mant == 1024U) {
            mant = 0;
            ++exp;
        }
    }
    return static_cast<std::uint16_t>(sign | (exp << 10U) | mant);
}
float mul1_value(std::uint32_t state) {
    const unsigned sum = tr::Mul1Constants::state_sum(state);
    return half_to_float(float_to_half_rn(std::fma(static_cast<float>(1024U + sum), half_to_float(tr::Mul1Constants::kScale),
                                                   half_to_float(tr::Mul1Constants::kBias))));
}

struct Mat {
    unsigned in, out, bits;
    std::vector<std::uint32_t> trellis;
};
enum class Fill { random, ones, zeros, alternating, onehot };
Mat make(unsigned in, unsigned out, unsigned bits, Fill f, std::mt19937& rng) {
    Mat m{in, out, bits, std::vector<std::uint32_t>(std::size_t{in / 16U} * (out / 16U) * 8U * bits)};
    for (std::size_t i = 0; i < m.trellis.size(); ++i) {
        switch (f) {
            case Fill::random: m.trellis[i] = static_cast<std::uint32_t>(rng()); break;
            case Fill::ones: m.trellis[i] = 0xffffffffU; break;
            case Fill::zeros: m.trellis[i] = 0U; break;
            case Fill::alternating: m.trellis[i] = (i & 1U) ? 0xaaaaaaaaU : 0x55555555U; break;
            case Fill::onehot: m.trellis[i] = 1U << (rng() % 32U); break;
        }
    }
    return m;
}

// Run states of one (block, wave, lane, j) through the plan; returns false on a mismatch against both references.
// mismatches counts (kk, n) positions whose state differs from element_state / Format::state.
std::size_t compare_block(const Mat& m, unsigned ob, unsigned b, const Reader& rd, Plan plan, std::size_t* checked = nullptr) {
    std::size_t bad = 0;
    for (unsigned wave = 0; wave < 8U; ++wave)
        for (unsigned lane = 0; lane < 32U; ++lane)
            for (unsigned j = 0; j < 4U; ++j) {
                const RunPlace rp = run_place(plan, ob, b, wave, lane, j);
                const std::size_t off = tr::Format::tile(rp.tile_k, rp.tile_n, m.out / 16U, static_cast<int>(m.bits));
                const std::size_t room = off < m.trellis.size() ? m.trellis.size() - off : 0U;
                std::uint32_t st[16];
                if (room == 0U) {
                    ++bad;
                    continue;
                }
                rd.run(m.trellis.data() + off, room, rp.column, st);
                const unsigned n = ob * 128U + lane + 32U * j;
                for (unsigned r = 0; r < 16U; ++r) {
                    const unsigned k = b * 128U + row_of(plan, wave, r);
                    const std::uint32_t ref = element_state(m.trellis.data(), m.bits, m.out, k, n);
                    const std::uint32_t fmt = tr::Format::state(m.trellis.data() + tr::Format::tile(k / 16U, n / 16U, m.out / 16U, static_cast<int>(m.bits)),
                                                                static_cast<int>(m.bits), tr::Format::position(k % 16U, n % 16U));
                    if (ref != fmt) ++bad;  // the two references must agree as well
                    if (st[r] != ref || mul1_value(st[r]) != mul1_value(ref)) ++bad;
                    if (checked) ++*checked;
                }
            }
    return bad;
}

// Whole block, both forms: tile image [n][kk] (pass 1) then codes + steps (pass 2), host transforms.
struct BlockOut {
    std::vector<std::uint32_t> tile;  // [n * 128 + (kk ^ (n & 31))] float bits
    std::vector<std::uint8_t> codes;  // packed nibbles, rot::pack_byte over a 128 x 128 image
    std::vector<std::uint32_t> steps;
};
BlockOut block_codes(const Mat& m, unsigned ob, unsigned b, const std::vector<float>& svh, const std::vector<float>& suh, bool runs) {
    BlockOut o{std::vector<std::uint32_t>(128U * 128U, 0xffffffffU), std::vector<std::uint8_t>(128U * 128U / 2U, 0U), std::vector<std::uint32_t>(128U)};
    const Reader rd{static_cast<int>(m.bits), Sabotage::none};
    float rows[128][128];  // [kk][n] decoded values
    if (runs) {
        for (unsigned wave = 0; wave < 8U; ++wave)
            for (unsigned lane = 0; lane < 32U; ++lane)
                for (unsigned j = 0; j < 4U; ++j) {
                    const RunPlace rp = run_place(Plan::kernel, ob, b, wave, lane, j);
                    const std::size_t off = tr::Format::tile(rp.tile_k, rp.tile_n, m.out / 16U, static_cast<int>(m.bits));
                    std::uint32_t st[16];
                    rd.run(m.trellis.data() + off, m.trellis.size() - off, rp.column, st);
                    for (unsigned r = 0; r < 16U; ++r) rows[row_of(Plan::kernel, wave, r)][lane + 32U * j] = mul1_value(st[r]);
                }
    } else {
        for (unsigned kk = 0; kk < 128U; ++kk)
            for (unsigned n = 0; n < 128U; ++n) rows[kk][n] = mul1_value(element_state(m.trellis.data(), m.bits, m.out, b * 128U + kk, ob * 128U + n));
    }
    for (unsigned kk = 0; kk < 128U; ++kk) {
        float v[128];
        for (unsigned n = 0; n < 128U; ++n) v[n] = rows[kk][n];
        strix::core::a4_tiles::fwht128(v);
        for (unsigned n = 0; n < 128U; ++n) o.tile[n * 128U + (kk ^ (n & 31U))] = fbits(v[n] * svh[n]);
    }
    for (unsigned n = 0; n < 128U; ++n) {
        float v[128];
        for (unsigned kk = 0; kk < 128U; ++kk) v[kk] = from_bits(o.tile[n * 128U + (kk ^ (n & 31U))]);
        strix::core::a4_tiles::fwht128(v);
        for (unsigned kk = 0; kk < 128U; ++kk) v[kk] = v[kk] * suh[kk];
        strix::core::a4_tiles::fwht128(v);
        const float step = rot::weight_step(v, rot::WeightRule::mse_clip);
        o.steps[n] = fbits(step);
        for (unsigned kk = 0; kk < 128U; ++kk) {
            const unsigned nib = static_cast<unsigned>(im::a4_code_f(v[kk], step)) & 15U;
            o.codes[rot::pack_byte(kk, n, 128U)] |= static_cast<std::uint8_t>(nib << ((kk & 1U) * 4U));
        }
    }
    return o;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string src = argc > 1 ? argv[1] : STRIX_SOURCE_DIR;
    std::mt19937 rng(20261214U);

    // 4. source tie (first: a drifted source makes the rest meaningless)
    {
        const std::string codec = read_file(src + "/src/core/trellis_codec.hpp");
        const std::string kern = read_file(src + "/src/moe_core/exl3_rot_source.hpp");
        check(!codec.empty() && !kern.empty(), "sources readable under " + src);
        const char* codec_lines[] = {
            "static constexpr int delta(int r) { return 8 * ((r & 7) >> 1) + (r & 1) + 2 * (r >> 3); }",
            "static constexpr int kNL = ((47 + 27 * Bits) >> 5) + 2;",
            "static constexpr int e(int r) { return 48 + Window<Bits>::delta(r) * Bits; }",
            "static constexpr int g(int r) { return (e(r) - 1) >> 5; }",
            "static constexpr unsigned shift(int r) { return static_cast<unsigned>((32 - (e(r) & 31)) & 31); }",
            "const int base = 32 * (column & 7) + 4 * (column >> 3);",
            "const int S = (base + 1) * Bits - 16 + 256 * Bits - 32;",
            "wb = (S >> 5) - (d == 0 ? 1 : 0);",
            "sh = static_cast<unsigned>((32 - d) & 31);",
            "__device__ __forceinline__ int word(int i) const { return (wb + i) % N::kWords; }",
            "for (int i = 0; i < kNormalized; ++i) nrm[i] = __builtin_amdgcn_alignbit(raw[i], raw[i + 1], sh);",
            "return __builtin_amdgcn_alignbit(nrm[N::g(R) - 1], nrm[N::g(R)], N::shift(R)) & 65535U;",
            "static constexpr int kLoads = N::kNL;",
        };
        for (const char* l : codec_lines) check(codec.find(l) != std::string::npos, std::string("trellis_codec.hpp holds: ") + l);
        const char* kern_lines[] = {
            "const Reader reader(static_cast<int>(lane % 16U));",
            "reader.issue(m.trellis + tr::Format::tile(b * 8U + wave, ob * 8U + lane / 16U + 2U * j, out / 16U, Bits), raw[j]);",
            "for (unsigned j = 0; j < 4U; ++j) reader.normalize(raw[j], nrm[j]);",
            "for (unsigned j = 0; j < 4U; ++j) v[j] = tr::Mul1::value(Reader::template state<R>(nrm[j]));",
            "const unsigned kk = 16U * wave + static_cast<unsigned>(R);",
            "tile[n * 128U + (kk ^ (n & 31U))] = v[j] * scale[j];",
            "(std::make_integer_sequence<int, 16>{});",
            "case 2U: pass1_runs<2>(m, out, ob, b, wave, lane, tile, scale); break;",
            "case 3U: pass1_runs<3>(m, out, ob, b, wave, lane, tile, scale); break;",
            "case 4U: pass1_runs<4>(m, out, ob, b, wave, lane, tile, scale); break;",
            "case 5U: pass1_runs<5>(m, out, ob, b, wave, lane, tile, scale); break;",
            "case 6U: pass1_runs<6>(m, out, ob, b, wave, lane, tile, scale); break;",
            "case 7U: pass1_runs<7>(m, out, ob, b, wave, lane, tile, scale); break;",
            "case 8U: pass1_runs<8>(m, out, ob, b, wave, lane, tile, scale); break;",
            // the element decoder modelled by element_state
            "const unsigned end = (pos + 1U) * bits + 256U * bits, start = end - 16U;",
            "ia = ia >= count ? ia - count : ia;",
            "ib = ib >= count ? ib - count : ib;",
            "const std::uint32_t state = static_cast<std::uint32_t>(pair >> ((32U - (end & 31U)) & 31U)) & 65535U;",
        };
        for (const char* l : kern_lines) check(kern.find(l) != std::string::npos, std::string("exl3_rot_source.hpp holds: ") + l);
    }

    // 2. the plan
    {
        bool cover = true, lds = true, one_tile = true;
        std::vector<unsigned> seen(128U * 128U, 0U), addr(128U * 128U, 0U);
        for (unsigned wave = 0; wave < 8U; ++wave)
            for (unsigned lane = 0; lane < 32U; ++lane)
                for (unsigned j = 0; j < 4U; ++j)
                    for (unsigned r = 0; r < 16U; ++r) {
                        const unsigned kk = row_of(Plan::kernel, wave, r), n = lane + 32U * j;
                        ++seen[kk * 128U + n];
                        ++addr[n * 128U + (kk ^ (n & 31U))];
                        const RunPlace rp = run_place(Plan::kernel, 3U, 5U, wave, lane, j);
                        one_tile = one_tile && rp.tile_k == (5U * 128U + kk) / 16U && rp.tile_n == (3U * 128U + n) / 16U &&
                                   static_cast<unsigned>(rp.column) == n % 16U;
                    }
        for (unsigned i = 0; i < 128U * 128U; ++i) {
            cover = cover && seen[i] == 1U;
            lds = lds && addr[i] == 1U;
        }
        check(cover, "plan covers every (kk, n) of the block once");
        check(lds, "LDS addresses n * 128 + (kk ^ (n & 31)) are a bijection");
        check(one_tile, "each run is one input tile and one output tile, column n % 16");
        // a lane's 16 states of a run are the 16 inputs of its tile column (rows of one wave = one input tile)
        bool rows_tile = true;
        for (unsigned wave = 0; wave < 8U; ++wave)
            for (unsigned r = 0; r < 16U; ++r) rows_tile = rows_tile && row_of(Plan::kernel, wave, r) / 16U == wave && row_of(Plan::kernel, wave, r) % 16U == r;
        check(rows_tile, "wave w's rows are input tile w, run index r = kk % 16");
    }

    // 1. states, every width, shapes with edge tiles and non-zero block offsets
    struct Shape { unsigned in, out; };
    const Shape shapes[] = {{128U, 128U}, {256U, 384U}, {384U, 256U}};
    const Fill fills[] = {Fill::random, Fill::ones, Fill::zeros, Fill::alternating, Fill::onehot};
    std::size_t checked = 0, words_run[9] = {}, words_elem = 0;
    for (unsigned bits = 2; bits <= 8; ++bits) {
        const Reader rd{static_cast<int>(bits), Sabotage::none};
        words_run[bits] = 4U * static_cast<std::size_t>(rd.kNL());
        for (const Shape& s : shapes)
            for (const Fill f : fills) {
                const Mat m = make(s.in, s.out, bits, f, rng);
                for (unsigned ob = 0; ob < s.out / 128U; ++ob)
                    for (unsigned b = 0; b < s.in / 128U; ++b) {
                        const std::size_t bad = compare_block(m, ob, b, rd, Plan::kernel, &checked);
                        check(bad == 0U, "run states == decoded() == Format::state, bits " + std::to_string(bits) + " shape " + std::to_string(s.in) +
                                             "x" + std::to_string(s.out) + " fill " + std::to_string(static_cast<int>(f)) + " block (" +
                                             std::to_string(ob) + "," + std::to_string(b) + ")");
                    }
            }
        // every column of the tile and every r against Format::state directly, in the first and the last tile of the stream
        const Mat m = make(256U, 256U, bits, Fill::random, rng);
        const std::size_t tiles = std::size_t{256U / 16U} * (256U / 16U);
        bool all = true;
        for (std::size_t t : {std::size_t{0}, tiles - 1U})
            for (int column = 0; column < 16; ++column) {
                const std::size_t off = t * 8U * bits;
                std::uint32_t st[16];
                rd.run(m.trellis.data() + off, m.trellis.size() - off, column, st);
                for (unsigned r = 0; r < 16U; ++r)
                    all = all && st[r] == tr::Format::state(m.trellis.data() + off, static_cast<int>(bits), tr::Format::position(r, static_cast<unsigned>(column)));
            }
        check(all, "first / last tile of the stream: every column, every r, bits " + std::to_string(bits));
    }
    words_elem = 2U * 16U * 4U;
    std::printf("run decoder: %zu (kk, n) states checked; loads per lane per row block: element %zu, run", checked, words_elem);
    for (unsigned bits = 2; bits <= 8; ++bits) std::printf(" %u:%zu", bits, words_run[bits]);
    std::printf("\n");

    // 3. end to end: floats, tile image, codes and steps of whole blocks, both forms
    {
        std::size_t blocks = 0;
        for (unsigned bits : {3U, 4U, 2U, 5U, 6U, 7U, 8U}) {
            const Mat m = make(256U, 384U, bits, Fill::random, rng);
            std::uniform_real_distribution<float> u(0.5F, 1.5F);
            for (unsigned ob = 0; ob < 3U; ++ob)
                for (unsigned b = 0; b < 2U; ++b) {
                    if (bits > 4U && (ob + b) % 2U) continue;  // the two MiniMax / GLM widths get every block
                    std::vector<float> svh(128U), suh(128U);
                    for (auto& v : svh) v = half_to_float(float_to_half_rn((rng() & 1U) ? u(rng) : -u(rng)));
                    for (auto& v : suh) v = half_to_float(float_to_half_rn((rng() & 1U) ? u(rng) : -u(rng)));
                    const BlockOut e = block_codes(m, ob, b, svh, suh, false), r = block_codes(m, ob, b, svh, suh, true);
                    check(e.tile == r.tile, "pass-1 tile image bitwise, bits " + std::to_string(bits));
                    check(e.codes == r.codes, "4-bit codes bitwise, bits " + std::to_string(bits));
                    check(e.steps == r.steps, "steps bitwise, bits " + std::to_string(bits));
                    ++blocks;
                }
        }
        std::printf("end to end: %zu blocks, tile / codes / steps bitwise\n", blocks);
    }

    // 5. negative controls (each must be caught at 3 and 4 bits, and in total)
    {
        struct Ctl {
            const char* name;
            Sabotage sab;
            Plan plan;
        };
        const Ctl ctls[] = {
            {"no ring wrap", Sabotage::no_wrap, Plan::kernel},
            {"normalizing shift + 1", Sabotage::shift_plus_one, Plan::kernel},
            {"one loaded word fewer", Sabotage::one_word_fewer, Plan::kernel},
            {"element-order deltas", Sabotage::element_deltas, Plan::kernel},
            {"rows kk = wave + 8 r", Sabotage::none, Plan::element_rows},
            {"column = lane", Sabotage::none, Plan::column_is_lane},
            {"output tile + j", Sabotage::none, Plan::tile_plus_j},
        };
        for (const Ctl& c : ctls) {
            std::size_t caught_total = 0;
            for (unsigned bits = 2; bits <= 8; ++bits) {
                const Mat m = make(256U, 384U, bits, Fill::random, rng);
                const Reader rd{static_cast<int>(bits), c.sab};
                std::size_t bad = 0;
                for (unsigned ob = 0; ob < 3U; ++ob)
                    for (unsigned b = 0; b < 2U; ++b) bad += compare_block(m, ob, b, rd, c.plan);
                caught_total += bad;
                if (bits == 3U || bits == 4U) check(bad > 0U, std::string("negative control caught at ") + std::to_string(bits) + " bits: " + c.name);
            }
            check(caught_total > 0U, std::string("negative control caught: ") + c.name);
            std::printf("control %-24s caught (%zu mismatches)\n", c.name, caught_total);
        }
    }

    if (failures != 0) {
        std::printf("exl3_rot run decoder host tests: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("exl3_rot run decoder host tests: ALL PASS\n");
    return 0;
}
