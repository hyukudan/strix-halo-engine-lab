// Crafted-step oracle of the streamed W4A4 encoder (grouped_iu4a4_csr::hip::enqueue_stream_gguf, stream_codes_kernel):
// every 4-bit code the device writes against the host scalar rule (strix::ggml_dequant Q8_0 rows, the host Q2_K and
// IQ2_XXS rows below in the ggml order, the folds in the host order, a4_tiles::fwht128, integer_math::a4_code_f,
// iu4a4_rot::put_code), byte for byte over the whole layer scratch (poisoned before the launch).
// Random banks almost never reach the boundaries of a4_code_f, so the step table is crafted instead of searched (the
// encoder reads its steps, it never searches them):
//   tie       a step chosen so value / step lands exactly on k + 0.5 or 1..4 ULP either side (k = 0 .. 7, both signs),
//             round robin over (k, offset); the coverage of every (sign, k, offset) is required.
//   special   FLT_MIN, subnormal (smallest, mid, largest), just above FLT_MIN, FLT_MAX, +Inf, +0, -0, NaN, a negative
//             step and 1.0.
//   amax      the production amax step of the block.
// Sources: Q8_0 with crafted blocks (one-hot rows, whose rotation is 128 values of one magnitude so a tie step puts
// the whole block on the boundary; power-of-two scales with small integers; all-zero; NaN and Inf scales) and random
// IQ2_XXS / Q2_K banks (both orders on gate / up and down). The down fold scales experts by 1, 2^-120 (subnormal
// values and steps), 2^100 and a random per-input factor with one +Inf input per block (+-Inf rotated values).
// Exit 1 on any differing code or coverage hole; 77 without a HIP device, after the host rule and its coverage ran
// (an incomplete coverage still exits 1).
#include "strix/hip/legacy_intrinsics.hpp"  // STRIX_HIP_WMMA_IU4 of core/iu4a4_dense.hpp
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "strix/ggml_dequant.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace {
namespace csr = strix::moe_core::grouped_iu4a4_csr;
namespace rot = strix::core::iu4a4_rot;
namespace imath = strix::core::integer_math;
namespace g64 = strix::moe_core::grouped_iu4_g64;
namespace dq = strix::ggml_dequant;
constexpr unsigned H = 512U, I = 256U, E = 4U;
constexpr std::uint32_t kQ8 = 8U, kQ2K = 10U, kIQ2 = 16U;

void ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
std::vector<void*> allocations;  // freed after each case
template <class T> T* upload(const std::vector<T>& v) {
    void* p = nullptr;
    ok(hipMalloc(&p, std::max<std::size_t>(v.size(), 1U) * sizeof(T)), "hipMalloc");
    allocations.push_back(p);
    ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return static_cast<T*>(p);
}
std::uint32_t bits(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4U);
    return u;
}
float from_bits(std::uint32_t u) {
    float f = 0.0F;
    std::memcpy(&f, &u, 4U);
    return f;
}
struct Rng {  // splitmix64
    std::uint64_t s;
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    unsigned below(unsigned n) { return static_cast<unsigned>(next() % n); }
};
void put16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>(v >> 8U);
}
// A finite positive FP16 scale in [2^-13, 2^-9).
std::uint16_t sane_half(Rng& r) { return static_cast<std::uint16_t>(((2U + r.below(4U)) << 10U) | r.below(1024U)); }

std::size_t row_bytes(std::uint32_t type, unsigned width) {
    const auto g = strix::hip_ggml::geometry(type);
    return std::size_t{width / g.elements} * g.bytes;
}
// One stored bank of `rows` rows of `width` values: random bytes with sane FP16 scales; Q8_0 rows also get crafted
// 128-input blocks (four ggml blocks each).
std::vector<std::uint8_t> make_bank(std::uint32_t type, std::size_t rows, unsigned width, Rng& r) {
    const std::size_t rb = row_bytes(type, width);
    std::vector<std::uint8_t> bank(rows * rb);
    for (auto& b : bank) b = static_cast<std::uint8_t>(r.next() & 0xFFU);
    const auto g = strix::hip_ggml::geometry(type);
    const std::size_t blocks = bank.size() / g.bytes;
    for (std::size_t i = 0; i < blocks; ++i) {
        std::uint8_t* x = bank.data() + i * g.bytes;
        if (type == kQ2K) {
            put16(x + 80, sane_half(r));
            put16(x + 82, sane_half(r));
        } else {
            put16(x, sane_half(r));
        }
    }
    if (type != kQ8) return bank;
    for (std::size_t row = 0; row < rows; ++row)
        for (unsigned blk = 0; blk < width / rot::kBlock; ++blk) {
            std::uint8_t* x = bank.data() + row * rb + std::size_t{blk} * 4U * 34U;  // four Q8_0 blocks
            const unsigned kind = r.below(16U);
            if (kind < 6U) continue;  // random
            if (kind < 10U) {         // one-hot: one nonzero q in 128 inputs
                for (unsigned q = 0; q < 4U; ++q) std::memset(x + q * 34U + 2U, 0, 32U);
                const unsigned at = r.below(128U);
                const int q = 1 + static_cast<int>(r.below(127U));
                x[(at / 32U) * 34U + 2U + at % 32U] = static_cast<std::uint8_t>(static_cast<std::int8_t>(r.below(2U) != 0U ? -q : q));
            } else if (kind < 12U) {  // power-of-two scale, small integers
                for (unsigned q = 0; q < 4U; ++q) {
                    put16(x + q * 34U, static_cast<std::uint16_t>((5U + r.below(6U)) << 10U));
                    for (unsigned i = 0; i < 32U; ++i)
                        x[q * 34U + 2U + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(r.below(7U)) - 3));
                }
            } else if (kind == 12U) {  // all zero
                for (unsigned q = 0; q < 4U; ++q) std::memset(x + q * 34U + 2U, 0, 32U);
            } else if (kind == 13U) {  // a NaN scale
                put16(x + r.below(4U) * 34U, 0x7E00U);
            } else if (kind == 14U) {  // an Inf scale (and Inf * 0 = NaN where q = 0)
                put16(x + r.below(4U) * 34U, r.below(2U) != 0U ? 0xFC00U : 0x7C00U);
            }  // 15: random
        }
    return bank;
}
// Host rows of the two formats strix::ggml_dequant does not decode, from the ggml block layouts in the ggml
// dequantisation order. Q2_K: scales[16], qs[64], d, dmin; value (d * (sc & 15)) * q - dmin * (sc >> 4).
void q2_k_row(const std::uint8_t* p, unsigned width, float* out) {
    for (unsigned blk = 0; blk < width / 256U; ++blk, p += 84) {
        const float d = dq::fp16(static_cast<std::uint16_t>(p[80] | (p[81] << 8U))),
                    dmin = dq::fp16(static_cast<std::uint16_t>(p[82] | (p[83] << 8U)));
        for (unsigned e = 0; e < 256U; ++e) {
            const unsigned g = e / 32U, half = g / 4U, shift = 2U * (g % 4U), l = e % 32U;
            const unsigned sc = p[8U * half + 2U * (g % 4U) + l / 16U];
            const float dl = d * static_cast<float>(sc & 15U), ml = dmin * static_cast<float>(sc >> 4U);
            out[blk * 256U + e] = dl * static_cast<float>((p[16U + 32U * half + l] >> shift) & 3U) - ml;
        }
    }
}
// IQ2_XXS: d, then 8 groups of (4 grid indices, u32 aux1); d * (0.5 + (aux1 >> 28)) * 0.25 times the grid byte, the
// sign bit of the 7-bit index with its parity as the eighth.
constexpr std::uint64_t kIq2XxsGrid[256] = {
#include "strix/ggml_iq2_xxs_grid.inc"
};
void iq2_xxs_row(const std::uint8_t* p, unsigned width, float* out) {
    for (unsigned blk = 0; blk < width / 256U; ++blk, p += 66) {
        const float d = dq::fp16(static_cast<std::uint16_t>(p[0] | (p[1] << 8U)));
        for (unsigned g = 0; g < 8U; ++g) {
            const std::uint8_t* q = p + 2U + 8U * g;
            const std::uint32_t aux1 = static_cast<std::uint32_t>(q[4]) | (static_cast<std::uint32_t>(q[5]) << 8U) |
                                       (static_cast<std::uint32_t>(q[6]) << 16U) | (static_cast<std::uint32_t>(q[7]) << 24U);
            const float scale = d * (0.5F + static_cast<float>(aux1 >> 28U)) * 0.25F;
            for (unsigned l = 0; l < 4U; ++l) {
                const std::uint32_t s7 = (aux1 >> (7U * l)) & 127U;
                const std::uint32_t signs = s7 | ((static_cast<std::uint32_t>(__builtin_popcount(s7)) & 1U) << 7U);
                for (unsigned j = 0; j < 8U; ++j) {
                    const float m = scale * static_cast<float>((kIq2XxsGrid[q[l]] >> (8U * j)) & 0xFFU);
                    out[blk * 256U + g * 32U + l * 8U + j] = (signs >> j) & 1U ? -m : m;
                }
            }
        }
    }
}
std::vector<float> decode_row(std::uint32_t type, const std::vector<std::uint8_t>& bank, std::size_t row, unsigned width) {
    const std::size_t rb = row_bytes(type, width);
    std::vector<float> out(width);
    if (type == kIQ2) iq2_xxs_row(bank.data() + row * rb, width, out.data());
    else if (type == kQ2K) q2_k_row(bank.data() + row * rb, width, out.data());
    else dq::dequantize_row(type, std::as_bytes(std::span<const std::uint8_t>(bank.data() + row * rb, rb)), out);
    return out;
}

// ---- Steps.
// Coverage of value / step within 4 ULP of k + 0.5: [sign][k][offset + 4], normal and subnormal steps apart.
struct Coverage {
    std::array<std::array<std::array<std::size_t, 9>, 8>, 2> normal{}, subnormal{};
    std::size_t nan_values{}, inf_values{}, codes{}, subnormal_values{};
    std::array<std::size_t, 3> blocks{};  // tie, special, amax
    std::array<std::size_t, 12> special{};
};
constexpr std::array<std::uint32_t, 12> kSpecialBits = {
    0x00800000U,  // FLT_MIN
    0x00000001U,  // smallest subnormal
    0x00000400U,  // mid subnormal
    0x007FFFFFU,  // largest subnormal
    0x00800001U,  // just above FLT_MIN
    0x7F7FFFFFU,  // FLT_MAX
    0x7F800000U,  // +Inf
    0x00000000U,  // +0
    0x80000000U,  // -0
    0x7FC00000U,  // NaN
    0U,           // the negated amax step (filled per block)
    0x3F800000U,  // 1.0
};
// Step that puts |v[t]| / step exactly at bits(k + 0.5) + offset, for the first suitable t from `start`.
bool tie_step(const float (&v)[rot::kBlock], unsigned k, int offset, unsigned start, float& step) {
    const float target = from_bits(static_cast<std::uint32_t>(static_cast<std::int64_t>(bits(static_cast<float>(k) + 0.5F)) + offset));
    for (unsigned n = 0; n < rot::kBlock; ++n) {
        const float m = std::fabs(v[(start + n) % rot::kBlock]);
        if (!(m > 0.0F) || !std::isfinite(m)) continue;
        const float s0 = m / target;
        if (!(s0 > 0.0F) || !std::isfinite(s0)) continue;
        for (int d = -24; d <= 24; ++d) {
            const std::int64_t sb = static_cast<std::int64_t>(bits(s0)) + d;
            if (sb <= 0 || sb >= 0x7F800000LL) continue;
            const float s = from_bits(static_cast<std::uint32_t>(sb));
            if (m / s == target) {
                step = s;
                return true;
            }
        }
    }
    return false;
}
void cover(const float (&v)[rot::kBlock], float step, Coverage& c) {
    const bool sub = step != 0.0F && std::fabs(step) < FLT_MIN && std::isfinite(step);
    for (const float x : v) {
        if (std::isnan(x)) ++c.nan_values;
        if (std::isinf(x)) ++c.inf_values;
        if (x != 0.0F && std::fabs(x) < FLT_MIN) ++c.subnormal_values;
        const float q = x / step;
        if (!std::isfinite(q)) continue;
        const std::int64_t a = static_cast<std::int64_t>(bits(std::fabs(q)));
        for (unsigned k = 0; k < 8U; ++k) {
            const std::int64_t d = a - static_cast<std::int64_t>(bits(static_cast<float>(k) + 0.5F));
            if (d >= -4 && d <= 4) (sub ? c.subnormal : c.normal)[q < 0.0F ? 1U : 0U][k][static_cast<std::size_t>(d + 4)] += 1U;
        }
    }
}

// ---- One case: a layer of E experts, gate / up of one type, down of another.
struct Case {
    const char* name;
    std::uint32_t gate_up_type, down_type;
};
struct Matrix {  // the host image of one matrix: codes and steps of every expert
    std::vector<std::uint8_t> codes;
    std::vector<float> steps;
};
int run_case(const Case& cs, bool on_device, Rng& rng, Coverage& cov, unsigned& tie_cursor) {
    const std::size_t gate_row = row_bytes(cs.gate_up_type, H), down_row = row_bytes(cs.down_type, I);
    const auto gate = make_bank(cs.gate_up_type, std::size_t{E} * I, H, rng);
    const auto up = make_bank(cs.gate_up_type, std::size_t{E} * I, H, rng);
    const auto down = make_bank(cs.down_type, std::size_t{E} * H, I, rng);
    // Down fold per expert: 1, 2^-120, 2^100, random per input (one rounding, the device's v * s[k]); expert 3 has +Inf
    // at one input of each 128-input block, so a rotated block holds one infinite input and every rotated value is
    // +-Inf (NaN where that input is 0).
    std::vector<float> down_s(std::size_t{E} * I);
    for (unsigned e = 0; e < E; ++e)
        for (unsigned k = 0; k < I; ++k)
            down_s[std::size_t{e} * I + k] = e == 0U ? 1.0F
                                             : e == 1U ? std::ldexp(1.0F, -120)
                                             : e == 2U ? std::ldexp(1.0F, 100)
                                             : k % rot::kBlock == 37U ? std::numeric_limits<float>::infinity()
                                                                      : 0.5F + static_cast<float>(rng.below(1U << 20U)) / 699050.0F;
    const auto build = [&](bool is_down, Matrix& m) {
        const unsigned in = is_down ? I : H, n = is_down ? H : 2U * I;
        const std::size_t cb = g64::code_bytes(in, n), sc = g64::rot_step_count(in, n);
        m.codes.assign(E * cb, 0);
        m.steps.assign(E * sc, 0.0F);
        for (unsigned e = 0; e < E; ++e)
            for (unsigned c = 0; c < n; ++c) {
                std::vector<float> row;
                if (is_down) {
                    row = decode_row(cs.down_type, down, std::size_t{e} * H + c, I);
                    for (unsigned k = 0; k < I; ++k) row[k] = row[k] * down_s[std::size_t{e} * I + k];
                } else {
                    const unsigned r = rot::paired_column(c, I);
                    row = decode_row(cs.gate_up_type, r >= I ? up : gate, std::size_t{e} * I + (r >= I ? r - I : r), H);
                }
                for (unsigned b = 0; b < in / rot::kBlock; ++b) {
                    float v[rot::kBlock];
                    std::memcpy(v, row.data() + std::size_t{b} * rot::kBlock, sizeof v);
                    strix::core::a4_tiles::fwht128(v);
                    const float amax = rot::weight_step(v, rot::WeightRule::amax);
                    float step = amax;
                    const unsigned pick = rng.below(20U);
                    bool tie = false;
                    if (pick < 11U) {
                        const unsigned slot = tie_cursor % 72U;  // 8 k x 9 offsets
                        tie = tie_step(v, slot % 8U, static_cast<int>(slot / 8U) - 4, rng.below(rot::kBlock), step);
                        if (tie) ++tie_cursor;
                    }
                    if (tie) {
                        ++cov.blocks[0];
                    } else if (pick < 17U) {
                        const unsigned s = rng.below(static_cast<unsigned>(kSpecialBits.size()));
                        step = s == 10U ? -amax : from_bits(kSpecialBits[s]);
                        ++cov.special[s];
                        ++cov.blocks[1];
                    } else {
                        ++cov.blocks[2];
                    }
                    cover(v, step, cov);
                    m.steps[e * sc + csr::step_index(b, c, n)] = step;
                    for (unsigned i = 0; i < rot::kBlock; ++i)
                        rot::put_code(m.codes.data() + e * cb, b * rot::kBlock + i, c, n, imath::a4_code_f(v[i], step));
                    cov.codes += rot::kBlock;
                }
            }
    };
    Matrix gu, dn;
    build(false, gu);
    build(true, dn);
    if (!on_device) return 0;  // the host rule and its coverage only

    namespace h = csr::hip;
    const auto layout = csr::stream_layout(E, H, I, true);
    std::vector<std::uint8_t> poison(layout.bytes, 0xA5U);  // every byte of both images must be written
    std::uint8_t* scratch = upload(poison);
    h::StoredExperts w{};
    w.gate = {upload(gate), std::size_t{I} * gate_row, gate_row};
    w.up = {upload(up), std::size_t{I} * gate_row, gate_row};
    w.down = {upload(down), std::size_t{H} * down_row, down_row};
    w.gate_up_type = cs.gate_up_type;
    w.down_type = cs.down_type;
    w.folds = {nullptr, nullptr, upload(down_s)};
    std::vector<float> table(gu.steps);
    table.insert(table.end(), dn.steps.begin(), dn.steps.end());
    const float* steps = upload(table);
    ok(h::enqueue_stream_gguf(w, E, H, I, true, steps, scratch, nullptr), "stream codes");
    ok(hipDeviceSynchronize(), "sync");
    std::vector<std::uint8_t> got(layout.bytes);
    ok(hipMemcpy(got.data(), scratch, got.size(), hipMemcpyDeviceToHost), "read image");

    std::size_t differ = 0, shown = 0;
    const auto compare = [&](bool is_down, const Matrix& m, std::size_t offset) {
        const unsigned in = is_down ? I : H, n = is_down ? H : 2U * I;
        const std::size_t cb = g64::code_bytes(in, n), sc = g64::rot_step_count(in, n);
        if (std::memcmp(got.data() + offset, m.codes.data(), m.codes.size()) == 0) return;
        for (unsigned e = 0; e < E; ++e)
            for (unsigned c = 0; c < n; ++c)
                for (unsigned k = 0; k < in; ++k) {
                    const int want = rot::pack_code(m.codes.data() + e * cb, k, c, n);
                    const int have = rot::pack_code(got.data() + offset + e * cb, k, c, n);
                    if (want == have) continue;
                    ++differ;
                    if (shown++ >= 8U) continue;
                    const float step = m.steps[e * sc + csr::step_index(k / rot::kBlock, c, n)];
                    std::fprintf(stderr, "  %s %s expert %u column %u input %u: step %a host %d device %d\n", cs.name,
                                 is_down ? "down" : "gate/up", e, c, k, static_cast<double>(step), want, have);
                }
    };
    compare(false, gu, layout.gate_up_codes);
    compare(true, dn, layout.down_codes);
    std::printf("%-22s %zu codes, %zu differ from the host rule\n", cs.name, gu.codes.size() * 2U + dn.codes.size() * 2U, differ);
    for (void* p : allocations) ok(hipFree(p), "hipFree");
    allocations.clear();
    return differ == 0U ? 0 : 1;
}

}  // namespace

int main() {
    int count = 0;
    const bool on_device = hipGetDeviceCount(&count) == hipSuccess && count > 0;
    Rng rng{0x5EED5EEDULL};
    Coverage cov{};
    unsigned tie_cursor = 0;
    int failed = 0;
    for (const Case& cs : {Case{"Q8_0 (crafted blocks)", kQ8, kQ8}, Case{"IQ2_XXS + Q2_K down", kIQ2, kQ2K},
                           Case{"Q2_K + IQ2_XXS down", kQ2K, kIQ2}})
        failed |= run_case(cs, on_device, rng, cov, tie_cursor);

    // Coverage: every (sign, k, offset) at normal steps, ties at subnormal steps, NaN / Inf / subnormal values.
    std::size_t holes = 0, sub_ties = 0;
    std::printf("value / step within 4 ULP of k + 0.5 at normal steps (count per offset -4 .. +4):\n");
    for (unsigned sg = 0; sg < 2U; ++sg)
        for (unsigned k = 0; k < 8U; ++k) {
            std::printf("  %c%u.5:", sg != 0U ? '-' : '+', k);
            for (unsigned o = 0; o < 9U; ++o) {
                std::printf(" %7zu", cov.normal[sg][k][o]);
                holes += cov.normal[sg][k][o] == 0U ? 1U : 0U;
                sub_ties += cov.subnormal[sg][k][o];
            }
            std::printf("\n");
        }
    std::size_t special_holes = 0;
    for (const std::size_t n : cov.special) special_holes += n == 0U ? 1U : 0U;
    std::printf("blocks: %zu tie, %zu special (%zu of %zu step kinds unused), %zu amax; %zu codes\n", cov.blocks[0], cov.blocks[1],
                special_holes, cov.special.size(), cov.blocks[2], cov.codes);
    std::printf("values: %zu NaN, %zu Inf, %zu subnormal; %zu near-tie quotients at subnormal steps\n", cov.nan_values, cov.inf_values,
                cov.subnormal_values, sub_ties);
    const bool covered = holes == 0U && special_holes == 0U && sub_ties > 0U && cov.nan_values > 0U && cov.inf_values > 0U &&
                         cov.subnormal_values > 0U;
    if (!covered) std::printf("COVERAGE HOLE: %zu (sign, k, offset) cells empty\n", holes);
    if (!on_device) {
        std::printf("SKIP no HIP device (host rule and coverage %s)\n", covered ? "complete" : "INCOMPLETE");
        return covered ? 77 : 1;
    }
    const bool pass = failed == 0 && covered;
    std::printf("%s\n", pass ? "PASS: every streamed code equals the host rule" : "FAIL");
    return pass ? 0 : 1;
}
