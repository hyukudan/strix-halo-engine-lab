// Host tests: strix/weight/formats/rot_lut_g32.hpp (rot-lut4-g32-v1 / rot-lut6-g32-v1 storage, header, image and the
// reference evaluations), strix/weight/formats/rot_lut_tile_plan.hpp (the stage maps of the integer tensor schedule and
// its host statement against the two references) and strix/weight/host_rot_lut_calib.hpp (table fit, verified factor
// and its dead inputs, row coder with the start-scale search, the nearest-level guard and the joint tier refit,
// routed-cone moments, bounded output-variance correction).
#include "core/iu4_gptq.hpp"
#include "core/iu4r.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "strix/weight/formats/rot_lut_tile_plan.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"
#include "rot_lut_coder_golden.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace calib = strix::weight::rot_lut::calib;
namespace plan = strix::weight::rot_lut::tile_plan;
namespace iu4r = strix::core::iu4r;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
template <class F> bool throws(const F& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// n x k weights with a per-row and a per-32-group spread and a few outliers, in the rotated basis.
std::vector<float> rotated_weights(std::size_t n, std::size_t k, std::mt19937& rng, bool heavy) {
    std::normal_distribution<float> nd(0.0F, 0.02F);
    std::uniform_real_distribution<float> ud(0.0F, 1.0F);
    std::vector<float> w(n * k);
    for (std::size_t r = 0; r < n; ++r) {
        const float row = 0.5F + 1.5F * ud(rng);
        for (std::size_t j = 0; j < k; ++j) {
            float v = nd(rng) * row;
            if (heavy && ud(rng) < 0.01F) v *= 6.0F;  // outliers the rotation spreads over their 256-block
            w[r * k + j] = v;
        }
    }
    iu4r::rotate_rows(w.data(), n, k);
    return w;
}

// rows x k inputs with correlated columns (a low-rank mix plus noise), rotated; and their moments.
std::vector<float> rotated_inputs(std::size_t rows, std::size_t k, std::mt19937& rng) {
    constexpr std::size_t kRank = 24;
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> mix(kRank * k), x(rows * k);
    for (auto& v : mix) v = nd(rng);
    for (std::size_t r = 0; r < rows; ++r) {
        float z[kRank];
        for (auto& v : z) v = nd(rng);
        for (std::size_t j = 0; j < k; ++j) {
            float v = 0.3F * nd(rng);
            for (std::size_t c = 0; c < kRank; ++c) v += z[c] * mix[c * k + j] * (c < 4U ? 2.0F : 0.5F);
            x[r * k + j] = v;
        }
    }
    iu4r::rotate_rows(x.data(), rows, k);
    return x;
}
std::vector<double> moments(const std::vector<float>& x, std::size_t rows, std::size_t k) {
    std::vector<double> h;
    strix::core::gptq::accumulate_hessian(x.data(), rows, k, h);
    return h;
}

template <unsigned Bits> std::vector<float> dequantise(const rl::Image<Bits>& image) {
    std::vector<float> q(std::size_t{image.rows} * image.columns);
    for (std::size_t r = 0; r < image.rows; ++r) image.dequantise_row(r, q.data() + r * image.columns);
    return q;
}
double squared_error(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

void format_constants() {
    check(std::fabs(rl::Lut4Storage::bits_per_weight(2048U) - 4.140625) < 1e-12, "lut4 4.141 bit/weight at K = 2048");
    check(std::fabs(rl::Lut4Storage::bits_per_weight(512U) - 4.1875) < 1e-12, "lut4 4.188 bit/weight at K = 512");
    check(std::fabs(rl::Lut6Storage::bits_per_weight(2048U) - 6.140625) < 1e-12, "lut6 6.141 bit/weight at K = 2048");
    check(rl::Lut4Storage::header_bytes == 16U && rl::Lut6Storage::header_bytes == 40U, "header sizes");
    for (unsigned t = 0; t < rl::kTiers; ++t)
        check(rl::tier_value(t) == static_cast<float>(std::pow(2.0, -static_cast<double>(t) / 4.0)), "tier = fl32(2^(-t/4))");
    check(rl::admits(256U) && rl::admits(2048U) && !rl::admits(0U) && !rl::admits(384U), "K admission");
}

template <unsigned Bits> rl::Header<Bits> ramp_header() {
    rl::Header<Bits> h;
    for (unsigned i = 0; i < rl::Storage<Bits>::levels; ++i)
        h.table[i] = static_cast<std::int8_t>(Bits == 4U ? rl::kDefaultLut4Table[i % 8U] : 3 + 4 * static_cast<int>(i));
    return h;
}

template <unsigned Bits> void storage_round_trip(std::mt19937& rng) {
    using S = rl::Storage<Bits>;
    const auto header = ramp_header<Bits>();
    check(*header.invalid() == '\0', "header valid");
    std::uint8_t bytes[S::header_bytes];
    header.write(bytes);
    rl::Header<Bits> back;
    check(*rl::Header<Bits>::read(bytes, back) == '\0' && back.table == header.table, "header round trip");
    auto bad = header;
    bad.table[1] = bad.table[0];
    check(*bad.invalid() != '\0', "non-increasing table refused");
    bad = header;
    bad.table[0] = 0;
    check(*bad.invalid() != '\0', "zero level refused");
    bytes[1] = static_cast<std::uint8_t>(Bits == 4U ? 6U : 4U);
    check(*rl::Header<Bits>::read(bytes, back) != '\0', "bit-width mismatch refused");

    constexpr std::size_t n = 5, k = 768;
    rl::Image<Bits> image(header, n, k);
    std::vector<unsigned> codes(n * k), tiers(n * k / rl::kGroup);
    for (std::size_t r = 0; r < n; ++r) {
        image.row_scale[r] = 0.001F * static_cast<float>(r + 1U);
        for (std::size_t j = 0; j < k; ++j) {
            codes[r * k + j] = static_cast<unsigned>(rng() % (2U * S::levels));
            S::set_code(image.tile(r, j / rl::kTile), static_cast<unsigned>(j % rl::kTile), codes[r * k + j]);
        }
        for (std::size_t g = 0; g < k / rl::kGroup; ++g) {
            tiers[r * (k / rl::kGroup) + g] = static_cast<unsigned>(rng() % rl::kTiers);
            S::set_tier(image.tile(r, g / rl::kGroups), static_cast<unsigned>(g % rl::kGroups), tiers[r * (k / rl::kGroup) + g]);
        }
    }
    const auto file = image.serialise();
    check(file.size() == 8U + S::header_bytes + 8U + n * 4U + n * (k / rl::kTile) * S::tile_bytes, "image size");
    rl::Image<Bits> parsed;
    check(*rl::Image<Bits>::parse(file, parsed) == '\0', "image parses");
    bool same = parsed.rows == n && parsed.columns == k && parsed.tiles == image.tiles && parsed.header.table == header.table;
    for (std::size_t r = 0; same && r < n; ++r) {
        same = std::memcmp(&parsed.row_scale[r], &image.row_scale[r], sizeof(float)) == 0;
        for (std::size_t j = 0; same && j < k; ++j) {
            const unsigned tier = tiers[r * (k / rl::kGroup) + j / rl::kGroup];
            const int level = (codes[r * k + j] & S::sign_bit ? -1 : 1) * header.table[codes[r * k + j] & S::index_mask];
            same = parsed.code(r, j) == codes[r * k + j] && parsed.tier(r, j) == tier &&
                   parsed.value(r, j) == image.row_scale[r] * rl::tier_value(tier) * static_cast<float>(level);
        }
    }
    check(same, "codes, tiers, scales and values survive serialise / parse");
    auto truncated = file;
    truncated.pop_back();
    check(*rl::Image<Bits>::parse(truncated, parsed) != '\0', "truncated image refused");
    auto wrong = file;
    wrong[0] = 'X';
    check(*rl::Image<Bits>::parse(wrong, parsed) != '\0', "wrong magic refused");
    check(throws([&] { rl::Image<Bits> x(header, 1U, 300U); }), "K not a multiple of 256 refused");
}

// lut4 decode8 against the level table for every nibble pattern of a word half and random words, several tables.
void decode_words(std::mt19937& rng) {
    for (unsigned variant = 0; variant < 3U; ++variant) {
        rl::Lut4Header header;
        for (unsigned i = 0; i < 8U; ++i)
            header.table[i] = static_cast<std::int8_t>(variant == 0U ? rl::kDefaultLut4Table[i] : variant == 1U ? 1 + static_cast<int>(i) : 120 + static_cast<int>(i));
        const auto table = rl::lut4_table(header);
        bool ok = true;
        for (std::uint64_t n = 0; ok && n < 0x30000U; ++n) {
            const std::uint32_t w = n < 0x10000U   ? static_cast<std::uint32_t>(n)
                                    : n < 0x20000U ? static_cast<std::uint32_t>(n << 16U) | static_cast<std::uint32_t>(rng() & 0xffffU)
                                                   : static_cast<std::uint32_t>(rng());
            const auto levels = rl::decode8(w, table);
            for (unsigned j = 0; ok && j < 8U; ++j) {
                const std::uint32_t plane = j % 2U == 0U ? levels.even : levels.odd;
                ok = static_cast<int>(static_cast<std::int8_t>(plane >> (8U * (j / 2U)))) == header.level((w >> (4U * j)) & 15U);
            }
        }
        check(ok, "decode8 = signed table level of every nibble");
    }
}

// The byte-select rule as written in the contract, and 16-entry codebooks over it for every sign pattern.
void codebooks(std::mt19937& rng) {
    const std::uint32_t hi = 0x8877e655U, lo = 0x44b3a211U;  // bytes 0 .. 7 = 11 a2 b3 44 55 e6 77 88
    constexpr std::uint8_t expected[16] = {0x11, 0xa2, 0xb3, 0x44, 0x55, 0xe6, 0x77, 0x88,  // the eight source bytes
                                           0xff, 0x00, 0xff, 0xff,                          // signs of bytes 1, 3, 5, 7
                                           0x00, 0xff, 0xff, 0xff};                         // zero, then ones
    bool rule = true;
    for (unsigned sel = 0; sel < 16U; ++sel)
        rule = rule && rl::byte_select_model(hi, lo, sel * 0x01010101U) == expected[sel] * 0x01010101U &&
               rl::byte_select(hi, lo, sel << 16U) == ((std::uint32_t{expected[sel]} << 16U) | 0x11001111U);
    check(rule && rl::byte_select_model(hi, lo, 0xff800e0dU) == 0xffffffffU, "byte select: 8 bytes, 4 sign fills, zero, ones");

    bool exact = true;
    for (unsigned signs = 0; exact && signs < 0x10000U; ++signs) {  // every sign pattern of the sixteen entries
        std::array<std::uint8_t, 16> value{};
        for (unsigned i = 0; i < 16U; ++i)
            value[i] = static_cast<std::uint8_t>((rng() & 0x7fU) | (((signs >> i) & 1U) << 7U));
        const auto book = rl::codebook16(value);
        std::uint32_t nibbles = static_cast<std::uint32_t>(rng()) & 0x0f0f0f0fU;
        for (unsigned n = 0; exact && n < 16U; ++n) {
            nibbles = (nibbles & 0xffffff00U) | n;
            const std::uint32_t got = rl::codebook16_select(book, nibbles);
            for (unsigned j = 0; j < 4U; ++j) exact = exact && ((got >> (8U * j)) & 255U) == value[(nibbles >> (8U * j)) & 15U];
        }
    }
    check(exact, "16-entry codebook: two selects and one XOR return every entry, any signs");
    constexpr auto fixed = rl::lut4_table(rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table});
    static_assert(rl::codebook16_value(fixed.level, 0U) == 7U && rl::codebook16_value(fixed.level, 15U) == 0x81U,
                  "the device table is a constant expression");
}

// lut6 decode8 against the level table: every (nibble, high bits) pattern in every element slot, and random words.
void decode_words6(std::mt19937& rng) {
    for (unsigned variant = 0; variant < 3U; ++variant) {
        rl::Lut6Header header;
        for (unsigned i = 0; i < 32U; ++i)
            header.table[i] = static_cast<std::int8_t>(variant == 0U ? 3 + 4 * static_cast<int>(i) : variant == 1U ? 1 + static_cast<int>(i) : 96 + static_cast<int>(i));
        check(*header.invalid() == '\0', "lut6 test table valid");
        const auto table = rl::lut6_table(header);
        bool ok = true;
        for (std::uint64_t n = 0; ok && n < 0x20000U; ++n) {
            std::uint32_t w = static_cast<std::uint32_t>(rng()), high = static_cast<std::uint32_t>(rng()) & 0xffffU;
            if (n < 64U * 8U) {  // code n / 8 in slot n % 8, the other slots random
                const unsigned slot = static_cast<unsigned>(n % 8U), code = static_cast<unsigned>(n / 8U);
                w = (w & ~(15U << (4U * slot))) | ((code & 15U) << (4U * slot));
                high = (high & ~(3U << (2U * slot))) | ((code >> 4U) << (2U * slot));
            }
            const auto levels = rl::decode8(w, high, table);
            for (unsigned j = 0; ok && j < 8U; ++j) {
                const std::uint32_t plane = j % 2U == 0U ? levels.even : levels.odd;
                const unsigned code = ((w >> (4U * j)) & 15U) | (((high >> (2U * j)) & 3U) << 4U);
                ok = static_cast<int>(static_cast<std::int8_t>(plane >> (8U * (j / 2U)))) == header.level(code);
            }
        }
        check(ok, "lut6 decode8 = signed table level of every 6-bit code");
    }
    // The tile accessor: word `lane` and its half-word, against Storage::code.
    rl::Lut6Header header;
    for (unsigned i = 0; i < 32U; ++i) header.table[i] = static_cast<std::int8_t>(2 + 3 * static_cast<int>(i));
    std::uint8_t tile[rl::Lut6Storage::tile_bytes];
    for (auto& b : tile) b = static_cast<std::uint8_t>(rng());
    const auto load = [](const std::uint8_t* q) {
        return std::uint32_t{q[0]} | (std::uint32_t{q[1]} << 8U) | (std::uint32_t{q[2]} << 16U) | (std::uint32_t{q[3]} << 24U);
    };
    bool ok = true;
    for (unsigned lane = 0; lane < 32U; ++lane) {
        const auto levels = rl::decode_tile_word(tile, lane, rl::lut6_table(header), load);
        for (unsigned j = 0; j < 8U; ++j) {
            const std::uint32_t plane = j % 2U == 0U ? levels.even : levels.odd;
            ok = ok && static_cast<int>(static_cast<std::int8_t>(plane >> (8U * (j / 2U)))) == header.level(rl::Lut6Storage::code(tile, lane * 8U + j));
        }
    }
    check(ok, "lut6 tile word decode = stored codes");
}

void activation_pack(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0F, 3.0F);
    std::vector<float> x(512);
    for (auto& v : x) v = nd(rng);
    for (unsigned j = 256; j < 512U; ++j) x[j] = 0.0F;
    const auto pack = rl::pack_activations(x.data(), 1U, 512U);
    float peak = 0.0F;
    for (unsigned j = 0; j < 256U; ++j) peak = std::max(peak, std::fabs(x[j]));
    bool ok = pack.scales[0] == peak / 127.0F && pack.scales[1] == 0.0F;
    bool top = false;
    for (unsigned j = 0; j < 512U; ++j) {
        ok = ok && std::fabs(static_cast<float>(pack.codes[j]) * pack.scales[j / 256U] - x[j]) <= pack.scales[j / 256U] * 0.501F;
        top = top || pack.codes[j] == 127 || pack.codes[j] == -127;
    }
    check(ok && top, "A8 codes within half a step, the peak at 127");
    x[5] = std::nanf("");
    std::int8_t codes[256];
    check(std::isnan(rl::pack_activation_block(x.data(), codes)) && codes[0] == 0, "non-finite block gives a NaN scale");
    check(throws([&] { (void)rl::pack_activations(x.data(), 1U, 100U); }), "activation width refused");
}

// The lane schedule (M = 1 .. 4) and the tensor schedule (M = 5 .. 64) are the same bits.
template <unsigned Bits> void schedule_identity(std::mt19937& rng) {
    for (const std::size_t k : {std::size_t{512}, std::size_t{2048}}) {
        constexpr std::size_t n = 37, m = 16;
        const auto w = rotated_weights(n, k, rng, true);
        const auto header = calib::fit_table<Bits>(w.data(), n, k);
        const auto image = calib::quantise<Bits>(w.data(), n, k, header);
        std::normal_distribution<float> nd(0.0F, 1.5F);
        std::vector<float> x(m * k);
        for (auto& v : x) v = nd(rng);
        for (std::size_t j = 0; j < 256U; ++j) x[3U * k + j] = 0.0F;  // one all-zero block
        iu4r::rotate_rows(x.data(), m, k);
        const auto pack = rl::pack_activations(x.data(), m, k);
        const auto q = dequantise(image);
        bool identical = true, close = true;
        for (std::size_t n0 = 0; n0 < n; n0 += 16U) {
            float tile[256];
            for (auto& v : tile) v = -1.0F;
            rl::reference_tile16(image, n0, pack, 0U, tile);
            for (std::size_t r = 0; r < m; ++r)
                for (std::size_t c = n0; c < std::min(n, n0 + 16U); ++c) {
                    const float lanes = rl::reference_dot_lanes(image, c, pack, r);
                    identical = identical && std::memcmp(&lanes, &tile[r * 16U + (c - n0)], sizeof(float)) == 0;
                    double exact = 0.0, magnitude = 0.0;
                    for (std::size_t j = 0; j < k; ++j) {
                        const double term = static_cast<double>(q[c * k + j]) * static_cast<double>(pack.codes[r * k + j]) *
                                            static_cast<double>(pack.scales[r * (k / 256U) + j / 256U]);
                        exact += term;
                        magnitude += std::fabs(term);
                    }
                    close = close && std::fabs(static_cast<double>(lanes) - exact) <= 1e-5 * magnitude + 1e-12;
                }
            for (std::size_t c = std::min(n, n0 + 16U); c < n0 + 16U; ++c) identical = identical && tile[c - n0] == -1.0F;
        }
        check(identical, "M = 1 lane schedule == M = 16 tensor schedule, bit for bit");
        check(close, "integer evaluation = the coded weights times the A8 input");
        // FP16 evaluation: its own identity, close to the same product with the unrounded operands.
        const auto a16 = rl::pack_activations_fp16(x.data(), m, k);
        bool fp16 = true;
        for (std::size_t c = 0; c < n; ++c) {
            double exact = 0.0, magnitude = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                const double term = static_cast<double>(q[c * k + j]) * static_cast<double>(x[j]);
                exact += term;
                magnitude += std::fabs(term);
            }
            fp16 = fp16 && std::fabs(rl::reference_dot_fp16(image, c, a16.data()) - exact) <= 2e-3 * magnitude + 1e-12;
        }
        check(fp16, "FP16 table evaluation tracks the coded weights");
    }
    const auto lut = rl::fp16_lut(ramp_header<Bits>());
    bool ok = lut.size() == (16U << Bits);
    for (unsigned t = 0; t < 16U; ++t)
        for (unsigned code = 0; code < (1U << Bits); ++code) {
            const float exact = static_cast<float>(ramp_header<Bits>().level(code)) * rl::tier_value(t);
            ok = ok && std::fabs(strix::weight::ieee_half::decode(lut[(t << Bits) | code]) - exact) <= std::fabs(exact) * 0x1p-11F;
        }
    check(ok, "FP16 table entries are the rounded level x tier");
}

// Weight error against uniform IU4 g64 (one FP16 scale per 64, 4.25 bit / weight) in the same rotated basis.
// The stage maps of the tensor schedule: every stored word and every activation fragment of a phase is staged exactly
// once, a lane reads back the two K8 words of its own K16 step, and the exact group float is the conversion.
// One 128-byte transaction per 16 low pairs, 32 high words or eight activation fragments.
// Also check the producer writes and the inverse permutation on every logical slot.
void tile_plan_banks() {
    bool padding = true;
    for (unsigned count : {1U, 15U, 16U, 31U, 65U, 65535U, 65535U * 16U}) {
        for (unsigned row = 0; row < count + plan::kOutputs; ++row)
            padding &= plan::row_or_zero(row, count) == (row < count ? row : 0U);
    }
    check(padding, "tile padding selects row zero and preserves every live row");
    const auto full = [](unsigned n, unsigned words, auto address) {
        std::uint32_t banks = 0;
        for (unsigned lane = 0; lane < n; ++lane) {
            const unsigned start = address(lane);
            if (start % words != 0U) return false;
            for (unsigned w = 0; w < words; ++w) banks |= 1U << ((start + w) % 32U);
        }
        return banks == 0xffffffffU;
    };
    bool writes = true, reads = true;
    for (unsigned i = 0; i < plan::kLowLoads; ++i)
        writes &= full(32U, 1U, [i](unsigned lane) {
            const auto [row, word] = plan::low_load(lane, i);
            return row * plan::kPhaseLowWords + plan::low_slot(row, word);
        });
    for (unsigned i = 0; i < plan::kHighLoads; ++i)
        writes &= full(32U, 1U, [i](unsigned lane) {
            const auto [row, word] = plan::high_load(lane, i);
            return row * plan::kPhaseHighWords + plan::high_slot(row, word);
        });
    for (unsigned g = 0; g < plan::kPhaseGroups; ++g) {
        for (unsigned half : {0U, 16U})
            reads &= full(16U, 2U, [=](unsigned row) {
                return row * plan::kPhaseLowWords + plan::low_slot(row, plan::lane_low_word(row + half, g));
            });
        reads &= full(32U, 1U, [g](unsigned lane) {
            const unsigned row = lane % 16U;
            return row * plan::kPhaseHighWords + plan::high_slot(row, plan::lane_high_word(lane, g));
        });
    }
    for (unsigned row = 0; row < 16U * plan::kMaxInputTiles; ++row) {
        writes &= full(8U, 4U, [row](unsigned f) { return 4U * plan::fragment_slot(row, f); });
        if (row % 8U == 0U)
            for (unsigned f = 0; f < plan::kPhaseFragments; ++f)
                reads &= full(8U, 4U, [=](unsigned i) { return 4U * plan::fragment_slot(row + i, f); });
    }
    check(writes && reads, "tile plan: all 32 banks used exactly once per stage transaction");
}

void tile_plan_maps() {
    tile_plan_banks();
    bool low = true, high = true;
    std::array<unsigned, 16U * plan::kPhaseLowWords> low_hits{};
    std::array<unsigned, 16U * plan::kPhaseHighWords> high_hits{};
    for (unsigned lane = 0; lane < 32U; ++lane) {
        for (unsigned i = 0; i < plan::kLowLoads; ++i) {
            const auto at = plan::low_load(lane, i);
            low = low && at.row < 16U && at.word < plan::kPhaseLowWords;
            const unsigned slot = plan::low_slot(at.row, at.word);
            low = low && slot < plan::kPhaseLowWords && plan::low_slot(at.row, slot) == at.word &&
                  (slot % 2U == at.word % 2U) && plan::low_slot(at.row, at.word ^ 1U) == (slot ^ 1U);
            if (low) ++low_hits[at.row * plan::kPhaseLowWords + slot];
        }
        for (unsigned i = 0; i < plan::kHighLoads; ++i) {
            const auto at = plan::high_load(lane, i);
            high = high && at.row < 16U && at.word < plan::kPhaseHighWords;
            const unsigned slot = plan::high_slot(at.row, at.word);
            high = high && slot < plan::kPhaseHighWords && plan::high_slot(at.row, slot) == at.word;
            if (high) ++high_hits[at.row * plan::kPhaseHighWords + slot];
        }
    }
    for (const unsigned n : low_hits) low = low && n == 1U;
    for (const unsigned n : high_hits) high = high && n == 1U;
    check(low, "tile plan: a wave stages every low word of its 16 rows once per phase");
    check(high, "tile plan: a wave stages every high word of its 16 rows once per phase");
    // A load instruction of a wave reads consecutive addresses: lanes in ascending order walk one row pair (quad).
    bool coalesced = true;
    for (unsigned i = 0; i < plan::kLowLoads; ++i)
        for (unsigned lane = 1; lane < 32U; ++lane) {
            const auto a = plan::low_load(lane - 1U, i), b = plan::low_load(lane, i);
            coalesced = coalesced && (b.row == a.row ? b.word == a.word + 1U : b.row == a.row + 1U && b.word == 0U && a.word == 15U);
        }
    check(coalesced, "tile plan: the lanes of a weight load read ascending words of adjacent rows");
    for (unsigned tm = 1; tm <= plan::kMaxInputTiles; ++tm) {
        std::vector<unsigned> hits(16U * tm * plan::kPhaseFragments, 0U);
        bool ok = true;
        for (unsigned thread = 0; thread < plan::kThreads; ++thread)
            for (unsigned i = 0; i < tm; ++i) {
                const auto at = plan::fragment_load(thread, i);
                ok = ok && at.row < 16U * tm && at.fragment < plan::kPhaseFragments;
                const unsigned slot = plan::fragment_slot(at.row, at.fragment);
                ok = ok && slot < plan::kPhaseFragments && plan::fragment_slot(at.row, slot) == at.fragment;
                if (ok) ++hits[at.row * plan::kPhaseFragments + slot];
            }
        for (const unsigned n : hits) ok = ok && n == 1U;
        check(ok, "tile plan: the group stages every activation fragment once per phase");
    }
    bool read = true;
    for (unsigned lane = 0; lane < 32U; ++lane)
        for (unsigned g = 0; g < plan::kPhaseGroups; ++g) {
            // K8 words 4 g + 2 step, + 1 of the phase; their half-words share one word of the high plane.
            read = read && plan::lane_low_word(lane, g) == 4U * g + 2U * (lane / 16U) &&
                   plan::lane_high_word(lane, g) == plan::lane_low_word(lane, g) / 2U;
        }
    check(read, "tile plan: lanes 0..15 read K16 step 0 of a group and lanes 16..31 step 1");
    bool exact = true;
    for (int d = -plan::kGroupDotBound; d <= plan::kGroupDotBound; ++d) {
        // Frozen previous conversion over all 1,032,257 reachable signed sums, including zero.
        const float magic = std::bit_cast<float>(0x4b400000U + static_cast<std::uint32_t>(d)) - 12582912.0F;
        const float converted = plan::group_dot_float(d);
        exact = exact && std::memcmp(&magic, &converted, sizeof(float)) == 0;
    }
    const float zero = plan::group_dot_float(0);
    check(exact && !std::signbit(zero), "tile plan: the magic-offset float of every possible group sum is its conversion, bit for bit");
    check(plan::stage_bytes<4>(4U) == 12544U && plan::stage_bytes<6>(4U) == 14592U, "tile plan: stage bytes");
}

// tile_iu8_multi's schedule (the host statement that fills and reads the stages through the plan maps) is the integer
// identity for every number of input tiles per workgroup, ragged rows and outputs, and two workgroups along the rows.
template <unsigned Bits> void tile_plan_identity(std::mt19937& shared) {
    std::mt19937 odd_k(0x2563U);  // Keep the calibration fixtures' stream independent of the odd-tile case.
    struct Shape {
        std::size_t outputs, k;
    };
    // 77 = one full workgroup and one with a 13-row wave and three waves outside the matrix; 19 = one ragged group.
    for (const Shape shape : {Shape{77U, 512U}, Shape{19U, 256U}, Shape{64U, 256U}, Shape{17U, 768U}}) {
        auto& rng = shape.k == 768U ? odd_k : shared;
        constexpr std::size_t kMost = 96;
        rl::Image<Bits> image(ramp_header<Bits>(), shape.outputs, shape.k);
        std::uniform_real_distribution<float> scale(0.5e-3F, 4.0e-3F);
        for (auto& b : image.tiles) b = static_cast<std::uint8_t>(rng());  // every code and tier pattern is admissible
        for (auto& v : image.row_scale) v = scale(rng);
        std::normal_distribution<float> nd(0.0F, 1.25F);
        std::vector<float> x(kMost * shape.k);
        for (auto& v : x) v = nd(rng);
        for (std::size_t j = 0; j < 256U; ++j) x[5U * shape.k + j] = 0.0F;  // one all-zero block
        iu4r::rotate_rows(x.data(), kMost, shape.k);
        const auto all = rl::pack_activations(x.data(), kMost, shape.k);
        bool tensor = true, lanes = true;
        for (const std::size_t m : {1U, 2U, 3U, 4U, 5U, 16U, 17U, 33U, 64U, 96U}) {
            const auto pack = rl::pack_activations(x.data(), m, shape.k);
            const auto out = plan::reference_tile_multi(image, pack);
            tensor = tensor && out.size() == m * shape.outputs;
            for (std::size_t m0 = 0; tensor && m0 < m; m0 += 16U)
                for (std::size_t n0 = 0; tensor && n0 < shape.outputs; n0 += 16U) {
                    float tile[256];
                    rl::reference_tile16(image, n0, pack, m0, tile);
                    for (std::size_t r = m0; r < std::min(m, m0 + 16U); ++r)
                        for (std::size_t c = n0; c < std::min(shape.outputs, n0 + 16U); ++c)
                            tensor = tensor && std::memcmp(&out[r * shape.outputs + c], &tile[(r - m0) * 16U + (c - n0)], sizeof(float)) == 0;
                }
            // Against the lane schedule on the rows of the larger pack: a row's result does not depend on the launch.
            for (std::size_t r = 0; lanes && r < m; r += (m > 8U ? 7U : 1U))
                for (std::size_t c = 0; lanes && c < shape.outputs; ++c) {
                    const float lane = rl::reference_dot_lanes(image, c, all, r);
                    lanes = lanes && std::memcmp(&out[r * shape.outputs + c], &lane, sizeof(float)) == 0;
                }
        }
        check(tensor, "tile_iu8_multi schedule == reference_tile16 at M = 1, 2, 3, 4, 5, 16, 17, 33, 64, 96, bit for bit");
        check(lanes, "tile_iu8_multi schedule == lane schedule, whatever the row count of the launch");
    }
}

void error_against_uniform(std::mt19937& rng) {
    namespace gptq = strix::core::gptq;
    for (const bool heavy : {false, true}) {
        constexpr std::size_t n = 96, k = 2048;
        const auto w = rotated_weights(n, k, rng, heavy);
        double energy = 0.0;
        for (const float v : w) energy += static_cast<double>(v) * static_cast<double>(v);
        const auto header = calib::fit_table<4>(w.data(), n, k);
        const auto image = calib::quantise<4>(w.data(), n, k, header, nullptr, nullptr, {}, 4U);
        const double ours = squared_error(w, dequantise(image));
        const auto fixed = calib::quantise<4>(w.data(), n, k, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}, nullptr, nullptr, {}, 4U);
        const double fixed_error = squared_error(w, dequantise(fixed));
        std::printf("rot-lut4 %s: fitted table {", heavy ? "outliers" : "gaussian");
        for (const auto level : header.table) std::printf(" %d", static_cast<int>(level));
        std::printf(" } relative error %.5f (default table %.5f)\n", ours / energy, fixed_error / energy);
        for (const int rule : {strix::core::iu4_scale_rule_legacy, strix::core::iu4_scale_rule_fast_full, strix::core::iu4_scale_rule_mse}) {
            std::vector<float> dq;
            (void)gptq::quantise(w.data(), n, k, {}, {}, rule, &dq, 4U);
            const double base = squared_error(w, dq);
            std::printf("  uniform IU4 g64 rule %d: relative error %.5f, rot-lut4 drop %.1f %%\n", rule, base / energy,
                        100.0 * (1.0 - ours / base));
            check(ours <= 0.85 * base, "rot-lut4 weight error >= 15 % below uniform IU4 g64");
        }
        const auto header6 = calib::fit_table<6>(w.data(), n, k);
        const auto image6 = calib::quantise<6>(w.data(), n, k, header6, nullptr, nullptr, {}, 4U);
        const double six = squared_error(w, dequantise(image6));
        std::printf("  rot-lut6: relative error %.6f\n", six / energy);
        check(six < ours / 8.0, "rot-lut6 error far below rot-lut4");
    }
}

void inverse_identity(std::mt19937& rng) {
    constexpr std::size_t k = 256, rows = 700;
    const auto x = rotated_inputs(rows, k, rng);
    const auto h = moments(x, rows, k);
    const auto factor = calib::verified_inverse_factor(h, k, calib::kDefaultDamp, 3U);
    check(factor.identity_error < calib::kIdentityBound, "|U^T U H - I| < 1e-5");
    bool upper = true;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < i; ++j) upper = upper && factor.u[i * k + j] == 0.0;
    check(upper, "U is upper triangular");
    // Independent product: (U^T U H)[i][j], plain triple loop.
    double worst = 0.0;
    std::vector<double> p(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j) {
            double acc = 0.0;
            for (std::size_t q = 0; q <= std::min(i, j); ++q) acc += factor.u[q * k + i] * factor.u[q * k + j];
            p[i * k + j] = acc;
        }
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j) {
            double acc = 0.0;
            for (std::size_t q = 0; q < k; ++q) acc += p[i * k + q] * factor.h[q * k + j];
            worst = std::max(worst, std::fabs(acc - (i == j ? 1.0 : 0.0)));
        }
    check(worst < calib::kIdentityBound, "independent product confirms the identity");
    std::printf("inverse factor: reported identity error %.3g, independent %.3g\n", factor.identity_error, worst);
    // The transposed factor is not an inverse factor of H: the check that guards the orientation.
    double transposed = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j) {
            double acc = 0.0;
            for (std::size_t q = 0; q < k; ++q) {
                double uut = 0.0;
                for (std::size_t r = std::max(i, q); r < k; ++r) uut += factor.u[i * k + r] * factor.u[q * k + r];
                acc += uut * factor.h[q * k + j];
            }
            transposed = std::max(transposed, std::fabs(acc - (i == j ? 1.0 : 0.0)));
        }
    check(transposed > 1e-3, "U U^T H is far from I (orientation is observable)");
    const auto same = calib::verified_inverse_factor(h, k, calib::kDefaultDamp, 1U);
    check(same.u == factor.u && same.identity_error == factor.identity_error, "factor independent of the thread count");
    check(throws([&] { (void)calib::verified_inverse_factor(h, k, calib::kDefaultDamp, 1U, 1e-30); }), "a missed bound throws");
    std::vector<double> singular(k * k, 0.0);
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j <= i; ++j) singular[i * k + j] = 1.0;  // rank one
    check(throws([&] { (void)calib::verified_inverse_factor(singular, k, 0.0); }), "a singular matrix without damp throws");
    // Reverse-Cholesky + 32-probe Rademacher check: agrees with verified_inverse_factor to FP64 rounding and keeps
    // thread independence and refusals.
    const auto rev = calib::verified_inverse_factor_reverse(h, k, calib::kDefaultDamp, 3U);
    const auto rev1 = calib::verified_inverse_factor_reverse(h, k, calib::kDefaultDamp, 1U);
    check(rev.identity_error < calib::kIdentityBound, "reverse factor: |U^T U H z - z| < 1e-5");
    check(rev.u == rev1.u && rev.identity_error == rev1.identity_error, "reverse factor independent of thread count");
    check(rev.dead == factor.dead && rev.h == factor.h, "reverse factor keeps damped H and dead mask");
    double max_u_diff = 0.0, max_u_norm = 0.0;
    for (std::size_t idx = 0; idx < k * k; ++idx) {
        max_u_diff = std::max(max_u_diff, std::fabs(rev.u[idx] - factor.u[idx]));
        max_u_norm = std::max(max_u_norm, std::fabs(factor.u[idx]));
    }
    check(max_u_diff <= 1e-11 * max_u_norm, "reverse factor U matches verified_inverse_factor to 1e-11 relative");
    std::printf("reverse factor: reported identity error %.3g, max |U_rev - U| / |U| = %.3g\n",
                rev.identity_error, max_u_diff / std::max(max_u_norm, 1e-30));
    check(throws([&] { (void)calib::verified_inverse_factor_reverse(h, k, calib::kDefaultDamp, 1U, 1e-30); }),
          "reverse factor: a missed bound throws");
    check(throws([&] { (void)calib::verified_inverse_factor_reverse(singular, k, 0.0); }),
          "reverse factor: a singular matrix without damp throws");
}

// An input that never fired takes the mean diagonal of the inputs that did: the damping of the live inputs follows
// the data, whatever its scale.
void dead_channels(std::mt19937& rng) {
    constexpr std::size_t k = 256, rows = 700;
    constexpr std::size_t dead[] = {3U, 77U, 200U, 255U};
    auto x = rotated_inputs(rows, k, rng);
    // Activations far below 1. The moments are sums over the rows, not means: at 1e-4 the live diagonal is about
    // 1e-4 (700 rows of variance near 20, times 1e-8), so a constant diagonal of 1 would be thousands of times theirs.
    for (auto& v : x) v *= 1.0e-4F;
    for (std::size_t r = 0; r < rows; ++r)
        for (const std::size_t d : dead) x[r * k + d] = 0.0F;
    const auto h = moments(x, rows, k);
    double live_sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) live_sum += h[i * k + i];
    const double live_mean = live_sum / static_cast<double>(k - std::size(dead));
    const auto factor = calib::verified_inverse_factor(h, k);
    bool flags = true, diagonal = true;
    for (std::size_t i = 0; i < k; ++i) {
        const bool is_dead = std::find(std::begin(dead), std::end(dead), i) != std::end(dead);
        flags = flags && (factor.dead[i] != 0U) == is_dead;
        const double expected = (is_dead ? live_mean : h[i * k + i]) + calib::kDefaultDamp * live_mean;
        diagonal = diagonal && std::fabs(factor.h[i * k + i] - expected) <= 1e-12 * expected;
    }
    check(flags, "dead inputs: exactly the zero-diagonal inputs are flagged");
    check(diagonal, "dead inputs take the live mean diagonal and the damping is relative to it");
    check(live_mean < 1.0e-3 && factor.identity_error < calib::kIdentityBound, "dead inputs: the factor of small moments is verified");
    // The damping a live input receives is kDefaultDamp of the live mean, not of a mean pulled up by unit entries.
    double worst = 0.0;
    for (std::size_t i = 0; i < k; ++i)
        if (!factor.dead[i]) worst = std::max(worst, (factor.h[i * k + i] - h[i * k + i]) / live_mean);
    check(std::fabs(worst - calib::kDefaultDamp) < 1e-9, "dead inputs do not inflate the damping of the live ones");
    // Scale invariance: the same rows times a constant give the same dead set and a factor scaled by its inverse.
    auto x4 = x;
    for (auto& v : x4) v *= 4.0F;
    const auto scaled = calib::verified_inverse_factor(moments(x4, rows, k), k);
    bool invariant = scaled.dead == factor.dead;
    for (std::size_t i = 0; invariant && i < k; ++i)
        invariant = std::fabs(scaled.u[i * k + i] * 4.0 - factor.u[i * k + i]) <= 1e-9 * std::fabs(factor.u[i * k + i]);
    check(invariant, "dead inputs: the factor scales with the data (no absolute constant in it)");
    const std::vector<double> none(k * k, 0.0);
    const auto all_dead = calib::verified_inverse_factor(none, k);
    check(std::fabs(all_dead.h[0] - (1.0 + calib::kDefaultDamp)) < 1e-15, "moments without any live input code as the identity");
}

// The start-scale search, the nearest-level guard and the joint tier refit.
void coder_stages(std::mt19937& rng) {
    constexpr std::size_t k = 512, n = 20, rows = 1500;
    const auto x = rotated_inputs(rows, k, rng);
    const auto factor = calib::verified_inverse_factor(moments(x, rows, k), k);
    const auto w = rotated_weights(n, k, rng, true);
    const double* h = factor.h.data();
    const auto row_errors = [&](const std::vector<float>& q, const double* weights) {
        std::vector<double> e(n);
        for (std::size_t r = 0; r < n; ++r) e[r] = calib::output_error(w.data() + r * k, q.data() + r * k, k, weights);
        return e;
    };
    const auto total = [](const std::vector<double>& e) {
        double sum = 0.0;
        for (const double v : e) sum += v;
        return sum;
    };
    for (const unsigned bits : {4U, 6U}) {
        const auto code = [&](const calib::Options& options, const calib::Factor* f, std::vector<calib::RowTrace>* traces = nullptr) {
            if (bits == 4U) return dequantise(calib::quantise<4>(w.data(), n, k, calib::fit_table<4>(w.data(), n, k), f, nullptr, options, 2U, traces));
            return dequantise(calib::quantise<6>(w.data(), n, k, calib::fit_table<6>(w.data(), n, k), f, nullptr, options, 2U, traces));
        };
        // Plain nearest-level coding at peak / top level: the baseline nothing may end above.
        calib::Options nearest;
        nearest.feedback = nearest.refit = nearest.joint_tiers = nearest.rtn_guard = false;
        nearest.cd_sweeps = 0U;
        nearest.scale_points = 1U;
        const auto e_nearest = row_errors(code(nearest, &factor), h);
        // Joint refit against the refit that keeps the codes, everything else equal: the joint refit alone, and the
        // default, which runs both stages from the same start and keeps the lower row.
        calib::Options frozen, joint, joint_alone;
        frozen.joint_tiers = false;
        joint_alone.frozen_guard = false;
        std::vector<calib::RowTrace> frozen_trace, joint_trace, alone_trace;
        const auto q_frozen = code(frozen, &factor, &frozen_trace);
        const auto q_alone = code(joint_alone, &factor, &alone_trace);
        const auto q_joint = code(joint, &factor, &joint_trace);
        const auto e_frozen = row_errors(q_frozen, h), e_alone = row_errors(q_alone, h), e_joint = row_errors(q_joint, h);
        bool monotone = true, first_refit = true, guarded = true, never_above = true, picks_one = true;
        std::size_t kept_frozen = 0;
        for (std::size_t r = 0; r < n; ++r) {
            for (const auto* trace : {&joint_trace[r].error, &alone_trace[r].error}) {
                monotone = monotone && trace->size() == 7U;
                for (std::size_t i = 1; monotone && i < trace->size(); ++i)
                    monotone = (*trace)[i] <= (*trace)[i - 1U] * (1.0 + 1e-12) + 1e-300;
            }
            // Both start from the same coding pass; the first refit is where the two differ.
            const auto& e = alone_trace[r].error;
            first_refit = first_refit && frozen_trace[r].error[0] == e[0] && e[1] <= frozen_trace[r].error[1] * (1.0 + 1e-12);
            guarded = guarded && e_joint[r] <= e_nearest[r] * (1.0 + 1e-6) && e_frozen[r] <= e_nearest[r] * (1.0 + 1e-6);
            // The guarded row is one of the two rows, bit for bit, and the one with the lower output error.
            const auto same = [&](const std::vector<float>& other) {
                return std::equal(q_joint.begin() + static_cast<std::ptrdiff_t>(r * k), q_joint.begin() + static_cast<std::ptrdiff_t>((r + 1U) * k),
                                  other.begin() + static_cast<std::ptrdiff_t>(r * k));
            };
            picks_one = picks_one && (same(q_alone) || same(q_frozen));
            kept_frozen += same(q_frozen) && !same(q_alone) ? 1U : 0U;
            never_above = never_above && e_joint[r] <= std::min(e_frozen[r], e_alone[r]) * (1.0 + 1e-9);
        }
        std::printf("rot-lut%u output error: nearest %.4e, frozen-code tier refit %.4e, joint tier refit alone %.4e (%+.1f %% against frozen), "
                    "guarded %.4e (%.1f %% below frozen, %zu of %zu rows keep the frozen-code stages)\n",
                    bits, total(e_nearest), total(e_frozen), total(e_alone), 100.0 * (total(e_alone) / total(e_frozen) - 1.0), total(e_joint),
                    100.0 * (1.0 - total(e_joint) / total(e_frozen)), kept_frozen, n);
        check(monotone, "joint tier refit: the output error never rises across the stages");
        check(first_refit, "joint tier refit: the first refit ends at or below the refit that keeps the codes, every row");
        check(picks_one, "joint tier refit: every guarded row is the joint row or the frozen-code row, bit for bit");
        check(never_above, "joint tier refit: no row ends above the refit that keeps the codes, nor above the joint refit alone");
        check(total(e_joint) < total(e_frozen) && total(e_joint) <= total(e_alone), "joint tier refit lowers the output error of the matrix");
        check(guarded, "no row ends above plain nearest-level coding");
        // The guard on its own: error feedback and the scale search switched on one at a time over the baseline.
        for (const bool feedback : {false, true})
            for (const unsigned points : {1U, 5U, calib::kMaxScalePoints}) {
                calib::Options o = nearest;
                o.feedback = feedback;
                o.scale_points = points;
                o.rtn_guard = true;
                const auto e = row_errors(code(o, &factor), h);
                bool ok = true;
                for (std::size_t r = 0; r < n; ++r) ok = ok && e[r] <= e_nearest[r] * (1.0 + 1e-9);
                check(ok, "nearest-level guard: the start never has more output error than plain nearest-level coding");
            }
        // Under the plain squared error the search criterion is the error itself: more start scales never lose a row.
        calib::Options one = nearest, nine = nearest;
        nine.scale_points = calib::kMaxScalePoints;
        const auto e_one = row_errors(code(one, nullptr), nullptr), e_nine = row_errors(code(nine, nullptr), nullptr);
        bool searched = true;
        for (std::size_t r = 0; r < n; ++r) searched = searched && e_nine[r] <= e_one[r] * (1.0 + 1e-9);
        std::printf("rot-lut%u weight error, nearest levels: start scale peak / top %.4e, best of 9 %.4e (%.1f %% lower)\n", bits,
                    total(e_one), total(e_nine), 100.0 * (1.0 - total(e_nine) / total(e_one)));
        check(searched && total(e_nine) < total(e_one), "start-scale search lowers the nearest-level error and loses no row");
    }
    calib::Options bad;
    bad.scale_points = 0U;
    check(throws([&] { (void)calib::quantise<4>(w.data(), n, k, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}, nullptr, nullptr, bad); }),
          "a start-scale count outside 1 .. 9 is refused");
}

// A comparison between two fitting trajectories is specific to the input. Standard-library
// normal distributions need not generate the same matrix. Use the specified mt19937 words,
// twelve centered 10-bit uniforms, binary scales and sparse outliers for the 1% regression.
std::vector<float> table_fixture(std::size_t n, std::size_t k) {
    std::mt19937 words(20261209U);
    std::vector<float> w(n * k);
    for (std::size_t r = 0; r < n; ++r) {
        const float spread = static_cast<float>(256U + words() % 768U) / 512.0F;
        for (std::size_t j = 0; j < k; ++j) {
            int sum = -6138;
            for (int i = 0; i < 12; ++i) sum += static_cast<int>(words() >> 22U);
            const float scale = words() % 100U == 0 ? 6.0F : 1.0F;
            w[r * k + j] = static_cast<float>(sum) * (1.0F / 65536.0F) * spread * scale;
        }
    }
    iu4r::rotate_rows(w.data(), n, k);
    return w;
}

template <class Header>
double final_error(const Header& h, const std::vector<float>& w, std::size_t n, std::size_t k, const double* diagonal) {
    const auto q = dequantise(calib::quantise(w.data(), n, k, h, nullptr, diagonal, {}, 2U));
    double sum = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const double diff = static_cast<double>(q[i]) - w[i];
        sum += diagonal[i % k] * diff * diff;
    }
    return sum;
}

// For the variable input, check what the fitter guarantees. On its sampled rows and
// one-sweep objective the winning candidate must be at least as good as the initial grid.
template <unsigned Bits>
void check_fit_objective(const std::vector<float>& w, std::size_t n, std::size_t k, const double* diagonal) {
    constexpr auto count = calib::kTableSampleRows;
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<double> norm(n);
    for (std::size_t i = 0; i < w.size(); ++i) norm[i / k] += static_cast<double>(w[i]) * w[i];
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return norm[a] < norm[b]; });
    std::vector<bool> sampled(n);
    for (std::size_t i = 0; i < count; ++i) sampled[order[(2U * i + 1U) * n / (2U * count)]] = true;
    const auto weighted = calib::fit_table<Bits>(w.data(), n, k, 6U, count, diagonal);
    const auto cost = [&](const auto& h) {
        calib::Options opt;
        opt.feedback = false;
        opt.cd_sweeps = 1U;
        opt.frozen_guard = false;
        const auto image = calib::quantise(w.data(), n, k, h, nullptr, diagonal, opt, 2U);
        double total = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            if (!sampled[r]) continue;
            double error = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                const double scale = static_cast<double>(image.row_scale[r]) * rl::tier_value(image.tier(r, j));
                const double diff = scale * h.level(image.code(r, j)) - w[r * k + j];
                error += diagonal[j] * diff * diff;
            }
            total += error;
        }
        return total;
    };
    check(cost(weighted) <= cost(calib::fit_table<Bits>(w.data(), n, k, 0U, count, diagonal)),
          "table fit retains the best sampled weighted objective");

    // Keep the original all-row comparison visible. Neither the plain trajectory nor
    // the final multi-sweep coder participates in the weighted candidate selection.
    const double plain_error = final_error(calib::fit_table<Bits>(w.data(), n, k), w, n, k, diagonal);
    const double weighted_error = final_error(weighted, w, n, k, diagonal);
    check(std::isfinite(plain_error) && std::isfinite(weighted_error), "table fit: finite all-row errors");
    std::printf("rot-lut%u variable matrix, plain %.12f, weighted %.12f\n", Bits, plain_error, weighted_error);
}

// The table fit: sampled rows by norm, weighted by the input energies, independent of the thread count.
void table_fit(std::mt19937& rng) {
    constexpr std::size_t k = 256, n = 700;  // more rows than the sample
    const auto variable = rotated_weights(n, k, rng, true);
    const auto w = table_fixture(n, k);
    std::vector<double> diagonal(k);
    for (std::size_t j = 0; j < k; ++j) diagonal[j] = j % 32U < 8U ? 40.0 : 0.25;  // a few inputs carry the output energy
    check_fit_objective<4>(variable, n, k, diagonal.data());
    check_fit_objective<6>(variable, n, k, diagonal.data());
    const std::vector<double> ones(k, 1.0);
    for (const unsigned bits : {4U, 6U}) {
        const auto run = [&](auto plain, auto same, auto unit, auto weighted, auto threaded, auto small, auto all) {
            check(*weighted.invalid() == '\0' && *plain.invalid() == '\0', "table fit: valid tables");
            check(plain.table == unit.table, "table fit: unit input energies are the plain squared error");
            check(weighted.table == threaded.table && plain.table == same.table, "table fit independent of the thread count");
            check(small.table == all.table, "table fit: a matrix within the sample uses every row");
            const double e_plain = final_error(plain, w, n, k, diagonal.data());
            const double e_weighted = final_error(weighted, w, n, k, diagonal.data());
            std::printf("rot-lut%u table fit, energy-weighted coding error: plain table %.4e, weighted table %.4e\n", bits, e_plain, e_weighted);
            check(e_weighted <= e_plain * 1.01, "table fitted under the input energies codes no worse under them");
        };
        if (bits == 4U)
            run(calib::fit_table<4>(w.data(), n, k), calib::fit_table<4>(w.data(), n, k, 6U, calib::kTableSampleRows, nullptr, 3U),
                calib::fit_table<4>(w.data(), n, k, 6U, calib::kTableSampleRows, ones.data()),
                calib::fit_table<4>(w.data(), n, k, 6U, calib::kTableSampleRows, diagonal.data()),
                calib::fit_table<4>(w.data(), n, k, 6U, calib::kTableSampleRows, diagonal.data(), 4U),
                calib::fit_table<4>(w.data(), 40U, k, 6U, 40U), calib::fit_table<4>(w.data(), 40U, k, 6U, 4000U));
        else
            run(calib::fit_table<6>(w.data(), n, k), calib::fit_table<6>(w.data(), n, k, 6U, calib::kTableSampleRows, nullptr, 3U),
                calib::fit_table<6>(w.data(), n, k, 6U, calib::kTableSampleRows, ones.data()),
                calib::fit_table<6>(w.data(), n, k, 6U, calib::kTableSampleRows, diagonal.data()),
                calib::fit_table<6>(w.data(), n, k, 6U, calib::kTableSampleRows, diagonal.data(), 4U),
                calib::fit_table<6>(w.data(), 40U, k, 6U, 40U), calib::fit_table<6>(w.data(), 40U, k, 6U, 4000U));
    }
    check(throws([&] { (void)calib::fit_table<4>(w.data(), n, k, 6U, 0U); }), "table fit refuses an empty sample");
}

void coder_monotone(std::mt19937& rng) {
    constexpr std::size_t k = 512, n = 24, rows = 1500;
    const auto x = rotated_inputs(rows, k, rng);
    const auto factor = calib::verified_inverse_factor(moments(x, rows, k), k);
    const auto w = rotated_weights(n, k, rng, true);
    for (const unsigned bits : {4U, 6U}) {
        std::vector<calib::RowTrace> traces;
        std::vector<float> q, q_rtn, q_fed;
        calib::Options rtn, fed;
        rtn.feedback = rtn.refit = fed.refit = false;
        rtn.cd_sweeps = fed.cd_sweeps = 0U;
        if (bits == 4U) {
            const auto header = calib::fit_table<4>(w.data(), n, k);
            q = dequantise(calib::quantise<4>(w.data(), n, k, header, &factor, nullptr, {}, 3U, &traces));
            q_rtn = dequantise(calib::quantise<4>(w.data(), n, k, header, &factor, nullptr, rtn));
            q_fed = dequantise(calib::quantise<4>(w.data(), n, k, header, &factor, nullptr, fed));
            const auto one = calib::quantise<4>(w.data(), n, k, header, &factor, nullptr, {}, 1U);
            check(dequantise(one) == q, "coder independent of the thread count");
        } else {
            const auto header = calib::fit_table<6>(w.data(), n, k);
            q = dequantise(calib::quantise<6>(w.data(), n, k, header, &factor, nullptr, {}, 3U, &traces));
            q_rtn = dequantise(calib::quantise<6>(w.data(), n, k, header, &factor, nullptr, rtn));
            q_fed = dequantise(calib::quantise<6>(w.data(), n, k, header, &factor, nullptr, fed));
        }
        bool monotone = true, consistent = true, strict = true;
        double e_rtn = 0.0, e_fed = 0.0, e_final = 0.0, signal = 0.0;
        const std::vector<float> zero(k, 0.0F);
        for (std::size_t r = 0; r < n; ++r) {
            const auto& e = traces[r].error;
            monotone = monotone && e.size() == 7U;  // coding pass, then (refit, sweep) x 3
            for (std::size_t i = 1; monotone && i < e.size(); ++i) monotone = e[i] <= e[i - 1U] * (1.0 + 1e-12) + 1e-300;
            // The trace is carried in double; the image stores FP32 products (a relative 2^-24 on values whose error is
            // 1e-2 .. 1e-3 of them), hence the 1e-3 agreement.
            const double independent = calib::output_error(w.data() + r * k, q.data() + r * k, k, factor.h.data());
            consistent = consistent && !e.empty() && std::fabs(e.back() - independent) <= 1e-3 * independent + 1e-30;
            strict = strict && !e.empty() && e.back() < e.front();
            e_final += independent;
            e_rtn += calib::output_error(w.data() + r * k, q_rtn.data() + r * k, k, factor.h.data());
            e_fed += calib::output_error(w.data() + r * k, q_fed.data() + r * k, k, factor.h.data());
            signal += calib::output_error(zero.data(), w.data() + r * k, k, factor.h.data());
        }
        std::printf("rot-lut%u output error / signal: nearest %.3e, + feedback %.3e, + refit and 3 sweeps %.3e (%.1f %% below feedback)\n",
                    bits, e_rtn / signal, e_fed / signal, e_final / signal, 100.0 * (1.0 - e_final / e_fed));
        check(monotone, "output error never rises across coding, refits and descent sweeps");
        check(consistent, "traced error = independently computed output error");
        check(strict, "refit and descent lower every row's error");
        check(e_fed < e_rtn && e_final < e_fed, "feedback beats nearest; refit and descent beat feedback");
    }
    // Without moments the coder minimises the plain squared error and still never rises.
    std::vector<calib::RowTrace> traces;
    const auto plain = calib::quantise<4>(w.data(), n, k, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}, nullptr, nullptr, {}, 2U, &traces);
    bool ok = true;
    const auto q = dequantise(plain);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t i = 1; i < traces[r].error.size(); ++i) ok = ok && traces[r].error[i] <= traces[r].error[i - 1U] * (1.0 + 1e-12);
        const double independent = calib::output_error(w.data() + r * k, q.data() + r * k, k, nullptr);
        ok = ok && std::fabs(traces[r].error.back() - independent) <= 1e-3 * independent;
    }
    check(ok, "identity moments: monotone and consistent");
    std::vector<float> zeros(2U * k, 0.0F);
    const auto empty = calib::quantise<4>(zeros.data(), 2U, k, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table});
    check(empty.row_scale[0] == 0.0F && empty.value(1U, 17U) == 0.0F, "an all-zero row codes as zero");
    zeros[3] = std::nanf("");
    check(throws([&] { (void)calib::quantise<4>(zeros.data(), 2U, k, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}); }),
          "a non-finite weight is refused");
}

void routed_cone(std::mt19937& rng) {
    constexpr std::size_t k = 256, experts = 4, rows = 900;
    const auto x = rotated_inputs(rows, k, rng);
    calib::RoutedConeMoments bank(experts, k);
    std::uniform_real_distribution<double> gate(0.05, 0.6);
    // Expert 0 sees most rows, expert 1 a handful (a cone: only rows with a positive first coordinate), expert 2 none.
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = x.data() + r * k;
        bank.add_pooled(row);
        if (r % 10U != 0U) bank.add_routed(0U, gate(rng), row);
        if (row[0] > 0.0F && bank.rows(1U) < 12U) bank.add_routed(1U, gate(rng), row);
    }
    const double tau = calib::cone_tau(k);
    check(calib::cone_tau(2048U) == 512.0 && tau == 128.0, "tau 512 / 128 by width");
    const auto mean_diagonal = [&](const std::vector<double>& h) {
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i) sum += h[i * k + i];
        return sum / static_cast<double>(k);
    };
    const auto hot = bank.shrunk(0U, tau), rare = bank.shrunk(1U, tau), unseen = bank.shrunk(2U, tau), pool = bank.shrunk(3U, 0.0, 0.0);
    bool ok = true;
    for (const auto* h : {&hot, &rare, &unseen}) {
        ok = ok && std::fabs(mean_diagonal(*h) - (1.0 + calib::kDefaultDamp)) < 1e-9;
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < i; ++j) ok = ok && (*h)[i * k + j] == (*h)[j * k + i];
    }
    check(ok, "shrunk moments: symmetric, unit mean diagonal plus damp");
    // Distance to the pooled moments grows with the expert's own rows.
    const auto distance = [&](const std::vector<double>& h) {
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < k; ++j) {
                const double d = h[i * k + j] - (i == j ? calib::kDefaultDamp : 0.0) - pool[i * k + j];
                sum += d * d;
            }
        return std::sqrt(sum);
    };
    check(distance(unseen) < 1e-9, "an expert without rows takes the pooled moments");
    check(distance(rare) > 0.0 && distance(rare) < distance(hot) * 12.0 / (12.0 + tau) * 40.0, "a rare expert stays near the pool");
    check(bank.rows(0U) == 810U && bank.rows(1U) == 12U && bank.pooled_rows() == rows, "row counts");
    // Every shrunk matrix factors and passes the identity check, the unseen and the 12-row expert included.
    for (const auto* h : {&hot, &rare, &unseen}) {
        const auto factor = calib::verified_inverse_factor(*h, k, 0.0);
        check(factor.identity_error < calib::kIdentityBound, "shrunk moments pass the factor identity");
    }
    calib::RoutedConeMoments none(2U, k);
    check(throws([&] { (void)none.shrunk(0U, tau); }), "a bank without pooled rows is refused");
    // The squared gate weights the rows: one row at gate g gives g^2 x x^T before normalisation.
    calib::RoutedConeMoments one(1U, k);
    one.add_pooled(x.data());
    one.add_routed(0U, 0.5, x.data());
    const auto own = one.shrunk(0U, 0.0, 0.0);
    check(std::fabs(own[0] - pool[0] * 0.0 - static_cast<double>(x[0]) * static_cast<double>(x[0]) /
                                 (std::inner_product(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(k), x.begin(), 0.0) / static_cast<double>(k))) < 1e-6,
          "tau = 0 keeps the expert's own normalised moments");
}

// The cone shrinkage from full moment matrices (the layout of a statistics file) is the accumulator's, bit for bit.
void cone_from_full_moments(std::mt19937& rng) {
    constexpr std::size_t k = 256, rows = 500;
    const auto x = rotated_inputs(rows, k, rng);
    calib::RoutedConeMoments bank(3U, k);
    std::vector<double> own, pooled;
    std::uniform_real_distribution<double> gate(0.05, 0.6);
    std::uint64_t routed = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        bank.add_pooled(x.data() + r * k);
        calib::accumulate_weighted(x.data() + r * k, k, 1.0, pooled);
        if (r % 9U == 0U) {
            const double g = gate(rng);
            bank.add_routed(1U, g, x.data() + r * k);
            calib::accumulate_weighted(x.data() + r * k, k, g * g, own);
            ++routed;
        }
    }
    const double tau = calib::cone_tau(k);
    check(bank.effective_rows(1U) > 0.0 && bank.effective_rows(1U) < static_cast<double>(routed),
          "Kish n_eff is strictly below raw row count for unequal router gates");
    check(calib::shrink_cone_moments_effective(own, bank.effective_rows(1U), pooled, k, tau) == bank.shrunk(1U, tau),
          "cone from full moments with Kish n_eff == accumulator, an expert with rows");
    check(calib::shrink_cone_moments({}, 0U, pooled, k, tau) == bank.shrunk(2U, tau), "cone from full moments == accumulator, an expert without rows");
    // Kish n_eff exact check: equal gates -> n_eff == rows; 500 tiny gates (0.02) + 5 dominant gates (0.60) -> n_eff ~ 5.01.
    {
        calib::RoutedConeMoments kish(2U, k);
        for (std::size_t r = 0; r < 20U; ++r) kish.add_routed(0U, 0.35, x.data() + (r % rows) * k);
        check(std::fabs(kish.effective_rows(0U) - 20.0) < 1e-12, "Kish n_eff equals raw rows for uniform gates");
        for (std::size_t r = 0; r < 500U; ++r) kish.add_routed(1U, 0.02, x.data() + (r % rows) * k);
        for (std::size_t r = 0; r < 5U; ++r) kish.add_routed(1U, 0.60, x.data() + (r % rows) * k);
        check(kish.rows(1U) == 505U && kish.effective_rows(1U) > 5.0 && kish.effective_rows(1U) < 6.5,
              "Kish n_eff catches skewed router gates (505 rows -> ~5.6 effective)");
    }
    // Own-diagonal shrinkage (w2 / down_proj): preserves expert diagonal energy ratios, shrinks off-diagonals by
    // n_eff / (n_eff + tau), gives dead neurons 1 + damp, unseen experts (1 + damp) I, and ignores pooled moments.
    {
        auto x_dead = x;
        for (std::size_t r = 0; r < rows; ++r) x_dead[r * k + 7U] = 0.0F;
        calib::RoutedConeMoments down(2U, k);
        for (std::size_t r = 0; r < 40U; ++r) down.add_routed(0U, 0.4, x_dead.data() + r * k);
        const auto h_down = down.shrunk(0U, tau, calib::kDefaultDamp, calib::ConeTarget::own_diagonal);
        const auto h_unseen = down.shrunk(1U, tau, calib::kDefaultDamp, calib::ConeTarget::own_diagonal);
        const auto factor_down = calib::verified_inverse_factor_reverse(h_down, k, 0.0);
        check(factor_down.identity_error < calib::kIdentityBound, "own-diagonal shrunk moments pass factor identity");
        check(std::fabs(h_down[7U * k + 7U] - (1.0 + calib::kDefaultDamp)) < 1e-12 && h_down[7U * k + 0U] == 0.0,
              "own-diagonal: dead SwiGLU neuron gets 1 + damp and zero off-diagonals");
        check(std::fabs(h_unseen[0] - (1.0 + calib::kDefaultDamp)) < 1e-15 && h_unseen[1] == 0.0,
              "own-diagonal: unseen expert gets isotropic (1 + damp) I without pooled moments");
        const auto h_full_diag = calib::shrink_cone_moments_effective(own, bank.effective_rows(1U), {}, k, tau, calib::kDefaultDamp,
                                                                      calib::ConeTarget::own_diagonal);
        check(h_full_diag == bank.shrunk(1U, tau, calib::kDefaultDamp, calib::ConeTarget::own_diagonal),
              "own-diagonal from full moments (empty pool) == accumulator");
    }
    check(throws([&] { (void)calib::shrink_cone_moments(own, routed, std::vector<double>(k * k, 0.0), k, tau); }) &&
              throws([&] { (void)calib::shrink_cone_moments(own, routed, pooled, k + 1U, tau); }) &&
              throws([&] { (void)calib::shrink_cone_moments(own, routed, pooled, k, -1.0); }),
          "cone from full moments refuses zero pooled moments, a wrong width and a negative tau");
}

void iso_var(std::mt19937& rng) {
    constexpr std::size_t k = 256, n = 12, rows = 600;
    const auto x = rotated_inputs(rows, k, rng);
    const auto factor = calib::verified_inverse_factor(moments(x, rows, k), k);
    const auto w = rotated_weights(n, k, rng, false);
    const auto header = calib::fit_table<4>(w.data(), n, k);
    const std::vector<float> zero(k, 0.0F);
    const auto energy = [&](const float* v) { return calib::output_error(zero.data(), v, k, factor.h.data()); };
    for (const double alpha : {1.0, calib::kIsoVarAlpha}) {
        auto image = calib::quantise<4>(w.data(), n, k, header, &factor);
        const auto before = dequantise(image);
        // Limits far apart: the correction itself.
        const double mean = calib::iso_var_head(image, w.data(), factor.h.data(), alpha, 2U, 1.0e-6, 1.0e6);
        const auto after = dequantise(image);
        bool ok = std::isfinite(mean) && mean > 0.5 && mean < 2.0;
        for (std::size_t r = 0; r < n; ++r) {
            const double target = energy(w.data() + r * k), was = energy(before.data() + r * k), now = energy(after.data() + r * k);
            // log variance moves the fraction alpha of the way to the source row's
            ok = ok && std::fabs(std::log(now / was) - alpha * std::log(target / was)) < 1e-4;
        }
        check(ok, alpha == 1.0 ? "alpha = 1 restores the output variance" : "alpha = 0.75 restores three quarters (log scale)");
    }
    // The applied correction is bounded: rows coded far too small or too large move by the limit, the others as before.
    {
        auto image = calib::quantise<4>(w.data(), n, k, header, &factor);
        image.row_scale[1] *= 0.5F;   // wants a factor near 2
        image.row_scale[2] *= 1.25F;  // wants a factor near 0.8
        auto unbounded = image;
        const auto scales = image.row_scale;
        (void)calib::iso_var_head(unbounded, w.data(), factor.h.data(), 1.0, 1U, 1.0e-6, 1.0e6);
        const double mean = calib::iso_var_head(image, w.data(), factor.h.data(), 1.0, 2U);
        bool ok = mean >= calib::kIsoVarMin && mean <= calib::kIsoVarMax;
        for (std::size_t r = 0; r < n; ++r) {
            const double wanted = static_cast<double>(unbounded.row_scale[r]) / static_cast<double>(scales[r]);
            const double applied = static_cast<double>(image.row_scale[r]) / static_cast<double>(scales[r]);
            const double expected = std::min(calib::kIsoVarMax, std::max(calib::kIsoVarMin, wanted));
            ok = ok && std::fabs(applied - expected) < 1e-6;
        }
        const double low = static_cast<double>(image.row_scale[2]) / static_cast<double>(scales[2]);
        const double high = static_cast<double>(image.row_scale[1]) / static_cast<double>(scales[1]);
        check(ok && std::fabs(high - calib::kIsoVarMax) < 1e-6 && std::fabs(low - calib::kIsoVarMin) < 1e-6,
              "iso-var correction applied within [0.98, 1.12], every row");
        check(throws([&] { (void)calib::iso_var_head(image, w.data(), factor.h.data(), 1.0, 1U, 1.1, 1.2); }) &&
                  throws([&] { (void)calib::iso_var_head(image, w.data(), factor.h.data(), 1.0, 1U, 0.9, 0.95); }),
              "iso-var limits that exclude 1 are refused");
    }
    check(calib::iso_var_factor(zero.data(), zero.data(), k, nullptr) == 1.0, "zero rows leave the scale alone");
    const float p[4] = {0.5F, 0.25F, 0.25F, 0.0F};
    check(std::fabs(calib::softmax_uncertainty(p, 4U) - 0.625) < 1e-12, "head row weight 1 - sum p^2");
}

// The coder's bytes, pinned (tests/rot_lut_coder_golden.hpp): digests written by the coder before its exact fast
// paths (the cell tables of the quotient searches, the hinted and pruned tier search, the side-by-side tier refit
// without moments), equal on GCC and MSVC builds. Threads 1 .. 3 in turn: the bytes never depend on them.
constexpr std::uint64_t kCoderGolden[] = {
    0x4620aec992a60094ULL, 0xfee4495c07fa3a44ULL, 0xef41bcd9f88d28fbULL, 0x4bcfa4515c32872dULL,
    0xe931de5c4c77d766ULL, 0xfae1e5125a71138aULL, 0x7f02babedbbcf2c3ULL, 0xfa5fea2b16c8d2dfULL,
    0x2204727fdee0e58bULL, 0xe604e8993751ff2aULL, 0x27aa0fbcb2158b99ULL, 0x4781a16650b2731dULL,
    0x9c09b74c17eceb2fULL, 0x5488eb696533e5d0ULL, 0x082f57f74058a52bULL, 0xdfd27d770966c20eULL,
    0x834faca187b8dbf5ULL, 0xa496708b5051678fULL, 0x8278520e28a77582ULL, 0x4ca15be6864dbba8ULL,
    0xf988b938330183a5ULL, 0x32b9db3622381486ULL, 0x6c6dd1beabe9718cULL, 0x621cbf3aceb2be34ULL,
    0x6f833a47e4453d59ULL, 0xac0af89f0fa1c3efULL, 0x9da6bcb2d2c3c453ULL, 0x993798456ed4ad71ULL,
    0x01d3f611db3dcd61ULL, 0xe45c244a34bb5b93ULL, 0x704e2b817a6dcdbcULL, 0xcb32810c91cf3707ULL,
    0xca6dcd51aaa4030cULL, 0xf87fc8898f376c5bULL, 0x27dd49970ca1d8e7ULL, 0x04207eb87d20bf2dULL,
    0x3ff22afac0d1b23bULL, 0x46d72b6e1ace17f8ULL, 0xa4f0d98b075a72deULL, 0xedbaa50611e14581ULL,
    0xa84c3a1313bdcb3cULL, 0xf1a6bb9df0729f69ULL, 0x91d337857c93bc8fULL, 0x03f600faf0767737ULL,
    0x99636e996caaa99eULL, 0xf5eaaa4cb1be08afULL, 0xd76747ac45ef16a5ULL, 0x76fa1d924ed6e38aULL,
    0x088a6e3749e72864ULL, 0xa5a43ac76d94b9b6ULL, 0x2bd5035d65b79f59ULL, 0x28f5f919d5eb31b0ULL,
    0xf4c1e73c0a0d84d8ULL, 0xc484133e5c620e0bULL, 0x979410982fe2e48eULL, 0x8f4a13020d809a23ULL,
    0x883d9858600aeb9eULL, 0x1d276b99d00a0d7eULL, 0xdd71a7a548fa3e74ULL, 0x1f09b840e8c0a3a8ULL,
    0xeff760f853b64510ULL, 0xd8be6ecf592c83afULL, 0x2095b804bb9ebfa9ULL, 0x1af4e2feadb954ccULL,
    0xbe9fe8fca019351bULL, 0x95e13fc450538f5eULL, 0xb94080c5c4a35045ULL, 0x052a30da1297de90ULL,
    0xf889a1f80e0c6581ULL, 0x7cc9de7d82bd6e5dULL, 0x62293cc83c1c0079ULL, 0x5c6f10becd6a02eeULL,
    0x6a64fcec6b29048bULL, 0xe9a01cf98b21ffeeULL, 0xb1220bdc072a352bULL, 0x6c0e5a6967aa22ccULL,
    0xe281d9b38fdb074eULL, 0xc09c3041166ea68dULL, 0x7fc0b393f9eda5afULL, 0xf7a35e91c6461c5aULL,
    0xb04e210cbdafa193ULL, 0x8c999c5476ab86c2ULL, 0xdec2cca374b5a8cbULL, 0x581cdd7145e9b999ULL,
    0x744d83282a9dd4f6ULL, 0x9f28ae5c1f7e7192ULL, 0x7d95fd69172adb55ULL, 0x010bb58de652e91eULL,
    0x174446ee2b60d1f9ULL, 0xcc9653c52128f4f7ULL, 0x28b7613f093db087ULL, 0x8b4a75c61ef6d6c8ULL,
    0x4ebccc538af7826cULL, 0x616dcdce6b9533d8ULL, 0xf37b4bd44eec58cdULL, 0x0461804fc223c8ceULL,
    0x5a1d320e4e22f052ULL, 0x2b9e2811f1380e1eULL, 0xfee8a9e37a14215eULL, 0xa1a4094c4a1c5a2dULL,
    0x5cc5746fd811071bULL, 0x47471de38bb6c3aeULL, 0x2bd7e37b5b4753ceULL, 0xa3c52a1fd3b79fabULL,
    0x04075fb1f0fb5794ULL, 0xfb7f320bc5b833d0ULL, 0x076139d9b743d908ULL, 0xee611caf15cb9fd5ULL,
    0xf20881f213ec0e5dULL, 0x76abaf8190d8ee4bULL, 0xd5bc731fa5189a08ULL, 0x2fce234e08a95fd6ULL,
    0x2e5b8737dc9001c7ULL, 0xb5eaab56be206e68ULL, 0xae9378892df6bebbULL, 0x980d3a65c32d4861ULL,
    0x54d4bada2cd0c6acULL, 0x880e029a9fa2eec1ULL, 0xb595aca96b5eace1ULL, 0xa564a2c3d2db85ddULL,
    0x435283506d346ee6ULL, 0x8a79e54fa53ef149ULL, 0x0f25c4c6972c3332ULL, 0x49ef4bff2b6b266bULL,
    0xa2ac1eb3eefa58b0ULL, 0xbbdbeb31d3afeb22ULL, 0x19b09db9e28151e4ULL, 0x104fc7e041f6efe6ULL,
    0x7949bd015729efe0ULL, 0x3fc671ab55928130ULL, 0xd248a14cb7abc518ULL, 0x8ac86e7ef589c60aULL,
    0x3732398e2f18fc3aULL, 0xa9e74551ba40dfbbULL, 0x83031366ff124747ULL, 0xf2f33ca6ccf02427ULL,
    0x34ecffd7231cb778ULL, 0xa41a5f6dc35b901fULL, 0xbb078a6a74832bf6ULL, 0xa691d7e17ad2000bULL,
    0xae4244e7984ae3e5ULL, 0x11dbae7946589dc8ULL, 0x76c3a7d8c1d11e1bULL, 0xc3d91dc677b12143ULL,
    0xa85ce61283e7201bULL, 0x7ca7de1da36cc2a6ULL, 0x6bec2f0c5f2c0756ULL, 0x914f53ad2cab2067ULL,
    0x558d2aa58c8ca7b8ULL, 0x4029f9a683d25576ULL, 0x0acb397cba847cc6ULL, 0x4deca9dc5f4bf30bULL,
    0x1daa03e8ea99988bULL, 0x6d371e716d606ad2ULL, 0x88d9813dd558623cULL, 0xd8e1616bfafeb3ecULL,
    0x703743c2c30640ccULL, 0x63c38bab1c6dcd83ULL, 0xf2f59d2d243202b7ULL, 0xbac600c5cf39c971ULL,
    0xc33f55c25fa50fd0ULL, 0x232b3086721c28a7ULL, 0xa657f3bb2db123f9ULL, 0x626e1a11e3930493ULL,
    0x6fcd1c40147c498fULL, 0x188c051f160b8044ULL, 0x6106fbd3595a436cULL, 0x5513f7eb40bb3215ULL,
    0x0bcfe44506010c07ULL, 0xd8061bc51d2fe5f1ULL, 0x9cb6f15b3dcf9213ULL, 0xe0bfa76c5da811f9ULL,
    0xca5dc47944db6b7dULL, 0x918c87a6d57a9e8cULL, 0x4b953a021ac7d71bULL, 0x558c048c771310c0ULL,
    0xcf0f4e18a7293bafULL, 0x8709babf91b34d78ULL, 0x8dee073b414c7281ULL, 0x5190f641b2528fb1ULL,
    0x89fdcf56dff49e23ULL, 0x7c330bb2862b6ec9ULL, 0xe4415476d8f9b72cULL, 0x79b13ddc717e8553ULL,
    0x3959045cd5a3abf1ULL, 0x2a419423c98d0bf4ULL, 0x3a578a225950f5daULL, 0x81954fcc0db00d8bULL,
    0x376a879a90ca95ccULL, 0x2e6cca77264fc2c0ULL, 0x5b7eac46a6890ed0ULL, 0x099898f638813c01ULL,
    0x82f12dc7d715d177ULL, 0xa0d7db10a3b7b0dcULL,
};

void coder_golden() {
    const auto cases = rot_lut_golden::cases();
    check(cases.size() == std::size(kCoderGolden), "golden coder cases match the pinned table");
    unsigned wrong = 0;
    for (std::size_t i = 0; i < cases.size() && i < std::size(kCoderGolden); ++i) {
        const auto& c = cases[i];
        const std::uint64_t h = rot_lut_golden::run(c, 1U + static_cast<unsigned>(i % 3U));
        if (h == kCoderGolden[i]) continue;
        ++wrong;
        std::printf("golden case %zu (bits %u kind %u %u x %u mode %u variant %u): %016llx, pinned %016llx\n", i, c.bits, c.kind,
                    c.n, c.k, c.mode, c.variant, static_cast<unsigned long long>(h), static_cast<unsigned long long>(kCoderGolden[i]));
    }
    check(wrong == 0U, "the coder writes the pinned bytes for every golden case");
}

}  // namespace

int main() {
    std::mt19937 rng(20261209U);
    format_constants();
    storage_round_trip<4>(rng);
    storage_round_trip<6>(rng);
    decode_words(rng);
    codebooks(rng);
    decode_words6(rng);
    activation_pack(rng);
    schedule_identity<4>(rng);
    schedule_identity<6>(rng);
    tile_plan_maps();
    tile_plan_identity<4>(rng);
    tile_plan_identity<6>(rng);
    error_against_uniform(rng);
    inverse_identity(rng);
    dead_channels(rng);
    coder_monotone(rng);
    coder_stages(rng);
    table_fit(rng);
    routed_cone(rng);
    cone_from_full_moments(rng);
    iso_var(rng);
    coder_golden();
    if (failures == 0) std::printf("rot_lut_g32_host_tests: all passed\n");
    return failures == 0 ? 0 : 1;
}
