// Exchange row fold (xport/row_fold.hpp), wire formats (xport/exchange_format.hpp) and block-aligned split frames
// (xport/split_frame.hpp).
//   - sum_f32: the vectorised host sum equals a one-addition-per-element scalar oracle bit for bit, on raw bit patterns
//     (every exponent, subnormals, signed zeros, infinities) and at every tail length.
//   - every wire format: rank 0 and rank 1 hold the same sum bit for bit, on the device join's reference
//     (exchange_peer_sum) and on the progress thread's fold (fold_rows), and both equal a scalar oracle that widens with
//     the format's decode and adds once. f32 leaves the partial's bytes untouched and is the plain FP32 sum.
//   - a split head / fold carried by a recorded round stays pending when the round does not launch; the device join /
//     pack admission rules; a split pack is the bytes of the unsplit message.
//   - the in-place local round (round_exchange) is widen(pack) bit for bit, with BF16 RNE against an integer oracle.
//   - a subnormal-scale group decodes to the two-rounding word on every path (a recorded contraction witness).
//   - a split-producer chunk frame with a block-aligned head carries, per scale group, the values of the unsplit
//     message, and folds into the chunk-major layout its consumers index.
#include "xport/row_fold.hpp"
#include "xport/split_frame.hpp"
#include "xport/zero_copy_grant.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace x = strix::xport;
namespace bp = strix::dist::block_partials;
using Format = x::ExchangeFormat;
using x::RowFold;

std::uint32_t bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}
float from(std::uint32_t u) {
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
}
template<class Error, class Call>
bool throws(Call&& call) {
    try {
        call();
    } catch (const Error&) {
        return true;
    }
    return false;
}

struct Random {
    std::uint64_t z = 0x9e3779b97f4a7c15ULL;
    std::uint64_t next() {
        z ^= z << 13U;
        z ^= z >> 7U;
        z ^= z << 17U;
        return z;
    }
    // Uniform in [-1, 1).
    float unit() { return static_cast<float>(static_cast<std::int32_t>(next() >> 32U)) * 0x1p-31F; }
};

constexpr std::array<Format, 6> kFormats{Format::f32, Format::bf16, Format::f16, Format::i8b64, Format::i6b64, Format::i4b64};

// Partials with every scale class a group can have: ordinary activations, a zero group, a subnormal group (the block
// decode then works in units of 2^-149), tiny and large groups, and single outliers that set a group's scale.
std::vector<float> partial(Random& rng, std::size_t elems, Format f) {
    const bool half = f == Format::f16;
    std::vector<float> v(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        const std::size_t group = i / bp::kValues;
        float value = rng.unit() * 4.0F;
        switch (group % 8U) {
        case 1: value = 0.0F; break;
        case 2: value = half ? value * 0x1p-20F : from(static_cast<std::uint32_t>(rng.next()) & 0x807fffffU); break;
        case 3: value *= half ? 0x1p-12F : 0x1p-100F; break;
        case 4: value *= half ? 0x1p12F : 0x1p100F; break;
        case 5: if (i % bp::kValues == 7U) value *= 4096.0F; break;
        case 6: value = i % 2U == 0 ? -0.0F : value; break;
        default: break;
        }
        v[i] = value;
    }
    return v;
}

std::vector<std::byte> pack(Format f, const std::vector<float>& values) {
    std::vector<std::byte> wire(x::exchange_payload_bytes(f, 1, values.size()));
    expect(x::pack_exchange(f, values, wire), std::string("pack refused finite values: ") + x::exchange_format_name(f));
    return wire;
}

// Scalar oracle: widen each rank with the format's decode, then one binary32 addition, rank 0 first.
std::vector<float> oracle_sum(Format f, const std::vector<std::byte>& rank0, const std::vector<std::byte>& rank1, std::size_t elems) {
    std::vector<float> a(elems), b(elems), out(elems);
    x::widen_exchange(f, rank0, a);
    x::widen_exchange(f, rank1, b);
    for (std::size_t i = 0; i < elems; ++i) {
        volatile float p0 = a[i], p1 = b[i];
        volatile float s = p0 + p1;
        out[i] = s;
    }
    return out;
}

std::size_t differences(const std::vector<float>& got, const std::vector<float>& want, std::size_t count) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float r = want[i];
        if (r != r ? got[i] == got[i] : bits(got[i]) != bits(r)) ++bad;
    }
    return bad;
}

void sum_f32() {
    const std::size_t n = std::size_t{1} << 22;
    std::vector<float> a(n), b(n), out(n + 1), ref(n);
    std::uint64_t z = 0x9e3779b97f4a7c15ULL;
    for (std::size_t i = 0; i < n; ++i) {
        z ^= z << 13U;
        z ^= z >> 7U;
        z ^= z << 17U;
        std::uint32_t ua = static_cast<std::uint32_t>(z), ub = static_cast<std::uint32_t>(z >> 32U);
        switch (i % 8) {
        case 1: ub = (ub & 0x807fffffU) | (ua & 0x7f800000U); break;  // same exponent
        case 2: ub = ua ^ 0x80000000U; break;                         // exact cancellation
        case 3: ua &= 0x807fffffU; ub &= 0x807fffffU; break;          // subnormals
        case 4: ua &= 0x80000000U; ub &= 0x80000000U; break;          // signed zeros
        default: break;
        }
        a[i] = from(ua);
        b[i] = from(ub);
        volatile float p = a[i], q = b[i];  // scalar oracle: one binary32 addition
        volatile float s = p + q;
        ref[i] = s;
    }
    auto check = [&](std::size_t offset, std::size_t count, bool shaped) {
        const float guard = from(0x7fc01234U);
        for (std::size_t i = 0; i <= count; ++i) out[i] = guard;
        if (shaped) x::fold_rows(RowFold::sum_f32, out.data(), a.data() + offset, b.data() + offset, x::RowFoldShape{count, 0});
        else x::fold_rows(RowFold::sum_f32, out.data(), a.data() + offset, b.data() + offset, count * 4);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const float r = ref[offset + i];
            if (r != r ? out[i] == out[i] : bits(out[i]) != bits(r)) ++bad;
        }
        if (bits(out[count]) != 0x7fc01234U) ++bad;  // nothing written past the message
        expect(bad == 0, "row_fold f32: " + std::to_string(bad) + " differences at offset " + std::to_string(offset) +
                             " count " + std::to_string(count));
    };
    check(0, n, false);
    check(0, n, true);
    for (std::size_t count = 0; count <= 70; ++count) check(count * 3 + 1, count, count % 2U == 0);
    // RowFold::none leaves the output untouched.
    out[0] = 7.0F;
    x::fold_rows(RowFold::none, out.data(), a.data(), b.data(), 64);
    x::fold_rows(RowFold::none, out.data(), a.data(), b.data(), x::RowFoldShape{16, 0});
    expect(out[0] == 7.0F, "RowFold::none wrote the output");
}

// Wire sizes: the ratios the formats are named for, and the fold <-> format maps.
void format_sizes() {
    constexpr std::size_t group = bp::kValues;
    static_assert(x::exchange_payload_bytes(Format::f32, 1, group) == 256);
    static_assert(x::exchange_payload_bytes(Format::bf16, 1, group) == 128);   // 2x
    static_assert(x::exchange_payload_bytes(Format::f16, 1, group) == 128);
    static_assert(x::exchange_payload_bytes(Format::i8b64, 1, group) == 68);   // 256 / 68 = 3.765x
    static_assert(x::exchange_payload_bytes(Format::i6b64, 1, group) == 52);   // 4.923x
    static_assert(x::exchange_payload_bytes(Format::i4b64, 1, group) == 36);   // 256 / 36 = 7.111x
    static_assert(256 * 1000 / 68 == 3764 && 256 * 1000 / 36 == 7111);
    for (const Format f : kFormats) {
        const RowFold op = x::row_fold_for(f);
        expect(op != RowFold::none && x::row_fold_format(op) == f, "fold <-> format map");
        for (const std::size_t elems : {std::size_t{1}, std::size_t{63}, std::size_t{64}, std::size_t{65}, std::size_t{4096}, std::size_t{8U * 6144U}}) {
            expect(x::exchange_segment_bytes(f, elems) == x::exchange_payload_bytes(f, 1, elems), "segment bytes == payload bytes");
            expect(x::row_fold_wire_bytes(op, {elems, 0}) == x::exchange_payload_bytes(f, 1, elems), "fold wire bytes");
        }
    }
    expect(x::row_fold_for(Format::f32) == RowFold::sum_f32 && x::row_fold_format(RowFold::none) == Format::f32, "f32 fold");
}

// Host words of the 16-bit formats against the compiler's own conversions.
void half_words() {
#if defined(__FLT16_MANT_DIG__) && !defined(_MSC_VER)
    Random rng;
    std::size_t bad_round = 0, bad_widen = 0;
    const auto round_ok = [&](std::uint32_t word) {
        const float value = from(word);
        if (value != value) return;  // NaN payloads are outside the contract
        const auto h = static_cast<_Float16>(value);
        std::uint16_t want;
        std::memcpy(&want, &h, 2);
        if (x::round_exchange_f16(word) != want) ++bad_round;
        const bool overflow = __builtin_isinf(static_cast<float>(h)) && !__builtin_isinf(value);
        if (x::exchange_f16_overflow(word) != overflow) ++bad_round;
    };
    for (std::uint32_t exponent = 0; exponent < 256U; ++exponent)
        for (const std::uint32_t mantissa : {0x000000U, 0x000001U, 0x000fffU, 0x001000U, 0x001001U, 0x002000U, 0x003000U,
                                             0x7fefffU, 0x7ff000U, 0x7ff001U, 0x7fffffU, 0x400000U, 0x3fffffU})
            for (const std::uint32_t sign : {0U, 0x80000000U}) round_ok(sign | (exponent << 23U) | mantissa);
    for (unsigned i = 0; i < 2000000U; ++i) round_ok(static_cast<std::uint32_t>(rng.next()));
    for (std::uint32_t h = 0; h < 0x10000U; ++h) {
        _Float16 half;
        const auto word = static_cast<std::uint16_t>(h);
        std::memcpy(&half, &word, 2);
        const float want = static_cast<float>(half);
        if (want != want) continue;
        if (x::widen_exchange_f16_word(word) != bits(want)) ++bad_widen;
        if (x::round_exchange_f16(bits(want)) != word) ++bad_round;  // every binary16 value survives the round trip
    }
    expect(bad_round == 0, "binary16 rounding differs from the compiler's conversion: " + std::to_string(bad_round));
    expect(bad_widen == 0, "binary16 widening differs from the compiler's conversion: " + std::to_string(bad_widen));
#endif
    // bfloat16: round to nearest even, widened by the 16-bit shift.
    expect(x::round_exchange_bf16(bits(1.0F)) == 0x3f80U && bits(x::widen_exchange_bf16(0x3f80U)) == bits(1.0F), "bf16 one");
    expect(x::round_exchange_bf16(0x3f808000U) == 0x3f80U && x::round_exchange_bf16(0x3f818000U) == 0x3f82U, "bf16 ties to even");
    expect(x::exchange_bf16_overflow(0x7f7f8000U) && !x::exchange_bf16_overflow(0x7f7f7fffU), "bf16 overflow bound");
}

// Independent BF16 oracle: the classic integer RNE (add 0x7fff plus the kept LSB), quiet NaN keeping sign and the top
// payload bits. Written without the shared numeric helpers so the codec is checked against a second spelling.
std::uint16_t bf16_oracle(std::uint32_t word) {
    if ((word & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((word >> 16U) | 0x0040U);
    const std::uint64_t biased = std::uint64_t{word} + 0x7fffU + ((word >> 16U) & 1U);
    return static_cast<std::uint16_t>(biased >> 16U);
}

// The in-place local round (round_exchange, the host reference of hip::enqueue_round): RNE ties to even, signed zero,
// subnormals, NaN quieting, overflow counted, and bitwise widen(pack(x)) over every exponent and 2M random words.
void bf16_local_round() {
    expect(bf16_oracle(0x3f808000U) == 0x3f80U && bf16_oracle(0x3f818000U) == 0x3f82U, "oracle ties to even");
    std::size_t bad = 0, bad_image = 0;
    const auto check = [&](std::uint32_t word) {
        const auto h = x::round_exchange_bf16(word);
        if (h != bf16_oracle(word)) ++bad;
        if ((word & 0x7fffffffU) > 0x7f800000U && (h & 0x7fffU) <= 0x7f80U) ++bad;  // NaN stays NaN (quiet)
        std::array<float, 4> v{from(word), from(word), from(word ^ 0x80000000U), 0.0F};
        std::array<float, 4> via = v;
        std::array<std::byte, 8> wire{};
        const bool packed = x::pack_exchange(Format::bf16, via, wire);
        x::widen_exchange(Format::bf16, wire, via);
        const bool rounded = x::round_exchange(Format::bf16, v);
        if (packed != rounded || packed == x::exchange_bf16_overflow(word)) ++bad_image;
        for (unsigned i = 0; i < v.size(); ++i)
            if (bits(v[i]) != bits(via[i])) ++bad_image;
    };
    for (std::uint32_t exponent = 0; exponent < 256U; ++exponent)
        for (const std::uint32_t mantissa : {0x000000U, 0x000001U, 0x007fffU, 0x008000U, 0x008001U, 0x017fffU, 0x018000U,
                                             0x018001U, 0x7f7fffU, 0x7f8000U, 0x7fffffU, 0x400000U, 0x3fffffU})
            for (const std::uint32_t sign : {0U, 0x80000000U}) check(sign | (exponent << 23U) | mantissa);
    Random rng;
    for (unsigned i = 0; i < 2000000U; ++i) check(static_cast<std::uint32_t>(rng.next()));
    expect(bad == 0, "bf16 rounding differs from the integer RNE oracle: " + std::to_string(bad));
    expect(bad_image == 0, "bf16 local round differs from widen(pack): " + std::to_string(bad_image));
    // Fixed points: signed zero, the largest subnormal rounds up into the normal range, max finite overflows.
    std::array<float, 4> fixed{-0.0F, from(0x007fffffU), from(0x7f7fffffU), 1.00390625F};
    expect(!x::round_exchange(Format::bf16, fixed), "a finite overflow is counted");
    expect(bits(fixed[0]) == 0x80000000U && bits(fixed[1]) == 0x00800000U && bits(fixed[2]) == 0x7f800000U &&
               fixed[3] == 1.0F, "bf16 local round fixed points");
    std::array<float, 4> f16{65519.0F, 65520.0F, 1e-8F, -0.0F};
    expect(!x::round_exchange(Format::f16, f16) && f16[0] == 65504.0F && std::isinf(f16[1]) && bits(f16[3]) == 0x80000000U,
           "binary16 local round");
    std::array<float, 4> block{};
    expect(throws<std::invalid_argument>([&] { (void)x::round_exchange(Format::i8b64, block); }), "block formats refused");
}

// Rank 0 == rank 1, device reference == host fold == scalar oracle, for every format and row count.
void rank_parity() {
    Random rng;
    constexpr unsigned width = 4096;
    for (const Format f : kFormats) {
        for (const unsigned rows : {1U, 2U, 4U, 8U}) {
            const std::size_t elems = std::size_t{rows} * width;
            const auto p0 = partial(rng, elems, f), p1 = partial(rng, elems, f);
            const std::array<std::vector<std::byte>, 2> wire{pack(f, p0), pack(f, p1)};
            const auto want = oracle_sum(f, wire[0], wire[1], elems);
            std::array<std::vector<float>, 2> device, host;
            for (unsigned rank = 0; rank < 2U; ++rank) {
                // Each rank holds its own partial in its TX slot and the peer's in its RX slot.
                const auto order = x::peer_order(&wire[rank], &wire[1U - rank], rank);
                device[rank].assign(elems, from(0x7fc00001U));
                x::exchange_peer_sum(f, *order.rank0, *order.rank1, device[rank]);
                host[rank].assign(elems + 1U, from(0x7fc01234U));
                x::fold_rows(x::row_fold_for(f), host[rank].data(), order.rank0->data(), order.rank1->data(), x::RowFoldShape{elems, 0});
                expect(bits(host[rank][elems]) == 0x7fc01234U, "fold wrote past the message");
            }
            const std::string name = std::string(x::exchange_format_name(f)) + " rows " + std::to_string(rows);
            expect(std::memcmp(device[0].data(), device[1].data(), elems * 4U) == 0, "rank 0 != rank 1 (device join): " + name);
            expect(std::memcmp(host[0].data(), host[1].data(), elems * 4U) == 0, "rank 0 != rank 1 (host fold): " + name);
            expect(differences(device[0], want, elems) == 0, "device join differs from the scalar oracle: " + name);
            expect(differences(host[0], want, elems) == 0, "host fold differs from the scalar oracle: " + name);
            if (f == Format::f32) {  // EXACT: the wire is the partial's own bytes and the sum the plain FP32 sum
                expect(std::memcmp(wire[0].data(), p0.data(), elems * 4U) == 0, "f32 wire changed the partial");
                std::size_t bad = 0;
                for (std::size_t i = 0; i < elems; ++i) {
                    volatile float a = p0[i], b = p1[i];
                    volatile float s = a + b;
                    if (bits(host[0][i]) != bits(s)) ++bad;
                }
                expect(bad == 0, "f32 sum is not p0 + p1");
            }
            // The replicated hidden state after the join, x' = x + s, on both ranks.
            std::array<std::uint64_t, 2> digest{};
            for (unsigned rank = 0; rank < 2U; ++rank) {
                std::uint64_t h = 0xcbf29ce484222325ULL;
                for (std::size_t i = 0; i < elems; ++i) {
                    volatile float hidden = p0[i] * 0.5F;
                    volatile float next = hidden + host[rank][i];
                    h = (h ^ bits(next)) * 0x100000001b3ULL;
                }
                digest[rank] = h;
            }
            expect(digest[0] == digest[1], "replicated state digests differ: " + name);
        }
    }
}

// Every message length around the vector widths and the scale group, each packed fold against the oracle.
void fold_lengths() {
    Random rng;
    for (const Format f : kFormats) {
        if (f == Format::f32) continue;
        const RowFold op = x::row_fold_for(f);
        for (std::size_t elems = 1; elems <= 200; ++elems) {
            const auto p0 = partial(rng, elems, f), p1 = partial(rng, elems, f);
            const auto w0 = pack(f, p0), w1 = pack(f, p1);
            const auto want = oracle_sum(f, w0, w1, elems);
            std::vector<float> out(elems + 1U, from(0x7fc01234U));
            x::fold_rows(op, out.data(), w0.data(), w1.data(), x::RowFoldShape{elems, 0});
            expect(differences(out, want, elems) == 0 && bits(out[elems]) == 0x7fc01234U,
                   std::string("fold length ") + std::to_string(elems) + " " + x::exchange_format_name(f));
        }
    }
    // A scale word outside the packer's range still decodes as the scalar reference does (the vector form of the
    // 8-bit and 4-bit folds reads it): the most negative code, and a scale just above and below the smallest normal.
    for (const Format f : {Format::i8b64, Format::i4b64}) {
        const std::size_t bytes = x::exchange_payload_bytes(f, 1, bp::kValues);
        for (const std::uint32_t scale : {0x00800000U, 0x007fffffU, 0x00000001U, 0x3f800000U, 0x7f7fffffU}) {
            std::vector<std::byte> w0(bytes), w1(bytes);
            for (std::size_t i = bp::kScaleBytes; i < bytes; ++i) {
                w0[i] = static_cast<std::byte>(rng.next() & 0xffU);
                w1[i] = static_cast<std::byte>(i % 3U == 0 ? 0x80U : rng.next() & 0xffU);
            }
            bp::write_word<4>(w0.data(), scale);
            bp::write_word<4>(w1.data(), scale);
            const auto want = oracle_sum(f, w0, w1, bp::kValues);
            std::vector<float> out(bp::kValues);
            x::fold_rows(x::row_fold_for(f), out.data(), w0.data(), w1.data(), x::RowFoldShape{bp::kValues, 0});
            expect(differences(out, want, bp::kValues) == 0, std::string("raw codes fold ") + x::exchange_format_name(f));
        }
    }
}

// A subnormal-scale group decodes in units of 2^-149 with a multiply and then a subtract (round_positive). A fused
// multiply-subtract rounds once and gives a different word for about one (code, scale) pair in eight; this vector is
// one of them. The codec, the host reference and the CPU fold must all give the two-rounding word, whatever the
// translation unit's contraction setting (block_partials.hpp keeps contraction off in the codec bodies).
void subnormal_scale_witness() {
    constexpr std::uint32_t scale = 0x000108d5U, code = 124U, plain = 0x00010294U, fused = 0x00010293U;
    // The vector discriminates: the single-rounding form really gives the other word.
    const float ratio = static_cast<float>(code) / static_cast<float>(bp::kMaxCode<8>);
    const float mag = ratio * static_cast<float>(scale);
    const auto whole = static_cast<std::uint32_t>(mag);
    expect(whole + (std::fma(ratio, static_cast<float>(scale), -static_cast<float>(whole)) >= 0.5F) == fused,
           "subnormal witness: the fused form differs");
    expect(bits(bp::decode<8>(code, scale)) == plain, "subnormal witness: decode<8>");
    expect(bits(bp::decode<8>((0U - code) & 0xffU, scale)) == (plain | 0x80000000U), "subnormal witness: decode<8> negative");

    // The same word through the format's widening and the row fold: rank 0 holds the code at every position, rank 1
    // all zero codes at the same scale, so the sum is the decoded word itself.
    const Format f = Format::i8b64;
    const std::size_t bytes = x::exchange_payload_bytes(f, 1, bp::kValues);
    std::vector<std::byte> w0(bytes), w1(bytes);
    bp::write_word<4>(w0.data(), scale);
    bp::write_word<4>(w1.data(), scale);
    for (std::size_t i = bp::kScaleBytes; i < bytes; ++i) w0[i] = static_cast<std::byte>(code);
    std::vector<float> widened(bp::kValues);
    x::widen_exchange(f, w0, widened);
    std::vector<float> out(bp::kValues);
    x::fold_rows(x::row_fold_for(f), out.data(), w0.data(), w1.data(), x::RowFoldShape{bp::kValues, 0});
    std::vector<float> joined(bp::kValues);
    x::exchange_peer_sum(f, w0, w1, joined);
    for (std::size_t i = 0; i < bp::kValues; ++i) {
        expect(bits(widened[i]) == plain, "subnormal witness: widen_exchange " + std::to_string(i));
        expect(bits(out[i]) == plain, "subnormal witness: fold_rows " + std::to_string(i));
        expect(bits(joined[i]) == plain, "subnormal witness: exchange_peer_sum " + std::to_string(i));
    }
}

// Block-aligned split heads and the policy that asks for them.
void aligned_heads() {
    static_assert(x::kSplitBlock == bp::kValues);
    static_assert(x::block_aligned_head(4096) == 2048 && x::block_aligned_head(6144) == 3072);
    static_assert(x::block_aligned_head(5120) == 2560 && x::block_aligned_head(3072) == 1536);
    static_assert(x::block_aligned_head(200) == 64 && x::block_aligned_head(128) == 64);
    static_assert(x::block_aligned_head(127) == 127 && x::block_aligned_head(100) == 100 && x::block_aligned_head(0) == 0);
    static_assert(x::split_layout_aligned(4, 4096, true).head_cols == 2048 && x::split_layout_aligned(4, 4096, true).split());
    static_assert(!x::split_layout_aligned(4, 4096, false).split() && !x::split_layout_aligned(4, 100, true).split());
    static_assert(x::block_aligned(x::split_layout(2, 4096, true, 2048)) && x::block_aligned(x::split_layout(2, 4096, false, 0)));
    static_assert(!x::block_aligned(x::split_layout(2, 4096, true, 2052)) && !x::block_aligned(x::split_layout(2, 4096, true, 100)));
    static_assert(x::exchange_split_aligned(4096, 2048) && !x::exchange_split_aligned(4096, 0));
    static_assert(!x::exchange_split_aligned(4096, 4096) && !x::exchange_split_aligned(4096, 2052));

    x::SplitFramePolicy policy;  // unset: off
    expect(!policy.on(8) && !policy.on_aligned(8, 4096), "split frames default off");
    policy.mode = x::SplitFramePolicy::Mode::on;
    expect(!policy.on(0) && !policy.on(1) && policy.on(2) && policy.on_aligned(2, 4096) && !policy.on_aligned(2, 100), "explicit on");
    policy.mode = x::SplitFramePolicy::Mode::automatic;
    policy.crossover = 4;
    expect(!policy.on(3) && policy.on(4) && policy.describe() == "auto(rows>=4)", "automatic crossover");
    policy.crossover = 1;
    expect(!policy.on(1), "a family without a one-row split producer never splits one row");
    policy.min_rows = 1;
    expect(policy.on(1) && !policy.on(0), "a declared one-row producer splits at its crossover");

    for (const Format f : kFormats) {
        for (const unsigned rows : {1U, 2U, 8U}) {
            for (const unsigned width : {4096U, 6144U, 5120U, 3072U}) {
                const auto layout = x::split_layout_aligned(rows, width, true);
                const auto split = x::exchange_split_bytes(f, rows, width, layout.head_cols);
                expect(split.bytes() == x::exchange_payload_bytes(f, rows, width), "aligned split changed the message size");
                expect(split.head_bytes == x::exchange_segment_bytes(f, layout.head_elems()), "head bytes");
            }
        }
        expect(throws<std::invalid_argument>([&] { (void)x::exchange_split_bytes(f, 2, 4096, 2052); }), "misaligned head accepted");
        expect(throws<std::invalid_argument>([&] { (void)x::exchange_split_bytes(f, 2, 4096, 4096); }), "head == width accepted");
    }
}

// A split frame in every format: per scale group the unsplit values, folded into the chunk-major layout.
void split_frames() {
    Random rng;
    struct Shape {
        unsigned rows, width;
    };
    for (const Format f : kFormats) {
        const RowFold op = x::row_fold_for(f);
        for (const Shape shape : {Shape{1, 4096}, Shape{2, 4096}, Shape{4, 6144}, Shape{8, 5120}, Shape{3, 200}, Shape{1, 200}}) {
            const auto layout = x::split_layout_aligned(shape.rows, shape.width, true);
            const std::size_t elems = std::size_t{shape.rows} * shape.width, head_elems = layout.head_elems();
            const std::string name = std::string(x::exchange_format_name(f)) + " " + std::to_string(shape.rows) + "x" + std::to_string(shape.width);
            expect(layout.split() && x::block_aligned(layout), "aligned layout: " + name);
            const bool whole_tail = (shape.width - layout.head_cols) % bp::kValues == 0;
            std::array<std::vector<float>, 2> row_major{partial(rng, elems, f), partial(rng, elems, f)};
            std::array<std::vector<std::byte>, 2> plain, wire;
            for (unsigned rank = 0; rank < 2U; ++rank) {
                std::vector<float> chunk(elems);  // what the two producer parts store: head rows, then tail rows
                for (unsigned r = 0; r < shape.rows; ++r)
                    for (unsigned c = 0; c < shape.width; ++c) chunk[layout.index(r, c)] = row_major[rank][std::size_t{r} * shape.width + c];
                const std::vector<float> head(chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(head_elems));
                const std::vector<float> tail(chunk.begin() + static_cast<std::ptrdiff_t>(head_elems), chunk.end());
                wire[rank] = pack(f, head);
                const auto tail_wire = pack(f, tail);
                wire[rank].insert(wire[rank].end(), tail_wire.begin(), tail_wire.end());
                plain[rank] = pack(f, row_major[rank]);
            }
            const auto split = x::exchange_split_bytes(f, shape.rows, shape.width, layout.head_cols);
            expect(wire[0].size() == split.bytes(), "split wire size: " + name);
            const x::RowFoldShape fold{elems, head_elems};
            expect(x::row_fold_admits(op, fold, split.bytes(), split.head_bytes), "split fold shape refused: " + name);
            expect(x::row_fold_head_elems(op, split.head_bytes) == head_elems, "head values from head bytes: " + name);

            std::array<std::vector<float>, 2> folded;
            for (unsigned rank = 0; rank < 2U; ++rank) {
                const auto order = x::peer_order(&wire[rank], &wire[1U - rank], rank);
                folded[rank].assign(elems + 1U, from(0x7fc01234U));
                x::fold_rows(op, folded[rank].data(), order.rank0->data(), order.rank1->data(), fold);
                expect(bits(folded[rank][elems]) == 0x7fc01234U, "split fold wrote past the message: " + name);
            }
            expect(std::memcmp(folded[0].data(), folded[1].data(), elems * 4U) == 0, "rank 0 != rank 1 (split fold): " + name);

            // Oracle per segment (each segment is packed from its own first value).
            std::vector<float> want(elems);
            {
                const std::vector<std::byte> h0(wire[0].begin(), wire[0].begin() + static_cast<std::ptrdiff_t>(split.head_bytes));
                const std::vector<std::byte> h1(wire[1].begin(), wire[1].begin() + static_cast<std::ptrdiff_t>(split.head_bytes));
                const std::vector<std::byte> t0(wire[0].begin() + static_cast<std::ptrdiff_t>(split.head_bytes), wire[0].end());
                const std::vector<std::byte> t1(wire[1].begin() + static_cast<std::ptrdiff_t>(split.head_bytes), wire[1].end());
                const auto head = oracle_sum(f, h0, h1, head_elems), tail = oracle_sum(f, t0, t1, elems - head_elems);
                std::copy(head.begin(), head.end(), want.begin());
                std::copy(tail.begin(), tail.end(), want.begin() + static_cast<std::ptrdiff_t>(head_elems));
            }
            expect(differences(folded[0], want, elems) == 0, "split fold differs from the scalar oracle: " + name);

            if (whole_tail) {  // the same scale groups as the unsplit message: the same sums, element for element
                expect(wire[0].size() == plain[0].size(), "aligned split changed the bytes on the wire: " + name);
                const auto unsplit = oracle_sum(f, plain[0], plain[1], elems);
                std::size_t bad = 0;
                for (unsigned r = 0; r < shape.rows; ++r)
                    for (unsigned c = 0; c < shape.width; ++c)
                        if (bits(folded[0][layout.index(r, c)]) != bits(unsplit[std::size_t{r} * shape.width + c])) ++bad;
                expect(bad == 0, "split frame sums differ from the unsplit message: " + name);
            }
        }
    }
}

// What the channel admits as a fold request, and what a recorded round carries in.
void requests() {
    constexpr std::size_t capacity = 4U * 4096U * 4U;  // fold slots of four FP32 rows
    using x::row_fold_request_elems;
    // FP32 words without a count: the incumbent rule (whole words inside the fold capacity, any head).
    static_assert(row_fold_request_elems(RowFold::sum_f32, 0, 16384, 0, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_f32, 0, 16384, 8192, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_f32, 0, 16386, 0, capacity) == 0);
    static_assert(row_fold_request_elems(RowFold::sum_f32, 0, capacity + 4U, 0, capacity) == 0);
    static_assert(row_fold_request_elems(RowFold::none, 0, 16384, 0, capacity) == 0);
    static_assert(row_fold_request_elems(RowFold::sum_i8b64_to_f32, 0, 4352, 0, capacity) == 0);  // a packed fold needs its count
    // With a count: exactly the format's bytes, the head on whole groups, the FP32 sum inside the slot.
    static_assert(row_fold_request_elems(RowFold::sum_i8b64_to_f32, 4096, 4352, 0, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_i8b64_to_f32, 4096, 4352, 2176, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_i8b64_to_f32, 4096, 4352, 2177, capacity) == 0);
    static_assert(row_fold_request_elems(RowFold::sum_i8b64_to_f32, 4096, 4356, 0, capacity) == 0);
    static_assert(row_fold_request_elems(RowFold::sum_i4b64_to_f32, 4096, 2304, 1152, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_bf16_to_f32, 4096, 8192, 4096, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_bf16_to_f32, 4096, 8192, 4100, capacity) == 0);  // 2050 values: not whole groups
    static_assert(row_fold_request_elems(RowFold::sum_bf16_to_f32, 4096, 8192, 8192, capacity) == 0);  // head == message
    static_assert(row_fold_request_elems(RowFold::sum_f32, 4096, 16384, 8192, capacity) == 4096);
    static_assert(row_fold_request_elems(RowFold::sum_i8b64_to_f32, 5U * 4096U, 5U * 4352U, 0, capacity) == 0);  // sum exceeds the slot
    static_assert(x::row_fold_head_elems(RowFold::sum_i6b64_to_f32, 52) == 64 && x::row_fold_head_elems(RowFold::sum_i6b64_to_f32, 53) == ~std::size_t{0});

    // A round recorded with nothing pending replays only with nothing pending.
    constexpr x::ReplayCarry plain{0, RowFold::none, 0};
    static_assert(plain.admits(0, RowFold::none, 0) && plain.admits(0, RowFold::none, 345));
    static_assert(!plain.admits(8192, RowFold::none, 0) && !plain.admits(0, RowFold::sum_f32, 0));
    // A round recorded with a split head and a fold pending: the recording restores them when it ends, so every
    // replay, the first one included, needs the same request pending; a different or missing one falls back.
    constexpr x::ReplayCarry carried{2176, RowFold::sum_i8b64_to_f32, 4096};
    static_assert(carried.admits(2176, RowFold::sum_i8b64_to_f32, 4096));
    static_assert(!carried.admits(0, RowFold::none, 0));
    static_assert(!carried.admits(2176, RowFold::none, 0));
    static_assert(!carried.admits(1088, RowFold::sum_i8b64_to_f32, 4096));
    static_assert(!carried.admits(2176, RowFold::sum_i8b64_to_f32, 8192));
    static_assert(!carried.admits(2176, RowFold::sum_i4b64_to_f32, 4096));
    constexpr x::ReplayCarry head_only{8192, RowFold::none, 0};
    static_assert(head_only.admits(8192, RowFold::none, 0) && head_only.admits(8192, RowFold::none, 77));
    static_assert(!head_only.admits(0, RowFold::none, 0));
}

// The life of a split head / fold carried by a recorded round, on Channel's request fields: begin_replay() records
// the pending request, the recording's first send() consumes it, end_replay() restores it from the carry, and a
// prepare_replay() that declines (or a recording that throws) leaves it for the eager fallback. Both ranks then send
// the same frame whichever of them replays: the trailer's split flag and the fold agree.
struct Pending {
    std::size_t head = 0;
    RowFold fold = RowFold::none;
    std::size_t fold_elems = 0;
};
struct SentFrame {
    std::size_t head = 0;
    RowFold fold = RowFold::none;
    std::size_t fold_elems = 0;
    bool operator==(const SentFrame&) const = default;
};
SentFrame take(Pending& p) {  // send(): the job takes the request, nothing stays pending
    const SentFrame job{p.head, p.fold, p.fold_elems};
    p = Pending{};
    return job;
}
void carried_request_survives_decline() {
    for (const bool restore : {true, false}) {  // false: the former end_replay(), which zeroed the request
        Pending pending{2176, RowFold::sum_i8b64_to_f32, 4096};  // split_head() + fold_next() before the boundary
        const x::ReplayCarry carry{pending.head, pending.fold, pending.fold_elems};  // begin_replay()
        const SentFrame recorded = take(pending);                                      // the recording's first send()
        if (restore) carry.restore(pending.head, pending.fold, pending.fold_elems);   // end_replay()
        else pending = Pending{};
        // The peer's prepare admits the round and replays the recorded frame; this rank's prepare declines (its job
        // queue or ring is short), so it runs the step eagerly with whatever is pending.
        const bool admitted = carry.admits(pending.head, pending.fold, pending.fold_elems);
        const SentFrame eager = take(pending);
        if (restore) {
            expect(admitted && eager == recorded && eager.head == 2176, "carry: the eager fallback sends the split, folded frame");
        } else {  // the control: with the request dropped the two ranks disagree (a spurious identity failure)
            expect(!admitted && eager.head == 0 && !(eager == recorded), "carry: control without restore differs");
        }
    }
}

// Device pack / join admission (exchange_join_hip.hpp) on the host rules it uses.
void packed_rules() {
    // A folded block-format message need not be a multiple of four values: the join is admitted by the wire format
    // and reads the fold slot's exactly `elems` values (the FP32 packet rule would refuse 65).
    static_assert(x::exchange_elems_admitted(Format::i8b64, 65) && !x::exchange_elems_admitted(Format::f32, 65));
    static_assert(x::exchange_elems_admitted(Format::f32, 64) && !x::exchange_elems_admitted(Format::bf16, 66));
    static_assert(!x::exchange_elems_admitted(Format::i4b64, 0));
    constexpr std::size_t capacity = 4U * 4096U * 4U;
    static_assert(x::row_fold_request_elems(RowFold::sum_i8b64_to_f32, 65, 136, 0, capacity) == 65);
    static_assert(x::exchange_payload_bytes(Format::i8b64, 1, 65) == 136);
    // Every lossy format must count what it cannot carry; f32 carries every word.
    static_assert(!x::exchange_pack_counts_invalid(Format::f32));
    for (const Format f : kFormats)
        expect(x::exchange_pack_counts_invalid(f) == (f != Format::f32), std::string("invalid counter rule ") + x::exchange_format_name(f));
    // send_packed's split frame: the head segment and the tail segment, each packed from its first value, are the
    // bytes of the unsplit message in every format (the head is whole scale groups), so join_packed reads it.
    Random rng;
    for (const Format f : kFormats) {
        for (const std::size_t elems : {std::size_t{128}, std::size_t{200}, std::size_t{256}, std::size_t{4096}}) {
            if (!x::exchange_elems_admitted(f, elems)) continue;
            const auto values = partial(rng, elems, f);
            const auto whole = pack(f, values);
            for (std::size_t head = bp::kValues; head < elems; head += bp::kValues) {
                if (!x::exchange_split_aligned(elems, head)) continue;
                const std::vector<float> h(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(head));
                const std::vector<float> t(values.begin() + static_cast<std::ptrdiff_t>(head), values.end());
                auto frame = pack(f, h);
                const auto tail = pack(f, t);
                expect(frame.size() == x::exchange_segment_bytes(f, head), "split pack: head segment bytes");
                frame.insert(frame.end(), tail.begin(), tail.end());
                expect(frame == whole, std::string("split pack equals the unsplit message ") + x::exchange_format_name(f) +
                                           " elems " + std::to_string(elems) + " head " + std::to_string(head));
            }
        }
    }
}

// Replay phase and fold-slot ring wraparound (K03): TX, RX, fold slots and replay_phase() must all share
// the physical slot period `slots = physical_slot_count(depth, direct_slots)`, including when direct_slots
// adds a spare slot (depth + 1) and the channel wraps across a full lcm(depth, slots) cycle.
void replay_fold_ring_wrap() {
    for (const unsigned depth : {2U, 4U}) {
        for (const bool direct_slots : {false, true}) {
            const unsigned slots = x::physical_slot_count(depth, direct_slots);
            expect(slots == depth + (direct_slots ? 1U : 0U), "physical_slot_count");
            // Capture one graph per replay phase (each graph holds `msgs` messages, mixing folded and unfolded).
            for (const unsigned msgs : {1U, 2U, 3U}) {
                std::vector<std::vector<std::size_t>> captured_tx(slots), captured_fx(slots);
                std::vector<std::vector<bool>> captured_has_fold(slots);
                for (unsigned phase = 0; phase < slots; ++phase) {
                    const std::uint64_t base = phase;
                    expect(x::ring_replay_phase(base, slots) == phase, "capture phase matches base");
                    for (unsigned m = 1; m <= msgs; ++m) {
                        const std::uint64_t seq = base + m;
                        const bool is_folded = (m % 2U) == 1U;
                        captured_tx[phase].push_back(x::ring_slot_index(seq, slots));
                        captured_fx[phase].push_back(x::ring_slot_index(seq, slots));
                        captured_has_fold[phase].push_back(is_folded);
                    }
                }
                // Walk through 3 full lcm(depth, slots) cycles, alternating eager steps and replayed rounds,
                // writing a distinct per-sequence pattern into the worker's fold slot and reading from the
                // captured graph's fixed fold slot.
                std::vector<std::uint64_t> fx_ring(slots, 0ULL);
                std::vector<std::uint8_t> folded_flags(slots, 0U);
                std::uint64_t next = 0;
                const std::uint64_t total_rounds = static_cast<std::uint64_t>(depth) * slots * 3U;
                for (std::uint64_t round = 0; round < total_rounds; ++round) {
                    if (round % 3U == 0U) {
                        // Eager message (unfolded): shifts replay phase by 1.
                        const std::uint64_t s = ++next;
                        const std::size_t idx = x::ring_slot_index(s, slots);
                        folded_flags[idx] = 0U;
                        fx_ring[idx] = 0xDEADBEEFULL;
                        continue;
                    }
                    const unsigned phase = x::ring_replay_phase(next, slots);
                    for (unsigned m = 0; m < msgs; ++m) {
                        const std::uint64_t seq = ++next;
                        const std::size_t worker_idx = x::ring_slot_index(seq, slots);
                        const std::size_t graph_tx_idx = captured_tx[phase][m];
                        const std::size_t graph_fx_idx = captured_fx[phase][m];
                        expect(worker_idx == graph_tx_idx, "replay TX/RX slot wrap match");
                        expect(worker_idx == graph_fx_idx, "replay fold slot wrap match");
                        const bool is_folded = captured_has_fold[phase][m];
                        folded_flags[worker_idx] = is_folded ? 1U : 0U;
                        if (is_folded) {
                            const std::uint64_t pattern = (seq << 16U) ^ 0x5A5AULL;
                            fx_ring[worker_idx] = pattern;
                            expect(folded_flags[graph_fx_idx] == 1U && fx_ring[graph_fx_idx] == pattern,
                                   "replay consumer reads worker's folded sequence pattern");
                        } else {
                            expect(folded_flags[graph_fx_idx] == 0U, "unfolded message clears folded flag");
                        }
                    }
                }
            }
        }
    }
    // Planted control: the former `% depth` fold index collides when depth = 4, direct_slots = true (slots = 5).
    {
        constexpr unsigned depth = 4U;
        constexpr unsigned slots = x::physical_slot_count(depth, true);
        static_assert(slots == 5U);
        constexpr std::uint64_t capture_base = 0U, replay_base = 5U;
        expect(x::ring_replay_phase(capture_base, slots) == x::ring_replay_phase(replay_base, slots),
               "control: replay_phase admits base 5 for a graph captured at base 0");
        const std::size_t old_captured_fx = static_cast<std::size_t>((capture_base + 1U - 1U) % depth);
        const std::size_t old_worker_fx = static_cast<std::size_t>((replay_base + 1U - 1U) % depth);
        expect(old_captured_fx == 0U && old_worker_fx == 1U && old_captured_fx != old_worker_fx,
               "control: legacy % depth fold index diverged across slots_ wrap");
        expect(x::ring_slot_index(capture_base + 1U, slots) == x::ring_slot_index(replay_base + 1U, slots),
               "unified % slots_ fold index matches across wrap");
    }
}

}  // namespace

int main() {
    try {
        sum_f32();
        format_sizes();
        half_words();
        bf16_local_round();
        rank_parity();
        fold_lengths();
        subnormal_scale_witness();
        aligned_heads();
        split_frames();
        requests();
        carried_request_survives_decline();
        packed_rules();
        replay_fold_ring_wrap();
    } catch (const std::exception& e) {
        std::cerr << "xport row fold tests: " << e.what() << "\n";
        return 1;
    }
    if (failures != 0) return 1;
#if STRIX_ROW_FOLD_AVX512
    const char* path = x::row_fold_detail::has_avx512() ? "avx512" : "generic";
#else
    const char* path = "generic";
#endif
    std::cout << "xport row fold tests passed (fold path: " << path << ")\n";
    return 0;
}
