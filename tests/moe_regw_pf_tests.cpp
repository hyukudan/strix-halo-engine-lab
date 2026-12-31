#include "strix/hip/core/moe_regw_pf.cuh"

#include "strix/core/bitwise_compare.hpp"
#include "strix/numeric/f16_bits.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace strix::hip::core::regw;
static_assert(wave_floor(5, true) == 8 && wave_floor(6, true) == 6 && wave_floor(7, true) == 6);
static_assert(wave_floor(6, false) == 8 && wave_floor(7, false) == 8);
static_assert(only_first_bucket(16) && !only_first_bucket(17) && !only_first_bucket(full_rows));
static_assert(strix::moe::var16::next(0, 0, 16).fragments() == 1);
static_assert(strix::moe::var16::next(0, 0, 17).fragments() == 2);
constexpr unsigned k = 128, n = 512;

void check(bool ok) {
    if (!ok) std::abort();
}

void verify_b17_lds() {
    namespace b17 = strix::hip::core::b17;
    using strix::numeric::f16_bits::f32_to_f16_bits;
    constexpr int mag2[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (unsigned e = 0; e < 256; ++e) {
        const bool fast = e >= 115 && e <= 139;
        check(b17::lds_table_range(e) == fast);
        const unsigned exponent = e << 23;
        float scale;
        std::memcpy(&scale, &exponent, sizeof(scale));
        scale *= 0.5f;
        for (unsigned b = 0; b < 256; ++b) {
            std::uint16_t out[32]{};
            for (unsigned j = 0; j < 16; j += 4) {
                unsigned word = 0;
                for (unsigned i = 0; i < 4; ++i)
                    word |= ((b + 37 * (j + i)) & 255) << (8 * i);
                if (b17::lds_table_range(e)) {
                    b17::store_word(word, e, out + j);
                } else {
                    // Host mirror of the unchanged scalar fallback.
                    for (unsigned i = 0; i < 4; ++i)
                        for (unsigned h = 0; h < 2; ++h)
                            out[j + i + 16 * h] = f32_to_f16_bits(
                                float(b17::twice(word >> (8 * i), h)) * scale);
                }
            }
            for (unsigned i = 0; i < 32; ++i) {
                const unsigned byte = (b + 37 * (i % 16)) & 255;
                const unsigned code = (byte >> (4 * (i / 16))) & 15;
                const int m = mag2[code & 7];
                // Original Half2 multiply preserves -0. Integer negation loses it.
                const float v = fast ? std::ldexp(float(m), int(e) - 128) : float(m);
                const float ref = fast ? (code & 8 ? -v : v) : float(code & 8 ? -m : m) * scale;
                check(out[i] == f32_to_f16_bits(ref));
            }
        }
    }
}

void verify_decode() {
    constexpr float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned e = 0; e < 256; ++e) {
        check(table_range(e) == (e >= 114 && e <= 140));
        check(lds_table_range(e) == (e >= 115 && e <= 139));
        if (!lds_table_range(e)) {
            check(twice(0x88, 0) == 0 && twice(0x88, 1) == 0);
        }
        if (!table_range(e)) continue;
        for (unsigned b = 0; b < 256; ++b) {
            const unsigned w = b * 0x01010101U ^ 0x13579bdfU;
            for (unsigned h = 0; h < 2; ++h) {
                const auto pair = h ? decode_word<1>(w, e) : decode_word<0>(w, e);
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned code = (w >> (8 * i + 4 * h)) & 15;
                    const float value = std::ldexp(magnitude[code & 7], int(e) - 127);
                    // Exact normal binary16 or signed zero, no rounding required.
                    int exp = 0;
                    const float frac = std::frexp(value, &exp);
                    const unsigned bits = value == 0 ? 0U :
                        (unsigned(exp + 14) << 10) | unsigned((frac * 2 - 1) * 1024);
                    const unsigned packed = i < 2 ? pair.first : pair.second;
                    check(((packed >> (16 * (i & 1))) & 65535) == (bits | ((code & 8) << 12)));
                }
            }
        }
    }
}

void verify_unpack() {
    using namespace strix::numeric::f16_bits;
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned e = 0; e <= 128; ++e) {
        const unsigned bits = scale_bits(e);
        float s;
        std::memcpy(&s, &bits, sizeof(s));
        s = f16_bits_to_f32(f32_to_f16_bits(s));
        for (unsigned byte = 0; byte < 256; ++byte) {
            const unsigned w = byte * 0x01010101U ^ 0x13579bdfU;
            for (unsigned h = 0; h < 2; ++h) {
                const auto pair = h ? unpack_word<1>(w, e) : unpack_word<0>(w, e);
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned code = (w >> (8 * i + 4 * h)) & 15;
                    const unsigned v = (i < 2 ? pair.first : pair.second) >> (16 * (i % 2));
                    const float decoded = f16_bits_to_f32(static_cast<std::uint16_t>(v)) * s;
                    const float ref = e ? std::ldexp(mag[code & 7], int(e) - 127) : 0.f;
                    const bool negative = code > 8 || (code == 8 && e >= 115);
                    check(f32_to_f16_bits(decoded) == f32_to_f16_bits(negative ? -ref : ref));
                }
            }
        }
    }
    std::uint8_t data[51];
    std::memset(data, 255, sizeof(data));
    data[0] = data[17] = data[34] = 128;
    for (unsigned cut = 0; cut <= sizeof(data); ++cut) {
        auto accepts = [&] {
            return admitted_chunk(data, cut, 0) && admitted_chunk(data + cut, sizeof(data) - cut, cut);
        };
        check(accepts());
        data[17] = 129;
        check(!accepts());
        data[17] = 128;
    }
}

void verify_group() {
    static_assert(ordered_limit == 1024 && full_rows == 112);
    unsigned starts[ordered_limit + 1]{}, base[ordered_limit];
    for (unsigned e = 0; e < ordered_limit; ++e) {
        const unsigned count = e % 4 == 0 ? 336 + e % 112 : 0;
        starts[e + 1] = starts[e] + count;
        base[e] = count / full_rows;
    }
    const unsigned total = prefix_full(base, ordered_limit);
    check(total == 768);
    std::vector<Tile> tiles(limit(7, ordered_limit, starts[ordered_limit]));
    unsigned size = total;
    // Reverse the producer order to expose any dependency on lane scheduling.
    for (unsigned e = ordered_limit; e-- > 0;) {
        const unsigned end = starts[e + 1];
        const unsigned tail = place_full(tiles.data(), base[e], e, starts[e], end);
        check(end - tail < 112);
        if (end - tail > 96) tiles.at(size++) = pack({e, tail, end - tail});
    }
    for (unsigned i = 0; i < total; ++i) {
        const unsigned e = i / 3 * 4;
        check(tiles[i].expert == e && tiles[i].rows == 112 && tiles[i].first == starts[e] + i % 3 * 112);
    }
    check(size > total);
    for (unsigned i = total; i < size; ++i)
        check(tiles[i].rows >= 97 && tiles[i].rows < 112);
}

void verify_slots(unsigned slots) {
    constexpr unsigned experts = 512;
    check(admitted(experts, slots));
    Counts counts{};
    std::vector<Tile> tiles(capacity(experts, slots));
    std::vector<unsigned> visits(slots);
    // Exercise every tail length, then one long expert crossing 65535.
    for (unsigned e = 0, first = 0; e < experts; ++e) {
        const unsigned end = e + 1 == experts ? slots : first + e % 113;
        while (first < end) {
            const auto t = strix::moe::var16::next(e, first, end);
            const unsigned f = t.fragments();
            const unsigned pos = counts.size[f - 1]++;
            check(pos < limit(f, experts, slots));
            Tile &packed = tiles.at(offset(f, experts, slots) + pos);
            packed = pack(t);
            check(packed.expert == e && packed.rows == t.rows && packed.first == first);
            for (unsigned r = 0; r < packed.rows; ++r)
                check(++visits.at(packed.first + r) == 1);
            first += t.rows;
        }
    }
    for (unsigned v : visits) check(v == 1);
}

void verify(unsigned rows) {
    // All products and partial sums are exact binary fractions in FP32.
    std::vector<float> x(rows * k), ref(rows * n), got(rows * n);
    std::vector<unsigned> visits(rows * n);
    std::vector<std::uint8_t> weights(n * (k / 32) * 17);
    unsigned seed = 42;
    auto random_byte = [&]() {
        seed = 1664525U * seed + 1013904223U;
        return seed >> 24;
    };
    for (auto &v : x) v = float(int(random_byte() % 17) - 8);
    for (unsigned i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<std::uint8_t>(i % 17 ? random_byte() : 125 + random_byte() % 5);

    constexpr float table[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned c = 0; c < n; ++c) {
        for (unsigned p = 0; p < k; ++p) {
            const auto *bp = weights.data() + (c * (k / 32) + p / 32) * 17;
            const unsigned b = bp[1 + p % 16];
            const unsigned code = p % 32 < 16 ? b & 15 : b >> 4;
            const float w = std::ldexp(table[code % 8], int(*bp) - 127) * (code < 8 ? 1.f : -1.f);
            for (unsigned r = 0; r < rows; ++r)
                ref[r * n + c] += x[r * k + p] * w;
        }
    }

    for (unsigned first = 0; first < rows;) {
        const auto tile = strix::moe::var16::next(0, first, rows);
        const unsigned nf = tile.fragments();
        check(nf >= 1 && nf <= buckets && limit(nf, 1, rows) > 0);
        for (unsigned base = 0; base < n; base += 256) {
            for (unsigned tid = 0; tid < 256; ++tid) {
                for (unsigned j = 0; j < 2; ++j) {
                    const unsigned c = base + column(tid & ~16U, j);
                    check(c == base + ((tid >> 4 & 1) == j ? tid : (tid ^ 16)));
                    const auto *w = weights.data() + c * (k / 32) * 17;
                    for (unsigned f = 0; f < nf; ++f) {
                        for (unsigned i = 0; i < 8; ++i) {
                            const unsigned r = row(f, tid, i);
                            if (r >= tile.rows) continue;
                            const unsigned dst = (first + r) * n + c;
                            check(++visits[dst] == 1);
                            for (unsigned p = 0; p < k; p += 64)
                                for (unsigned b = 0; b < 2; ++b) {
                                    const auto *bp = w + (p / 32 + b) * 17;
                                    const float scale = std::ldexp(.5f, int(*bp) - 127);
                                    for (unsigned h = 0; h < 2; ++h)
                                        for (unsigned q = 0; q < 16; ++q)
                                            got[dst] += x[(first + r) * k + p + b * 32 + h * 16 + q] *
                                                (float(twice(bp[q + 1], h)) * scale);
                                }
                        }
                    }
                }
            }
        }
        first += tile.rows;
    }
    for (unsigned v : visits) check(v == 1);
    check(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0);
}
} // namespace

int main() {
    {
        using strix::core::compare_bytes;
        const auto empty = compare_bytes(nullptr, nullptr, 0);
        check(empty.first == 0 && empty.left == 0xcbf29ce484222325ULL);
        const auto same = compare_bytes("hello", "hello", 5);
        check(same.first == 5 && same.left == 0xa430d84680aabd0bULL && same.right == same.left);
        const auto diff = compare_bytes("hello", "heLLo", 5);
        check(diff.first == 2 && diff.left == same.left && diff.right != diff.left);
        const float pos = 0.0f, neg = -0.0f;
        check(compare_bytes(&pos, &neg, sizeof(pos)).first < sizeof(pos));
    }
    static_assert(!admitted(512, max_slots + 1) && !admitted(65536, 1));
    static_assert(max_slots == 196608);
    static_assert(admitted(512, 16322U * 10) && admitted(512, 196608));
    static_assert(capacity(512, max_slots) == 6 * 512 + 2026);
    for (unsigned f = 1; f <= buckets; ++f)
        check(limit(f, 65535, max_slots) <= 65535);
    for (unsigned f = 1; f <= buckets; ++f) check(parts(f) == 1);
    for (unsigned rows = 97; rows <= 112; ++rows) {
        const auto tile = strix::moe::var16::next(0, 0, rows);
        check(tile.fragments() == 7);
        for (unsigned tid = 0; tid < 32; ++tid)
            for (unsigned f = 0; f < 7; ++f)
                for (unsigned i = 0; i < 8; ++i) {
                    const unsigned r = row(f, tid, i);
                    check(store_row<7, true>(r, rows) == (r < rows));
                    check(store_row<7, false>(r, rows) == (r < rows));
                }
    }
    verify_unpack();
    verify_group();
    for (unsigned slots : {65535U, 65536U, 81300U, 81920U, 131072U, 163220U, 163840U, 196608U})
        verify_slots(slots);
    verify_b17_lds();
    verify_decode();
    for (unsigned t : {1U, 16U, 32U, 48U, 64U, 80U, 96U, 112U, 225U}) verify(t);
}
