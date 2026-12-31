#include "strix/core/screen_head_rot.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

using namespace strix::core::screen_head_rot;
using Vec = std::array<float, width>;

static void set_option(const char *key, const char *value) {
#ifdef _WIN32
    if (_putenv_s(key, value)) std::abort();
#else
    if (*value ? setenv(key, value, 1) : unsetenv(key)) std::abort();
#endif
}

static bool check_rescore(unsigned kept, bool invalid) {
    // Reverse survivor order and tie the last row with an earlier fallback pass.
    const auto score = [](unsigned r) {
        if (r == 2 * limit - 1 || r == rows - 1) return 2.f;
        return r == 17 || r == limit - 1 ? 1.f : -1.f;
    };
    Winner result{-INFINITY, 0};
    unsigned visited = 0;
    for (unsigned block = 0; block < partials; ++block) {
        Winner group{-INFINITY, 0};
        for (unsigned wave = 0; wave < waves; ++wave) {
            const unsigned i = block * waves + wave;
            if (fallback(kept, invalid)) {
                for (unsigned r = i; r < rows; r += partials * waves) {
                    group = best(group, {score(r), r});
                    ++visited;
                }
            } else if (i < kept) {
                const unsigned r = kept - 1 - i;
                group = best(group, {score(r), r});
                ++visited;
            }
        }
        result = best(result, group);
    }
    const bool dense = invalid || kept > limit;
    return visited == (dense ? rows : kept) && result.id == (dense ? 2 * limit - 1 : 17U) &&
           result.score == (dense ? 2.f : 1.f);
}

// Replay every overflow mask with different winners. An overflow winner lies
// outside the compact list, and a stale partial would win either row.
static bool check_verify_batch(unsigned count, unsigned mask) {
    std::vector<float> hidden(count * width), values(count * partials, INFINITY);
    std::vector<unsigned> ids(count * partials, rows);
    Winner reference[max_batch]{};
    for (unsigned m = 0; m < count; ++m) {
        const auto row = row_at(m, hidden.data(), values.data(), ids.data());
        hidden[m * width] = m ? -float(m) : 1.f;
        const unsigned kept = (mask & (1U << m)) ? limit + 1 : 32 + m;
        const unsigned winner = (kept > limit ? rows - 8U : 7U) + m;
        const auto weight = [=](unsigned r) {
            return (r == winner || r == winner + 2U) ? (m ? -3.f : 2.f) : 0.f;
        };
        for (unsigned r = 0; r < rows; ++r) {
            const float score = hidden[m * width] * weight(r);
            if (score > reference[m].score) reference[m] = {score, r};
        }
        for (unsigned b = 0; b < partials; ++b) {
            Winner w{-INFINITY, 0};
            for (unsigned lane = 0; lane < waves; ++lane) {
                const unsigned i = b * waves + lane;
                const auto visit = [&](unsigned r) { w = best(w, {row.hidden[0] * weight(r), r}); };
                if (fallback(kept)) {
                    for (unsigned r = i; r < rows; r += limit) visit(r);
                } else if (i < kept) visit(kept - i - 1);
            }
            row.values[b] = w.score;
            row.ids[b] = w.id;
        }
    }
    for (unsigned m = 0; m < count; ++m) {
        Winner w{-INFINITY, 0};
        for (unsigned i = m * partials; i < (m + 1) * partials; ++i)
            w = best(w, {values[i], ids[i]});
        if (w.id != reference[m].id || w.score != reference[m].score) return false;
    }
    return true;
}

// A zero tail and unit scales make the prefix cut the final survivor cut.
// Even rows overflow while odd rows have only a handful of survivors.
template<unsigned Bits, unsigned N>
static bool check_batch_scan() {
    constexpr unsigned n = limit + tile;
    Query queries[N]{};
    std::mt19937 rng(Bits);
    for (auto &q : queries)
        for (auto &word : q.planes)
            for (auto &plane : word) plane = static_cast<unsigned>(rng());
    for (unsigned m = 0; m < N; ++m) {
        queries[m].step = 0.125f * float(m + 1);
        queries[m].bias[0] = 123 - 444 * int(m);
        queries[m].add[0] = m % 2 ? 7.f : 65536.f;
    }
    std::vector<unsigned> signs(n * Split<Bits>::first);
    for (auto &word : signs) word = static_cast<unsigned>(rng());

    std::vector<float> batched[N], single[N];
    for (unsigned r = 0; r < n; ++r) {
        float upper[N];
        prefix_upper<Bits>(signs.data(), r, 1.f, queries, upper);
        for (unsigned m = 0; m < N; ++m) {
            float one[1];
            prefix_upper<Bits>(signs.data(), r, 1.f, queries + m, one);
            if (std::bit_cast<unsigned>(upper[m]) != std::bit_cast<unsigned>(one[0])) return false;
            batched[m].push_back(upper[m]);
            single[m].push_back(one[0]);
        }
    }
    const auto finish = [](const std::vector<float> &upper, unsigned m) {
        const float cut = m % 2 ? *std::max_element(upper.begin(), upper.end()) : 0.f;
        std::vector<unsigned> survivors;
        for (unsigned r = 0; r < n; ++r)
            if (upper[r] >= cut) survivors.push_back(r);
        const bool dense = fallback(static_cast<unsigned>(survivors.size()));
        Winner w{-INFINITY, 0};
        for (unsigned i = 0; i < (dense ? n : survivors.size()); ++i) {
            const unsigned r = dense ? i : survivors[i];
            w = best(w, {float(r), r});
        }
        return std::tuple{dense, w.id, w.score, std::move(survivors)};
    };
    for (unsigned m = 0; m < N; ++m) {
        const auto result = finish(batched[m], m);
        if (std::get<0>(result) != (m % 2 == 0) || result != finish(single[m], m)) return false;
    }
    return true;
}

template<unsigned Bits>
static bool check_scans() {
    return check_batch_scan<Bits, 1>() && check_batch_scan<Bits, 2>() &&
           check_batch_scan<Bits, 3>() && check_batch_scan<Bits, 4>() &&
           check_batch_scan<Bits, 5>() && check_batch_scan<Bits, 6>() &&
           check_batch_scan<Bits, 7>() && check_batch_scan<Bits, 8>();
}

template<unsigned prefix>
static int check_split(float baseline, float tighter);

template<unsigned W, unsigned R, unsigned B>
static bool check_shape() {
    using Layout = Split<B, W, R>;
    std::vector<unsigned char> seen(R * Layout::words);
    for (unsigned r = 0; r < R; ++r) {
        for (unsigned j = 0; j < Layout::words; ++j) {
            const unsigned pos = j < Layout::first ? Layout::scan_offset(r, j)
                                                   : Layout::tail_offset(r, j - Layout::first);
            if (pos >= seen.size() || seen[pos]++) return false;
        }
    }
    // The last prefix word in a partial tile must feed both queries.
    std::vector<unsigned> signs(R * Layout::words);
    signs[Layout::scan_offset(R - 1, Layout::first - 1)] = 1;
    QueryFor<Layout> queries[2]{};
    queries[0].step = queries[1].step = 1.f;
    queries[0].planes[Layout::first - 1][0] = 1;
    queries[1].planes[Layout::first - 1][4] = 1;
    float upper[2];
    prefix_upper<B>(signs.data(), R - 1, 1.f, queries, upper);
    if (upper[0] != 2.f || upper[1] != -32.f) return false;
    std::vector<float> v(W), tmp(W);
    for (unsigned i = 0; i < W; ++i) v[i] = float(int(i % 17) - 8);
    const auto energy = [&] { return std::inner_product(v.begin(), v.end(), v.begin(), 0.0); };
    const double before = energy();
    rotate<W>(v.data(), tmp.data(), 0, 1, [] {});
    return std::abs(energy() - before) < before * 1e-5;
}

template<unsigned W, unsigned B>
static bool check_gaussian_screen(float sigma) {
    using Layout = Split<B, W, rows>;
    constexpr unsigned first = Layout::first, words = Layout::words;
    constexpr unsigned n = 4096;
    std::mt19937 rng(W ^ B);
    std::normal_distribution<float> gaussian;
    std::vector<float> x(W), tmp(W), w(W), winner(W);
    for (float &v : x) v = gaussian(rng);
    const auto norm2 = [](const std::vector<float> &a) {
        return std::inner_product(a.begin(), a.end(), a.begin(), 0.f);
    };
    const float norm = std::sqrt(norm2(x));
    std::vector<float> y = x;
    rotate<W>(y.data(), tmp.data(), 0, 1, [] {});
    if (std::abs(norm2(y) / norm2(x) - 1.f) > 1e-5f) return false;
    float peak = 0;
    for (float v : y) peak = std::max(peak, std::abs(v));
    const float step = peak / 15.f;
    std::vector<std::array<unsigned, 5>> planes(words);
    for (unsigned i = 0; i < W; ++i) {
        const unsigned q = unsigned(quantize(y[i], step, i ^ mix(std::bit_cast<unsigned>(norm))));
        for (unsigned p = 0; p < 5; ++p) planes[i / 32][p] |= ((q >> p) & 1U) << (i % 32);
    }
    struct RowData { float score, f[2], dot[2], upper[2]; };
    std::vector<RowData> data(n);
    Envelope env[2]{};
    for (unsigned r = 0; r < n; ++r) {
        for (float &v : w) v = gaussian(rng);
        if (r == 43) {
            const float shift = (14.f * norm - std::inner_product(w.begin(), w.end(), x.begin(), 0.f)) / norm2(x);
            for (unsigned i = 0; i < W; ++i) w[i] += shift * x[i];
            winner = w;
        }
        if (r == 91) w = winner;
        RowData &row = data[r];
        row.score = std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
        rotate<W>(w.data(), tmp.data(), 0, 1, [] {});
        const float sq = norm2(w);
        float l1 = 0;
        int dot = 0;
        for (unsigned j = 0; j < words; ++j) {
            unsigned bits = 0;
            for (unsigned b = 0; b < 32; ++b) {
                const float v = w[j * 32 + b];
                l1 += std::abs(v);
                bits |= unsigned(v >= 0) << b;
            }
            for (unsigned p = 0; p < 5; ++p) {
                const unsigned q = planes[j][p];
                dot += plane_weight(p) * (2 * std::popcount(bits & q) - std::popcount(q));
            }
            if (j + 1 != first && j + 1 != words) continue;
            const unsigned k = unsigned(j + 1 == words);
            const Envelope e = residual(sq, l1, k ? W : B);
            env[k].a = std::max(env[k].a, e.a);
            env[k].b = std::max(env[k].b, e.b);
            row.f[k] = sq / l1;
            row.dot[k] = float(dot) * step;
        }
    }
    unsigned reference = 0;
    Winner selected{-INFINITY, 0};
    for (unsigned base = 0; base < n; base += 1024) {
        unsigned probe = base;
        for (unsigned r = base; r < base + 1024; ++r) {
            RowData &row = data[r];
            for (unsigned k = 0; k < 2; ++k)
                row.upper[k] = row.f[k] * (row.dot[k] + env[k].allowance<W>(norm, step, sigma));
            if (row.upper[0] > data[probe].upper[0]) probe = r;
            if (row.score > data[reference].score) reference = r;
        }
        selected = best(selected, {data[probe].score, probe});
    }
    const float cut = selected.score;
    unsigned kept = 0;
    for (unsigned r = n; r-- > 0;) {
        if (data[r].upper[0] < cut || data[r].upper[1] < cut) continue;
        selected = best(selected, {data[r].score, r});
        ++kept;
    }
    return kept >= 2 && kept * 100 < n && selected.id == reference && reference == 43 &&
           std::bit_cast<unsigned>(selected.score) == std::bit_cast<unsigned>(data[reference].score);
}

static bool check_f16_act_rounding() {
    const auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    // Exact binary16 decode checks.
    if (bits(f16_bits_to_f32(0x0000U)) != 0x00000000U) return false;
    if (bits(f16_bits_to_f32(0x8000U)) != 0x80000000U) return false;
    if (f16_bits_to_f32(0x3C00U) != 1.0f || f16_bits_to_f32(0xBC00U) != -1.0f) return false;
    if (f16_bits_to_f32(0x7BFFU) != 65504.0f || f16_bits_to_f32(0xFBFFU) != -65504.0f) return false;
    if (f16_bits_to_f32(0x0001U) != std::ldexp(1.0f, -24)) return false;
    if (f16_bits_to_f32(0x0400U) != std::ldexp(1.0f, -14)) return false;
    if (!std::isinf(f16_bits_to_f32(0x7C00U)) || !std::isnan(f16_bits_to_f32(0x7E00U))) return false;

    // Exact FP16 values roundtrip identically, including signed zero.
    if (bits(round_f16_act(0.0f)) != 0x00000000U) return false;
    if (bits(round_f16_act(-0.0f)) != 0x80000000U) return false;
    if (round_f16_act(1.5f) != 1.5f || round_f16_act(-65504.0f) != -65504.0f) return false;

    // IEEE 754 binary16 round-to-nearest-even ties.
    const float u = std::ldexp(1.0f, -10);  // 1 ULP at 1.0 in FP16
    if (round_f16_act(1.0f + 0.5f * u) != 1.0f) return false;            // tie to even (0)
    if (round_f16_act(1.0f + 1.5f * u) != 1.0f + 2.0f * u) return false; // tie to even (2)
    if (round_f16_act(1.0f + 0.5001f * u) != 1.0f + u) return false;     // above midpoint

    // Subnormal ties & carry into min normal.
    const float smin = std::ldexp(1.0f, -24);
    if (round_f16_act(0.5f * smin) != 0.0f) return false;                // tie to even (0)
    if (round_f16_act(1.5f * smin) != 2.0f * smin) return false;         // tie to even (2)
    if (round_f16_act(1023.5f * smin) != std::ldexp(1.0f, -14)) return false;

    // Saturation matching dense_linear_iu4::to_f16_value (clamp [-65504, 65504], NaN propagates).
    if (round_f16_act(65520.0f) != 65504.0f || round_f16_act(-1e20f) != -65504.0f) return false;
    if (round_f16_act(INFINITY) != 65504.0f || round_f16_act(-INFINITY) != -65504.0f) return false;
    if (!std::isnan(round_f16_act(NAN))) return false;

    // Near-tie parity: FP16 activation conversion changes a near-tie between two rows,
    // matching dense_linear_iu4 (FP16 activations) rather than FP32 activations.
    constexpr unsigned W = 64, R = 16;
    std::vector<std::uint8_t> packed(std::size_t(R) * (W / 2U), 0U);
    auto put = [&](unsigned r, unsigned c, int q) {
        const std::size_t off = tiled_iu4_byte_offset(r, c, R);
        const unsigned shift = (c & 1U) * 4U;
        packed[off] = static_cast<std::uint8_t>((packed[off] & ~(15U << shift)) | ((unsigned(q) & 15U) << shift));
    };
    // Row 0: weight +1 on col 0, 0 elsewhere; Row 1: weight +1 on col 1, 0 elsewhere.
    put(0, 0, 1);
    put(1, 1, 1);
    std::array<float, W> x{};
    // Under FP32, row 1 (1 + 0.49*u) beats row 0 (1 + 0.40*u).
    // Under FP16 RNE, both round to 1.0 and the lowest-ID tie-breaker picks row 0.
    x[0] = 1.0f + 0.40f * u;
    x[1] = 1.0f + 0.49f * u;
    const auto score_row = [&](unsigned r, bool fp16_act) {
        float dot = 0.f;
        for (unsigned c = 0; c < W; ++c) {
            const int q = tiled_iu4_nibble(packed[tiled_iu4_byte_offset(r, c, R)], c);
            const float ax = fp16_act ? round_f16_act(x[c]) : x[c];
            dot = std::fmaf(float(q), ax, dot);
        }
        return dot;
    };
    const Winner w_fp32 = best({score_row(0, false), 0U}, {score_row(1, false), 1U});
    const Winner w_fp16 = best({score_row(0, true), 0U}, {score_row(1, true), 1U});
    return w_fp32.id == 1U && w_fp16.id == 0U && w_fp16.score == 1.0f;
}

static bool check_tiled_iu4() {
    constexpr unsigned W = 64, R = 32;
    std::vector<std::uint8_t> packed(std::size_t(R) * (W / 2U), 0U);
    auto put_nibble = [&](unsigned r, unsigned c, int q) {
        const std::size_t off = tiled_iu4_byte_offset(r, c, R);
        const unsigned shift = (c & 1U) * 4U;
        packed[off] = static_cast<std::uint8_t>((packed[off] & ~(15U << shift)) | ((unsigned(q) & 15U) << shift));
    };
    for (unsigned r = 0; r < R; ++r) {
        for (unsigned c = 0; c < W; ++c) {
            const int q = int((r * 7U + c * 3U) % 16U) - 8;
            put_nibble(r, c, q);
        }
    }
    for (unsigned r = 0; r < R; ++r) {
        for (unsigned kt = 0; kt < W / 16U; ++kt) {
            const std::size_t tile_off = (std::size_t(kt) * R + r) * 8U;
            std::uint32_t words[2]{};
            for (unsigned b = 0; b < 4U; ++b) {
                words[0] |= std::uint32_t(packed[tile_off + b]) << (8U * b);
                words[1] |= std::uint32_t(packed[tile_off + 4U + b]) << (8U * b);
            }
            for (unsigned j = 0; j < 16U; ++j) {
                const unsigned c = kt * 16U + j;
                const int expected = int((r * 7U + c * 3U) % 16U) - 8;
                const std::size_t off = tiled_iu4_byte_offset(r, c, R);
                if (off != tile_off + j / 2U) return false;
                if (tiled_iu4_nibble(packed[off], c) != expected) return false;
                const std::uint32_t word = words[j / 8U];
                const unsigned nib = (word >> ((j % 8U) * 4U)) & 15U;
                if (int(nib ^ 8U) - 8 != expected) return false;
            }
        }
    }
    return true;
}

int main() {
    using Odd = OrderedLayout<Config<64, 8209, 32>>;
    std::array<unsigned, 5> ordered{};
    unsigned pos = Odd::emit(0, 0x80000001U, ordered.data(), 0);
    pos = Odd::emit(1, 0, ordered.data(), pos);
    pos = Odd::emit(2, 0x80000002U, ordered.data(), pos);
    pos = Odd::emit(256, 1U << 16, ordered.data(), pos);
    if (pos != ordered.size() || ordered != std::array<unsigned, 5>{0, 31, 65, 95, 8208}) return 1;
    static_assert(Odd::words == 257 && Odd::begin(128) == 256 && Odd::begin(129) == 257);
    static_assert(OrderedLayout<Config<>>::begin(tile) == rows / 32);
    static_assert(Config<>::words == 96 && Config<>::probes == shards);
    static_assert(Config<4096, 248320>::probes == 243);
    static_assert(Config<5120, 248320, 2048>::words == 160 && Config<5120, 248320, 2048>::blocks == 970 &&
                  Config<5120, 248320, 2048>::probes == 243);
    static_assert(Config<5632, 262144, 2048>::words == 176 && Config<5632, 262144, 2048>::blocks == 1024 &&
                  Config<5632, 262144, 2048>::probes == 256);
    static_assert(Config<5632, 131072, 2048>::words == 176 && Config<5632, 131072, 2048>::blocks == 512 &&
                  Config<5632, 131072, 2048>::probes == 128);
    if (!check_shape<4096, 1025, 2048>() || !check_shape<2560, 259, 1536>()) return 1;
    if (!check_shape<5120, 1025, 2048>() || !check_shape<5632, 1025, 2048>()) return 1;
    if (!check_f16_act_rounding()) return 1;
    if (!check_tiled_iu4()) return 1;
    if (!check_gaussian_screen<5120, 2048>(9.42f) || !check_gaussian_screen<5632, 2048>(9.42f)) return 1;
    if (!check_scans<1536>() || !check_scans<2048>()) return 1;
    constexpr auto prefix_key = "STRIX_NANO_SCREEN_HEAD_ROT_PREFIX";
    constexpr auto sigma_key = "STRIX_NANO_SCREEN_HEAD_ROT_SIGMA";
    set_option(prefix_key, "");
    if (configured_prefix() != 2048) return 1;
    for (const char *value : {"1536", "2048"}) {
        set_option(prefix_key, value);
        if (configured_prefix() != std::strtoul(value, nullptr, 10)) return 1;
    }
    for (const char *bad : {"1024", "1792", "1536x", "3072"}) {
        set_option(prefix_key, bad);
        try {
            (void)configured_prefix();
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    set_option(prefix_key, "");
    static_assert(partials == 8192 && partials * waves == limit && rows == 4 * limit);
    static_assert(Split<2048>::last * sizeof(unsigned) == 128);
    for (unsigned count = 1; count <= max_batch; ++count)
        for (unsigned mask = 0; mask < (1U << count); ++mask)
            if (!check_verify_batch(count, mask)) return 1;
    if (!check_rescore(limit, false) || !check_rescore(limit + 1, false) ||
        !check_rescore(0, true)) return 1;
    static_assert(!fallback(39296) && fallback(157665) && fallback(0, true));
    set_option(sigma_key, "");
    const float baseline = configured_sigma();
    set_option(sigma_key, "9.42");
    const float looser = configured_sigma();
    if (baseline != 8.33f || looser != 9.42f) return 1;
    set_option(sigma_key, "8.33");
    if (configured_sigma() != baseline) return 1;
    for (const char *bad : {"8.32", "9.43", "nan", "inf", "8.33x", "0"}) {
        set_option(sigma_key, bad);
        try {
            (void)configured_sigma();
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    set_option(sigma_key, "");
    static_assert(!fallback(limit) && fallback(limit + 1));
    return check_split<2048>(looser, baseline) || check_split<1536>(looser, baseline);
}

template<unsigned prefix>
static int check_split(float baseline, float tighter) {
    using Layout = Split<prefix>;
    constexpr unsigned first = Layout::first, last = Layout::last;
    constexpr unsigned n = 8192;
    std::mt19937 rng(43);
    std::normal_distribution<float> gaussian;
    Vec x{}, tmp{}, w{}, winner{};
    for (float &v : x) v = gaussian(rng);
    const auto norm2 = [](const Vec &a) { return std::inner_product(a.begin(), a.end(), a.begin(), 0.f); };
    const float norm = std::sqrt(norm2(x));
    Vec y = x;
    rotate(y.data(), tmp.data(), 0, 1, [] {});
    if (std::abs(norm2(y) / norm2(x) - 1.f) > 1e-5f) return 1;
    float peak = 0;
    for (float v : y) peak = std::max(peak, std::abs(v));
    const float step = peak / 15;
    unsigned planes[96][5]{};
    for (unsigned i = 0; i < width; ++i) {
        const unsigned q = unsigned(quantize(y[i], step, i ^ mix(std::bit_cast<unsigned>(norm))));
        for (unsigned p = 0; p < 5; ++p) planes[i/32][p] |= ((q >> p) & 1U) << (i%32);
    }

    struct Row { float score, f[2], dot[2], upper[2]; };
    std::vector<Row> data(n);
    std::vector<unsigned> tail(n * last);
    std::vector<int> tail_dot(n);
    Envelope env[2]{};
    float residual_sum = 0;
    // Equalized, zero-mean population. Plant a strong winner and a duplicate
    // in the same shard to exercise the incumbent's lowest-ID tie rule.
    for (unsigned r = 0; r < n; ++r) {
        for (float &v : w) v = gaussian(rng);
        if (r == 43) {
            float shift = (12.f * norm - std::inner_product(w.begin(), w.end(), x.begin(), 0.f)) / norm2(x);
            for (unsigned i = 0; i < width; ++i) w[i] += shift * x[i];
            winner = w;
        }
        if (r == 91) w = winner;
        Row &row = data[r];
        row.score = std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
        rotate(w.data(), tmp.data(), 0, 1, [] {});
        const float sq = norm2(w);
        float l1 = 0;
        int dot = 0;
        for (unsigned j = 0; j < 96; ++j) {
            unsigned bits = 0;
            for (unsigned b = 0; b < 32; ++b) {
                float v = w[j*32+b];
                l1 += std::abs(v);
                bits |= unsigned(v >= 0) << b;
            }
            if (j >= first) {
                tail[Layout::tail_offset(r,j-first) - rows*first] = bits;
            } else if (Layout::scan_offset(r,j) != (r - r%tile)*first + j*tile + r%tile) {
                return 1;
            }
            for (unsigned p = 0; p < 5; ++p) {
                unsigned q = planes[j][p];
                dot += plane_weight(p) * (2 * std::popcount(bits & q) - std::popcount(q));
            }
            if (j + 1 != first && j != 95) continue;
            const unsigned k = unsigned(j == 95);
            tail_dot[r] = k ? dot - tail_dot[r] : dot;
            const Envelope e = residual(sq,l1,k ? width : prefix);
            env[k].a = std::max(env[k].a,e.a);
            env[k].b = std::max(env[k].b,e.b);
            row.f[k] = sq / l1;
            row.dot[k] = float(dot) * step;
            if (k) residual_sum += e.a / std::sqrt(float(width));
        }
    }
    // Read each contiguous row independently of the encoder's offset helper.
    for (unsigned r = n; r-- > 0;) {
        int dot = 0;
        for (unsigned j = 0; j < last; ++j) {
            if (Layout::tail_offset(r,j) != rows*first + r*last+j) return 1;
            const unsigned bits = tail[r*last+j];
            for (unsigned p = 0; p < 5; ++p) {
                const unsigned q = planes[first+j][p];
                dot += plane_weight(p) * (2 * std::popcount(bits & q) - std::popcount(q));
            }
        }
        if (dot != tail_dot[r]) return 1;
    }
    if (!(env[0].allowance(norm,step,tighter) < env[0].allowance(norm,step,baseline))) return 1;
    unsigned previous = n, previous_candidates = n;
    for (float sigma : {baseline, tighter}) {
        unsigned reference = 0;
        Winner selected{-INFINITY, 0};
        float cut = -INFINITY;
        for (unsigned base = 0; base < n; base += 1024) {
            unsigned probe = base;
            for (unsigned r = base; r < base + 1024; ++r) {
                Row &row = data[r];
                for (unsigned k = 0; k < 2; ++k)
                    row.upper[k] = row.f[k] * (row.dot[k] + env[k].allowance(norm,step,sigma));
                if (row.upper[0] > data[probe].upper[0]) probe = r;
                if (row.score > data[reference].score) reference = r;
            }
            selected = best(selected, {data[probe].score, probe});
            cut = selected.score;
        }
        unsigned scanned_in = 0, kept = 0;
        for (unsigned r = n; r-- > 0;) {
            if (data[r].upper[0] < cut) continue;
            ++scanned_in;
            if (data[r].upper[1] < cut) continue;
            selected = best(selected, {data[r].score, r});
            ++kept;
        }
        const float sw = residual_sum / n;
        std::printf("prefix=%u candidates=%u sigma=%.2f s_w=%.4f kept=%u/%u full=%u screened=%u\n",
                    prefix,scanned_in,sigma,sw,kept,n,reference,selected.id);
        if (scanned_in >= previous_candidates || scanned_in < kept) return 1;
        previous_candidates = scanned_in;
        if (std::abs(sw - 0.61f) >= 0.02f || kept < 2 || kept*100 >= n ||
            kept > previous || selected.id != reference || reference != 43 ||
            std::bit_cast<unsigned>(selected.score) != std::bit_cast<unsigned>(data[reference].score))
            return 1;
        previous = kept;
    }
    return 0;
}
