// CPU tests of the minimax-m3 MSA host reference: norm + RoPE and attention against double precision, the block
// indexer and selection against a brute-force sort, and (STRIX_MINIMAX_MSA_CASE=DIR) a real case exported from the
// float64 oracle by tools/minimax/export_msa_case.py.
#include "strix/minimax/pair_state.hpp"
#include "strix/minimax_msa.hpp"
#include "strix/minimax_moe.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace msa = strix::minimax::msa;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void test_kv_cache_bits() {
    namespace kv = strix::minimax::kv;
    namespace cache = strix::attn::cache_rows;
    constexpr unsigned count = 129, capacity = 137, slot = 1, layer = 2;
    constexpr std::array<unsigned, 3> legacy_widths{256, 256, 128};
    constexpr auto legacy_encode = [](float x) {
        const auto b = std::bit_cast<std::uint32_t>(x);
        return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U);
    };

    bool equal_rounding = true;
    for (std::uint32_t upper = 0; upper < 0x10000U; ++upper) {
        for (std::uint32_t lower : {0U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU}) {
            const auto x = std::bit_cast<float>((upper << 16U) | lower);
            equal_rounding &= msa::float_to_bf16(x) == legacy_encode(x);
        }
    }
    check(equal_rounding, "shared KV encoder preserves legacy BF16 bits");

    std::array<std::vector<std::uint16_t>, 3> actual, expected;
    for (unsigned plane = 0; plane < kv::rows.size(); ++plane) {
        const auto width = legacy_widths[plane];
        const auto base = kv::plane_offset(plane, slot, layer, capacity);
        const auto legacy_base = ((slot * 60U + layer) * capacity) * width;
        const auto size = kv::plane_offset(plane, slot + 1, 0, capacity);
        check(size == (slot + 1U) * 60U * capacity * width, "full KV plane allocation size");
        actual[plane].assign(size, 0x55aaU);
        expected[plane].assign(size, 0x55aaU);
        std::vector<float> source(count * width);
        for (unsigned pos = 0; pos < count; ++pos)
            for (unsigned d = 0; d < width; ++d) {
                const auto x = static_cast<float>(static_cast<int>((pos * 31U + d * 7U + plane * 47U) % 251U)
                                                  - 125) / 117.0F;
                source[pos * width + d] = x;
                expected[plane][legacy_base + pos * width + d] = legacy_encode(x);
            }

        constexpr unsigned prefix = 126;
        check(cache::store_rows_ref(source.data(), width, nullptr, 0, prefix, kv::rows[plane], actual[plane].data() + base),
              "shared KV append accepts a finite prefill chunk");
        constexpr std::array<std::uint32_t, 3> decode_positions{126, 127, 128};
        for (const auto pos : decode_positions)
            check(cache::store_rows_ref(source.data() + pos * width, width, &pos, 0, 1, kv::rows[plane],
                                        actual[plane].data() + base),
                  "shared KV append accepts a single decode row");
        check(actual[plane] == expected[plane], "exact full KV plane including unwritten rows");
        check(kv::plane_offset(plane, slot, layer, capacity, prefix) == legacy_base + prefix * width,
              "exact KV suffix start offset");
        check(strix::pair::state::piece_bytes(kv::pieces[plane], prefix, count) ==
                  (count - prefix) * width * sizeof(std::uint16_t),
              "exact KV suffix byte span");
    }

    const auto attention = [&](const auto& planes, bool shared) {
        const auto unpack = [&](unsigned plane, unsigned head) {
            const auto width = legacy_widths[plane];
            const auto base = shared ? kv::plane_offset(plane, slot, layer, capacity)
                                     : ((slot * 60U + layer) * capacity) * width;
            std::vector<float> out(count * msa::kHeadDim);
            for (unsigned pos = 0; pos < count; ++pos)
                for (unsigned d = 0; d < msa::kHeadDim; ++d) {
                    const auto bits = planes[plane][base + pos * width + head * msa::kHeadDim + d];
                    out[pos * msa::kHeadDim + d] = shared ? msa::bf16_to_float(bits)
                        : std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
                }
            return out;
        };
        std::array<float, msa::kHeadDim> q{};
        for (unsigned d = 0; d < q.size(); ++d) q[d] = static_cast<float>(d + 1U) / 131.0F;
        const auto index_keys = unpack(kv::index_key, 0);
        std::array<float, 2> scores{};
        msa::index_block_scores(q.data(), index_keys.data(), count, scores);
        const auto blocks = msa::select_blocks(scores);
        std::array<std::uint32_t, 2 * msa::kHeadDim> bits{};
        for (unsigned head = 0; head < 2; ++head) {
            const auto keys = unpack(kv::key, head), values = unpack(kv::value, head);
            std::array<float, msa::kHeadDim> out{};
            msa::sparse_attention(q.data(), 1, keys.data(), values.data(), count, blocks, out.data());
            for (unsigned d = 0; d < out.size(); ++d) bits[head * msa::kHeadDim + d] = std::bit_cast<std::uint32_t>(out[d]);
        }
        return bits;
    };
    check(attention(actual, true) == attention(expected, false), "exact attention output with shared KV row contract");
}

double rel_err(const std::vector<float>& a, const std::vector<double>& ref) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - ref[i]) * (a[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

void test_rope_bits() {
    static_assert(msa::kRotaryDim == 64U && msa::kRopeTheta == 1e7);
    constexpr std::uint64_t positions[]{0, 1, 63, 64, 127, 128, 4095, 4096, 32768, 200000, UINT64_MAX};
    for (double theta : {msa::kRopeTheta, 10000.0}) {
        for (std::uint64_t position : positions) {
            const auto actual = msa::rope_row(position, theta);
            for (unsigned i = 0; i < 32U; ++i) {
                const double inv = 1.0 / std::pow(theta, static_cast<double>(2U * i) / 64.0);
                const double angle = static_cast<double>(position) * inv;
                check(std::bit_cast<std::uint32_t>(actual.cos[i]) ==
                          std::bit_cast<std::uint32_t>(static_cast<float>(std::cos(angle))),
                      "RoPE cosine bits");
                check(std::bit_cast<std::uint32_t>(actual.sin[i]) ==
                          std::bit_cast<std::uint32_t>(static_cast<float>(std::sin(angle))),
                      "RoPE sine bits");
            }
        }
    }
}

void test_router_projection_bits() {
    namespace mm = strix::minimax::moe;
    const auto policy = mm::kRoutePolicy;
    std::mt19937 rng(41);
    std::vector<float> hidden(mm::kHidden), weights(std::size_t{mm::kExperts} * mm::kHidden);
    std::array<float, mm::kExperts> bias{}, scores{};
    auto sample = [&] { return static_cast<float>(static_cast<int>(rng() % 257U) - 128) / 127.0F; };
    for (unsigned row = 0; row < 8U; ++row) {
        for (auto& x : hidden) x = sample();
        for (auto& w : weights) w = sample();
        for (unsigned e = 0; e < mm::kExperts; ++e) {
            bias[e] = sample() * 0.125F;
            const float* w = weights.data() + std::size_t{e} * mm::kHidden;
            float lanes[mm::kRouterLanes]{};
            for (unsigned lane = 0; lane < mm::kRouterLanes; ++lane)
                for (unsigned j = lane; j < mm::kHidden; j += mm::kRouterLanes)
                    lanes[lane] = std::fma(hidden[j], w[j], lanes[lane]);
            msa::butterfly(lanes);
            const float shared = strix::moe::RouteStridedFmaXor32::dot_ref(hidden, std::span(w, mm::kHidden));
            check(std::bit_cast<std::uint32_t>(shared) == std::bit_cast<std::uint32_t>(lanes[0]), "router projection bits");
            scores[e] = 1.0F / (1.0F + msa::exp_f(-lanes[0]));
        }
        mm::RouteRow expected{};
        strix::moe::route_select_ref(policy, scores, bias, expected.ids, expected.weights);
        const auto actual = mm::route_row(hidden.data(), weights.data(), bias.data());
        for (unsigned k = 0; k < mm::kTopE; ++k) {
            check(actual.ids[k] == expected.ids[k], "router id");
            check(std::bit_cast<std::uint32_t>(actual.weights[k]) == std::bit_cast<std::uint32_t>(expected.weights[k]),
                  "router weight bits");
        }
    }
}

void test_norm_rope() {
    std::mt19937 rng(1);
    std::normal_distribution<float> n(0.0F, 3.0F);
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<float> x(128), w(128);
        for (auto& v : x) v = n(rng);
        for (auto& v : w) v = n(rng) * 0.2F;
        const std::uint64_t pos = static_cast<std::uint64_t>(rng() % 1000000);
        const auto rope = msa::rope_row(pos, 1e7);
        std::vector<double> ref(128);
        double ss = 0;
        for (float v : x) ss += static_cast<double>(v) * v;
        const double r = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
        for (int i = 0; i < 128; ++i) ref[i] = x[i] * r * (1.0 + w[i]);
        for (int i = 0; i < 32; ++i) {
            const double ang = static_cast<double>(pos) / std::pow(1e7, 2.0 * i / 64.0);
            const double a = ref[i], b = ref[i + 32];
            ref[i] = a * std::cos(ang) - b * std::sin(ang);
            ref[i + 32] = b * std::cos(ang) + a * std::sin(ang);
        }
        msa::head_norm_rope(x.data(), w.data(), rope);
        check(rel_err(x, ref) < 2e-6, "norm+rope vs double");
    }
}

void test_selection() {
    std::mt19937 rng(2);
    for (unsigned blocks = 1; blocks < 400; blocks += 7) {
        std::vector<float> s(blocks);
        for (auto& v : s) v = static_cast<float>(static_cast<int>(rng() % 20)) * 0.5F;  // many ties
        const auto got = msa::select_blocks(s);
        std::vector<std::uint32_t> want;
        if (blocks <= msa::kTopK) {
            for (unsigned b = 0; b < blocks; ++b) want.push_back(b);
        } else {
            std::vector<std::pair<float, std::uint32_t>> all;
            for (unsigned b = 0; b + 1 < blocks; ++b) all.emplace_back(-s[b], b);
            std::sort(all.begin(), all.end());
            for (unsigned i = 0; i + 1 < msa::kTopK; ++i) want.push_back(all[i].second);
            want.push_back(blocks - 1);
            std::sort(want.begin(), want.end());
        }
        check(got == want, "selection vs sort");
    }
}

void test_attention() {
    std::mt19937 rng(3);
    std::normal_distribution<float> n(0.0F, 1.0F);
    for (std::uint64_t count : {1ULL, 77ULL, 128ULL, 2048ULL, 2049ULL, 5000ULL}) {
        const unsigned heads = 16;
        std::vector<float> q(heads * 128), k(count * 128), v(count * 128), out(heads * 128);
        for (auto& x : q) x = n(rng) * 2.0F;
        for (auto& x : k) x = n(rng) * 2.0F;
        for (auto& x : v) x = n(rng);
        std::vector<float> scores(msa::block_count(count));
        for (std::size_t b = 0; b < scores.size(); ++b) scores[b] = n(rng);
        const auto blocks = msa::select_blocks(scores);
        msa::sparse_attention(q.data(), heads, k.data(), v.data(), count, blocks, out.data());
        std::vector<double> ref(heads * 128, 0.0);
        for (unsigned h = 0; h < heads; ++h) {
            std::vector<std::uint64_t> pos;
            for (auto b : blocks)
                for (std::uint64_t t = b * 128ULL; t < std::min<std::uint64_t>(count, (b + 1) * 128ULL); ++t) pos.push_back(t);
            std::vector<double> s(pos.size());
            double mx = -1e300;
            for (std::size_t j = 0; j < pos.size(); ++j) {
                double d = 0;
                for (int i = 0; i < 128; ++i) d += static_cast<double>(q[h * 128 + i]) * k[pos[j] * 128 + i];
                s[j] = d / std::sqrt(128.0);
                mx = std::max(mx, s[j]);
            }
            double den = 0;
            for (auto& x : s) den += (x = std::exp(x - mx));
            for (std::size_t j = 0; j < pos.size(); ++j)
                for (int i = 0; i < 128; ++i) ref[h * 128 + i] += s[j] / den * v[pos[j] * 128 + i];
        }
        check(rel_err(out, ref) < 2e-6, "sparse attention vs double");
    }
}

std::vector<float> read_f32(const std::string& path, std::size_t n) {
    std::vector<float> v(n);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(2);
    }
    return v;
}

void test_real_case(const std::string& dir) {
    std::ifstream meta(dir + "/meta.txt");
    std::uint64_t T = 0;
    std::size_t rows = 0;
    double theta = 0;
    int layer = 0;
    meta >> T >> rows >> theta >> layer;
    std::vector<std::uint64_t> pos(rows);
    for (auto& p : pos) meta >> p;
    const auto q = read_f32(dir + "/q.f32", rows * 64 * 128);
    const auto k = read_f32(dir + "/k.f32", T * 4 * 128);
    const auto v = read_f32(dir + "/v.f32", T * 4 * 128);
    const auto iq = read_f32(dir + "/iq.f32", rows * 4 * 128);
    const auto ik = read_f32(dir + "/ik.f32", T * 128);
    const auto attn = read_f32(dir + "/attn.f32", rows * 64 * 128);
    auto q_raw0 = read_f32(dir + "/q_raw0.f32", 64 * 128);
    const auto qw = read_f32(dir + "/q_norm_w.f32", 128);
    std::ifstream self(dir + "/sel.txt");
    // norm + RoPE of row 0 against the oracle's normed/roped q.
    const auto rope = msa::rope_row(pos[0], theta);
    double worst = 0;
    for (unsigned h = 0; h < 64; ++h) {
        msa::head_norm_rope(q_raw0.data() + h * 128, qw.data(), rope);
        std::vector<float> got(q_raw0.begin() + h * 128, q_raw0.begin() + (h + 1) * 128);
        std::vector<double> want(q.begin() + h * 128, q.begin() + (h + 1) * 128);
        worst = std::max(worst, rel_err(got, want));
    }
    std::printf("real case layer %d T %llu: norm+rope row %llu worst head rel err %.3e\n", layer,
                static_cast<unsigned long long>(T), static_cast<unsigned long long>(pos[0]), worst);
    check(worst < 2e-6, "real norm+rope");
    // Per-group K/V and selection.
    unsigned sel_equal = 0, sel_total = 0;
    double attn_worst = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint64_t count = pos[r] + 1;
        for (unsigned g = 0; g < 4; ++g) {
            std::string line;
            std::getline(self, line);
            std::istringstream ls(line);
            std::vector<std::uint32_t> oracle_sel;
            for (std::uint32_t b; ls >> b;) oracle_sel.push_back(b);
            std::vector<float> scores(msa::block_count(count));
            msa::index_block_scores(iq.data() + (r * 4 + g) * 128, ik.data(), count, scores);
            const auto sel = msa::select_blocks(scores);
            ++sel_total;
            sel_equal += sel == oracle_sel ? 1U : 0U;
            std::vector<float> kg(count * 128), vg(count * 128), out(16 * 128);
            for (std::uint64_t t = 0; t < count; ++t)
                for (int i = 0; i < 128; ++i) {
                    kg[t * 128 + i] = k[(t * 4 + g) * 128 + i];
                    vg[t * 128 + i] = v[(t * 4 + g) * 128 + i];
                }
            msa::sparse_attention(q.data() + (r * 64 + g * 16) * 128, 16, kg.data(), vg.data(), count, sel, out.data());
            std::vector<double> want(attn.begin() + (r * 64 + g * 16) * 128, attn.begin() + (r * 64 + g * 16 + 16) * 128);
            const double e = rel_err(out, want);
            if (sel == oracle_sel) attn_worst = std::max(attn_worst, e);
        }
    }
    std::printf("real case: selections equal %u/%u; attention worst rel err (equal selections) %.3e\n", sel_equal,
                sel_total, attn_worst);
    check(sel_equal == sel_total, "real selection equals oracle");
    check(attn_worst < 1e-5, "real attention vs oracle");
}

}  // namespace

int main() {
    test_kv_cache_bits();
    test_rope_bits();
    test_router_projection_bits();
    test_norm_rope();
    test_selection();
    test_attention();
    if (const char* dir = std::getenv("STRIX_MINIMAX_MSA_CASE")) test_real_case(dir);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("strix-minimax-msa-tests: all passed\n");
    return 0;
}
