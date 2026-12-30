#include "strix/hip/core/dsa_selected_pf.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace pf = strix::hip::core::selected_pf;
using Row = std::array<float, pf::width>;

// Model the producer lanes and the aligned PV reads, including the XOR
// permutation of the two eight-half pieces of each fragment.
template<bool Packed>
static bool check_value_layout() {
    std::array<unsigned, pf::width * pf::tile> lds{};
    if constexpr (Packed) {
        for (unsigned wave = 0; wave < 8; ++wave)
            for (unsigned r = 0; r < 8; ++r) {
                unsigned banks = 0;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const unsigned d = lane * 8 + r;
                    const unsigned index = pf::packed_index(d, wave * 8);
                    if (index % 8 || index + 7 >= lds.size()) return false;
                    const unsigned group = 1U << (index / 8 % 8);
                    if (banks & group) return false;
                    banks |= group;
                    if (lane % 8 == 7) banks = 0;
                    for (unsigned i = 0; i < 8; ++i)
                        lds[index + i] = 1 + (wave * 8 + i) * pf::width + d;
                }
            }
    } else for (unsigned t = 0; t < 128; ++t) {
        const unsigned slot = t / 32 * 16 + t % 16;
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned r = 0; r < 16; ++r) {
                const unsigned d = i * 32 + (t / 16 % 2) * 16 + r;
                const unsigned index = pf::value_index(d, slot);
                if (index >= lds.size() || lds[index]) return false;
                lds[index] = 1 + slot * pf::width + d;
            }
    }
    for (unsigned key = 0; key < pf::tile; key += 8) {
        unsigned banks = 0;
        for (unsigned d = 0; d < pf::width; ++d) {
            const unsigned index = Packed ? pf::packed_index(d, key) : pf::value_index(d, key);
            if (index % 8) return false;
            const unsigned group = 1U << (index / 8 % 8);
            if (banks & group) return false;
            banks |= group;
            if (d % 8 == 7) banks = 0;
            for (unsigned r = 0; r < 8; ++r)
                if (lds[index + r] != 1 + (key + r) * pf::width + d) return false;
        }
    }
    return true;
}

int main() {
    if (!check_value_layout<false>() || !check_value_layout<true>()) return 1;
    constexpr unsigned n = 2050;
    std::mt19937 rng(103);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<Row> k(n), v(n);
    std::vector<unsigned> ids(n);
    std::iota(ids.begin(), ids.end(), 0U);
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned d = 0; d < pf::width; ++d) {
            k[i][d] = random(rng);
            v[i][d] = random(rng);
        }
    }
    if (pf::workspace_elements(n) != n * 512 || pf::decode(0xb8, 2) != -2) return 1;
    float worst = 0;
    for (unsigned count : {0U, 1U, 7U, 63U, 64U, 65U, 127U, 128U, 129U, 2048U, 2051U}) {
        for (unsigned mode = 0; mode < 4; ++mode) {
            std::shuffle(ids.begin(), ids.end(), rng);
            const unsigned limit = mode == 1 ? n / 2 : n;
            if (mode == 2) std::fill_n(ids.begin(), std::min(count, 64U), ~0U);
            Row q{};
            for (float &x : q) x = random(rng);
            if (mode == 3) {
                q = {};
                q[0] = 32768;
                if (count) ids[0] = 0;
                if (count > 64) ids[64] = 1;
                k[0][0] = -2;
                k[1][0] = 2;
            }
            // Independent FP32 materialized softmax, no half rounding.
            std::vector<float> logits(std::min(count, n), -INFINITY);
            float peak = -INFINITY;
            for (unsigned j = 0; j < logits.size(); ++j) {
                if (ids[j] >= limit) continue;
                logits[j] = std::inner_product(q.begin(), q.end(), k[ids[j]].begin(), 0.0f) / 16;
                peak = std::max(peak, logits[j]);
            }
            Row ref{}, out{};
            float sum = 0;
            for (unsigned j = 0; j < logits.size(); ++j) {
                if (ids[j] >= limit) continue;
                const float w = std::exp(logits[j] - peak);
                sum += w;
                for (unsigned d = 0; d < pf::width; ++d) ref[d] += w * v[ids[j]][d];
            }

            // Emulate one head with the device's operand and probability rounding.
            const auto keys = strix::attn::selected_keys(ids.data(), &count, 0, n);
            pf::Online state;
            for (unsigned start = 0; start < keys.size; start += pf::tile) {
                float scores[pf::tile];
                float high = -INFINITY;
                for (unsigned j = 0; j < pf::tile; ++j) {
                    const unsigned id = pf::lookup(keys, start + j, limit);
                    scores[j] = -INFINITY;
                    if (id == limit) continue;
#if STRIX_DSA_SELECTED_PF_SWIZZLE_8W
                    float partial[2] = {};
                    for (unsigned d = 0; d < pf::width; ++d)
                        partial[d / 128] += float(_Float16(q[d])) * float(_Float16(k[id][d]));
                    scores[j] = partial[0] / 16 + partial[1] / 16;
#else
                    float dot = 0;
                    for (unsigned d = 0; d < pf::width; ++d)
                        dot += float(_Float16(q[d])) * float(_Float16(k[id][d]));
                    scores[j] = dot / 16;
#endif
                    high = std::max(high, scores[j]);
                }
                const float factor = state.advance(high);
                for (float &x : out) x *= factor;
                float weights[pf::tile];
                for (unsigned j = 0; j < pf::tile; ++j) {
                    const unsigned id = pf::lookup(keys, start + j, limit);
                    weights[j] = state.probability(scores[j]);
                    if (id == limit) continue;
                    for (unsigned d = 0; d < pf::width; ++d)
                        out[d] += float(_Float16(weights[j])) * float(_Float16(v[id][d]));
                }
                for (unsigned step = 32; step; step /= 2)
                    for (unsigned j = 0; j < step; ++j) weights[j] += weights[j + step];
                state.sum = state.sum * factor + weights[0];
            }
            for (unsigned d = 0; d < pf::width; ++d) {
                const float error = std::abs(out[d] / (state.sum != 0.0f ? state.sum : 1) -
                                             ref[d] / (sum != 0.0f ? sum : 1));
                if (!std::isfinite(error)) return 1;
                worst = std::max(worst, error);
            }
        }
    }
    std::printf("selected prefill max absolute error %.9g\n", double(worst));
    return worst > 0.0005f;
}
