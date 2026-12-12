// Host test of the ERNIE device MLA indexer's changed invariants (src/ernie/hip/index_device.hpp, index_geometry.hpp):
//  1. The list geometry (scored rows, rows taken, list length, dense bound) equals the host's SparseWindowReference and
//     the length of select_indexed_rows_reference's list at every position.
//  2. The device selection rule (shared Radix3 statement, ratio 1, k = 2048) + the window equals the host
//     weighted_index_top_k_reference + append_window on scores with heavy ties and signed zeros.
//  3. The device key form (block amax, power-of-two scale, E2M1 round trip written as the dequantised row) equals the
//     host's pack + unpack of the index entry.
#include "attn_core/select_radix3_rule.hpp"
#include "attn_core/sparse_index_reference.hpp"
#include "ernie/hip/index_geometry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace idx = strix::ernie::device::idx;
namespace ac = strix::attn_core;
namespace rule = strix::attn_core::select::radix3::rule;
namespace sf = strix::weight::scalar_float;

namespace {
int g_failures = 0;
#define CHECK(cond)                                                                            \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

void geometry() {
    for (unsigned p = 0; p < 9000U; ++p) {
        const ac::SparseWindowReference window(p, idx::kWindow, idx::kTopK);
        CHECK(idx::history(p) == window.history);
        CHECK((p < idx::kDenseRows) == window.dense());
        std::vector<std::uint32_t> rows(idx::taken(p));
        window.append_window(rows);
        CHECK(rows.size() == idx::list_length(p));
        if (window.dense()) CHECK(idx::list_length(p) == p + 1U && idx::taken(p) == idx::history(p));
        else CHECK(idx::taken(p) == idx::kTopK && idx::list_length(p) <= idx::kListMax);
    }
}

// At 2176 one historical row is dropped for the first time. Only head
// 63 likes the newest historical key. The prefill gate excludes that head,
// so an accidentally gated decode changes the actual selected list.
void phase_boundary() {
    using strix::exec::Phase;
    static_assert(idx::kDenseRows == 2176U);
    for (const auto phase : {Phase::prefill, Phase::decode, Phase::verify})
        CHECK(idx::scoring_heads(2175U, phase) == 0U);
    constexpr unsigned dim = 128U;
    std::vector<float> q(idx::kHeads * dim), weights(idx::kHeads, 1.0F);
    q[63U * dim] = 1.0F;
    std::vector<float> gate(idx::kHeads, 1.0F), bias(idx::kHeads);
    const auto gated = ac::index_head_weights_reference(weights, gate, bias, 8U);
    std::vector<float> key(dim);
    const auto zero = ac::pack_index_fp4_reference(key);
    key[0] = 1.0F;
    const auto winner = ac::pack_index_fp4_reference(key);
    for (unsigned p : {2176U, 2177U}) {
        const auto history = idx::history(p);
        const auto select = [&](Phase phase) {
            const auto heads = idx::scoring_heads(p, phase);
            CHECK(heads == (phase == Phase::prefill ? 8U : 64U));
            auto rows = ac::weighted_index_top_k_reference(q, heads == 8U ? gated : weights, dim, history,
                idx::kTopK, [&](std::size_t row) -> const auto& { return row == history - 1U ? winner : zero; });
            ac::SparseWindowReference(p, idx::kWindow, idx::kTopK).append_window(rows);
            return rows;
        };
        const auto prompt = select(Phase::prefill), decode = select(Phase::decode);
        CHECK(prompt[idx::kTopK - 1U] == idx::kTopK - 1U);
        CHECK(decode[idx::kTopK - 1U] == history - 1U);
        CHECK(prompt != decode && decode == select(Phase::verify));
        CHECK(decode.back() == p && prompt.back() == p);
    }
}

void selection() {
    std::mt19937 rng(7);
    for (const unsigned p : {2176U, 2177U, 2300U, 4095U, 8191U}) {
        for (const unsigned levels : {3U, 50U, 100000U}) {  // few levels = ties at the cut-off
            const unsigned hist = idx::history(p);
            std::vector<float> scores(hist);
            for (auto& s : scores) {
                const auto v = static_cast<int>(rng() % levels) - static_cast<int>(levels / 2U);
                s = v == 0 ? ((rng() & 1U) != 0U ? 0.0F : -0.0F) : static_cast<float>(v) * 0.25F;
            }
            auto device = rule::select_tokens(scores, idx::kTopK, 1U, hist);
            for (unsigned row = hist; row <= p; ++row) device.push_back(row);
            auto host = ac::ordered_top_k<float>(scores, idx::kTopK);
            const ac::SparseWindowReference window(p, idx::kWindow, idx::kTopK);
            window.append_window(host);
            CHECK(device == host);
            CHECK(device.size() == idx::list_length(p));
        }
    }
}

// The device key form for one 128-element row (blocks of 32 held in the lanes of a wave: amax over the lanes).
std::vector<float> device_form(const std::vector<float>& key) {
    std::vector<float> out(key.size());
    for (std::size_t block = 0; block < key.size(); block += 32U) {
        float amax = 0.0F;
        for (std::size_t i = 0; i < 32U; ++i) amax = std::fmax(amax, std::fabs(key[block + i]));
        amax = std::fmax(amax, 7.05296657e-38F);
        const int exponent = sf::log2_ceil_positive_normal(amax * (1.0F / 6.0F));
        const float scale = sf::pow2f(exponent);
        for (std::size_t i = 0; i < 32U; ++i) {
            const float q = key[block + i] / scale;
            const auto code = sf::e2m1_encode(std::fmin(std::fmax(q, -6.0F), 6.0F));
            out[block + i] = sf::e2m1(code) * sf::e8m0(static_cast<std::uint8_t>(exponent + 127));
        }
    }
    return out;
}

void key_form() {
    std::mt19937 rng(11);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (unsigned trial = 0; trial < 2000U; ++trial) {
        std::vector<float> key(128U);
        const float spread = std::ldexp(1.0F, static_cast<int>(rng() % 20U) - 10);
        for (auto& v : key) v = sf::bf16_round(dist(rng) * spread * ((rng() % 7U) == 0U ? 0.0F : 1.0F));
        std::vector<float> host(128U);
        ac::unpack_index_fp4_reference(ac::pack_index_fp4_reference(key), host);
        const auto device = device_form(key);
        for (std::size_t i = 0; i < key.size(); ++i) {
            std::uint32_t a, b;
            std::memcpy(&a, &device[i], 4);
            std::memcpy(&b, &host[i], 4);
            CHECK(a == b);
        }
    }
}
}  // namespace

int main() {
    geometry();
    phase_boundary();
    selection();
    key_form();
    if (g_failures != 0) {
        std::fprintf(stderr, "ernie index select tests: %d failures\n", g_failures);
        return 1;
    }
    std::puts("ernie index select tests: ok");
    return 0;
}
