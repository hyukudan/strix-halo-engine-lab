#include <strix/models/nemochonk/flash_w2_pair_sparse_bind.hpp>
#include <bit>
#include <random>

namespace flash = strix::nemochonk::flash_w2_pair_sparse;
using W2 = flash::Binding;
namespace moe = strix::moe;

static_assert(W2::memory_budget_bytes(1) == 2994733056ULL);
static_assert(W2::memory_budget_bytes() == 107810390016ULL);
static_assert(flash::top_k == 10 && flash::moe_layers == 36 && flash::E == 512);

static_assert(flash::H == 7168 && flash::D == 1536 && W2::blocks == 224);

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Flash W2 binding mismatch");
}

template<unsigned M>
static void compare(W2::LayerView p, const std::uint8_t* src, unsigned dead) {
    float x[M * flash::H] = {};
    std::mt19937 rng(67 + dead);
    unsigned masks[W2::blocks]{};
    for (unsigned b = 0; b < W2::blocks; ++b) {
        unsigned expected = 0;
        for (unsigned j = dead; j < 16; ++j) {
            const unsigned pair = (j + b) % 16;
            expected |= 1U << pair;
            // Some pairs are live only in the last row. Exercise both split halves.
            for (unsigned m = 0; m < M; ++m) {
                if (j % 3 == 0 && m + 1 != M) continue;
                const auto i = m * flash::H + b * 32 + pair;
                const float v = float(1 + rng() % 1000) / 400.f;
                if ((j + m) % 3 != 1) x[i] = v * v;
                if ((j + m) % 3 != 0) x[i + 16] = v * v * .75f;
            }
        }
        masks[b] = moe::w2_pair_mask<M>(x + b * 32, flash::H);
        check(masks[b] == expected);
    }
    for (unsigned r = 0; r < flash::D; ++r) {
        float sum[M]{}, ref[M]{};
        for (unsigned b = 0; b < W2::blocks; ++b) {
            const auto* a = x+b*32;
            const auto* codes = p.codes + b*16*flash::D+r;
            const auto e = p.exponents[b*flash::D+r];
            if (masks[b] == 0xffffU)
                moe::w2_pair_detail::block<M,true>(codes,flash::D,e,a,flash::H,masks[b],sum);
            else if (masks[b])
                moe::w2_pair_detail::block<M,false>(codes,flash::D,e,a,flash::H,masks[b],sum);

            // Dense B17 dot32 visits four lows then four highs per word.
            const auto* w = src + (r*W2::blocks+b)*17;
            for (unsigned m = 0; m < M; ++m) {
                float dot = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned j = i/8*4+i%4, half = i/4%2;
                    const auto n = std::uint8_t((w[1+j] >> (4*half)) & 15);
                    dot = std::fma(moe::e2m1_nibble_to_fp32(n), a[m*flash::H+j+16*half], dot);
                }
                const volatile float scaled = dot * moe::e8m0_to_fp32(*w);
                ref[m] += scaled;
            }
        }
        for (unsigned m = 0; m < M; ++m)
            check(std::bit_cast<unsigned>(sum[m]) == std::bit_cast<unsigned>(ref[m]));
    }
}

int main(int argc, char**) {
    // CTest sets the Nano switch opposite to this explicit policy.
    const moe::W2PairPolicy policy{argc == 1};
    if (argc > 1) {
        check(!W2::enabled(policy));
        const auto empty = W2::pack_layer_w2_pair_sparse(policy, {});
        check(empty.codes.empty() && empty.exponents.empty());
        return 0;
    }
    check(W2::enabled(policy));
    std::vector<std::uint8_t> raw(W2::memory_budget_bytes(1,2));
    std::mt19937 rng(58);
    for (std::size_t i = 0; i < raw.size(); ++i)
        raw[i] = std::uint8_t(i%17 ? rng() : 115+rng()%25);
    try {
        (void)W2::pack_layer_w2_pair_sparse(policy, raw);
        return 1;
    } catch (const std::invalid_argument&) {}
    const auto layer = W2::pack_layer_w2_pair_sparse(policy, raw,2);
    check(layer.codes.size() == 2*W2::code_bytes);
    check(layer.exponents.size() == 2*W2::exponent_bytes);
    const W2::LayerView view{layer.codes.data(), layer.exponents.data(), 2};
    check(!view.expert(2).codes);
    for (unsigned dead : {0U,4U,8U,12U,16U}) {
        const auto p = view.expert(1);
        const auto* src = raw.data()+W2::expert_bytes;
        compare<1>(p,src,dead);
        compare<4>(p,src,dead);
        compare<8>(p,src,dead);
    }
}
