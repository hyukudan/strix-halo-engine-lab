#include <strix/models/nemochonk/nano_w2_pair_sparse_bind.hpp>
#include <bit>
#include <random>

namespace nano = strix::nemochonk::nano_w2_pair_sparse;
namespace moe = strix::moe;

static_assert(nano::memory_budget_bytes(1) == 855638016ULL);
static_assert(nano::memory_budget_bytes() == 23957864448ULL);
static_assert(nano::top_k == 10);

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Nano W2 binding mismatch");
}

template<unsigned M>
static void compare(nano::LayerView p, const std::uint8_t* src, unsigned dead) {
    float x[M * nano::D] = {};
    std::mt19937 rng(67 + dead);
    unsigned masks[nano::blocks]{};
    for (unsigned b = 0; b < nano::blocks; ++b) {
        for (unsigned m = 0; m < M; ++m) {
            for (unsigned j = dead; j < 16; ++j) {
                const auto i = m*nano::D + b*32 + (j+b)%16;
                if ((j+m)%3 != 1) x[i] = float(1+rng()%1000)/113.f;
                if ((j+m)%3 != 0) x[i+16] = -float(1+rng()%1000)/997.f;
            }
        }
        masks[b] = moe::w2_pair_mask<M>(x+b*32, nano::D);
        check(unsigned(std::popcount(masks[b])) == 16-dead);
    }
    for (unsigned r = 0; r < nano::H; ++r) {
        float sum[M]{}, ref[M]{};
        for (unsigned b = 0; b < nano::blocks; ++b) {
            const auto* a = x+b*32;
            const auto* codes = p.codes + b*16*nano::H+r;
            const auto e = p.exponents[b*nano::H+r];
            if (masks[b] == 0xffffU)
                moe::w2_pair_detail::block<M,true>(codes,nano::H,e,a,nano::D,masks[b],sum);
            else if (masks[b])
                moe::w2_pair_detail::block<M,false>(codes,nano::H,e,a,nano::D,masks[b],sum);

            // Dense B17 dot32 visits four lows then four highs per word.
            const auto* w = src + (r*nano::blocks+b)*17;
            for (unsigned m = 0; m < M; ++m) {
                float dot = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned j = i/8*4+i%4, half = i/4%2;
                    const auto n = std::uint8_t((w[1+j] >> (4*half)) & 15);
                    dot = std::fma(moe::e2m1_nibble_to_fp32(n), a[m*nano::D+j+16*half], dot);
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
    if (argc > 1) {
        check(!nano::enabled());
        const auto empty = nano::pack_layer_w2_pair_sparse({});
        check(empty.codes.empty() && empty.exponents.empty());
        return 0;
    }
    check(nano::enabled());
    std::vector<std::uint8_t> raw(nano::memory_budget_bytes(1,2));
    std::mt19937 rng(58);
    for (std::size_t i = 0; i < raw.size(); ++i)
        raw[i] = std::uint8_t(i%17 ? rng() : 115+rng()%25);
    try {
        (void)nano::pack_layer_w2_pair_sparse(raw);
        return 1;
    } catch (const std::invalid_argument&) {}
    const auto layer = nano::pack_layer_w2_pair_sparse(raw,2);
    check(layer.codes.size() == 2*nano::code_bytes);
    check(layer.exponents.size() == 2*nano::exponent_bytes);
    const nano::LayerView view{layer.codes.data(), layer.exponents.data(), 2};
    check(!view.expert(2).codes);
    for (unsigned dead : {0U,4U,8U,12U,16U}) {
        const auto p = view.expert(1);
        const auto* src = raw.data()+nano::expert_bytes;
        compare<1>(p,src,dead);
        compare<4>(p,src,dead);
        compare<8>(p,src,dead);
    }
}
