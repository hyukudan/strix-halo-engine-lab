#include <strix/core/moe_wave32_gemv.cuh>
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

// Exercise the GGUF down orientation, including the final block of expert 1.
static void check_routed(const std::vector<std::uint8_t>& raw) {
    constexpr auto blocks = nano::H / 32;
    constexpr auto count = 2 * nano::D * blocks;
    std::vector<std::uint8_t> soa(raw.size());
    auto* scales = soa.data() + count * 16;
    for (std::size_t i = 0; i < count; ++i) {
        scales[i] = raw[i*17];
        for (unsigned j = 0; j < 16; ++j) soa[i*16+j] = raw[i*17+1+j];
    }
    for (unsigned live : {0U, 1U, 12U, 13U, 16U}) {
        float x[32] = {};
        for (unsigned j = 0; j < live; ++j) x[j + (j%2)*16] = float(j+1);
        const auto mask = live > 12 ? 0xffffU : moe::w2_pair_mask<1>(x, 32);
        for (std::size_t i = count/2; i < count; ++i) {
            const auto* src = raw.data() + i*17;
            const auto ref = strix::core::moe_wave32::b17_dot32(src, x);
            for (bool planar : {false, true}) {
                std::uint8_t block[17];
                block[0] = moe::w2_pair_detail::load_pairs(
                    block+1, planar ? soa.data() : raw.data(), planar ? scales : nullptr, i, mask);
                const auto got = strix::core::moe_wave32::b17_dot32(block, x);
                check(std::bit_cast<unsigned>(got) == std::bit_cast<unsigned>(ref));
                for (unsigned j = 0; j < 16; ++j)
                    check(block[1+j] == ((mask & (1U << j)) ? src[1+j] : 0));
            }
        }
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
    check_routed(raw);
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
