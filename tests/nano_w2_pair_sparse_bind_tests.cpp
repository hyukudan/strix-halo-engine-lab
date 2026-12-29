#include <strix/core/moe_wave32_gemv.cuh>
#include <strix/models/nemochonk/nano_w2_pair_sparse_bind.hpp>
#include <strix/weight/formats/ieee_half.hpp>
#include <bit>
#include <random>

namespace nano = strix::nemochonk::nano_w2_pair_sparse;
namespace moe = strix::moe;

static_assert(nano::memory_budget_bytes(1) == 855638016ULL);
static_assert(nano::memory_budget_bytes() == 23957864448ULL);
static_assert(nano::top_k == 10);
static_assert(nano::compact_decode(1, 10, 512, 768));
static_assert(!nano::compact_decode(2, 10, 512, 768));
static_assert(!nano::compact_decode(1, 9, 512, 768));
static_assert(!nano::compact_decode(1, 10, 256, 768));
static_assert(!nano::compact_decode(1, 10, 512, 512));
using Route = nano::ReplacementRoute;
static_assert(Route{1, 1, true, false, false, false, false}.eligible());
static_assert(!Route{2, 1, true, false, false, false, false}.eligible());
static_assert(!Route{1, 2, true, false, false, false, false}.eligible());
static_assert(!Route{1, 1, false, false, false, false, false}.eligible());
static_assert(!Route{1, 1, true, true, false, false, false}.eligible());
static_assert(!Route{1, 1, true, false, true, false, false}.eligible());
static_assert(!Route{1, 1, true, false, false, true, false}.eligible());
static_assert(!Route{1, 1, true, false, false, false, true}.eligible());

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

// Host model of the two interleaved half2 accumulators in the dense CUDA reference.
static float rounded_half(float v) {
    std::uint16_t h{};
    check(strix::weight::ieee_half::encode_finite(v, h));
    return strix::weight::ieee_half::decode(h);
}

static float dot_ih2(const std::uint8_t* src, const float* x) {
    float acc[2][2]{};
    for (unsigned j = 0; j < 16; ++j)
        for (unsigned h = 0; h < 2; ++h) {
            const auto code = std::uint8_t((src[1+j] >> (4*h)) & 15U);
            auto& v = acc[j%2][h];
            v = rounded_half(std::fma(moe::e2m1_nibble_to_fp32(code), x[j+16*h], v));
        }
    return (rounded_half(acc[0][0]+acc[1][0]) + rounded_half(acc[0][1]+acc[1][1])) *
           moe::e8m0_to_fp32(src[0]);
}

// Emulate the two device broadcasts and arithmetic policies on the same
// four-row load and scalar visitation path used by the routed kernels.
template<bool Half>
struct FourRows {
    const float* x;
    float sums[4][2][2]{};
    unsigned visited{};

    void add(unsigned t, unsigned codes) {
        check(x[t] != 0.f && !(visited & (1U << t)));
        visited |= 1U << t;
        for (unsigned i = 0; i < 4; ++i) {
            const auto code = std::uint8_t((codes >> (8*i)) & 15U);
            auto& v = sums[i][Half ? t%2 : 0][Half ? t/16 : 0];
            v = std::fma(moe::e2m1_nibble_to_fp32(code), x[t], v);
            if constexpr (Half) v = rounded_half(v);
        }
    }

    float result(unsigned i) const {
        const auto& a = sums[i];
        if constexpr (Half)
            return rounded_half(a[0][0]+a[1][0]) + rounded_half(a[0][1]+a[1][1]);
        return a[0][0];
    }
};

// Exercise the GGUF down orientation, including the final block of expert 1.
static void check_routed(const std::vector<std::uint8_t>& raw) {
    constexpr auto blocks = nano::H / 32;
    constexpr auto count = 2 * nano::D * blocks;
    static_assert(nano::single_row(1, 10));
    static_assert(!nano::single_row(8, 80) && !nano::single_row(8, 10));
    std::vector<std::uint8_t> planes(raw.size());
    for (unsigned i = 0; i < count; ++i)
        moe::w2_pair_detail::pack_block(raw.data(), planes.data(), count, blocks, nano::D, i);

    namespace detail = moe::w2_pair_detail;
    check(detail::aligned_tile(planes.data(), planes.data()+count*16, nano::D));
    check(!detail::aligned_tile(planes.data()+1, planes.data(), nano::D));
    check(!detail::aligned_tile(planes.data(), planes.data()+1, nano::D));
    check(!detail::aligned_tile(planes.data(), planes.data(), 96));
    static_assert(nano::D / detail::tile_rows * nano::top_k * detail::waves == 960);

    // Five vectors give exactly 10,240 pairs, including an integral 70% dead.
    for (unsigned dead : {0U, 25U, 50U, 70U, 100U}) {
        for (unsigned sample = 0; sample < 5; ++sample) {
            float x[nano::H]{};
            unsigned votes[blocks]{};
            for (unsigned b = 0; b < blocks; ++b) {
                for (unsigned j = 0; j < 16; ++j) {
                    const unsigned k = (sample * blocks + b) * 16 + j;
                    if ((k * 37) % 20 < dead / 5) {
                        x[b*32+j] = -0.f;
                        continue;
                    }
                    if (k % 3 != 1) x[b*32+j] = float(k+1)/113.f;
                    if (k % 3 != 0) x[b*32+j+16] = -float(k+1)/997.f;
                }
                for (unsigned t = 0; t < 32; ++t)
                    if (x[b*32+t] != 0.f) votes[b] |= 1U << t;
            }
            const auto compare_rows = [&]<unsigned lanes>(auto dot) {
                for (unsigned r = 0; r < nano::D; r += 4) {
                    float ref[4][lanes]{}, got[4][lanes]{};
                    for (unsigned b = 0; b < blocks; ++b) {
                        const auto* src = raw.data() + ((nano::D+r)*blocks+b)*17;
                        for (unsigned i = 0; i < 4; ++i)
                            ref[i][b%lanes] += dot(src+i*blocks*17, x+b*32);
                        if (!votes[b]) continue;
                        const auto idx = (blocks+b)*nano::D+r;
                        const auto scales = detail::load_four(planes.data()+count*16+idx);
                        const auto* row = planes.data() + (blocks+b)*16*nano::D+r;
                        FourRows<lanes == 16> sparse{x+b*32};
                        detail::visit_four(row, nano::D, votes[b], sparse);
                        check(sparse.visited == votes[b]);
                        for (unsigned i = 0; i < 4; ++i)
                            got[i][b%lanes] += sparse.result(i) *
                                moe::e8m0_to_fp32(std::uint8_t(scales >> (8*i)));
                    }
                    for (unsigned i = 0; i < 4; ++i) {
                        for (unsigned step = lanes/2; step; step /= 2)
                            for (unsigned j = 0; j < step; ++j) {
                                ref[i][j] += ref[i][j+step];
                                got[i][j] += got[i][j+step];
                            }
                        check(std::bit_cast<unsigned>(got[i][0]) == std::bit_cast<unsigned>(ref[i][0]));
                    }
                }
            };
            compare_rows.template operator()<32>(strix::core::moe_wave32::b17_dot32);
            for (auto& v : x) v = rounded_half(v);
            compare_rows.template operator()<16>(dot_ih2);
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
