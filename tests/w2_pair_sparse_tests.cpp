#include <strix/hip/core/moe_w2_pair_sparse.cuh>
#include <bit>
#include <cstdio>
#include <random>

using namespace strix::moe;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("W2 pair contract mismatch");
}

template<unsigned M>
void exercise(unsigned live, bool stagger) {
    constexpr unsigned width = 37, blocks = 7, mid = blocks * 32;
    std::mt19937 rng(58);
    std::vector<std::uint8_t> raw(width * blocks * 17);
    for (unsigned i = 0; i < raw.size(); ++i)
        raw[i] = static_cast<std::uint8_t>(i % 17 ? rng() : 115 + rng()%25);
    const auto p = pack_w2_pairs(raw, width, mid);
    float x[M * mid] = {};
    for (unsigned m = 0; m < M; ++m)
        for (unsigned b = 0; b < blocks; ++b)
            for (unsigned j = 0; j < 16; ++j) {
                const unsigned k = m*mid + b*32 + (j+b+(stagger ? m*4 : 0))%16;
                x[k] = -0.f;
                if (j >= live) continue;
                if (j%3 != 1) x[k] = float(1+rng()%10000)/113.f;
                if (j%3 != 0) x[k+16] = float(1+rng()%10000)/997.f;
            }
    for (unsigned r = 0; r < width; ++r) {
        float sum[M] = {}, ref[M] = {};
        for (unsigned b = 0; b < blocks; ++b) {
            const auto* a = x + b*32;
            const auto mask = w2_pair_mask<M>(a,mid);
            if (!stagger) check(unsigned(std::popcount(mask)) == live);
            const auto* codes = p.codes.data() + b*16*width+r;
            const auto e = p.exponents[b*width+r];
            if (mask == 65535)
                w2_pair_detail::block<M,true>(codes,width,e,a,mid,mask,sum);
            else if (mask)
                w2_pair_detail::block<M,false>(codes,width,e,a,mid,mask,sum);
            const auto* src = raw.data() + (r*blocks+b)*17;
            for (unsigned m = 0; m < M; ++m) {
                float dot = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned j = (i/8)*4 + i%4;
                    const unsigned h = (i/4)%2;
                    const auto n = std::uint8_t((src[1+j] >> (4*h)) & 15);
                    dot = std::fma(e2m1_nibble_to_fp32(n), a[m*mid+j+16*h], dot);
                }
                const volatile float scaled = dot * e8m0_to_fp32(*src);
                ref[m] += scaled;
            }
        }
        for (unsigned m = 0; m < M; ++m)
            check(std::bit_cast<unsigned>(ref[m]) == std::bit_cast<unsigned>(sum[m]));
    }
}

int main() {
    for (unsigned n : {0U,4U,8U,12U,16U}) {
        exercise<1>(n,false);
        exercise<4>(n,false);
        exercise<8>(n,false);
        exercise<4>(n,true);
        exercise<8>(n,true);
    }
    float a[128] = {};
    for (unsigned i = 0; i < 12; ++i) a[i] = 1.f;
    check(w2_pair_mask<4>(a,32) == 4095);
    a[127] = std::numeric_limits<float>::denorm_min();
    check(w2_pair_mask<4>(a,32) == 65535);
    check(w2_pair_mask<4>(a,32,13) == 36863);
    check(w2_pair_mask<1>(a,32,0) == 4095);
    std::uint8_t bad[17] = {255};
    try {
        (void)pack_w2_pairs(bad,1,32);
        return 1;
    } catch (const std::invalid_argument&) {}
    std::puts("W2 pair dense parity passed");
}
