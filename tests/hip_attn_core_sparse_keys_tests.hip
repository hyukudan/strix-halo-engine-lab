// Shared Keys-trait flash policy (src/attn_core/sparse_flash_keys.hpp) on the shared sparse flash core:
//  1. layout identity: a selected-list MLA shape (H 32 x 2 groups, D 512 + key tail 64, sink) read from padded rows
//     (row stride 768) and FP32 queries (head stride 768) gives the SAME BITS as the incumbent latent policy
//     (sparse_flash_mla.hpp LatentPolicy, List) on packed rows (576) and the bf16 query image: the policy only maps the
//     list / layout, the arithmetic is the core's;
//  2. window + pooled rows (attn_core/window_pool_keys.hpp, H 32 x 2 groups, D 512, sink) against an FP64 softmax with
//     the sink term: rel-L2 bound (FAST: bf16 operands);
//  3. `bench`: throughput of the two shapes at 2048 tokens (8K prompt tail: window 128 + pooled rows, list 2176).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/sparse_flash_keys.hpp"
#include "attn_core/sparse_flash_mla.hpp"
#include "attn_core/window_pool_keys.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace SK = strix::attn_core::sparse::keys;
namespace SM = strix::attn_core::sparse::mla;
namespace WP = strix::attn_core::window_pool;

void hok(hipError_t e, const char* w) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, hipGetErrorString(e));
        std::exit(2);
    }
}
std::uint16_t bf16(float x) {  // RNE (finite inputs)
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U);
}
float fbf(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    hok(hipMalloc(&d, h.size() * sizeof(T)), "malloc");
    hok(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return d;
}
template <class T> std::vector<T> host(const T* d, std::size_t n) {
    std::vector<T> h(n);
    hok(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "download");
    return h;
}

// A per-token selected list in the dense_decode RowListKeys form (last / slot by query position).
struct ListKeys {
    const std::uint32_t* ids;
    const std::uint32_t* counts;
    unsigned stride, pos0;
    __device__ unsigned last(unsigned t) const { return counts[t - pos0] - 1U; }
    __device__ unsigned slot(unsigned t, unsigned k) const { return ids[static_cast<std::size_t>(t - pos0) * stride + k]; }
};

struct MlaKeys {  // padded rows / query heads (768), as an exact Dim-768 cache stores them
    static constexpr unsigned kHeads = 32U, kGroups = 2U, kDim = 512U, kRope = 64U, kRowStride = 768U, kQueryStride = 768U;
    static constexpr float kScale = 0.0625F;
    static constexpr bool kSink = true;
};
struct MlaLatent {
    static constexpr unsigned kHeads = 32U, kLat = 512U, kRope = 64U, kGroups = 2U;
    static constexpr float kScale = 0.0625F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::List;
    static constexpr bool kSink = true;
};
struct PoolKeys {
    static constexpr unsigned kHeads = 32U, kGroups = 2U, kDim = 512U, kRope = 0U, kRowStride = 512U, kQueryStride = 512U;
    static constexpr float kScale = 0.04419417382415922F;  // 512^-1/2
    static constexpr bool kSink = true;
};
constexpr unsigned kH = 64U;  // heads per position (2 groups of 32)

// 1. selected list, padded vs packed layout: bitwise.
bool layout_identity(unsigned tokens, unsigned positions, unsigned cap, bool timing) {
    std::mt19937 g(77U);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<std::uint16_t> packed(std::size_t{positions} * 576U), padded(std::size_t{positions} * 768U, 0U);
    for (unsigned p = 0; p < positions; ++p)
        for (unsigned i = 0; i < 576U; ++i) padded[std::size_t{p} * 768U + i] = packed[std::size_t{p} * 576U + i] = bf16(nd(g));
    std::vector<float> q(std::size_t{tokens} * kH * 768U, 0.0F);
    std::vector<std::uint16_t> qt(std::size_t{tokens} * kH * 576U);
    for (std::size_t th = 0; th < std::size_t{tokens} * kH; ++th)
        for (unsigned i = 0; i < 576U; ++i) qt[th * 576U + i] = bf16(q[th * 768U + i] = 0.5F * nd(g));
    std::vector<float> sinks(kH);
    for (auto& s : sinks) s = nd(g);
    const unsigned t0 = positions - tokens;
    std::vector<std::uint32_t> ids(std::size_t{tokens} * cap), counts(tokens);
    for (unsigned r = 0; r < tokens; ++r) {
        const unsigned t = t0 + r;
        counts[r] = timing ? std::min(cap, t + 1U) : 1U + static_cast<unsigned>(g() % std::min(cap, t + 1U));
        for (unsigned j = 0; j < counts[r]; ++j)  // ascending positions <= t (any list: the core does not order them)
            ids[std::size_t{r} * cap + j] = static_cast<std::uint32_t>((t + 1U - counts[r]) + j);
    }
    auto *dpk = dev(packed), *dpd = dev(padded), *dqt = dev(qt);
    auto* dq = dev(q);
    auto* ds = dev(sinks);
    auto *di = dev(ids), *dc = dev(counts);
    std::vector<float> zero(std::size_t{tokens} * kH * 512U, 0.0F);
    float *o1 = dev(zero), *o2 = dev(zero);
    const typename SK::Policy<MlaKeys, ListKeys>::Args a{dpd, ListKeys{di, dc, cap, t0}, t0, dq, ds, o1};
    const typename SM::LatentPolicy<MlaLatent>::Args b{dpk, di, dc, cap, t0, 0U, 0U, dqt, ds, o2};
    bool pass = true;
    if (!timing) {
        SK::attend<MlaKeys, ListKeys>(a, tokens, cap, nullptr);
        strix::attn_core::sparse::launch_flash_rows<SM::LatentPolicy<MlaLatent>, 32U>(b, tokens * 2U, nullptr, cap);
        hok(hipDeviceSynchronize(), "sync");
        const auto h1 = host(o1, zero.size()), h2 = host(o2, zero.size());
        std::size_t diff = 0;
        for (std::size_t i = 0; i < h1.size(); ++i) diff += std::memcmp(&h1[i], &h2[i], 4) != 0;
        pass = diff == 0;
        std::printf("mla list, rows 768 / q 768 vs latent policy rows 576 / bf16 image: %zu of %zu outputs differ -> %s\n", diff,
                    h1.size(), pass ? "PASS (bitwise)" : "FAIL");
    } else {
        hipEvent_t e0, e1;
        hok(hipEventCreate(&e0), "e");
        hok(hipEventCreate(&e1), "e");
        float best = 1e30F;
        for (unsigned it = 0; it < 5; ++it) {
            hok(hipEventRecord(e0, nullptr), "e");
            SK::attend<MlaKeys, ListKeys>(a, tokens, cap, nullptr);
            hok(hipEventRecord(e1, nullptr), "e");
            hok(hipEventSynchronize(e1), "e");
            float ms = 0;
            hok(hipEventElapsedTime(&ms, e0, e1), "e");
            best = std::min(best, ms);
        }
        const double flop = 2.0 * tokens * kH * cap * (576.0 + 512.0);
        std::printf("bench mla list: tokens %u x keys %u x 64 heads: %.3f ms, %.2f TF/s\n", tokens, cap, best, flop / best * 1e-9);
    }
    for (void* p : {static_cast<void*>(dpk), static_cast<void*>(dpd), static_cast<void*>(dqt), static_cast<void*>(dq),
                    static_cast<void*>(ds), static_cast<void*>(di), static_cast<void*>(dc), static_cast<void*>(o1),
                    static_cast<void*>(o2)})
        (void)hipFree(p);
    return pass;
}

// 2. window + pooled rows vs FP64 with the sink.
bool window_pool(unsigned tokens, unsigned t0, bool timing) {
    const unsigned max_positions = t0 + tokens, pooled = max_positions / 128U + 1U;
    const WP::Keys keys{128U, 128U, max_positions};
    std::mt19937 g(91U);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<std::uint16_t> rows(std::size_t{max_positions + pooled} * 512U);
    for (auto& x : rows) x = bf16(nd(g));
    std::vector<float> q(std::size_t{tokens} * kH * 512U), sinks(kH);
    for (auto& x : q) x = 0.5F * nd(g);
    for (auto& s : sinks) s = nd(g);
    auto* dr = dev(rows);
    auto *dq = dev(q), *ds = dev(sinks);
    std::vector<float> zero(q.size(), 0.0F);
    float* dout = dev(zero);
    const typename SK::Policy<PoolKeys, WP::Keys>::Args a{dr, keys, t0, dq, ds, dout};
    const unsigned max_keys = keys.last(max_positions - 1U) + 1U;
    bool pass = true;
    if (!timing) {
        SK::attend<PoolKeys, WP::Keys>(a, tokens, max_keys, nullptr);
        hok(hipDeviceSynchronize(), "sync");
        const auto o = host(dout, zero.size());
        double worst = 0.0, sum = 0.0;
        for (unsigned r = 0; r < tokens; ++r) {
            const unsigned t = t0 + r, n = keys.last(t) + 1U;
            for (unsigned h = 0; h < kH; ++h) {
                const float* qr = &q[(std::size_t{r} * kH + h) * 512U];
                std::vector<double> s(n);
                double m = sinks[h];
                for (unsigned k = 0; k < n; ++k) {
                    const std::uint16_t* kr = &rows[std::size_t{keys.slot(t, k)} * 512U];
                    double d = 0.0;
                    for (unsigned i = 0; i < 512U; ++i) d += static_cast<double>(qr[i]) * fbf(kr[i]);
                    s[k] = d * PoolKeys::kScale;
                    m = std::max(m, s[k]);
                }
                double l = std::exp(static_cast<double>(sinks[h]) - m);
                for (auto& x : s) l += (x = std::exp(x - m));
                double e2 = 0.0, r2 = 0.0;
                for (unsigned i = 0; i < 512U; ++i) {
                    double ref = 0.0;
                    for (unsigned k = 0; k < n; ++k) ref += s[k] * fbf(rows[std::size_t{keys.slot(t, k)} * 512U + i]);
                    ref /= l;
                    const double d = o[(std::size_t{r} * kH + h) * 512U + i] - ref;
                    e2 += d * d;
                    r2 += ref * ref;
                }
                const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
                worst = std::max(worst, std::isfinite(rel) ? rel : 1e9);
                sum += rel;
            }
        }
        pass = worst < 2e-2;
        std::printf("window+pool H 64 D 512 sink, t %u..%u (keys %u..%u): row/head rel L2 mean %.3e worst %.3e (bound 2e-2) -> %s\n",
                    t0, t0 + tokens - 1U, keys.last(t0) + 1U, max_keys, sum / (double(tokens) * kH), worst, pass ? "PASS" : "FAIL");
    } else {
        hipEvent_t e0, e1;
        hok(hipEventCreate(&e0), "e");
        hok(hipEventCreate(&e1), "e");
        float best = 1e30F;
        for (unsigned it = 0; it < 5; ++it) {
            hok(hipEventRecord(e0, nullptr), "e");
            SK::attend<PoolKeys, WP::Keys>(a, tokens, max_keys, nullptr);
            hok(hipEventRecord(e1, nullptr), "e");
            hok(hipEventSynchronize(e1), "e");
            float ms = 0;
            hok(hipEventElapsedTime(&ms, e0, e1), "e");
            best = std::min(best, ms);
        }
        const double flop = 4.0 * tokens * kH * 512.0 * max_keys;
        std::printf("bench window+pool: tokens %u x keys <= %u x 64 heads: %.3f ms, <= %.2f TF/s\n", tokens, max_keys, best,
                    flop / best * 1e-9);
    }
    (void)hipFree(dr);
    (void)hipFree(dq);
    (void)hipFree(ds);
    (void)hipFree(dout);
    return pass;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    bool ok = true;
    ok &= layout_identity(48U, 2400U, 2176U, false);
    ok &= window_pool(64U, 0U, false);     // window only, no pooled row before 127
    ok &= window_pool(64U, 600U, false);   // window + 4..5 pooled rows
    if (bench) {
        layout_identity(2048U, 8192U, 2176U, true);
        window_pool(2048U, 6144U, true);
    }
    std::printf("attn-core sparse keys tests: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
