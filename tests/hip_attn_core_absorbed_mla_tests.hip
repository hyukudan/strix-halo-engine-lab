// Focused HIP unit tests + R=2048 micro-benchmark for shared absorbed FlashMLA prefill
// (src/attn_core/absorbed_mla_flash_prefill.hpp + sparse_flash_wmma.hpp + sparse_flash_mla.hpp).
// Verifies parity across SWA ring (including NaN-poisoned out-of-window halo & unaligned tails),
// dense causal DSA (including odd tails, non-zero p0, and mixed empty/non-empty rows), NoPE (kRope=0),
// TP-half (H=16), PolicyOutOp (BF16 output), FP64 exact reference, STRIX_ATTN_FLASH_MULTI_QUERY=0
// rollback (bitwise), and decode/verify (tokens < 16) bitwise guard under auto.
#include "strix/hip/legacy_intrinsics.hpp"
#include "attn_core/sparse_flash_mla.hpp"
#include "strix/env_arms.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace strix::attn_core;
using namespace strix::attn_core::sparse;
using namespace strix::attn_core::sparse::mla;

#define HIP_CHECK(expr)                                                                                      \
    do {                                                                                                     \
        hipError_t err__ = (expr);                                                                           \
        if (err__ != hipSuccess) {                                                                           \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), __FILE__, __LINE__);   \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)

static void set_arm_env(const char* name, const char* val) {
    strix::env_arms::set_env(name, val);
    strix::env_arms::generation_ref().fetch_add(1U, std::memory_order_acq_rel);
}

static std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u = 0U;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

static float bf16_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float x = 0.0F;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

struct SwaSpec {
    static constexpr unsigned kHeads = 32U, kLat = 512U, kRope = 64U, kGroups = 2U;
    static constexpr float kScale = 0.08838834764831845F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::Window;
    static constexpr bool kSink = true;
};
struct DsaSpec {
    static constexpr unsigned kHeads = 32U, kLat = 512U, kRope = 64U, kGroups = 1U;
    static constexpr float kScale = 0.08838834764831845F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::List;
    static constexpr bool kSink = true;
};
struct NopeDsaSpec {
    static constexpr unsigned kHeads = 32U, kLat = 512U, kRope = 0U, kGroups = 1U;
    static constexpr float kScale = 0.04419417382415922F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::List;
    static constexpr bool kSink = false;
};
struct DsaHalfSpec {
    static constexpr unsigned kHeads = 16U, kLat = 512U, kRope = 64U, kGroups = 1U;
    static constexpr float kScale = 0.08838834764831845F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::List;
    static constexpr bool kSink = true;
};
struct SwaHalfSpec {
    static constexpr unsigned kHeads = 16U, kLat = 512U, kRope = 64U, kGroups = 2U;
    static constexpr float kScale = 0.08838834764831845F;
    static constexpr strix::attn::mla::Select kSelect = strix::attn::mla::Select::Window;
    static constexpr bool kSink = true;
};

using SwaPolicy = LatentPolicy<SwaSpec>;
using DsaPolicy = LatentPolicy<DsaSpec>;
using NopeDsaPolicy = LatentPolicy<NopeDsaSpec>;
using DsaHalfPolicy = LatentPolicy<DsaHalfSpec>;
using SwaHalfPolicy = LatentPolicy<SwaHalfSpec>;

// PolicyOutOp wrapper (BF16 output) to verify PolicyHasOutOp<P> path.
struct DsaOutOpPolicy : DsaPolicy {
    struct Args : DsaPolicy::Args {
        std::uint16_t* out16;
    };
    static constexpr tile::Operand kOutOp = tile::Operand::bf16;
    __device__ static std::uint16_t* out_op(const Args& a, unsigned r) {
        return a.out16 + static_cast<std::size_t>(r) * kHeads * kDim;
    }
};

struct DiffStats {
    float max_abs = 0.0F;
    std::size_t mismatches = 0U;
    bool has_nan = false;
};

static DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s;
    for (std::size_t i = 0U; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            s.has_nan = true;
            ++s.mismatches;
            continue;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (d > s.max_abs) s.max_abs = d;
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++s.mismatches;
    }
    return s;
}

template <class P>
static void fp64_reference(const std::vector<std::uint16_t>& hq, const std::vector<std::uint16_t>& hc,
                           const std::vector<float>& hsinks, const std::vector<std::uint32_t>& hlists,
                           const std::vector<std::uint32_t>& hlistn, unsigned tokens, unsigned p0, unsigned win,
                           unsigned ring_mask, std::vector<float>& out) {
    constexpr unsigned H = P::kHeads, Grps = P::kGroups, Htot = H * Grps, D = P::kDim, R = absorbed::rope_dim<P>();
    constexpr unsigned Dk = D + R;
    out.assign(static_cast<std::size_t>(tokens) * Htot * D, 0.0F);
    for (unsigned t = 0U; t < tokens; ++t) {
        unsigned n = 0U, lo = 0U;
        if constexpr (P::kWindow) {
            const unsigned tp = p0 + t;
            n = strix::attn::mla::window_count(tp, win);
            lo = tp + 1U - n;
        } else {
            n = hlistn[t];
        }
        if (n == 0U) continue;
        for (unsigned h = 0U; h < Htot; ++h) {
            const std::uint16_t* qp = hq.data() + (static_cast<std::size_t>(t) * Htot + h) * Dk;
            std::vector<double> scores(n, 0.0);
            double max_s = -std::numeric_limits<double>::infinity();
            for (unsigned j = 0U; j < n; ++j) {
                const unsigned pos = P::kWindow ? ((lo + j) & ring_mask) : hlists[j];
                const std::uint16_t* kp = hc.data() + static_cast<std::size_t>(pos) * Dk;
                double dot = 0.0;
                for (unsigned d = 0U; d < Dk; ++d) dot += static_cast<double>(bf16_to_f32(qp[d])) * static_cast<double>(bf16_to_f32(kp[d]));
                scores[j] = dot * static_cast<double>(P::kScaleLog2) / 1.4426950408889634;
                if (scores[j] > max_s) max_s = scores[j];
            }
            double sum = 0.0;
            std::vector<double> w(n, 0.0);
            for (unsigned j = 0U; j < n; ++j) {
                w[j] = std::exp(scores[j] - max_s);
                sum += w[j];
            }
            if constexpr (absorbed::PolicyHasSink<P>) {
                sum += std::exp(static_cast<double>(hsinks[h]) - max_s);
            }
            float* op = out.data() + (static_cast<std::size_t>(t) * Htot + h) * D;
            for (unsigned d = 0U; d < D; ++d) {
                double acc = 0.0;
                for (unsigned j = 0U; j < n; ++j) {
                    const unsigned pos = P::kWindow ? ((lo + j) & ring_mask) : hlists[j];
                    const std::uint16_t* vp = hc.data() + static_cast<std::size_t>(pos) * Dk;
                    acc += w[j] * static_cast<double>(bf16_to_f32(vp[d]));
                }
                op[d] = static_cast<float>(acc / sum);
            }
        }
    }
}

template <class P>
static int test_case(const char* name, unsigned tokens, unsigned p0, unsigned win, unsigned cache_rows,
                     bool poison_unused_ring, bool check_fp64, bool mixed_empty = false) {
    constexpr unsigned H = P::kHeads, Grps = P::kGroups, Htot = H * Grps, D = P::kDim, R = absorbed::rope_dim<P>();
    constexpr unsigned Dk = D + R;
    const std::size_t q_elems = static_cast<std::size_t>(tokens) * Htot * Dk;
    const std::size_t c_elems = static_cast<std::size_t>(cache_rows) * Dk;
    const std::size_t o_elems = static_cast<std::size_t>(tokens) * Htot * D;

    std::vector<std::uint16_t> hq(q_elems), hc(c_elems, 0x7fc0U);  // bf16 qNaN if poisoned
    for (std::size_t i = 0U; i < q_elems; ++i)
        hq[i] = f32_to_bf16(0.28F * std::sin(0.013F * static_cast<float>(i % 4093U) + 0.1F));

    const unsigned ring_mask = cache_rows - 1U;
    if (!poison_unused_ring) {
        for (std::size_t i = 0U; i < c_elems; ++i)
            hc[i] = f32_to_bf16(0.28F * std::cos(0.017F * static_cast<float>(i % 4099U) - 0.2F));
    } else {
        // Only populate the exact valid SWA ring slots [lo_first .. p0 + tokens - 1]; leave all others NaN!
        const unsigned lo_first = p0 + 1U - strix::attn::mla::window_count(p0, win);
        const unsigned hi_last = p0 + tokens - 1U;
        for (unsigned pos = lo_first; pos <= hi_last; ++pos) {
            const unsigned slot = pos & ring_mask;
            for (unsigned d = 0U; d < Dk; ++d) {
                const std::size_t idx = static_cast<std::size_t>(slot) * Dk + d;
                hc[idx] = f32_to_bf16(0.28F * std::cos(0.017F * static_cast<float>((pos * 131U + d) % 4099U)));
            }
        }
    }

    std::vector<float> hsinks(Htot);
    for (unsigned h = 0U; h < Htot; ++h) hsinks[h] = -0.5F + 0.03F * static_cast<float>(h);

    const unsigned list_len = p0 + tokens;
    std::vector<std::uint32_t> hlists(list_len), hlistn(tokens);
    for (unsigned i = 0U; i < list_len; ++i) hlists[i] = i;
    for (unsigned t = 0U; t < tokens; ++t) {
        if (mixed_empty && (t % 3U == 0U)) hlistn[t] = 0U;
        else hlistn[t] = p0 + t + 1U;
    }

    std::uint16_t *dq = nullptr, *dc = nullptr;
    float *ds = nullptr, *dout = nullptr;
    std::uint32_t *dl = nullptr, *dn = nullptr;
    HIP_CHECK(hipMalloc(&dq, q_elems * 2U));
    HIP_CHECK(hipMalloc(&dc, c_elems * 2U));
    HIP_CHECK(hipMalloc(&ds, Htot * 4U));
    HIP_CHECK(hipMalloc(&dout, o_elems * 4U));
    HIP_CHECK(hipMalloc(&dl, std::max<std::size_t>(1U, list_len) * 4U));
    HIP_CHECK(hipMalloc(&dn, tokens * 4U));
    HIP_CHECK(hipMemcpy(dq, hq.data(), q_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dc, hc.data(), c_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, hsinks.data(), Htot * 4U, hipMemcpyHostToDevice));
    if (list_len > 0U) HIP_CHECK(hipMemcpy(dl, hlists.data(), list_len * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dn, hlistn.data(), tokens * 4U, hipMemcpyHostToDevice));

    typename P::Args a{};
    a.cache = dc;
    a.lists = dl;
    a.list_n = dn;
    a.list_stride = 0U;
    a.t0 = p0;
    a.window = win;
    a.ring_mask = ring_mask;
    a.qt = dq;
    a.sinks = ds;
    a.out = dout;

    auto run_mode = [&](const char* env_val, std::vector<float>& dst) {
        set_arm_env("STRIX_ATTN_FLASH_MULTI_QUERY", env_val);
        HIP_CHECK(hipMemset(dout, 0xaa, o_elems * 4U));
        launch_flash_rows<P, 32U>(a, tokens * Grps, 0);
        HIP_CHECK(hipDeviceSynchronize());
        dst.resize(o_elems);
        HIP_CHECK(hipMemcpy(dst.data(), dout, o_elems * 4U, hipMemcpyDeviceToHost));
    };

    // Baseline T=32 via direct kernel + via rollback=0 (must be bitwise identical!).
    std::vector<float> ref_t32(o_elems), rb_t32, out_t16, out_mq128, out_mq64;
    HIP_CHECK(hipMemset(dout, 0xaa, o_elems * 4U));
    flash_rows_kernel<P, 32U, true><<<tokens * Grps, RowGeometry<P, 32U>::kThreads, 0, 0>>>(a);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(ref_t32.data(), dout, o_elems * 4U, hipMemcpyDeviceToHost));

    run_mode("0", rb_t32);
    const DiffStats d_rb = compare_f32(ref_t32, rb_t32);

    run_mode("t16", out_t16);
    const DiffStats d_t16 = compare_f32(ref_t32, out_t16);

    run_mode("mq128", out_mq128);
    const DiffStats d_mq128 = compare_f32(ref_t32, out_mq128);
    const DiffStats d_mq128_vs_t16 = compare_f32(out_t16, out_mq128);

    run_mode("mq64", out_mq64);
    const DiffStats d_mq64 = compare_f32(ref_t32, out_mq64);
    const DiffStats d_mq64_vs_t16 = compare_f32(out_t16, out_mq64);

    float fp64_err_t16 = 0.0F, fp64_err_s1v2 = 0.0F;
    if (check_fp64) {
        std::vector<float> ref64;
        fp64_reference<P>(hq, hc, hsinks, hlists, hlistn, tokens, p0, win, ring_mask, ref64);
        fp64_err_t16 = compare_f32(ref64, out_t16).max_abs;
        fp64_err_s1v2 = compare_f32(ref64, out_mq64).max_abs;
    }

    // Verify auto mode: decode/verify (tokens < 16) must stay bitwise on T=32; prefill (tokens >= 16) uses S1-v2 M=64.
    std::vector<float> out_auto;
    run_mode("auto", out_auto);
    const DiffStats d_auto = tokens < absorbed::kMultiQueryAutoMinTokens ? compare_f32(ref_t32, out_auto)
                                                                         : compare_f32(out_mq64, out_auto);

    const bool ok = !d_rb.has_nan && d_rb.mismatches == 0U &&
                    !d_t16.has_nan && d_t16.max_abs < 1e-3F &&
                    !d_mq128.has_nan && d_mq128.max_abs < 1e-3F && d_mq128_vs_t16.max_abs < 1e-3F &&
                    !d_mq64.has_nan && d_mq64.max_abs < 1e-3F && d_mq64_vs_t16.max_abs < 1e-3F &&
                    !d_auto.has_nan && d_auto.mismatches == 0U &&
                    (!check_fp64 || (fp64_err_t16 < 5e-3F && fp64_err_s1v2 < 5e-3F));

    std::printf("  %-26s rb=%zu  t16=%.2e  s1v2=%.2e(vs_t16=%.2e)  mq128=%.2e  auto_diff=%zu",
                name, d_rb.mismatches, d_t16.max_abs, d_mq64.max_abs, d_mq64_vs_t16.max_abs,
                d_mq128.max_abs, d_auto.mismatches);
    if (check_fp64) std::printf("  fp64(t16=%.2e,s1v2=%.2e)", fp64_err_t16, fp64_err_s1v2);
    std::printf("  [%s]\n", ok ? "PASS" : "FAIL");

    HIP_CHECK(hipFree(dq));
    HIP_CHECK(hipFree(dc));
    HIP_CHECK(hipFree(ds));
    HIP_CHECK(hipFree(dout));
    HIP_CHECK(hipFree(dl));
    HIP_CHECK(hipFree(dn));
    return ok ? 0 : 1;
}

static int test_out_op() {
    constexpr unsigned tokens = 32U, Htot = 32U, D = 512U, Dk = 576U, cache_rows = 32U;
    const std::size_t q_elems = static_cast<std::size_t>(tokens) * Htot * Dk;
    const std::size_t c_elems = static_cast<std::size_t>(cache_rows) * Dk;
    const std::size_t o_elems = static_cast<std::size_t>(tokens) * Htot * D;
    std::vector<std::uint16_t> hq(q_elems), hc(c_elems);
    for (std::size_t i = 0U; i < q_elems; ++i) hq[i] = f32_to_bf16(0.25F * std::sin(0.011F * static_cast<float>(i % 1009U)));
    for (std::size_t i = 0U; i < c_elems; ++i) hc[i] = f32_to_bf16(0.25F * std::cos(0.019F * static_cast<float>(i % 1013U)));
    std::vector<float> hsinks(Htot, 0.2F);
    std::vector<std::uint32_t> hlists(tokens), hlistn(tokens);
    for (unsigned t = 0U; t < tokens; ++t) { hlists[t] = t; hlistn[t] = t + 1U; }

    std::uint16_t *dq = nullptr, *dc = nullptr, *dout16 = nullptr;
    float* ds = nullptr;
    std::uint32_t *dl = nullptr, *dn = nullptr;
    HIP_CHECK(hipMalloc(&dq, q_elems * 2U));
    HIP_CHECK(hipMalloc(&dc, c_elems * 2U));
    HIP_CHECK(hipMalloc(&ds, Htot * 4U));
    HIP_CHECK(hipMalloc(&dout16, o_elems * 2U));
    HIP_CHECK(hipMalloc(&dl, tokens * 4U));
    HIP_CHECK(hipMalloc(&dn, tokens * 4U));
    HIP_CHECK(hipMemcpy(dq, hq.data(), q_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dc, hc.data(), c_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, hsinks.data(), Htot * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dl, hlists.data(), tokens * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dn, hlistn.data(), tokens * 4U, hipMemcpyHostToDevice));

    DsaOutOpPolicy::Args a{};
    a.cache = dc; a.lists = dl; a.list_n = dn; a.list_stride = 0U;
    a.qt = dq; a.sinks = ds; a.out16 = dout16;

    auto run16 = [&](const char* mode, std::vector<float>& out_f32) {
        set_arm_env("STRIX_ATTN_FLASH_MULTI_QUERY", mode);
        HIP_CHECK(hipMemset(dout16, 0, o_elems * 2U));
        launch_flash_rows<DsaOutOpPolicy, 32U>(a, tokens, 0);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<std::uint16_t> raw(o_elems);
        HIP_CHECK(hipMemcpy(raw.data(), dout16, o_elems * 2U, hipMemcpyDeviceToHost));
        out_f32.resize(o_elems);
        for (std::size_t i = 0U; i < o_elems; ++i) out_f32[i] = bf16_to_f32(raw[i]);
    };
    std::vector<float> ref, t16, mq128, s1v2;
    run16("0", ref);
    run16("t16", t16);
    run16("mq128", mq128);
    run16("s1v2", s1v2);
    const DiffStats dt = compare_f32(ref, t16);
    const DiffStats dm = compare_f32(ref, mq128);
    const DiffStats ds2 = compare_f32(ref, s1v2);
    const bool ok = !dt.has_nan && dt.max_abs < 5e-3F && !dm.has_nan && dm.max_abs < 5e-3F &&
                    !ds2.has_nan && ds2.max_abs < 5e-3F;
    std::printf("  %-26s t16=%.2e  s1v2=%.2e  mq128=%.2e  [%s]\n", "DSA OutOp (BF16 out)", dt.max_abs, ds2.max_abs,
                dm.max_abs, ok ? "PASS" : "FAIL");
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dc)); HIP_CHECK(hipFree(ds));
    HIP_CHECK(hipFree(dout16)); HIP_CHECK(hipFree(dl)); HIP_CHECK(hipFree(dn));
    return ok ? 0 : 1;
}

static int test_sparse_list_guard() {
    // Per-token sparse key lists (list_stride > 0) must stay bitwise on T=32 under auto and explicit modes.
    constexpr unsigned tokens = 32U, stride = 48U, cache_rows = 128U, Htot = 32U, D = 512U, Dk = 576U;
    const std::size_t q_elems = static_cast<std::size_t>(tokens) * Htot * Dk;
    const std::size_t c_elems = static_cast<std::size_t>(cache_rows) * Dk;
    const std::size_t o_elems = static_cast<std::size_t>(tokens) * Htot * D;
    std::vector<std::uint16_t> hq(q_elems), hc(c_elems);
    for (std::size_t i = 0U; i < q_elems; ++i) hq[i] = f32_to_bf16(0.25F * std::sin(0.017F * static_cast<float>(i % 1009U)));
    for (std::size_t i = 0U; i < c_elems; ++i) hc[i] = f32_to_bf16(0.25F * std::cos(0.013F * static_cast<float>(i % 1013U)));
    std::vector<float> hsinks(Htot, 0.1F);
    std::vector<std::uint32_t> hlists(static_cast<std::size_t>(tokens) * stride, 0U), hlistn(tokens);
    for (unsigned t = 0U; t < tokens; ++t) {
        hlistn[t] = 17U + (t % 29U);
        for (unsigned j = 0U; j < hlistn[t]; ++j) hlists[t * stride + j] = (t * 3U + j * 2U) % cache_rows;
    }

    std::uint16_t *dq = nullptr, *dc = nullptr;
    float *ds = nullptr, *dout = nullptr;
    std::uint32_t *dl = nullptr, *dn = nullptr;
    HIP_CHECK(hipMalloc(&dq, q_elems * 2U)); HIP_CHECK(hipMalloc(&dc, c_elems * 2U));
    HIP_CHECK(hipMalloc(&ds, Htot * 4U)); HIP_CHECK(hipMalloc(&dout, o_elems * 4U));
    HIP_CHECK(hipMalloc(&dl, hlists.size() * 4U)); HIP_CHECK(hipMalloc(&dn, tokens * 4U));
    HIP_CHECK(hipMemcpy(dq, hq.data(), q_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dc, hc.data(), c_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, hsinks.data(), Htot * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dl, hlists.data(), hlists.size() * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dn, hlistn.data(), tokens * 4U, hipMemcpyHostToDevice));

    DsaPolicy::Args a{};
    a.cache = dc; a.lists = dl; a.list_n = dn; a.list_stride = stride;
    a.qt = dq; a.sinks = ds; a.out = dout;

    std::vector<float> ref_t32(o_elems), out_auto(o_elems), out_s1v2(o_elems);
    HIP_CHECK(hipMemset(dout, 0xaa, o_elems * 4U));
    flash_rows_kernel<DsaPolicy, 32U, true><<<tokens, RowGeometry<DsaPolicy, 32U>::kThreads, 0, 0>>>(a);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(ref_t32.data(), dout, o_elems * 4U, hipMemcpyDeviceToHost));

    auto run_m = [&](const char* mode, std::vector<float>& dst) {
        set_arm_env("STRIX_ATTN_FLASH_MULTI_QUERY", mode);
        HIP_CHECK(hipMemset(dout, 0xaa, o_elems * 4U));
        launch_flash_rows<DsaPolicy, 32U>(a, tokens, 0);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(dst.data(), dout, o_elems * 4U, hipMemcpyDeviceToHost));
    };
    run_m("auto", out_auto);
    run_m("s1v2", out_s1v2);
    const DiffStats da = compare_f32(ref_t32, out_auto);
    const DiffStats ds2 = compare_f32(ref_t32, out_s1v2);
    const bool ok = !da.has_nan && da.mismatches == 0U && !ds2.has_nan && ds2.mismatches == 0U;
    std::printf("  %-26s auto_diff=%zu  s1v2_diff=%zu  [%s]\n", "DSA sparse list_stride>0", da.mismatches,
                ds2.mismatches, ok ? "PASS" : "FAIL");
    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dc)); HIP_CHECK(hipFree(ds));
    HIP_CHECK(hipFree(dout)); HIP_CHECK(hipFree(dl)); HIP_CHECK(hipFree(dn));
    return ok ? 0 : 1;
}

template <class Fn> static float bench_ms(Fn&& fn, int warm = 4, int iters = 15) {
    for (int i = 0; i < warm; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    return ms / static_cast<float>(iters);
}

template <class P>
static void run_bench_shape(const char* tag, unsigned tokens, unsigned p0, unsigned cache_rows) {
    constexpr unsigned H = P::kHeads, Grps = P::kGroups, Htot = H * Grps, D = P::kDim, R = absorbed::rope_dim<P>();
    constexpr unsigned Dk = D + R;
    const std::size_t q_elems = static_cast<std::size_t>(tokens) * Htot * Dk;
    const std::size_t c_elems = static_cast<std::size_t>(cache_rows) * Dk;
    const std::size_t o_elems = static_cast<std::size_t>(tokens) * Htot * D;
    std::vector<std::uint16_t> hq(q_elems), hc(c_elems);
    for (std::size_t i = 0U; i < q_elems; ++i) hq[i] = f32_to_bf16(0.25F * std::sin(0.013F * static_cast<float>(i % 4093U)));
    for (std::size_t i = 0U; i < c_elems; ++i) hc[i] = f32_to_bf16(0.25F * std::cos(0.017F * static_cast<float>(i % 4099U)));
    std::vector<float> hsinks(Htot, 0.35F);
    std::vector<std::uint32_t> hlists(p0 + tokens), hlistn(tokens);
    for (unsigned i = 0U; i < p0 + tokens; ++i) hlists[i] = i;
    for (unsigned t = 0U; t < tokens; ++t) hlistn[t] = p0 + t + 1U;

    std::uint16_t *dq = nullptr, *dc = nullptr;
    float *ds = nullptr, *dout = nullptr;
    std::uint32_t *dl = nullptr, *dn = nullptr;
    HIP_CHECK(hipMalloc(&dq, q_elems * 2U)); HIP_CHECK(hipMalloc(&dc, c_elems * 2U));
    HIP_CHECK(hipMalloc(&ds, Htot * 4U)); HIP_CHECK(hipMalloc(&dout, o_elems * 4U));
    HIP_CHECK(hipMalloc(&dl, (p0 + tokens) * 4U)); HIP_CHECK(hipMalloc(&dn, tokens * 4U));
    HIP_CHECK(hipMemcpy(dq, hq.data(), q_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dc, hc.data(), c_elems * 2U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ds, hsinks.data(), Htot * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dl, hlists.data(), (p0 + tokens) * 4U, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dn, hlistn.data(), tokens * 4U, hipMemcpyHostToDevice));

    typename P::Args a{};
    a.cache = dc; a.lists = dl; a.list_n = dn; a.list_stride = 0U;
    a.t0 = p0; a.window = 512U; a.ring_mask = cache_rows - 1U;
    a.qt = dq; a.sinks = ds; a.out = dout;

    auto time_mode = [&](const char* env_val, int warm, int iters) {
        set_arm_env("STRIX_ATTN_FLASH_MULTI_QUERY", env_val);
        return bench_ms([&] { launch_flash_rows<P, 32U>(a, tokens * Grps, 0); }, warm, iters);
    };
    const float ms_t32 = time_mode("0", 3, 10);
    // Alternating A/B rounds (T=16 vs S1-v2 M=64) to remove thermal/clock drift.
    constexpr int kRounds = 5;
    std::vector<float> t16_r(kRounds), s1v2_r(kRounds);
    for (int r = 0; r < kRounds; ++r) {
        if ((r & 1) == 0) {
            t16_r[r] = time_mode("t16", 2, 10);
            s1v2_r[r] = time_mode("mq64", 2, 10);
        } else {
            s1v2_r[r] = time_mode("mq64", 2, 10);
            t16_r[r] = time_mode("t16", 2, 10);
        }
    }
    std::sort(t16_r.begin(), t16_r.end());
    std::sort(s1v2_r.begin(), s1v2_r.end());
    const float ms_t16 = t16_r[kRounds / 2];
    const float ms_s1v2 = s1v2_r[kRounds / 2];
    const float ms_auto = time_mode("auto", 2, 10);
    std::printf("  %-24s T32=%6.3f ms  T16=%6.3f ms  S1v2=%6.3f ms (%+5.1f%% vs T16, %+5.1f%% vs T32)  auto=%6.3f ms\n",
                tag, ms_t32, ms_t16, ms_s1v2, 100.0F * (ms_s1v2 - ms_t16) / ms_t16,
                100.0F * (ms_s1v2 - ms_t32) / ms_t32, ms_auto);

    HIP_CHECK(hipFree(dq)); HIP_CHECK(hipFree(dc)); HIP_CHECK(hipFree(ds));
    HIP_CHECK(hipFree(dout)); HIP_CHECK(hipFree(dl)); HIP_CHECK(hipFree(dn));
}

int main(int argc, char** argv) {
    int fails = 0;
    std::printf("=== Absorbed FlashMLA Prefill Parity & Guard Tests ===\n");
    fails += test_case<SwaPolicy>("SWA decode R=1 (guard)", 1U, 100U, 512U, 1024U, true, true);
    fails += test_case<SwaPolicy>("SWA verify R=8 (guard)", 8U, 508U, 512U, 1024U, true, true);
    fails += test_case<SwaPolicy>("SWA ramp R=16 p0=0", 16U, 0U, 512U, 1024U, true, true);
    fails += test_case<SwaPolicy>("SWA cross-win R=64 p0=490", 64U, 490U, 512U, 1024U, true, false);
    fails += test_case<SwaPolicy>("SWA odd+NaN R=37 p0=1003", 37U, 1003U, 512U, 1024U, true, true);
    fails += test_case<SwaPolicy>("SWA full R=2048 p0=0", 2048U, 0U, 512U, 4096U, false, false);

    fails += test_case<DsaPolicy>("DSA decode R=1 (guard)", 1U, 63U, 0U, 64U, false, true);
    fails += test_case<DsaPolicy>("DSA verify R=8 (guard)", 8U, 60U, 0U, 68U, false, true);
    fails += test_case<DsaPolicy>("DSA ramp R=64 p0=0", 64U, 0U, 0U, 64U, false, true);
    fails += test_case<DsaPolicy>("DSA odd R=39 p0=513", 39U, 513U, 0U, 552U, false, false);
    fails += test_case<DsaPolicy>("DSA mixed-empty R=18", 18U, 0U, 0U, 18U, false, true, true);
    fails += test_case<DsaPolicy>("DSA full R=2048 p0=0", 2048U, 0U, 0U, 2048U, false, false);

    fails += test_case<NopeDsaPolicy>("NoPE DSA R=40 p0=17", 40U, 17U, 0U, 57U, false, true);
    fails += test_case<DsaHalfPolicy>("TP-half DSA H=16 R=40", 40U, 25U, 0U, 65U, false, true);
    fails += test_case<SwaHalfPolicy>("TP-half SWA H=16 R=37", 37U, 500U, 512U, 1024U, true, true);
    fails += test_out_op();
    fails += test_sparse_list_guard();

    if (fails != 0) {
        std::fprintf(stderr, "FAILED %d test(s)\n", fails);
        return 1;
    }
    std::printf("ALL PARITY & GUARD TESTS PASSED.\n");

    const bool do_bench = (argc > 1 && std::strcmp(argv[1], "bench") == 0);
    if (do_bench) {
        std::printf("\n=== gfx1151 Alternating A/B Micro-Bench (ms/layer, 5-round ABABA median) ===\n");
        run_bench_shape<SwaPolicy>("SWA R=16 p0=512", 16U, 512U, 1024U);
        run_bench_shape<SwaPolicy>("SWA R=32 p0=512", 32U, 512U, 1024U);
        run_bench_shape<SwaPolicy>("SWA R=64 p0=512", 64U, 512U, 1024U);
        run_bench_shape<SwaPolicy>("SWA R=2048 p0=0", 2048U, 0U, 4096U);
        run_bench_shape<DsaPolicy>("DSA R=16 p0=512", 16U, 512U, 528U);
        run_bench_shape<DsaPolicy>("DSA R=32 p0=512", 32U, 512U, 544U);
        run_bench_shape<DsaPolicy>("DSA R=64 p0=512", 64U, 512U, 576U);
        run_bench_shape<DsaPolicy>("DSA R=2048 p0=0", 2048U, 0U, 2048U);
        run_bench_shape<DsaPolicy>("DSA 32K R=512 p0=32768", 512U, 32768U, 33280U);
    }
    return 0;
}
