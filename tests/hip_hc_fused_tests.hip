// Shared HIP fused HC boundary (src/core/hc_core.hpp + src/core/hc_collapse_rms.hpp) 0-ULP parity tests
// and gfx1151 microbenchmark (--bench).
//
// Verifies 0-ULP bitwise identity (memcmp == 0) of:
//   - enqueue_expand_mix_partial vs enqueue_expand + mix_partial_kernel
//   - enqueue_hc_expand_mix_collapse_rms (two_kernel, single_kernel_r1, single_kernel_r4, auto_select)
//     vs unfused 5-kernel (enqueue_expand -> enqueue_mixes -> enqueue_collapse -> rmsnorm_kernel<DeclaredF32Traits>)
//   - ping-pong 16-site reuse (WGP L0 coherence under __threadfence_block)
//   - hc_collapse_rms.hpp enqueue_expand_mix_collapse_rms (NormTraits path)
//   - in-place identity (allowed, 0-ULP) and in-place sinkhorn (rejected with hipErrorInvalidValue)
//   - STRIX_HIP_FUSED_HC strict boolean parsing

#include "hc_spec_fixture.hpp"
#include "core/hc_collapse_rms.hpp"
#include "core/hc_core.hpp"
#include "ops/norm/norm_presets.hpp"
#include "strix/env_flags.hpp"
#include "strix/hc/hc_ref.hpp"
#include "strix/hip_check.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace hc = strix::hc;
namespace hcc = strix::core::hc;
namespace nm = strix::ops::norm;

struct Lcg {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(next() >> 8) * 0x1p-24F; }
    std::uint16_t f16() {
        const std::uint32_t r = next();
        return static_cast<std::uint16_t>(((r & 1U) << 15) | ((7U + (r >> 1) % 7U) << 10) | ((r >> 8) & 0x3ffU));
    }
};

template <class T> struct Dev {
    T* p = nullptr;
    std::size_t count = 0;
    explicit Dev(std::size_t n) : count(n) {
        strix::hip_check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T) + 16), "hipMalloc");
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) {
        if (!v.empty()) {
            strix::hip_check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
        }
    }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void upload(const std::vector<T>& v) const {
        if (!v.empty()) {
            strix::hip_check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
        }
    }
    std::vector<T> get(std::size_t n) const {
        std::vector<T> v(n);
        if (n > 0) {
            strix::hip_check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "download");
        }
        return v;
    }
};

int failures = 0;

bool same_bits(const char* label, const char* what, const void* a, const void* b, std::size_t n_floats) {
    if (std::memcmp(a, b, n_floats * sizeof(float)) == 0) return true;
    const auto* fa = static_cast<const float*>(a);
    const auto* fb = static_cast<const float*>(b);
    std::size_t diffs = 0;
    std::size_t first = 0;
    for (std::size_t i = 0; i < n_floats; ++i) {
        std::uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, fa + i, 4);
        std::memcpy(&ub, fb + i, 4);
        if (ua != ub) {
            if (diffs == 0) first = i;
            ++diffs;
        }
    }
    std::uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, fa + first, 4);
    std::memcpy(&ub, fb + first, 4);
    std::printf("[FAIL] %s (%s): %zu/%zu bit diffs; first [%zu] got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                label, what, diffs, n_floats, first, static_cast<double>(fa[first]), ua,
                static_cast<double>(fb[first]), ub);
    ++failures;
    return false;
}

template <hcc::RmsOutputForm F>
constexpr nm::OutputForm to_norm_form() {
    if constexpr (F == hcc::RmsOutputForm::plain) return nm::OutputForm::plain;
    else if constexpr (F == hcc::RmsOutputForm::bf16_once) return nm::OutputForm::bf16_once;
    else return nm::OutputForm::bf16_double;
}

template <hc::Spec ExpandS, hc::Spec NextS, hc::Store CollapseStore, hcc::RmsOutputForm RmsForm,
          hc::MixEpsilon Epsilon = hc::MixEpsilon::inside_sqrt>
void run_parity_case(const char* name, unsigned rows, unsigned hidden, unsigned next_iters,
                     float next_hc_eps, float next_mix_eps, float rms_eps, bool rank_sum,
                     bool check_inplace, std::uint64_t seed) {
    using MPrev = hcc::MixRow<ExpandS>;
    using MNext = hcc::MixRow<NextS>;
    using Fn = hcc::FnElem<NextS>;
    using NormTraits = nm::DeclaredF32Traits<to_norm_form<RmsForm>()>;

    const unsigned flat = ExpandS.streams * hidden;
    const unsigned next_mr = NextS.mix_rows();
    const std::size_t part_floats = hcc::mix_partial_floats<NextS>(rows, hidden);

    Lcg g{seed};
    std::vector<float> sub(std::size_t{rows} * hidden);
    std::vector<float> low(rank_sum ? sub.size() : 0U);
    std::vector<float> high(rank_sum ? sub.size() : 0U);
    std::vector<float> residual(std::size_t{rows} * flat);
    std::vector<MPrev> prev_mixes(rows);
    std::vector<Fn> next_fn(std::size_t{next_mr} * flat);
    std::vector<float> next_base(next_mr), next_scale(NextS.scale_count()), gain(hidden);

    for (float& x : sub) x = hc::store_value(g.uniform(-1.5F, 1.5F), ExpandS.store);
    for (float& x : low) x = g.uniform(-0.5F, 0.5F);
    for (float& x : high) x = g.uniform(-0.25F, 0.25F);
    for (float& x : residual) x = hc::store_value(g.uniform(-2.0F, 2.0F), ExpandS.store);
    for (auto& pm : prev_mixes) {
        for (float& x : pm.pre) x = g.uniform(0.1F, 0.9F);
        for (float& x : pm.post) x = g.uniform(0.1F, 1.9F);
        if constexpr (ExpandS.comb_rows() != 0U) {
            for (float& x : pm.comb) x = g.uniform(0.05F, 0.45F);
        }
    }
    for (std::size_t i = 0; i < next_fn.size(); ++i) {
        if constexpr (NextS.fn == hc::FnType::f16) next_fn[i] = g.f16();
        else next_fn[i] = g.uniform(-0.05F, 0.05F);
    }
    for (float& x : next_base) x = g.uniform(-0.8F, 0.8F);
    for (float& x : next_scale) x = g.uniform(0.5F, 1.5F);
    for (float& x : gain) x = g.uniform(0.75F, 1.25F);

    Dev<float> d_sub(sub), d_res(residual), d_base(next_base), d_scale(next_scale), d_gain(gain);
    Dev<float> d_low(rank_sum ? low : std::vector<float>{0.0F});
    Dev<float> d_high(rank_sum ? high : std::vector<float>{0.0F});
    Dev<MPrev> d_pmix(prev_mixes);
    Dev<Fn> d_fn(next_fn);
    const hcc::SubSum sub_view{d_sub.p, rank_sum ? d_low.p : nullptr, rank_sum ? d_high.p : nullptr};

    // Unfused reference: enqueue_expand -> enqueue_mixes -> enqueue_collapse -> ops::norm::rmsnorm_kernel<NormTraits, 256>.
    Dev<float> d_ref_stream(residual.size()), d_ref_part(part_floats), d_ref_col(sub.size()), d_ref_out(sub.size());
    Dev<MNext> d_ref_mix(rows);
    hipStream_t s = nullptr;

    strix::hip_check(hcc::enqueue_expand<ExpandS>(sub_view, d_res.p, d_pmix.p, rows, hidden, d_ref_stream.p, s), "ref expand");
    strix::hip_check(hcc::enqueue_mixes<NextS, Epsilon>(d_ref_stream.p, d_fn.p, d_base.p, d_scale.p, rows, hidden,
                                                        next_iters, next_hc_eps, next_mix_eps, d_ref_mix.p, d_ref_part.p, s),
                     "ref mixes");
    constexpr hc::Spec kColSpec = [] {
        hc::Spec cs = NextS;
        cs.store = CollapseStore;
        return cs;
    }();
    strix::hip_check(hcc::enqueue_collapse<kColSpec>(d_ref_stream.p, d_ref_mix.p, rows, hidden, d_ref_col.p, s), "ref collapse");
    hipLaunchKernelGGL((nm::rmsnorm_kernel<NormTraits, 256U>), dim3(rows), dim3(256U), 0, s,
                       d_ref_col.p, d_gain.p, 0, hidden, rms_eps, d_ref_out.p);
    strix::hip_check(hipDeviceSynchronize(), "ref sync");

    const auto ref_stream = d_ref_stream.get(residual.size());
    const auto ref_part = d_ref_part.get(part_floats);
    const auto ref_mix = d_ref_mix.get(rows);
    const auto ref_col = d_ref_col.get(sub.size());
    const auto ref_out = d_ref_out.get(sub.size());

    // 1. Standalone enqueue_expand_mix_partial.
    Dev<float> d_got_stream(residual.size()), d_got_part(part_floats), d_got_col(sub.size()), d_got_out(sub.size());
    Dev<MNext> d_got_mix(rows);
    strix::hip_check(hcc::enqueue_expand_mix_partial<ExpandS, NextS>(sub_view, d_res.p, d_pmix.p, d_fn.p, rows, hidden,
                                                                     d_got_stream.p, d_got_part.p, s),
                     "expand_mix_partial");
    strix::hip_check(hipDeviceSynchronize(), "expand_mix_partial sync");
    bool ok = true;
    ok = same_bits(name, "emp.stream", d_got_stream.get(residual.size()).data(), ref_stream.data(), residual.size()) && ok;
    ok = same_bits(name, "emp.partial", d_got_part.get(part_floats).data(), ref_part.data(), part_floats) && ok;

    // 2. All modes of enqueue_hc_expand_mix_collapse_rms.
    const struct {
        hcc::FusedHcMode mode;
        const char* tag;
    } modes[] = {
        {hcc::FusedHcMode::unfused, "unfused"},
        {hcc::FusedHcMode::two_kernel, "two_kernel"},
        {hcc::FusedHcMode::single_kernel, "single_kernel"},
        {hcc::FusedHcMode::auto_select, "auto"},
    };
    for (const auto& entry : modes) {
        strix::hip_check(hipMemset(d_got_stream.p, 0, residual.size() * sizeof(float)), "zero stream");
        strix::hip_check(hipMemset(d_got_part.p, 0, part_floats * sizeof(float)), "zero part");
        strix::hip_check(hipMemset(d_got_mix.p, 0, rows * sizeof(MNext)), "zero mix");
        strix::hip_check(hipMemset(d_got_col.p, 0, sub.size() * sizeof(float)), "zero col");
        strix::hip_check(hipMemset(d_got_out.p, 0, sub.size() * sizeof(float)), "zero out");

        strix::hip_check(
            hcc::enqueue_hc_expand_mix_collapse_rms<ExpandS, NextS, CollapseStore, RmsForm, Epsilon>(
                sub_view, d_res.p, d_pmix.p, d_fn.p, d_base.p, d_scale.p, d_gain.p, rows, hidden, next_iters,
                next_hc_eps, next_mix_eps, rms_eps, d_got_stream.p, d_got_part.p, d_got_mix.p, d_got_out.p, s,
                d_got_col.p, entry.mode),
            entry.tag);
        strix::hip_check(hipDeviceSynchronize(), "mode sync");

        const std::string pfx = std::string(name) + "/" + entry.tag;
        ok = same_bits(pfx.c_str(), "stream", d_got_stream.get(residual.size()).data(), ref_stream.data(), residual.size()) && ok;
        ok = same_bits(pfx.c_str(), "mix", d_got_mix.get(rows).data(), ref_mix.data(), rows * (sizeof(MNext) / sizeof(float))) && ok;
        ok = same_bits(pfx.c_str(), "col", d_got_col.get(sub.size()).data(), ref_col.data(), sub.size()) && ok;
        ok = same_bits(pfx.c_str(), "out", d_got_out.get(sub.size()).data(), ref_out.data(), sub.size()) && ok;
    }

    // 3. In-place test: valid for Comb::identity, rejected with hipErrorInvalidValue for Comb::sinkhorn.
    if (check_inplace) {
        Dev<float> d_inp(residual);
        const hipError_t st_emp = hcc::enqueue_expand_mix_partial<ExpandS, NextS>(
            sub_view, d_inp.p, d_pmix.p, d_fn.p, rows, hidden, d_inp.p, d_got_part.p, s);
        const hipError_t st_full = hcc::enqueue_hc_expand_mix_collapse_rms<ExpandS, NextS, CollapseStore, RmsForm, Epsilon>(
            sub_view, d_inp.p, d_pmix.p, d_fn.p, d_base.p, d_scale.p, d_gain.p, rows, hidden, next_iters,
            next_hc_eps, next_mix_eps, rms_eps, d_inp.p, d_got_part.p, d_got_mix.p, d_got_out.p, s);
        if constexpr (ExpandS.comb == hc::Comb::sinkhorn) {
            if (st_emp != hipErrorInvalidValue || st_full != hipErrorInvalidValue) {
                std::printf("[FAIL] %s: sinkhorn in-place must return hipErrorInvalidValue\n", name);
                ++failures;
                ok = false;
            }
        } else {
            strix::hip_check(st_emp, "inplace emp");
            strix::hip_check(hipDeviceSynchronize(), "inplace emp sync");
            // Re-upload before full in-place check since st_emp already mutated d_inp.
            d_inp.upload(residual);
            strix::hip_check(
                hcc::enqueue_hc_expand_mix_collapse_rms<ExpandS, NextS, CollapseStore, RmsForm, Epsilon>(
                    sub_view, d_inp.p, d_pmix.p, d_fn.p, d_base.p, d_scale.p, d_gain.p, rows, hidden, next_iters,
                    next_hc_eps, next_mix_eps, rms_eps, d_inp.p, d_got_part.p, d_got_mix.p, d_got_out.p, s),
                "inplace full");
            strix::hip_check(hipDeviceSynchronize(), "inplace full sync");
            ok = same_bits(name, "inplace.stream", d_inp.get(residual.size()).data(), ref_stream.data(), residual.size()) && ok;
            ok = same_bits(name, "inplace.out", d_got_out.get(sub.size()).data(), ref_out.data(), sub.size()) && ok;
        }
    }

    if (ok) {
        std::printf("[PASS] %-34s R=%-4u H=%-4u (all 4 modes 0-ULP)\n", name, rows, hidden);
    }
}

// Verify WGP L0 cache coherence across 16 ping-pong HC sites (x0 <-> x1) and hc_collapse_rms.hpp NormTraits wrapper.
void run_pingpong_and_normtraits_test() {
    constexpr hc::Spec kSub = hc_fixture::identity_bf16_spec(hc::Site::sublayer);
    constexpr unsigned H = kSub.hidden;
    constexpr unsigned R = 16U;
    constexpr unsigned kSites = 16U;
    using M = hcc::MixRow<kSub>;
    using NormTraits = nm::DeclaredF32Traits<nm::OutputForm::bf16_double>;

    Lcg g{42};
    const unsigned flat = kSub.streams * H;
    std::vector<float> sub(std::size_t{R} * H), x_init(std::size_t{R} * flat), gain(H);
    std::vector<M> pmix(R);
    std::vector<float> fn_all(std::size_t{kSites} * kSub.mix_rows() * flat);
    std::vector<float> base(kSub.mix_rows()), scale(kSub.scale_count());
    for (float& v : sub) v = hc::store_value(g.uniform(-1.0F, 1.0F), kSub.store);
    for (float& v : x_init) v = hc::store_value(g.uniform(-1.5F, 1.5F), kSub.store);
    for (auto& m : pmix) {
        for (float& v : m.pre) v = g.uniform(0.1F, 0.9F);
        for (float& v : m.post) v = g.uniform(0.1F, 1.9F);
    }
    for (float& v : fn_all) v = g.uniform(-0.04F, 0.04F);
    for (float& v : base) v = g.uniform(-0.5F, 0.5F);
    for (float& v : scale) v = g.uniform(0.6F, 1.4F);
    for (float& v : gain) v = g.uniform(0.8F, 1.2F);

    Dev<float> d_sub(sub), d_fn(fn_all), d_base(base), d_scale(scale), d_gain(gain);
    Dev<float> d_part(hcc::mix_partial_floats<kSub>(R, H));
    Dev<M> d_pmix(pmix), d_mix(R);
    const hcc::SubSum sub_view{d_sub.p, nullptr, nullptr};
    hipStream_t s = nullptr;

    auto run_chain = [&](hcc::FusedHcMode mode, std::vector<float>& out_stream, std::vector<float>& out_rms) {
        Dev<float> d_x0(x_init), d_x1(x_init.size()), d_out(sub.size());
        strix::hip_check(hipMemcpy(d_mix.p, d_pmix.p, R * sizeof(M), hipMemcpyDeviceToDevice), "copy pmix");
        for (unsigned site = 0; site < kSites; ++site) {
            float* src = (site & 1U) ? d_x1.p : d_x0.p;
            float* dst = (site & 1U) ? d_x0.p : d_x1.p;
            const float* fn_s = d_fn.p + std::size_t{site} * kSub.mix_rows() * flat;
            strix::hip_check(
                hcc::enqueue_hc_expand_mix_collapse_rms<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
                    sub_view, src, d_mix.p, fn_s, d_base.p, d_scale.p, d_gain.p, R, H, 1U, kSub.pre_eps,
                    kSub.norm_eps, kSub.norm_eps, dst, d_part.p, d_mix.p, d_out.p, s, nullptr, mode),
                "pingpong");
        }
        strix::hip_check(hipDeviceSynchronize(), "pingpong sync");
        out_stream = ((kSites & 1U) ? d_x1 : d_x0).get(x_init.size());
        out_rms = d_out.get(sub.size());
    };

    std::vector<float> ref_stream, ref_out;
    run_chain(hcc::FusedHcMode::unfused, ref_stream, ref_out);
    for (const auto& m : {std::pair{hcc::FusedHcMode::two_kernel, "pingpong-16/two_kernel"},
                          std::pair{hcc::FusedHcMode::single_kernel, "pingpong-16/single_kernel"}}) {
        std::vector<float> got_stream, got_out;
        run_chain(m.first, got_stream, got_out);
        bool ok = same_bits(m.second, "stream", got_stream.data(), ref_stream.data(), ref_stream.size());
        ok = same_bits(m.second, "out", got_out.data(), ref_out.data(), ref_out.size()) && ok;
        if (ok) std::printf("[PASS] %-34s R=%-4u H=%-4u (16-site ping-pong 0-ULP)\n", m.second, R, H);
    }

    // Check hc_collapse_rms.hpp NormTraits wrapper vs unfused at both R=16 (2-kernel) and R=512 (1-kernel).
    for (unsigned Rt : {16U, 512U}) {
        std::vector<float> s_t(std::size_t{Rt} * H), x0_t(std::size_t{Rt} * flat);
        std::vector<M> pm_t(Rt);
        for (float& v : s_t) v = hc::store_value(g.uniform(-1.0F, 1.0F), kSub.store);
        for (float& v : x0_t) v = hc::store_value(g.uniform(-1.5F, 1.5F), kSub.store);
        for (auto& m : pm_t) {
            for (float& v : m.pre) v = g.uniform(0.1F, 0.9F);
            for (float& v : m.post) v = g.uniform(0.1F, 1.9F);
        }
        Dev<float> dt_sub(s_t), dt_x0(x0_t), dt_x1(x0_t.size()), dt_out(s_t.size());
        Dev<float> dt_ref_x1(x0_t.size()), dt_ref_out(s_t.size());
        Dev<float> dt_part(hcc::mix_partial_floats<kSub>(Rt, H));
        Dev<M> dt_pmix(pm_t), dt_mix(Rt), dt_ref_mix(Rt);
        const hcc::SubSum sv_t{dt_sub.p, nullptr, nullptr};
        strix::hip_check(hcc::enqueue_expand<kSub>(sv_t, dt_x0.p, dt_pmix.p, Rt, H, dt_ref_x1.p, s), "nt ref expand");
        strix::hip_check(hcc::enqueue_mix_collapse_rms<kSub, kSub.store, NormTraits, H>(
                             dt_ref_x1.p, d_fn.p, d_base.p, d_scale.p, Rt, 1U, kSub.pre_eps, kSub.norm_eps, d_gain.p,
                             kSub.norm_eps, dt_ref_mix.p, dt_part.p, dt_ref_out.p, s),
                         "nt ref mcr");
        strix::hip_check(hcc::enqueue_expand_mix_collapse_rms<kSub, kSub, kSub.store, NormTraits, H>(
                             sv_t, dt_x0.p, dt_pmix.p, d_fn.p, d_base.p, d_scale.p, Rt, 1U, kSub.pre_eps, kSub.norm_eps,
                             d_gain.p, kSub.norm_eps, dt_x1.p, dt_part.p, dt_mix.p, dt_out.p, s),
                         "nt fused");
        strix::hip_check(hipDeviceSynchronize(), "nt sync");
        bool ok = same_bits("hc_collapse_rms.hpp", "stream", dt_x1.get(x0_t.size()).data(),
                            dt_ref_x1.get(x0_t.size()).data(), x0_t.size());
        ok = same_bits("hc_collapse_rms.hpp", "mix", dt_mix.get(Rt).data(), dt_ref_mix.get(Rt).data(),
                       Rt * (sizeof(M) / sizeof(float))) && ok;
        ok = same_bits("hc_collapse_rms.hpp", "out", dt_out.get(s_t.size()).data(), dt_ref_out.get(s_t.size()).data(),
                       s_t.size()) && ok;
        // Also verify aliased prev_mixes == next_mixes (single-buffer reuse across sublayer boundaries).
        strix::hip_check(hipMemcpy(dt_mix.p, dt_pmix.p, Rt * sizeof(M), hipMemcpyDeviceToDevice), "nt alias pmix");
        strix::hip_check(hipMemset(dt_x1.p, 0, x0_t.size() * sizeof(float)), "nt alias zero stream");
        strix::hip_check(hipMemset(dt_out.p, 0, s_t.size() * sizeof(float)), "nt alias zero out");
        strix::hip_check(hcc::enqueue_expand_mix_collapse_rms<kSub, kSub, kSub.store, NormTraits, H>(
                             sv_t, dt_x0.p, dt_mix.p, d_fn.p, d_base.p, d_scale.p, Rt, 1U, kSub.pre_eps, kSub.norm_eps,
                             d_gain.p, kSub.norm_eps, dt_x1.p, dt_part.p, dt_mix.p, dt_out.p, s),
                         "nt fused alias");
        strix::hip_check(hipDeviceSynchronize(), "nt alias sync");
        ok = same_bits("hc_collapse_rms.hpp/alias", "stream", dt_x1.get(x0_t.size()).data(),
                       dt_ref_x1.get(x0_t.size()).data(), x0_t.size()) && ok;
        ok = same_bits("hc_collapse_rms.hpp/alias", "mix", dt_mix.get(Rt).data(), dt_ref_mix.get(Rt).data(),
                       Rt * (sizeof(M) / sizeof(float))) && ok;
        ok = same_bits("hc_collapse_rms.hpp/alias", "out", dt_out.get(s_t.size()).data(),
                       dt_ref_out.get(s_t.size()).data(), s_t.size()) && ok;
        if (ok) std::printf("[PASS] %-34s R=%-4u H=%-4u (NormTraits + alias 0-ULP)\n", "hc_collapse_rms.hpp", Rt, H);
    }
}

void run_flag_parse_test() {
    bool ok = true;
    ok = ok && (strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", nullptr, true) == true);
    ok = ok && (strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", "", true) == true);
    ok = ok && (strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", "1", false) == true);
    ok = ok && (strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", "true", false) == true);
    ok = ok && (strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", "0", true) == false);
    ok = ok && (strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", "off", true) == false);
    bool rejected = false;
    try {
        (void)strix::envcfg::parse_strict_flag("STRIX_HIP_FUSED_HC", "maybe", true);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    ok = ok && rejected;
    if (!ok) {
        std::printf("[FAIL] STRIX_HIP_FUSED_HC strict_flag validation\n");
        ++failures;
    } else {
        std::printf("[PASS] %-34s enabled=%d\n", "STRIX_HIP_FUSED_HC strict_flag", hcc::hip_fused_hc_enabled() ? 1 : 0);
    }
}

template <class Fn>
double bench_us(Fn&& fn, hipStream_t s, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    strix::hip_check(hipStreamSynchronize(s), "bench warm sync");
    hipEvent_t t0 = nullptr, t1 = nullptr;
    strix::hip_check(hipEventCreate(&t0), "ev0");
    strix::hip_check(hipEventCreate(&t1), "ev1");
    std::vector<double> samples;
    samples.reserve(5);
    for (int trial = 0; trial < 5; ++trial) {
        strix::hip_check(hipEventRecord(t0, s), "rec0");
        for (int i = 0; i < iters; ++i) fn();
        strix::hip_check(hipEventRecord(t1, s), "rec1");
        strix::hip_check(hipEventSynchronize(t1), "ev sync");
        float ms = 0.0F;
        strix::hip_check(hipEventElapsedTime(&ms, t0, t1), "elapsed");
        samples.push_back(static_cast<double>(ms) * 1000.0 / static_cast<double>(iters));
    }
    strix::hip_check(hipEventDestroy(t0), "des0");
    strix::hip_check(hipEventDestroy(t1), "des1");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run_microbench() {
    hipDeviceProp_t prop{};
    strix::hip_check(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    std::printf("\n=== Strix S4 HIP HC Boundary Microbenchmark (%s, %s, %d CUs) ===\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount);

    constexpr hc::Spec kSub = hc_fixture::identity_bf16_spec(hc::Site::sublayer);
    constexpr unsigned H = kSub.hidden;
    constexpr unsigned flat = kSub.streams * H;
    constexpr unsigned kMaxR = 2048U;
    constexpr int kSites = 16;
    using M = hcc::MixRow<kSub>;
    using NormTraits = nm::DeclaredF32Traits<nm::OutputForm::bf16_double>;

    Dev<float> d_sub(std::size_t{kMaxR} * H), d_x0(std::size_t{kMaxR} * flat), d_x1(std::size_t{kMaxR} * flat);
    Dev<float> d_fn(std::size_t{kSites} * kSub.mix_rows() * flat);
    Dev<float> d_base(kSub.mix_rows()), d_scale(kSub.scale_count()), d_gain(H);
    Dev<float> d_part(hcc::mix_partial_floats<kSub>(kMaxR, H)), d_out(std::size_t{kMaxR} * H);
    Dev<M> d_pmix(kMaxR), d_mix(kMaxR);
    strix::hip_check(hipMemset(d_sub.p, 0x3C, std::size_t{kMaxR} * H * sizeof(float)), "memset sub");
    strix::hip_check(hipMemset(d_x0.p, 0x3C, std::size_t{kMaxR} * flat * sizeof(float)), "memset x0");
    strix::hip_check(hipMemset(d_x1.p, 0x3C, std::size_t{kMaxR} * flat * sizeof(float)), "memset x1");
    strix::hip_check(hipMemset(d_fn.p, 0x3C, std::size_t{kSites} * kSub.mix_rows() * flat * sizeof(float)), "memset fn");
    strix::hip_check(hipMemset(d_pmix.p, 0x3E, std::size_t{kMaxR} * sizeof(M)), "memset pmix");
    strix::hip_check(hipMemset(d_base.p, 0x00, kSub.mix_rows() * sizeof(float)), "memset base");
    strix::hip_check(hipMemset(d_scale.p, 0x3F, kSub.scale_count() * sizeof(float)), "memset scale");
    strix::hip_check(hipMemset(d_gain.p, 0x3F, H * sizeof(float)), "memset gain");

    hipStream_t gs = nullptr;
    strix::hip_check(hipStreamCreate(&gs), "stream");
    const hcc::SubSum sub_view{d_sub.p, nullptr, nullptr};

    std::printf("\n-- Identity BF16 sublayer (H=%u, 16-site HIP Graph; 84-site delta shown vs unfused-5k & semi-3k) --\n", H);
    std::printf("%6s | %9s | %9s | %9s | %9s | %9s | %7s | %7s | %9s\n",
                "R", "unfuse5k", "semi3k", "fuse2k", "fuse1k", "auto", "vs5k", "vs3k", "84s_save");

    for (unsigned R : {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U, 2048U}) {
        const int iters = (R <= 16U) ? 40 : ((R <= 128U) ? 16 : ((R <= 512U) ? 6 : 3));
        const int warmup = (R <= 128U) ? 6 : 2;
        auto time_graph = [&](int kind) {
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            strix::hip_check(hipStreamBeginCapture(gs, hipStreamCaptureModeGlobal), "begin cap");
            for (int site = 0; site < kSites; ++site) {
                float* src = (site & 1) ? d_x1.p : d_x0.p;
                float* dst = (site & 1) ? d_x0.p : d_x1.p;
                const float* fn_s = d_fn.p + static_cast<std::size_t>(site) * kSub.mix_rows() * flat;
                if (kind == 0) {
                    strix::hip_check(hcc::enqueue_hc_expand_mix_collapse_rms<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
                        sub_view, src, d_pmix.p, fn_s, d_base.p, d_scale.p, d_gain.p, R, H, 1U, kSub.pre_eps,
                        kSub.norm_eps, kSub.norm_eps, dst, d_part.p, d_mix.p, d_out.p, gs, nullptr, hcc::FusedHcMode::unfused), "k0");
                } else if (kind == 1) {
                    // Existing semi-fused 3-kernel baseline (expand + mix_partial + mix_collapse_rms).
                    strix::hip_check(hcc::enqueue_expand<kSub>(sub_view, src, d_pmix.p, R, H, dst, gs), "k1 exp");
                    strix::hip_check(hcc::enqueue_mix_collapse_rms<kSub, kSub.store, NormTraits, H>(
                        dst, fn_s, d_base.p, d_scale.p, R, 1U, kSub.pre_eps, kSub.norm_eps, d_gain.p,
                        kSub.norm_eps, d_mix.p, d_part.p, d_out.p, gs), "k1 mcr");
                } else {
                    const hcc::FusedHcMode mode = (kind == 2) ? hcc::FusedHcMode::two_kernel
                                                : (kind == 3) ? hcc::FusedHcMode::single_kernel
                                                              : hcc::FusedHcMode::auto_select;
                    strix::hip_check(hcc::enqueue_hc_expand_mix_collapse_rms<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
                        sub_view, src, d_pmix.p, fn_s, d_base.p, d_scale.p, d_gain.p, R, H, 1U, kSub.pre_eps,
                        kSub.norm_eps, kSub.norm_eps, dst, d_part.p, d_mix.p, d_out.p, gs, nullptr, mode), "kf");
                }
            }
            strix::hip_check(hipStreamEndCapture(gs, &g), "end cap");
            strix::hip_check(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), "inst");
            const double per_site_us = bench_us([&] { strix::hip_check(hipGraphLaunch(ex, gs), "launch"); }, gs, warmup, iters) / kSites;
            strix::hip_check(hipGraphExecDestroy(ex), "ex des");
            strix::hip_check(hipGraphDestroy(g), "g des");
            return per_site_us;
        };

        const double t5 = time_graph(0);
        const double t3 = time_graph(1);
        const double t2 = time_graph(2);
        const double t1 = time_graph(3);
        const double ta = time_graph(4);
        const double save_ms = (t5 - ta) * 84.0 / 1000.0;
        std::printf("%6u | %7.2fus | %7.2fus | %7.2fus | %7.2fus | %7.2fus | %6.2fx | %6.2fx | %+7.2fms\n",
                    R, t5, t3, t2, t1, ta, t5 / ta, t3 / ta, -save_ms);
    }

    // Also benchmark Sinkhorn F16 (H=1536, 20 iters).
    constexpr hc::Spec kSink{.streams = 4, .hidden = 0, .site = hc::Site::sublayer, .comb = hc::Comb::sinkhorn,
                             .sinkhorn_iters = 0, .fn = hc::FnType::f16, .store = hc::Store::f32, .post_magnitude = 2.0F};
    constexpr unsigned Hs = 1536U;
    constexpr unsigned flats = kSink.streams * Hs;
    using MS = hcc::MixRow<kSink>;
    Dev<std::uint16_t> d_fn16(std::size_t{kSites} * kSink.mix_rows() * flats);
    Dev<float> d_sb(kSink.mix_rows()), d_ss(kSink.scale_count()), d_sp(hcc::mix_partial_floats<kSink>(kMaxR, Hs));
    Dev<MS> d_spmix(kMaxR), d_smix(kMaxR);
    strix::hip_check(hipMemset(d_fn16.p, 0x34, std::size_t{kSites} * kSink.mix_rows() * flats * sizeof(std::uint16_t)), "fn16");
    strix::hip_check(hipMemset(d_spmix.p, 0x3E, std::size_t{kMaxR} * sizeof(MS)), "spmix");
    strix::hip_check(hipMemset(d_sb.p, 0x00, kSink.mix_rows() * sizeof(float)), "sb");
    strix::hip_check(hipMemset(d_ss.p, 0x3F, kSink.scale_count() * sizeof(float)), "ss");

    std::printf("\n-- Sinkhorn F16 sublayer (H=%u, 20 iters, 16-site HIP Graph) --\n", Hs);
    std::printf("%6s | %9s | %9s | %9s | %9s | %7s\n",
                "R", "unfuse5k", "fuse2k", "fuse1k", "auto", "vs5k");
    for (unsigned R : {1U, 4U, 8U, 128U, 512U, 2048U}) {
        const int iters = (R <= 16U) ? 40 : ((R <= 128U) ? 16 : 4);
        const int warmup = (R <= 128U) ? 6 : 2;
        auto time_sink = [&](hcc::FusedHcMode mode) {
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            strix::hip_check(hipStreamBeginCapture(gs, hipStreamCaptureModeGlobal), "s begin");
            for (int site = 0; site < kSites; ++site) {
                float* src = (site & 1) ? d_x1.p : d_x0.p;
                float* dst = (site & 1) ? d_x0.p : d_x1.p;
                const std::uint16_t* fn_s = d_fn16.p + static_cast<std::size_t>(site) * kSink.mix_rows() * flats;
                strix::hip_check(hcc::enqueue_hc_expand_mix_collapse_rms<kSink, kSink, kSink.store, hcc::RmsOutputForm::plain>(
                    sub_view, src, d_spmix.p, fn_s, d_sb.p, d_ss.p, d_gain.p, R, Hs, 20U, 1e-6F, 1e-20F, 1e-6F,
                    dst, d_sp.p, d_smix.p, d_out.p, gs, nullptr, mode), "sink");
            }
            strix::hip_check(hipStreamEndCapture(gs, &g), "s end");
            strix::hip_check(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0), "s inst");
            const double per_site_us = bench_us([&] { strix::hip_check(hipGraphLaunch(ex, gs), "s launch"); }, gs, warmup, iters) / kSites;
            strix::hip_check(hipGraphExecDestroy(ex), "s ex");
            strix::hip_check(hipGraphDestroy(g), "s g");
            return per_site_us;
        };
        const double t5 = time_sink(hcc::FusedHcMode::unfused);
        const double t2 = time_sink(hcc::FusedHcMode::two_kernel);
        const double t1 = time_sink(hcc::FusedHcMode::single_kernel);
        const double ta = time_sink(hcc::FusedHcMode::auto_select);
        std::printf("%6u | %7.2fus | %7.2fus | %7.2fus | %7.2fus | %6.2fx\n",
                    R, t5, t2, t1, ta, t5 / ta);
    }

    strix::hip_check(hipStreamDestroy(gs), "stream destroy");
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    try {
        constexpr hc::Spec kSub = hc_fixture::identity_bf16_spec(hc::Site::sublayer);
        constexpr hc::Spec kHead = hc_fixture::identity_bf16_spec(hc::Site::head);
        constexpr hc::Spec kSinkF16{.streams = 4, .hidden = 0, .site = hc::Site::sublayer, .comb = hc::Comb::sinkhorn,
                                    .sinkhorn_iters = 0, .fn = hc::FnType::f16, .store = hc::Store::f32, .post_magnitude = 2.0F};
        constexpr hc::Spec kSinkF32{.streams = 4, .hidden = 0, .site = hc::Site::sublayer, .comb = hc::Comb::sinkhorn,
                                    .sinkhorn_iters = 0, .fn = hc::FnType::f32, .store = hc::Store::bf16, .post_magnitude = 2.0F};

        run_flag_parse_test();

        // Identity BF16 sublayer -> sublayer across decode/verify (R=1..9) and prefill (R=128..2048).
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=1", 1, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, false, true, 101);
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=4 ranksum", 4, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, true, false, 102);
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=8", 8, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, false, true, 103);
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=9", 9, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, false, false, 104);
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=128", 128, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, false, true, 105);
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=512", 512, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, false, false, 106);
        run_parity_case<kSub, kSub, kSub.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->sub R=2048", 2048, 3072, 1, kSub.pre_eps, kSub.norm_eps, kSub.norm_eps, false, false, 107);

        // Identity BF16 sublayer -> head.
        run_parity_case<kSub, kHead, kHead.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->head R=1", 1, 3072, 1, kHead.pre_eps, kHead.norm_eps, kHead.norm_eps, false, true, 201);
        run_parity_case<kSub, kHead, kHead.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->head R=8", 8, 3072, 1, kHead.pre_eps, kHead.norm_eps, kHead.norm_eps, false, false, 202);
        run_parity_case<kSub, kHead, kHead.store, hcc::RmsOutputForm::bf16_double>(
            "id-bf16-sub->head R=128", 128, 3072, 1, kHead.pre_eps, kHead.norm_eps, kHead.norm_eps, false, false, 203);

        // Sinkhorn F16 sublayer -> sublayer (hidden=1536, plain RMS, 20 iters, in-place rejection).
        run_parity_case<kSinkF16, kSinkF16, kSinkF16.store, hcc::RmsOutputForm::plain>(
            "sinkhorn-f16 R=1", 1, 1536, 20, 1e-6F, 1e-20F, 1e-6F, false, true, 301);
        run_parity_case<kSinkF16, kSinkF16, kSinkF16.store, hcc::RmsOutputForm::plain>(
            "sinkhorn-f16 R=8 ranksum", 8, 1536, 20, 1e-6F, 1e-20F, 1e-6F, true, false, 302);
        run_parity_case<kSinkF16, kSinkF16, kSinkF16.store, hcc::RmsOutputForm::plain>(
            "sinkhorn-f16 R=128", 128, 1536, 20, 1e-6F, 1e-20F, 1e-6F, false, false, 303);

        // Sinkhorn F32 sublayer -> sublayer (hidden=4096, outside_sqrt, bf16_once RMS).
        run_parity_case<kSinkF32, kSinkF32, kSinkF32.store, hcc::RmsOutputForm::bf16_once, hc::MixEpsilon::outside_sqrt>(
            "sinkhorn-f32-outsqrt R=9", 9, 4096, 20, 1e-6F, 1e-3F, 1e-5F, false, true, 401);
        run_parity_case<kSinkF32, kSinkF32, kSinkF32.store, hcc::RmsOutputForm::bf16_once, hc::MixEpsilon::outside_sqrt>(
            "sinkhorn-f32-outsqrt R=128", 128, 4096, 20, 1e-6F, 1e-3F, 1e-5F, false, false, 402);

        // 16-site ping-pong coherence + hc_collapse_rms.hpp NormTraits wrapper.
        run_pingpong_and_normtraits_test();

        if (bench && failures == 0) {
            run_microbench();
        }
    } catch (const std::exception& e) {
        std::printf("hc-fused-tests: exception %s\n", e.what());
        return 2;
    }
    std::printf("hc-fused-tests: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
