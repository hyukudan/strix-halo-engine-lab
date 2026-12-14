// qk_norm_rope_kv_store: bitwise vs rmsnorm (q, k) + rope_apply (q, k) + kv_store on the Qwen attention decode shapes
// (24 / 4 heads, head_dim 256, rotary 64, q interleaved with its gate), rows 1..32, linear positions and token-tree row
// maps (pos / self / slot), the k-only form, eager and over graph replays; a negative control and the refusals.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/norms.hpp"
#include "strix/cuda_core/rope.hpp"

namespace cc = strix::cuda_core;

namespace {

int g_fail = 0;

#define CK(x)                                                                                        \
    do {                                                                                             \
        const cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

template <class T>
struct Dev {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t count) : n(count) { CK(cudaMalloc(&p, count * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    void zero() { CK(cudaMemset(p, 0, n * sizeof(T))); }
};

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

constexpr std::uint32_t kHeads = 24, kKvHeads = 4, kD = 256, kRot = 64, kMaxPos = 160;

struct Case {
    std::uint32_t rows;
    bool q_path;
    bool tree;  // RowMap pos / self / slot (token-tree style)
};

struct Arm {
    Dev<float> qg, q, k, v;
    Dev<__nv_bfloat16> kc, vc;
    Arm(std::uint32_t rows, std::uint32_t slots)
        : qg(std::size_t{rows} * kHeads * kD * 2), q(std::size_t{rows} * kHeads * kD), k(std::size_t{rows} * kKvHeads * kD),
          v(std::size_t{rows} * kKvHeads * kD), kc(std::size_t{slots} * kKvHeads * kMaxPos * kD),
          vc(std::size_t{slots} * kKvHeads * kMaxPos * kD) {}
};

void run_case(const Case& cs, std::mt19937& rng, bool graph) {
    const std::uint32_t rows = cs.rows, slots = cs.tree ? 2 : 1;
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> qg(std::size_t{rows} * kHeads * kD * 2), k(std::size_t{rows} * kKvHeads * kD), v(k.size());
    std::vector<float> qn(kD), kn(kD);
    for (auto& x : qg) x = nd(rng);
    for (auto& x : k) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    for (auto& x : qn) x = 1.0f + 0.25f * nd(rng);
    for (auto& x : kn) x = 1.0f + 0.25f * nd(rng);
    std::vector<float> cos_t, sin_t;
    cc::rope_table_host(kMaxPos, kRot, 1.0e7, cos_t, sin_t);
    Dev<float> d_qn(kD), d_kn(kD), d_cos(cos_t.size()), d_sin(sin_t.size());
    d_qn.up(qn);
    d_kn.up(kn);
    d_cos.up(cos_t);
    d_sin.up(sin_t);
    Dev<std::uint32_t> d_pos0(1), d_rpos(rows), d_self(rows), d_slot(rows);
    d_pos0.up({37});
    std::vector<std::uint32_t> rpos(rows), self(rows), slot(rows);
    for (std::uint32_t r = 0; r < rows; ++r) {
        rpos[r] = 40 + r / 2;        // tree rows share positions
        self[r] = 100 + r;           // own-key index past the chain
        slot[r] = r % slots;
    }
    d_rpos.up(rpos);
    d_self.up(self);
    d_slot.up(slot);
    cc::RowMap rm{};
    if (cs.tree) rm = cc::RowMap{d_rpos.p, d_slot.p, std::size_t{kKvHeads} * kMaxPos * kD, d_self.p};
    const cc::AttentionDims ad{kHeads, kKvHeads, kD, 0.0625f, kMaxPos};
    const cc::GroupedView qsrc{rows, kHeads, kD, kHeads * kD * 2, 2 * kD}, qdst{rows, kHeads, kD, kHeads * kD, kD};
    const cc::GroupedView kvv{rows, kKvHeads, kD, kKvHeads * kD, kD};
    const float eps = 1.0e-6f;

    Arm ref(rows, slots), fus(rows, slots);
    for (Arm* a : {&ref, &fus}) {
        a->qg.up(qg);
        a->k.up(k);
        a->v.up(v);
        a->q.zero();
        a->kc.zero();
        a->vc.zero();
    }
    CK(cudaDeviceSynchronize());  // legacy-stream uploads are not ordered with the non-blocking stream below
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const auto reference = [&] {
        if (cs.q_path) CK(cc::rmsnorm(ref.qg.p, qsrc, d_qn.p, ref.q.p, qdst, eps, s));
        CK(cc::rmsnorm(ref.k.p, kvv, d_kn.p, ref.k.p, kvv, eps, s));
        if (cs.q_path) CK(cc::rope_apply(ref.q.p, qdst, kRot, d_cos.p, d_sin.p, d_pos0.p, s, rm));
        CK(cc::rope_apply(ref.k.p, kvv, kRot, d_cos.p, d_sin.p, d_pos0.p, s, rm));
        CK(cc::kv_store(ad, ref.k.p, ref.v.p, ref.kc.p, ref.vc.p, d_pos0.p, rows, s, rm));
    };
    const auto fused = [&] {
        CK(cc::qk_norm_rope_kv_store(ad, cs.q_path ? fus.qg.p : nullptr, qsrc, d_qn.p, fus.q.p, qdst, fus.k.p, d_kn.p,
                                     fus.v.p, kRot, d_cos.p, d_sin.p, eps, fus.kc.p, fus.vc.p, d_pos0.p, rows, s, rm));
    };
    reference();
    if (graph) {
        // capture once, replay three times over fresh inputs (k is normalised in place)
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        fused();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int rep = 0; rep < 3; ++rep) {
            fus.k.up(k);
            CK(cudaDeviceSynchronize());
            CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
        }
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    } else {
        fused();
    }
    CK(cudaStreamSynchronize(s));
    char what[160];
    std::snprintf(what, sizeof what, "rows %2u %s %s %s: q k kc vc bitwise", rows, cs.q_path ? "q+k " : "k   ",
                  cs.tree ? "tree  " : "linear", graph ? "graph" : "eager");
    const bool ok = (!cs.q_path || same_bytes(ref.q.down(), fus.q.down())) && same_bytes(ref.k.down(), fus.k.down()) &&
                    same_bytes(ref.kc.down(), fus.kc.down()) && same_bytes(ref.vc.down(), fus.vc.down());
    check(ok, what);
    CK(cudaStreamDestroy(s));
}

void negative_and_refusals() {
    const std::uint32_t rows = 2;
    std::vector<float> cos_t, sin_t;
    cc::rope_table_host(kMaxPos, kRot, 1.0e7, cos_t, sin_t);
    Dev<float> d_cos(cos_t.size()), d_sin(sin_t.size()), gain(kD);
    d_cos.up(cos_t);
    d_sin.up(sin_t);
    gain.up(std::vector<float>(kD, 1.0f));
    Dev<std::uint32_t> d_pos0(1);
    d_pos0.up({5});
    std::vector<float> k(std::size_t{rows} * kKvHeads * kD, 0.5f), v(k.size(), 0.25f);
    k[3] = 2.0f;
    Arm ref(rows, 1), fus(rows, 1);
    for (Arm* a : {&ref, &fus}) {
        a->k.up(k);
        a->v.up(v);
        a->kc.zero();
        a->vc.zero();
    }
    const cc::AttentionDims ad{kHeads, kKvHeads, kD, 0.0625f, kMaxPos};
    const cc::GroupedView kvv{rows, kKvHeads, kD, kKvHeads * kD, kD};
    CK(cc::rmsnorm(ref.k.p, kvv, gain.p, ref.k.p, kvv, 1e-6f, nullptr));
    CK(cc::rope_apply(ref.k.p, kvv, kRot, d_cos.p, d_sin.p, d_pos0.p, nullptr));
    CK(cc::kv_store(ad, ref.k.p, ref.v.p, ref.kc.p, ref.vc.p, d_pos0.p, rows, nullptr));
    // negative control: a different eps must change the bits the comparison looks at
    CK(cc::qk_norm_rope_kv_store(ad, nullptr, {}, nullptr, nullptr, {}, fus.k.p, gain.p, fus.v.p, kRot, d_cos.p, d_sin.p,
                                 1e-2f, fus.kc.p, fus.vc.p, d_pos0.p, rows, nullptr));
    CK(cudaDeviceSynchronize());
    check(!same_bytes(ref.kc.down(), fus.kc.down()), "negative control (eps 1e-2 vs 1e-6) is detected");
    const cc::AttentionDims wide{kHeads, kKvHeads, 512, 0.0625f, kMaxPos};
    check(cc::qk_norm_rope_kv_store(wide, nullptr, {}, nullptr, nullptr, {}, fus.k.p, gain.p, fus.v.p, kRot, d_cos.p,
                                    d_sin.p, 1e-6f, fus.kc.p, fus.vc.p, d_pos0.p, rows, nullptr) == cudaErrorNotSupported,
          "head_dim 512 refused (NotSupported)");
    check(cc::qk_norm_rope_kv_store(ad, nullptr, {}, nullptr, nullptr, {}, fus.k.p, gain.p, fus.v.p, 63, d_cos.p, d_sin.p,
                                    1e-6f, fus.kc.p, fus.vc.p, d_pos0.p, rows, nullptr) == cudaErrorInvalidValue,
          "odd rotary_dim refused");
    cc::qk_rope_store_set(0);
    check(cc::qk_norm_rope_kv_store(ad, nullptr, {}, nullptr, nullptr, {}, fus.k.p, gain.p, fus.v.p, kRot, d_cos.p, d_sin.p,
                                    1e-6f, fus.kc.p, fus.vc.p, d_pos0.p, rows, nullptr) == cudaErrorNotSupported,
          "lever off refused (NotSupported)");
    cc::qk_rope_store_set(-1);
}

}  // namespace

int main() {
    CK(cudaSetDevice(0));
    std::mt19937 rng(1234);
    for (const bool graph : {false, true})
        for (const std::uint32_t rows : {1u, 2u, 3u, 8u, 17u, 32u})
            for (const bool q_path : {true, false})
                for (const bool tree : {false, true}) run_case({rows, q_path, tree}, rng, graph);
    negative_and_refusals();
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
