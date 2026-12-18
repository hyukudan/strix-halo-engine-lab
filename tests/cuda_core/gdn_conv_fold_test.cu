// gdn_row_span of one linear row with the conv folded into the delta window (STRIX_CUDA_GDN_CONV_FOLD) vs the two launches
// (conv_pre + delta_window): bitwise out, qkv_c (read by the commit replay) and the written state side, on the Qwen GDN
// shape (16 key / 48 value heads, 128 dims, 4 taps), both parities, eager and over graph replays; a negative control.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "strix/cuda_core/gdn.hpp"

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
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

std::vector<float> random(std::size_t n, std::mt19937& rng, float mean, float sd) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

const cc::GdnDims kD{};  // 16 / 128 / 48 / 128 / 4

struct Host {
    std::vector<float> conv_w, conv, raw, a_raw, b_raw, ssm_a, dt, gain, z, delta;
    explicit Host(std::mt19937& rng) {
        const std::size_t C = kD.conv_channels(), V = kD.value_heads;
        conv_w = random(C * 4, rng, 0.0f, 0.5f);
        conv = random(C * 3, rng, 0.0f, 1.0f);
        raw = random(C, rng, 0.0f, 1.0f);
        a_raw = random(V, rng, 0.0f, 1.0f);
        b_raw = random(V, rng, 0.0f, 1.0f);
        ssm_a = random(V, rng, -1.0f, 0.3f);
        dt = random(V, rng, 0.0f, 0.5f);
        gain = random(kD.value_dim, rng, 1.0f, 0.2f);
        z = random(kD.v_width(), rng, 0.0f, 1.0f);
        delta = random(2 * V * kD.key_dim * kD.value_dim, rng, 0.0f, 0.05f);
    }
};

struct Arm {
    Dev<float> conv_w, conv, raw, qkv_c, a_raw, b_raw, ssm_a, dt, gain, z, out, delta;
    Dev<std::uint32_t> parity;
    explicit Arm(const Host& h, std::uint32_t par)
        : conv_w(h.conv_w.size()), conv(h.conv.size()), raw(h.raw.size()), qkv_c(h.raw.size()), a_raw(h.a_raw.size()),
          b_raw(h.b_raw.size()), ssm_a(h.ssm_a.size()), dt(h.dt.size()), gain(h.gain.size()), z(h.z.size()),
          out(kD.v_width()), delta(h.delta.size()), parity(1) {
        conv_w.up(h.conv_w);
        conv.up(h.conv);
        raw.up(h.raw);
        a_raw.up(h.a_raw);
        b_raw.up(h.b_raw);
        ssm_a.up(h.ssm_a);
        dt.up(h.dt);
        gain.up(h.gain);
        z.up(h.z);
        delta.up(h.delta);
        parity.up({par});
        CK(cudaMemset(qkv_c.p, 0, qkv_c.n * sizeof(float)));
        CK(cudaMemset(out.p, 0, out.n * sizeof(float)));
        CK(cudaDeviceSynchronize());
    }
    cudaError_t run(float eps, cudaStream_t s) {
        const cc::GdnLayer layer{conv_w.p, ssm_a.p, dt.p, gain.p};
        const cc::GdnState state{conv.p, delta.p};
        const cc::GdnRowSpan win{raw.p, qkv_c.p, a_raw.p, b_raw.p};
        return cc::gdn_row_span(kD, layer, state, win, z.p, out.p, 1, eps, parity.p, s);
    }
};

void run_case(std::uint32_t par, bool graph, std::mt19937& rng) {
    const Host h(rng);
    Arm ref(h, par), fus(h, par);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cc::gdn_conv_fold_set(0);
    CK(ref.run(1e-6f, s));
    CK(cudaStreamSynchronize(s));
    cc::gdn_conv_fold_set(1);
    if (graph) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        CK(fus.run(1e-6f, s));
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int rep = 0; rep < 3; ++rep) CK(cudaGraphLaunch(ge, s));  // the window reads only the committed side
        CK(cudaStreamSynchronize(s));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    } else {
        CK(fus.run(1e-6f, s));
        CK(cudaStreamSynchronize(s));
    }
    cc::gdn_conv_fold_set(-1);
    char what[128];
    std::snprintf(what, sizeof what, "parity %u %s: out, qkv_c and both state sides bitwise", par, graph ? "graph" : "eager");
    check(same_bytes(ref.out.down(), fus.out.down()) && same_bytes(ref.qkv_c.down(), fus.qkv_c.down()) &&
              same_bytes(ref.delta.down(), fus.delta.down()),
          what);
    CK(cudaStreamDestroy(s));
}

void negative_control(std::mt19937& rng) {
    const Host h(rng);
    Arm ref(h, 0), fus(h, 0);
    cc::gdn_conv_fold_set(0);
    CK(ref.run(1e-6f, nullptr));
    cc::gdn_conv_fold_set(1);
    CK(fus.run(1e-1f, nullptr));
    cc::gdn_conv_fold_set(-1);
    CK(cudaDeviceSynchronize());
    check(!same_bytes(ref.out.down(), fus.out.down()), "negative control (eps 1e-1 vs 1e-6) is detected");
    check(cc::gdn_conv_fold_enabled(), "lever default on");
}

}  // namespace

int main() {
    CK(cudaSetDevice(0));
    std::mt19937 rng(77);
    for (const bool graph : {false, true})
        for (const std::uint32_t par : {0u, 1u}) run_case(par, graph, rng);
    negative_control(rng);
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
