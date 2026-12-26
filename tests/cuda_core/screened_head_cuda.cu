// EXACT screened greedy LM head (src/cuda/core/head_screened.cuh), device test and bench. Mirrors the HIP device test.
// 1. The head transform G = row_transforms::bf16_softcap (nvcc tanhf) is monotone non-decreasing over every finite BF16
//    input (exhaustive, 65,536 patterns, for each tested cap): the screen's exactness relies on it.
// 2. The mapped pass 2 (dense_bf16_fp32_r1_mapped, trait of the incumbent R=1 row kernel) stores bit-identical logits to
//    the incumbent dense_bf16_fp32_r1_epilogue(softcap): mapped candidate ids and the all-rows form.
// 3. Screened Pick (value bits, index, non-finite count) equals the full head (incumbent kernel + head_argmax pick) for
//    random rows, exact ties, a peaked row, a non-finite activation (fallback), more candidates than the capacity
//    (fallback) and an overflow-guard activation (fallback).
// 4. The incumbent forms an engine binds: the BF16 row projection dispatch (enqueue_bf16_dense_rows, FP32 rows kernel for
//    a vocabulary that is not a multiple of 16), the separate softcap pass (core::enqueue_bf16_softcap_head) and the shared
//    pick over R rows. The screened head over R lanes (strided activations, per-lane fallback) gives the same Pick per
//    lane, and lane l equals the R=1 head of its row (R = 1, 2, 3, 4, 5, 8).
// 5. Bench at the Inkling 2 Mini head shape (200,058 x 2,304): full vs screened per head, then R = 1, 2, 4, 8, 16, 32 lanes against
//    the incumbent multi-row head. REFUSED unless 1-4 PASS.
// usage: cuda_core_screened_head_test [--bench | --pdl-witness]   (no flag: tests only)
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include "../../src/cuda/core/head_screened.cuh"
#include "pdl_harness.cuh"
#include "core/bf16_lm_head.hpp"
#include "core/resident_greedy.hpp"
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/dense/rows_bf16_epilogue.cuh"
#include "strix/weight/formats/scalar_float.hpp"

// POSIX test control, backed by the MSVC process environment on host builds.
#ifdef _WIN32
inline int setenv(const char* name, const char* value, int) { return _putenv_s(name, value); }  // callers overwrite
#endif

namespace {

namespace hs = strix::cuda::core::head_screened;
namespace hp = strix::cuda::core::head_argmax;
namespace rt = strix::core::row_transforms;
namespace cc = strix::cuda_core;
namespace ha = strix::head_argmax;
namespace plan = strix::core::screened_head_plan;

int failures = 0;

#define CK(x)                                                                                       \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                           \
        }                                                                                           \
    } while (0)

struct EmitPick {
    ha::Pick* out;
    __device__ void operator()(std::uint32_t row, const ha::Pick& p) const { out[row] = p; }
};
struct EmitPick2 {
    ha::Pick2* out;
    __device__ void operator()(std::uint32_t row, const ha::Pick2& p) const { out[row] = p; }
};

__global__ void monotone_kernel(float cap, unsigned* bad) {
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= 65536U) return;
    const float v = __uint_as_float(b << 16U);
    if (!isfinite(v) || b == 0x7f7fU) return;  // largest finite has no finite successor
    // Next BF16 value up: +0 / -0 -> smallest positive; negatives move toward zero.
    unsigned n = 0U;
    if (b == 0x0000U || b == 0x8000U) n = 0x0001U;
    else n = (b & 0x8000U) != 0U ? b - 1U : b + 1U;
    if (n == 0x8000U) n = 0x0000U;
    const float w = __uint_as_float(n << 16U);
    if (!(rt::bf16_softcap(v, cap) <= rt::bf16_softcap(w, cap))) atomicAdd(bad, 1U);
}

template <class T>
T* device_alloc(std::size_t count) {
    void* p = nullptr;
    CK(cudaMalloc(&p, count * sizeof(T)));
    return static_cast<T*>(p);
}

void monotone(float cap) {
    auto* bad = device_alloc<unsigned>(1);
    CK(cudaMemset(bad, 0, sizeof(unsigned)));
    monotone_kernel<<<256, 256>>>(cap, bad);
    unsigned host = 0U;
    CK(cudaMemcpy(&host, bad, sizeof host, cudaMemcpyDeviceToHost));
    std::printf("screened-head-cuda monotone cap=%g: %u violations\n", static_cast<double>(cap), host);
    if (host != 0U) ++failures;
    CK(cudaFree(bad));
}

std::uint16_t to_bf16(float v) { return static_cast<std::uint16_t>(strix::weight::scalar_float::bf16_encode(v)); }

std::uint32_t bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// The full head: incumbent R=1 kernel with the softcap store, then the shared pick (the two launches of head_argmax).
struct FullHead {
    unsigned rows;
    float* y;
    ha::Pick* partial;
    ha::Pick* out;
    cudaError_t enqueue(const std::uint16_t* w, const float* x, unsigned width, float cap, cudaStream_t s) const {
        const auto store = cap > 0.0F ? cc::Bf16Fp32Store::softcap : cc::Bf16Fp32Store::identity;
        if (const auto e = cc::dense_bf16_fp32_r1_epilogue(w, x, y, width, rows, store, cap, s);
            e != cudaSuccess)
            return e;
        hp::View v;
        v.logits = y;
        v.count = rows;
        v.rows = 1U;
        v.partial = partial;
        return hp::pick_rows(v, EmitPick{out}, s);
    }
};

FullHead make_full(unsigned rows) {
    FullHead f{rows, device_alloc<float>(rows), device_alloc<ha::Pick>(ha::kMaxChunks), device_alloc<ha::Pick>(1)};
    return f;
}
void free_full(FullHead& f) {
    CK(cudaFree(f.y));
    CK(cudaFree(f.partial));
    CK(cudaFree(f.out));
}

// The engine form over R activation rows (contiguous x [R][width]): the BF16 row projection dispatch an engine binds
// (MMA3 requested; a vocabulary that is not a multiple of 16 runs the FP32 rows kernel), the separate softcap pass, then
// the shared pick over R rows (out[r]).
struct EngineHead {
    unsigned rows, lanes;
    float* y;
    ha::Pick* partial;
    ha::Pick* out;
    ha::Pick2* partial2;
    ha::Pick2* out2;
    cudaError_t enqueue(const std::uint16_t* w, const float* x, unsigned width, float cap, cudaStream_t s) const {
        const strix::core::Bf16RowProjection projection{w, rows, y};
        const auto status = cap == 0.0F
            ? cc::enqueue_bf16_dense_rows(x, width, lanes, {&projection, 1U}, s, cc::DenseArith::mma3, nullptr)
            : lanes > cc::kMaxShortRows
            ? cc::dense_bf16_fp32_softcap_rows(w, x, y, width, rows, lanes, rows, cap, s)
            : strix::core::enqueue_bf16_softcap_head(lanes, projection, cap, s,
                [&](std::span<const strix::core::Bf16RowProjection> p) {
                    return cc::enqueue_bf16_dense_rows(x, width, lanes, p, s, cc::DenseArith::mma3, nullptr);
                });
        if (status != cudaSuccess) return status;
        hp::View v;
        v.logits = y;
        v.stride = rows;
        v.count = rows;
        v.rows = lanes;
        v.partial = partial;
        if (const auto e = hp::pick_rows(v, EmitPick{out}, s); e != cudaSuccess) return e;
        return hp::pick2_rows(v, partial2, EmitPick2{out2}, s);  // the runner-up trait over the same logits
    }
};

EngineHead make_engine(unsigned rows, unsigned lanes) {
    return {rows, lanes, device_alloc<float>(std::size_t{rows} * lanes),
            device_alloc<ha::Pick>(std::size_t{ha::kMaxChunks} * lanes), device_alloc<ha::Pick>(lanes),
            device_alloc<ha::Pick2>(ha::workspace2_bytes(lanes) / sizeof(ha::Pick2) + 1U), device_alloc<ha::Pick2>(lanes)};
}
void free_engine(EngineHead& f) {
    CK(cudaFree(f.y));
    CK(cudaFree(f.partial));
    CK(cudaFree(f.out));
    CK(cudaFree(f.partial2));
    CK(cudaFree(f.out2));
}

std::vector<ha::Pick2> read_picks2(const ha::Pick2* d, unsigned n) {
    std::vector<ha::Pick2> p(n);
    CK(cudaMemcpy(p.data(), d, n * sizeof(ha::Pick2), cudaMemcpyDeviceToHost));
    return p;
}

std::vector<ha::Pick> read_picks(const ha::Pick* d, unsigned n) {
    std::vector<ha::Pick> p(n);
    CK(cudaMemcpy(p.data(), d, n * sizeof(ha::Pick), cudaMemcpyDeviceToHost));
    return p;
}

ha::Pick read_pick(const ha::Pick* d) {
    ha::Pick p;
    CK(cudaMemcpy(&p, d, sizeof p, cudaMemcpyDeviceToHost));
    return p;
}
bool same(const ha::Pick& a, const ha::Pick& b) {
    return a.index == b.index && a.nonfinite == b.nonfinite && (a.index == ha::kNone || bits(a.value) == bits(b.value));
}
bool same2(const ha::Pick2& a, const ha::Pick2& b) {
    return same(a.first, b.first) && a.index2 == b.index2 && (a.index2 == ha::kNone || bits(a.value2) == bits(b.value2));
}

struct Case {
    const char* name;
    unsigned rows;
    int kind;  // 0 random, 1 tie of the best row, 2 peaked, 3 non-finite x, 4 identical rows (over capacity), 5 overflow x
};

std::vector<std::uint16_t> make_weights(const Case& c, unsigned width, std::vector<float>& x, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> w(std::size_t{c.rows} * width);
    if (c.kind == 4) {
        std::vector<std::uint16_t> row(width);
        for (auto& v : row) v = to_bf16(0.02F * normal(rng));
        for (unsigned r = 0; r < c.rows; ++r) std::copy_n(row.data(), width, w.data() + std::size_t{r} * width);
    } else {
        for (auto& v : w) v = to_bf16(0.02F * normal(rng));
    }
    x.resize(width);
    for (auto& v : x) v = normal(rng);
    if (c.kind == 3) x[width / 2U] = std::numeric_limits<float>::quiet_NaN();
    if (c.kind == 5)
        for (auto& v : x) v *= 1.0e30F;  // nx * max A >= 1e37: the overflow guard
    // Ties / peaks: copy a row aligned with x over a later row.
    if (c.kind == 1 || c.kind == 2) {
        for (unsigned k = 0; k < width; ++k) {
            const float boost = c.kind == 2 ? 0.2F : 0.05F;
            w[k] = to_bf16((x[k] > 0.0F ? boost : -boost) + 0.01F * normal(rng));
        }
        std::copy_n(w.data(), width, w.data() + std::size_t{c.rows - 3U} * width);
    }
    return w;
}

// Registers actual screened-head stages in the trace, with a poison window
// before each one. The operator checks start times from this graph's trace.
int screened_pdl_witness() {
    int device = 0, major = 0;
    CK(cudaGetDevice(&device));
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 9 || !hs::detail::stage_pdl_enabled()) {
        std::puts("FAIL screened-head PDL witness prerequisite");
        return 1;
    }
    if (pdlh::run_probes(16) != 0) return 1;

    constexpr unsigned rows = 257U, width = 256U, lanes = 3U, reps = 8U;
    constexpr float cap = 30.0F;
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::uint8_t* codes = nullptr;
    float *scales = nullptr, *x = nullptr;
    CK(cudaMallocHost(&codes, std::size_t{rows} * width));
    CK(cudaMallocHost(&scales, rows * sizeof(float)));
    CK(cudaMallocHost(&x, lanes * width * sizeof(float)));
    std::mt19937 rng(919U);
    for (unsigned r = 0; r < rows; ++r) {
        scales[r] = 0.02F;
        for (unsigned k = 0; k < width; ++k)
            codes[std::size_t{r} * width + k] = static_cast<std::uint8_t>(rng() & 31U);
    }
    for (unsigned k = 0; k < lanes * width; ++k)
        x[k] = (static_cast<float>(rng() & 31U) - 16.0F) / 16.0F;
    x[(lanes - 1U) * width] = std::numeric_limits<float>::quiet_NaN();

    auto* dx = device_alloc<float>(lanes * width);
    auto* dscales = device_alloc<float>(rows);
    auto* dcodes = device_alloc<std::uint8_t>(std::size_t{rows} * width);
    CK(cudaMemcpyAsync(dx, x, lanes * width * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(dscales, scales, rows * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(dcodes, codes, std::size_t{rows} * width, cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaFreeHost(x));
    CK(cudaFreeHost(scales));
    CK(cudaFreeHost(codes));

    namespace candidates = strix::core::screened_head_candidates;
    hs::ResidentScreen screen(candidates::View{dcodes, dscales, candidates::Format::int8_row},
                              rows, width, cap, stream, lanes);
    // The resident plane uploads on the default stream; this test stream is nonblocking.
    CK(cudaStreamSynchronize(nullptr));
    if (!screen.usable()) {
        std::puts("FAIL screened-head PDL witness setup");
        return 1;
    }
    auto launch = screen.launch(dx, lanes, width, true);
    launch.capacity = 64U;
    launch.grids = {2U, 2U, 2U};
    const auto layout = plan::lanes_layout(rows, launch.capacity, lanes);
    auto* dpick = device_alloc<ha::Pick2>(lanes);
    ha::Pick2* hpick = nullptr;
    CK(cudaMallocHost(&hpick, lanes * sizeof(ha::Pick2)));
    CK(cudaMemsetAsync(launch.scratch, 0, layout.bytes, stream));
    CK(cudaMemsetAsync(dpick, 0, lanes * sizeof(ha::Pick2), stream));
    const auto read = [&] {
        CK(cudaMemcpyAsync(hpick, dpick, lanes * sizeof(ha::Pick2), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
    };
    {
        const cc::ScopedExplicitGraphEdges ordered;
        CK(hs::enqueue<true>(launch, EmitPick2{dpick}, stream));
    }
    read();
    std::array<ha::Pick2, lanes> want;
    std::copy_n(hpick, lanes, want.begin());

    pdlh::Live live{{dx, reinterpret_cast<float*>(launch.scratch), reinterpret_cast<float*>(dpick)},
                    {lanes * width, layout.bytes / sizeof(float), lanes * sizeof(ha::Pick2) / sizeof(float)}, 3};
    auto* shadow = device_alloc<float>(live.n[0] + live.n[1] + live.n[2]);
    auto* windows = device_alloc<unsigned long long>(10U);
    CK(cudaMemsetAsync(windows, 0xff, 10U * sizeof(unsigned long long), stream));
    for (unsigned i = 0; i < 5U; ++i) CK(cudaMemsetAsync(windows + i * 2U, 0, sizeof(unsigned long long), stream));
    CK(cudaStreamSynchronize(stream));
    const auto gate = [&](unsigned i) {
        CK(pdlh::launch(false, dim3(1), dim3(128), stream, pdlh::poison_gate, live, shadow,
                        windows + i * 2U, 300000ull));
    };
    cudaGraph_t graph{};
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gate(0U);
    CK(hs::launch_prep(launch, stream));
    gate(1U);
    CK(hs::launch_pass1(launch, stream));
    gate(2U);
    CK(hs::launch_compact(launch, stream));
    gate(3U);
    CK(hs::launch_pass2(launch, stream));
    gate(4U);
    CK(hs::launch_pick2(launch, EmitPick2{dpick}, stream));
    CK(cudaStreamEndCapture(stream, &graph));

    bool edges_ok = false;
#if CUDART_VERSION >= 12030
    std::size_t edges = 0;
    CK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
    std::vector<cudaGraphNode_t> from(edges), to(edges);
    std::vector<cudaGraphEdgeData> edge_data(edges);
    CK(cudaGraphGetEdges(graph, from.data(), to.data(), edge_data.data(), &edges));
    const auto programmatic = std::count_if(edge_data.begin(), edge_data.end(), [](cudaGraphEdgeData edge) {
        return edge.type == cudaGraphDependencyTypeProgrammatic;
    });
    edges_ok = edges == 9U && programmatic == 5;
    std::printf("%s screened-head PDL graph programmatic=%td edges=%zu\n",
                edges_ok ? "PASS" : "FAIL", programmatic, edges);
#else
    std::puts("FAIL screened-head PDL graph requires graph edge data support");
#endif

    cudaGraphExec_t executable{};
    CK(cudaGraphInstantiate(&executable, graph, 0));
    unsigned matches = 0U;
    for (unsigned rep = 0; rep < reps; ++rep) {
        CK(cudaGraphLaunch(executable, stream));
        read();
        if (std::equal(want.begin(), want.end(), hpick, same2)) ++matches;
    }
    std::printf("%s screened-head PDL poison graph top2=%u/%u\n",
                matches == reps ? "PASS" : "FAIL", matches, reps);
    CK(cudaGraphExecDestroy(executable));
    CK(cudaGraphDestroy(graph));
    CK(cudaFree(windows));
    CK(cudaFree(shadow));
    CK(cudaFreeHost(hpick));
    CK(cudaFree(dpick));
    CK(cudaFree(dcodes));
    CK(cudaFree(dscales));
    CK(cudaFree(dx));
    CK(cudaStreamDestroy(stream));
    return edges_ok && matches == reps ? 0 : 1;
}

// Mapped pass 2 == the incumbent rows, bitwise: random ids (mapped form) and count > capacity (all rows).
void mapped_identity(const std::uint16_t* dw, const float* dx, unsigned rows, unsigned width, float cap, const float* full) {
    std::mt19937 rng(77U);
    constexpr unsigned count = 1500U, capacity = 2048U;
    std::vector<std::uint32_t> ids(count);
    for (auto& i : ids) i = static_cast<std::uint32_t>(rng() % rows);
    auto* did = device_alloc<std::uint32_t>(count);
    auto* dcount = device_alloc<std::uint32_t>(1);
    auto* dy = device_alloc<float>(std::max(rows, capacity));
    CK(cudaMemcpy(did, ids.data(), count * 4U, cudaMemcpyHostToDevice));
    std::vector<float> got(rows);
    for (unsigned mode = 0; mode < 2U; ++mode) {
        const std::uint32_t n = mode == 0U ? count : 0xffffffffU;
        CK(cudaMemcpy(dcount, &n, 4U, cudaMemcpyHostToDevice));
        for (const unsigned blocks : {7U, 1024U}) {  // the grid never changes y
            CK(cudaMemset(dy, 0, std::size_t{std::max(rows, capacity)} * 4U));
            CK(cc::dense_bf16_fp32_r1_mapped_epilogue(dw, dx, dy, did, dcount, capacity, rows, width,
                                                      cc::Bf16Fp32Store::softcap, cap, blocks, nullptr));
            CK(cudaMemcpy(got.data(), dy, std::size_t{mode == 0U ? count : rows} * 4U, cudaMemcpyDeviceToHost));
            std::size_t bad = 0;
            for (unsigned g = 0; g < (mode == 0U ? count : rows); ++g) {
                const unsigned src = mode == 0U ? ids[g] : g;
                if (bits(got[g]) != bits(full[src])) ++bad;
            }
            if (bad != 0U) ++failures;
            std::printf("%s screened-head-cuda mapped-rows %s blocks=%u: %zu mismatching logits\n", bad ? "FAIL" : "PASS",
                        mode == 0U ? "ids" : "all", blocks, bad);
        }
    }
    CK(cudaFree(did));
    CK(cudaFree(dcount));
    CK(cudaFree(dy));
}

void run(const Case& c, unsigned width, float cap, unsigned bits_per_code, std::mt19937& rng) {
    std::vector<float> x;
    const auto w = make_weights(c, width, x, rng);
    auto* dw = device_alloc<std::uint16_t>(w.size());
    auto* dx = device_alloc<float>(width);
    CK(cudaMemcpy(dw, w.data(), w.size() * 2U, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), width * 4U, cudaMemcpyHostToDevice));
    auto full = make_full(c.rows);
    CK(full.enqueue(dw, dx, width, cap, nullptr));
    CK(cudaDeviceSynchronize());
    const auto want = read_pick(full.out);
    std::vector<float> yfull(c.rows);
    CK(cudaMemcpy(yfull.data(), full.y, c.rows * 4U, cudaMemcpyDeviceToHost));
    if (bits_per_code == 8U && width == 2304U && (c.kind == 0 || c.kind == 3)) mapped_identity(dw, dx, c.rows, width, cap, yfull.data());
    hs::ResidentScreen screen(dw, c.rows, width, cap, nullptr, bits_per_code);
    auto* dpick = device_alloc<ha::Pick>(1);
    if (!screen.usable()) {
        std::printf("FAIL %s: screen not usable\n", c.name);
        ++failures;
    } else {
        for (unsigned repeat = 0; repeat < 2U; ++repeat) {  // the second launch reuses the scratch state
            CK(cudaMemset(dpick, 0xff, sizeof(ha::Pick)));
            CK(screen.enqueue(dx, EmitPick{dpick}, nullptr));
            CK(cudaDeviceSynchronize());
            const auto got = read_pick(dpick);
            const bool ok = same(got, want);
            if (!ok) ++failures;
            std::printf("%s screened-head-cuda %-10s K=%u bits=%u rows=%u: full {%u,%u} screened {%u,%u}\n",
                        ok ? "PASS" : "FAIL", c.name, width, bits_per_code, c.rows, want.index, want.nonfinite, got.index,
                        got.nonfinite);
        }
    }
    // The shared resident picker reads a reply the screened head produced on the device (enqueue_produced) and returns
    // the same token as its own pick over the full transformed row (full.y holds the softcap logits).
    if (screen.usable()) {
        strix::core::ResidentGreedy produced(1U, c.rows), full_pick(1U, c.rows);
        produced.enqueue_produced([&](std::uint32_t* token) {
            CK(screen.enqueue(dx, strix::cuda::core::head_argmax::EmitIndexOrNone{token}, nullptr));
        }, nullptr);
        full_pick.enqueue(std::span<const float>(full.y, c.rows), nullptr);
        CK(cudaDeviceSynchronize());
        const auto a = produced.token(0), b = full_pick.token(0);
        const bool ok = a == b;
        if (!ok) ++failures;
        std::printf("%s screened-head-cuda resident-greedy %-10s K=%u bits=%u rows=%u: produced %u full %u\n",
                    ok ? "PASS" : "FAIL", c.name, width, bits_per_code, c.rows, a, b);
        // A producer that returns its launch status is checked: the status-returning form picks the same token, and a
        // rejected launch after a successful submission throws and leaves no published reply (not the stale token).
        produced.enqueue_produced([&](std::uint32_t* token) {
            return screen.enqueue(dx, strix::cuda::core::head_argmax::EmitIndexOrNone{token}, nullptr);
        }, nullptr);
        CK(cudaDeviceSynchronize());
        const bool status_ok = produced.token(0) == b;
        bool threw = false, none = false;
        try {
            produced.enqueue_produced([](std::uint32_t*) { return cudaErrorInvalidValue; }, nullptr);
        } catch (const std::runtime_error&) { threw = true; }
        try { (void)produced.token(0); } catch (const std::out_of_range&) { none = true; }
        const bool failed_ok = status_ok && threw && none;
        if (!failed_ok) ++failures;
        std::printf("%s screened-head-cuda resident-greedy-status %-10s: status-form %d rejected-throws %d no-stale-reply %d\n",
                    failed_ok ? "PASS" : "FAIL", c.name, status_ok ? 1 : 0, threw ? 1 : 0, none ? 1 : 0);
    }
    CK(cudaFree(dpick));
    free_full(full);
    CK(cudaFree(dw));
    CK(cudaFree(dx));
}

// R lanes against the engine form (one launch set over R rows) and against the R=1 head of every row. Rows: a vocabulary
// that is not a multiple of 16 (the FP32 rows kernel, as at 200,058). Lane kinds by l % 5: random, a tie of the best row,
// a peaked row, a non-finite activation (that lane falls back to all rows, the others stay screened), an overflow
// activation (lane 0 stays random).
void lanes_case(unsigned lanes, unsigned width, unsigned bits_per_code, std::mt19937& rng, float cap = 30.0F) {
    constexpr unsigned rows = 6002U;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> w(std::size_t{rows} * width);
    for (auto& v : w) v = to_bf16(0.02F * normal(rng));
    const unsigned stride = width + 8U;  // strided lanes for the screen, contiguous rows for the engine form
    std::vector<float> xs(std::size_t{lanes} * stride, 0.0F), xc(std::size_t{lanes} * width);
    for (unsigned l = 0; l < lanes; ++l) {
        float* x = xs.data() + std::size_t{l} * stride;
        for (unsigned k = 0; k < width; ++k) x[k] = normal(rng);
        const unsigned kind = l % 5U;
        if (kind == 1U || kind == 2U) {  // a row aligned with this lane, copied once more further down (tie)
            const unsigned row = 100U + 7U * l;
            const float boost = kind == 2U ? 0.2F : 0.05F;
            for (unsigned k = 0; k < width; ++k)
                w[std::size_t{row} * width + k] = to_bf16((x[k] > 0.0F ? boost : -boost) + 0.01F * normal(rng));
            std::copy_n(w.data() + std::size_t{row} * width, width, w.data() + std::size_t{rows - 3U - l} * width);
        }
        if (kind == 3U) x[width / 3U] = std::numeric_limits<float>::quiet_NaN();
        if (kind == 4U)
            for (unsigned k = 0; k < width; ++k) x[k] *= 1.0e30F;
        std::copy_n(x, width, xc.data() + std::size_t{l} * width);
    }
    auto* dw = device_alloc<std::uint16_t>(w.size());
    auto* dxs = device_alloc<float>(xs.size());
    auto* dxc = device_alloc<float>(xc.size());
    CK(cudaMemcpy(dw, w.data(), w.size() * 2U, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxs, xs.data(), xs.size() * 4U, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxc, xc.data(), xc.size() * 4U, cudaMemcpyHostToDevice));
    auto engine = make_engine(rows, lanes);
    CK(engine.enqueue(dw, dxc, width, cap, nullptr));
    CK(cudaDeviceSynchronize());
    const auto want = read_picks(engine.out, lanes);
    const auto want2 = read_picks2(engine.out2, lanes);
    auto single = make_full(rows);
    std::vector<ha::Pick> r1(lanes);
    for (unsigned l = 0; l < lanes; ++l) {
        CK(single.enqueue(dw, dxc + std::size_t{l} * width, width, cap, nullptr));
        CK(cudaDeviceSynchronize());
        r1[l] = read_pick(single.out);
    }
    hs::ResidentScreen screen(dw, rows, width, cap, nullptr, bits_per_code, lanes);
    auto* dpick = device_alloc<ha::Pick>(lanes);
    if (!screen.usable()) {
        std::printf("FAIL screened-head-cuda lanes=%u: screen not usable\n", lanes);
        ++failures;
    } else {
        if (lanes > 32U) {
            cudaStream_t stream{};
            CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            const auto capture = [&](bool explicit_edges) {
                cudaGraph_t graph{};
                CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                if (explicit_edges) {
                    const cc::ScopedExplicitGraphEdges ordered;
                    CK(screen.enqueue(dxs, EmitPick{dpick}, stream, lanes, stride));
                } else {
                    CK(screen.enqueue(dxs, EmitPick{dpick}, stream, lanes, stride));
                }
                CK(cudaStreamEndCapture(stream, &graph));
                std::size_t nodes = 0U;
                CK(cudaGraphGetNodes(graph, nullptr, &nodes));
                if (nodes != 5U) ++failures;
                std::printf("%s screened-head-cuda capture lanes=%u nodes=%zu%s\n",
                            nodes == 5U ? "PASS" : "FAIL", lanes, nodes, explicit_edges ? " explicit_edges=1" : "");
                CK(cudaGraphDestroy(graph));
            };
            capture(false);
            if (hs::detail::stage_pdl_enabled()) capture(true);
            CK(cudaStreamDestroy(stream));
        }
        for (unsigned repeat = 0; repeat < 2U; ++repeat) {  // the second launch reuses the scratch state
            CK(cudaMemset(dpick, 0xff, lanes * sizeof(ha::Pick)));
            CK(screen.enqueue(dxs, EmitPick{dpick}, nullptr, lanes, stride));
            CK(cudaDeviceSynchronize());
            const auto got = read_picks(dpick, lanes);
            std::vector<hs::State> states(lanes);
            CK(cudaMemcpy(states.data(), hs::lane_state(screen.launch(dxs, lanes, stride)), lanes * sizeof(hs::State),
                          cudaMemcpyDeviceToHost));
            unsigned bad = 0, fallback = 0, candidates = 0;
            for (unsigned l = 0; l < lanes; ++l) {
                if (!same(got[l], want[l]) || !same(want[l], r1[l])) ++bad;
                const auto o = strix::core::screened_head_plan::outcome(states[l], rows, hs::ResidentScreen::kCapacity);
                fallback += o.fallback ? 1U : 0U;
                if (!o.fallback) candidates = std::max(candidates, o.candidates);
            }
            if (bad != 0U) ++failures;
            std::printf("%s screened-head-cuda lanes=%u K=%u bits=%u rows=%u: %u lane(s) differ from the engine form or "
                        "the R=1 head; %u fallback lane(s), max %u candidates\n",
                        bad ? "FAIL" : "PASS", lanes, width, bits_per_code, rows, bad, fallback, candidates);
        }
        // Runner-up trait: the shared top-2 of every lane equals the engine form's pick2 (first and second).
        auto* dpick2 = device_alloc<ha::Pick2>(lanes);
        CK(cudaMemset(dpick2, 0xff, lanes * sizeof(ha::Pick2)));
        CK(screen.enqueue2(dxs, EmitPick2{dpick2}, nullptr, lanes, stride));
        CK(cudaDeviceSynchronize());
        const auto got2 = read_picks2(dpick2, lanes);
        unsigned bad2 = 0, candidates2 = 0;
        std::vector<hs::State> states2(lanes);
        CK(cudaMemcpy(states2.data(), hs::lane_state(screen.launch(dxs, lanes, stride, true)), lanes * sizeof(hs::State),
                      cudaMemcpyDeviceToHost));
        for (unsigned l = 0; l < lanes; ++l) {
            if (!same2(got2[l], want2[l]) || !same(got2[l].first, want[l])) ++bad2;
            const auto o = strix::core::screened_head_plan::outcome(states2[l], rows, hs::ResidentScreen::kCapacity);
            if (!o.fallback) candidates2 = std::max(candidates2, o.candidates);
        }
        if (bad2 != 0U) ++failures;
        std::printf("%s screened-head-cuda runner-up lanes=%u K=%u bits=%u: %u lane(s) differ from the engine top-2, "
                    "max %u candidates\n",
                    bad2 ? "FAIL" : "PASS", lanes, width, bits_per_code, bad2, candidates2);
        CK(cudaFree(dpick2));
    }
    CK(cudaFree(dpick));
    free_full(single);
    free_engine(engine);
    CK(cudaFree(dw));
    CK(cudaFree(dxs));
    CK(cudaFree(dxc));
}

// Compare every live logit with the engine's one-row projection and softcap.
void fused_verify_rows(std::mt19937& rng) {
    constexpr unsigned width = 2304U, vocab = 1062U, pitch = 1064U, max_rows = 8U;
    constexpr float cap = 30.0F;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> weights(std::size_t{pitch} * width);
    std::vector<float> input(std::size_t{max_rows} * width);
    for (auto& value : weights) value = to_bf16(normal(rng));
    for (auto& value : input) value = normal(rng);

    auto* dw = device_alloc<std::uint16_t>(weights.size());
    auto* dx = device_alloc<float>(input.size());
    auto* expected = device_alloc<float>(std::size_t{max_rows} * pitch);
    auto* actual = device_alloc<float>(std::size_t{max_rows} * pitch);
    CK(cudaMemcpy(dw, weights.data(), weights.size() * sizeof(weights[0]), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, input.data(), input.size() * sizeof(input[0]), cudaMemcpyHostToDevice));
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (unsigned row = 0U; row < max_rows; ++row) {
        const auto* x = dx + std::size_t{row} * width;
        const strix::core::Bf16RowProjection projection{dw, vocab, expected + std::size_t{row} * pitch};
        CK(strix::core::enqueue_bf16_softcap_head(1U, projection, cap, stream,
            [&](std::span<const strix::core::Bf16RowProjection> p) {
                return cc::enqueue_bf16_dense_rows(x, width, 1U, p, stream, cc::DenseArith::mma3, nullptr);
            }));
    }
    CK(cudaStreamSynchronize(stream));
    std::vector<float> want(std::size_t{max_rows} * vocab), got(want.size());
    CK(cudaMemcpy2D(want.data(), vocab * sizeof(float), expected, pitch * sizeof(float),
                    vocab * sizeof(float), max_rows, cudaMemcpyDeviceToHost));
    for (const unsigned rows : {2U, 4U, 8U}) {
        CK(cc::dense_bf16_fp32_softcap_rows(dw, dx, actual, width, pitch, rows, pitch, cap, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy2D(got.data(), vocab * sizeof(float), actual, pitch * sizeof(float),
                        vocab * sizeof(float), rows, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(want.data(), got.data(), std::size_t{rows} * vocab * sizeof(float)) == 0;
        if (!same) ++failures;
        std::printf("%s fused verify head rows=%u (live logits bitwise)\n", same ? "PASS" : "FAIL", rows);
    }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(actual));
    CK(cudaFree(expected));
    CK(cudaFree(dx));
    CK(cudaFree(dw));
}

// Output-major raster form (STRIX_CUDA_HEAD_RASTER) vs the tile-4 incumbent of the same entry: every pitch slot
// bitwise (live logits and the unwritten padding sentinel), even (two outputs per warp) and odd (one) vocabularies,
// rows on and off a 16-row tile edge, and below the raster threshold (both calls take the incumbent).
void raster_head_rows(std::mt19937& rng) {
    constexpr unsigned width = 2304U, pitch = 1064U, max_rows = 512U;
    constexpr float cap = 30.0F;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> weights(std::size_t{pitch} * width);
    std::vector<float> input(std::size_t{max_rows} * width);
    for (auto& value : weights) value = to_bf16(normal(rng));
    for (auto& value : input) value = normal(rng);
    auto* dw = device_alloc<std::uint16_t>(weights.size());
    auto* dx = device_alloc<float>(input.size());
    auto* tile4 = device_alloc<float>(std::size_t{max_rows} * pitch);
    auto* raster = device_alloc<float>(std::size_t{max_rows} * pitch);
    CK(cudaMemcpy(dw, weights.data(), weights.size() * sizeof(weights[0]), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, input.data(), input.size() * sizeof(input[0]), cudaMemcpyHostToDevice));
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<float> want(std::size_t{max_rows} * pitch), got(want.size());
    for (const unsigned vocab : {1062U, 1061U})
        for (const unsigned rows : {31U, 32U, 33U, 47U, 64U, 100U, 512U}) {
            const std::size_t bytes = std::size_t{rows} * pitch * sizeof(float);
            CK(cudaMemsetAsync(tile4, 0x7f, bytes, stream));
            CK(cudaMemsetAsync(raster, 0x7f, bytes, stream));
            CK(cc::dense_bf16_fp32_softcap_rows(dw, dx, tile4, width, vocab, rows, pitch, cap, stream, false));
            CK(cc::dense_bf16_fp32_softcap_rows(dw, dx, raster, width, vocab, rows, pitch, cap, stream, true));
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(want.data(), tile4, bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got.data(), raster, bytes, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(want.data(), got.data(), bytes) == 0;
            if (!same) ++failures;
            std::printf("%s raster head vocab=%u rows=%u (all pitch slots bitwise incl. unwritten padding)\n",
                        same ? "PASS" : "FAIL", vocab, rows);
        }
    // Pitched short rows (2..8, STRIX_CUDA_HEAD_PITCHED_ROWS default on): one launch vs one single-row launch per
    // row (the tile-4 batch at rows=1), every pitch slot bitwise incl. unwritten padding.
    for (const unsigned vocab : {1062U, 1061U})
        for (const unsigned rows : {2U, 3U, 4U, 5U, 7U, 8U}) {
            const std::size_t bytes = std::size_t{rows} * pitch * sizeof(float);
            CK(cudaMemsetAsync(tile4, 0x7f, bytes, stream));
            CK(cudaMemsetAsync(raster, 0x7f, bytes, stream));
            CK(cc::dense_bf16_fp32_softcap_rows(dw, dx, raster, width, vocab, rows, pitch, cap, stream, false));
            for (unsigned r = 0U; r < rows; ++r)
                CK(cc::dense_bf16_fp32_softcap_rows(dw, dx + std::size_t{r} * width, tile4 + std::size_t{r} * pitch,
                                                    width, vocab, 1U, pitch, cap, stream, false));
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(want.data(), tile4, bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got.data(), raster, bytes, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(want.data(), got.data(), bytes) == 0;
            if (!same) ++failures;
            std::printf("%s pitched head vocab=%u rows=%u (one read vs per-row, bitwise)\n",
                        same ? "PASS" : "FAIL", vocab, rows);
        }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(raster));
    CK(cudaFree(tile4));
    CK(cudaFree(dx));
    CK(cudaFree(dw));
}

// Informational: Inkling 2 Mini head shape (200,058 x 2,304 BF16, pitch 200,064) at 64/128/256/512 rows, tile-4 vs
// raster, event time of 10 launches after one warm launch, and a bitwise check of the live logits. --raster-bench.
void raster_bench() {
    constexpr unsigned vocab = 200058U, pitch = 200064U, width = 2304U, max_rows = 512U, iterations = 10U;
    constexpr float cap = 30.0F;
    std::mt19937 rng(97U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> w(std::size_t{pitch} * width);
    constexpr unsigned distinct = 1024U;
    for (std::size_t i = 0; i < std::size_t{distinct} * width; ++i) w[i] = to_bf16(0.02F * normal(rng));
    for (unsigned r = distinct; r < pitch; ++r)
        std::copy_n(w.data() + std::size_t{r % distinct} * width, width, w.data() + std::size_t{r} * width);
    std::vector<float> x(std::size_t{max_rows} * width);
    for (auto& v : x) v = normal(rng);
    auto* dw = device_alloc<std::uint16_t>(w.size());
    auto* dx = device_alloc<float>(x.size());
    auto* a = device_alloc<float>(std::size_t{max_rows} * pitch);
    auto* b = device_alloc<float>(std::size_t{max_rows} * pitch);
    CK(cudaMemcpy(dw, w.data(), w.size() * 2U, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4U, cudaMemcpyHostToDevice));
    w = {};
    cudaStream_t stream{};
    CK(cudaStreamCreate(&stream));
    cudaEvent_t start{}, stop{};
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&stop));
    for (const unsigned rows : {64U, 128U, 256U, 512U}) {
        float ms[2]{};
        for (int form = 0; form < 2; ++form) {
            float* out = form == 0 ? a : b;
            CK(cc::dense_bf16_fp32_softcap_rows(dw, dx, out, width, vocab, rows, pitch, cap, stream, form == 1));
            CK(cudaEventRecord(start, stream));
            for (unsigned i = 0; i < iterations; ++i)
                CK(cc::dense_bf16_fp32_softcap_rows(dw, dx, out, width, vocab, rows, pitch, cap, stream, form == 1));
            CK(cudaEventRecord(stop, stream));
            CK(cudaEventSynchronize(stop));
            CK(cudaEventElapsedTime(&ms[form], start, stop));
            ms[form] /= static_cast<float>(iterations);
        }
        std::vector<float> ha(std::size_t{rows} * pitch), hb(ha.size());
        CK(cudaMemcpy(ha.data(), a, ha.size() * 4U, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, hb.size() * 4U, cudaMemcpyDeviceToHost));
        bool same = true;
        for (unsigned r = 0; r < rows && same; ++r)
            same = std::memcmp(ha.data() + std::size_t{r} * pitch, hb.data() + std::size_t{r} * pitch, vocab * 4U) == 0;
        if (!same) ++failures;
        std::printf("raster-bench rows=%u tile4_ms=%.3f raster_ms=%.3f ratio=%.3f bitwise=%s\n", rows, ms[0], ms[1],
                    ms[1] / ms[0], same ? "PASS" : "FAIL");
    }
    CK(cudaEventDestroy(stop));
    CK(cudaEventDestroy(start));
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(b));
    CK(cudaFree(a));
    CK(cudaFree(dx));
    CK(cudaFree(dw));
}

bool run_tests() {
    for (const float cap : {30.0F, 15.0F, 50.0F}) monotone(cap);
    std::mt19937 rng(1234U);
    const Case cases[] = {{"random", 6000U, 0}, {"tie", 6000U, 1},      {"peaked", 6000U, 2},
                          {"nan-x", 3000U, 3},  {"capacity", 20000U, 4}, {"overflow", 3000U, 5}};
    for (const unsigned width : {2304U, 512U})
        for (const unsigned bits_per_code : {8U, 6U, 4U, 2U})
            for (const auto& c : cases) run(c, width, 30.0F, bits_per_code, rng);
    // Identity (softcap == 0) BF16 screened head used by Hy4, Cascade3, etc.: exact parity with raw FP32 logits.
    for (const unsigned width : {2688U, 512U})
        for (const unsigned bits_per_code : {8U, 4U})
            for (const auto& c : cases) run(c, width, 0.0F, bits_per_code, rng);
    for (const unsigned lanes : {1U, 2U, 3U, 4U, 8U})
        for (const unsigned bits_per_code : {8U, 6U, 4U, 2U}) lanes_case(lanes, 2304U, bits_per_code, rng);
    for (const unsigned lanes : {33U, 64U}) lanes_case(lanes, 2304U, 8U, rng);
    lanes_case(5U, 512U, 8U, rng);
    fused_verify_rows(rng);
    raster_head_rows(rng);
    // At width 3072 the four-lane form needs exactly 48 KiB dynamic
    // plus static norms. Eight lanes need 96 KiB or smaller groups.
    for (unsigned lanes = 3U; lanes <= 8U; ++lanes)
        for (const unsigned bits : {8U, 4U}) lanes_case(lanes, 3072U, bits, rng, 0.0F);
    return failures == 0;
}

// Informational timing at the Inkling 2 Mini head shape (200,058 x 2,304 BF16, one dominant row so the candidate set is
// small): the full head (incumbent R=1 kernel + pick) versus the five screened launches, plain stream and one graph replay.
void bench() {
    constexpr unsigned rows = 200058U, width = 2304U, iterations = 50U;
    std::mt19937 rng(4321U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    constexpr unsigned max_lanes = 64U;
    std::vector<float> xl(std::size_t{max_lanes} * width);
    for (auto& v : xl) v = normal(rng);
    // 1,024 random rows repeated (cheap to generate; repeated rows only add exact ties far below the dominant rows).
    std::vector<std::uint16_t> w(std::size_t{rows} * width);
    constexpr unsigned distinct = 1024U;
    for (std::size_t i = 0; i < std::size_t{distinct} * width; ++i) w[i] = to_bf16(0.02F * normal(rng));
    for (unsigned r = distinct; r < rows; ++r)
        std::copy_n(w.data() + std::size_t{r % distinct} * width, width, w.data() + std::size_t{r} * width);
    // Lane l has its own dominant row 777 + 1000 l (aligned with its activation).
    for (unsigned l = 0; l < max_lanes; ++l)
        for (unsigned k = 0; k < width; ++k)
            w[std::size_t{777U + 1000U * l} * width + k] = to_bf16(xl[std::size_t{l} * width + k] > 0.0F ? 0.01F : -0.01F);
    auto* dw = device_alloc<std::uint16_t>(w.size());
    auto* dxl = device_alloc<float>(xl.size());
    float* dx = dxl;  // lane 0 is the R=1 activation
    CK(cudaMemcpy(dw, w.data(), w.size() * 2U, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxl, xl.data(), xl.size() * 4U, cudaMemcpyHostToDevice));
    w = {};
    auto full = make_full(rows);
    hs::ResidentScreen screen(dw, rows, width, 30.0F, nullptr);
    if (!screen.usable()) {
        std::printf("FAIL screened-head-cuda bench: screen not usable\n");
        ++failures;
        return;
    }
    auto* dpick = device_alloc<ha::Pick>(1);
    cudaStream_t stream{};
    CK(cudaStreamCreate(&stream));
    cudaEvent_t start{}, stop{};
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&stop));
    CK(full.enqueue(dw, dx, width, 30.0F, stream));
    CK(cudaStreamSynchronize(stream));
    const auto want = read_pick(full.out);
    const auto time_us = [&](auto&& launch) {
        for (unsigned i = 0; i < 3U; ++i) launch();
        CK(cudaStreamSynchronize(stream));
        CK(cudaEventRecord(start, stream));
        for (unsigned i = 0; i < iterations; ++i) launch();
        CK(cudaEventRecord(stop, stream));
        CK(cudaEventSynchronize(stop));
        float ms = 0.0F;
        CK(cudaEventElapsedTime(&ms, start, stop));
        return static_cast<double>(ms) * 1000.0 / iterations;
    };
    auto* batch_logits = device_alloc<float>(std::size_t{8U} * rows);
    for (const unsigned batch : {2U, 4U, 8U}) {
        const double serial_us = time_us([&] {
            for (unsigned row = 0U; row < batch; ++row)
                CK(cc::dense_bf16_fp32_r1_epilogue(dw, dxl + std::size_t{row} * width,
                    batch_logits + std::size_t{row} * rows, width, rows, cc::Bf16Fp32Store::softcap, 30.0F, stream));
        });
        const double batch_us = time_us([&] {
            CK(cc::dense_bf16_fp32_softcap_rows(dw, dxl, batch_logits, width, rows, batch, rows, 30.0F, stream));
        });
        std::printf("verify-head-cuda bench rows=%u outputs=%u serial_us=%.1f batch_us=%.1f\n",
                    batch, rows, serial_us, batch_us);
    }
    CK(cudaFree(batch_logits));
    const double full_us = time_us([&] { CK(full.enqueue(dw, dx, width, 30.0F, stream)); });
    const auto base = screen.grids();
    double best_us = 1.0e30;
    for (const unsigned mult : {1U, 2U}) {  // pass-1 grid sweep around the device default (informational)
        auto g = base;
        g.pass1 = base.pass1 * mult / 2U;
        screen.set_grids(g);
        const double us = time_us([&] { CK(screen.enqueue(dx, EmitPick{dpick}, stream)); });
        std::printf("screened-head-cuda bench pass1 blocks=%u: %.1f us\n", g.pass1, us);
        best_us = std::min(best_us, us);
    }
    screen.set_grids(base);
    CK(cudaMemset(dpick, 0xff, sizeof(ha::Pick)));
    const double screened_us = time_us([&] { CK(screen.enqueue(dx, EmitPick{dpick}, stream)); });
    const auto got = read_pick(dpick);
    // Graph replay: the five launches captured once (no host read inside).
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CK(screen.enqueue(dx, EmitPick{dpick}, stream));
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaMemset(dpick, 0xff, sizeof(ha::Pick)));
    const double graph_us = time_us([&] { CK(cudaGraphLaunch(exec, stream)); });
    const auto got_graph = read_pick(dpick);
    const bool ok = same(got, want) && same(got_graph, want);
    if (!ok) ++failures;
    std::printf("%s screened-head-cuda bench rows=%u width=%u: full %.1f us, screened %.1f us (graph %.1f us) per head, "
                "best pass1 sweep %.1f us (plane+scratch %zu B)\n",
                ok ? "PASS" : "FAIL", rows, width, full_us, screened_us, graph_us, best_us, screen.device_bytes());
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    // Lanes: the engine form over R rows (one projection launch set, softcap pass, R-row pick) versus the screened head
    // over R lanes (pass 1 reads the plane from memory once: lane groups of pass1_lanes share it in L2), plus the
    // schedule identity of the pass-1 bounds against the R=1 form.
    {
        hs::ResidentScreen wide(dw, rows, width, 30.0F, stream, 8U, max_lanes);
        auto* dpicks = device_alloc<ha::Pick>(max_lanes);
        for (const unsigned lanes : {1U, 2U, 4U, 8U, 16U, 32U, 33U, 64U}) {
            auto engine = make_engine(rows, lanes);
            CK(engine.enqueue(dw, dxl, width, 30.0F, stream));
            CK(cudaStreamSynchronize(stream));
            const auto want_l = read_picks(engine.out, lanes);
            const double engine_us = time_us([&] { CK(engine.enqueue(dw, dxl, width, 30.0F, stream)); });
            CK(cudaMemset(dpicks, 0xff, max_lanes * sizeof(ha::Pick)));
            const double lanes_us = time_us([&] { CK(wide.enqueue(dxl, EmitPick{dpicks}, stream, lanes, width)); });
            const auto got_l = read_picks(dpicks, lanes);
            bool lanes_ok = wide.usable();
            for (unsigned l = 0; l < lanes; ++l) lanes_ok = lanes_ok && same(got_l[l], want_l[l]);
            // Schedule identity: the pass-1 bounds (upper[] of every row) and Lstar of each lane are bitwise the R=1
            // form's (one-row tiles, one group) on the same activation.
            const auto lane_launch = wide.launch(dxl, lanes, width);
            const auto lp = hs::detail::parts(lane_launch);
            std::vector<float> got_upper(rows), want_upper(rows);
            std::vector<hs::State> lane_states(lanes);
            CK(cudaMemcpy(lane_states.data(), lp.state, lanes * sizeof(hs::State), cudaMemcpyDeviceToHost));
            unsigned upper_diff = 0, lkey_diff = 0;
            for (unsigned l = 0; l < lanes; ++l) {
                CK(cudaMemcpy(got_upper.data(), lp.upper + std::size_t{l} * lp.strides.upper, rows * sizeof(float),
                              cudaMemcpyDeviceToHost));
                CK(screen.enqueue(dxl + std::size_t{l} * width, EmitPick{dpick}, stream));
                CK(cudaStreamSynchronize(stream));
                const auto rp = hs::detail::parts(screen.launch(dxl + std::size_t{l} * width));
                CK(cudaMemcpy(want_upper.data(), rp.upper, rows * sizeof(float), cudaMemcpyDeviceToHost));
                hs::State one{};
                CK(cudaMemcpy(&one, rp.state, sizeof(hs::State), cudaMemcpyDeviceToHost));
                if (std::memcmp(got_upper.data(), want_upper.data(), rows * sizeof(float)) != 0) ++upper_diff;
                if (one.lkey != lane_states[l].lkey) ++lkey_diff;
            }
            lanes_ok = lanes_ok && upper_diff == 0U && lkey_diff == 0U;
            if (!lanes_ok) ++failures;
            const unsigned groups = plan::pass1_groups(lanes, lane_launch.pass1_lanes);
            std::printf("%s screened-head-cuda pass1 schedule lanes=%u: %u group(s) x %u lanes, tile rows %u, blocks %u "
                        "(resident %u, cap %u); upper/Lstar vs R=1: %u/%u lane(s) differ\n",
                        upper_diff == 0U && lkey_diff == 0U ? "PASS" : "FAIL", lanes, groups, lane_launch.pass1_lanes,
                        plan::pass1_tile_rows(lane_launch.pass1_lanes, hs::detail::pass1_tile_limit),
                        plan::pass1_blocks(lane_launch.grids.pass1, lane_launch.pass1_resident, groups),
                        lane_launch.pass1_resident, lane_launch.grids.pass1, upper_diff, lkey_diff);
            auto* dpicks2 = device_alloc<ha::Pick2>(lanes);
            const double top2_us = time_us([&] { CK(wide.enqueue2(dxl, EmitPick2{dpicks2}, stream, lanes, width)); });
            CK(cudaFree(dpicks2));
            std::printf("%s screened-head-cuda bench lanes=%u (pass1 lanes %u): engine head %.1f us, screened %.1f us "
                        "(%.2fx), runner-up trait %.1f us\n",
                        lanes_ok ? "PASS" : "FAIL", lanes, hs::pass1_lanes(width, lanes), engine_us, lanes_us,
                        lanes_us / engine_us, top2_us);
            free_engine(engine);
        }
        CK(cudaFree(dpicks));
    }
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(stop));
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(dpick));
    free_full(full);
    CK(cudaFree(dw));
    CK(cudaFree(dxl));
}

}  // namespace

int main(int argc, char** argv) {
    // The pitched-rows check must compare the one-read pitched kernel with per-row launches: force the switch on
    // before its first read, so an inherited STRIX_CUDA_HEAD_PITCHED_ROWS=0 cannot make it compare tile-4 with tile-4.
    ::setenv("STRIX_CUDA_HEAD_PITCHED_ROWS", "1", 1);
    if (argc == 2 && std::strcmp(argv[1], "--pdl-witness") == 0) return screened_pdl_witness();
    bool want_bench = false, want_raster_bench = false;
    for (int i = 1; i < argc; ++i) {
        want_bench = want_bench || std::strcmp(argv[i], "--bench") == 0;
        want_raster_bench = want_raster_bench || std::strcmp(argv[i], "--raster-bench") == 0;
    }
    const bool passed = run_tests();
    if (!passed) {
        std::fprintf(stderr, "screened_head_cuda: %d failure(s)%s\n", failures,
                     want_bench ? "; bench REFUSED (tests did not PASS)" : "");
        return 1;
    }
    std::printf("screened_head_cuda: tests PASS\n");
    if (want_raster_bench) {
        raster_bench();
        if (failures != 0) {
            std::fprintf(stderr, "screened_head_cuda: raster bench identity failure\n");
            return 1;
        }
    }
    if (want_bench) {
        bench();
        if (failures != 0) {
            std::fprintf(stderr, "screened_head_cuda: bench identity failure\n");
            return 1;
        }
    }
    std::printf("screened_head_cuda: PASS\n");
    return 0;
}
