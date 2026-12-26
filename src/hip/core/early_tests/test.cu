#ifdef __HIPCC__
#include "../early_gate_up.hpp"
using Slot = strix::tier::HipEarlySlot;
#define API(x) hip##x
#else
#include "../../../cuda/core/early_gate_up.hpp"
using Slot = strix::tier::CudaEarlySlot;
#define API(x) cuda##x
#endif
#include <chrono>
#include <cstdio>
#include <thread>
#include <cstring>
using namespace strix::tier;
using Dispatcher = EarlyGateUpDispatcher<Slot>;
constexpr unsigned n = 5120 * 2304 / 32 * 17 / sizeof(float);
constexpr size_t m = n * sizeof(float);
constexpr MatrixLayout prefix{0,m,m,m,2*m,m}, ordered{0,m,2*m,m,m,m};
static_assert(prefix.gate_up_contiguous_prefix() && !ordered.gate_up_contiguous_prefix());
static_assert(MatrixLayout{0,m,0,0,m,m}.valid());
static_assert(!MatrixLayout{0,m,m,m,m,m}.valid());
static_assert(!MatrixLayout{0,UINT64_MAX,0,1,1,1}.valid());

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
#define GPU(x) REQUIRE((x) == 0)
static ts_dg_matrix_callback notify;
static void* user;
extern "C" ss_status ts_dg_set_matrix_callback(ss_ctx*, uint64_t cut, ts_dg_matrix_callback cb, void* data) {
    REQUIRE(cut == 2*m);
    notify = cb;
    user = data;
    return SS_OK;
}
namespace mock {
struct Context {};
struct Span { uint64_t offset, bytes; };
ss_status ts_dg_set_matrix_callback(Context*, uint64_t, ts_dg_matrix_callback, void*) {
    std::abort();
}
ss_status ts_dg_set_matrix_spans(Context*, const Span* a, unsigned na, const Span* b, unsigned nb,
                                 ts_dg_matrix_callback cb, void* data) {
    REQUIRE(na == 2 && nb == 1 && a[0].offset == 0 && a[1].offset == 2*m && b->offset == m);
    REQUIRE(a[0].bytes == m && a[1].bytes == m && b->bytes == m);
    notify = cb;
    user = data;
    return SS_OK;
}
} // namespace mock

// Synthetic pointwise projections isolate ordering and lifetime from model arithmetic.
__global__ void gate(const float* a, const float* b, float* act, int unit) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = a[i] * float(unit + 1);
    act[i] = x / (1.f + expf(-x)) * b[i];
}
__global__ void down(const float* w, const float* act, float* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = 1.f + w[i] * act[i];
}

#include "native.hpp"
#include "nemo.hpp"

int main(int argc, char** argv) {
    REQUIRE(argc == 2);
    if (!std::strcmp(argv[1], "nemo")) return nemo_test();
    if (!std::strcmp(argv[1], "native")) return native_test();
    const bool aborting = !std::strcmp(argv[1], "abort_safety");
    const bool bench = !std::strcmp(argv[1], "overlap");
    float* host{};
#ifdef __HIPCC__
    GPU(hipHostMalloc(reinterpret_cast<void**>(&host), 6*m));
#else
    GPU(cudaMallocHost(reinterpret_cast<void**>(&host), 6*m));
#endif
    Slot full(3*m, 3*m);
    auto* weights = static_cast<float*>(full.weights);
    auto* work = static_cast<float*>(full.scratch);
    auto* output = work + n;
    auto* tail = output + n;
    auto q = full.stream;
    std::vector<float> expected(n), actual(n);
    for (auto layout : {prefix, ordered}) {
        if (bench && layout.up_offset != m) break;
        Dispatcher d(layout, 2, m);
        if (layout.up_offset == m) REQUIRE(d.attach(static_cast<ss_ctx*>(nullptr)));
        else {
            REQUIRE(!d.attach(static_cast<ss_ctx*>(nullptr)));
            mock::Context ctx;
            REQUIRE((d.attach<mock::Context, mock::Span>(&ctx)));
        }
        auto launch = [&](Slot& s, int u) {
            auto* p = static_cast<float*>(s.weights);
            gate<<<n/256,256,0,s.stream>>>(p, p + layout.up_offset/4, static_cast<float*>(s.scratch), u);
            GPU(API(GetLastError)());
            return true;
        };
        using Clock = std::chrono::steady_clock;
        double total[2]{};
        for (int l = 0; l < (bench ? 42 : 3); ++l) {
            for (unsigned i = 0; i < 6*n; ++i) host[i] = float(int(i%113) - 53 + l) / 37.f;
            GPU(API(Memset)(output, 0, m));
            d.begin(l, launch);
            ts_dg_fence fences[2]{};
            const auto gen = uint64_t(l)*2 + 1;
            auto submit = [&](int u) {
                fences[u] = notify(user,l,u,gen+unsigned(u),DG_READY_GATE_UP,host + unsigned(u)*3*n,2*m);
                REQUIRE(fences[u].wait);
            };
            const auto start = Clock::now();
            if (bench) {
                while (Clock::now()-start < std::chrono::milliseconds(2)) {}
                submit(0);
                while (Clock::now()-start < std::chrono::milliseconds(3)) {}
            } else {
                std::thread a(submit,0), b(submit,1);
                a.join();
                b.join();
            }
            for (int u = 0; u < (bench ? 1 : 2); ++u) {
                auto* p = host + unsigned(u)*3*n;
                notify(user,l,u,gen+12,DG_READY_FULL,p,3*m);
                REQUIRE(!d.verified(u));
                if (!aborting) notify(user,l,u,gen+unsigned(u),DG_READY_FULL,p,3*m);
                fences[u].wait(fences[u].data);
                auto* result = d.verified(u);
                if (aborting) {
                    std::memset(p, 0xff, 3*m);
                    REQUIRE(!result);
                    GPU(API(Memcpy)(actual.data(),output,m,API(MemcpyDeviceToHost)));
                    for (float f : actual) REQUIRE(f == 0.f);
                    continue;
                }
                REQUIRE(result);
                GPU(API(MemcpyAsync)(tail,p+layout.down_offset/4,m,API(MemcpyHostToDevice),q));
                down<<<n/256,256,0,q>>>(tail,static_cast<float*>(result->scratch),output);
                full.drain();
                if (l > 1) total[1] += std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                GPU(API(Memcpy)(actual.data(),output,m,API(MemcpyDeviceToHost)));
                const auto base = Clock::now();
                if (bench) while (Clock::now()-base < std::chrono::milliseconds(3)) {}
                GPU(API(MemcpyAsync)(weights,p,3*m,API(MemcpyHostToDevice),q));
                launch(full,u);
                down<<<n/256,256,0,q>>>(weights+layout.down_offset/4,work,output);
                full.drain();
                if (l > 1) total[0] += std::chrono::duration<double,std::milli>(Clock::now()-base).count();
                GPU(API(Memcpy)(expected.data(),output,m,API(MemcpyDeviceToHost)));
                REQUIRE(!std::memcmp(expected.data(),actual.data(),m));
            }
            d.finish();
            REQUIRE(!d.verified(0));
        }
        if (bench) std::printf("full %.4f ms early %.4f ms\n",total[0]/40,total[1]/40);
    }
#ifdef __HIPCC__
    GPU(hipHostFree(host));
#else
    GPU(cudaFreeHost(host));
#endif
}

// Defined after main() so older TierStream headers without ts_dg_set_matrix_spans
// keep the `requires` branch false (and ts_dg_matrix_span incomplete), while newer
// headers resolve the standalone link cleanly without linking tierstream.lib.
extern "C" ss_status ts_dg_set_matrix_spans(ss_ctx*, const ts_dg_matrix_span*, unsigned,
                                            const ts_dg_matrix_span*, unsigned,
                                            ts_dg_matrix_callback, void*) {
    return SS_E_UNSUPPORTED;
}
