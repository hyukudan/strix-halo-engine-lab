#include "strix/cuda/ds41_common.hpp"
#include "strix/ds41_moe.hpp"
#include "strix/cuda/ds41_moe.hpp"
#include "../../src/cuda/core/shadow_probe.cuh"

#include <cstring>

using strix::ds41::cuda::DeviceBuffer;
using strix::tier::ShadowProbePolicy;
struct Score {
    __device__ float operator()(float z) const { return strix::ds41::router_score(z); }
};

int main() {
    (void)strix::ds41::cuda::select_device(0);
    constexpr unsigned H = 512, E = 4;
    std::vector<float> residual(H * 4), mix(24), shared(H), norm(H, 1), router(E * H), bias(E);
    std::vector<std::uint8_t> ring(128 * 528);
    std::vector<std::uint64_t> pos{129};
    // Tier one selects expert zero from the shared FFN contribution.
    // Tier two sees a single committed value channel favouring expert one.
    mix[0] = mix[4] = shared[0] = router[0] = 1;
    router[H + 1] = 2;
    for (unsigned j = 0; j < 128; ++j) {
        ring[j * 528 + 1] = 0x38;
        ring[j * 528 + 512] = 127;
    }
    DeviceBuffer<float> dr, dm, ds, dn, dw, db;
    DeviceBuffer<std::uint8_t> cache;
    DeviceBuffer<std::uint64_t> dp;
    DeviceBuffer<unsigned> count(1), hints(2);
    dr.upload(residual);
    dm.upload(mix);
    ds.upload(shared);
    dn.upload(norm);
    dw.upload(router);
    db.upload(bias);
    cache.upload(ring);
    dp.upload(pos);
    DeviceBuffer<int> frozen;
    DeviceBuffer<unsigned> routes;
    DeviceBuffer<float> contributions, weights;
    std::vector<float> raw(2 * H);
    raw[0] = 0.5F;
    raw[H] = 100.0F;  // cold slot must never enter the shadow
    contributions.upload(raw);
    weights.upload(std::vector<float>{1, 1});
    routes.upload(std::vector<unsigned>{0, 1});
    frozen.upload(std::vector<int>{1, -1, -1, -1});
    const strix::tier::ShadowInputs v{dr.get(), dm.get(), ds.get(), dn.get(), dw.get(), db.get(),
                                     nullptr, cache.get(), dp.get(), 0, 128, H, E, frozen.get(), routes.get(), weights.get(), contributions.get(), 2};
    struct View { const unsigned* file_misses; };
    const auto* misses = ShadowProbePolicy::counters(View{count.get()});
    if (ShadowProbePolicy::counters(0)) return 1;
    DeviceBuffer<float> output(H), expanded(4 * H);
    DeviceBuffer<unsigned> low;
    low.upload(std::vector<unsigned>{1});
    strix::ds41::cuda::MoeCombineView combine{};
    combine.raw = contributions.get();
    combine.shared = ds.get();
    combine.weights = weights.get();
    combine.order = routes.get();
    combine.low_counts = low.get();
    combine.rows = 1;
    combine.top_k = 2;
    combine.hidden = H;
    combine.out = output.get();
    combine.hc_residual = dr.get();
    combine.hc_mixes = dm.get();
    combine.hc_out = expanded.get();
    strix::ds41::cuda::enqueue_moe_combine(combine, nullptr);
    const auto reference = expanded.download();
    if (reference[0] != 101.5F) return 4;
    cudaStream_t side;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    STRIX_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    STRIX_CUDA_CHECK(cudaStreamBeginCapture(side, cudaStreamCaptureModeThreadLocal));
    strix::cuda::core::shadow_probe<<<1, 256, (H + E) * sizeof(float), side>>>(v, misses, 2, hints.get(), Score{});
    STRIX_CUDA_CHECK(cudaStreamEndCapture(side, &graph));
    STRIX_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (unsigned n : {0U, 1U, 2U, 3U, 4U, 6U, 0U}) {
        count.upload(&n, 1);
        STRIX_CUDA_CHECK(cudaGraphLaunch(exec, side));
        strix::ds41::cuda::enqueue_moe_combine(combine, side);
        if (std::memcmp(reference.data(), expanded.download().data(), reference.size() * sizeof(float))) return 5;
        const auto ids = hints.download();
        if (n < 2 ? ids[0] != ~0U || ids[1] != ~0U : ids[0] != unsigned(n >= 4) || ids[0] == ids[1]) return 2;
        if (contributions.download() != raw || cache.download() != ring || dp.download() != pos || std::memcmp(dr.download().data(), residual.data(), 4 * H * 4) ||
            std::memcmp(ds.download().data(), shared.data(), H * 4) || dm.download() != mix || dw.download() != router ||
            dn.download() != norm || db.download() != bias) return 3;
    }
    DeviceBuffer<std::uint8_t> tiers;
    DeviceBuffer<unsigned> base;
    tiers.upload(std::vector<std::uint8_t>{2, 2, 1, 2, 0, 0});
    base.upload(std::vector<unsigned>{2});
    const unsigned two = 2;
    count.upload(&two, 1);
    strix::cuda::core::shadow_probe<<<1, 256, (H + E) * sizeof(float), side>>>(
        v, misses, 2, hints.get(), Score{}, tiers.get(), base.get());
    STRIX_CUDA_CHECK(cudaStreamSynchronize(side));
    if (hints.download() != std::vector<unsigned>{~0U, 1U}) return 6;
    STRIX_CUDA_CHECK(cudaGraphExecDestroy(exec));
    STRIX_CUDA_CHECK(cudaGraphDestroy(graph));
    STRIX_CUDA_CHECK(cudaStreamDestroy(side));
}
