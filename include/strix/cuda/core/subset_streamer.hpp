#pragma once
#include "strix/moe/ready_subsets.hpp"
#include <cuda_runtime_api.h>

namespace strix::cuda::core {
class SubsetStreamer {
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    struct Buffer {
        unsigned char *host{}, *device{};
        cudaEvent_t gu{}, full{}, consumed{};
        cudaStream_t copy{};
        ~Buffer() {
            if (copy) cudaStreamSynchronize(copy);
            if (device) cudaFree(device);
            if (host) cudaFreeHost(host);
            for (auto e : {gu, full, consumed}) if (e) cudaEventDestroy(e);
            if (copy) cudaStreamDestroy(copy);
        }
    } buffers[2];
    moe::ReadySubsets runner;
    std::vector<moe::SubsetSpan> gu, down;
    std::uint64_t bytes{}, gu_bytes{};
public:
    SubsetStreamer(std::vector<moe::SubsetSpan> first, std::vector<moe::SubsetSpan> second)
        : gu(std::move(first)), down(std::move(second)) {
        for (auto span : gu) gu_bytes += span.bytes;
        bytes = gu_bytes;
        for (auto span : down) bytes += span.bytes;
        for (auto& b : buffers) {
            check(cudaStreamCreateWithFlags(&b.copy, cudaStreamNonBlocking));
            check(cudaMallocHost(&b.host, bytes));
            check(cudaMalloc(&b.device, bytes));
            for (auto e : {&b.gu, &b.full, &b.consumed})
                check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
    }
    template<class Launch, class Hits>
    void run(const moe::SubsetSource& source, const unsigned* ids, const std::vector<unsigned>& jobs,
             const unsigned char* const* pinned, cudaStream_t compute, Launch launch, Hits hits) {
        using Stage = ts::SubsetStage;
        try {
            runner.run(jobs, bytes, gu_bytes, [&](unsigned i, unsigned group, Stage stage, std::uint64_t expected) {
                if (pinned[ids[group]]) return expected;
                return moe::read_subset(source, ids[group], buffers[i].host,
                                        stage == Stage::GU_READY ? gu : down, expected);
            }, [&](unsigned group, const ts::SubsetLease& lease) {
                auto& b = buffers[lease.slot];
                const bool first = lease.stage == Stage::GU_READY;
                const auto* src = pinned[ids[group]] ? pinned[ids[group]] : b.host;
                for (auto [off, n] : first ? gu : down)
                    check(cudaMemcpyAsync(b.device+off, src+off, n, cudaMemcpyHostToDevice, b.copy));
                auto ready = first ? b.gu : b.full;
                check(cudaEventRecord(ready, b.copy));
                check(cudaStreamWaitEvent(compute, ready, 0));
                launch(group, b.device, first);
                if (!first) check(cudaEventRecord(b.consumed, compute));
            }, [&](unsigned i) {
                const auto status = cudaEventQuery(buffers[i].consumed);
                if (status == cudaErrorNotReady) return false;
                check(status);
                return true;
            }, hits);
        } catch (...) {
            for (auto& b : buffers) cudaStreamSynchronize(b.copy);
            cudaStreamSynchronize(compute);
            throw;
        }
    }
};
} // namespace strix::cuda::core
