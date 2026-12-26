#pragma once
#include "strix/moe/ready_subsets.hpp"
#include <atomic>
#include <hip/hip_runtime.h>

namespace strix::hip::core {
class SubsetStreamer {
    static void check(hipError_t status) {
        if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
    }
    struct Buffer {
        unsigned char *host{}, *device{};
        hipEvent_t consumed{};
        ~Buffer() {
            if (consumed) (void)hipEventDestroy(consumed);
            if (host) (void)hipHostFree(host);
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
            check(hipHostMalloc(reinterpret_cast<void**>(&b.host), bytes, hipHostMallocMapped | hipHostMallocCoherent));
            check(hipHostGetDevicePointer(reinterpret_cast<void**>(&b.device), b.host, 0));
            check(hipEventCreateWithFlags(&b.consumed, hipEventDisableTiming));
        }
    }
    template<class Launch, class Hits>
    void run(const moe::SubsetSource& source, const unsigned* ids, const std::vector<unsigned>& jobs,
             hipStream_t compute, Launch launch, Hits hits) {
        using Stage = ts::SubsetStage;
        try {
            runner.run(jobs, bytes, gu_bytes, [&](unsigned i, unsigned group, Stage stage, std::uint64_t expected) {
                auto n = moe::read_subset(source, ids[group], buffers[i].host,
                                          stage == Stage::GU_READY ? gu : down, expected);
                std::atomic_thread_fence(std::memory_order_release);
                return n;
            }, [&](unsigned group, const ts::SubsetLease& lease) {
                auto& b = buffers[lease.slot];
                const bool first = lease.stage == Stage::GU_READY;
                launch(group, b.device, first);
                if (!first) check(hipEventRecord(b.consumed, compute));
            }, [&](unsigned i) {
                const auto status = hipEventQuery(buffers[i].consumed);
                if (status == hipErrorNotReady) return false;
                check(status);
                return true;
            }, hits);
        } catch (...) {
            (void)hipStreamSynchronize(compute);
            throw;
        }
    }
};
} // namespace strix::hip::core
