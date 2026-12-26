#include "../src/cuda/core/engram_rows.cuh"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#define CHECK(call) do { const auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); return 1; } } while (false)

int main() {
    using Word = std::uint64_t;
    Word *host, *mapped, *out;
    CHECK(cudaHostAlloc(&host, 5 * sizeof(Word), cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    CHECK(cudaMalloc(&out, 2 * sizeof(Word)));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 2; ++i) {
        CHECK(strix::engram::cuda::wait_engram(mapped + i, mapped + 2, stream));
        CHECK(cudaMemcpyAsync(out + i, mapped + 3 + i, sizeof(Word), cudaMemcpyDeviceToDevice, stream));
    }
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    host[0] = host[1] = 0;
    for (Word seq = 1; seq <= 16; ++seq) {
        host[2] = seq;
        host[3] = host[4] = 0;
        CHECK(cudaGraphLaunch(exec, stream));
        for (int i = 0; i < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            host[3 + i] = 2 * seq + static_cast<Word>(i);
            std::atomic_ref<Word>(host[i]).store(seq, std::memory_order_release);
        }
        CHECK(cudaStreamSynchronize(stream));
        Word got[2];
        CHECK(cudaMemcpy(got, out, sizeof(got), cudaMemcpyDeviceToHost));
        if (got[0] != host[3] || got[1] != host[4]) return 2;
    }
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(out));
    CHECK(cudaFreeHost(host));
}
