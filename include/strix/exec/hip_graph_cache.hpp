#pragma once
#include "strix/hip_check.hpp"
#include <hip/hip_runtime.h>
#include <array>
#include <optional>

namespace strix::exec {
// Single owner, serialized submissions. The owner fences before reusing a
// slot and supplies the complete by-value launch arguments as the key.
template<class Key, std::size_t Capacity>
class GraphCache {
    struct Entry {
        std::optional<Key> key;
        hipGraphExec_t executable{};
        ~Entry() { if (executable) (void)hipGraphExecDestroy(executable); }
    };
    std::array<Entry, Capacity> entries_{};
public:
    GraphCache() = default;
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    template<class Submit>
    bool launch(std::size_t slot, const Key& key, hipStream_t stream, Submit submit) {
        auto& e = entries_.at(slot);
        const bool replay = e.key == key;
        if (!replay) {
            hipGraph_t graph{};
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin HIP segment");
            try {
                submit();
            } catch (...) {
                (void)hipStreamEndCapture(stream, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            const auto end = hipStreamEndCapture(stream, &graph);
            hipGraphExec_t next{};
            const auto status = end == hipSuccess ? hipGraphInstantiate(&next, graph, nullptr, nullptr, 0) : end;
            if (graph) (void)hipGraphDestroy(graph);
            hip_check(status, "instantiate HIP segment");
            if (e.executable) (void)hipGraphExecDestroy(e.executable);
            e.executable = next;
            e.key = key;
        }
        hip_check(hipGraphLaunch(e.executable, stream), "launch HIP segment");
        return replay;
    }
};
} // namespace strix::exec
