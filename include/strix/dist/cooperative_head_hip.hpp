#pragma once

#include "strix/dist/cooperative_channel_hip.hpp"
#include "strix/dist/cooperative_decode.hpp"
#include "strix/execution_memory.hpp"

#include <memory>

namespace strix::dist::coop {

// Dense output is [rows, slice.count]. The binding owns weight layout,
// input type, stream and epilogue. All storage is reserved before decode.
class HipHead {
public:
    using Project = std::function<void(Slice, const void*, unsigned, float*, void*)>;
    using Greedy = std::function<void(Slice, const void*, unsigned, ExecutionBufferAddress, void*)>;
    // Supply exactly one projection. Greedy emits slice-local 256-logit partials.
    HipHead(OpenedTransport& link, unsigned rank, unsigned vocabulary, unsigned rows,
            std::size_t row_bytes, Project project, Greedy greedy = {});
    ~HipHead();
    [[nodiscard]] Route select(const void* device_hidden, void* stream, std::span<Candidate> output,
                               Peer availability = Peer::idle);
    void serve(void* stream, const std::function<bool()>& available = {});
    void stop();

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace strix::dist::coop
