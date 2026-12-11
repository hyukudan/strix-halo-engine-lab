#pragma once

#include "strix/dist/cooperative_decode.hpp"

#include <memory>

namespace strix::dist::coop {

// Only transport setup can decline to a local owner. A connected pair
// must still pass its engine hello before either rank starts a job.
[[nodiscard]] std::unique_ptr<Transport> open_helper_link(unsigned rank);

// Dense output is [rows, slice.count]. The binding owns weight layout,
// input type, stream and epilogue. All storage is reserved before decode.
class HipHead {
public:
    using Project = std::function<void(Slice, const void*, unsigned, float*, void*)>;
    HipHead(Transport* link, unsigned vocabulary, unsigned rows, std::size_t row_bytes, Project project);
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
