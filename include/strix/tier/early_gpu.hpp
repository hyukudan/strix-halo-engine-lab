#pragma once
#include "early_gate_up.hpp"
#include <stdexcept>

namespace strix::tier {
template<class Runtime>
class EarlyGpuSlot {
    int device{};
    typename Runtime::Event done{};
    static void check(int status) {
        if (status) throw std::runtime_error("early projection GPU operation");
    }
    void release() noexcept {
        if (weights) Runtime::release(weights);
        if (scratch) Runtime::release(scratch);
        if (done) Runtime::destroy(done);
        if (stream) Runtime::destroy(stream);
    }
public:
    typename Runtime::Stream stream{};
    void *weights{}, *scratch{};
    EarlyGpuSlot(const EarlyGpuSlot&) = delete;
    EarlyGpuSlot(size_t bytes, size_t work) {
        try {
            check(Runtime::device(&device));
            check(Runtime::create(&stream));
            check(Runtime::create(&done));
            check(Runtime::allocate(&weights, bytes));
            check(Runtime::allocate(&scratch, work));
            if (work >= 256) {
                static constexpr unsigned route[] = {0, 1, 1};
                check(Runtime::copy(scratch, route, sizeof(route), stream));
                check(Runtime::sync(stream));
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~EarlyGpuSlot() { release(); }

    void stage(const void* host, MatrixLayout m) {
        check(Runtime::select(device));
        auto copy = [&](size_t offset, size_t n) {
            check(Runtime::copy(static_cast<char*>(weights) + offset,
                                static_cast<const char*>(host) + offset, n, stream));
        };
        if (m.gate_up_contiguous_prefix()) copy(0, m.gate_bytes + m.up_bytes);
        else {
            copy(m.gate_offset, m.gate_bytes);
            copy(m.up_offset, m.up_bytes);
            if (const auto k = m.scale_bytes) {
                copy(m.codes(), k);
                copy(m.codes() + 2*k, k);
            }
        }
    }
    using Api = Runtime;
    // A one-entry route: expert, input row and output slot zero, begins
    // [0,1], counts [1,1]. Keep the payload aligned after this header.
    unsigned* single_route() {
        return static_cast<unsigned*>(scratch);
    }
    unsigned char* payload() { return static_cast<unsigned char*>(scratch) + 256; }
    void record() { check(Runtime::record(done, stream)); }
    // A failed synchronization cannot certify safe landing reuse.
    void wait() noexcept {
        if (Runtime::select(device) || Runtime::sync(done)) std::terminate();
    }
    void drain() noexcept {
        if (Runtime::select(device) || Runtime::sync(stream)) std::terminate();
    }
};
} // namespace strix::tier
