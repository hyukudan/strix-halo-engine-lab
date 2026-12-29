#pragma once

#include <exception>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace strix::exec {
// Single dispatcher. The producer owns bank L%2 until acquire(L) joins it.
// Finish consuming L before acquiring L+1. A failed or cancelled run is terminal.
class LayerSweep {
    using Load = std::function<void(std::size_t, std::size_t, std::stop_token)>;
    Load load_;
    std::size_t layers_, next_{};
    std::exception_ptr failure_;
    std::jthread worker_;

public:
    LayerSweep(std::size_t layers, Load load) : load_(std::move(load)), layers_(layers) {
        if (!layers || !load_) throw std::invalid_argument("invalid layer sweep");
    }
    LayerSweep(const LayerSweep&) = delete;
    LayerSweep& operator=(const LayerSweep&) = delete;

    void start() {
        if (worker_.joinable() || next_ >= layers_ || failure_)
            throw std::logic_error("invalid sweep start");
        worker_ = std::jthread([this, layer = next_](std::stop_token stop) {
            try { load_(layer, layer % 2, stop); }
            catch (...) { failure_ = std::current_exception(); }
        });
    }
    void acquire(std::size_t layer) {
        if (!worker_.joinable() || layer != next_) throw std::logic_error("out of order sweep");
        worker_.join();
        if (failure_) std::rethrow_exception(failure_);
        if (++next_ < layers_) start();
    }
    void cancel() {
        if (worker_.joinable()) {
            worker_.request_stop();
            worker_.join();
        }
        next_ = layers_;
    }
};
} // namespace strix::exec
