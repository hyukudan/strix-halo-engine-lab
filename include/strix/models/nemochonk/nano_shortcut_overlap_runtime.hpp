#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/hip/core/shortcut_overlap_hip.cuh"
#elif defined(__CUDACC__)
#include "strix/cuda/core/shortcut_overlap_cuda.cuh"
#endif

#include "strix/exec/shortcut_overlap_device.hpp"
#include "strix/models/nemochonk/nano_shortcut_overlap_bind.hpp"

namespace strix::nemochonk::shortcut {

// One runner per main stream. Initialize once after scratch allocation and
// destroy before releasing main or its scratch, outside graph capture.
template<class Backend>
class BasicShortcutOverlapRunner {
    using Stream = typename Backend::Stream;
    using Scratch = exec::ShortcutScratch;
    Binding binding_{};
    exec::ShortcutOverlapDevice<Backend, SideArena> device_;
    Scratch main_x16_{};

public:
    // Layer callbacks can inherit these to use the device's event operations.
    struct EventOps {
        static void record(Stream s, typename Backend::Event e) { Backend::record(s, e); }
        static void wait(Stream s, typename Backend::Event e) { Backend::wait(s, e); }
    };

    [[nodiscard]] bool init(Stream main, Scratch mixer, Scratch main_x16) {
        if (!binding_.enabled || device_.ready() || !main || !Backend::outside_capture(main))
            return false;
        typename Backend::Options options{};
        // HIP computes the gfx1151 decode mask (16 of 20 WGPs) from the
        // current device. An unsupported mask declines before the pair probe.
        if constexpr (requires { options.mask_decode; }) options.mask_decode = true;
        if (!device_.init(main, mixer, main_x16, options)) return false;
        main_x16_ = main_x16;
        return true;
    }

    bool ready() const noexcept { return device_.ready(); }
    const auto& probe() const noexcept { return device_.probe(); }

    // Only false permits serial retry. A partial enqueue aborts the request.
    template<class Ops>
    [[nodiscard]] bool try_layer(unsigned layer, unsigned slots, unsigned tokens,
                                 const float* shortcut, Ops& ops) {
        if (!ready() || !Backend::outside_capture(device_.queue().main)) return false;
        try {
            return binding_.try_layer(layer, slots, tokens, device_.queue(), main_x16_,
                                      probe(), shortcut, ops);
        } catch (...) {
            device_.reset();
            throw;
        }
    }
};

#if defined(__HIPCC__)
struct NanoShortcutBackend : hip::core::ShortcutBackend {
    static bool outside_capture(Stream stream) {
        hipStreamCaptureStatus status{};
        return hipStreamIsCapturing(stream, &status) == hipSuccess &&
               status == hipStreamCaptureStatusNone;
    }
};
#elif defined(__CUDACC__)
struct NanoShortcutBackend : cuda::core::ShortcutBackend {
    static bool outside_capture(Stream stream) {
        cudaStreamCaptureStatus status{};
        return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
               status == cudaStreamCaptureStatusNone;
    }
};
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
using ShortcutOverlapRunner = BasicShortcutOverlapRunner<NanoShortcutBackend>;
#endif

} // namespace strix::nemochonk::shortcut
