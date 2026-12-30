#pragma once

#include "strix/exec/shortcut_overlap_device.hpp"
#include <stdexcept>
#include "strix/hip/wgp_stream_mask_policy.hpp"

namespace strix::hip::core {

inline std::vector<std::uint32_t> shortcut_cu_mask(const WgpStreamMask& mask) {
    std::vector<std::uint32_t> bits;
    for (std::size_t w = 0; w < mask.words.size(); ++w) {
        for (unsigned i = 0; i < 32; ++i) {
            if (!(mask.words[w] & (1U << i))) continue;
            const auto word = 2 * w + i / 16;
            if (bits.size() <= word) bits.resize(word + 1);
            bits[word] |= 3U << (2 * (i % 16));
        }
    }
    return bits;
}

} // namespace strix::hip::core

#if defined(__HIPCC__)
#include "strix/hip/core/hw_queue_probe.hpp"
#include <hip/hip_ext.h>
#include "strix/profile/decline.hpp"
#include <iostream>
#include <cstdio>

namespace strix::hip::core {

struct ShortcutBackend {
    using Stream = hipStream_t;
    using Event = hipEvent_t;
    using Report = QueueConcurrencyReport;
    struct Options { bool mask_decode = false; };

    static bool create_stream(Stream& s, Options options) {
        if (options.mask_decode) {
            int device{};
            hipDeviceProp_t prop{};
            if (hipGetDevice(&device) != hipSuccess ||
                hipGetDeviceProperties(&prop, device) != hipSuccess ||
                prop.multiProcessorCount <= 0) return false;
            const auto bits = shortcut_cu_mask(plan_wgp_stream_mask(
                prop.gcnArchName, static_cast<unsigned>(prop.multiProcessorCount), StreamPhase::decode));
            if (bits.empty()) return false;
            return hipExtStreamCreateWithCUMask(&s, static_cast<std::uint32_t>(bits.size()),
                                                bits.data()) == hipSuccess;
        }
        return hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess;
    }
    static bool allocate(void*& p, std::size_t bytes) { return hipMalloc(&p, bytes) == hipSuccess; }
    static bool create_event(Event& e) {
        return hipEventCreateWithFlags(&e, hipEventDisableTiming) == hipSuccess;
    }
    static void record(Stream s, Event e) {
        const auto err = hipEventRecord(e, s);
        if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
    }
    static void wait(Stream s, Event e) {
        const auto err = hipStreamWaitEvent(s, e, 0);
        if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
    }
    static void drain(Stream s) { (void)hipStreamSynchronize(s); }
    static void destroy_event(Event e) { (void)hipEventDestroy(e); }
    static void destroy_stream(Stream s) { (void)hipStreamDestroy(s); }
    static void release(void* p) { (void)hipFree(p); }

    static Report hw_queue_probe(Stream main, Stream side, exec::ShortcutScratch) {
        auto report = probe_streams_concurrent(main, side);
        if (!report.ok() || !report.concurrent) {
            strix::profile::record_decline({"shortcut-overlap", "concurrent", "serial",
                strix::profile::DeclineOrigin::backend, "wall_clock64", report.summary()}, std::cerr);
            std::fprintf(stderr, "shortcut overlap declined, using serial decode (wall_clock64): %s\n",
                         report.summary().c_str());
        }
        return report;
    }
};

template<class SideArena>
using ShortcutOverlapHip = exec::ShortcutOverlapDevice<ShortcutBackend, SideArena>;

} // namespace strix::hip::core
#endif
