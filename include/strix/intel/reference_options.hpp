#pragma once

#include "strix/device/gate.hpp"

#include <cstdint>
#include <memory>

namespace strix::intel {

struct ReferenceTiming {
    std::uint64_t calls = 0, host_ns = 0;
};

// Optional, host-side accounting for one externally serialized reference.
// Counts accepted commands and logical payload bytes. Wait time includes host
// overhead and is not a device kernel timer.
struct ReferenceStats {
    std::uint64_t operators = 0, uploads = 0, downloads = 0, kernels = 0;
    std::uint64_t upload_bytes = 0, download_bytes = 0;
    std::uint64_t waits = 0, wait_ns = 0, async_errors = 0, failed_waits = 0;
    std::uint64_t allocations = 0, releases = 0, allocation_failures = 0;
    std::uint64_t live_bytes = 0, peak_bytes = 0, quarantined_bytes = 0;
    std::uint64_t image_bytes = 0, image_hits = 0, staged_row_bytes = 0, fp32_weight_bytes = 0;
    std::uint64_t selected_expert_bytes = 0; // subset of fp32_weight_bytes
    std::uint64_t peak_image_bytes = 0, scratch_hits = 0, scratch_bytes = 0;
    ReferenceTiming gather, q8_linear, f32_linear, route, rms_norm, rope, attention;
};

struct ReferenceOptions {
    // Keep the per-command control until the native schedule is qualified.
    bool batch_submissions = false;
    bool reuse_scratch = false;
    // Zero retains whole-image gathers. A positive limit permits packed-row
    // uploads on misses above the limit or under device memory pressure.
    std::uint64_t gather_image_limit = 0;
    // Optional additional ceiling on live device allocations, including images.
    std::uint64_t device_bytes = 0;
    std::shared_ptr<ReferenceStats> stats;
    bool print_stats = false;
    // Applied by the shared start gate to the runtime's visible devices.
    device::CommandLine selection;
};

// Both model adapters resolve the same defaults when opening a reference.
[[nodiscard]] ReferenceOptions reference_options(device::CommandLine selection = {});

} // namespace strix::intel
