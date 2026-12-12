#pragma once

#include <cstdint>
#include <memory>

namespace strix::intel {

// Optional, host-side accounting for one externally serialized reference.
// Counts accepted commands and logical payload bytes. Wait time includes host
// overhead and is not a device kernel timer.
struct ReferenceStats {
    std::uint64_t operators = 0, uploads = 0, downloads = 0, kernels = 0;
    std::uint64_t upload_bytes = 0, download_bytes = 0;
    std::uint64_t waits = 0, wait_ns = 0, async_errors = 0, failed_waits = 0;
    std::uint64_t allocations = 0, releases = 0, allocation_failures = 0;
    std::uint64_t live_bytes = 0, peak_bytes = 0, quarantined_bytes = 0;
};

struct ReferenceOptions {
    // Keep the per-command control until the native schedule is qualified.
    bool batch_submissions = false;
    std::shared_ptr<ReferenceStats> stats;
};

} // namespace strix::intel
