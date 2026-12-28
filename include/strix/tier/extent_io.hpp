#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <system_error>
#include <vector>

namespace strix::tier {
inline constexpr std::size_t extent_page = 4096;
struct ExtentSlice {
    std::uint64_t extent_id, extent_offset;
    std::size_t offset, length; // relative to extent_offset
};
ExtentSlice map_block(std::uint64_t id, std::size_t record_bytes);

struct ExtentRange {
    std::uint64_t offset, length;
};
struct ExtentPlan {
    std::vector<ExtentRange> reads;
    std::uint64_t logical_bytes = 0, physical_bytes = 0;
};
// Logical bytes count unique blocks. Mandatory page rounding can exceed the
// cap; only bridge gaps when the merged read fits the cap on useful bytes.
ExtentPlan plan_extents(std::span<const std::uint64_t> ids, std::size_t record_bytes,
                        double max_read_amplification = 1.0);

struct ExtentTopology {
    bool uma_zero_copy_stage, enable_host_l2;
    static constexpr ExtentTopology for_device(bool uma) { return {uma, !uma}; }
};
enum class SlabState { FREE, IO_ACTIVE, READY, GPU_COPY_ACTIVE };
struct ExtentTicket {
    std::size_t slot;
    std::uint32_t generation;
    std::uint64_t serial;
    bool operator==(const ExtentTicket &) const = default;
};
struct ExtentStats {
    bool direct_requested = false, direct = false, uring = false, pinned = false;
    std::error_code direct_fallback, uring_fallback, pin_fallback;
    std::uint64_t read_bytes = 0, written_bytes = 0, failed = 0, cancelled = 0;
};

// Single scheduling thread. Two page-locked slabs. Drain every submission
// with wait(), even after cancel(). Finish GPU copies before destruction.
// Writes snapshot the input at submission. Cancellation discards publication,
// never rolls back a write. Serialize conflicting file accesses at the caller.
class ExtentIo {
  public:
    ExtentIo(const std::filesystem::path &, std::size_t slab_bytes, bool direct = true, bool read_only = false);
    ~ExtentIo();
    ExtentIo(const ExtentIo &) = delete;
    ExtentIo &operator=(const ExtentIo &) = delete;
    ExtentTicket read(ExtentRange, std::uint32_t generation);
    ExtentTicket write(std::uint64_t offset, std::span<const std::byte>, std::uint32_t generation);
    void cancel(std::uint32_t generation);
    bool wait(ExtentTicket); // false if cancelled, throws on I/O failure
    std::span<const std::byte> begin_copy(ExtentTicket);
    void finish_copy(ExtentTicket);
    SlabState state(std::size_t slot) const;
    ExtentStats stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace strix::tier
