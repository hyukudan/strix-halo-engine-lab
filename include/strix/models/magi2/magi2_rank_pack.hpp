#pragma once

#include "strix/cuda/core/packed_sweep.hpp"
#include "strix/models/magi2/magi2_sweep_scheduler.hpp"

namespace strix::magi2 {
// Alternative to scanning the full source checkpoint. The pack producer
// supplies the local head interval and exact replicated bytes in the plan.
// Length checks establish storage admission only, not tensor integrity.
class RankPack {
    RankShard shard_;
    cuda::core::PositionedFile experts_, fixed_;
public:
    RankPack(const uma::Plan& plan, Bytes rank, Bytes first_head, Bytes head_count,
             const std::filesystem::path& experts, const std::filesystem::path& fixed,
             Bytes disk_budget)
        : shard_(admit_shard(plan, rank, first_head, head_count, std::filesystem::file_size(experts),
                            std::filesystem::file_size(fixed), disk_budget)),
          experts_(experts), fixed_(fixed) {}

    RankPack(const RankPack&) = delete;
    RankPack& operator=(const RankPack&) = delete;
    const auto& fixed() const { return fixed_; }

#ifdef STRIX_CUDA_STAGED_UPLOAD_HAS_RUNTIME
    // Caller owns the dedicated ring, pinned weights and two device banks.
    // Bind pinned keys in schedule order and cold keys in cold(layer) order.
    // Keep all resources alive and stationary through destruction of the run.
    exec::LayerSweep prepare(const SweepScheduler& schedule, int device,
                             Bytes reserve, Bytes workspace, Bytes ring_budget,
                             cuda::core::PinnedUploadRing& ring, std::span<std::byte> resident,
                             std::array<std::span<std::byte>, 2> banks) const & {
        schedule.admit_staging(reserve, workspace, ring_budget);
        for (auto bank : banks)
            if (bank.size() < schedule.bank_bytes_required())
                throw std::invalid_argument("short MAGI-2 sweep bank");
        const auto overlaps = [](auto a, auto b) {
            if (a.empty() || b.empty()) return false;
            const auto x = reinterpret_cast<std::uintptr_t>(a.data());
            const auto y = reinterpret_cast<std::uintptr_t>(b.data());
            return x < y ? y - x < a.size() : x - y < b.size();
        };
        if (overlaps(banks[0], banks[1]) || overlaps(resident, banks[0]) || overlaps(resident, banks[1]))
            throw std::invalid_argument("overlapping MAGI-2 sweep storage");
        auto offset = [shard = shard_](Bytes key) { return shard.offset(key); };
        if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("rank device selection failed");
        cuda::core::upload_records(ring, experts_, schedule.pinned(), offset, slot_bytes, resident, {});
        return schedule.run(cuda::core::packed_sweep_upload(device, ring, experts_, offset, slot_bytes, banks));
    }
#endif
};
} // namespace strix::magi2
