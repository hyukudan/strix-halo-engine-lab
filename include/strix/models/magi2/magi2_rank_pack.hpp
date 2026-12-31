#pragma once

#include "strix/cuda/core/packed_sweep.hpp"
#include "strix/models/magi2/magi2_sweep_scheduler.hpp"

namespace strix::magi2 {
// Full-head local layout repeats primary, primary, secondary by routed layer.
struct RankStripe {
    static_assert(moe_layers % 3 == 0 && slot_bytes % 4096 == 0);
    static constexpr Bytes secondary_bytes_total = expert_instances / 3 * slot_bytes;
    static constexpr bool secondary(Bytes key) { return key / experts_per_layer % 3 == 2; }
    static Bytes offset(Bytes key) {
        if (key >= expert_instances) throw std::out_of_range("invalid striped key");
        const auto layer = key / experts_per_layer;
        const auto local = secondary(key) ? layer / 3 : layer - layer / 3;
        return (local * experts_per_layer + key % experts_per_layer) * slot_bytes;
    }
};

// Alternative to scanning the full source checkpoint. The pack producer
// supplies the local head interval and exact replicated bytes in the plan.
// Length checks establish storage admission only, not tensor integrity.
class RankPack {
    RankShard shard_;
    cuda::core::PositionedFile experts_, fixed_, secondary_;
public:
    RankPack(const uma::Plan& plan, Bytes rank, Bytes first_head, Bytes head_count,
             const std::filesystem::path& experts, const std::filesystem::path& fixed,
             Bytes disk_budget)
        : shard_(admit_shard(plan, rank, first_head, head_count, std::filesystem::file_size(experts),
                            std::filesystem::file_size(fixed), disk_budget)),
          experts_(experts), fixed_(fixed) {}

    RankPack(const uma::Plan& plan, const std::filesystem::path& primary,
             const std::filesystem::path& secondary, const std::filesystem::path& fixed,
             Bytes disk_budget)
        : shard_(admit_shard(plan, 0, 0, router_heads, expert_instances * slot_bytes,
                            std::filesystem::file_size(fixed), disk_budget)),
          experts_(primary), fixed_(fixed), secondary_(secondary) {
        if (std::filesystem::file_size(primary) != 2 * RankStripe::secondary_bytes_total ||
            std::filesystem::file_size(secondary) != RankStripe::secondary_bytes_total)
            throw std::invalid_argument("invalid MAGI-2 stripe lengths");
    }

    RankPack(const RankPack&) = delete;
    RankPack& operator=(const RankPack&) = delete;
    RankShard shard() const noexcept { return shard_; }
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
        if (secondary_.is_open()) {
            auto file = [this](Bytes key) -> const auto& {
                return RankStripe::secondary(key) ? secondary_ : experts_;
            };
            auto keys = schedule.pinned();
            if (keys.size() > resident.size() / slot_bytes)
                throw std::invalid_argument("short striped resident storage");
            while (!keys.empty()) {
                std::size_t n = 1;
                while (n < keys.size() && keys[n] / experts_per_layer == keys.front() / experts_per_layer) ++n;
                cuda::core::upload_records(ring, file(keys.front()), keys.first(n), RankStripe::offset,
                                           slot_bytes, resident.first(n * slot_bytes), {});
                keys = keys.subspan(n);
                resident = resident.subspan(n * slot_bytes);
            }
            return schedule.run([file, device, &ring, banks](auto keys_in_layer, Bytes bank, std::stop_token stop) {
                cuda::core::packed_sweep_upload(device, ring, file(keys_in_layer.front()), RankStripe::offset,
                                                slot_bytes, banks)(keys_in_layer, bank, stop);
            });
        }
        cuda::core::upload_records(ring, experts_, schedule.pinned(), offset, slot_bytes, resident, {});
        return schedule.run(cuda::core::packed_sweep_upload(device, ring, experts_, offset, slot_bytes, banks));
    }
#endif
};
} // namespace strix::magi2
