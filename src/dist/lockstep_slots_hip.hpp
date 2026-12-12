#pragma once
#include "dist/cooperative_slots_hip.hpp"
#include "moe_core/lockstep_ep_hip.hpp"
#include "strix/dist/lockstep_link_hip.hpp"

namespace strix::dist::lockstep {
namespace ep = moe_core::lockstep_ep;

// Eager one-stream binding. The ordinal, not the physical layer, ends
// the chain in a looped model. No host read of the tile count or cut.
template<class Config>
class LockstepSlots final : public coop::SlotHook {
    using Projection = coop::SlotProjection<Config>;
    static constexpr unsigned k = Config::top_k, width = Config::hidden, experts = Config::experts;
    static constexpr unsigned max_rows = coop::max_rows;
    using Args = moe_core::device_grouped::Args;
    LockstepLink& link_;
    WireMode mode_;
    unsigned depth_;
    typename Projection::Work work_;
    coop::SlotBuffer<coop::gd::ExpertWeights> matrices_{Config::layers * experts};
    std::array<coop::gd::SparsePretile, Config::layers> images_{};
    coop::SlotBuffer<unsigned> map_{max_rows * k};
    coop::SlotBuffer<unsigned> tx_, rx_;
    std::uint64_t visits_ = 0;

    template<class T>
    void reduce(Args a, float* output, std::size_t bytes, std::size_t next, Tag tag, hipStream_t stream) {
        const auto rank = link_.rank();
        auto* tx = reinterpret_cast<T*>(tx_.data());
        auto* rx = reinterpret_cast<T*>(rx_.data());
        const auto n = static_cast<unsigned>(bytes / sizeof(T));
        ep::pack_lockstep_reduce_kernel<T><<<(n + 255U) / 256U, 256, 0, stream>>>(a, map_.data(), rank, tx, n);
        hip_check(hipGetLastError());
        link_.exchange(stream, tx, rx, bytes, next, tag);
        ep::lockstep_combine_reduce_kernel<T, true><<<(n + 255U) / 256U, 256, 0, stream>>>(
            rank_part(0, rank, tx, rx), rank_part(1, rank, tx, rx), output, a.rows * width, a.out.failure);
    }

public:
    static constexpr std::size_t capacity(WireMode mode) { return wire_bytes(mode, max_rows, width, k); }
    LockstepSlots(LockstepLink& link, WireMode mode, unsigned visits, typename Projection::Bank bank,
                  typename Projection::Pretile pretile)
        : link_(link), mode_(mode), depth_(visits), tx_(capacity(mode) / 4U), rx_(capacity(mode) / 4U) {
        if (!depth_) throw std::invalid_argument("empty lockstep schedule");
        for (unsigned l = 0; l < Config::layers; ++l) {
            const auto weights = bank(l);
            if (weights.size() != experts) throw std::invalid_argument("invalid lockstep expert bank");
            images_[l] = pretile(l);
            hip_check(hipMemcpy(matrices_.data() + l * experts, weights.data(), weights.size_bytes(),
                                hipMemcpyHostToDevice));
        }
    }
    [[nodiscard]] std::uint64_t split_visits() const noexcept { return visits_; }
    [[nodiscard]] bool admits_rows(unsigned rows) const override { return rows && rows <= max_rows; }

    bool dispatch(unsigned layer, unsigned rows, const float* input, const unsigned* ids, const float* weights,
                  const unsigned* status, unsigned* failure, float* output, void* queue) override {
        if (!admits_rows(rows) || layer >= Config::layers || !input || !ids || !weights || !status || !failure || !output)
            throw std::invalid_argument("invalid lockstep visit");
        const auto stream = static_cast<hipStream_t>(queue);
        auto a = work_.args(rows, matrices_.data() + layer * experts, failure);
        a.ids = ids;
        a.weights = weights;
        a.route_status = status;
        const auto rank = link_.rank();
        auto* left = work_.local.data();
        ep::partition_lockstep_experts_kernel<max_rows, k, experts><<<1, 256, 0, stream>>>(
            a, input, rank, 0U, map_.data(), left);
        hip_check(hipGetLastError());
        work_.template project<true>(layer, a, images_[layer], stream);
        const auto bytes = wire_bytes(mode_, rows, width, k);
        const auto next = (visits_ + 1U) % depth_ ? bytes : head_bytes(rows);
        const Tag tag{static_cast<unsigned>(TagKind::raw_slots), layer, visits_};
        if (mode_ == WireMode::exact_slots) {
            const auto words = static_cast<unsigned>(bytes / 4U);
            auto* tx = tx_.data();
            auto* rx = rx_.data();
            ep::pack_lockstep_slots_kernel<<<(words + 255U) / 256U, 256, 0, stream>>>(a, rank, left, tx, words);
            hip_check(hipGetLastError());
            link_.exchange(stream, tx, rx, bytes, next, tag);
            const moe_core::grouped_rows::CombineArgs combine{work_.down.data(), width, work_.order.data(),
                work_.scales.data(), rows, k, width, output, width, failure};
            ep::lockstep_combine_exact_kernel<<<dim3((width + 255U) / 256U, rows), 256, 0, stream>>>(
                combine, {rank_part(0, rank, tx, rx), rank_part(1, rank, tx, rx), map_.data(), width}, left, failure);
        } else if (mode_ == WireMode::fast_fp32_reduce) {
            reduce<float>(a, output, bytes, next, tag, stream);
        } else {
            reduce<std::uint16_t>(a, output, bytes, next, tag, stream);
        }
        hip_check(hipGetLastError());
        ++visits_;
        return true;
    }
};
} // namespace strix::dist::lockstep
