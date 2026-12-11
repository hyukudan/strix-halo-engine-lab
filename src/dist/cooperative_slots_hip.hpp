#pragma once

#include "moe_core/grouped_dispatch.hpp"
#include "strix/device/runtime.hpp"
#include "strix/dist/cooperative_slots.hpp"
#include "strix/hip_check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>

namespace strix::dist::coop {
namespace grouped_dispatch = moe_core::grouped_dispatch;
namespace grouped_rows = moe_core::grouped_rows;

// R1, native grouped BF16. Keep the FP32 down rows in the group's workspace
// until both halves are present. Only the owner runs the weighted combine.
template<class Config>
class CooperativeSlots final : public SlotHook {
    static constexpr unsigned k = Config::top_k, part_slots = k / 2U, width = Config::hidden;
    static_assert(k > 0 && k % 2U == 0 && width >= 2U * Config::intermediate);
    static_assert(std::is_same_v<typename Config::Combine, grouped_dispatch::Bf16Combine>);
    struct Part : Config {
        static constexpr unsigned top_k = part_slots;
        struct Combine {
            static hipError_t launch(const grouped_rows::CombineArgs&, hipStream_t) { return hipSuccess; }
        };
    };
    using Tile = grouped_dispatch::TileRows;
    using Bank = std::function<std::span<const grouped_dispatch::ExpertWeights>(unsigned)>;
    using Backend = grouped_dispatch::HipBackend;
    template<class T> using Buffer = device::native::Buffer<T>;
    struct Job {
        unsigned layer{};
        std::array<unsigned, part_slots> experts{};
        std::array<float, width> hidden{};
    };
    Transport* link_;
    Bank bank_;
    Job job_{};
    std::array<float, part_slots * width> returned_{};
    Buffer<float> input_{width}, unused_output_{width}, down_{k * width}, scales_{k};
    Buffer<std::uint16_t> bf16_{part_slots * width};
    Buffer<unsigned> rows_{part_slots}, order_{k};
    Buffer<Tile> gate_tiles_{part_slots}, down_tiles_{part_slots};

    void project(unsigned layer, const std::array<unsigned, part_slots>& experts, const float* input, hipStream_t stream) {
        namespace gd = grouped_dispatch;
        if (layer >= Config::layers || !std::is_sorted(experts.begin(), experts.end()) ||
            experts.back() >= Config::experts || std::adjacent_find(experts.begin(), experts.end()) != experts.end())
            throw std::invalid_argument("invalid cooperative expert bank or slots");
        gd::Workspace work{bf16_.span(), down_.span().first(part_slots * width)};
        const std::array<float, part_slots> unused{};
        const auto plan = gd::prepare<Part, Backend>(layer, 1U, experts, unused, bank_(layer), work);
        // R1 has one row per selected expert. Every assignment reads token row zero.
        if (plan.gate_up.size() != part_slots || plan.down.size() != part_slots)
            throw std::logic_error("cooperative expert tile count");
        hip_check(hipMemsetAsync(rows_.data(), 0, rows_.span().size_bytes(), stream));
        hip_check(hipMemcpyAsync(gate_tiles_.data(), plan.gate_up.data(), part_slots * sizeof(Tile), hipMemcpyHostToDevice, stream));
        hip_check(hipMemcpyAsync(down_tiles_.data(), plan.down.data(), part_slots * sizeof(Tile), hipMemcpyHostToDevice, stream));
        const gd::DevicePlan device_plan{layer, 1U, rows_.span(), rows_.span(), scales_.span().first(part_slots),
                                         gate_tiles_.span(), down_tiles_.span()};
        // The plan's host descriptors must outlive the stream copies.
        hip_check(hipStreamSynchronize(stream), "publish expert tiles");
        hip_check(gd::enqueue<Part, Backend>(device_plan, {input, width}, unused_output_.span(), work, stream),
                  "cooperative grouped projections");
    }

public:
    CooperativeSlots(Transport& link, Bank bank) : link_(&link), bank_(std::move(bank)) {
        if (!link.verifies_delivery()) throw std::invalid_argument("unchecked expert link");
    }
    std::uint64_t visits = 0;
    bool dispatch(unsigned layer, const float* input, const unsigned* ids, const float* weights,
                  const unsigned* status, float* output, void* queue) override {
        if (!link_) return false;
        auto stream = static_cast<hipStream_t>(queue);
        std::array<unsigned, k> selected{};
        std::array<float, k> factors{};
        unsigned bad{};
        hip_check(hipMemcpyAsync(&bad, status, sizeof(bad), hipMemcpyDeviceToHost, stream));
        hip_check(hipMemcpyAsync(selected.data(), ids, sizeof(selected), hipMemcpyDeviceToHost, stream));
        hip_check(hipMemcpyAsync(factors.data(), weights, sizeof(factors), hipMemcpyDeviceToHost, stream));
        hip_check(hipMemcpyAsync(job_.hidden.data(), input, sizeof(job_.hidden), hipMemcpyDeviceToHost, stream));
        hip_check(hipStreamSynchronize(stream), "publish expert route");
        if (bad)
            throw std::runtime_error("invalid cooperative expert route");
        const auto layout = grouped_slots(Config::experts, selected, factors);
        job_.layer = layer;
        job_.experts = layout.banks[1];
        hip_check(hipMemcpyAsync(order_.data(), layout.order.data(), sizeof(layout.order), hipMemcpyHostToDevice, stream));
        hip_check(hipMemcpyAsync(scales_.data(), layout.scales.data(), sizeof(layout.scales), hipMemcpyHostToDevice, stream));
        project(layer, layout.banks[0], input, stream);
        try {
            link_->send(std::as_bytes(std::span(&job_, 1)));
            link_->receive(std::as_writable_bytes(std::span(returned_)));
        } catch (const std::exception&) {
            auto* lost = link_;
            link_ = nullptr;
            try { lost->abort("expert link lost"); } catch (...) {}
            return false; // original input, ids and route weights remain live
        }
        hip_check(hipMemcpyAsync(down_.data() + part_slots * width, returned_.data(), sizeof(returned_),
                                 hipMemcpyHostToDevice, stream));
        hip_check(grouped_rows::combine({down_.data(), width, order_.data(), scales_.data(), 1U, k, width,
                                         output, width}, stream), "cooperative ordered combine");
        ++visits;
        return true;
    }

    void serve(hipStream_t stream) {
        for (;;) {
            link_->receive(std::as_writable_bytes(std::span(&job_, 1)));
            if (job_.layer == Config::layers) return;
            hip_check(hipMemcpyAsync(input_.data(), job_.hidden.data(), sizeof(job_.hidden), hipMemcpyHostToDevice, stream));
            project(job_.layer, job_.experts, input_.data(), stream);
            hip_check(hipMemcpyAsync(returned_.data(), down_.data(), sizeof(returned_), hipMemcpyDeviceToHost, stream));
            hip_check(hipStreamSynchronize(stream), "publish expert slots");
            link_->send(std::as_bytes(std::span(returned_)));
        }
    }
    void stop() {
        job_.layer = Config::layers;
        if (link_) link_->send(std::as_bytes(std::span(&job_, 1)));
    }
};

} // namespace strix::dist::coop
