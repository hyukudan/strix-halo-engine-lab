#pragma once

#include "strix/cuda/core/rot_lut275.hpp"
#include "strix/cuda/core/rot_lut325.hpp"
#include "strix/weight/hybrid_rot_lut_routed.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace strix::cuda::core {

// Resident banks or explicit eager staging of the selected slots. The caller supplies its accounted buffer type and
// owns the ordered combine, including any shared experts and residuals.
template<template<class> class Buffer>
class RoutedPairs {
    using ByteBuffer = Buffer<std::uint8_t>;
    struct Bank {
        ByteBuffer gate, up, down;
        bool narrow = false, down_narrow = false;
    };
    std::vector<Bank> banks_;
    // Staging borrows the admitted overlay. The caller retains it for the lifetime of the banks.
    const weight::hybrid_rot_lut::Overlay* source_ = nullptr;
    weight::hybrid_rot_lut::RoutedPlan plan_;
    std::vector<unsigned> layer_bank_;
    Buffer<std::uint32_t> row_index_, slot_ids_;
    Buffer<std::int8_t> codes_;
    Buffer<float> scales_, activated_;
    unsigned hidden_, inter_, experts_, k_, capacity_;
    std::uint64_t bytes_ = 0;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    template<class Tiles>
    static void upload(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::AdmittedSite& site,
                       ByteBuffer& bank, unsigned expert, unsigned experts) {
        Tiles matrix;
        if (const auto status = overlay.bind_tiles(site, matrix); !status) throw std::runtime_error(status.detail);
        const auto size = matrix.tiles.size();
        if (!size || size * experts != bank.size()) throw std::runtime_error("routed matrix shape mismatch");
        // The metadata nibble encodes the bank geometry, including its expert count.
        auto shape = matrix.shape;
        shape.experts = experts;
        std::vector<std::uint8_t> member(size);
        if constexpr (std::is_same_v<Tiles, weight::rot_lut::PackTiles275>)
            ::strix::core::rot_lut275::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, member);
        else ::strix::core::rot_lut325::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, member);
        check(cudaMemcpy(bank.get() + expert * size, member.data(), size, cudaMemcpyHostToDevice));
    }

    void load_slot(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::RoutedPlan& plan,
                   Bank& bank, unsigned layer, unsigned expert, unsigned slot) {
        ByteBuffer* parts[]{&bank.gate, &bank.up, &bank.down};
        for (unsigned m = 0; m < 3; ++m) {
            const auto& site = *plan.layers.at(layer).at(std::size_t{expert} * 3 + m);
            if (site.bits == weight::hybrid_rot_lut::kRouted275Bits)
                upload<weight::rot_lut::PackTiles275>(overlay, site, *parts[m], slot, experts_);
            else upload<weight::rot_lut::PackTiles>(overlay, site, *parts[m], slot, experts_);
        }
    }

    template<class Walk, class Down>
    void walk(const Bank& bank, const float* input, unsigned rows, const std::uint32_t* ids, float* raw,
              float limit, cudaStream_t stream) {
        const unsigned pairs = rows * k_;
        const auto stage = [&](auto& op, const float* x, unsigned count) {
            const auto size = std::size_t{count} * op.shape.columns;
            ::strix::core::rot_lut325::StageA8Launch a{count, op.shape.columns, {x, size},
                                                       {codes_.get(), size}, {scales_.get(), size / 64}};
            check(rot_lut325::stage_a8(a, stream));
            op.input_rows = count;
            op.codes = a.codes;
            op.steps = a.steps;
            op.pairs.experts = ids;
            op.pairs.groups = op.pairs.pairs = pairs;
        };
        Walk gu{};
        Down down{};
        gu.shape = {inter_, hidden_, experts_};
        gu.tiles[0] = {bank.gate.get(), bank.gate.size()};
        gu.tiles[1] = {bank.up.get(), bank.up.size()};
        gu.pairs.rows = row_index_.get();
        gu.out = {activated_.get(), std::size_t{pairs} * inter_};
        stage(gu, input, rows);
        if constexpr (std::is_same_v<Walk, ::strix::core::rot_lut275::WalkA8Launch>)
            check(rot_lut275::swiglu_clamped_a8(gu, limit, stream));
        else check(rot_lut325::swiglu_clamped_a8(gu, limit, stream));
        down.shape = {hidden_, inter_, experts_};
        down.tiles[0] = {bank.down.get(), bank.down.size()};
        down.pairs.pair_inputs = true;
        down.out = {raw, std::size_t{pairs} * hidden_};
        stage(down, activated_.get(), pairs);
        if constexpr (std::is_same_v<Down, ::strix::core::rot_lut275::WalkA8Launch>)
            check(rot_lut275::project_a8(down, stream));
        else check(rot_lut325::project_a8(down, stream));
    }

public:
    RoutedPairs(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::RoutedPlan& plan,
                unsigned layers, unsigned hidden, unsigned inter, unsigned experts, unsigned top_k,
                unsigned capacity, std::uint64_t budget, bool stream_selected = false)
        : hidden_(hidden), inter_(inter), experts_(experts), k_(top_k), capacity_(capacity) {
        namespace hy = weight::hybrid_rot_lut;
        if (!layers || !capacity || !k_ || k_ > experts || capacity > 65535 / k_ || plan.replaced != layers ||
            !plan.declines.empty() || !overlay.on() || overlay.routed_bound() != std::size_t{layers} * experts * 3)
            throw std::invalid_argument("resident routed pack requires complete gate/up/down banks for every layer");
        const auto pairs = std::size_t{capacity} * k_;
        const auto count = std::max(std::size_t{capacity} * hidden, pairs * inter);
        bytes_ = pairs * (sizeof(std::uint32_t) + inter * sizeof(float)) + count + count / 64 * sizeof(float);
        if (stream_selected) {
            source_ = &overlay;
            plan_ = plan;
            experts_ = static_cast<unsigned>(pairs);
            bytes_ += pairs * sizeof(std::uint32_t);
        }
        const auto matrix_bytes = [&](unsigned bits) {
            if (bits == hy::kRouted275Bits) return ::strix::core::rot_lut275::Shape{inter, hidden, experts_}.bytes();
            if (bits == hy::kRoutedBits) return ::strix::core::rot_lut325::Shape{inter, hidden, experts_}.bytes();
            throw std::invalid_argument("unsupported routed pair width");
        };
        for (unsigned l = 0; l < layers; ++l) {
            if (!plan.replaces(l) || plan.layers[l].size() != std::size_t{experts} * 3)
                throw std::invalid_argument("missing routed layer");
            const auto gu = matrix_bytes(plan.gate_up_width(l)), down = matrix_bytes(plan.down_width(l));
            const bool narrow = plan.gate_up_width(l) == hy::kRouted275Bits;
            const bool down_narrow = plan.down_width(l) == hy::kRouted275Bits;
            unsigned index = 0;
            if (stream_selected)
                while (index < banks_.size() && (banks_[index].narrow != narrow || banks_[index].down_narrow != down_narrow))
                    ++index;
            else index = static_cast<unsigned>(banks_.size());
            layer_bank_.push_back(index);
            if (index < banks_.size()) continue;
            if (!gu || !down || bytes_ > budget || down > budget - bytes_ || gu > (budget - bytes_ - down) / 2)
                throw std::runtime_error("routed pack exceeds device budget or has invalid geometry");
            bytes_ += 2 * gu + down;
            auto& bank = banks_.emplace_back();
            bank.narrow = narrow;
            bank.down_narrow = down_narrow;
        }
        for (unsigned l = 0; l < layers; ++l) {
            auto& bank = banks_[layer_bank_[l]];
            if (bank.gate.size()) continue;
            bank.gate.resize(matrix_bytes(plan.gate_up_width(l)));
            bank.up.resize(bank.gate.size());
            bank.down.resize(matrix_bytes(plan.down_width(l)));
            if (!stream_selected)
                for (unsigned e = 0; e < experts; ++e) load_slot(overlay, plan, bank, l, e, e);
        }
        if (stream_selected) {
            std::vector<std::uint32_t> slots(pairs);
            for (unsigned i = 0; i < pairs; ++i) slots[i] = i;
            slot_ids_.resize(pairs);
            check(cudaMemcpy(slot_ids_.get(), slots.data(), pairs * sizeof(unsigned), cudaMemcpyHostToDevice));
        }
        activated_.resize(pairs * inter);
        codes_.resize(count);
        scales_.resize(count / 64);
        std::vector<std::uint32_t> indices(pairs);
        for (unsigned i = 0; i < pairs; ++i) indices[i] = i / k_;
        row_index_.resize(pairs);
        check(cudaMemcpy(row_index_.get(), indices.data(), pairs * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
        check(cudaStreamSynchronize(nullptr));
    }

    std::uint64_t bytes() const noexcept { return bytes_; }
    void enqueue(unsigned layer, const float* input, unsigned rows, const std::uint32_t* ids, float* raw,
                 float limit, cudaStream_t stream) {
        if (!input || !rows || rows > capacity_) throw std::invalid_argument("routed input");
        auto& b = banks_.at(layer_bank_.at(layer));
        if (source_) {
            // Finish the previous walk before reusing its slots. Keep router order, including duplicates.
            std::vector<std::uint32_t> selected(rows * k_);
            check(cudaMemcpyAsync(selected.data(), ids, selected.size() * sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            for (unsigned i = 0; i < selected.size(); ++i) load_slot(*source_, plan_, b, layer, selected[i], i);
            check(cudaStreamSynchronize(nullptr));
            ids = slot_ids_.get();
        }
        using Narrow = ::strix::core::rot_lut275::WalkA8Launch;
        using Wide = ::strix::core::rot_lut325::WalkA8Launch;
        if (b.narrow) {
            if (b.down_narrow) walk<Narrow, Narrow>(b, input, rows, ids, raw, limit, stream);
            else walk<Narrow, Wide>(b, input, rows, ids, raw, limit, stream);
        } else {
            if (b.down_narrow) walk<Wide, Narrow>(b, input, rows, ids, raw, limit, stream);
            else walk<Wide, Wide>(b, input, rows, ids, raw, limit, stream);
        }
    }
};

}  // namespace strix::cuda::core
