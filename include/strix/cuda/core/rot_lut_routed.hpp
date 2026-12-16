#pragma once

#include "strix/cuda/core/l2_policy.hpp"
#include "strix/cuda/core/rot_lut225.hpp"
#include "strix/cuda/core/rot_lut275.hpp"
#include "strix/cuda/core/rot_lut325.hpp"
#include "strix/cuda/core/staged_upload.hpp"
#include "strix/weight/hybrid_rot_lut_routed.hpp"

#include "strix/env_flags.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace strix::cuda::core {

// Only explicit tiled prefill can select the experimental integer tensor schedule.
inline bool routed_prefill_imma() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_ROTLUT_IMMA", false, EnvFlagMatch::exact);
    return enabled;
}

// Resident banks or explicit eager staging of the selected slots. The caller supplies its accounted buffer type and
// owns the ordered combine, including any shared experts and residuals.
//
// A replaced layer holds two independent pair widths (RoutedPlan::layer_widths): gate/up share one bank format (the
// fused SwiGLU reads both) and down has its own. Every admitted width (rot-lut325, rot-lut275, rot-lut225) dispatches
// to its own walk by an explicit width tag; a width without a walk here is refused at construction, never sized or
// read as another width's tiles.
template<template<class> class Buffer>
class RoutedPairs {
    using ByteBuffer = Buffer<std::uint8_t>;
    enum class Width : unsigned char { w325, w275, w225 };
    struct Bank {
        ByteBuffer gate, up, down;
        Width gate_up = Width::w325, down_width = Width::w325;
    };
    template<Width W>
    using Launch = std::conditional_t<W == Width::w275, ::strix::core::rot_lut275::WalkA8Launch,
                   std::conditional_t<W == Width::w225, ::strix::core::rot_lut225::WalkA8Launch,
                                      ::strix::core::rot_lut325::WalkA8Launch>>;
    template<Width W>
    using Tiles = std::conditional_t<W == Width::w275, weight::rot_lut::PackTiles275,
                  std::conditional_t<W == Width::w225, weight::rot_lut::PackTiles225, weight::rot_lut::PackTiles>>;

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

    static Width width_of(unsigned bits, unsigned layer) {
        namespace hy = weight::hybrid_rot_lut;
        if (bits == hy::kRoutedBits) return Width::w325;
        if (bits == hy::kRouted275Bits) return Width::w275;
        if (bits == hy::kRouted225Bits) return Width::w225;
        throw std::invalid_argument("resident routed pack: layer " + std::to_string(layer) + " has unsupported pair width " +
                                    std::to_string(bits));
    }
    // Bytes of one bank of `rows` x `columns` per expert at width w.
    static std::size_t bank_bytes(Width w, unsigned rows, unsigned columns, unsigned experts) {
        switch (w) {
            case Width::w275: return ::strix::core::rot_lut275::Shape{rows, columns, experts}.bytes();
            case Width::w225: return ::strix::core::rot_lut225::Shape{rows, columns, experts}.bytes();
            case Width::w325: break;
        }
        return ::strix::core::rot_lut325::Shape{rows, columns, experts}.bytes();
    }

    template<Width W>
    static std::size_t unpack_into(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::AdmittedSite& site,
                                   const ByteBuffer& bank, unsigned experts, std::span<std::uint8_t> staging) {
        Tiles<W> matrix;
        if (const auto status = overlay.bind_tiles(site, matrix); !status) throw std::runtime_error(status.detail);
        const auto size = matrix.tiles.size();
        if (!size || size * experts != bank.size() || size > staging.size())
            throw std::runtime_error("routed matrix shape mismatch");
        // The metadata nibble encodes the bank geometry, including its expert count.
        auto shape = matrix.shape;
        shape.experts = experts;
        const auto dst = staging.subspan(0U, size);
        if constexpr (W == Width::w275)
            ::strix::core::rot_lut275::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, dst);
        else if constexpr (W == Width::w225)
            ::strix::core::rot_lut225::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, dst);
        else ::strix::core::rot_lut325::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, dst);
        return size;
    }
    static std::size_t unpack_into(Width w, const weight::hybrid_rot_lut::Overlay& overlay,
                                   const weight::hybrid_rot_lut::AdmittedSite& site, const ByteBuffer& bank,
                                   unsigned experts, std::span<std::uint8_t> staging) {
        switch (w) {
            case Width::w275: return unpack_into<Width::w275>(overlay, site, bank, experts, staging);
            case Width::w225: return unpack_into<Width::w225>(overlay, site, bank, experts, staging);
            case Width::w325: break;
        }
        return unpack_into<Width::w325>(overlay, site, bank, experts, staging);
    }

    template<Width W>
    static void upload(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::AdmittedSite& site,
                       ByteBuffer& bank, unsigned expert, unsigned experts) {
        Tiles<W> matrix;
        if (const auto status = overlay.bind_tiles(site, matrix); !status) throw std::runtime_error(status.detail);
        const auto size = matrix.tiles.size();
        if (!size || size * experts != bank.size()) throw std::runtime_error("routed matrix shape mismatch");
        // The metadata nibble encodes the bank geometry, including its expert count.
        auto shape = matrix.shape;
        shape.experts = experts;
        std::vector<std::uint8_t> member(size);
        if constexpr (W == Width::w275)
            ::strix::core::rot_lut275::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, member);
        else if constexpr (W == Width::w225)
            ::strix::core::rot_lut225::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, member);
        else ::strix::core::rot_lut325::window(matrix.view(), 0, 0, shape.rows, 0, shape.groups(), shape, member);
        check(cudaMemcpy(bank.get() + expert * size, member.data(), size, cudaMemcpyHostToDevice));
    }
    static void upload(Width w, const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::AdmittedSite& site,
                       ByteBuffer& bank, unsigned expert, unsigned experts) {
        switch (w) {
            case Width::w275: return upload<Width::w275>(overlay, site, bank, expert, experts);
            case Width::w225: return upload<Width::w225>(overlay, site, bank, expert, experts);
            case Width::w325: break;
        }
        upload<Width::w325>(overlay, site, bank, expert, experts);
    }

    // Uploads one expert's gate/up/down into bank slot `slot` at the bank's declared widths.
    void load_slot(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::RoutedPlan& plan,
                   Bank& bank, unsigned layer, unsigned expert, unsigned slot) {
        ByteBuffer* parts[]{&bank.gate, &bank.up, &bank.down};
        for (unsigned m = 0; m < 3; ++m)
            upload(m == 2 ? bank.down_width : bank.gate_up, overlay, *plan.layers.at(layer).at(std::size_t{expert} * 3 + m),
                   *parts[m], slot, experts_);
    }

    template<class Walk>
    void stage(Walk& op, const float* x, unsigned count, const std::uint32_t* ids, unsigned pairs, cudaStream_t stream) {
        const auto size = std::size_t{count} * op.shape.columns;
        ::strix::core::rot_lut325::StageA8Launch a{count, op.shape.columns, {x, size},
                                                   {codes_.get(), size}, {scales_.get(), size / 64}};
        check(rot_lut325::stage_a8(a, stream));
        op.input_rows = count;
        op.codes = a.codes;
        op.steps = a.steps;
        op.pairs.experts = ids;
        op.pairs.groups = op.pairs.pairs = pairs;
    }

    template<Width W>
    void gate_up(const Bank& bank, const float* input, unsigned rows, const std::uint32_t* ids, float limit,
                 cudaStream_t stream) {
        const unsigned pairs = rows * k_;
        Launch<W> gu{};
        gu.shape = {inter_, hidden_, experts_};
        gu.tiles[0] = {bank.gate.get(), bank.gate.size()};
        gu.tiles[1] = {bank.up.get(), bank.up.size()};
        gu.pairs.rows = row_index_.get();
        gu.out = {activated_.get(), std::size_t{pairs} * inter_};
        stage(gu, input, rows, ids, pairs, stream);
        const auto l2_keep = l2::ScopedWindow::persisting(stream, codes_.get(), std::size_t{rows} * hidden_);
        if constexpr (W == Width::w275) check(rot_lut275::swiglu_clamped_a8(gu, limit, stream));
        else if constexpr (W == Width::w225) check(rot_lut225::swiglu_clamped_a8(gu, limit, stream));
        else check(rot_lut325::swiglu_clamped_a8(gu, limit, stream));
    }

    template<Width W>
    void down(const Bank& bank, unsigned rows, const std::uint32_t* ids, float* raw, cudaStream_t stream) {
        const unsigned pairs = rows * k_;
        Launch<W> op{};
        op.shape = {hidden_, inter_, experts_};
        op.tiles[0] = {bank.down.get(), bank.down.size()};
        op.pairs.pair_inputs = true;
        op.out = {raw, std::size_t{pairs} * hidden_};
        stage(op, activated_.get(), pairs, ids, pairs, stream);
        const auto l2_keep = l2::ScopedWindow::persisting(stream, codes_.get(), std::size_t{pairs} * inter_);
        if constexpr (W == Width::w275) check(rot_lut275::project_a8(op, stream));
        else if constexpr (W == Width::w225) check(rot_lut225::project_a8(op, stream));
        else check(rot_lut325::project_a8(op, stream));
    }

public:
    RoutedPairs(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::RoutedPlan& plan,
                unsigned layers, unsigned hidden, unsigned inter, unsigned experts, unsigned top_k,
                unsigned capacity, std::uint64_t budget, bool stream_selected = false)
        : hidden_(hidden), inter_(inter), experts_(experts), k_(top_k), capacity_(capacity) {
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
        for (unsigned l = 0; l < layers; ++l) {
            if (!plan.replaces(l) || plan.layers[l].size() != std::size_t{experts} * 3)
                throw std::invalid_argument("missing routed layer");
            const auto widths = plan.layer_widths(l);
            if (!widths.valid())
                throw std::invalid_argument("resident routed pack: layer " + std::to_string(l) + " has no pair width");
            const Width gu_width = width_of(widths.gate_up, l), dn_width = width_of(widths.down, l);
            // Staged slots are shared by every layer with the same width pair; resident banks are per layer.
            unsigned index = 0;
            if (stream_selected)
                while (index < banks_.size() && (banks_[index].gate_up != gu_width || banks_[index].down_width != dn_width))
                    ++index;
            else index = static_cast<unsigned>(banks_.size());
            layer_bank_.push_back(index);
            if (index < banks_.size()) continue;
            const auto gu = bank_bytes(gu_width, inter, hidden, experts_);
            const auto dn = bank_bytes(dn_width, hidden, inter, experts_);
            const auto need = 2 * std::uint64_t{gu} + dn;
            if (!gu || !dn || bytes_ > budget || need > budget - bytes_)
                throw std::runtime_error("routed pack exceeds device budget or has invalid geometry");
            bytes_ += need;
            auto& bank = banks_.emplace_back();
            bank.gate_up = gu_width;
            bank.down_width = dn_width;
        }
        struct UploadTask {
            Bank* bank = nullptr;
            unsigned layer = 0;
            unsigned expert = 0;
            unsigned part = 0;
        };
        std::vector<UploadTask> tasks;
        std::size_t max_part_bytes = 0U;
        for (unsigned l = 0; l < layers; ++l) {
            auto& bank = banks_[layer_bank_[l]];
            if (bank.gate.size()) continue;
            bank.gate.resize(bank_bytes(bank.gate_up, inter, hidden, experts_));
            bank.up.resize(bank.gate.size());
            bank.down.resize(bank_bytes(bank.down_width, hidden, inter, experts_));
            if (!stream_selected) {
                max_part_bytes = std::max({max_part_bytes, bank.gate.size() / experts_, bank.down.size() / experts_});
                for (unsigned e = 0; e < experts; ++e) {
                    for (unsigned m = 0; m < 3U; ++m) tasks.push_back({&bank, l, e, m});
                }
            }
        }
        if (!tasks.empty()) {
            const std::size_t slot_bytes = std::max<std::size_t>(max_part_bytes, PinnedUploadRing::kDefaultSlotBytes);
            PinnedUploadRing ring(PinnedUploadRing::kDefaultSlots, slot_bytes);
            ring.upload_tasks_parallel(
                tasks.size(),
                [&](std::size_t idx, std::uint8_t* staging, void*& device_dst, std::size_t& bytes) {
                    const auto& task = tasks[idx];
                    ByteBuffer* parts[]{&task.bank->gate, &task.bank->up, &task.bank->down};
                    auto& dst_bank = *parts[task.part];
                    const Width width = task.part == 2U ? task.bank->down_width : task.bank->gate_up;
                    const auto& site = *plan.layers.at(task.layer).at(std::size_t{task.expert} * 3U + task.part);
                    bytes = unpack_into(width, overlay, site, dst_bank, experts_, {staging, slot_bytes});
                    device_dst = dst_bank.get() + std::size_t{task.expert} * bytes;
                });
            ring.drain();
            ring.release();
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
        switch (b.gate_up) {
            case Width::w275: gate_up<Width::w275>(b, input, rows, ids, limit, stream); break;
            case Width::w225: gate_up<Width::w225>(b, input, rows, ids, limit, stream); break;
            case Width::w325: gate_up<Width::w325>(b, input, rows, ids, limit, stream); break;
        }
        switch (b.down_width) {
            case Width::w275: down<Width::w275>(b, rows, ids, raw, stream); break;
            case Width::w225: down<Width::w225>(b, rows, ids, raw, stream); break;
            case Width::w325: down<Width::w325>(b, rows, ids, raw, stream); break;
        }
    }
};

}  // namespace strix::cuda::core
