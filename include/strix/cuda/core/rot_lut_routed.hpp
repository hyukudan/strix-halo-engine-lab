#pragma once

#include "strix/cuda/core/rot_lut275.hpp"
#include "strix/cuda/core/rot_lut325.hpp"
#include "strix/weight/hybrid_rot_lut_routed.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace strix::cuda::core {

// Resident expert banks. The caller supplies its accounted buffer type and
// owns the ordered combine, including any shared experts and residuals.
template<template<class> class Buffer>
class RoutedPairs {
    using ByteBuffer = Buffer<std::uint8_t>;
    struct Bank {
        ByteBuffer gate, up, down;
        bool narrow = false;
    };
    std::vector<Bank> banks_;
    Buffer<std::uint32_t> row_index_;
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

    template<class Walk>
    void walk(const Bank& bank, const float* input, unsigned rows, const std::uint32_t* ids, float* raw,
              float limit, cudaStream_t stream) {
        const unsigned pairs = rows * k_;
        const auto stage = [&](Walk& op, const float* x, unsigned count) {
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
        Walk gu{}, down{};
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
        if constexpr (std::is_same_v<Walk, ::strix::core::rot_lut275::WalkA8Launch>)
            check(rot_lut275::project_a8(down, stream));
        else check(rot_lut325::project_a8(down, stream));
    }

public:
    RoutedPairs(const weight::hybrid_rot_lut::Overlay& overlay, const weight::hybrid_rot_lut::RoutedPlan& plan,
                unsigned layers, unsigned hidden, unsigned inter, unsigned experts, unsigned top_k,
                unsigned capacity, std::uint64_t budget)
        : hidden_(hidden), inter_(inter), experts_(experts), k_(top_k), capacity_(capacity) {
        namespace hy = weight::hybrid_rot_lut;
        if (!layers || !capacity || !k_ || k_ > experts || capacity > 65535 / k_ || plan.replaced != layers ||
            !plan.declines.empty() || !overlay.on() || overlay.sites().size() != std::size_t{layers} * experts * 3)
            throw std::invalid_argument("resident routed pack requires complete gate/up/down banks for every layer");
        const auto pairs = std::size_t{capacity} * k_;
        const auto count = std::max(std::size_t{capacity} * hidden, pairs * inter);
        bytes_ = pairs * (sizeof(std::uint32_t) + inter * sizeof(float)) + count + count / 64 * sizeof(float);
        std::vector<std::size_t> sizes;
        for (unsigned l = 0; l < layers; ++l) {
            if (!plan.replaces(l) || plan.layers[l].size() != std::size_t{experts} * 3)
                throw std::invalid_argument("missing routed layer");
            const auto size = plan.width(l) == hy::kRouted275Bits
                ? ::strix::core::rot_lut275::Shape{inter, hidden, experts}.bytes()
                : ::strix::core::rot_lut325::Shape{inter, hidden, experts}.bytes();
            if (!size || bytes_ > budget || size > (budget - bytes_) / 3)
                throw std::runtime_error("resident routed pack exceeds device budget or has invalid geometry");
            bytes_ += 3 * size;
            sizes.push_back(size);
        }
        banks_.resize(layers);
        for (unsigned l = 0; l < layers; ++l) {
            auto& bank = banks_[l];
            bank.narrow = plan.width(l) == hy::kRouted275Bits;
            ByteBuffer* parts[]{&bank.gate, &bank.up, &bank.down};
            for (auto part : parts) part->resize(sizes[l]);
            for (unsigned e = 0; e < experts; ++e) {
                for (unsigned m = 0; m < 3; ++m) {
                    const auto& site = *plan.layers[l][3 * e + m];
                    if (bank.narrow) upload<weight::rot_lut::PackTiles275>(overlay, site, *parts[m], e, experts);
                    else upload<weight::rot_lut::PackTiles>(overlay, site, *parts[m], e, experts);
                }
            }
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
        const auto& b = banks_.at(layer);
        if (b.narrow) walk<::strix::core::rot_lut275::WalkA8Launch>(b, input, rows, ids, raw, limit, stream);
        else walk<::strix::core::rot_lut325::WalkA8Launch>(b, input, rows, ids, raw, limit, stream);
    }
};

}  // namespace strix::cuda::core
