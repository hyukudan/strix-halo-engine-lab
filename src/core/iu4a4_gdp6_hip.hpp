#pragma once

#include "core/iu4a4_gdp6.hpp"
#include "core/iu4a4_projections.hpp"

namespace strix::core::iu4a4_gdp6 {

// Split at the store so both beta packers and the in-place decay
// precompute keep their compact token strides, without a scatter launch.
struct BetaAlphaStore : f16_dense_tall::RawStore {
    float *beta_out, *alpha_out;

    __device__ Tile open(unsigned tile, const f16_dense_tall::ColumnTile&, unsigned c) const {
        const unsigned col = tile * 16U + c;
        const unsigned p = BetaAlpha::plane(col);
        return {p == beta ? beta_out : alpha_out, T2::slice(p).size, BetaAlpha::local(col)};
    }
    template<class F> __device__ void run(F&& f) { f(*this); }
};

// Opt in at load time. The caller validates the device reader and keeps its
// weights alive through the pack. The two disjoint planes outlive all calls.
template<class Shape = T2>
class T2Image {
    iu4a4_projections::Image image_{};

public:
    template<class Value>
    [[nodiscard]] hipError_t enqueue_build(const typename Shape::template Source<Value>& src, unsigned in,
                                           std::span<std::uint8_t> codes, std::span<float> steps,
                                           iu4a4_projections::RoundPolicy round, hipStream_t stream) {
        using Round = iu4a4_projections::RoundPolicy;
        image_ = {};
        const auto layout = Shape::physical(in);
        if (!layout.admitted() || !Shape::fits(in, codes, steps) ||
            (round != Round::none && round != Round::incumbent))
            return hipErrorInvalidValue;

        iu4a4_dense::enqueue_requantise_source(src, in, Shape::rows, codes.data(), steps.data(), stream);
        const auto status = hipGetLastError();
        if (status == hipSuccess) {
            iu4a4_projections::Seal seal{};
            seal.in = in;
            seal.rule = static_cast<unsigned>(src.rule);
            seal.round = round;
            image_ = {codes.data(), steps.data(), layout, seal};
        }
        return status;
    }

    // Order after build. One activation quantisation and one GEMM. Read
    // Shape::output(y.data(), p) with its parent stride after stream completion.
    [[nodiscard]] hipError_t enqueue_prefill(const float* x, unsigned x_stride, unsigned tokens,
                                             std::span<float> y, const iu4a4_projections::Workspace& ws,
                                             hipStream_t stream) const {
        if (!Shape::fits_output(y, tokens)) return hipErrorInvalidValue;
        float* outputs[] = {y.data()};
        const bool bf16 = image_.seal.round == iu4a4_projections::RoundPolicy::incumbent;
        return iu4a4_projections::enqueue_call(x, nullptr, x_stride, tokens, image_, outputs, bf16, ws, stream);
    }
};

}  // namespace strix::core::iu4a4_gdp6
