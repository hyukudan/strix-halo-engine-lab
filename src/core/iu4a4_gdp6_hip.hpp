#pragma once

#include "core/iu4a4_gdp6.hpp"
#include "core/iu4a4_projections.hpp"

namespace strix::core::iu4a4_gdp6 {

// Opt in at load time. The caller validates the device reader and keeps its
// weights alive through the pack. The two disjoint planes outlive all calls.
class T2Image {
    iu4a4_projections::Image image_{};

public:
    template<class Value>
    [[nodiscard]] hipError_t enqueue_build(const T2::Source<Value>& src, unsigned in,
                                           std::span<std::uint8_t> codes, std::span<float> steps,
                                           iu4a4_projections::RoundPolicy round, hipStream_t stream) {
        using Round = iu4a4_projections::RoundPolicy;
        image_ = {};
        const auto layout = T2::physical(in);
        if (!layout.admitted() || !T2::fits(in, codes, steps) ||
            (round != Round::none && round != Round::incumbent))
            return hipErrorInvalidValue;

        iu4a4_dense::enqueue_requantise_source(src, in, T2::rows, codes.data(), steps.data(), stream);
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
    // T2::output(y.data(), p) with its parent stride after stream completion.
    [[nodiscard]] hipError_t enqueue_prefill(const float* x, unsigned x_stride, unsigned tokens,
                                             std::span<float> y, const iu4a4_projections::Workspace& ws,
                                             hipStream_t stream) const {
        if (!T2::fits_output(y, tokens)) return hipErrorInvalidValue;
        float* outputs[] = {y.data()};
        const bool bf16 = image_.seal.round == iu4a4_projections::RoundPolicy::incumbent;
        return iu4a4_projections::enqueue_call(x, nullptr, x_stride, tokens, image_, outputs, bf16, ws, stream);
    }
};

}  // namespace strix::core::iu4a4_gdp6
