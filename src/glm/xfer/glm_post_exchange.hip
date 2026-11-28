// GLM post-exchange kernels (see glm_post_exchange.hpp). Build with -ffp-contract=off -fno-fast-math
// -fno-gpu-flush-denormals-to-zero, as the Tier A kernels (src/glm/kernels/glm_tier_a.hip).
#include "glm_post_exchange.hpp"
#include "glm_xfer_device.hpp"

#include "glm/common/glm_hc.hpp"
#include "core/hc_packed_rows.hpp"

#include <stdexcept>
#include <string>

namespace strix::glm::xfer {

namespace {

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

// Split-producer chunk frame (xport/split_frame.hpp, SplitLayout{rows = gridDim.y, kHidden, kSplitHeadCols}): the payload
// element (r, d) sits at the chunk-major index. kSplit = false is the row-major kernel, its code unchanged.
constexpr unsigned kSplitHeadCols = kHidden / 2;
template <bool kSplit>
__device__ __forceinline__ std::size_t payload_index(unsigned r, unsigned d) {
    if constexpr (kSplit) {
        return d < kSplitHeadCols ? static_cast<std::size_t>(r) * kSplitHeadCols + d
                                  : static_cast<std::size_t>(gridDim.y) * kSplitHeadCols +
                                        static_cast<std::size_t>(r) * (kHidden - kSplitHeadCols) + (d - kSplitHeadCols);
    } else {
        return static_cast<std::size_t>(r) * kHidden + d;
    }
}

template <bool Split>
struct ExchangeConsume {
    using View = RxView;
    static constexpr unsigned hidden = kHidden;
    __device__ __forceinline__ static void wait(const View& v) { glmx_wait(v); }
    __device__ __forceinline__ static std::size_t index(unsigned r, unsigned d) { return payload_index<Split>(r, d); }
    __device__ __forceinline__ static void flag(unsigned* out, float v) {
        if (out && !is_finite(v)) atomicOr(out, 1U);
    }
};

}  // namespace

void hc_pre_v2(const float* X, const float* fn, const float* base, const float* scale, float* F, float* mix, float* xc,
               unsigned rows, hipStream_t s) {
    core::hc::packed_pre_kernel<HcPackedRows, true><<<rows, 256, 0, s>>>(X, fn, base, scale, F, mix, xc);
    ok(hipGetLastError(), "glm hc_pre_v2");
}

void post_expand(const float* X, const float* mix, const float* local, const float* peer, const RxView& view, unsigned rank,
                 float* Xout, unsigned* flag, unsigned rows, hipStream_t s, unsigned flag_stride) {
    core::hc::expand_kernel<ExchangeConsume<false>, false><<<dim3(kHidden / 256, rows), 256, 0, s>>>(X, mix, local, peer, view, rank, Xout, flag, flag_stride);
    ok(hipGetLastError(), "glm post_expand");
}
void post_expand_split(const float* X, const float* mix, const float* local, const float* peer, const RxView& view, unsigned rank,
                       float* Xout, unsigned* flag, unsigned rows, hipStream_t s, unsigned flag_stride) {
    core::hc::expand_kernel<ExchangeConsume<true>, false><<<dim3(kHidden / 256, rows), 256, 0, s>>>(X, mix, local, peer, view, rank, Xout, flag, flag_stride);
    ok(hipGetLastError(), "glm post_expand split");
}
void hc_bracket(const float* X, const float* mix, float* B, unsigned rows, hipStream_t s) {
    core::hc::packed_bracket_kernel<HcPackedRows><<<dim3(kHidden / 256, rows), 256, 0, s>>>(X, mix, B);
    ok(hipGetLastError(), "glm hc_bracket");
}
void post_expand_bracket(const float* B, const float* mix, const float* local, const float* peer, const RxView& view,
                         unsigned rank, float* Xout, unsigned* flag, unsigned rows, hipStream_t s, unsigned flag_stride) {
    core::hc::expand_kernel<ExchangeConsume<false>, true><<<dim3(kHidden / 256, rows), 256, 0, s>>>(B, mix, local, peer, view, rank, Xout, flag, flag_stride);
    ok(hipGetLastError(), "glm post_expand_bracket");
}

}  // namespace strix::glm::xfer
