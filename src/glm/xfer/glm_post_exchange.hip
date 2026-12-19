// GLM post-exchange kernels (see glm_post_exchange.hpp). Build with -ffp-contract=off -fno-fast-math
// -fno-gpu-flush-denormals-to-zero, as the Tier A kernels (src/glm/kernels/glm_tier_a.hip).
#include "glm_post_exchange.hpp"
#include "glm_xfer_device.hpp"
#include "xport/exchange_format_hip.hpp"

#include "glm/common/glm_hc.hpp"
#include "core/hc_packed_rows.hpp"

#include <cstddef>
#include <cstdint>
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

// Single-element widen matching dist::block_partials::unpack_packet<Bits> / xport::hip::widen_packet<Format> verbatim.
// For i8b64, every 32-lane wave reads one uniform 4-byte scale and eight 4-byte code dwords (4 lanes share each dword).
template <unsigned Bits>
__device__ __forceinline__ float widen_block_elem(const void* seg, std::size_t elem) {
    using namespace strix::dist::block_partials;
    const auto* blk = static_cast<const std::byte*>(seg) + (elem / kValues) * kBlockBytes<Bits>;
    const unsigned idx = static_cast<unsigned>(elem % kValues);
    const unsigned pkt = idx / kPacketValues;
    const unsigned lane = idx % kPacketValues;
    std::uint32_t scale = 0, packed = 0;
    if constexpr (Bits == 8) {
        static_assert(kScaleBytes == 4 && kPacketBytes<8> == 4 && kBlockBytes<8> == 68);
        static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
        __builtin_memcpy(&scale, blk, sizeof(scale));
        __builtin_memcpy(&packed, blk + kScaleBytes + pkt * kPacketBytes<8>, sizeof(packed));
    } else {
        scale = read_word<kScaleBytes>(blk);
        packed = read_word<kPacketBytes<Bits>>(blk + kScaleBytes + pkt * kPacketBytes<Bits>);
    }
    return decode<Bits>((packed >> (Bits * lane)) & ((1U << Bits) - 1U), scale);
}

template <strix::xport::ExchangeFormat Format>
__device__ __forceinline__ float widen_wire_elem(const void* seg, std::size_t elem) {
    constexpr unsigned bits = strix::xport::exchange_block_bits(Format);
    if constexpr (bits != 0) {
        return widen_block_elem<bits>(seg, elem);
    } else if constexpr (Format == strix::xport::ExchangeFormat::bf16) {
        std::uint16_t word;
        __builtin_memcpy(&word, static_cast<const std::byte*>(seg) + elem * sizeof(word), sizeof(word));
        return strix::xport::hip::widen_bf16(word);
    } else {
        static_assert(Format == strix::xport::ExchangeFormat::f16);
        return strix::xport::hip::widen_f16(seg, elem);
    }
}

template <strix::xport::ExchangeFormat Format, bool Bracket, bool Wait>
__global__ __launch_bounds__(256) void post_expand_packed_kernel(const float* input, const float* mix,
                                                                 const void* rank0, const void* rank1,
                                                                 RxView view, float* out,
                                                                 unsigned* flag, unsigned flag_stride) {
    static_assert(kHidden % 256 == 0);
    static_assert(kHidden % strix::dist::block_partials::kValues == 0);
    if constexpr (Wait) glmx_wait(view);
    const unsigned r = blockIdx.y, i = blockIdx.x * 256U + threadIdx.x;
    if (i >= kHidden) return;
    const float* m = mix + static_cast<std::size_t>(r) * 24U;
    const auto row = static_cast<std::size_t>(r) * 4U * kHidden;
    const std::size_t elem = static_cast<std::size_t>(r) * kHidden + i;
    const float sub = strix::xport::rank_order_sum(widen_wire_elem<Format>(rank0, elem),
                                                    widen_wire_elem<Format>(rank1, elem));
    for (unsigned k = 0; k < 4U; ++k) {
        const auto offset = row + static_cast<std::size_t>(k) * kHidden + i;
        float value;
        if constexpr (Bracket) value = m[4U + k] * sub + input[offset];
        else value = core::hc::packed_expand(m, input + row, sub, k, i, kHidden);
        if (flag && !is_finite(value)) atomicOr(flag + static_cast<std::size_t>(r) * flag_stride, 1U);
        out[offset] = value;
    }
}

template <strix::xport::ExchangeFormat Format, bool Bracket>
void launch_post_expand_packed(const float* input, const float* mix, const void* rank0, const void* rank1,
                               const RxView& view, float* Xout, unsigned* flag, unsigned rows,
                               hipStream_t s, unsigned flag_stride, const char* what) {
    const dim3 grid(kHidden / 256, rows), block(256);
    if (view.flag != nullptr) {
        post_expand_packed_kernel<Format, Bracket, true><<<grid, block, 0, s>>>(
            input, mix, rank0, rank1, view, Xout, flag, flag_stride);
    } else {
        post_expand_packed_kernel<Format, Bracket, false><<<grid, block, 0, s>>>(
            input, mix, rank0, rank1, view, Xout, flag, flag_stride);
    }
    ok(hipGetLastError(), what);
}

template <bool Bracket>
void dispatch_post_expand_packed(strix::xport::ExchangeFormat format, const float* input, const float* mix,
                                 const void* rank0, const void* rank1, const RxView& view,
                                 float* Xout, unsigned* flag, unsigned rows, hipStream_t s,
                                 unsigned flag_stride, const char* what) {
    if (rank0 == nullptr || rank1 == nullptr)
        throw std::invalid_argument(std::string(what) + ": null wire payload");
    using F = strix::xport::ExchangeFormat;
    switch (format) {
    case F::bf16: launch_post_expand_packed<F::bf16, Bracket>(input, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride, what); return;
    case F::f16: launch_post_expand_packed<F::f16, Bracket>(input, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride, what); return;
    case F::i8b64: launch_post_expand_packed<F::i8b64, Bracket>(input, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride, what); return;
    case F::i6b64: launch_post_expand_packed<F::i6b64, Bracket>(input, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride, what); return;
    case F::i4b64: launch_post_expand_packed<F::i4b64, Bracket>(input, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride, what); return;
    case F::f32: break;
    }
    throw std::invalid_argument(std::string(what) + ": unsupported packed format");
}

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
void post_expand_packed(strix::xport::ExchangeFormat format, const float* X, const float* mix,
                        const void* rank0, const void* rank1, const RxView& view,
                        float* Xout, unsigned* flag, unsigned rows, hipStream_t s, unsigned flag_stride) {
    dispatch_post_expand_packed<false>(format, X, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride,
                                       "glm post_expand_packed");
}
void post_expand_packed_bracket(strix::xport::ExchangeFormat format, const float* B, const float* mix,
                                const void* rank0, const void* rank1, const RxView& view,
                                float* Xout, unsigned* flag, unsigned rows, hipStream_t s, unsigned flag_stride) {
    dispatch_post_expand_packed<true>(format, B, mix, rank0, rank1, view, Xout, flag, rows, s, flag_stride,
                                      "glm post_expand_packed_bracket");
}

}  // namespace strix::glm::xfer
