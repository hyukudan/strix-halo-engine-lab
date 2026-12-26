#pragma once
// Exchange joins in a wire format (xport/exchange_format.hpp), HIP backend core: the kernels and launchers a binding
// uses when its own producer / consumer is not fused yet, and the reference for those that are.
//
//   pack:  FP32 device rows -> the next TX slot in the format; the kernel's last block publishes the message. A
//          split-producer chunk frame is two pack kernels, head segment then tail segment, each publishing its part.
//   join:  out = [base +] (widen(rank 0) + widen(rank 1)), rank 0 first on both ranks (hip::load_peer_sum), with the
//          consumer's in-kernel RX wait. Reads a split-producer chunk frame as its two segments. When the progress
//          thread folded the exchange (Channel::fold_next) the same kernel reads the one folded FP32 slot instead.
//
// f32 moves and sums the FP32 words unchanged (EXACT). The packed formats change bits and belong to FAST / TURBO; both
// ranks still hold identical sums in every format. Bound through xport::Channel (decode: send_packed / join_packed
// below) and through HipBulkChannel views (prefill: enqueue_peer_sum on View::local / View::peer).
// Home: shared (backend core, HIP).
#include <hip/hip_runtime.h>
#include "channel_device.hpp"
#include "exchange_format_hip.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::xport::hip {

inline constexpr unsigned kJoinThreads = 256;
inline constexpr unsigned kJoinMaxBlocks = 512;
static_assert(kJoinThreads % dist::block_partials::kPackets == 0);  // a scale group never straddles two blocks

struct PackArgs {
    void* wire = nullptr;          // one wire segment (the TX slot)
    const float* source = nullptr; // elems FP32 values, the element order of the message
    std::size_t elems = 0;
    unsigned* invalid = nullptr;   // counts lanes that held a value the format cannot carry (required but for f32)
    ProducerTarget target{};       // on(): the last block publishes the message
};

template<ExchangeFormat Format>
__global__ __launch_bounds__(kJoinThreads) void exchange_pack_kernel(PackArgs a) {
    constexpr unsigned bits = exchange_block_bits(Format);
    const std::size_t packets = bits != 0 ? dist::block_partials::blocks(a.elems) * dist::block_partials::kPackets
                                          : a.elems / kExchangePacket;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kJoinThreads;
    bool invalid = false;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * kJoinThreads + threadIdx.x; p < packets; p += stride) {
        float values[kExchangePacket];
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned i = 0; i < kExchangePacket; ++i) {
            const std::size_t e = p * kExchangePacket + i;
            values[i] = e < a.elems ? a.source[e] : 0.0F;  // padding of the last scale group
        }
        invalid |= ProducerPackWriter<Format>::store(a.wire, p, values);
    }
    if (invalid && a.invalid != nullptr) __hip_atomic_fetch_add(a.invalid, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (a.target.on()) publish(a.target, gridDim.x);
}

struct PeerSumArgs {
    const void* rank0 = nullptr;   // wire payload of rank 0, or the folded FP32 slot (format f32) when rank1 == nullptr
    const void* rank1 = nullptr;
    float* out = nullptr;          // elems FP32 values in the element order of the wire
    const float* base = nullptr;   // optional: out = base + sum (may alias out)
    std::size_t elems = 0;
    std::size_t head_elems = 0;    // split-producer chunk frame: values of the head segment (whole scale groups); 0 = one
    std::size_t head_bytes = 0;    // and its wire bytes
    RxView view{};
    bool wait = false;             // every block waits for the RX flag of `view` before it reads a payload
};

template<ExchangeFormat Format>
__global__ __launch_bounds__(kJoinThreads) void exchange_peer_sum_kernel(PeerSumArgs a) {
    if (a.wait) wait_view(a.view);
    const std::size_t packets = (a.elems + kExchangePacket - 1U) / kExchangePacket, head = a.head_elems / kExchangePacket;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kJoinThreads;
    const void* tail0 = static_cast<const std::byte*>(a.rank0) + a.head_bytes;
    const void* tail1 = a.rank1 != nullptr ? static_cast<const std::byte*>(a.rank1) + a.head_bytes : nullptr;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * kJoinThreads + threadIdx.x; p < packets; p += stride) {
        float sum[kExchangePacket];
        const bool in_head = p < head;
        const std::size_t at = in_head ? p : p - head;
        if (a.rank1 == nullptr) {
            // The folded FP32 slot holds exactly elems values (a folded block-format message need not be a multiple
            // of four): the short last packet reads only the values inside the slot.
            if constexpr (Format == ExchangeFormat::f32) {
                if ((p + 1U) * kExchangePacket > a.elems) {
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
                    for (unsigned i = 0; i < kExchangePacket; ++i) {
                        const std::size_t e = p * kExchangePacket + i;
                        sum[i] = e < a.elems ? static_cast<const float*>(a.rank0)[e] : 0.0F;
                    }
                } else {
                    widen_packet<Format>(a.rank0, p, sum);
                }
            } else {
                widen_packet<Format>(in_head ? a.rank0 : tail0, at, sum);
            }
        } else {
            load_peer_sum<Format>(in_head ? a.rank0 : tail0, in_head ? a.rank1 : tail1, at, sum);
        }
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned i = 0; i < kExchangePacket; ++i) {
            const std::size_t e = p * kExchangePacket + i;
            if (e < a.elems) a.out[e] = a.base != nullptr ? rank_order_sum(a.base[e], sum[i]) : sum[i];
        }
    }
}

[[nodiscard]] inline unsigned join_blocks(std::size_t packets) {
    return static_cast<unsigned>(std::clamp<std::size_t>((packets + kJoinThreads - 1U) / kJoinThreads, 1U, kJoinMaxBlocks));
}


inline hipError_t enqueue_pack(ExchangeFormat f, hipStream_t stream, const PackArgs& a) {
    if (!exchange_elems_admitted(f, a.elems)) throw std::invalid_argument("xport exchange pack: element count outside the format");
    // A lossy format substitutes what it cannot carry (0 for a nonfinite block value, Inf for a finite 16-bit
    // overflow); the count is the only signal that the exchange must be discarded, so it is never optional.
    if (exchange_pack_counts_invalid(f) && a.invalid == nullptr)
        throw std::invalid_argument("xport exchange pack: a packed format needs its invalid-value counter");
    const std::size_t packets = exchange_block_bits(f) != 0
        ? dist::block_partials::blocks(a.elems) * dist::block_partials::kPackets : a.elems / kExchangePacket;
    const dim3 grid(join_blocks(packets)), block(kJoinThreads);
    using F = ExchangeFormat;
    switch (f) {
    case F::f32: hipLaunchKernelGGL((exchange_pack_kernel<F::f32>), grid, block, 0, stream, a); break;
    case F::f16: hipLaunchKernelGGL((exchange_pack_kernel<F::f16>), grid, block, 0, stream, a); break;
    case F::bf16: hipLaunchKernelGGL((exchange_pack_kernel<F::bf16>), grid, block, 0, stream, a); break;
    case F::i8b64: hipLaunchKernelGGL((exchange_pack_kernel<F::i8b64>), grid, block, 0, stream, a); break;
    case F::i6b64: hipLaunchKernelGGL((exchange_pack_kernel<F::i6b64>), grid, block, 0, stream, a); break;
    case F::i4b64: hipLaunchKernelGGL((exchange_pack_kernel<F::i4b64>), grid, block, 0, stream, a); break;
    }
    return hipGetLastError();
}

// A single packed image, widened without summing a synthetic zero (preserves signed zero).
// Reuses the existing decoder kernel; folded peer sums keep their FP32-only admission.
template<ExchangeFormat Format>
inline hipError_t enqueue_widen(hipStream_t stream, const void* wire, float* out, std::size_t elems) {
    if (!wire || !out || !exchange_elems_admitted(Format, elems))
        throw std::invalid_argument("xport exchange widen: invalid image");
    const PeerSumArgs a{wire, nullptr, out, nullptr, elems};
    const dim3 grid(join_blocks((elems + kExchangePacket - 1U) / kExchangePacket)), block(kJoinThreads);
    hipLaunchKernelGGL((exchange_peer_sum_kernel<Format>), grid, block, 0, stream, a);
    return hipGetLastError();
}

inline hipError_t enqueue_widen(ExchangeFormat f, hipStream_t stream, const void* wire, float* out, std::size_t elems) {
    using F = ExchangeFormat;
    switch (f) {
    case F::f32: return enqueue_widen<F::f32>(stream, wire, out, elems);
    case F::f16: return enqueue_widen<F::f16>(stream, wire, out, elems);
    case F::bf16: return enqueue_widen<F::bf16>(stream, wire, out, elems);
    case F::i8b64: return enqueue_widen<F::i8b64>(stream, wire, out, elems);
    case F::i6b64: return enqueue_widen<F::i6b64>(stream, wire, out, elems);
    case F::i4b64: return enqueue_widen<F::i4b64>(stream, wire, out, elems);
    }
    throw std::invalid_argument("xport exchange widen: unknown format");
}

// The local term of a packed join, rounded in place to the value the peer would widen: data[i] = widen(pack(data[i]))
// through the same packet store and load as pack / join, held in a register instead of a wire image (host reference:
// round_exchange). A binding whose own rows never travel still sums the same two images as a layout where they do.
// Counts the inputs pack would count. 16-bit formats only (elementwise codec, no scale group).
template<ExchangeFormat Format>
__global__ __launch_bounds__(kJoinThreads) void exchange_round_kernel(float* data, std::size_t elems, unsigned* invalid) {
    static_assert(Format == ExchangeFormat::bf16 || Format == ExchangeFormat::f16);
    const std::size_t packets = elems / kExchangePacket;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kJoinThreads;
    bool bad = false;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * kJoinThreads + threadIdx.x; p < packets; p += stride) {
        const float4 v = reinterpret_cast<const float4*>(data)[p];
        float values[kExchangePacket] = {v.x, v.y, v.z, v.w};
        std::uint64_t image;
        bad |= ProducerPackWriter<Format>::store(&image, 0, values);
        widen_packet<Format>(&image, 0, values);
        reinterpret_cast<float4*>(data)[p] = make_float4(values[0], values[1], values[2], values[3]);
    }
    if (bad) __hip_atomic_fetch_add(invalid, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

template<ExchangeFormat Format>
inline hipError_t enqueue_round(hipStream_t stream, float* data, std::size_t elems, unsigned* invalid) {
    static_assert(Format == ExchangeFormat::bf16 || Format == ExchangeFormat::f16,
                  "xport exchange round: elementwise 16-bit formats only");
    if (!data || !invalid || !exchange_elems_admitted(Format, elems) ||
        reinterpret_cast<std::uintptr_t>(data) % sizeof(float4) != 0U)
        throw std::invalid_argument("xport exchange round: invalid local term");
    const dim3 grid(join_blocks(elems / kExchangePacket)), block(kJoinThreads);
    hipLaunchKernelGGL((exchange_round_kernel<Format>), grid, block, 0, stream, data, elems, invalid);
    return hipGetLastError();
}

inline hipError_t enqueue_peer_sum(ExchangeFormat f, hipStream_t stream, const PeerSumArgs& a) {
    if (a.rank1 == nullptr) {  // the folded FP32 slot: its wire format was admitted by the caller (join_packed)
        if (f != ExchangeFormat::f32 || a.elems == 0 || a.head_elems != 0 || a.head_bytes != 0)
            throw std::invalid_argument("xport exchange join: a folded slot is one FP32 segment");
    } else if (!exchange_elems_admitted(f, a.elems) || a.head_elems >= a.elems ||
               a.head_elems % dist::block_partials::kValues != 0 || a.head_bytes != exchange_segment_bytes(f, a.head_elems)) {
        throw std::invalid_argument("xport exchange join: element counts outside the format");
    }
    const dim3 grid(join_blocks((a.elems + kExchangePacket - 1U) / kExchangePacket)), block(kJoinThreads);
    using F = ExchangeFormat;
    switch (f) {
    case F::f32: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::f32>), grid, block, 0, stream, a); break;
    case F::f16: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::f16>), grid, block, 0, stream, a); break;
    case F::bf16: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::bf16>), grid, block, 0, stream, a); break;
    case F::i8b64: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::i8b64>), grid, block, 0, stream, a); break;
    case F::i6b64: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::i6b64>), grid, block, 0, stream, a); break;
    case F::i4b64: hipLaunchKernelGGL((exchange_peer_sum_kernel<F::i4b64>), grid, block, 0, stream, a); break;
    }
    return hipGetLastError();
}

// ---- xport::Channel (decode) ----

// Packs `elems` FP32 values of device memory `local` into the channel's next TX slot and sends the message.
//
// `invalid`: device counter of lanes that held a value the format cannot carry. Required for every format but f32
// (enqueue_pack throws on nullptr; f32 carries every word and never counts). The kernels only add to it. The caller
// zeroes it before the step and reads it after the step's stream work is complete, with the step's own readback; a
// nonzero count means this exchange carried a substitute (a block format sends 0 for a NaN / Inf, a 16-bit format
// sends Inf for a finite value beyond its range) and the caller discards the step's result. A NaN / Inf input to f16
// / bf16 is carried as it is and is not counted (the sum is then nonfinite on both ranks).
//
// `head_elems` != 0 sends a split-producer chunk frame, the frame join_packed(..., head_elems) reads: values
// [0, head_elems) are packed by one kernel whose last block publishes the head (Channel::split_head with
// Publish::producer), the rest by a second kernel whose last block publishes the message. head_elems is a multiple of
// 64 values below elems, so the wire bytes are those of the unsplit message in every format. A split_head() requested
// before send_packed is refused: nothing would write the head bytes before its publication.
template<class ChannelType, class Tag>
void send_packed(ChannelType& x, ExchangeFormat f, const float* local, std::size_t elems, const Tag& tag, unsigned* invalid,
                 std::size_t head_elems = 0) {
    if (x.split_pending())
        throw std::logic_error("xport exchange pack: split_head() before send_packed (pass head_elems: the pack kernel publishes the head)");
    if (head_elems != 0 && !exchange_split_aligned(elems, head_elems))
        throw std::invalid_argument("xport exchange pack: split head not on whole 64-value groups below the message");
    const std::size_t bytes = exchange_payload_bytes(f, 1, elems);
    auto* wire = static_cast<std::byte*>(x.tx());
    const hipStream_t stream = x.options().stream;
    std::size_t done = 0, done_bytes = 0;
    if (head_elems != 0) {
        if (enqueue_pack(f, stream, PackArgs{wire, local, head_elems, invalid, x.head_target()}) != hipSuccess)
            throw std::runtime_error("xport exchange pack: head kernel launch failed");
        done = head_elems;
        done_bytes = exchange_segment_bytes(f, head_elems);
        x.split_head(done_bytes, Publish::producer);
    }
    if (enqueue_pack(f, stream, PackArgs{wire + done_bytes, local + done, elems - done, invalid, x.producer_target()}) != hipSuccess)
        throw std::runtime_error("xport exchange pack: kernel launch failed");
    x.send(bytes, tag, Publish::producer);
}

// The join of the oldest exchange not yet received: out = [base +] (rank 0 + rank 1), waited for in the kernel.
// `head_elems`: the values of the head part when the message was sent as a split-producer chunk frame
// (send_packed(..., head_elems)). A folded exchange is admitted by its wire format and read as its FP32 sum.
template<class ChannelType>
void join_packed(ChannelType& x, ExchangeFormat f, float* out, const float* base, std::size_t elems, std::size_t head_elems = 0) {
    const RxView view = x.recv_view();
    PeerSumArgs a;
    a.out = out;
    a.base = base;
    a.elems = elems;
    a.view = view;
    a.wait = true;
    if (const void* folded = x.last_folded(); folded != nullptr) {
        // Admitted by the message's own wire format: the fold slot holds exactly elems FP32 values in the element
        // order of the wire (one segment, split or not), so a folded block-format message may end in a short packet.
        if (!exchange_elems_admitted(f, elems) || (head_elems != 0 && !exchange_split_aligned(elems, head_elems)))
            throw std::invalid_argument("xport exchange join: element counts outside the format");
        a.rank0 = folded;  // already rank 0 + rank 1 in FP32
        f = ExchangeFormat::f32;
    } else {
        const PeerOrder<const void*> order = peer_order<const void*>(x.last_local(), view.payload, x.options().rank);
        a.rank0 = order.rank0;
        a.rank1 = order.rank1;
        a.head_elems = head_elems;
        a.head_bytes = exchange_segment_bytes(f, head_elems);
    }
    if (enqueue_peer_sum(f, x.options().stream, a) != hipSuccess)
        throw std::runtime_error("xport exchange join: kernel launch failed");
}

// ---- HipBulkChannel (prefill): the join of one received View ----
inline void join_packed_view(ExchangeFormat f, hipStream_t stream, const void* local, const void* peer, unsigned rank,
                             float* out, const float* base, std::size_t elems) {
    const PeerOrder<const void*> order = peer_order(local, peer, rank);
    PeerSumArgs a;
    a.rank0 = order.rank0;
    a.rank1 = order.rank1;
    a.out = out;
    a.base = base;
    a.elems = elems;
    if (enqueue_peer_sum(f, stream, a) != hipSuccess) throw std::runtime_error("xport exchange join: kernel launch failed");
}

}  // namespace strix::xport::hip
