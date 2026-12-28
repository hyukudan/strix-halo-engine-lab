#pragma once
#include "strix/device/runtime.hpp"
#include "strix/dist/lockstep_ep.hpp"
#include "strix/hip_check.hpp"
#include "xport/int8_g256_wire_hip.hpp"

namespace strix::dist::lockstep {
// The quantizer clamps non-finite inputs. Preserve the routed failure
// signal on both ranks by poisoning the affected FP16 scale.
static __global__ void mark_invalid_groups(const float* src, unsigned* wire, unsigned n, unsigned groups) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(src[i])) {
        const unsigned g = i / pair::int8_g256_wire::kGroupElems;
        atomicOr(wire + groups * pair::int8_g256_wire::kWordsPerGroup + g / 2U,
                 0x7e00U << (16U * (g % 2U)));
    }
}

static __global__ void expand_parts(const unsigned* tx, const unsigned* rx, float* local, float* peer,
                                    unsigned n, unsigned groups) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    local[i] = xport::int8_g256_wire::decode_at(tx, groups, i);
    peer[i] = xport::int8_g256_wire::decode_at(rx, groups, i);
}

// Keep the native FP32 reduction and rank-ordered merge on either side
// of the exchange. Only the aligned compact buffers enter the link.
struct CompactParts {
    device::native::Buffer<float> local, peer;
    explicit CompactParts(unsigned elements) : local(elements), peer(elements) {}

    template<class Exchange>
    void exchange(unsigned n, void* send, void* receive, hipStream_t stream, Exchange transfer) {
        namespace codec = pair::int8_g256_wire;
        if (!n || n > local.span().size()) throw std::invalid_argument("invalid compact routed extent");
        auto* tx = static_cast<unsigned*>(send);
        const auto groups = static_cast<unsigned>(codec::groups(n));
        const auto bytes = codec::wire_bytes(n);
        if (aligned_bytes(bytes) != bytes)
            hip_check(hipMemsetAsync(static_cast<std::byte*>(send) + bytes, 0, aligned_bytes(bytes) - bytes, stream));
        hip_check(xport::int8_g256_wire::enqueue_pack(local.data(), tx, n, stream));
        mark_invalid_groups<<<(n + 255U) / 256U, 256, 0, stream>>>(local.data(), tx, n, groups);
        hip_check(hipGetLastError());
        transfer();
        expand_parts<<<(n + 255U) / 256U, 256, 0, stream>>>(
            tx, static_cast<unsigned*>(receive), local.data(), peer.data(), n, groups);
        hip_check(hipGetLastError());
    }
};
} // namespace strix::dist::lockstep
