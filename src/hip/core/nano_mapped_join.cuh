#pragma once
// Pinned host staging and default-on GPU-mapped coherent BF16 decode join helpers for Nano EP2/TP2 (override with =0).
// Mirrors the UMA coherent frame pattern in strix::dist::MappedReduction (include/strix/dist/mapped_reduction_hip.hpp)
// while keeping kernels static in src/hip/core/ so multiple TUs never collide and layering stays clean.

#include <hip/hip_runtime.h>

#include "strix/env_flags.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace strix::hip::core::nano_mapped_join {

// Strict env boolean parser: unset/empty -> default_value; "0"/"false"/"off" -> false;
// "1"/"true"/"on" -> true; anything else throws std::invalid_argument.
inline bool parse_strict_env_flag(const char* name, bool default_value) {
    const char* raw = strix::envcfg::lookup_unrecorded(name);
    if (raw == nullptr || raw[0] == '\0') return default_value;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "on") == 0) return true;
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 || std::strcmp(raw, "off") == 0) return false;
    throw std::invalid_argument(std::string(name) + "=" + raw + ": expected 0|1|false|true|off|on");
}

// GPU-mapped coherent BF16 decode joins (default on; override with STRIX_NANO_MAPPED_DECODE_JOIN=0|false|off).
inline bool mapped_decode_join_enabled() {
    static const bool enabled = parse_strict_env_flag("STRIX_NANO_MAPPED_DECODE_JOIN", true);
    return enabled;
}

// RAII pinned host buffer (hipHostMallocDefault) with automatic heap fallback if pinning fails.
// Eliminates pageable bounce-buffer copies across HIP D2H/H2D decode joins.
template <class T>
class PinnedHostBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "PinnedHostBuffer requires trivially copyable T");

    T* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_ = 0;
    bool pinned_ = false;

public:
    PinnedHostBuffer() = default;
    ~PinnedHostBuffer() { release(); }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_), pinned_(other.pinned_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
        other.pinned_ = false;
    }

    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            cap_ = other.cap_;
            pinned_ = other.pinned_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
            other.pinned_ = false;
        }
        return *this;
    }

    void release() noexcept {
        if (ptr_) {
            if (pinned_) (void)hipHostFree(ptr_);
            else delete[] ptr_;
            ptr_ = nullptr;
        }
        size_ = 0;
        cap_ = 0;
        pinned_ = false;
    }

    void resize(std::size_t n) {
        if (n <= cap_) {
            if (n > size_ && ptr_) std::memset(ptr_ + size_, 0, (n - size_) * sizeof(T));
            size_ = n;
            return;
        }
        T* np = nullptr;
        bool is_pinned = false;
        const std::size_t bytes = n * sizeof(T);
        if (hipHostMalloc(reinterpret_cast<void**>(&np), bytes, hipHostMallocDefault) == hipSuccess && np != nullptr) {
            is_pinned = true;
        } else {
            (void)hipGetLastError();
            np = new T[n]();
            is_pinned = false;
        }
        if (ptr_ && size_ > 0) std::memcpy(np, ptr_, size_ * sizeof(T));
        if (is_pinned && n > size_) std::memset(np + size_, 0, (n - size_) * sizeof(T));
        release();
        ptr_ = np;
        cap_ = n;
        size_ = n;
        pinned_ = is_pinned;
    }

    void clear() noexcept { size_ = 0; }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }
    bool is_pinned() const noexcept { return pinned_; }

    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }
};

// Coherent GPU-mapped host frame pair (TX/RX) for BF16 decode joins.
// Mirrors strix::dist::MappedReduction::Storage (hipHostMallocMapped | hipHostMallocCoherent).
// Eliminates HIP payload D2H/H2D staging copies and host BF16 scalar loops; note that
// exchange_bf16_raw (flash_fast.cuh) still copies the packed BF16 payload through its own tx_/rx_ frame buffers.
class MappedJoinFrame {
    struct Slot {
        std::uint16_t* cpu = nullptr;
        std::uint16_t* gpu = nullptr;

        void alloc(std::size_t n_elems) {
            release();
            if (n_elems == 0) return;
            const std::size_t bytes = n_elems * sizeof(std::uint16_t);
            hipError_t st = hipHostMalloc(reinterpret_cast<void**>(&cpu), bytes,
                                          hipHostMallocMapped | hipHostMallocCoherent);
            if (st != hipSuccess) {
                cpu = nullptr;
                throw std::runtime_error(std::string("nano_mapped_join: hipHostMalloc failed: ") +
                                         hipGetErrorString(st));
            }
            st = hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu), cpu, 0);
            if (st != hipSuccess) {
                (void)hipHostFree(cpu);
                cpu = nullptr;
                gpu = nullptr;
                throw std::runtime_error(std::string("nano_mapped_join: hipHostGetDevicePointer failed: ") +
                                         hipGetErrorString(st));
            }
            std::memset(cpu, 0, bytes);
        }

        void release() noexcept {
            if (cpu) {
                (void)hipHostFree(cpu);
                cpu = nullptr;
            }
            gpu = nullptr;
        }
    };

    Slot tx_;
    Slot rx_;
    std::size_t cap_elems_ = 0;

public:
    MappedJoinFrame() = default;
    ~MappedJoinFrame() { release(); }

    MappedJoinFrame(const MappedJoinFrame&) = delete;
    MappedJoinFrame& operator=(const MappedJoinFrame&) = delete;

    void ensure(std::size_t n_elems) {
        if (n_elems <= cap_elems_) return;
        cap_elems_ = 0;
        tx_.alloc(n_elems);
        rx_.alloc(n_elems);
        cap_elems_ = n_elems;
    }

    void release() noexcept {
        tx_.release();
        rx_.release();
        cap_elems_ = 0;
    }

    std::size_t capacity() const noexcept { return cap_elems_; }
    std::uint16_t* tx_cpu() noexcept { return tx_.cpu; }
    std::uint16_t* tx_gpu() noexcept { return tx_.gpu; }
    std::uint16_t* rx_cpu() noexcept { return rx_.cpu; }
    std::uint16_t* rx_gpu() noexcept { return rx_.gpu; }
};

// Bit-exact RNE FP32 -> BF16 pack matching flash_fast.cuh:2348-2357 and weight::scalar_float::bf16_round.
// Supports 1 or 2 contiguous device buffers (e.g. MoE latent + shared expert fused join).
static __global__ void pack_bf16_pair_kernel(const float* __restrict__ src1, std::size_t n1,
                                             const float* __restrict__ src2, std::size_t n2,
                                             std::uint16_t* __restrict__ dst_bf16) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = n1 + n2;
    if (i >= total) return;
    const float v = (i < n1) ? src1[i] : src2[i - n1];
    unsigned u = weight::scalar_float::f2u(v);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    dst_bf16[i] = static_cast<std::uint16_t>(u >> 16U);
}

// Bit-exact BF16 decode + FP32 sum matching flash_fast.cuh:2385-2390:
// dst[i] = fp32(local_bf16[i]) + fp32(remote_bf16[i]).
// Because both ranks quantize their local contribution to BF16 first, the sum is strictly commutative.
static __global__ void sum_bf16_pair_kernel(const std::uint16_t* __restrict__ local_bf16,
                                            const std::uint16_t* __restrict__ remote_bf16,
                                            float* __restrict__ dst1, std::size_t n1,
                                            float* __restrict__ dst2, std::size_t n2) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = n1 + n2;
    if (i >= total) return;
    const float lv = weight::scalar_float::u2f(static_cast<unsigned>(local_bf16[i]) << 16U);
    const float rv = weight::scalar_float::u2f(static_cast<unsigned>(remote_bf16[i]) << 16U);
    const float sum = lv + rv;
    if (i < n1) dst1[i] = sum;
    else dst2[i - n1] = sum;
}

static inline void launch_pack_bf16_pair(hipStream_t stream,
                                         const float* src1, std::size_t n1,
                                         const float* src2, std::size_t n2,
                                         std::uint16_t* dst_bf16) {
    const std::size_t total = n1 + n2;
    if (total == 0) return;
    constexpr unsigned kThreads = 256U;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1U) / kThreads);
    pack_bf16_pair_kernel<<<blocks, kThreads, 0, stream>>>(src1, n1, src2, n2, dst_bf16);
}

static inline void launch_sum_bf16_pair(hipStream_t stream,
                                        const std::uint16_t* local_bf16,
                                        const std::uint16_t* remote_bf16,
                                        float* dst1, std::size_t n1,
                                        float* dst2, std::size_t n2) {
    const std::size_t total = n1 + n2;
    if (total == 0) return;
    constexpr unsigned kThreads = 256U;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1U) / kThreads);
    sum_bf16_pair_kernel<<<blocks, kThreads, 0, stream>>>(local_bf16, remote_bf16, dst1, n1, dst2, n2);
}

}  // namespace strix::hip::core::nano_mapped_join
