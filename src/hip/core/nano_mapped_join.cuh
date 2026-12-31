#pragma once
// Pinned host staging and default-on GPU-mapped coherent BF16 decode join helpers for Nano EP2/TP2 (override with =0).
// Mirrors the UMA coherent frame pattern in strix::dist::MappedReduction (include/strix/dist/mapped_reduction_hip.hpp)
// while keeping kernels static in src/hip/core/ so multiple TUs never collide and layering stays clean.

#include <hip/hip_runtime.h>

#include "strix/dist/deadline.hpp"
#include "strix/dist/int8_g256_wire_hip.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/argmax_status.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <span>
#include <tuple>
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
    std::uint64_t* flag_cpu_ = nullptr;
    std::uint64_t* flag_gpu_ = nullptr;
    std::uint64_t done_seq_ = 0;
    std::size_t cap_elems_ = 0;

    static void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }

    void ensure_flag() {
        if (flag_cpu_ != nullptr) return;
        hipError_t st = hipHostMalloc(reinterpret_cast<void**>(&flag_cpu_), 64U,
                                      hipHostMallocMapped | hipHostMallocCoherent);
        if (st != hipSuccess) {
            flag_cpu_ = nullptr;
            throw std::runtime_error(std::string("nano_mapped_join: hipHostMalloc flag failed: ") +
                                     hipGetErrorString(st));
        }
        st = hipHostGetDevicePointer(reinterpret_cast<void**>(&flag_gpu_), flag_cpu_, 0);
        if (st != hipSuccess) {
            (void)hipHostFree(flag_cpu_);
            flag_cpu_ = nullptr;
            flag_gpu_ = nullptr;
            throw std::runtime_error(std::string("nano_mapped_join: hipHostGetDevicePointer flag failed: ") +
                                     hipGetErrorString(st));
        }
        *flag_cpu_ = 0U;
        done_seq_ = 0U;
    }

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
        ensure_flag();
        cap_elems_ = n_elems;
    }

    void release() noexcept {
        tx_.release();
        rx_.release();
        if (flag_cpu_) {
            (void)hipHostFree(flag_cpu_);
            flag_cpu_ = nullptr;
        }
        flag_gpu_ = nullptr;
        done_seq_ = 0;
        cap_elems_ = 0;
    }

    // Stream-ordered system-scope completion signal (avoids blocking hipStreamSynchronize ioctl/futex).
    hipError_t signal_tx_ready(hipStream_t stream) noexcept {
        if (flag_gpu_ == nullptr) return hipErrorNotInitialized;
        const std::uint64_t target = done_seq_ + 1U;
        const hipError_t st = hipStreamWriteValue64(stream, flag_gpu_, target, 0U);
        if (st == hipSuccess) done_seq_ = target;
        return st;
    }

    // Low-latency bounded spin on the coherent completion flag; falls back to hipStreamSynchronize on timeout.
    hipError_t wait_tx_ready(hipStream_t stream, unsigned spin_us = 2000U) noexcept {
        if (flag_cpu_ == nullptr) return hipStreamSynchronize(stream);
        const std::uint64_t target = done_seq_;
        if (__atomic_load_n(flag_cpu_, __ATOMIC_ACQUIRE) >= target) return hipSuccess;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
        const bool ready = strix::dist::wait_until(
            deadline,
            [&] { return __atomic_load_n(flag_cpu_, __ATOMIC_ACQUIRE) >= target; },
            [] { return false; },
            [] { cpu_pause(); });
        return ready ? hipSuccess : hipStreamSynchronize(stream);
    }

    std::size_t capacity() const noexcept { return cap_elems_; }
    std::uint16_t* tx_cpu() noexcept { return tx_.cpu; }
    std::uint16_t* tx_gpu() noexcept { return tx_.gpu; }
    std::uint16_t* rx_cpu() noexcept { return rx_.cpu; }
    std::uint16_t* rx_gpu() noexcept { return rx_.gpu; }
};

// One stream owns the frame and route IDs. Pack -> callback -> sum orders reuse
// without a producer-side wait. Request addresses remain stable across inserts.
class StreamJoin : public MappedJoinFrame {
    using Exchange = std::function<void(std::span<const unsigned>, const std::uint16_t*,
                                        std::uint16_t*, std::size_t)>;
    using Abort = std::function<void(const std::string&)>;
    struct Request {
        StreamJoin* owner;
        unsigned tag;
        std::size_t ids, words;
    };
    std::map<std::tuple<unsigned, std::size_t, std::size_t>, Request> requests_;
    PinnedHostBuffer<unsigned> routes_;
    Exchange exchange_;
    Abort abort_;
    std::exception_ptr error_;

    static void run(void* data) noexcept {
        const auto& r = *static_cast<Request*>(data);
        auto& self = *r.owner;
        if (self.error_) return;
        try {
            const std::span<const unsigned> ids = r.ids
                ? std::span<const unsigned>(self.routes_.data(), r.ids)
                : std::span<const unsigned>(&r.tag, 1);
            self.exchange_(ids, self.tx_cpu(), self.rx_cpu(), r.words);
        } catch (...) {
            self.error_ = std::current_exception();
            try { self.abort_("stream join exchange failed"); } catch (...) {}
        }
    }

public:
    void prepare(std::size_t words, std::size_t ids, Exchange exchange, Abort abort) {
        ensure(words);
        routes_.resize(ids);
        exchange_ = std::move(exchange);
        abort_ = std::move(abort);
    }

    hipError_t submit(hipStream_t stream, unsigned tag, const unsigned* ids,
                      std::size_t count, std::size_t words) {
        if (words > capacity() || count > routes_.size() || (count && !ids))
            return hipErrorInvalidValue;
        if (count) {
            const auto status = hipMemcpyAsync(routes_.data(), ids, count * sizeof(unsigned),
                                               hipMemcpyDeviceToHost, stream);
            if (status != hipSuccess) return status;
        }
        auto& request = requests_.try_emplace(std::make_tuple(tag, count, words),
                                               Request{this, tag, count, words}).first->second;
        return hipLaunchHostFunc(stream, run, &request);
    }

    // Called after the owning stream has drained, before using the host link again.
    void check() const {
        if (error_) std::rethrow_exception(error_);
    }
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

static __device__ __forceinline__ std::uint32_t pack_bf16_2(float a, float b) noexcept {
    unsigned ua = weight::scalar_float::f2u(a);
    ua += 0x7FFFU + ((ua >> 16U) & 1U);
    unsigned ub = weight::scalar_float::f2u(b);
    ub += 0x7FFFU + ((ub >> 16U) & 1U);
    return (ua >> 16U) | (ub & 0xFFFF0000U);
}

static __global__ __launch_bounds__(128) void pack_bf16_pair_vec4_kernel(
    const float* __restrict__ src1, std::size_t v1,
    const float* __restrict__ src2, std::size_t v_total,
    std::uint16_t* __restrict__ dst_bf16) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v_total) return;
    const float4 v = (i < v1)
        ? reinterpret_cast<const float4*>(src1)[i]
        : reinterpret_cast<const float4*>(src2)[i - v1];
    reinterpret_cast<uint2*>(dst_bf16)[i] = uint2{pack_bf16_2(v.x, v.y), pack_bf16_2(v.z, v.w)};
}

static __global__ __launch_bounds__(128) void sum_bf16_pair_vec4_kernel(
    const std::uint16_t* __restrict__ local_bf16,
    const std::uint16_t* __restrict__ remote_bf16,
    float* __restrict__ dst1, std::size_t v1,
    float* __restrict__ dst2, std::size_t v_total) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v_total) return;
    const uint2 lw = reinterpret_cast<const uint2*>(local_bf16)[i];
    const uint2 rw = reinterpret_cast<const uint2*>(remote_bf16)[i];
    auto sum2 = [](unsigned l, unsigned r) -> float2 {
        const float l0 = weight::scalar_float::u2f(l << 16U);
        const float r0 = weight::scalar_float::u2f(r << 16U);
        const float l1 = weight::scalar_float::u2f(l & 0xFFFF0000U);
        const float r1 = weight::scalar_float::u2f(r & 0xFFFF0000U);
        return float2{l0 + r0, l1 + r1};
    };
    const float2 p0 = sum2(lw.x, rw.x);
    const float2 p1 = sum2(lw.y, rw.y);
    const float4 out{p0.x, p0.y, p1.x, p1.y};
    if (i < v1) reinterpret_cast<float4*>(dst1)[i] = out;
    else reinterpret_cast<float4*>(dst2)[i - v1] = out;
}

static inline void launch_pack_bf16_pair(hipStream_t stream,
                                         const float* src1, std::size_t n1,
                                         const float* src2, std::size_t n2,
                                         std::uint16_t* dst_bf16) {
    const std::size_t total = n1 + n2;
    if (total == 0) return;
    const bool contig = (n2 == 0U || src2 == src1 + n1);
    const bool aligned_vec4 =
        ((total & 3U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(src1) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dst_bf16) & 7U) == 0U) &&
        (contig || (src2 != nullptr && (n1 & 3U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(src2) & 15U) == 0U));
    if (aligned_vec4) {
        const std::size_t v_total = total >> 2U;
        const std::size_t v1 = contig ? v_total : (n1 >> 2U);
        constexpr unsigned kThreads = 128U;
        const unsigned blocks = static_cast<unsigned>((v_total + kThreads - 1U) / kThreads);
        pack_bf16_pair_vec4_kernel<<<blocks, kThreads, 0, stream>>>(src1, v1, src2, v_total, dst_bf16);
        return;
    }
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
    const bool contig = (n2 == 0U || dst2 == dst1 + n1);
    const bool aligned_vec4 =
        ((total & 3U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dst1) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(local_bf16) & 7U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(remote_bf16) & 7U) == 0U) &&
        (contig || (dst2 != nullptr && (n1 & 3U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(dst2) & 15U) == 0U));
    if (aligned_vec4) {
        const std::size_t v_total = total >> 2U;
        const std::size_t v1 = contig ? v_total : (n1 >> 2U);
        constexpr unsigned kThreads = 128U;
        const unsigned blocks = static_cast<unsigned>((v_total + kThreads - 1U) / kThreads);
        sum_bf16_pair_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
            local_bf16, remote_bf16, dst1, v1, dst2, v_total);
        return;
    }
    constexpr unsigned kThreads = 256U;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1U) / kThreads);
    sum_bf16_pair_kernel<<<blocks, kThreads, 0, stream>>>(local_bf16, remote_bf16, dst1, n1, dst2, n2);
}

// Eligibility check for GPU INT8_G256 pair pack/sum:
// - contiguous single/fused buffers require (n1 + n2) % 256 == 0 and 16B float4 alignment on buf1;
// - non-contiguous split pairs require both n1 and n2 divisible by 256 and 16B alignment on both pointers.
[[nodiscard]] inline bool can_use_int8_g256_pair(const float* buf1, std::size_t n1,
                                                 const float* buf2, std::size_t n2) noexcept {
    constexpr std::size_t kG = strix::pair::int8_g256_wire::kGroupElems;
    const std::size_t total = n1 + n2;
    if (total == 0U || (total % kG) != 0U) return false;
    if (buf1 == nullptr || (reinterpret_cast<std::uintptr_t>(buf1) & 15U) != 0U) return false;
    if (n2 == 0U) return true;
    if (buf2 == nullptr) return false;
    if (buf2 == buf1 + n1) return true;
    return (n1 % kG) == 0U && (n2 % kG) == 0U &&
           (reinterpret_cast<std::uintptr_t>(buf2) & 15U) == 0U;
}

// Single-wave (32 threads/group, zero LDS, zero __syncthreads()) split-buffer INT8_G256 pack
// matching strix::dist::pack_int8_g256 bit-for-bit.
static __global__ __launch_bounds__(32) void pack_int8_g256_split_pair_kernel(
    const float* __restrict__ src1, unsigned groups1,
    const float* __restrict__ src2, unsigned total_groups,
    float* __restrict__ dst) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float* base = (g < groups1)
        ? (src1 + static_cast<std::size_t>(g) * 256U)
        : (src2 + static_cast<std::size_t>(g - groups1) * 256U);
    const auto* src4 = reinterpret_cast<const float4*>(base);
    const float4 v0 = src4[t];
    const float4 v1 = src4[t + 32U];
    const float p0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    const float p1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    float peak = fmaxf(p0, p1);
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
    const float raw_scale = (peak <= 65504.0F * 127.0F) ? (peak / 127.0F) : 65504.0F;
    const __half h_scale = __float2half(fminf(65504.0F, fmaxf(raw_scale, 0x1p-24F)));
    const float inv = 1.0F / __half2float(h_scale);
    auto* dst_u32 = reinterpret_cast<unsigned*>(dst);
    const std::size_t out_base = static_cast<std::size_t>(g) * 64U;
    dst_u32[out_base + t] = strix::dist::pack_int8_g256_q4(v0, inv);
    dst_u32[out_base + t + 32U] = strix::dist::pack_int8_g256_q4(v1, inv);
    if (t == 0U) {
        auto* scales = reinterpret_cast<__half*>(dst + static_cast<std::size_t>(total_groups) * 64U);
        scales[g] = h_scale;
        if (g + 1U == total_groups && (total_groups & 1U)) scales[total_groups] = __float2half(0.0F);
    }
}

// Single-wave (32 threads/group, 2x MLP) split-buffer INT8_G256 sum matching strix::dist::sum_mapped_int8_g256.
static __global__ __launch_bounds__(32) void sum_int8_g256_split_pair_kernel(
    const float* __restrict__ local,
    const float* __restrict__ remote,
    float* __restrict__ dst1, unsigned groups1,
    float* __restrict__ dst2, unsigned total_groups) {
    const unsigned g = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t in_base = static_cast<std::size_t>(g) * 64U;
    const float l_scale = __half2float(reinterpret_cast<const __half*>(local + static_cast<std::size_t>(total_groups) * 64U)[g]);
    const float r_scale = __half2float(reinterpret_cast<const __half*>(remote + static_cast<std::size_t>(total_groups) * 64U)[g]);
    const auto* l_u32 = reinterpret_cast<const unsigned*>(local);
    const auto* r_u32 = reinterpret_cast<const unsigned*>(remote);
    const unsigned lw0 = l_u32[in_base + t];
    const unsigned rw0 = r_u32[in_base + t];
    const unsigned lw1 = l_u32[in_base + t + 32U];
    const unsigned rw1 = r_u32[in_base + t + 32U];
    float* base = (g < groups1)
        ? (dst1 + static_cast<std::size_t>(g) * 256U)
        : (dst2 + static_cast<std::size_t>(g - groups1) * 256U);
    auto* dst4 = reinterpret_cast<float4*>(base);
    dst4[t] = strix::dist::sum_int8_g256_4(lw0, rw0, l_scale, r_scale);
    dst4[t + 32U] = strix::dist::sum_int8_g256_4(lw1, rw1, l_scale, r_scale);
}

// Reuses strix::dist::launch_pack_int8_g256 directly whenever the pair is contiguous (e.g. fused MoE+shared buffer).
static inline void launch_pack_int8_g256_pair(hipStream_t stream,
                                              const float* src1, std::size_t n1,
                                              const float* src2, std::size_t n2,
                                              std::uint16_t* dst_wire) {
    const std::size_t total = n1 + n2;
    if (total == 0U) return;
    const unsigned total_groups = static_cast<unsigned>(total / strix::pair::int8_g256_wire::kGroupElems);
    if (n2 == 0U || src2 == src1 + n1) {
        strix::dist::launch_pack_int8_g256(stream, src1, reinterpret_cast<float*>(dst_wire), total_groups);
    } else {
        const unsigned groups1 = static_cast<unsigned>(n1 / strix::pair::int8_g256_wire::kGroupElems);
        pack_int8_g256_split_pair_kernel<<<total_groups, 32U, 0, stream>>>(
            src1, groups1, src2, total_groups, reinterpret_cast<float*>(dst_wire));
    }
}

// Reuses strix::dist::launch_sum_mapped_int8_g256 directly whenever the pair is contiguous.
static inline void launch_sum_int8_g256_pair(hipStream_t stream,
                                             const std::uint16_t* local_wire,
                                             const std::uint16_t* remote_wire,
                                             float* dst1, std::size_t n1,
                                             float* dst2, std::size_t n2) {
    const std::size_t total = n1 + n2;
    if (total == 0U) return;
    const unsigned total_groups = static_cast<unsigned>(total / strix::pair::int8_g256_wire::kGroupElems);
    if (n2 == 0U || dst2 == dst1 + n1) {
        strix::dist::launch_sum_mapped_int8_g256(
            stream,
            reinterpret_cast<const float*>(local_wire),
            reinterpret_cast<const float*>(remote_wire),
            dst1, total_groups);
    } else {
        const unsigned groups1 = static_cast<unsigned>(n1 / strix::pair::int8_g256_wire::kGroupElems);
        sum_int8_g256_split_pair_kernel<<<total_groups, 32U, 0, stream>>>(
            reinterpret_cast<const float*>(local_wire),
            reinterpret_cast<const float*>(remote_wire),
            dst1, groups1, dst2, total_groups);
    }
}

// Exact split-vocab winner wire. The local error is common to the batch.
// A single work item merges the small frame so the sticky flag has one writer.
using Winner = std::uint64_t;

static __global__ void pack_winners(const float* scores, const unsigned* ids, const unsigned* error,
                                    Winner* tx, unsigned rows) {
    for (unsigned i = threadIdx.x; i < rows; i += blockDim.x)
        tx[i] = strix::pair::argmax_pack(__builtin_bit_cast(unsigned, scores[i]), ids[i], *error != 0U);
}

static __global__ void merge_winners(const Winner* rx, float* scores, unsigned* ids,
                                     unsigned* error, unsigned rows) {
    unsigned bad = *error;
    for (unsigned i = 0; i < rows; ++i) {
        const auto word = rx[i];
        const auto id = static_cast<unsigned>(word >> 32U);
        const float score = __builtin_bit_cast(float, static_cast<unsigned>(word));
        if (id == strix::pair::kNonFiniteId || ids[i] == strix::pair::kNonFiniteId) {
            bad = 1U;
        } else if (strix::pair::argmax_take_peer(scores[i], ids[i], score, id)) {
            scores[i] = score;
            ids[i] = id;
        }
    }
    *error = bad;
}

// Same serialized bytes and FNV-1a as dist::frame_checksum. One thread
// publishes the tag into coherent staging before the TX-ready signal.
static __global__ void route_checksum_kernel(const unsigned* ids, std::size_t count, unsigned* tag) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(ids);
    unsigned hash = 2166136261U;
    for (std::size_t i = 0; i < count * sizeof(unsigned); ++i)
        hash = (hash ^ bytes[i]) * 16777619U;
    *tag = hash;
}

}  // namespace strix::hip::core::nano_mapped_join
