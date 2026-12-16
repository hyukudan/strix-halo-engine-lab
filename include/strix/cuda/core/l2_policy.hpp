#pragma once

// Shared CUDA L2 cache access policy window helpers (cudaStreamAttributeAccessPolicyWindow).
// Pure cache residency hints: never alter arithmetic or rounding (100% bit-exact).
// Fail-closed no-op on devices or runtimes without access policy window support.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <utility>

#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#include "strix/env_flags.hpp"
#define STRIX_CUDA_L2_POLICY_HAS_RUNTIME 1
#endif

namespace strix::cuda::core::l2 {

struct WindowPlan {
    const void* base = nullptr;
    std::size_t bytes = 0;
    float hit_ratio = 0.0F;
    bool active = false;
};

// Plans a persisting L2 window bounded by the hardware max access-policy window and persisting L2 set-aside.
// When the buffer exceeds `max_persisting`, scales `hit_ratio` down proportionally so lines do not thrash the set-aside.
[[nodiscard]] constexpr WindowPlan plan_persisting_window(const void* base, std::size_t bytes, std::size_t max_window,
                                                          std::size_t max_persisting,
                                                          float requested_hit_ratio = 1.0F) noexcept {
    if (base == nullptr || bytes == 0U || max_window == 0U || max_persisting == 0U || !(requested_hit_ratio > 0.0F))
        return {};
    const std::size_t clamped = bytes < max_window ? bytes : max_window;
    const float capped_req = requested_hit_ratio < 1.0F ? requested_hit_ratio : 1.0F;
    const float ratio = clamped <= max_persisting
                            ? capped_req
                            : (capped_req < static_cast<float>(max_persisting) / static_cast<float>(clamped)
                                   ? capped_req
                                   : static_cast<float>(max_persisting) / static_cast<float>(clamped));
    if (!(ratio > 0.0F)) return {};
    return {base, clamped, ratio, true};
}

// Plans a streaming L2 window (evict-first hint) for one-shot cold weight reads so hot activations/KV stay in L2.
[[nodiscard]] constexpr WindowPlan plan_streaming_window(const void* base, std::size_t bytes,
                                                         std::size_t max_window) noexcept {
    if (base == nullptr || bytes == 0U || max_window == 0U) return {};
    const std::size_t clamped = bytes < max_window ? bytes : max_window;
    return {base, clamped, 1.0F, true};
}

#ifdef STRIX_CUDA_L2_POLICY_HAS_RUNTIME

inline bool hint_ok(cudaError_t status) noexcept {
    if (status == cudaSuccess) return true;
    if (cudaPeekAtLastError() == status) (void)cudaGetLastError();
    return false;
}

struct DeviceLimits {
    std::size_t max_window = 0;
    std::size_t max_persisting = 0;
};

[[nodiscard]] inline DeviceLimits current_device_limits() noexcept {
    static std::atomic<int> max_window_cache[64]{};
    static std::atomic<int> max_persist_cache[64]{};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return {};
    int win = max_window_cache[dev].load(std::memory_order_relaxed);
    if (win == 0) {
        int attr = 0;
        win = hint_ok(cudaDeviceGetAttribute(&attr, cudaDevAttrMaxAccessPolicyWindowSize, dev)) && attr > 0 ? attr : -1;
        max_window_cache[dev].store(win, std::memory_order_relaxed);
    }
    int persist = max_persist_cache[dev].load(std::memory_order_relaxed);
    if (persist == 0) {
        int attr = 0;
        persist = hint_ok(cudaDeviceGetAttribute(&attr, cudaDevAttrMaxPersistingL2CacheSize, dev)) && attr > 0 ? attr : -1;
        max_persist_cache[dev].store(persist, std::memory_order_relaxed);
    }
    return {win > 0 ? static_cast<std::size_t>(win) : 0U, persist > 0 ? static_cast<std::size_t>(persist) : 0U};
}

inline bool requested() noexcept {
    static const bool enabled = envcfg::flag("STRIX_CUDA_L2_PERSIST", false, EnvFlagMatch::exact);
    return enabled;
}

inline std::atomic<std::size_t> reserved[64]{};

inline std::size_t reservation() noexcept {
    int dev = -1;
    if (!requested() || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    return reserved[dev].load(std::memory_order_relaxed);
}

// Startup only, on the owning device before any graph capture.
inline void reserve_persisting_l2() noexcept {
    if (!requested() || cudaPeekAtLastError() != cudaSuccess) return;
    int dev = -1;
    if (!hint_ok(cudaGetDevice(&dev)) || dev < 0 || dev >= 64) return;
    const auto limits = current_device_limits();
    const auto bytes = std::min(limits.max_window, limits.max_persisting);
    std::size_t actual = 0;
    if (bytes && hint_ok(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes)) &&
        hint_ok(cudaDeviceGetLimit(&actual, cudaLimitPersistingL2CacheSize)))
        reserved[dev].store(actual, std::memory_order_relaxed);
}

// Call only after the last consumer has completed, outside capture.
inline void finish_phase() noexcept {
    if (reservation() && cudaPeekAtLastError() == cudaSuccess) hint_ok(cudaCtxResetPersistingL2Cache());
}

inline void reset_window(cudaStream_t stream) noexcept {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0U;
    attr.accessPolicyWindow.hitRatio = 0.0F;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaPeekAtLastError() == cudaSuccess)
        hint_ok(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
}

// RAII stream L2 access-policy window. Restores normal L2 policy on destruction.
class ScopedWindow {
public:
    ScopedWindow() = default;
    ~ScopedWindow() { reset(); }

    ScopedWindow(const ScopedWindow&) = delete;
    ScopedWindow& operator=(const ScopedWindow&) = delete;

    ScopedWindow(ScopedWindow&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr)), active_(std::exchange(other.active_, false)) {}
    ScopedWindow& operator=(ScopedWindow&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
            active_ = std::exchange(other.active_, false);
        }
        return *this;
    }

    [[nodiscard]] static ScopedWindow persisting(cudaStream_t stream, const void* base, std::size_t bytes,
                                                 float hit_ratio = 1.0F) noexcept {
        const auto bytes_reserved = reservation();
        if (!bytes_reserved) return {};
        const auto plan = plan_persisting_window(base, bytes, current_device_limits().max_window, bytes_reserved, hit_ratio);
        if (!plan.active) return {};
        return apply(stream, plan, cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
    }

    [[nodiscard]] static ScopedWindow streaming(cudaStream_t stream, const void* base, std::size_t bytes) noexcept {
        const auto limits = current_device_limits();
        const auto plan = plan_streaming_window(base, bytes, limits.max_window);
        if (!plan.active) return {};
        return apply(stream, plan, cudaAccessPropertyStreaming, cudaAccessPropertyNormal);
    }

    [[nodiscard]] bool active() const noexcept { return active_; }

    void reset() noexcept {
        if (!active_) return;
        reset_window(stream_);
        active_ = false;
        stream_ = nullptr;
    }

private:
    ScopedWindow(cudaStream_t stream, bool active) noexcept : stream_(stream), active_(active) {}

    [[nodiscard]] static ScopedWindow apply(cudaStream_t stream, const WindowPlan& plan, cudaAccessProperty hit_prop,
                                            cudaAccessProperty miss_prop) noexcept {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = const_cast<void*>(plan.base);
        attr.accessPolicyWindow.num_bytes = plan.bytes;
        attr.accessPolicyWindow.hitRatio = plan.hit_ratio;
        attr.accessPolicyWindow.hitProp = hit_prop;
        attr.accessPolicyWindow.missProp = miss_prop;
        cudaStreamCaptureStatus capture{};
        if (cudaPeekAtLastError() != cudaSuccess || !hint_ok(cudaStreamIsCapturing(stream, &capture)) ||
            capture != cudaStreamCaptureStatusNone ||
            !hint_ok(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr))) return {};
        return {stream, true};
    }

    cudaStream_t stream_ = nullptr;
    bool active_ = false;
};

#endif  // STRIX_CUDA_L2_POLICY_HAS_RUNTIME

}  // namespace strix::cuda::core::l2
