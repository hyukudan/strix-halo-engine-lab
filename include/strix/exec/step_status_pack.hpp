#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "strix/device/runtime.hpp"
#define STRIX_STEP_STATUS_HD __host__ __device__
#else
#define STRIX_STEP_STATUS_HD
#endif

namespace strix::exec {

// One writer after token selection and error reduction. Allocate the host slot
// once with the backend's pinned allocator. Enqueue one sizeof(StepStatusPack)
// D2H copy on the producer stream and await completion before reading or reusing it.
struct alignas(16) StepStatusPack {
    std::uint32_t token_id;
    std::uint8_t bad_flag;
    std::uint8_t eos_flag;
    std::uint16_t reserved;
    std::uint32_t pos;
    std::uint32_t padding;
};

static_assert(std::endian::native == std::endian::little, "Step status requires little-endian D2H");
static_assert(std::is_standard_layout_v<StepStatusPack> && std::is_trivially_copyable_v<StepStatusPack>);
static_assert(sizeof(StepStatusPack) == 16 && alignof(StepStatusPack) == 16);
static_assert(offsetof(StepStatusPack, token_id) == 0 && offsetof(StepStatusPack, bad_flag) == 4 &&
              offsetof(StepStatusPack, eos_flag) == 5 && offsetof(StepStatusPack, reserved) == 6 &&
              offsetof(StepStatusPack, pos) == 8 && offsetof(StepStatusPack, padding) == 12);

// Saturate wide error codes so narrowing can never turn a failure into success.
STRIX_STEP_STATUS_HD constexpr StepStatusPack pack_step_status(
    std::uint32_t token_id, std::uint32_t bad_flag, std::uint8_t eos_flag, std::uint32_t pos) noexcept {
    return {token_id, static_cast<std::uint8_t>(bad_flag > UINT8_MAX ? UINT8_MAX : bad_flag),
            eos_flag, 0, pos, 0};
}

// Optional single-writer device carry. On success pos names the next step.
// A terminal or failed step retains its position and original flags.
STRIX_STEP_STATUS_HD constexpr bool advance_step_position(StepStatusPack& status) noexcept {
    if (status.bad_flag || status.eos_flag) return false;
    if (status.pos == UINT32_MAX) {
        status.bad_flag = 1;
        return false;
    }
    ++status.pos;
    return true;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Keep alive through stream completion, including all replays of a captured copy.
class PinnedStepStatus {
public:
    PinnedStepStatus() {
        void* slot{};
#if defined(__HIPCC__)
        const auto result = hipHostMalloc(&slot, sizeof(StepStatusPack));
#else
        const auto result = cudaMallocHost(&slot, sizeof(StepStatusPack));
#endif
        device::native::check(result, "allocate pinned step status");
        host_ = static_cast<StepStatusPack*>(slot);
    }
    ~PinnedStepStatus() {
#if defined(__HIPCC__)
        (void)hipHostFree(host_);
#else
        (void)cudaFreeHost(host_);
#endif
    }
    PinnedStepStatus(const PinnedStepStatus&) = delete;
    PinnedStepStatus& operator=(const PinnedStepStatus&) = delete;

    void enqueue(const StepStatusPack* source, device::native::Stream stream) {
        device::native::copy(host_, source, sizeof(*host_), device::native::device_to_host, stream);
    }
    [[nodiscard]] StepStatusPack read_after_completion() const noexcept { return *host_; }

private:
    StepStatusPack* host_{};
};
#endif

}  // namespace strix::exec

#undef STRIX_STEP_STATUS_HD
