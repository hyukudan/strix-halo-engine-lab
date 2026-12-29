#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_Q8_1_HD __host__ __device__
#else
#define STRIX_Q8_1_HD
#endif

namespace strix::core {

struct Q8_1ReuseKey {
    const void* x_ptr{};
    std::uint64_t activation_gen{};
    int rows{};
    int k{};
    std::uintptr_t stream_id{};
    std::uint64_t scratch_gen{};
    int padded_tile{};

    [[nodiscard]] STRIX_Q8_1_HD constexpr bool valid() const noexcept {
        return x_ptr != nullptr && activation_gen != 0 && rows > 0 && k > 0 &&
               scratch_gen != 0 && padded_tile > 0;
    }
};

// One serialized guard per scratch buffer. Give each new activation (including
// layer/request changes) a fresh generation even when its address is unchanged.
// Invalidate before recycling generations or stream IDs. The caller orders
// device accesses across streams. Stream ID zero can denote the default stream.
class Q8_1ReuseGuard {
    Q8_1ReuseKey saved_{};

public:
    STRIX_Q8_1_HD constexpr Q8_1ReuseGuard() noexcept = default;
    Q8_1ReuseGuard(const Q8_1ReuseGuard&) = delete;
    Q8_1ReuseGuard& operator=(const Q8_1ReuseGuard&) = delete;

    // Call before every overlapping write, including a new quantization.
    STRIX_Q8_1_HD constexpr void invalidate() noexcept {
        saved_ = {};
    }

    // Publish only after successful quantization ordered before its consumers.
    STRIX_Q8_1_HD constexpr void record_quantized(const Q8_1ReuseKey& key) noexcept {
        saved_ = key.valid() ? key : Q8_1ReuseKey{};
    }

    [[nodiscard]] STRIX_Q8_1_HD constexpr bool skip_quant(const Q8_1ReuseKey& key) noexcept {
        if (key.valid() && saved_.x_ptr == key.x_ptr &&
            saved_.activation_gen == key.activation_gen && saved_.rows == key.rows &&
            saved_.k == key.k && saved_.stream_id == key.stream_id &&
            saved_.scratch_gen == key.scratch_gen && saved_.padded_tile == key.padded_tile)
            return true;
        invalidate();
        return false;
    }
};

}  // namespace strix::core

#undef STRIX_Q8_1_HD
