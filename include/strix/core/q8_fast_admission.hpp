#pragma once

#include <cstddef>
#include <climits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_Q8_FAST_HD __host__ __device__
#else
#define STRIX_Q8_FAST_HD
#endif

namespace strix::core::q8_fast {

enum class AdmissionReason {
    admitted,
    exact_override,
    not_fast,
    bf16_override,
    fp8_override,
    backend_unavailable,
    wrong_format,
    unsupported_t,
    invalid_k,
    overflow,
    insufficient_q,
    insufficient_scales
};

// Supply resolved policy and capability for the selected HIP or CUDA route.
// Capacities are usable bytes in independent buffers, zero for absent storage.
struct Request {
    std::size_t t{};
    std::size_t k{};
    std::size_t q_bytes{};
    std::size_t scale_bytes{};
    bool fast_profile{};
    bool backend_capable{};
    bool q8_0_soa{};
    bool force_exact{};
    bool force_bf16{};
    bool force_fp8{};
};

[[nodiscard]] STRIX_Q8_FAST_HD constexpr AdmissionReason admit(const Request &r) noexcept {
    using R = AdmissionReason;
    if (r.force_exact) return R::exact_override;
    if (!r.fast_profile) return R::not_fast;
    if (r.force_bf16) return R::bf16_override;
    if (r.force_fp8) return R::fp8_override;
    if (!r.backend_capable) return R::backend_unavailable;
    if (!r.q8_0_soa) return R::wrong_format;
    if (r.t != 8 && r.t != 16) return R::unsupported_t;
    if (!r.k || r.k % 64 != 0) return R::invalid_k;

    // act_q8_1.cuh forms the G64 base as unsigned(warp_id << 6).
    // The last index must fit unsigned and the byte count must fit size_t.
    if (r.k > static_cast<std::size_t>(-1) / r.t ||
        (r.t * r.k - 1) > UINT_MAX) return R::overflow;
    const auto count = r.t * r.k;
    if (r.q_bytes < count) return R::insufficient_q;
    // One FP32 scale per group. Divide first so this cannot exceed count.
    if (r.scale_bytes < (count / 64) * sizeof(float)) return R::insufficient_scales;
    return R::admitted;
}

} // namespace strix::core::q8_fast

#undef STRIX_Q8_FAST_HD
