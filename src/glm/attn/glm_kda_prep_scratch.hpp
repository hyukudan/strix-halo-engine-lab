#pragma once
// Sizing of the shared-prep KDA workspace W[row][head] = {qs[128], ks[128], ds[128], vs[128], beta}
// (kda_prep_kernel, glm_attn_fast.hip). Plain C++ so host tests share the number with the device launcher.
#include <cstddef>

namespace strix::glm::fast {

inline constexpr unsigned kKdaPrepHeadDim = 128;
inline constexpr std::size_t kKdaPrepRowHeadFloats = 4U * kKdaPrepHeadDim + 1U;

// Floats for `rows` independent rows (kda_step) or positions (kda_steps_seq) of `heads` heads.
[[nodiscard]] constexpr std::size_t kda_prep_floats(unsigned heads, unsigned rows) noexcept {
    return static_cast<std::size_t>(rows) * heads * kKdaPrepRowHeadFloats;
}

// The execution owner's view of its scratch; data == nullptr or floats too small refuses the shared-prep lanes.
struct KdaPrepWork {
    float* data = nullptr;
    std::size_t floats = 0U;
};

}  // namespace strix::glm::fast
