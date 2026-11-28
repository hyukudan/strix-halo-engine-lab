#pragma once
#include "../../core/compressed_index_selection.hpp"
#include "core/hc_core.hpp"

namespace strix::glm::rtxpf {
using ::strix::cuda::core::trellis_ops::DsaIndex;

inline constexpr char identity[] = "glm-pf-rtx-native-v1";
inline constexpr char cutlass_identity[] = "glm-pf-rtx-native-v1-c1";
inline constexpr char kda_identity[] = "glm-pf-rtx-native-v1-kda32";
inline constexpr char head_identity[] = "glm-dec-rtx-native-v1-head-k6-f32seq";
inline constexpr const char* dsa_identity="glm-pf-rtx-native-v1-dsa64-f32idx";
inline constexpr const char* dsa_mma_index_identity="glm-pf-rtx-native-v1-dsa64-mmaidx";
inline constexpr const char* dsa_index_ids[] = {
    dsa_identity,
    dsa_mma_index_identity,
    "glm-pf-rtx-native-v2-dsa64-mmap-f32s",
    "glm-pf-rtx-native-v2-dsa64-f32p-mmas",
    "glm-pf-rtx-native-v2-dsa64-tf32x3p-bf16x3s",
};
inline constexpr const char* mtp_identity="glm-pf-rtx-native-v1-mtp45-f32idx";
inline constexpr unsigned mtp_layer = 45;
inline constexpr unsigned head_hidden = 4096;
inline constexpr unsigned head_vocab = 154880;
inline constexpr unsigned head_bits = 6;

template <class Arithmetic>
struct HcOperationPlan {
    static constexpr unsigned hidden = head_hidden;
    static constexpr float mix_epsilon = 1.e-6f;
    static constexpr float norm_epsilon = 1.e-5f;
    using Form = ::strix::core::hc::PackedForm<Arithmetic, ::strix::core::hc::PackedInput::projected, 20>;
};
}
