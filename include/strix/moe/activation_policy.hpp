#pragma once
// MoE activation policy: the SwiGLU clamp trait shared by every family that clamps (DS41 ds41_moe.hpp swiglu_clamped,
// GLM-5 glm_host.hpp swiglu). gate is clamped from above, up on both sides; NaN inputs pass through.
// A limit of +infinity is NONE (every comparison is false), e.g. an unclamped shared expert. The silu expression and its exp
// stay the family's math (they differ in bits between families); only the clamp is the shared trait.
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_MOE_ACT_HD __host__ __device__
#else
#define STRIX_MOE_ACT_HD
#endif

namespace strix::moe {

enum class ExpertActivation : std::uint8_t { softcapped_swiglu, gelu_tanh, relu2 };

STRIX_MOE_ACT_HD inline constexpr bool is_unary(ExpertActivation form) {
    return form == ExpertActivation::relu2;
}

inline constexpr float kSwigluNoClamp = std::numeric_limits<float>::infinity();

struct SwigluClamped {
    float gate;
    float up;
};
STRIX_MOE_ACT_HD inline SwigluClamped swiglu_clamp(float gate, float up, float gate_cap, float up_cap) {
    return {gate > gate_cap ? gate_cap : gate, up < -up_cap ? -up_cap : (up > up_cap ? up_cap : up)};
}
STRIX_MOE_ACT_HD inline SwigluClamped swiglu_clamp(float gate, float up, float limit) {
    return swiglu_clamp(gate, up, limit, limit);
}

// Multiplying a separately computed sigmoid preserves this form's rounding.
template <class Math>
STRIX_MOE_ACT_HD inline float swiglu_sigmoid_product(float gate, float up) {
    return (gate * (1.0F / (1.0F + Math::exp(-gate)))) * up;
}

// The gate/up sums stay in FP32 through this epilogue. The caller
// chooses the down projection's operand encoding.
template <class Math>
struct GeluTanh {
    STRIX_MOE_ACT_HD float operator()(float gate, float up) const {
        const float cube = (gate * gate) * gate;
        const float transformed = 0.79788456080286535588F * (gate + 0.044715F * cube);
        return ((0.5F * gate) * (1.0F + Math::tanh(transformed))) * up;
    }
};

// The sigmoid operates on the raw gate. Only the linear gate factor
// and the up projection are softcapped.
template <class Math>
struct SoftcappedSwiglu {
    float gate_cap;
    float up_cap;

    STRIX_MOE_ACT_HD float operator()(float gate, float up) const {
        const float capped_gate = gate_cap * Math::tanh(gate / gate_cap);
        const float capped_up = up_cap * Math::tanh(up / up_cap);
        const float sigmoid = 1.0F / (1.0F + Math::exp(-gate));
        return (capped_gate * sigmoid) * capped_up;
    }
};

// Unary squared ReLU: max(0, u)^2 (width = inter, no gate_proj half).
// Negative and -0 inputs map to +0.0F; NaN passes through.
struct Relu2 {
    STRIX_MOE_ACT_HD float operator()(float up) const {
        const float r = up <= 0.0F ? 0.0F : up;
        return r * r;
    }
};

}  // namespace strix::moe
