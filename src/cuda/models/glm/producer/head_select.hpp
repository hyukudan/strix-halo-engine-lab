#pragma once
// Deterministic greedy selection shared by the device argmax and host checks.
// Order: logit descending, then vocabulary ID ascending. Numeric equality
// (so +0 == -0) is a tie; nonfinite logits never win and reject the token.
#include "strix/head_argmax.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#ifdef __CUDACC__
#define GLM_HOST_DEVICE __host__ __device__
#else
#define GLM_HOST_DEVICE
#endif
namespace strix::glm::rtxpf::producer {
inline constexpr std::uint32_t no_token = ::strix::head_argmax::kNone;
GLM_HOST_DEVICE inline bool head_better(float a, std::uint32_t ia, float b, std::uint32_t ib) {
    return ::strix::head_argmax::better(a, ia, b, ib);
}
struct HeadChoice {std::uint32_t token=no_token;std::uint32_t nonfinite=0;float logit=0;};
inline HeadChoice head_argmax(std::span<const float> logits) {
    const auto pick = ::strix::head_argmax::reference(logits);
    return {pick.index, pick.nonfinite, pick.value};
}
// The only accepted outcome: a finite winner and no nonfinite logits.
inline std::uint32_t accept_choice(const HeadChoice& c){
    if(c.nonfinite)throw std::runtime_error("nonfinite logits; token rejected");
    if(c.token==no_token)throw std::runtime_error("empty logits; token rejected");
    return c.token;
}
}
