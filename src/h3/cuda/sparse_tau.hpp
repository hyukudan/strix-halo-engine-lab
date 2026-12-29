#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace strix::h3::cuda {

inline constexpr float kSparseTauMin = 0.0F;
inline constexpr float kSparseTauMax = 1.0F;

inline void validate_sparse_tau(double tau) {
    if (!std::isfinite(tau) || tau < kSparseTauMin || tau > kSparseTauMax)
        throw std::invalid_argument("--sparse-tau must be finite and in [0, 1]");
}

inline float parse_sparse_tau(const std::string& text) {
    std::size_t end = 0;
    double tau;
    try {
        tau = std::stod(text, &end);
    } catch (const std::logic_error&) {
        throw std::invalid_argument("--sparse-tau requires a number in [0, 1]");
    }
    if (end != text.size())
        throw std::invalid_argument("unexpected characters after --sparse-tau value");
    validate_sparse_tau(tau);
    return static_cast<float>(tau);
}

}  // namespace strix::h3::cuda
