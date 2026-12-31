#pragma once

#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::weight::rot_lut::calib {

struct Damping {
    double cone;
    double factor;
};

// Cone construction adds damp I itself. Both host and device factor
// builders must receive the returned factor value for that input.
[[nodiscard]] inline Damping damping(double relative, bool use_cone) {
    if (!(relative > 0.0 && relative <= 1.0))
        throw std::invalid_argument("rot-lut: damping must be in (0,1]");
    return use_cone ? Damping{relative, 0.0} : Damping{0.0, relative};
}

inline void validate_shrinkage(double effective_rows, double tau) {
    if (!(effective_rows >= 0.0 && tau >= 0.0 && effective_rows + tau > 0.0 &&
          std::isfinite(effective_rows + tau)))
        throw std::invalid_argument("rot-lut: invalid effective rows or shrinkage");
}

// Half-open token ranges in a common source coordinate system.
struct Window {
    std::uint64_t source, begin, end;
};

struct Comparison {
    Window window;
    double plain_error, calibrated_error;  // same rows, lower is better
};

// Require a strict improvement somewhere and no held-out regression.
// Invalid evidence is a build error, distinct from a valid plain win.
[[nodiscard]] inline bool prefer_calibrated(std::span<const Window> training,
                                            std::span<const Comparison> heldout) {
    if (training.empty() || heldout.empty()) throw std::invalid_argument("rot-lut: missing split");
    for (const auto& w : training)
        if (w.begin >= w.end) throw std::invalid_argument("rot-lut: empty training window");
    bool improved = false;
    bool regressed = false;
    for (const auto& [test, plain, calibrated] : heldout) {
        if (test.begin >= test.end || !std::isfinite(plain) || !std::isfinite(calibrated) ||
            plain < 0.0 || calibrated < 0.0)
            throw std::invalid_argument("rot-lut: invalid held-out comparison");
        for (const auto& w : training)
            if (test.source == w.source && test.begin < w.end && w.begin < test.end)
                throw std::invalid_argument("rot-lut: training and held-out windows overlap");
        improved |= calibrated < plain;
        regressed |= calibrated > plain;
    }
    return improved && !regressed;
}

}  // namespace strix::weight::rot_lut::calib
