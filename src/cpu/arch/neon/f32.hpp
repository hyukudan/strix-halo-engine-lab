#pragma once

#include "cpu/arch/neon/intrinsics.hpp"

#include <cstddef>

namespace strix::cpu::arch::neon {
struct F32x4 {
    using Vector = float32x4_t;
    static constexpr unsigned lanes = 4;
    static constexpr unsigned width = lanes;
    struct Columns { Vector a, b, c, d; };

    static Vector load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, Vector v) { vst1q_f32(p, v); }
    static Vector broadcast(float x) { return vdupq_n_f32(x); }
    static Vector fma(Vector w, Vector x, Vector sum) { return vfmaq_f32(sum, w, x); }
    static Vector mul(Vector a, Vector b) { return vmulq_f32(a, b); }
    static Vector add(Vector a, Vector b) { return vaddq_f32(a, b); }

    static Columns columns(const float* w, std::size_t stride) {
        return transpose(load(w), load(w + stride), load(w + 2 * stride), load(w + 3 * stride));
    }

    static Columns transpose(Vector a, Vector b, Vector c, Vector d) {
        const auto ab = vtrnq_f32(a, b);
        const auto cd = vtrnq_f32(c, d);
        return {vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])),
                vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])),
                vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])),
                vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1]))};
    }
};

}  // namespace strix::cpu::arch::neon
