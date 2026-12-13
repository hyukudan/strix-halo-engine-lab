#if defined(__aarch64__) || defined(_M_ARM64)
#include "cpu/arch/neon/f32.hpp"
#include "cpu/arch/neon/rot_lut.hpp"
#include "cpu/core/rmsnorm.hpp"

namespace strix::cpu::arch::neon {
void norm(const float* x, const float* w, unsigned n, float eps, float* y, unsigned rows, const Stream&) {
    detail::rmsnorm<F32x4>(x, w, n, eps, y, rows);
}

void q8(const Q8a8View& view, const Stream&) {
    detail::q8_tree32<Q8Dot<Widen>>(view);
}

void rot_lut(const weight::rot_lut::PackMatrix& w, const weight::rot_lut::ActivationPack& a,
             std::span<float> out) {
    detail::rot_lut_product<RotLut<Widen>>(w, a, out);
}

const expert::detail::Kernels* expert_kernels() noexcept {
    static constexpr auto table = expert::detail::RowKernels<Rows<Widen>>::table("neon");
    return &table;
}

}  // namespace strix::cpu::arch::neon
#endif
