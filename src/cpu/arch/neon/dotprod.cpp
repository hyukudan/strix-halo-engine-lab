#if (defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)) || defined(_M_ARM64)
#include "cpu/arch/neon/rot_lut.hpp"

namespace strix::cpu::arch::neon {
namespace {
struct DotProd {
    static int32x4_t partial(Group w, Group x) {
        const auto lo = vdotq_s32(vdupq_n_s32(0), w.lo, x.lo);
        return vdotq_s32(lo, w.hi, x.hi);
    }
};
}  // namespace

void q8_dotprod(const Q8a8View& view, const Stream&) {
    detail::q8_tree32<Q8Dot<DotProd>>(view);
}

void rot_lut_dotprod(const weight::rot_lut::PackMatrix& w, const weight::rot_lut::ActivationPack& a,
                     std::span<float> out) {
    detail::rot_lut_product<RotLut<DotProd>>(w, a, out);
}

const expert::detail::Kernels* dotprod_kernels() noexcept {
    static constexpr auto table = expert::detail::RowKernels<Rows<DotProd>>::table("neon+dotprod");
    return &table;
}

}  // namespace strix::cpu::arch::neon
#endif
