#include "cpu/core/backend.hpp"
#include "cpu/weight/rot_lut.hpp"

namespace strix::cpu {

#if defined(_M_X64) || defined(__x86_64__)
namespace arch::avx2 {
RotLutKernel rot_lut;
void q8(const Q8a8View&, const Stream&);
void norm(const float*, const float*, unsigned, float, float*, unsigned, const Stream&);
}
namespace arch::avx512 {
RotLutKernel rot_lut;
void q8(const Q8a8View&, const Stream&);
void norm(const float*, const float*, unsigned, float, float*, unsigned, const Stream&);
}
#elif defined(__aarch64__) || defined(_M_ARM64)
namespace arch::neon {
RotLutKernel rot_lut, rot_lut_dotprod;
void q8(const Q8a8View&, const Stream&);
void q8_dotprod(const Q8a8View&, const Stream&);
void q8_i8mm(const Q8a8View&, const Stream&);
void norm(const float*, const float*, unsigned, float, float*, unsigned, const Stream&);
}
namespace arch::sve {
void q8(const Q8a8View&, const Stream&);
}
#endif

RotLutKernel scalar_rot_lut;

RotLutKernel* rot_lut_kernel(const Caps& mask) noexcept {
    const auto body = select(mask);
#if defined(_M_X64) || defined(__x86_64__)
    if (body.q8_isa == Isa::avx512) return arch::avx512::rot_lut;
    if (body.q8_isa == Isa::avx2) return arch::avx2::rot_lut;
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(STRIX_CPU_ARM_DOTPROD)
    if (body.q8_dotprod) return arch::neon::rot_lut_dotprod;
#endif
    if (body.q8_isa == Isa::neon) return arch::neon::rot_lut;
#else
    (void)body;
#endif
    return scalar_rot_lut;
}

Q8Function q8_variant(const Caps& mask, Q8Variant variant) noexcept {
#if defined(STRIX_CPU_ARM_I8MM)
    if (variant == Q8Variant::i8mm && mask.neon && mask.i8mm && caps().i8mm) return arch::neon::q8_i8mm;
#endif
#if defined(STRIX_CPU_ARM_SVE)
    if (variant == Q8Variant::sve && mask.sve && mask.sve_bits && caps().sve_bits) return arch::sve::q8;
#endif
    (void)mask;
    (void)variant;
    return nullptr;
}

Kernels select(const Caps& c) noexcept {
    Kernels table = reference_kernels();
    table.isa = c.neon ? Isa::neon : select_isa(c, {.avx2 = true, .avx512 = c.avx512bw});
#if defined(_M_X64) || defined(__x86_64__)
    const auto host = caps();
    if (c.avx2 && host.avx2 && !c.neon) {
        const bool wide = c.avx512f && host.avx512f;
        const bool bytes = wide && c.avx512bw && host.avx512bw;
        table.q8_isa = bytes ? Isa::avx512 : Isa::avx2;
        table.gemv_q8_0_a8 = bytes ? arch::avx512::q8 : arch::avx2::q8;
        if (c.fma && host.fma) {
            table.norm_isa = wide ? Isa::avx512 : Isa::avx2;
            table.rmsnorm_f32 = wide ? arch::avx512::norm : arch::avx2::norm;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const auto host = caps();
    if (c.neon && host.neon) {
        table.q8_isa = Isa::neon;
        table.norm_isa = Isa::neon;
        table.rmsnorm_f32 = arch::neon::norm;
        table.gemv_q8_0_a8 = arch::neon::q8;
#if defined(STRIX_CPU_ARM_DOTPROD)
        if (c.dotprod && host.dotprod) {
            table.gemv_q8_0_a8 = arch::neon::q8_dotprod;
            table.q8_dotprod = true;
        }
#endif
    }
#endif
    return table;
}

}  // namespace strix::cpu
