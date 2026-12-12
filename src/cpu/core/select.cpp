#include "cpu/core/backend.hpp"

namespace strix::cpu {

#if defined(_M_X64) || defined(__x86_64__)
namespace arch::avx2 {
void q8(const Q8a8View&, const Stream&);
void norm(const float*, const float*, unsigned, float, float*, unsigned, const Stream&);
}
namespace arch::avx512 {
void q8(const Q8a8View&, const Stream&);
void norm(const float*, const float*, unsigned, float, float*, unsigned, const Stream&);
}
#endif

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
#endif
    return table;
}

}  // namespace strix::cpu
