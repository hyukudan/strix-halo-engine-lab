#if defined(STRIX_CPU_ARM_SVE) && defined(__aarch64__) && defined(__ARM_FEATURE_SVE)

#include "cpu/core/q8_product.hpp"
#include <arm_sve.h>

namespace strix::cpu::arch::sve {
namespace {
// VL is local to the executing thread. SVE and SVE2 share this body. Predicated
// loads zero inactive bytes, keeping the logical reduction at 32 signed codes.
struct Dot {
    static const std::int8_t* load(const std::int8_t* p) { return p; }
    static std::int32_t product(const std::int8_t* w, const std::int8_t* x) {
        auto sum = svdup_s32(0);
        for (std::uint64_t j = 0; j < q8_0_group; j += svcntb()) {
            const auto pg = svwhilelt_b8_u64(j, q8_0_group);
            sum = svdot_s32(sum, svld1_s8(pg, w + j), svld1_s8(pg, x + j));
        }
        return static_cast<std::int32_t>(svaddv_s32(svptrue_b32(), sum));
    }
};
}  // namespace

void q8(const Q8a8View& view, const Stream&) {
    detail::q8_tree32<Dot>(view);
}
}  // namespace strix::cpu::arch::sve
#endif
