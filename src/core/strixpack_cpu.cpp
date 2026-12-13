#include "core/strixpack_cpu_impl.hpp"

#include "cpu/core/isa.hpp"

namespace strix::weight::sp {
namespace {

template <class S, unsigned Inputs>
void scalar(const Header& h, const std::uint8_t* bytes, std::size_t rows, std::size_t k, const float* const* x, float* out) {
    float levels[2U * S::levels];
    for (unsigned c = 0; c < 2U * S::levels; ++c) levels[c] = cpu_detail::level<S>(h, c);
    for (std::size_t row = 0; row < rows; ++row) {
        float sum[Inputs ? Inputs : 1]{};
        for (std::size_t col = 0; col < k; col += S::elements, bytes += S::bytes)
            for (unsigned g = 0; g < S::groups; ++g) {
                const float s = scale_value(S::scale_byte(bytes, g), h.base);
                for (unsigned j = g * S::group; j < (g + 1U) * S::group; ++j) {
                    const float w = levels[S::code(bytes, j)] * s;
                    if constexpr (Inputs) {
                        for (unsigned a = 0; a < Inputs; ++a) sum[a] = std::fma(x[a][col + j], w, sum[a]);
                    } else *out++ = w;
                }
            }
        if constexpr (Inputs)
            for (unsigned a = 0; a < Inputs; ++a) out[a * rows + row] = sum[a];
    }
}

template <class S>
constexpr auto scalar_ops = cpu_detail::operations<scalar<S, 1>, scalar<S, 2>, scalar<S, 3>, scalar<S, 4>>(
    [](const Header& h, const std::uint8_t* p, std::size_t rows, std::size_t k, float* out) {
        scalar<S, 0>(h, p, rows, k, nullptr, out);
    });

constexpr cpu_detail::Operations scalar_table[]{scalar_ops<SP2Storage>, scalar_ops<SP3Storage>, scalar_ops<SP4Storage>};

CpuIsa detect() noexcept {
#if defined(STRIX_SP_X86_SIMD)
    const auto host = ::strix::cpu::caps();
    if (host.avx2 && host.fma) {
        if (host.avx512f && host.avx512dq && host.avx512cd && host.avx512bw && host.avx512vl)
            return CpuIsa::avx512;
        return CpuIsa::avx2;
    }
#elif defined(STRIX_SP_NEON)
    if (::strix::cpu::caps().neon) return CpuIsa::neon;
#endif
    return CpuIsa::scalar;
}

const cpu_detail::Operations* ops(unsigned bits, CpuIsa isa) noexcept {
    if (bits < 2U || bits > 4U) return nullptr;
#if defined(STRIX_SP_X86_SIMD)
    if (isa == CpuIsa::automatic) isa = selected_cpu_isa();
    if (cpu_supports(isa)) {
        if (isa == CpuIsa::avx512) return &cpu_detail::avx512[bits - 2U];
        if (isa == CpuIsa::avx2) return &cpu_detail::avx2[bits - 2U];
    }
#elif defined(STRIX_SP_NEON)
    if ((isa == CpuIsa::automatic || isa == CpuIsa::neon) && selected_cpu_isa() == CpuIsa::neon)
        return &cpu_detail::neon[bits - 2U];
#else
    (void)isa;
#endif
    return &scalar_table[bits - 2U];
}

}  // namespace

CpuIsa selected_cpu_isa() noexcept {
    static const auto isa = detect();
    return isa;
}

bool cpu_supports(CpuIsa isa) noexcept {
    const auto selected = selected_cpu_isa();
    return isa == CpuIsa::automatic || isa == CpuIsa::scalar || isa == selected ||
           (isa == CpuIsa::avx2 && selected == CpuIsa::avx512);
}

ProjectBatch cpu_project_batch(unsigned bits, CpuIsa isa) noexcept {
    const auto* p = ops(bits, isa);
    return p ? p->batch : nullptr;
}

DecodeRows cpu_decode(unsigned bits, CpuIsa isa) noexcept {
    const auto* p = ops(bits, isa);
    return p ? p->decode : nullptr;
}

ProjectRows cpu_project(unsigned bits, CpuIsa isa) noexcept {
    const auto* p = ops(bits, isa);
    return p ? p->project : nullptr;
}

}  // namespace strix::weight::sp
