#if defined(STRIX_SP_NEON) && (defined(__aarch64__) || defined(_M_ARM64))

#include "core/strixpack_cpu_impl.hpp"
#include "cpu/arch/neon/f32.hpp"

namespace strix::weight::sp::cpu_detail {
namespace {
using ::strix::cpu::arch::neon::F32x4;
using u8 = std::uint8_t;

template <class S>
int8x16_t make_table(const Header& h) {
    std::int8_t table[16]{};
    for (unsigned i = 0; i < 2 * S::levels; ++i) table[i] = static_cast<std::int8_t>(level<S>(h, i));
    return vld1q_s8(table);
}

template <class S>
uint8x16_t codes(const u8* block, unsigned j) {
    if constexpr (S::bits == 4) {
        const auto packed = vld1_u8(block + j / 2);
        const auto pairs = vzip_u8(vand_u8(packed, vdup_n_u8(15)), vshr_n_u8(packed, 4));
        return vcombine_u8(pairs.val[0], pairs.val[1]);
    } else {
        // Four consecutive codes share a byte. Indices use only the first
        // four bytes. Even SP2 has four more scale bytes at the last load.
        constexpr u8 indices[]{0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
        constexpr std::int8_t shifts[]{0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6};
        const auto packed = vcombine_u8(vld1_u8(block + j / 4), vdup_n_u8(0));
        const auto expanded = vqtbl1q_u8(packed, vld1q_u8(indices));
        const auto low = vandq_u8(vshlq_u8(expanded, vld1q_s8(shifts)), vdupq_n_u8(3));
        if constexpr (S::bits == 2) return low;
        const auto index = vcombine_u8(vdup_n_u8(static_cast<u8>(j / 8)), vdup_n_u8(static_cast<u8>(j / 8 + 1)));
        const auto high = vqtbl1q_u8(vld1q_u8(block + 32), index);
        const auto mask = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
        return vorrq_u8(low, vandq_u8(vtstq_u8(high, mask), vdupq_n_u8(4)));
    }
}

struct Fragment {
    float32x4_t v[4];
};

template <class S>
Fragment values(const u8* block, unsigned j, int8x16_t table, float scale) {
    const auto levels = vqtbl1q_s8(table, codes<S>(block, j));
    const auto lo = vmovl_s8(vget_low_s8(levels));
    const auto hi = vmovl_s8(vget_high_s8(levels));
    const auto widen = [scale](int16x4_t a) {
        return vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a)), scale);
    };
    return {{widen(vget_low_s16(lo)), widen(vget_high_s16(lo)),
             widen(vget_low_s16(hi)), widen(vget_high_s16(hi))}};
}

template <class S>
void decode_rows(const Header& h, const u8* block, std::size_t rows, std::size_t k, float* out) {
    const auto table = make_table<S>(h);
    for (std::size_t i = 0; i < rows * (k / S::elements); ++i, block += S::bytes)
        for (unsigned g = 0; g < S::groups; ++g) {
            const float scale = scale_value(S::scale_byte(block, g), h.base);
            for (unsigned j = g * S::group; j < (g + 1) * S::group; j += 16, out += 16) {
                const auto fragment = values<S>(block, j, table, scale);
                for (unsigned b = 0; b < 4; ++b) vst1q_f32(out + 4 * b, fragment.v[b]);
            }
        }
}

// Columns are consumed in the scalar FMA order. Four output rows and
// up to four assignments share the unpack and transpose.
template <class S, unsigned Inputs>
void project_rows(const Header& h, const u8* bytes, std::size_t rows, std::size_t k,
                  const float* const* x, float* y) {
    constexpr unsigned tile = 4;
    const auto table = make_table<S>(h);
    const auto pitch = S::row_bytes(k);
    const auto full = rows / tile * tile;
    for (std::size_t row = 0; row < full; row += tile, bytes += tile * pitch) {
        float32x4_t sum[Inputs]{};
        const auto* block = bytes;
        for (std::size_t col = 0; col < k; col += S::elements, block += S::bytes)
            for (unsigned g = 0; g < S::groups; ++g) {
                float scale[tile];
                for (unsigned r = 0; r < tile; ++r)
                    scale[r] = scale_value(S::scale_byte(block + r * pitch, g), h.base);
                for (unsigned j = g * S::group; j < (g + 1) * S::group; j += 16) {
                    Fragment w[tile];
                    for (unsigned r = 0; r < tile; ++r) w[r] = values<S>(block + r * pitch, j, table, scale[r]);
                    for (unsigned b = 0; b < 4; ++b) {
                        const auto t = F32x4::transpose(w[0].v[b], w[1].v[b], w[2].v[b], w[3].v[b]);
                        for (unsigned a = 0; a < Inputs; ++a) {
                            const auto* p = x[a] + col + j + 4 * b;
                            auto s = vfmaq_n_f32(sum[a], t.a, p[0]);
                            s = vfmaq_n_f32(s, t.b, p[1]);
                            s = vfmaq_n_f32(s, t.c, p[2]);
                            sum[a] = vfmaq_n_f32(s, t.d, p[3]);
                        }
                    }
                }
            }
        for (unsigned a = 0; a < Inputs; ++a) vst1q_f32(y + a * rows + row, sum[a]);
    }
    if (full < rows)
        for (unsigned a = 0; a < Inputs; ++a)
            cpu_project(S::bits, CpuIsa::scalar)(h, bytes, rows - full, k, x[a], y + a * rows + full);
}

template <class S>
constexpr auto entry = operations<project_rows<S, 1>, project_rows<S, 2>, project_rows<S, 3>, project_rows<S, 4>>(
    decode_rows<S>);

}  // namespace

const Operations neon[]{entry<SP2Storage>, entry<SP3Storage>, entry<SP4Storage>};

}  // namespace strix::weight::sp::cpu_detail
#endif
