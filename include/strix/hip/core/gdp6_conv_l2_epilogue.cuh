#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#ifdef __HIPCC__
#include "core/act_q8_1.cuh"
#include <hip/hip_runtime.h>
#define STRIX_GDP6_HD __host__ __device__ __forceinline__
#else
#include <vector>
#define STRIX_GDP6_HD inline
#endif

namespace strix::hip::core::gdp6 {

// Packed head order: Q128, K[3][128], V[3][64]. All rows have stride heads*704.
// Four consecutive floats per channel, oldest first. Edges need one such vector
// per channel per tile. Keep all buffers disjoint and vector bases 16-byte
// aligned.
// Projection input and packed output may independently be narrowed. Stride counts elements.
template <class X> struct PanelView {
    const float *taps;
    const float *previous;
    float *next;
    float *edges;
    X *out;
    std::size_t stride;
    float epsilon = 1e-6f;
};

using View = PanelView<float>;

inline constexpr unsigned packed_tile_rows = 16;

template <class X = float>
inline bool eligible(PanelView<X> v, const float *input, std::size_t edge_floats, unsigned rows,
                     unsigned qk, unsigned value, unsigned reflections, unsigned history, bool gfx1151_wave32) {
    auto aligned = [](const void *p) { return p && (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; };
    // Retain the two-pass scratch contract for admission. Packed panels leave it untouched.
    return gfx1151_wave32 && rows >= 4 && qk == 128 && value == 64 && reflections == 3 && history == 4 &&
           v.stride && v.stride % 704 == 0 && aligned(input) && aligned(v.taps) && aligned(v.previous) &&
           aligned(v.next) && aligned(v.edges) && aligned(v.out) &&
           edge_floats / 4 / v.stride >= (rows - 1) / packed_tile_rows;
}

// The panel reads contiguous channels within a row. Its input pitch can
// differ from the packed output pitch, including for the three halo rows.
template <class T> struct PanelSourceOf {
    const T *data;
    std::size_t pitch;
};

using PanelSource = PanelSourceOf<float>;

template <class T> struct ProjectionsOf {
    const T *q, *k, *v;

    STRIX_GDP6_HD PanelSourceOf<T> source(unsigned h, unsigned p, unsigned heads) const {
        if (p == 0)
            return {q + h * 128, heads * 128};
        if (p < 4)
            return {k + ((p - 1) * heads + h) * 128, heads * 384};
        return {v + ((p - 4) * heads + h) * 64, heads * 192};
    }
};

using Projections = ProjectionsOf<float>;

STRIX_GDP6_HD unsigned beta_source(unsigned i, unsigned heads) {
    const unsigned head = i / 3;
    return (head / heads * 3 + i % 3) * heads + head % heads;
}

struct alignas(16) Four {
    float x, y, z, w;
};

STRIX_GDP6_HD Four load(const float *p) {
    Four v;
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 16), sizeof(v));
#else
    v = {p[0], p[1], p[2], p[3]};
#endif
    return v;
}

STRIX_GDP6_HD void store(float *p, Four v) {
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_memcpy(__builtin_assume_aligned(p, 16), &v, sizeof(v));
#else
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
#endif
}

STRIX_GDP6_HD float activate(Four s, Four t) {
    float a = fmaf(s.x, t.x, 0.f);
    a = fmaf(s.y, t.y, a);
    a = fmaf(s.z, t.z, a);
    a = fmaf(s.w, t.w, a);
#ifdef __HIP_DEVICE_COMPILE__
    return a / (1.f + __expf(-a));
#else
    return a / (1.f + expf(-a));
#endif
}

// TileRows >= 4. Only the last tile may be short. Its missing history
// is supplied by the fix pass. No wave reads another wave's live state.
template <unsigned TileRows, class X = float> struct Tile {
    static_assert(TileRows >= 4);
    PanelView<X> v;
    std::size_t first; // multiple of TileRows
    unsigned count;    // valid rows, 1..TileRows
    bool last;

    STRIX_GDP6_HD float *edge(std::size_t c) const { return v.edges + 4 * (first / TileRows * v.stride + c); }
    STRIX_GDP6_HD X *row(unsigned r) const { return v.out + (first + r) * v.stride; }
    STRIX_GDP6_HD void write(unsigned r, std::size_t c, float value) const {
        row(r)[c] = static_cast<X>(value);
    }
    STRIX_GDP6_HD Four incoming(std::size_t c) const {
        return load(first ? v.edges + 4 * ((first / TileRows - 1) * v.stride + c) : v.previous + 4 * c);
    }
    // Packed input is immutable. The first push drops x, so only three
    // preceding rows are needed, even for a one-row final tile.
    template <class T = float> STRIX_GDP6_HD Four packed_history(PanelSourceOf<T> input, std::size_t c, unsigned d) const {
        if (!first)
            return load(v.previous + 4 * c);
        const T *prev = input.data + (first - 3) * input.pitch + d;
        return {0.f, prev[0], prev[input.pitch], prev[2 * input.pitch]};
    }
    template <bool Fix, bool Packed = false> STRIX_GDP6_HD void finish(std::size_t c, Four s) const {
        if constexpr (!Fix && !Packed) {
            if (!last)
                store(edge(c), s);
        }
        if (last && (Packed || Fix == (count < 4)))
            store(v.next + 4 * c, s);
    }
};

STRIX_GDP6_HD float push(Four &s, float raw, Four taps, bool ready) {
    s = {s.y, s.z, s.w, raw};
    return ready ? activate(s, taps) : raw;
}

#ifdef __HIPCC__
// One logical wave32 per packed panel. Channel base is the start of a
// 128-wide Q/K or 64-wide V. Supply projected registers (or transposed LDS)
// as raw(local_row, column_in_panel). No full raw projection is needed.
// Run Fix=false in the producer, then launch fix_prefix<TileRows, false>
// with the same tiles. Fix reads the raw prefix in out, ignoring raw.
template <bool Fix, bool QK, bool Packed = false, unsigned TileRows, class Raw, class X, class T = float>
__device__ __forceinline__ void panel(Tile<TileRows, X> tile, std::size_t base, Raw raw, PanelSourceOf<T> input = {}) {
    static_assert(Packed || std::is_same_v<X, float> || (Fix && sizeof(X) == 2));
    static_assert(!(Fix && Packed));
    constexpr unsigned n = QK ? 4 : 2;
    const unsigned lane = threadIdx.x & 31U;
    Four s[n]{}, t[n];
#pragma unroll
    for (unsigned j = 0; j < n; ++j) {
        const auto c = base + lane + 32 * j;
        t[j] = load(tile.v.taps + 4 * c);
        if constexpr (Packed)
            s[j] = tile.packed_history(input, c, lane + 32 * j);
        else if constexpr (Fix)
            s[j] = tile.incoming(c);
    }
    const unsigned rows = Fix && tile.count > 3 ? 3 : tile.count;
    for (unsigned r = 0; r < rows; ++r) {
        const bool ready = Packed || Fix || r >= 3;
        float value[n], ss = 0.f;
#pragma unroll
        for (unsigned j = 0; j < n; ++j) {
            const unsigned d = lane + 32 * j;
            const float x = Fix ? static_cast<float>(tile.row(r)[base + d]) : raw(r, d);
            value[j] = push(s[j], x, t[j], ready);
            if constexpr (QK)
                ss = fmaf(value[j], value[j], ss);
        }
        if constexpr (QK) {
            if (ready) {
                using namespace ::strix::core::act_q8_1;
                const float inv = 1.f / sqrtf(__shfl(warp_sum32(ss), 0, 32) + tile.v.epsilon);
#pragma unroll
                for (unsigned j = 0; j < n; ++j)
                    value[j] *= inv;
            }
        }
#pragma unroll
        for (unsigned j = 0; j < n; ++j)
            tile.write(r, base + lane + 32 * j, value[j]);
    }
#pragma unroll
    for (unsigned j = 0; j < n; ++j)
        tile.template finish<Fix, Packed>(base + lane + 32 * j, s[j]);
}

// Flatten [token, head, reflection] so adjacent threads write adjacent beta values.
static __global__ void pack_beta(const float *input, float *out, unsigned heads, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = input[beta_source(i, heads)];
}

// Fused producers already emit head-packed QKV. Separate projections can
// feed the same wave directly without materializing a packed intermediate.
template <unsigned TileRows, class Input, class X = float>
__global__ void packed_panel(PanelView<X> v, Input input, std::size_t rows) {
    const std::size_t first = std::size_t(blockIdx.y) * TileRows;
    const bool last = rows - first <= TileRows;
    const Tile<TileRows, X> tile{v, first, last ? unsigned(rows - first) : TileRows, last};
    const unsigned p = blockIdx.x % 7;
    const std::size_t base = std::size_t(blockIdx.x / 7) * 704 + (p < 4 ? p * 128 : 512 + (p - 4) * 64);
    const auto src = [=] __device__ {
        if constexpr (std::is_pointer_v<Input>)
            return PanelSource{input + base, v.stride};
        else
            return input.source(blockIdx.x / 7, p, unsigned(v.stride / 704));
    }();
    const auto raw = [=] __device__(unsigned r, unsigned d) -> float {
        return static_cast<float>(src.data[(first + r) * src.pitch + d]);
    };
    if (p < 4)
        panel<false, true, true>(tile, base, raw, src);
    else
        panel<false, false, true>(tile, base, raw, src);
}

// Launch after the producer on the same stream. Grid (7 * heads,
// ceil(rows / TileRows)), block (32). One wave owns each prefix.
// Only register producers need repair. Packed panels finish inline.
template <unsigned TileRows, bool Packed = true, class X = float>
__global__ void fix_prefix(PanelView<X> v, std::size_t rows) {
    if constexpr (Packed)
        return;
    const std::size_t first = std::size_t(blockIdx.y) * TileRows;
    if (first >= rows)
        return;
    const bool last = rows - first <= TileRows;
    const Tile<TileRows, X> tile{v, first, last ? unsigned(rows - first) : TileRows, last};
    const unsigned p = blockIdx.x % 7;
    const std::size_t base = std::size_t(blockIdx.x / 7) * 704;
    const auto unused = [] __device__(unsigned, unsigned) { return 0.f; };
    if (p < 4)
        panel<true, true>(tile, base + p * 128, unused);
    else
        panel<true, false>(tile, base + 512 + (p - 4) * 64, unused);
}
#endif

// CPU emulation of the packed or two-pass schedule, including lane-zero XOR reduction order.
// For an empty chunk copy previous to next. Input is already head-packed.
template <unsigned TileRows, bool Packed = false> inline void reference(View v, const float *input, std::size_t rows) {
    if (!rows) {
        for (std::size_t c = 0; c < v.stride; ++c)
            store(v.next + 4 * c, load(v.previous + 4 * c));
        return;
    }
    auto pass = [&]<bool Fix>() {
        for (std::size_t start = 0; start < rows; start += TileRows) {
            const bool last = rows - start <= TileRows;
            Tile<TileRows> tile{v, start, last ? unsigned(rows - start) : TileRows, last};
            const unsigned count = Fix && tile.count > 3 ? 3 : tile.count;
            for (std::size_t c = 0; c < v.stride; ++c) {
                Four s = Packed ? tile.packed_history({input + c, v.stride}, c, 0) : Fix ? tile.incoming(c) : Four{};
                const Four taps = load(v.taps + 4 * c);
                for (unsigned r = 0; r < count; ++r) {
                    float &x = tile.row(r)[c];
                    x = push(s, Fix ? x : input[(start + r) * v.stride + c], taps, Packed || Fix || r >= 3);
                }
                tile.template finish<Fix, Packed>(c, s);
            }
            for (unsigned r = Packed || Fix ? 0 : 3; r < count; ++r)
                for (std::size_t h = 0; h < v.stride; h += 704)
                    for (unsigned p = 0; p < 512; p += 128) {
                        float *x = tile.row(r) + h + p;
                        float sums[32]{};
                        for (unsigned d = 0; d < 128; ++d)
                            sums[d % 32] = fmaf(x[d], x[d], sums[d % 32]);
                        for (unsigned k = 16; k; k /= 2)
                            for (unsigned i = 0; i < k; ++i)
                                sums[i] += sums[i + k];
                        const float inv = 1.f / sqrtf(sums[0] + v.epsilon);
                        for (unsigned d = 0; d < 128; ++d)
                            x[d] *= inv;
                    }
        }
    };
    pass.template operator()<false>();
    if constexpr (!Packed)
        pass.template operator()<true>();
}

#ifndef __HIPCC__
// The serial reference needs FP32 scratch until the Q/K reductions finish.
template <unsigned TileRows, bool Packed, class X>
inline void reference(PanelView<X> v, const float *input, std::size_t rows) {
    static_assert(Packed && sizeof(X) == 2);
    std::vector<float> scratch(rows * v.stride);
    reference<TileRows, true>(View{v.taps, v.previous, v.next, v.edges, scratch.data(), v.stride, v.epsilon},
                              input, rows);
    for (std::size_t first = 0; first < rows; first += TileRows) {
        const bool last = rows - first <= TileRows;
        Tile<TileRows, X> tile{v, first, last ? unsigned(rows - first) : TileRows, last};
        for (unsigned r = 0; r < tile.count; ++r)
            for (std::size_t c = 0; c < v.stride; ++c)
                tile.write(r, c, scratch[(first + r) * v.stride + c]);
    }
}
#endif

} // namespace strix::hip::core::gdp6
#undef STRIX_GDP6_HD
