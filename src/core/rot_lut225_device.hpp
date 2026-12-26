#pragma once

// rot-lut225 on the shared Wave32/warp32 pair walks (core/rot_lut325_device.hpp, core/rot_lut325_a8_device.hpp): the
// bytes a lane loads per tile (16 nibble bytes and the field; no mask plane) and their 3-bit selector decode for single-
// instruction 8-entry byte permute (prmt.b32 / v_perm_b32). Input rotation and staging, lanes, reduction, route handling,
// epilogues and launch are the shared schedule.
#include "strix/core/rot_lut225_launch.hpp"
#include "core/rot_lut325_a8_device.hpp"

namespace strix::core::rot_lut225::device {

namespace walk = rot_lut325::device;

struct Pair225 {
    using Shape = rot_lut225::Shape;
    struct Words {
        uint4 a;     // the 32 pair nibbles (no mask plane)
        unsigned f;  // the field
    };
    static constexpr unsigned kTileBytes = rot_lut225::kTileBytes;
    __device__ static __forceinline__ Words load(const std::uint8_t* t, unsigned lane) {
        return {reinterpret_cast<const uint4*>(t)[lane],
                reinterpret_cast<const std::uint16_t*>(t + kScaleOffset)[lane]};
    }
    __device__ static __forceinline__ Words load_global(const std::uint8_t* t, unsigned lane) {
        return {walk::load_ro(reinterpret_cast<const uint4*>(t) + lane),
                walk::load_ro(reinterpret_cast<const std::uint16_t*>(t + kScaleOffset) + lane)};
    }

    template <class Ops, unsigned Rows>
    __device__ static __forceinline__ void strip(const Ops& ops, float (&sum)[Rows], unsigned first, unsigned second,
                                                 float scale, const float4* a, unsigned lanes, unsigned stride,
                                                 unsigned active) {
        const float4 x = ops.template lookup<false>(first, scale);
        const float4 y = ops.template lookup<true>(second, scale);
        walk::apply(sum, x, a, stride, active);
        walk::apply(sum, y, a + lanes, stride, active);
    }
    // FP32 products of one group for the live rows. One plane word holds two strips. The words rotate through fixed
    // registers so the loop body is one schedule (no dynamically indexed register array).
    template <class Ops, unsigned Rows>
    __device__ static __forceinline__ void group(const Ops& ops, float (&sum)[Rows], const Words& w, float scale,
                                                 const float4* v, unsigned lanes, unsigned stride, unsigned active) {
        unsigned a = w.a.x, b = w.a.y, c = w.a.z;
        const unsigned d = w.a.w;
        constexpr unsigned unroll = Rows > 1 ? 1 : 4;
        #pragma unroll unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned word = a;
            a = b;
            b = c;
            c = d;
            strip(ops, sum, strip_first(word, 0U), strip_second(word, 0U), scale, v + 4 * i * lanes, lanes, stride, active);
            strip(ops, sum, strip_first(word, 1U), strip_second(word, 1U), scale, v + (4 * i + 2) * lanes, lanes, stride, active);
        }
    }
    // The 64 signed level bytes of one group as sixteen words: level[2 s] and level[2 s + 1] hold coefficients
    // 8 s .. 8 s + 3 and 8 s + 4 .. 8 s + 7 of strip s.
    template <class Ops>
    __device__ static __forceinline__ void levels(const Words& w, unsigned* level) {
        const unsigned word[4]{w.a.x, w.a.y, w.a.z, w.a.w};
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            level[4 * i] = Ops::template levels<false>(strip_first(word[i], 0U));
            level[4 * i + 1] = Ops::template levels<true>(strip_second(word[i], 0U));
            level[4 * i + 2] = Ops::template levels<false>(strip_first(word[i], 1U));
            level[4 * i + 3] = Ops::template levels<true>(strip_second(word[i], 1U));
        }
    }
    // Streaming dot of one group against four uint4 code vectors: decodes one word at a time without materializing
    // a 16-VGPR level array (exact same 16 dot4 accumulations as levels() + group_dot()).
    template <class Ops>
    __device__ static __forceinline__ int dot_group(const Words& w, const uint4 (&q)[4]) {
        const unsigned word[4]{w.a.x, w.a.y, w.a.z, w.a.w};
        int dot = 0;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            dot = Ops::dot4(Ops::template levels<false>(strip_first(word[i], 0U)), q[i].x, dot);
            dot = Ops::dot4(Ops::template levels<true>(strip_second(word[i], 0U)), q[i].y, dot);
            dot = Ops::dot4(Ops::template levels<false>(strip_first(word[i], 1U)), q[i].z, dot);
            dot = Ops::dot4(Ops::template levels<true>(strip_second(word[i], 1U)), q[i].w, dot);
        }
        return dot;
    }
    // Sixteen signed level bytes (4 packed words) for K-subtile K16 in 0..3 (ascending column order).
    template <class Ops, unsigned K16>
    __device__ static __forceinline__ walk::K16Words fragment(const Words& w, bool upper = false) {
        static_assert(K16 < 4U);
        const unsigned word = K16 < 2U ? (upper || K16 == 1U ? w.a.y : w.a.x)
                                       : (upper || K16 == 3U ? w.a.w : w.a.z);
        return {{Ops::template levels<false>(strip_first(word, 0U)), Ops::template levels<true>(strip_second(word, 0U)),
                 Ops::template levels<false>(strip_first(word, 1U)), Ops::template levels<true>(strip_second(word, 1U))}};
    }
};

}  // namespace strix::core::rot_lut225::device
