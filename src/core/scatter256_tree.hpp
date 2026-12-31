#pragma once

// Q8 scatter/leaves schedule for one 8-register row. Ops acts on a lane on
// device and on a whole logical wave in the host identity test.
namespace strix::core {
#if defined(__HIPCC__)
#define STRIX_SCATTER_FN __device__ __forceinline__
#else
#define STRIX_SCATTER_FN inline
#endif

template <unsigned D, class T, class Ops>
STRIX_SCATTER_FN void scatter256_step(T (&v)[8], const Ops& wave) {
    // At D = 16, 8, 4 transfer ownership of register bit D/4 to
    // lane bit D. Send the half the peer keeps, before overwriting v[j].
    constexpr unsigned half = D / 4U;
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (unsigned j = 0; j < half; ++j) {
        const T peer = wave.template exchange<D>(wave.select(D, v[j + half], v[j]));
        // Lower lane is always the left operand, even on the upper lane.
        v[j] = wave.add(wave.select(D, v[j], peer), wave.select(D, peer, v[j + half]));
    }
    if constexpr (D > 4U) scatter256_step<D / 2U>(v, wave);
}

template <class T, class Ops>
STRIX_SCATTER_FN void scatter256_tree(T (&v)[8], const Ops& wave) {
    scatter256_step<16U>(v, wave);
    // Finish the lane tree, then fold register bits 4, 2, 1 now in
    // lane bits 16, 8, 4. Only lane zero's result is consumed.
    v[0] = wave.add(v[0], wave.template exchange<2U>(v[0]));
    v[0] = wave.add(v[0], wave.template exchange<1U>(v[0]));
    v[0] = wave.add(v[0], wave.template exchange<16U>(v[0]));
    v[0] = wave.add(v[0], wave.template exchange<8U>(v[0]));
    v[0] = wave.add(v[0], wave.template exchange<4U>(v[0]));
}

#undef STRIX_SCATTER_FN
}  // namespace strix::core
