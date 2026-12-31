#pragma once

// Factorized, residual two-layer variant of the shared EAGLE GRU.
// Include after the backend's eagle3_gru_draft header.
namespace strix::spec::eagle3_gru {

template<int W, int R>
struct Factorized {
    static_assert(W > 0 && R > 0 && W % 256 == 0 && R % 256 == 0);
    static_assert(taps % 256 == 0 && vocab % 256 == 0 && W + R <= taps);
    struct Layer {
        const __half *ih, *hh;
        const float *bi, *bh;
    };
    struct View {
        float gain[3];
        const float *pre, *post, *norm;
        const __half *fusion, *embedding, *projection;
        Layer layers[2];
    };
    struct State {
        Workspace head;
        float anchor[W], hidden[2][W], gates[6 * W];
    };

    static void draft(View w, State* a, const float* taps_in, const int* previous,
                      const int* pending, int* ids, unsigned k, detail::Stream stream);
};

namespace detail {
template<class F>
static __global__ void mix_taps(typename F::View w, const float* x, float* mixed) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    mixed[i] = x[i] * w.gain[i / (taps / 3)];
}

template<int W, int N, class Layer>
static __global__ void project_layer(Layer layer, const __half* embedding, const int* token,
                                     const float* lower, const float* hidden, float* gates) {
    const int row = int((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const int r = row % (3 * W);
    float v;
    if (row >= 3 * W) v = dot<W>(layer.hh + r * W, hidden) + layer.bh[r];
    else if (embedding) v = dot<N>(layer.ih + r * N, embedding + *token * N) + layer.bi[r];
    else v = dot<N>(layer.ih + r * N, lower) + layer.bi[r];
    if (!(threadIdx.x & 31)) gates[row] = v;
}

template<int W>
static __global__ void update_layer(float* hidden, const float* gates, const float* old) {
    update_hidden<W>(hidden, gates, old);
}

template<int W>
static __global__ void residual(const float* anchor, const float* hidden, float* out) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    out[i] = anchor[i] + hidden[i];
}
} // namespace detail

template<int W, int R>
void Factorized<W,R>::draft(View w, State* a, const float* taps_in, const int* previous,
                            const int* pending, int* ids, unsigned k, detail::Stream stream) {
    auto* x = a->head.x;
    detail::mix_taps<Factorized><<<taps / 256,256,0,stream>>>(w, taps_in, x);
    detail::rms<taps><<<1,256,0,stream>>>(x, w.pre, x);
    detail::gemv<taps><<<W / 4,128,0,stream>>>(w.fusion, x, a->anchor);
    detail::rms<W><<<1,256,0,stream>>>(a->anchor, w.post, a->anchor);
    // Warm both layers from the same anchor. No head is needed on the warm step.
    for (unsigned j = 0; j <= k; ++j) {
        const int* token = !j ? previous : j == 1 ? pending : ids + j - 2;
        auto* h0 = a->hidden[0];
        auto* h1 = a->hidden[1];
        detail::project_layer<W,R><<<6*W/4,128,0,stream>>>(
            w.layers[0], w.embedding, token, nullptr, j ? h0 : a->anchor, a->gates);
        detail::update_layer<W><<<W/256,256,0,stream>>>(h0, a->gates, j ? h0 : a->anchor);
        detail::project_layer<W,W><<<6*W/4,128,0,stream>>>(
            w.layers[1], nullptr, nullptr, h0, j ? h1 : a->anchor, a->gates);
        detail::update_layer<W><<<W/256,256,0,stream>>>(h1, a->gates, j ? h1 : a->anchor);
        if (!j) continue;
        detail::residual<W><<<W/256,256,0,stream>>>(a->anchor, h1, x);
        detail::rms<W><<<1,256,0,stream>>>(x, w.norm, x);
        detail::gemv<W><<<R/4,128,0,stream>>>(w.projection, x, x + W);
        detail::gemv<R><<<vocab/4,128,0,stream>>>(w.embedding, x + W, a->head.logits);
        detail::argmax<false><<<vocab/256,256,0,stream>>>(&a->head, ids + j - 1);
        detail::argmax<true><<<1,256,0,stream>>>(&a->head, ids + j - 1);
    }
}
} // namespace strix::spec::eagle3_gru
