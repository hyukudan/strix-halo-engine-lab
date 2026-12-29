#pragma once

#include "nano_draft_v2_loader.hpp"

#include <limits>

namespace strix::models::nemochonk::nano_draft_v2 {

using Values = std::span<const float>;
using Buffer = std::span<float>;

struct GruWeights {
    Values ih, hh, bias_ih, bias_hh; // stacked reset, update, new rows
};

// Borrowed row-major FP32 views after weight decoding. Keep backing storage
// alive and immutable throughout the forward pass.
struct ForwardWeights {
    std::array<double, 3> tap_mix;
    Values fuse_in, fuse_matrix, fuse_out, embedding;
    std::array<GruWeights, 2> decoder;
    Values norm, project;
};

// Resolve tensor names once, outside the token loop.
template<class Lookup>
ForwardWeights bind_weights(const Header& h, Lookup decoded) {
    auto layer = [&](unsigned i) {
        const auto suffix = std::to_string(i);
        return GruWeights{decoded("decoder.weight_ih_l" + suffix),
                          decoded("decoder.weight_hh_l" + suffix),
                          decoded("decoder.bias_ih_l" + suffix),
                          decoded("decoder.bias_hh_l" + suffix)};
    };
    return {h.tap_mix, decoded("fuse.0.weight"), decoded("fuse.1.weight"),
            decoded("fuse.2.weight"), decoded("embedding.weight"),
            {layer(0), layer(1)}, decoded("norm.weight"), decoded("project.weight")};
}

// State, scratch, logits and inputs must be disjoint. Sizes count floats.
// Smaller template dimensions exercise the same operations in CPU tests.
template<std::size_t Width = Header::width, std::size_t Rank = Header::rank>
class Forward {
    static_assert(Width && Rank);
    ForwardWeights w;
    std::size_t taps, vocab;

    static float dot(Values matrix, std::size_t row, Values x) {
        float sum = 0;
        for (std::size_t j = 0; j < x.size(); ++j)
            sum += matrix[row * x.size() + j] * x[j];
        return sum;
    }

    static void linear(Values matrix, Values x, Buffer y) {
        for (std::size_t i = 0; i < y.size(); ++i)
            y[i] = dot(matrix, i, x);
    }

    static void rms_norm(Buffer x, Values scale) {
        float squares = 0;
        for (float v : x) squares += v * v;
        const float inv = 1.f / std::sqrt(squares / static_cast<float>(x.size())
                                          + std::numeric_limits<float>::epsilon());
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = x[i] * inv * scale[i];
    }

    static void gru(const GruWeights& g, Values x, Buffer h, Buffer next) {
        auto sigmoid = [](float a) { return 1.f / (1.f + std::exp(-a)); };
        auto input = [&](std::size_t i) { return dot(g.ih, i, x) + g.bias_ih[i]; };
        auto hidden = [&](std::size_t i) { return dot(g.hh, i, h) + g.bias_hh[i]; };
        for (std::size_t i = 0; i < Width; ++i) {
            const float r = sigmoid(input(i) + hidden(i));
            const float z = sigmoid(input(Width + i) + hidden(Width + i));
            const float n = std::tanh(input(2 * Width + i) + r * hidden(2 * Width + i));
            next[i] = (1.f - z) * n + z * h[i];
        }
        // All recurrent rows must see the previous state.
        std::copy(next.begin(), next.end(), h.begin());
    }

public:
    static constexpr std::size_t state_size = 3 * Width; // anchor, h0, h1
    std::size_t scratch_size() const { return std::max(taps, Width + Rank); }

    Forward(ForwardWeights weights, std::uint32_t teacher_dim, std::uint32_t vocabulary)
        : w(weights), taps(3ull * teacher_dim), vocab(vocabulary) {
        detail::require(taps && vocab && w.fuse_in.size() == taps &&
                        w.fuse_matrix.size() == Width * taps && w.fuse_out.size() == Width &&
                        w.embedding.size() == vocab * Rank && w.norm.size() == Width &&
                        w.project.size() == Rank * Width, "invalid V2 forward weights");
        for (unsigned l = 0; l < 2; ++l) {
            const auto& g = w.decoder[l];
            detail::require(g.ih.size() == 3 * Width * (l ? Width : Rank) &&
                            g.hh.size() == 3 * Width * Width &&
                            g.bias_ih.size() == 3 * Width && g.bias_hh.size() == 3 * Width,
                            "invalid V2 GRU weights");
        }
    }

    // Concatenated teacher taps in manifest order (2, 20, 39).
    void initialize(Values teacher, Buffer state, Buffer scratch) const {
        detail::require(teacher.size() == taps && state.size() == state_size &&
                        scratch.size() >= taps, "invalid V2 fusion buffers");
        auto mixed = scratch.first(taps);
        for (std::size_t i = 0; i < taps; ++i)
            mixed[i] = teacher[i] * static_cast<float>(w.tap_mix[i / (taps / 3)]);
        rms_norm(mixed, w.fuse_in);
        auto anchor = state.first(Width);
        linear(w.fuse_matrix, mixed, anchor);
        rms_norm(anchor, w.fuse_out);
        std::copy(anchor.begin(), anchor.end(), state.begin() + Width);
        std::copy(anchor.begin(), anchor.end(), state.begin() + 2 * Width);
    }

    void step(std::size_t token, Buffer state, Buffer scratch, Buffer logits) const {
        detail::require(token < vocab && state.size() == state_size &&
                        scratch.size() >= Width + Rank && logits.size() == vocab,
                        "invalid V2 step arguments");
        auto work = scratch.first(Width);
        auto h0 = state.subspan(Width, Width);
        auto h1 = state.subspan(2 * Width, Width);
        gru(w.decoder[0], w.embedding.subspan(token * Rank, Rank), h0, work);
        gru(w.decoder[1], h0, h1, work);
        for (std::size_t i = 0; i < Width; ++i) work[i] = h1[i] + state[i];
        rms_norm(work, w.norm);
        auto features = scratch.subspan(Width, Rank);
        linear(w.project, work, features);
        linear(w.embedding, features, logits);
    }
};

// For finite logits, ties favor the lower token ID.
inline std::size_t argmax(Values logits) {
    detail::require(!logits.empty(), "empty V2 logits");
    return static_cast<std::size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

inline void top_k(Values logits, std::span<std::size_t> ids) {
    detail::require(ids.size() <= logits.size(), "invalid V2 top-k");
    if (ids.empty()) return;
    auto better = [&](std::size_t a, std::size_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = i;
    std::make_heap(ids.begin(), ids.end(), better);
    for (std::size_t i = ids.size(); i < logits.size(); ++i) {
        if (!better(i, ids.front())) continue;
        std::pop_heap(ids.begin(), ids.end(), better);
        ids.back() = i;
        std::push_heap(ids.begin(), ids.end(), better);
    }
    std::sort_heap(ids.begin(), ids.end(), better);
}
} // namespace strix::models::nemochonk::nano_draft_v2
