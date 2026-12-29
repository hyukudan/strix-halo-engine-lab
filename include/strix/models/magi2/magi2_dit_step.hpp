#pragma once

#include "strix/lowprec/nvfp4_high_even_view.hpp"
#include "strix/models/magi2/magi2_uma_residency.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace strix::magi2::dit {
inline constexpr Bytes first_moe = 2;
inline constexpr Bytes layers = first_moe + moe_layers + 2;
static_assert(layers == 40);

enum class Mode { t2i, t2v, i2i, i2v, r2v };
struct Input {
    Mode mode;
    std::span<const float> noise;
    // Caller aligns the image to the target latent grid, including video frames.
    std::span<const float> image{};
    float strength = 1;
};

inline void check_values(std::span<const float> x) {
    if (x.empty() || !std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("empty or nonfinite MAGI-2 tensor");
}

// Flow interpolation at the requested noise level. The original reference
// remains available to the conditioning adapter even at full strength.
inline std::vector<float> initialize(Input in) {
    check_values(in.noise);
    std::vector<float> x(in.noise.begin(), in.noise.end());
    switch (in.mode) {
    case Mode::t2i:
    case Mode::t2v:
        if (!in.image.empty() || in.strength != 1)
            throw std::invalid_argument("text generation requires pure noise");
        break;
    case Mode::i2i:
    case Mode::i2v:
    case Mode::r2v:
        if (in.image.size() != x.size() || !(in.strength >= 0 && in.strength <= 1))
            throw std::invalid_argument("invalid MAGI-2 image conditioning");
        check_values(in.image);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = std::lerp(in.image[i], x[i], in.strength);
        break;
    default:
        throw std::invalid_argument("unknown MAGI-2 generation mode");
    }
    return x;
}

enum class Op {
    mhc_attn_pre, attention_norm, attention, mhc_attn_post,
    mhc_mlp_pre, mlp_norm, dense, split, router, routed, merge,
    shared, modality, mhc_mlp_post
};

using View = lowprec::Nvfp4HighEvenView;
struct Weights {
    // Attention uses QKV/output, MLPs use gate-up/down, split and merge
    // use only first. Each routed binding is one streamed expert slice.
    View first{}, second{};
};

// The adapter owns FP32 roles, Q/K norms inside attention, stream/residual
// scratch and branch accumulation. Bindings borrow storage through dispatch.
// Router retains token IDs and coefficients and exposes assignment counts.
// residency() must prepare the head before any active expert is bound.
template<class Adapter>
void layer(Bytes block, std::span<float> hidden, Adapter& a) {
    if (block >= layers) throw std::out_of_range("MAGI-2 block");
    check_values(hidden);
    const auto run = [&](Op op, unsigned projections = 0, Bytes expert = experts_per_layer) {
        Weights w{};
        if (projections) {
            w = a.bind(block, op, expert);
            const auto valid = [](const View& v) { return v.experts == 1 && v.valid_layout(); };
            if (!valid(w.first) || (projections == 2 && !valid(w.second)))
                throw std::invalid_argument("invalid MAGI-2 NVFP4 binding");
        }
        a.execute(block, op, hidden, w, expert);
    };
    run(Op::mhc_attn_pre);
    run(Op::attention_norm);
    run(Op::attention, 2);
    run(Op::mhc_attn_post);
    run(Op::mhc_mlp_pre);
    run(Op::mlp_norm);
    if (block < first_moe || block >= first_moe + moe_layers) {
        run(Op::dense, 2);
    } else {
        run(Op::split, 1);
        run(Op::router);
        for (Bytes head = 0; head < uma::heads; ++head) {
            const uma::Counts rows = a.assignments(head);
            a.residency(block - first_moe, head, rows);
            for (Bytes id = 0; id < uma::width; ++id)
                if (rows[id]) run(Op::routed, 2, head * uma::width + id);
        }
        run(Op::merge, 1);
        run(Op::shared, 2);
        run(Op::modality, 2);
    }
    run(Op::mhc_mlp_post);
    check_values(hidden);
}

template<class Adapter>
void stack(std::span<float> hidden, Adapter& a) {
    for (Bytes block = 0; block < layers; ++block) layer(block, hidden, a);
}

// One denoising evaluation. The adapter supplies the timestep, text context,
// embedding workspace, final projection and scheduler update.
template<class Adapter>
std::vector<float> step(Input in, Adapter& a) {
    auto latent = initialize(in);
    auto hidden = a.embed(in, std::span<const float>(latent));
    stack(hidden, a);
    // Device adapters return their own state from embed and supply stack
    // through ADL. Only the final latent crosses the host boundary.
    if constexpr (requires { a.denoise_device(in, hidden, std::span<float>(latent)); })
        a.denoise_device(in, hidden, std::span<float>(latent));
    else
        a.denoise(in, std::span<const float>(hidden), std::span<float>(latent));
    check_values(latent);
    return latent;
}
} // namespace strix::magi2::dit
