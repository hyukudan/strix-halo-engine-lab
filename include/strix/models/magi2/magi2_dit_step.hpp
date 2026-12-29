#pragma once

#include "strix/models/magi2/magi2_config.hpp"
#include "strix/lowprec/nvfp4_high_even_view.hpp"
#include "strix/models/magi2/magi2_uma_residency.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
#include <vector>

namespace strix::magi2::dit {
inline constexpr Bytes first_moe = 2;
inline constexpr Bytes layers = first_moe + moe_layers + 2;
static_assert(layers == 40);

enum class Mode { t2i, t2v, i2i, i2v, r2v };
struct Noise {
    std::span<const float> video; // [48,T,H,W]
    std::size_t frames;
    std::span<const float> audio{}; // [A,64]
    float fps = 25;
};

struct Latents {
    std::vector<float> video, audio;
};

// Static rows follow generated video, audio and text in the embedding.
// Each reference has its own slot and grid coordinates, including
// the common time origin of paired audio/video. Diffusion time is always 0.
struct ReferenceRow {
    bool audio{};
    std::array<float, 64> values{}; // visual rows use the first 48
    std::array<float, 10> coords{}; // group,t,h,w,T,H,W,ref_T,ref_H,ref_W
    static constexpr float time = 0;
};

struct Input {
    Mode mode;
    Noise noise;
    std::span<const float> image{};
    float strength = 1;
    std::span<const ReferenceRow> references{};
};

struct Evaluation {
    Mode mode;
    std::span<const float> video, video_t, audio;
    float audio_t;
    std::span<const ReferenceRow> references;
};

inline void check_values(std::span<const float> x) {
    if (x.empty() || !std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("empty or nonfinite MAGI-2 tensor");
}

inline void validate_noise(Mode mode, Noise noise) {
    check_values(noise.video);
    const bool video = mode == Mode::t2v || mode == Mode::i2v || mode == Mode::r2v;
    if (!(noise.fps > 0) || !std::isfinite(noise.fps) || !noise.frames || noise.video.size() % 48 || (noise.video.size() / 48) % noise.frames ||
        (!video && noise.frames != 1) || video != !noise.audio.empty() || noise.audio.size() % 64)
        throw std::invalid_argument("invalid MAGI-2 latent geometry");
    if (video) check_values(noise.audio);
}

// Encoder outputs are grouped by source. An audio track may name its
// zero-based parent video, sharing that slot even when its duration differs.
struct Reference {
    std::vector<float> latent;
    std::size_t frames = 1, height = 1, width = 1;
    std::optional<std::size_t> parent{};
};

struct References {
    std::vector<Reference> audio, images, videos;
};

inline std::vector<ReferenceRow> reference_rows(const References& refs, Noise noise,
                                                 std::size_t text_rows, const ModelConfig& cfg) {
    constexpr float ref_fps = 12.5f;
    const auto duration = [](std::size_t frames, float fps) {
        return (1 + 4 * (float(frames) - 1)) / fps;
    };
    const auto audio_seconds = [&](std::size_t count) { return float(count) / cfg.audio_latent_fps; };
    float start = (std::max(duration(noise.frames, noise.fps), audio_seconds(noise.audio.size() / 64)) + 1)
                  * cfg.time_pos_fps;
    float group = 2 + (text_rows ? float(text_rows) + 1 : 0);
    struct Slot { float axis, time; };
    auto allocate = [&](float seconds) {
        const Slot slot{group++, start};
        start += (seconds + 1) * cfg.time_pos_fps;
        return slot;
    };
    std::vector<Slot> tracks, images, videos;
    std::vector<std::optional<std::size_t>> paired(refs.videos.size());
    for (std::size_t i = 0; i < refs.audio.size(); ++i) {
        const auto& a = refs.audio[i];
        if (a.latent.empty() || a.latent.size() % 64)
            throw std::invalid_argument("invalid EAR reference shape");
        if (a.parent) {
            if (*a.parent >= paired.size() || paired[*a.parent])
                throw std::invalid_argument("invalid EAR reference parent");
            paired[*a.parent] = i;
            tracks.emplace_back();
        } else tracks.push_back(allocate(audio_seconds(a.latent.size() / 64)));
    }
    for (std::size_t i = 0; i < refs.images.size(); ++i) images.push_back(allocate(0));
    for (std::size_t i = 0; i < refs.videos.size(); ++i) {
        float seconds = duration(refs.videos[i].frames, ref_fps);
        if (paired[i]) seconds = std::max(seconds, audio_seconds(refs.audio[*paired[i]].latent.size() / 64));
        videos.push_back(allocate(seconds));
        if (paired[i]) tracks.at(*paired[i]) = videos.back();
    }
    std::vector<ReferenceRow> rows;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        const auto& data = refs.audio[i].latent;
        const auto n = data.size() / 64;
        for (std::size_t j = 0; j < n; ++j) {
            auto& row = rows.emplace_back();
            row.audio = true;
            std::copy_n(data.data() + j * 64, 64, row.values.data());
            const float time = tracks.at(i).time + (float(j) + .5f) * cfg.time_pos_fps / cfg.audio_latent_fps;
            row.coords = {tracks.at(i).axis, time, 0, 0, float(n), 1, 1, float(n), 1, 1};
        }
    }
    auto visual = [&](const Reference& r, Slot slot, bool image) {
        const auto n = r.latent.size() / 48;
        if (!n || r.latent.size() % 48 || !r.width || !r.height || !r.frames ||
            n % r.width || (n / r.width) % r.height || n / r.width / r.height != r.frames ||
            (image && r.frames != 1))
            throw std::invalid_argument("invalid Wan reference shape");
        const float t = float(r.frames), h = float(r.height), w = float(r.width);
        for (std::size_t j = 0; j < n; ++j) {
            auto& row = rows.emplace_back();
            for (std::size_t c = 0; c < 48; ++c) row.values[c] = r.latent[c * n + j];
            const auto frame = j / r.width / r.height;
            const float offset = frame ? (1 + 4 * (float(frame) - .5f)) / ref_fps : 0;
            row.coords = {slot.axis, slot.time + offset * cfg.time_pos_fps,
                          float(j / r.width % r.height), float(j % r.width), t, h, w, t, h, w};
        }
    };
    for (std::size_t i = 0; i < images.size(); ++i) visual(refs.images[i], images[i], true);
    for (std::size_t i = 0; i < videos.size(); ++i) visual(refs.videos[i], videos[i], false);
    return rows;
}

inline void hold_first(const Input& in, std::span<float> video) {
    if (in.mode != Mode::i2v) return;
    const auto plane = in.image.size() / 48;
    for (std::size_t c = 0; c < 48; ++c)
        std::copy_n(in.image.data() + c * plane, plane, video.data() + c * in.noise.frames * plane);
}

inline Latents initialize(const Input& in) {
    validate_noise(in.mode, in.noise);
    Latents x{{in.noise.video.begin(), in.noise.video.end()}, {in.noise.audio.begin(), in.noise.audio.end()}};
    if ((in.mode == Mode::r2v) != !in.references.empty() ||
        (in.mode != Mode::i2i && in.strength != 1) ||
        (in.mode != Mode::i2v && in.mode != Mode::i2i && !in.image.empty()))
        throw std::invalid_argument("invalid MAGI-2 conditioning");
    for (const auto& row : in.references) {
        check_values(row.values);
        check_values(row.coords);
    }
    if (in.mode == Mode::i2i || in.mode == Mode::i2v) {
        check_values(in.image);
        if (in.image.size() != x.video.size() / in.noise.frames ||
            !(in.strength >= 0 && in.strength <= 1))
            throw std::invalid_argument("invalid MAGI-2 image conditioning");
        if (in.mode == Mode::i2i)
            for (std::size_t i = 0; i < x.video.size(); ++i)
                x.video[i] = std::lerp(in.image[i], x.video[i], in.strength);
        hold_first(in, x.video);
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

inline float shifted(float t, float shift) {
    return t == 1 ? 1 : shift * t / (1 + (shift - 1) * t);
}

inline void euler(std::span<float> x, std::span<const float> velocity, float dt) {
    if (x.size() != velocity.size()) throw std::invalid_argument("MAGI-2 velocity shape mismatch");
    for (std::size_t i = 0; i < x.size(); ++i) x[i] -= velocity[i] * dt;
    if (!x.empty()) check_values(x);
}

template<class Adapter>
Latents evaluate(const Evaluation& eval, Adapter& a) {
    auto hidden = a.embed(eval);
    // DeviceState supplies stack through ADL and stays on device through the head.
    stack(hidden, a);
    if constexpr (requires { a.denoise_device(eval, hidden); })
        return a.denoise_device(eval, hidden);
    else
        return a.velocity(eval, std::span<const float>(hidden));
}

template<class Adapter>
Latents denoise(const Input& in, Adapter& a, const ModelConfig& cfg) {
    cfg.validate();
    auto x = initialize(in);
    std::vector<float> times(in.noise.frames);
    float vt = 1, at = 1;
    for (int i = 0; i < cfg.steps; ++i) {
        std::fill(times.begin(), times.end(), vt);
        if (in.mode == Mode::i2v) times.front() = 0;
        const Evaluation eval{in.mode, x.video, times, x.audio, at, in.references};
        const auto velocity = evaluate(eval, a);
        const float next = float(cfg.steps - i - 1) / float(cfg.steps);
        const float next_v = shifted(next, cfg.shift), next_a = shifted(next, cfg.audio_shift);
        euler(x.video, velocity.video, vt - next_v);
        hold_first(in, x.video);
        euler(x.audio, velocity.audio, at - next_a);
        vt = next_v;
        at = next_a;
    }
    return x;
}
} // namespace strix::magi2::dit
