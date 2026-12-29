#pragma once

#include "strix/models/magi2/magi2_dit_step.hpp"

#include <array>
#include <cstdint>
#include <limits>

namespace strix::magi2::sequence {

struct Request {
    dit::Mode mode;
    int width, height, frames; // decoded pixels and frames
    float fps;
    std::size_t text_rows;
    std::optional<std::size_t> audio_len{};
};

enum class Modality { video, audio, text };
struct Row {
    Modality modality;
    std::size_t index; // within modality
    std::array<float, 10> coords; // same layout as dit::ReferenceRow
};

using Features = std::array<float, 256>;

// Fourier input to the time projection, cosine half followed by sine half.
inline Features sinusoidal(float time) {
    Features result{};
    constexpr auto half = result.size() / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const double phase = 1000.0 * time * std::pow(10000.0, -double(i) / half);
        result[i] = float(std::cos(phase));
        result[i + half] = float(std::sin(phase));
    }
    return result;
}

struct Step {
    float video, audio;
    Features video_features, audio_features;
};

// Index rows lazily so even a plan for a long clip needs no latent allocation.
class Builder {
    Request request_;
    ModelConfig cfg_;
    std::size_t audio_{};
    static constexpr std::size_t limit = std::numeric_limits<std::uint32_t>::max();

public:
    explicit Builder(Request r, ModelConfig cfg = {}) : request_(r), cfg_(cfg) {
        cfg.validate();
        if (!cfg.multimodal_rope) throw std::invalid_argument("MAGI-2 requires multimodal RoPE");
        if (r.width <= 0 || r.height <= 0 || r.width % 16 || r.height % 16)
            throw std::invalid_argument("MAGI-2 dimensions must be positive multiples of 16");
        if (r.frames <= 0 || (r.frames - 1) % 4 || !(r.fps > 0) || !std::isfinite(r.fps))
            throw std::invalid_argument("expected 4n+1 frames and positive finite fps");
        if (r.mode == dit::Mode::t2i || r.mode == dit::Mode::i2i) {
            if (r.frames != 1 || r.audio_len.value_or(0))
                throw std::invalid_argument("image modes require one frame and no audio");
        } else if (r.audio_len) {
            audio_ = *r.audio_len;
            if (!audio_) throw std::invalid_argument("video requires audio rows");
        } else {
            const double n = std::ceil(double(r.frames) * cfg.audio_latent_fps / r.fps);
            if (n > limit) throw std::overflow_error("MAGI-2 audio length overflow");
            audio_ = static_cast<std::size_t>(n);
        }
        if (width() > limit / height() / frames() || audio_ > limit - video_rows() ||
            r.text_rows > limit - video_rows() - audio_)
            throw std::overflow_error("MAGI-2 row count overflow");
        if (!std::isfinite(float(r.frames) / r.fps * cfg.time_pos_fps) ||
            !std::isfinite(float(audio_) * cfg.time_pos_fps / cfg.audio_latent_fps))
            throw std::overflow_error("MAGI-2 time coordinate overflow");
    }

    std::size_t width() const { return std::size_t(request_.width / 16); }
    std::size_t height() const { return std::size_t(request_.height / 16); }
    std::size_t frames() const { return std::size_t(request_.frames / 4 + 1); }
    std::size_t video_rows() const { return width() * height() * frames(); }
    std::size_t audio_len() const { return audio_; }
    std::size_t size() const { return video_rows() + audio_ + request_.text_rows; }

    dit::Noise noise(std::span<const float> video, std::span<const float> audio = {}) const {
        if (video.size() != video_rows() * 48 || audio.size() != audio_ * 64)
            throw std::invalid_argument("MAGI-2 noise does not match sequence");
        return {video, frames(), audio, request_.fps};
    }

    // The returned views borrow the caller's latent and reference storage.
    dit::Input input(std::span<const float> video, std::span<const float> audio = {},
                     std::span<const float> image = {}, float strength = 1,
                     std::span<const dit::ReferenceRow> references = {}) const {
        return {request_.mode, noise(video, audio), image, strength, references};
    }

    // Append these static rows after the generated grid, audio and text.
    std::vector<dit::ReferenceRow> reference_rows(const dit::References& refs,
                                                  const dit::Noise& generated) const {
        if (request_.mode != dit::Mode::r2v)
            throw std::invalid_argument("reference rows require r2v");
        return dit::reference_rows(refs, noise(generated.video, generated.audio),
                                   request_.text_rows, cfg_);
    }

    Row row(std::size_t i) const {
        if (i >= size()) throw std::out_of_range("MAGI-2 row");
        if (i < video_rows()) {
            const auto f = i / width() / height();
            const float seconds = f ? (4 * float(f) - 1) / request_.fps : 0;
            const float t = float(frames()), h = float(height()), w = float(width());
            return {Modality::video, i, {0, seconds * cfg_.time_pos_fps,
                float(i / width() % height()), float(i % width()), t,h,w,t,h,w}};
        }
        i -= video_rows();
        if (i < audio_) {
            const float time = (float(i) + .5f) * cfg_.time_pos_fps / cfg_.audio_latent_fps;
            return {Modality::audio, i, {1,time,0,0,float(audio_),1,1,float(audio_),1,1}};
        }
        i -= audio_;
        return {Modality::text, i, {2 + float(i),0,0,0,1,1,1,1,1,1}};
    }

    // Include the Euler endpoint. The clean I2V plane uses time zero.
    Step step(int i) const {
        if (i < 0 || i > cfg_.steps) throw std::out_of_range("MAGI-2 step");
        const float t = float(cfg_.steps - i) / float(cfg_.steps);
        const float v = dit::shifted(t, cfg_.shift);
        const float a = audio_ ? dit::shifted(t, cfg_.audio_shift) : 0;
        return {v, a, sinusoidal(v), sinusoidal(a)};
    }

    float row_time(std::size_t i, const Step& s) const {
        const auto m = row(i).modality;
        if (m == Modality::audio) return s.audio;
        if (m == Modality::text || (request_.mode == dit::Mode::i2v && i < width() * height()))
            return 0;
        return s.video;
    }
};
} // namespace strix::magi2::sequence
