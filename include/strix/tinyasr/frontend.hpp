#pragma once

// Dependency-free audio frontend for TinyASR:
//   - WAV reader/writer (PCM 16/24/32-bit and IEEE float32, mono or multi-channel downmix)
//   - Windowed-sinc anti-aliased resampler to 16 kHz
//   - Kaldi-compatible 80-bin log-mel filterbank extractor (batch and streaming chunkable,
//     supporting both snip_edges=true and snip_edges=false with edge reflection)
//   - Lightweight energy/VAD speech segmenter

#include "strix/tinyasr/config.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strix::tinyasr {

struct AudioBuffer {
    int sample_rate = 0;
    std::vector<float> samples;  // Mono normalized to [-1.0, 1.0].
};

// WAV I/O (PCM 16/24/32-bit, IEEE float32, and WAVE_FORMAT_EXTENSIBLE variants).
bool load_wav_from_memory(const std::uint8_t* data, std::size_t size, AudioBuffer& out, std::string* error = nullptr);
bool load_wav_file(const std::string& path, AudioBuffer& out, std::string* error = nullptr);
bool write_wav_pcm16_to_memory(const AudioBuffer& audio, std::vector<std::uint8_t>& out, std::string* error = nullptr);
bool write_wav_pcm16_file(const std::string& path, const AudioBuffer& audio, std::string* error = nullptr);

// Kaiser-windowed sinc anti-aliased resampler.
std::vector<float> resample_sinc(const std::vector<float>& input, int src_rate, int dst_rate);
// Compatibility wrapper forwarding to resample_sinc().
std::vector<float> resample_linear(const std::vector<float>& input, int src_rate, int dst_rate);
AudioBuffer resample_to_16k(const AudioBuffer& input);

// Kaldi-compatible log-mel / fbank extractor.
class FbankExtractor {
public:
    explicit FbankExtractor(const FrontendConfig& config = {});

    const FrontendConfig& config() const noexcept { return config_; }
    int frame_length_samples() const noexcept { return frame_length_; }
    int frame_shift_samples() const noexcept { return frame_shift_; }
    int fft_size() const noexcept { return fft_size_; }
    int n_mels() const noexcept { return config_.n_mels; }

    // Number of complete frames produced from `num_samples` samples.
    std::size_t num_frames(std::size_t num_samples) const noexcept;

    // Computes a single frame of size `config_.n_mels` from `frame_length_` samples.
    // Thread-safe: uses per-thread scratch buffers (zero heap allocations after first call per thread).
    void compute_frame(const float* frame_samples, float* out_mel) const;

    // Batch extraction returning flattened [num_frames, n_mels] row-major features.
    std::vector<float> compute_features(const float* samples, std::size_t num_samples) const;
    std::vector<float> compute_features(const std::vector<float>& samples) const {
        return compute_features(samples.data(), samples.size());
    }

    // Utility: Hz <-> Mel conversions (Kaldi formula).
    static float hz_to_mel(float hz) noexcept;
    static float mel_to_hz(float mel) noexcept;

    // Returns the center frequency (Hz) of mel bin `bin` in [0, n_mels).
    float mel_bin_center_hz(int bin) const noexcept;

private:
    struct SparseMelFilter {
        int offset = 0;
        std::vector<float> weights;
    };

    struct FrameScratch {
        std::vector<float> windowed;
        std::vector<float> real;
        std::vector<float> imag;
        std::vector<float> power;

        void ensure_size(int frame_length, int fft_size) {
            const auto fl = static_cast<std::size_t>(frame_length);
            const auto nf = static_cast<std::size_t>(fft_size);
            const auto np = static_cast<std::size_t>(fft_size / 2 + 1);
            if (windowed.size() < fl) windowed.resize(fl);
            if (real.size() < nf) real.resize(nf);
            if (imag.size() < nf) imag.resize(nf);
            if (power.size() < np) power.resize(np);
        }
    };

    void init_window();
    void init_fft();
    void init_mel_banks();
    void fft_radix2(std::vector<float>& real, std::vector<float>& imag) const;
    void compute_frame_with_scratch(const float* frame_samples, float* out_mel, FrameScratch& scratch) const;

    FrontendConfig config_{};
    int frame_length_ = 0;
    int frame_shift_ = 0;
    int fft_size_ = 0;
    std::vector<float> window_;
    std::vector<int> bit_reverse_;
    std::vector<float> twiddle_cos_;
    std::vector<float> twiddle_sin_;
    std::vector<SparseMelFilter> mel_filters_;
    std::vector<float> mel_centers_hz_;
};

// Streaming chunkable fbank extractor that shares the exact frame math of FbankExtractor.
class StreamingFbank {
public:
    explicit StreamingFbank(const FrontendConfig& config = {});

    const FbankExtractor& extractor() const noexcept { return extractor_; }

    // Appends PCM samples to the internal buffer.
    void accept_waveform(const float* samples, std::size_t num_samples);
    void accept_waveform(const std::vector<float>& samples) {
        accept_waveform(samples.data(), samples.size());
    }

    // Number of complete frames currently available to drain without end-of-stream reflection.
    std::size_t num_frames_ready() const noexcept;

    // Appends up to `max_frames` (0 = all ready frames) flattened [frames, n_mels] to `out`.
    // Returns the number of frames appended.
    std::size_t drain_frames(std::vector<float>& out, std::size_t max_frames = 0);

    // Signals end-of-stream and flushes remaining edge-reflected frames (needed when snip_edges=false).
    // Returns the number of frames appended.
    std::size_t flush_frames(std::vector<float>& out);

    // Clears buffered samples and resets state.
    void reset() noexcept;

private:
    std::size_t pad_left() const noexcept;
    void compact_buffer();

    FbankExtractor extractor_;
    std::vector<float> buffer_;
    std::size_t base_sample_idx_ = 0;  // Global sample index of buffer_[0].
    std::size_t next_frame_ = 0;       // Next frame index to emit.
    std::vector<float> frame_scratch_; // Reused when extracting reflected edge frames.
    bool finished_ = false;
};

// Lightweight energy/VAD segmenter.
struct VadSegment {
    std::size_t start_sample = 0;
    std::size_t end_sample = 0;
    float mean_db = -100.0f;
    float peak_db = -100.0f;
};

std::vector<VadSegment> detect_speech_segments(
    const float* samples,
    std::size_t num_samples,
    int sample_rate,
    const VadConfig& config = {});

inline std::vector<VadSegment> detect_speech_segments(
    const AudioBuffer& audio,
    const VadConfig& config = {}) {
    return detect_speech_segments(audio.samples.data(), audio.samples.size(), audio.sample_rate, config);
}

}  // namespace strix::tinyasr
