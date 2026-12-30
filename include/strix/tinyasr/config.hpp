#pragma once

// Clean POD configuration structs for Telegram's TinyASR Zipformer2 Transducer.
// Pure C++20, zero heap allocations, no GPU/framework dependencies.

#include <array>
#include <cstddef>
#include <cstdint>

namespace strix::tinyasr {

enum class QuantMode : std::uint8_t {
    Fp32 = 0,
    Int4 = 1,
};

constexpr const char* quant_mode_name(QuantMode mode) noexcept {
    switch (mode) {
        case QuantMode::Fp32: return "fp32";
        case QuantMode::Int4: return "int4";
    }
    return "unknown";
}

struct FrontendConfig {
    int sample_rate = 16000;
    int n_mels = 80;
    float frame_length_ms = 25.0f;
    float frame_shift_ms = 10.0f;
    float preemph = 0.97f;
    float dither = 0.0f;
    float low_freq_hz = 20.0f;
    float high_freq_hz = 7600.0f;  // If < 0, interpreted as Nyquist + high_freq_hz (Kaldi style).
    float eps = 1.1920928955078125e-7f;
    bool remove_dc_offset = true;
    bool use_povey_window = true;  // true = Povey (Hann^0.85), false = Hamming.
    bool use_energy = false;
    bool snip_edges = true;
    bool round_to_power_of_two = true;

    constexpr int frame_length_samples() const noexcept {
        return static_cast<int>(static_cast<double>(sample_rate) * static_cast<double>(frame_length_ms) * 0.001 + 0.5);
    }

    constexpr int frame_shift_samples() const noexcept {
        return static_cast<int>(static_cast<double>(sample_rate) * static_cast<double>(frame_shift_ms) * 0.001 + 0.5);
    }

    constexpr int fft_size() const noexcept {
        int n = frame_length_samples();
        if (n <= 0) return 0;
        if (!round_to_power_of_two) return n;
        int p = 1;
        while (p < n) p <<= 1;
        return p;
    }
};

struct ZipformerStackConfig {
    std::uint32_t num_layers = 0;
    std::uint32_t downsampling_factor = 1;
    std::uint32_t encoder_dim = 0;
    std::uint32_t feedforward_dim = 0;
    std::uint32_t num_heads = 0;
    std::uint32_t attention_dim = 0;
    std::uint32_t query_head_dim = 32;
    std::uint32_t pos_head_dim = 4;
    std::uint32_t value_head_dim = 12;
    std::uint32_t cnn_module_kernel = 31;
};

static constexpr std::size_t kMaxZipformerStacks = 6;

struct ZipformerEncoderConfig {
    std::uint32_t num_stacks = 6;
    std::uint32_t subsampling_factor = 4;
    std::uint32_t conv2d_out_channels = 128;
    std::array<ZipformerStackConfig, kMaxZipformerStacks> stacks{};
};

struct PredictorConfig {
    std::uint32_t context_size = 2;
    std::uint32_t decoder_dim = 512;
};

struct JoinerConfig {
    std::uint32_t joiner_dim = 512;
};

struct VocabConfig {
    std::uint32_t vocab_size = 5000;
    std::uint32_t blank_id = 0;
    std::uint32_t sos_id = 1;
    std::uint32_t eos_id = 1;
    std::uint32_t unk_id = 2;
    std::uint32_t num_languages = 75;
};

struct StreamingConfig {
    std::uint32_t chunk_frames = 32;
    std::uint32_t left_context_frames = 64;
    std::uint32_t right_context_frames = 0;
    bool second_pass_full_context = true;
};

struct VadConfig {
    float frame_ms = 20.0f;
    float hop_ms = 10.0f;
    float energy_threshold_db = -42.0f;
    float noise_floor_margin_db = 10.0f;
    float min_speech_ms = 100.0f;
    float min_silence_ms = 200.0f;
    float padding_ms = 60.0f;
};

struct TinyAsrConfig {
    FrontendConfig frontend{};
    ZipformerEncoderConfig encoder{};
    PredictorConfig predictor{};
    JoinerConfig joiner{};
    VocabConfig vocab{};
    StreamingConfig streaming{};
    VadConfig vad{};
    QuantMode quant_mode = QuantMode::Int4;
    std::uint32_t approx_params_millions = 63;

    static constexpr TinyAsrConfig default_config() noexcept {
        TinyAsrConfig cfg{};
        cfg.encoder.num_stacks = 6;
        cfg.encoder.subsampling_factor = 4;
        cfg.encoder.conv2d_out_channels = 128;
        cfg.encoder.stacks = {{
            ZipformerStackConfig{2, 1, 192, 512, 4, 128, 32, 4, 12, 31},
            ZipformerStackConfig{2, 2, 256, 768, 4, 128, 32, 4, 12, 31},
            ZipformerStackConfig{3, 4, 384, 1024, 4, 128, 32, 4, 12, 15},
            ZipformerStackConfig{4, 8, 512, 1536, 8, 256, 32, 4, 12, 15},
            ZipformerStackConfig{3, 4, 384, 1024, 4, 128, 32, 4, 12, 15},
            ZipformerStackConfig{2, 2, 256, 768, 4, 128, 32, 4, 12, 31},
        }};
        return cfg;
    }

    constexpr bool validate() const noexcept {
        if (frontend.sample_rate <= 0 || frontend.n_mels <= 0) return false;
        if (frontend.frame_length_samples() <= 0 || frontend.frame_shift_samples() <= 0) return false;
        if (frontend.fft_size() < frontend.frame_length_samples()) return false;
        if (frontend.preemph < 0.0f || frontend.preemph >= 1.0f) return false;
        if (frontend.eps <= 0.0f) return false;
        const float nyquist = 0.5f * static_cast<float>(frontend.sample_rate);
        const float hi = frontend.high_freq_hz < 0.0f ? (nyquist + frontend.high_freq_hz) : frontend.high_freq_hz;
        if (frontend.low_freq_hz < 0.0f || hi <= frontend.low_freq_hz || hi > nyquist) return false;

        if (encoder.num_stacks == 0 || encoder.num_stacks > kMaxZipformerStacks) return false;
        if (encoder.subsampling_factor == 0) return false;
        for (std::size_t i = 0; i < encoder.num_stacks; ++i) {
            const auto& s = encoder.stacks[i];
            if (s.num_layers == 0 || s.downsampling_factor == 0 || s.encoder_dim == 0 ||
                s.feedforward_dim == 0 || s.num_heads == 0 || s.attention_dim == 0 ||
                s.cnn_module_kernel == 0) {
                return false;
            }
        }

        if (predictor.context_size == 0 || predictor.decoder_dim == 0) return false;
        if (joiner.joiner_dim == 0) return false;
        if (vocab.vocab_size == 0 || vocab.blank_id >= vocab.vocab_size ||
            vocab.sos_id >= vocab.vocab_size || vocab.eos_id >= vocab.vocab_size ||
            vocab.unk_id >= vocab.vocab_size) {
            return false;
        }
        if (streaming.chunk_frames == 0) return false;
        if (vad.frame_ms <= 0.0f || vad.hop_ms <= 0.0f) return false;
        return true;
    }
};

}  // namespace strix::tinyasr
