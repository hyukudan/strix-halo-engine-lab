#pragma once

// Clean POD configuration structs for Telegram's TinyASR Zipformer2 Transducer.
// Pure C++20, zero heap allocations, no GPU/framework dependencies.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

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
    bool snip_edges = false;  // Training uses Lhotse Fbank defaults (snip_edges=false).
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
    std::uint32_t subsampling_factor = 2;          // Embed Conv2d /2 -> 50 Hz.
    std::uint32_t output_downsampling_factor = 2;  // Learned output /2 -> 25 Hz.
    std::uint32_t pos_dim = 48;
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
    std::uint32_t vocab_size = 4128;  // 32 shared + 4 * 1024 for en-es-it-pt.
    std::uint32_t shared_size = 32;
    std::uint32_t lang_size = 1024;
    std::uint32_t blank_id = 0;
    std::uint32_t sos_id = 1;
    std::uint32_t eos_id = 1;
    std::uint32_t unk_id = 2;
    std::uint32_t num_languages = 4;  // Languages in en-es-it-pt pack (75 across 38 packs).
};

struct StreamingConfig {
    std::uint32_t chunk_frames = 16;          // 50 Hz frames (320 ms).
    std::uint32_t left_context_frames = 128;  // 50 Hz frames (2.56 s).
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
    std::uint32_t approx_params_millions = 62;

    static constexpr TinyAsrConfig default_config() noexcept {
        TinyAsrConfig cfg{};
        cfg.encoder.num_stacks = 6;
        cfg.encoder.subsampling_factor = 2;
        cfg.encoder.output_downsampling_factor = 2;
        cfg.encoder.pos_dim = 48;
        cfg.encoder.conv2d_out_channels = 128;
        cfg.encoder.stacks = {{
            ZipformerStackConfig{2, 1, 192, 512, 4, 128, 32, 4, 12, 31},
            ZipformerStackConfig{2, 2, 256, 768, 4, 128, 32, 4, 12, 31},
            ZipformerStackConfig{3, 4, 384, 1024, 4, 128, 32, 4, 12, 15},
            ZipformerStackConfig{3, 8, 512, 1536, 8, 256, 32, 4, 12, 15},
            ZipformerStackConfig{3, 4, 384, 1024, 4, 128, 32, 4, 12, 15},
            ZipformerStackConfig{2, 2, 256, 768, 4, 128, 32, 4, 12, 31},
        }};
        return cfg;
    }

    // Minimal zero-allocation JSON parser for TinyASR checkpoint `config.json`.
    // Accepts either the full checkpoint JSON (containing `"runtime_config": { ... }`)
    // or a flat `runtime_config` JSON object.
    // Returns false and leaves `out` invalid if the JSON cannot be parsed.
    static bool parse_config_json(std::string_view json, TinyAsrConfig& out, const char** error = nullptr) noexcept {
        auto fail = [&](const char* msg) noexcept {
            if (error) *error = msg;
            out = TinyAsrConfig{};
            out.encoder.num_stacks = 0;
            return false;
        };

        auto skip_ws = [](std::string_view s, std::size_t& p) noexcept {
            while (p < s.size()) {
                const char c = s[p];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    ++p;
                } else {
                    break;
                }
            }
        };

        auto parse_string = [&](std::string_view s, std::size_t& p, std::string_view& str_out) noexcept -> bool {
            skip_ws(s, p);
            if (p >= s.size() || s[p] != '"') return false;
            ++p;
            const std::size_t start = p;
            while (p < s.size()) {
                if (s[p] == '\\') {
                    p += 2;
                    if (p > s.size()) return false;
                    continue;
                }
                if (s[p] == '"') {
                    str_out = s.substr(start, p - start);
                    ++p;
                    return true;
                }
                ++p;
            }
            return false;
        };

        auto parse_uint = [&](std::string_view s, std::size_t& p, std::uint32_t& val_out) noexcept -> bool {
            skip_ws(s, p);
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            std::uint64_t v = 0;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
                v = v * 10u + static_cast<std::uint64_t>(s[p] - '0');
                if (v > 0xFFFFFFFFull) return false;
                ++p;
            }
            val_out = static_cast<std::uint32_t>(v);
            return true;
        };

        auto skip_value = [&](auto&& self, std::string_view s, std::size_t& p) noexcept -> bool {
            skip_ws(s, p);
            if (p >= s.size()) return false;
            const char c = s[p];
            if (c == '"') {
                std::string_view dummy;
                return parse_string(s, p, dummy);
            }
            if (c == '{') {
                ++p;
                skip_ws(s, p);
                if (p < s.size() && s[p] == '}') {
                    ++p;
                    return true;
                }
                while (p < s.size()) {
                    std::string_view k;
                    if (!parse_string(s, p, k)) return false;
                    skip_ws(s, p);
                    if (p >= s.size() || s[p] != ':') return false;
                    ++p;
                    if (!self(self, s, p)) return false;
                    skip_ws(s, p);
                    if (p < s.size() && s[p] == ',') {
                        ++p;
                        continue;
                    }
                    if (p < s.size() && s[p] == '}') {
                        ++p;
                        return true;
                    }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++p;
                skip_ws(s, p);
                if (p < s.size() && s[p] == ']') {
                    ++p;
                    return true;
                }
                while (p < s.size()) {
                    if (!self(self, s, p)) return false;
                    skip_ws(s, p);
                    if (p < s.size() && s[p] == ',') {
                        ++p;
                        continue;
                    }
                    if (p < s.size() && s[p] == ']') {
                        ++p;
                        return true;
                    }
                    return false;
                }
                return false;
            }
            // Number, true, false, null.
            const std::size_t start = p;
            while (p < s.size()) {
                const char ch = s[p];
                if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                    break;
                }
                ++p;
            }
            return p > start;
        };

        auto parse_indexed_key = [](std::string_view key, std::string_view prefix, std::size_t& idx_out) noexcept -> bool {
            if (key.size() <= prefix.size() || key.substr(0, prefix.size()) != prefix) return false;
            const std::string_view tail = key.substr(prefix.size());
            std::size_t idx = 0;
            for (char c : tail) {
                if (c < '0' || c > '9') return false;
                idx = idx * 10u + static_cast<std::size_t>(c - '0');
            }
            if (idx >= kMaxZipformerStacks) return false;
            idx_out = idx;
            return true;
        };

        auto parse_runtime_obj = [&](std::string_view obj, TinyAsrConfig& cfg, bool& any_key) noexcept -> bool {
            std::size_t p = 0;
            skip_ws(obj, p);
            if (p >= obj.size() || obj[p] != '{') return false;
            ++p;
            skip_ws(obj, p);
            if (p < obj.size() && obj[p] == '}') return true;

            while (p < obj.size()) {
                std::string_view key;
                if (!parse_string(obj, p, key)) return false;
                skip_ws(obj, p);
                if (p >= obj.size() || obj[p] != ':') return false;
                ++p;
                skip_ws(obj, p);

                // Parse integer value if present; skip non-integer keys gracefully.
                std::uint32_t val = 0;
                const bool is_uint = (p < obj.size() && obj[p] >= '0' && obj[p] <= '9') && parse_uint(obj, p, val);
                if (!is_uint) {
                    if (!skip_value(skip_value, obj, p)) return false;
                } else {
                    any_key = true;
                    std::size_t idx = 0;
                    if (key == "shared") cfg.vocab.shared_size = val;
                    else if (key == "lang_size") cfg.vocab.lang_size = val;
                    else if (key == "n_langs") cfg.vocab.num_languages = val;
                    else if (key == "vocab") cfg.vocab.vocab_size = val;
                    else if (key == "pos_dim") cfg.encoder.pos_dim = val;
                    else if (key == "decoder_dim") cfg.predictor.decoder_dim = val;
                    else if (key == "joiner_dim") cfg.joiner.joiner_dim = val;
                    else if (key == "context") cfg.predictor.context_size = val;
                    else if (key == "blank") cfg.vocab.blank_id = val;
                    else if (key == "left_context") cfg.streaming.left_context_frames = val;
                    else if (key == "chunk") cfg.streaming.chunk_frames = val;
                    else if (key == "n_stacks") cfg.encoder.num_stacks = val;
                    else if (parse_indexed_key(key, "num_encoder_layers.", idx)) cfg.encoder.stacks[idx].num_layers = val;
                    else if (parse_indexed_key(key, "downsampling_factor.", idx)) cfg.encoder.stacks[idx].downsampling_factor = val;
                    else if (parse_indexed_key(key, "feedforward_dim.", idx)) cfg.encoder.stacks[idx].feedforward_dim = val;
                    else if (parse_indexed_key(key, "num_heads.", idx)) cfg.encoder.stacks[idx].num_heads = val;
                    else if (parse_indexed_key(key, "encoder_dim.", idx)) cfg.encoder.stacks[idx].encoder_dim = val;
                    else if (parse_indexed_key(key, "query_head_dim.", idx)) cfg.encoder.stacks[idx].query_head_dim = val;
                    else if (parse_indexed_key(key, "pos_head_dim.", idx)) cfg.encoder.stacks[idx].pos_head_dim = val;
                    else if (parse_indexed_key(key, "value_head_dim.", idx)) cfg.encoder.stacks[idx].value_head_dim = val;
                    else if (parse_indexed_key(key, "cnn_module_kernel.", idx)) cfg.encoder.stacks[idx].cnn_module_kernel = val;
                }

                skip_ws(obj, p);
                if (p < obj.size() && obj[p] == ',') {
                    ++p;
                    continue;
                }
                if (p < obj.size() && obj[p] == '}') {
                    return true;
                }
                return false;
            }
            return false;
        };

        std::size_t p = 0;
        skip_ws(json, p);
        if (p >= json.size() || json[p] != '{') {
            return fail("config.json must be a JSON object");
        }

        // First scan top-level object for "runtime_config".
        std::string_view runtime_slice{};
        bool found_runtime = false;
        {
            std::size_t q = p + 1;
            skip_ws(json, q);
            if (q < json.size() && json[q] != '}') {
                while (q < json.size()) {
                    std::string_view key;
                    if (!parse_string(json, q, key)) return fail("malformed key in config.json");
                    skip_ws(json, q);
                    if (q >= json.size() || json[q] != ':') return fail("missing ':' in config.json");
                    ++q;
                    skip_ws(json, q);
                    const std::size_t val_start = q;
                    if (!skip_value(skip_value, json, q)) return fail("malformed value in config.json");
                    if (key == "runtime_config") {
                        runtime_slice = json.substr(val_start, q - val_start);
                        found_runtime = true;
                    }
                    skip_ws(json, q);
                    if (q < json.size() && json[q] == ',') {
                        ++q;
                        continue;
                    }
                    if (q < json.size() && json[q] == '}') {
                        break;
                    }
                    return fail("malformed object separator in config.json");
                }
            }
        }

        TinyAsrConfig cfg = default_config();
        bool any_key = false;
        const std::string_view target = found_runtime ? runtime_slice : json.substr(p);
        if (!parse_runtime_obj(target, cfg, any_key)) {
            return fail("failed to parse runtime_config object");
        }
        if (!any_key) {
            return fail("config.json contained no recognized numeric runtime_config fields");
        }
        for (std::size_t i = 0; i < cfg.encoder.num_stacks && i < kMaxZipformerStacks; ++i) {
            auto& s = cfg.encoder.stacks[i];
            if (s.num_heads > 0 && s.query_head_dim > 0) {
                s.attention_dim = s.num_heads * s.query_head_dim;
            }
        }
        out = cfg;
        return true;
    }

    static TinyAsrConfig from_config_json(std::string_view json) noexcept {
        TinyAsrConfig cfg{};
        if (!parse_config_json(json, cfg)) {
            cfg = TinyAsrConfig{};
            cfg.encoder.num_stacks = 0;
        }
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
        if (encoder.subsampling_factor == 0 || encoder.output_downsampling_factor == 0) return false;
        if (encoder.pos_dim == 0) return false;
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
