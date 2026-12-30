#include "strix/tinyasr/config.hpp"
#include "strix/tinyasr/frontend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

std::vector<float> make_sine(int sample_rate, float freq_hz, float amp, float duration_s) {
    const std::size_t n = static_cast<std::size_t>(std::llround(static_cast<double>(sample_rate) * duration_s));
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = amp * static_cast<float>(std::sin(2.0 * kPi * freq_hz * static_cast<double>(i) / sample_rate));
    }
    return out;
}

void append_le_u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void append_le_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void append_fourcc(std::vector<std::uint8_t>& out, const char* tag) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(tag[i]));
}

std::vector<std::uint8_t> make_stereo_wav_f32(const std::vector<float>& left, const std::vector<float>& right, int sr) {
    const std::uint32_t frames = static_cast<std::uint32_t>(left.size());
    const std::uint32_t data_bytes = frames * 2u * 4u;
    std::vector<std::uint8_t> out;
    append_fourcc(out, "RIFF");
    append_le_u32(out, 36u + data_bytes);
    append_fourcc(out, "WAVE");
    append_fourcc(out, "fmt ");
    append_le_u32(out, 16u);
    append_le_u16(out, 3u);  // IEEE float
    append_le_u16(out, 2u);  // stereo
    append_le_u32(out, static_cast<std::uint32_t>(sr));
    append_le_u32(out, static_cast<std::uint32_t>(sr) * 8u);
    append_le_u16(out, 8u);
    append_le_u16(out, 32u);
    append_fourcc(out, "data");
    append_le_u32(out, data_bytes);
    for (std::size_t i = 0; i < left.size(); ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &left[i], sizeof(bits));
        append_le_u32(out, bits);
        std::memcpy(&bits, &right[i], sizeof(bits));
        append_le_u32(out, bits);
    }
    return out;
}

std::vector<std::uint8_t> make_wav_pcm(const std::vector<std::int32_t>& samples, int sr, std::uint16_t bits,
                                       std::uint16_t audio_format = 1u) {
    const std::uint16_t bps = static_cast<std::uint16_t>(bits / 8u);
    const std::uint32_t data_bytes = static_cast<std::uint32_t>(samples.size()) * (bps > 0 ? bps : 1u);
    std::vector<std::uint8_t> out;
    append_fourcc(out, "RIFF");
    append_le_u32(out, 36u + data_bytes);
    append_fourcc(out, "WAVE");
    append_fourcc(out, "fmt ");
    append_le_u32(out, 16u);
    append_le_u16(out, audio_format);
    append_le_u16(out, 1u);  // mono
    append_le_u32(out, static_cast<std::uint32_t>(sr));
    append_le_u32(out, static_cast<std::uint32_t>(sr) * (bps > 0 ? bps : 1u));
    append_le_u16(out, bps);
    append_le_u16(out, bits);
    append_fourcc(out, "data");
    append_le_u32(out, data_bytes);
    for (std::int32_t s : samples) {
        for (std::uint16_t b = 0; b < (bps > 0 ? bps : 1u); ++b) {
            out.push_back(static_cast<std::uint8_t>((static_cast<std::uint32_t>(s) >> (8u * b)) & 0xFFu));
        }
    }
    return out;
}

float rms_value(const std::vector<float>& x, std::size_t skip = 0) {
    if (x.size() <= 2 * skip) {
        return 0.0f;
    }
    double sum_sq = 0.0;
    const std::size_t n = x.size() - 2 * skip;
    for (std::size_t i = skip; i < x.size() - skip; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n)));
}

void test_config() {
    using namespace strix::tinyasr;
    const TinyAsrConfig cfg = TinyAsrConfig::default_config();
    check(cfg.validate(), "default TinyAsrConfig should be valid");
    check(cfg.frontend.sample_rate == 16000, "sample_rate == 16000");
    check(cfg.frontend.n_mels == 80, "n_mels == 80");
    check(!cfg.frontend.snip_edges, "default snip_edges == false");
    check(cfg.frontend.frame_length_samples() == 400, "25ms @ 16kHz == 400 samples");
    check(cfg.frontend.frame_shift_samples() == 160, "10ms @ 16kHz == 160 samples");
    check(cfg.frontend.fft_size() == 512, "fft_size == 512");
    check(cfg.encoder.num_stacks == 6, "Zipformer2 num_stacks == 6");
    check(cfg.encoder.subsampling_factor == 2, "embed subsampling_factor == 2");
    check(cfg.encoder.output_downsampling_factor == 2, "output_downsampling_factor == 2");
    check(cfg.encoder.pos_dim == 48, "pos_dim == 48");
    check(cfg.encoder.stacks[3].num_layers == 3, "stack 3 num_layers == 3");
    check(cfg.vocab.vocab_size == 4128, "vocab_size == 4128");
    check(cfg.vocab.shared_size == 32, "shared_size == 32");
    check(cfg.vocab.lang_size == 1024, "lang_size == 1024");
    check(cfg.vocab.num_languages == 4, "en-es-it-pt num_languages == 4");
    check(cfg.streaming.chunk_frames == 16, "chunk_frames == 16");
    check(cfg.streaming.left_context_frames == 128, "left_context_frames == 128");
    check(std::string(quant_mode_name(QuantMode::Fp32)) == "fp32", "quant_mode_name(Fp32)");
    check(std::string(quant_mode_name(QuantMode::Int4)) == "int4", "quant_mode_name(Int4)");

    // Parse real en-es-it-pt checkpoint config.json.
    constexpr const char* kEnEsItPtJson = R"json({
  "format": "TZF3",
  "architecture": "zipformer",
  "runtime_config": {
    "shared": 32,
    "lang_size": 1024,
    "n_langs": 4,
    "vocab": 4128,
    "pos_dim": 48,
    "decoder_dim": 512,
    "joiner_dim": 512,
    "context": 2,
    "blank": 0,
    "left_context": 128,
    "chunk": 16,
    "num_encoder_layers.0": 2,
    "num_encoder_layers.1": 2,
    "num_encoder_layers.2": 3,
    "num_encoder_layers.3": 3,
    "num_encoder_layers.4": 3,
    "num_encoder_layers.5": 2,
    "downsampling_factor.0": 1,
    "downsampling_factor.1": 2,
    "downsampling_factor.2": 4,
    "downsampling_factor.3": 8,
    "downsampling_factor.4": 4,
    "downsampling_factor.5": 2,
    "feedforward_dim.0": 512,
    "feedforward_dim.1": 768,
    "feedforward_dim.2": 1024,
    "feedforward_dim.3": 1536,
    "feedforward_dim.4": 1024,
    "feedforward_dim.5": 768,
    "num_heads.0": 4,
    "num_heads.1": 4,
    "num_heads.2": 4,
    "num_heads.3": 8,
    "num_heads.4": 4,
    "num_heads.5": 4,
    "encoder_dim.0": 192,
    "encoder_dim.1": 256,
    "encoder_dim.2": 384,
    "encoder_dim.3": 512,
    "encoder_dim.4": 384,
    "encoder_dim.5": 256,
    "query_head_dim.0": 32,
    "query_head_dim.1": 32,
    "query_head_dim.2": 32,
    "query_head_dim.3": 32,
    "query_head_dim.4": 32,
    "query_head_dim.5": 32,
    "value_head_dim.0": 12,
    "value_head_dim.1": 12,
    "value_head_dim.2": 12,
    "value_head_dim.3": 12,
    "value_head_dim.4": 12,
    "value_head_dim.5": 12,
    "pos_head_dim.0": 4,
    "pos_head_dim.1": 4,
    "pos_head_dim.2": 4,
    "pos_head_dim.3": 4,
    "pos_head_dim.4": 4,
    "pos_head_dim.5": 4,
    "cnn_module_kernel.0": 31,
    "cnn_module_kernel.1": 31,
    "cnn_module_kernel.2": 15,
    "cnn_module_kernel.3": 15,
    "cnn_module_kernel.4": 15,
    "cnn_module_kernel.5": 31,
    "n_stacks": 6
  },
  "text_config": {
    "lang.0": "en",
    "lang.1": "es",
    "lang.2": "it",
    "lang.3": "pt"
  }
})json";

    const TinyAsrConfig parsed = TinyAsrConfig::from_config_json(kEnEsItPtJson);
    check(parsed.validate(), "parsed en-es-it-pt config.json should be valid");
    check(parsed.vocab.vocab_size == 4128, "json vocab == 4128");
    check(parsed.vocab.shared_size == 32, "json shared == 32");
    check(parsed.vocab.lang_size == 1024, "json lang_size == 1024");
    check(parsed.vocab.num_languages == 4, "json n_langs == 4");
    check(parsed.encoder.pos_dim == 48, "json pos_dim == 48");
    check(parsed.encoder.num_stacks == 6, "json n_stacks == 6");
    check(parsed.encoder.stacks[0].num_layers == 2 && parsed.encoder.stacks[3].num_layers == 3 &&
              parsed.encoder.stacks[5].num_layers == 2,
          "json layers == {2,2,3,3,3,2}");
    check(parsed.encoder.stacks[3].attention_dim == 256, "json stack 3 attention_dim == 256");
    check(parsed.streaming.chunk_frames == 16, "json chunk == 16");
    check(parsed.streaming.left_context_frames == 128, "json left_context == 128");

    const TinyAsrConfig bad_json = TinyAsrConfig::from_config_json("{not json");
    check(!bad_json.validate(), "malformed config.json should yield invalid config");

    TinyAsrConfig bad = cfg;
    bad.frontend.n_mels = 0;
    check(!bad.validate(), "invalid n_mels should fail validation");
    bad = cfg;
    bad.vocab.blank_id = bad.vocab.vocab_size;
    check(!bad.validate(), "out-of-range blank_id should fail validation");
    bad = cfg;
    bad.encoder.pos_dim = 0;
    check(!bad.validate(), "zero pos_dim should fail validation");
}

void test_wav_roundtrip_and_stereo() {
    using namespace strix::tinyasr;
    AudioBuffer src;
    src.sample_rate = 16000;
    src.samples = make_sine(16000, 440.0f, 0.5f, 0.25f);

    std::vector<std::uint8_t> bytes;
    std::string err;
    check(write_wav_pcm16_to_memory(src, bytes, &err), "write_wav_pcm16_to_memory: " + err);

    AudioBuffer dst;
    check(load_wav_from_memory(bytes.data(), bytes.size(), dst, &err), "load_wav_from_memory: " + err);
    check(dst.sample_rate == src.sample_rate, "WAV round-trip sample_rate");
    check(dst.samples.size() == src.samples.size(), "WAV round-trip sample count");
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < src.samples.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(src.samples[i] - dst.samples[i]));
    }
    check(max_diff < 1e-4f, "WAV PCM16 round-trip max_diff < 1e-4 (got " + std::to_string(max_diff) + ")");

    // Stereo float32 downmix check: (0.6 + -0.2) / 2 == 0.2.
    std::vector<float> left(160, 0.6f);
    std::vector<float> right(160, -0.2f);
    const auto stereo_bytes = make_stereo_wav_f32(left, right, 16000);
    AudioBuffer down;
    check(load_wav_from_memory(stereo_bytes.data(), stereo_bytes.size(), down, &err), "load stereo f32 wav: " + err);
    check(down.samples.size() == 160, "stereo downmix frame count");
    check(std::fabs(down.samples[0] - 0.2f) < 1e-6f, "stereo downmix average value");

    // PCM 24-bit round-trip check.
    const std::vector<std::int32_t> pcm24_in = {0, 4194304, -4194304, 8388607, -8388608};
    const auto wav24 = make_wav_pcm(pcm24_in, 16000, 24u);
    AudioBuffer out24;
    check(load_wav_from_memory(wav24.data(), wav24.size(), out24, &err), "load pcm24 wav: " + err);
    check(out24.samples.size() == pcm24_in.size(), "pcm24 sample count");
    if (out24.samples.size() == pcm24_in.size()) {
        check(std::fabs(out24.samples[1] - 0.5f) < 1e-6f, "pcm24 +0.5");
        check(std::fabs(out24.samples[2] + 0.5f) < 1e-6f, "pcm24 -0.5");
        check(std::fabs(out24.samples[4] + 1.0f) < 1e-6f, "pcm24 -1.0");
    }

    // PCM 32-bit round-trip check.
    const std::vector<std::int32_t> pcm32_in = {0, 1073741824, -1073741824, -2147483647 - 1};
    const auto wav32 = make_wav_pcm(pcm32_in, 16000, 32u);
    AudioBuffer out32;
    check(load_wav_from_memory(wav32.data(), wav32.size(), out32, &err), "load pcm32 wav: " + err);
    check(out32.samples.size() == pcm32_in.size(), "pcm32 sample count");
    if (out32.samples.size() == pcm32_in.size()) {
        check(std::fabs(out32.samples[1] - 0.5f) < 1e-6f, "pcm32 +0.5");
        check(std::fabs(out32.samples[2] + 0.5f) < 1e-6f, "pcm32 -0.5");
        check(std::fabs(out32.samples[3] + 1.0f) < 1e-6f, "pcm32 -1.0");
    }

    // Invalid bits_per_sample / format must be rejected cleanly (no div-by-zero).
    const std::uint16_t bad_bits[] = {0u, 1u, 7u, 8u, 12u, 48u, 64u};
    for (std::uint16_t b : bad_bits) {
        const auto bad_wav = make_wav_pcm({0, 1, 2}, 16000, b);
        AudioBuffer bad_out;
        err.clear();
        check(!load_wav_from_memory(bad_wav.data(), bad_wav.size(), bad_out, &err),
              "invalid bits=" + std::to_string(b) + " must fail");
        check(!err.empty(), "invalid bits=" + std::to_string(b) + " sets error message");
    }
    const auto bad_fmt_wav = make_wav_pcm({0, 1, 2}, 16000, 16u, 2u);
    AudioBuffer bad_fmt_out;
    check(!load_wav_from_memory(bad_fmt_wav.data(), bad_fmt_wav.size(), bad_fmt_out, &err),
          "unsupported audio_format=2 must fail");
}

void test_resample() {
    using namespace strix::tinyasr;
    const auto s48 = make_sine(48000, 1000.0f, 0.7f, 0.5f);
    const auto s16 = resample_sinc(s48, 48000, 16000);
    check(s16.size() == 8000, "48kHz -> 16kHz length == 8000");

    // Verify 1 kHz frequency preserved via positive-going zero crossings.
    int crossings = 0;
    for (std::size_t i = 1; i < s16.size(); ++i) {
        if (s16[i - 1] <= 0.0f && s16[i] > 0.0f) ++crossings;
    }
    check(crossings >= 498 && crossings <= 502,
          "1kHz sine over 0.5s should have ~500 crossings (got " + std::to_string(crossings) + ")");
    const float pass_rms = rms_value(s16, 128);
    const float expected_rms = 0.7f / static_cast<float>(std::sqrt(2.0));
    check(std::fabs(pass_rms - expected_rms) < 0.02f,
          "1kHz passband RMS preserved (got " + std::to_string(pass_rms) + ")");

    // Anti-aliasing: 12 kHz tone at 48 kHz would alias to 4 kHz without low-pass filtering.
    const auto alias48 = make_sine(48000, 12000.0f, 1.0f, 0.25f);
    const auto alias48_16 = resample_sinc(alias48, 48000, 16000);
    const float atten48_db = 20.0f * std::log10(std::max(rms_value(alias48_16, 128), 1e-7f) / 0.70710678f);
    check(atten48_db < -40.0f,
          "48kHz 12kHz alias tone attenuated >40 dB (got " + std::to_string(atten48_db) + " dB)");

    // Anti-aliasing: 12 kHz tone at 44.1 kHz downsampled to 16 kHz.
    const auto alias44 = make_sine(44100, 12000.0f, 1.0f, 0.25f);
    const auto alias44_16 = resample_sinc(alias44, 44100, 16000);
    const float atten44_db = 20.0f * std::log10(std::max(rms_value(alias44_16, 128), 1e-7f) / 0.70710678f);
    check(atten44_db < -40.0f,
          "44.1kHz 12kHz alias tone attenuated >40 dB (got " + std::to_string(atten44_db) + " dB)");

    const auto same = resample_sinc(s16, 16000, 16000);
    check(same.size() == s16.size() && same[123] == s16[123], "identity resample preserves samples");

    AudioBuffer in{8000, make_sine(8000, 440.0f, 0.5f, 0.25f)};
    const AudioBuffer out = resample_to_16k(in);
    check(out.sample_rate == 16000 && out.samples.size() == 4000, "8kHz -> 16kHz resample_to_16k");
}

void test_fbank_energy_and_mel_peak() {
    using namespace strix::tinyasr;
    FrontendConfig snip_cfg{};
    snip_cfg.snip_edges = true;
    FbankExtractor extractor(snip_cfg);
    const auto silence = std::vector<float>(16000, 0.0f);
    const auto sine1k = make_sine(16000, 1000.0f, 0.5f, 1.0f);

    const auto f_sil = extractor.compute_features(silence);
    const auto f_sin = extractor.compute_features(sine1k);
    const std::size_t n_frames = extractor.num_frames(sine1k.size());
    check(n_frames == 98, "1s @ 16kHz, snip_edges=true == 98 frames (got " + std::to_string(n_frames) + ")");
    check(f_sil.size() == n_frames * 80, "silence feature shape");
    check(f_sin.size() == n_frames * 80, "sine feature shape");

    // snip_edges=false (default for TinyASR) produces 100 frames for 1s @ 16 kHz.
    FbankExtractor reflect_ext;
    const std::size_t n_frames_reflect = reflect_ext.num_frames(sine1k.size());
    check(n_frames_reflect == 100,
          "1s @ 16kHz, snip_edges=false == 100 frames (got " + std::to_string(n_frames_reflect) + ")");
    const auto f_reflect = reflect_ext.compute_features(sine1k);
    check(f_reflect.size() == n_frames_reflect * 80, "snip_edges=false feature shape");
    bool reflect_finite = true;
    for (float v : f_reflect) {
        if (!std::isfinite(v)) reflect_finite = false;
    }
    check(reflect_finite, "snip_edges=false edge frames are all finite");

    // Very short signal (< frame_length=400) still yields 1 reflected frame.
    const auto short_sig = make_sine(16000, 500.0f, 0.5f, 0.01f);  // 160 samples
    const auto f_short = reflect_ext.compute_features(short_sig);
    check(f_short.size() == 80, "160-sample signal with snip_edges=false yields 1 frame");

    bool finite_ok = true;
    double mean_sil = 0.0;
    double mean_sin = 0.0;
    float max_sil = f_sil[0];
    float max_sin = f_sin[0];
    for (std::size_t i = 0; i < f_sin.size(); ++i) {
        if (!std::isfinite(f_sil[i]) || !std::isfinite(f_sin[i])) finite_ok = false;
        mean_sil += f_sil[i];
        mean_sin += f_sin[i];
        max_sil = std::max(max_sil, f_sil[i]);
        max_sin = std::max(max_sin, f_sin[i]);
    }
    check(finite_ok, "fbank values are all finite");
    mean_sil /= static_cast<double>(f_sil.size());
    mean_sin /= static_cast<double>(f_sin.size());
    check(mean_sin > mean_sil,
          "sine wave mean log-mel energy higher than silence (sin=" + std::to_string(mean_sin) +
          ", sil=" + std::to_string(mean_sil) + ")");
    check(max_sin > max_sil + 15.0f,
          "sine wave peak log-mel energy much higher than silence (sin=" + std::to_string(max_sin) +
          ", sil=" + std::to_string(max_sil) + ")");

    // Pick middle frame and check peak mel bin is near 1000 Hz.
    const std::size_t mid = n_frames / 2;
    int peak_bin = 0;
    float peak_val = f_sin[mid * 80];
    for (int b = 1; b < 80; ++b) {
        if (f_sin[mid * 80 + b] > peak_val) {
            peak_val = f_sin[mid * 80 + b];
            peak_bin = b;
        }
    }
    const float peak_hz = extractor.mel_bin_center_hz(peak_bin);
    check(peak_hz >= 850.0f && peak_hz <= 1150.0f,
          "1kHz sine should peak near 1kHz mel bin (got bin=" + std::to_string(peak_bin) +
          ", hz=" + std::to_string(peak_hz) + ")");
}

void test_streaming_batch_parity() {
    using namespace strix::tinyasr;
    const auto audio = make_sine(16000, 620.0f, 0.4f, 0.75f);
    const std::size_t chunk_sizes[] = {73, 160, 411, 99, 512, 233};

    // Parity with snip_edges = true.
    {
        FrontendConfig cfg{};
        cfg.snip_edges = true;
        FbankExtractor batch(cfg);
        const auto batch_feats = batch.compute_features(audio);

        StreamingFbank stream(cfg);
        std::vector<float> stream_feats;
        std::size_t pos = 0;
        std::size_t ci = 0;
        while (pos < audio.size()) {
            const std::size_t take = std::min(chunk_sizes[ci % 6], audio.size() - pos);
            stream.accept_waveform(audio.data() + pos, take);
            stream.drain_frames(stream_feats, 0);
            pos += take;
            ++ci;
        }
        stream.flush_frames(stream_feats);

        check(stream_feats.size() == batch_feats.size(), "streaming vs batch (snip_edges=true) count matches");
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < batch_feats.size() && i < stream_feats.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(stream_feats[i] - batch_feats[i]));
        }
        check(max_diff == 0.0f,
              "streaming vs batch (snip_edges=true) exact parity (max_diff=" + std::to_string(max_diff) + ")");
    }

    // Parity with snip_edges = false (default, edge reflection on both ends).
    {
        FrontendConfig cfg{};
        cfg.snip_edges = false;
        FbankExtractor batch(cfg);
        const auto batch_feats = batch.compute_features(audio);

        StreamingFbank stream(cfg);
        std::vector<float> stream_feats;
        std::size_t pos = 0;
        std::size_t ci = 0;
        while (pos < audio.size()) {
            const std::size_t take = std::min(chunk_sizes[ci % 6], audio.size() - pos);
            stream.accept_waveform(audio.data() + pos, take);
            stream.drain_frames(stream_feats, 0);
            pos += take;
            ++ci;
        }
        stream.flush_frames(stream_feats);

        check(stream_feats.size() == batch_feats.size(), "streaming vs batch (snip_edges=false) count matches");
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < batch_feats.size() && i < stream_feats.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(stream_feats[i] - batch_feats[i]));
        }
        check(max_diff == 0.0f,
              "streaming vs batch (snip_edges=false) exact parity (max_diff=" + std::to_string(max_diff) + ")");
    }
}

void test_vad_segmentation() {
    using namespace strix::tinyasr;
    constexpr int sr = 16000;
    std::vector<float> signal;
    // 0.4s silence + 0.5s speech + 0.5s silence + 0.4s speech + 0.4s silence
    signal.insert(signal.end(), 6400, 0.0f);
    auto sp1 = make_sine(sr, 500.0f, 0.35f, 0.5f);
    signal.insert(signal.end(), sp1.begin(), sp1.end());
    signal.insert(signal.end(), 8000, 0.0f);
    auto sp2 = make_sine(sr, 800.0f, 0.35f, 0.4f);
    signal.insert(signal.end(), sp2.begin(), sp2.end());
    signal.insert(signal.end(), 6400, 0.0f);

    const auto segs = detect_speech_segments(signal.data(), signal.size(), sr);
    check(segs.size() == 2, "VAD should detect 2 speech segments (got " + std::to_string(segs.size()) + ")");
    if (segs.size() == 2) {
        check(segs[0].start_sample < 7000 && segs[0].end_sample > 14000, "VAD segment 0 bounds");
        check(segs[1].start_sample < 23000 && segs[1].end_sample > 28000, "VAD segment 1 bounds");
        check(segs[0].mean_db > -25.0f && segs[1].mean_db > -25.0f, "VAD speech mean_db > -25 dB");
    }

    const std::vector<float> silence(16000, 0.0f);
    const auto empty_segs = detect_speech_segments(silence.data(), silence.size(), sr);
    check(empty_segs.empty(), "VAD on pure silence should detect 0 segments");
}

}  // namespace

int main() {
    test_config();
    test_wav_roundtrip_and_stereo();
    test_resample();
    test_fbank_energy_and_mel_peak();
    test_streaming_batch_parity();
    test_vad_segmentation();

    if (g_failures == 0) {
        std::cout << "PASS: all tinyasr_frontend_tests passed\n";
        return 0;
    }
    std::cerr << "FAILED: " << g_failures << " check(s) failed\n";
    return 1;
}
