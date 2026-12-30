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

void test_config() {
    using namespace strix::tinyasr;
    const TinyAsrConfig cfg = TinyAsrConfig::default_config();
    check(cfg.validate(), "default TinyAsrConfig should be valid");
    check(cfg.frontend.sample_rate == 16000, "sample_rate == 16000");
    check(cfg.frontend.n_mels == 80, "n_mels == 80");
    check(cfg.frontend.frame_length_samples() == 400, "25ms @ 16kHz == 400 samples");
    check(cfg.frontend.frame_shift_samples() == 160, "10ms @ 16kHz == 160 samples");
    check(cfg.frontend.fft_size() == 512, "fft_size == 512");
    check(cfg.encoder.num_stacks == 6, "Zipformer2 num_stacks == 6");
    check(cfg.vocab.num_languages == 75, "75 languages");
    check(std::string(quant_mode_name(QuantMode::Fp32)) == "fp32", "quant_mode_name(Fp32)");
    check(std::string(quant_mode_name(QuantMode::Int4)) == "int4", "quant_mode_name(Int4)");

    TinyAsrConfig bad = cfg;
    bad.frontend.n_mels = 0;
    check(!bad.validate(), "invalid n_mels should fail validation");
    bad = cfg;
    bad.vocab.blank_id = bad.vocab.vocab_size;
    check(!bad.validate(), "out-of-range blank_id should fail validation");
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
}

void test_resample() {
    using namespace strix::tinyasr;
    const auto s48 = make_sine(48000, 1000.0f, 0.7f, 0.5f);
    const auto s16 = resample_linear(s48, 48000, 16000);
    check(s16.size() == 8000, "48kHz -> 16kHz length == 8000");

    // Verify 1 kHz frequency preserved via positive-going zero crossings.
    int crossings = 0;
    for (std::size_t i = 1; i < s16.size(); ++i) {
        if (s16[i - 1] <= 0.0f && s16[i] > 0.0f) ++crossings;
    }
    check(crossings >= 498 && crossings <= 502,
          "1kHz sine over 0.5s should have ~500 crossings (got " + std::to_string(crossings) + ")");

    const auto same = resample_linear(s16, 16000, 16000);
    check(same.size() == s16.size() && same[123] == s16[123], "identity resample preserves samples");

    AudioBuffer in{8000, make_sine(8000, 440.0f, 0.5f, 0.25f)};
    const AudioBuffer out = resample_to_16k(in);
    check(out.sample_rate == 16000 && out.samples.size() == 4000, "8kHz -> 16kHz resample_to_16k");
}

void test_fbank_energy_and_mel_peak() {
    using namespace strix::tinyasr;
    FbankExtractor extractor;
    const auto silence = std::vector<float>(16000, 0.0f);
    const auto sine1k = make_sine(16000, 1000.0f, 0.5f, 1.0f);

    const auto f_sil = extractor.compute_features(silence);
    const auto f_sin = extractor.compute_features(sine1k);
    const std::size_t n_frames = extractor.num_frames(sine1k.size());
    check(n_frames == 98, "1s @ 16kHz, 25ms win, 10ms hop == 98 frames (got " + std::to_string(n_frames) + ")");
    check(f_sil.size() == n_frames * 80, "silence feature shape");
    check(f_sin.size() == n_frames * 80, "sine feature shape");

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
    FbankExtractor batch;
    const auto batch_feats = batch.compute_features(audio);

    StreamingFbank stream;
    std::vector<float> stream_feats;
    const std::size_t chunk_sizes[] = {73, 160, 411, 99, 512, 233};
    std::size_t pos = 0;
    std::size_t ci = 0;
    while (pos < audio.size()) {
        const std::size_t take = std::min(chunk_sizes[ci % 6], audio.size() - pos);
        stream.accept_waveform(audio.data() + pos, take);
        stream.drain_frames(stream_feats, 0);
        pos += take;
        ++ci;
    }

    check(stream_feats.size() == batch_feats.size(), "streaming vs batch feature count matches");
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < batch_feats.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(stream_feats[i] - batch_feats[i]));
    }
    check(max_diff == 0.0f, "streaming vs batch fbank exact parity (max_diff=" + std::to_string(max_diff) + ")");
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
