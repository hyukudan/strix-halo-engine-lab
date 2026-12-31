// strix-tinyasr-run: CLI front end for Telegram TinyASR (Zipformer2 Transducer).
//
// Owned by track feat/tinyasr-cli. Decoupled from model core so it builds and
// passes --self-test standalone before core/HIP/CUDA tracks are merged, and
// binds automatically once STRIX_TINYASR_HAS_CORE is defined by cmake/tinyasr.cmake.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
// Wired automatically during integration when src/tinyasr/ headers land.
#include "strix/tinyasr/engine.hpp"
#endif

namespace strix::tinyasr::cli {

enum class Mode { Stream, Batch, TwoPass };
enum class Backend { Auto, Cpu, Hip, NvidiaCuda };
enum class OutputFormat { Text, Json, Srt, Vtt };

struct Options {
    std::string model_path;
    std::string tokens_path;
    std::string audio_path;
    std::string language;
    Mode mode = Mode::TwoPass;
    Backend backend = Backend::Auto;
    OutputFormat format = OutputFormat::Text;
    int beam = 4;
    int sample_rate = 16000;
    int chunk_ms = 320;
    bool timestamps = false;
    bool vad = true;
    bool self_test = false;
    bool help = false;
};

struct Segment {
    int id = 0;
    double start_sec = 0.0;
    double end_sec = 0.0;
    std::string text;
};

struct Result {
    bool ok = false;
    std::string text;
    std::string language;
    std::string backend_used;
    std::string mode_used;
    std::vector<Segment> segments;
    std::string error;
};

struct WavData {
    int sample_rate = 0;
    int channels = 0;
    std::vector<float> mono_samples;  // normalized to [-1, 1]
};

constexpr double kPi = 3.14159265358979323846;

inline std::string_view mode_name(Mode m) {
    switch (m) {
        case Mode::Stream: return "stream";
        case Mode::Batch: return "batch";
        case Mode::TwoPass: return "two-pass";
    }
    return "two-pass";
}

inline std::string_view backend_name(Backend b) {
    switch (b) {
        case Backend::Auto: return "auto";
        case Backend::Cpu: return "cpu";
        case Backend::Hip: return "hip";
        case Backend::NvidiaCuda: return "cuda";
    }
    return "auto";
}

inline std::string_view format_name(OutputFormat f) {
    switch (f) {
        case OutputFormat::Text: return "text";
        case OutputFormat::Json: return "json";
        case OutputFormat::Srt: return "srt";
        case OutputFormat::Vtt: return "vtt";
    }
    return "text";
}

inline std::string_view resolved_backend_name(Backend b) {
    if (b != Backend::Auto) return backend_name(b);
#if defined(STRIX_TINYASR_HAS_HIP) && STRIX_TINYASR_HAS_HIP
    return "hip";
#elif defined(STRIX_TINYASR_HAS_CUDA) && STRIX_TINYASR_HAS_CUDA
    return "cuda";
#else
    return "cpu";
#endif
}

inline bool parse_mode(std::string_view s, Mode& out) {
    if (s == "stream") { out = Mode::Stream; return true; }
    if (s == "batch") { out = Mode::Batch; return true; }
    if (s == "two-pass" || s == "twopass") { out = Mode::TwoPass; return true; }
    return false;
}

inline bool parse_backend(std::string_view s, Backend& out) {
    if (s == "auto") { out = Backend::Auto; return true; }
    if (s == "cpu") { out = Backend::Cpu; return true; }
    if (s == "hip" || s == "rocm") { out = Backend::Hip; return true; }
    if (s == "cuda") { out = Backend::NvidiaCuda; return true; }
    return false;
}

inline bool parse_format(std::string_view s, OutputFormat& out) {
    if (s == "text" || s == "txt") { out = OutputFormat::Text; return true; }
    if (s == "json") { out = OutputFormat::Json; return true; }
    if (s == "srt") { out = OutputFormat::Srt; return true; }
    if (s == "vtt") { out = OutputFormat::Vtt; return true; }
    return false;
}

inline std::uint16_t read_le16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}

inline std::uint32_t read_le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

inline void write_le16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFF));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
}

inline void write_le32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFF));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
}

// Parse a RIFF/WAVE buffer (PCM16, PCM24, PCM32, or IEEE float32) and downmix to mono.
inline bool parse_wav_bytes(const std::uint8_t* data, std::size_t size, WavData& out, std::string& error) {
    if (!data || size < 44) {
        error = "WAV buffer too small";
        return false;
    }
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        error = "invalid WAV header (expected RIFF/WAVE)";
        return false;
    }

    std::uint16_t audio_format = 0;
    std::uint16_t channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint16_t bits_per_sample = 0;
    const std::uint8_t* pcm_ptr = nullptr;
    std::size_t pcm_size = 0;

    std::size_t pos = 12;
    while (pos + 8 <= size) {
        const std::uint8_t* chunk_id = data + pos;
        const std::uint32_t chunk_size = read_le32(data + pos + 4);
        pos += 8;
        if (pos + chunk_size > size) {
            // Allow truncated trailing data chunk if already identified.
            if (std::memcmp(chunk_id, "data", 4) == 0 && size > pos) {
                pcm_ptr = data + pos;
                pcm_size = size - pos;
                break;
            }
            error = "truncated WAV chunk";
            return false;
        }
        if (std::memcmp(chunk_id, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = read_le16(data + pos);
            channels = read_le16(data + pos + 2);
            sample_rate = read_le32(data + pos + 4);
            bits_per_sample = read_le16(data + pos + 14);
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            pcm_ptr = data + pos;
            pcm_size = chunk_size;
        }
        pos += chunk_size + (chunk_size & 1U);
    }

    if (channels == 0 || sample_rate == 0 || !pcm_ptr) {
        error = "WAV missing required fmt/data chunks";
        return false;
    }

    const std::size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) {
        error = "WAV invalid bits_per_sample";
        return false;
    }
    const std::size_t frame_bytes = bytes_per_sample * channels;
    const std::size_t frames = pcm_size / frame_bytes;
    out.sample_rate = static_cast<int>(sample_rate);
    out.channels = static_cast<int>(channels);
    out.mono_samples.assign(frames, 0.0f);

    for (std::size_t i = 0; i < frames; ++i) {
        double sum = 0.0;
        const std::uint8_t* frame = pcm_ptr + i * frame_bytes;
        for (std::uint16_t ch = 0; ch < channels; ++ch) {
            const std::uint8_t* s = frame + ch * bytes_per_sample;
            double v = 0.0;
            if (audio_format == 1 && bits_per_sample == 16) {
                const auto sv = static_cast<std::int16_t>(read_le16(s));
                v = static_cast<double>(sv) / 32768.0;
            } else if (audio_format == 1 && bits_per_sample == 24) {
                std::int32_t sv = static_cast<std::int32_t>(s[0] | (s[1] << 8) | (s[2] << 16));
                if (sv & 0x800000) sv |= ~0xFFFFFF;
                v = static_cast<double>(sv) / 8388608.0;
            } else if (audio_format == 1 && bits_per_sample == 32) {
                const auto sv = static_cast<std::int32_t>(read_le32(s));
                v = static_cast<double>(sv) / 2147483648.0;
            } else if (audio_format == 3 && bits_per_sample == 32) {
                float fv = 0.0f;
                std::memcpy(&fv, s, sizeof(float));
                v = static_cast<double>(fv);
            } else {
                error = "unsupported WAV format (supported: PCM 16/24/32, IEEE float32)";
                return false;
            }
            sum += v;
        }
        out.mono_samples[i] = static_cast<float>(sum / static_cast<double>(channels));
    }
    return true;
}

inline bool read_wav_file(const std::string& path, WavData& out, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "failed to open audio file: " + path;
        return false;
    }
    const auto end = in.tellg();
    if (end <= 0) {
        error = "audio file is empty: " + path;
        return false;
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        error = "failed to read audio file: " + path;
        return false;
    }
    return parse_wav_bytes(bytes.data(), bytes.size(), out, error);
}

inline std::vector<std::uint8_t> encode_wav_pcm16(const std::vector<float>& mono, int sample_rate) {
    std::vector<std::uint8_t> out;
    const std::uint32_t data_bytes = static_cast<std::uint32_t>(mono.size() * 2);
    out.reserve(44 + data_bytes);
    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    write_le32(out, 36 + data_bytes);
    out.insert(out.end(), {'W', 'A', 'V', 'E'});
    out.insert(out.end(), {'f', 'm', 't', ' '});
    write_le32(out, 16);
    write_le16(out, 1);  // PCM
    write_le16(out, 1);  // mono
    write_le32(out, static_cast<std::uint32_t>(sample_rate));
    write_le32(out, static_cast<std::uint32_t>(sample_rate * 2));
    write_le16(out, 2);   // block align
    write_le16(out, 16);  // bits per sample
    out.insert(out.end(), {'d', 'a', 't', 'a'});
    write_le32(out, data_bytes);
    for (float s : mono) {
        const float clamped = std::clamp(s, -1.0f, 1.0f);
        const auto pcm = static_cast<std::int16_t>(std::lrintf(clamped * 32767.0f));
        write_le16(out, static_cast<std::uint16_t>(pcm));
    }
    return out;
}

inline std::vector<float> resample_linear(const std::vector<float>& in, int src_rate, int dst_rate) {
    if (in.empty() || src_rate <= 0 || dst_rate <= 0 || src_rate == dst_rate) return in;
    const double ratio = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
    const std::size_t out_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(static_cast<double>(in.size()) / ratio)));
    std::vector<float> out(out_len, 0.0f);
    for (std::size_t i = 0; i < out_len; ++i) {
        const double pos = static_cast<double>(i) * ratio;
        const std::size_t idx = static_cast<std::size_t>(pos);
        const double frac = pos - static_cast<double>(idx);
        const float a = in[std::min(idx, in.size() - 1)];
        const float b = in[std::min(idx + 1, in.size() - 1)];
        out[i] = static_cast<float>(a * (1.0 - frac) + b * frac);
    }
    return out;
}

struct TimeRange {
    double start_sec = 0.0;
    double end_sec = 0.0;
};

// Simple RMS-energy VAD with hangover frames.
inline std::vector<TimeRange> detect_speech_ranges(const std::vector<float>& samples,
                                                   int sample_rate,
                                                   float rms_threshold = 0.015f,
                                                   int frame_ms = 20,
                                                   int hangover_frames = 10) {
    std::vector<TimeRange> ranges;
    if (samples.empty() || sample_rate <= 0) return ranges;
    const std::size_t frame_len = std::max<std::size_t>(1, static_cast<std::size_t>(sample_rate) * frame_ms / 1000);
    const std::size_t num_frames = (samples.size() + frame_len - 1) / frame_len;
    bool in_speech = false;
    std::size_t speech_start = 0;
    int silence_run = 0;

    for (std::size_t f = 0; f < num_frames; ++f) {
        const std::size_t begin = f * frame_len;
        const std::size_t end = std::min(samples.size(), begin + frame_len);
        double energy = 0.0;
        for (std::size_t i = begin; i < end; ++i) energy += static_cast<double>(samples[i]) * samples[i];
        const float rms = static_cast<float>(std::sqrt(energy / static_cast<double>(end - begin)));
        if (rms >= rms_threshold) {
            if (!in_speech) {
                in_speech = true;
                speech_start = begin;
            }
            silence_run = 0;
        } else if (in_speech) {
            ++silence_run;
            if (silence_run >= hangover_frames) {
                const double s = static_cast<double>(speech_start) / sample_rate;
                const double e = static_cast<double>(end) / sample_rate;
                if (e > s) ranges.push_back({s, e});
                in_speech = false;
                silence_run = 0;
            }
        }
    }
    if (in_speech) {
        const double s = static_cast<double>(speech_start) / sample_rate;
        const double e = static_cast<double>(samples.size()) / sample_rate;
        if (e > s) ranges.push_back({s, e});
    }
    return ranges;
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                    out += oss.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string format_timestamp(double sec, bool comma_sep) {
    if (sec < 0.0) sec = 0.0;
    const auto total_ms = static_cast<std::int64_t>(std::llround(sec * 1000.0));
    const auto ms = total_ms % 1000;
    const auto total_s = total_ms / 1000;
    const auto s = total_s % 60;
    const auto total_m = total_s / 60;
    const auto m = total_m % 60;
    const auto h = total_m / 60;
    std::ostringstream oss;
    oss << std::setfill('0')
        << std::setw(2) << h << ':'
        << std::setw(2) << m << ':'
        << std::setw(2) << s
        << (comma_sep ? ',' : '.')
        << std::setw(3) << ms;
    return oss.str();
}

inline std::string format_result(const Result& res, OutputFormat fmt, bool timestamps) {
    std::ostringstream oss;
    switch (fmt) {
        case OutputFormat::Text:
            if (timestamps && !res.segments.empty()) {
                for (const auto& seg : res.segments) {
                    oss << '[' << format_timestamp(seg.start_sec, false)
                        << " --> " << format_timestamp(seg.end_sec, false)
                        << "] " << seg.text << '\n';
                }
            } else {
                oss << res.text << '\n';
            }
            break;
        case OutputFormat::Json:
            oss << "{"
                << "\"text\":\"" << json_escape(res.text) << "\","
                << "\"language\":\"" << json_escape(res.language) << "\","
                << "\"mode\":\"" << json_escape(res.mode_used) << "\","
                << "\"backend\":\"" << json_escape(res.backend_used) << "\","
                << "\"segments\":[";
            for (std::size_t i = 0; i < res.segments.size(); ++i) {
                if (i) oss << ',';
                const auto& seg = res.segments[i];
                oss << std::fixed << std::setprecision(3)
                    << "{\"id\":" << seg.id
                    << ",\"start\":" << seg.start_sec
                    << ",\"end\":" << seg.end_sec
                    << ",\"text\":\"" << json_escape(seg.text) << "\"}";
            }
            oss << "]}\n";
            break;
        case OutputFormat::Srt:
            for (std::size_t i = 0; i < res.segments.size(); ++i) {
                const auto& seg = res.segments[i];
                oss << (i + 1) << '\n'
                    << format_timestamp(seg.start_sec, true)
                    << " --> " << format_timestamp(seg.end_sec, true) << '\n'
                    << seg.text << "\n\n";
            }
            break;
        case OutputFormat::Vtt:
            oss << "WEBVTT\n\n";
            for (const auto& seg : res.segments) {
                oss << format_timestamp(seg.start_sec, false)
                    << " --> " << format_timestamp(seg.end_sec, false) << '\n'
                    << seg.text << "\n\n";
            }
            break;
    }
    return oss.str();
}

inline Result run_transcription(const Options& opt, const WavData& wav) {
    Result res;
    res.mode_used = std::string(mode_name(opt.mode));
    res.backend_used = std::string(resolved_backend_name(opt.backend));
    res.language = opt.language.empty() ? "auto" : opt.language;

#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
    strix::tinyasr::TranscribeRequest req;
    req.model_path = opt.model_path;
    req.tokens_path = opt.tokens_path;
    // Pass original PCM/sample_rate so core runs Kaiser-sinc resample_to_16k & shared VAD.
    req.samples = wav.mono_samples.data();
    req.num_samples = wav.mono_samples.size();
    req.sample_rate = wav.sample_rate;
    req.beam_size = opt.beam;
    req.mode = res.mode_used;
    req.backend = res.backend_used;
    req.language = opt.language;
    req.use_vad = opt.vad;
    auto core_res = strix::tinyasr::transcribe(req);
    res.ok = core_res.ok;
    res.text = std::move(core_res.text);
    res.language = core_res.language.empty() ? res.language : core_res.language;
    res.error = std::move(core_res.error);
    for (std::size_t i = 0; i < core_res.segments.size(); ++i) {
        const auto& s = core_res.segments[i];
        res.segments.push_back({static_cast<int>(i), s.start_sec, s.end_sec, s.text});
    }
    return res;
#else
    const auto pcm16k = resample_linear(wav.mono_samples, wav.sample_rate, 16000);
    const auto ranges = opt.vad ? detect_speech_ranges(pcm16k, 16000)
                                : std::vector<TimeRange>{{0.0, static_cast<double>(pcm16k.size()) / 16000.0}};
    (void)ranges;
    res.ok = false;
    res.error = "strix-tinyasr-run built without TinyASR core runtime (STRIX_TINYASR_HAS_CORE=0). "
                "Merge core/backend tracks or run with --self-test.";
    return res;
#endif
}

inline int run_self_test(const Options& opt) {
    // 1. Synthesize 1.0s @ 16 kHz signal with two speech-like tone bursts.
    constexpr int kRate = 16000;
    std::vector<float> synth(kRate, 0.0f);
    for (int i = 1600; i < 4800; ++i) {
        synth[i] = 0.25f * static_cast<float>(std::sin(2.0 * kPi * 440.0 * i / kRate));
    }
    for (int i = 8800; i < 12800; ++i) {
        synth[i] = 0.25f * static_cast<float>(std::sin(2.0 * kPi * 660.0 * i / kRate));
    }

    // 2. Round-trip WAV encode/decode.
    const auto wav_bytes = encode_wav_pcm16(synth, kRate);
    WavData decoded;
    std::string err;
    if (!parse_wav_bytes(wav_bytes.data(), wav_bytes.size(), decoded, err)) {
        std::cerr << "[self-test] FAIL wav round-trip: " << err << '\n';
        return 1;
    }
    if (decoded.sample_rate != kRate || decoded.mono_samples.size() != synth.size()) {
        std::cerr << "[self-test] FAIL wav dimensions mismatch\n";
        return 1;
    }

    // 3. Resampling sanity check.
    const auto up = resample_linear(decoded.mono_samples, kRate, 24000);
    if (up.size() != 24000) {
        std::cerr << "[self-test] FAIL resample length expected 24000 got " << up.size() << '\n';
        return 1;
    }

    // 4. VAD segmentation check (expects 2 tone bursts).
    const auto ranges = detect_speech_ranges(decoded.mono_samples, kRate);
    if (ranges.size() != 2) {
        std::cerr << "[self-test] FAIL VAD expected 2 segments got " << ranges.size() << '\n';
        return 1;
    }

    // 5. Output formatter check.
    Result res;
    res.ok = true;
    res.language = opt.language.empty() ? "en" : opt.language;
    res.mode_used = std::string(mode_name(opt.mode));
    res.backend_used = std::string(resolved_backend_name(opt.backend));
    res.text = "tinyasr self-test burst one burst two";
    res.segments = {
        {0, ranges[0].start_sec, ranges[0].end_sec, "tinyasr self-test burst one"},
        {1, ranges[1].start_sec, ranges[1].end_sec, "burst two"},
    };

    const std::string formatted = format_result(res, opt.format, opt.timestamps);
    if (formatted.empty()) {
        std::cerr << "[self-test] FAIL empty formatted output\n";
        return 1;
    }

    std::cout << "[self-test] PASS wav=ok resample=ok vad=" << ranges.size()
              << " mode=" << res.mode_used
              << " backend=" << res.backend_used
              << " beam=" << opt.beam
              << " format=" << format_name(opt.format)
              << " core="
#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
              << "linked"
#else
              << "stub"
#endif
              << '\n';
    if (opt.format != OutputFormat::Text || opt.timestamps) {
        std::cout << formatted;
    }
    return 0;
}

inline void print_usage(std::ostream& out) {
    out << "Usage: strix-tinyasr-run [options]\n"
        << "\n"
        << "Options:\n"
        << "  --model <path>           Model safetensors file or pack directory\n"
        << "  --tokens <tokens.txt>    SentencePiece/BPE tokens file\n"
        << "  --audio <file.wav>       Input WAV audio file (PCM 16/24/32 or float32)\n"
        << "  --mode <mode>            stream | batch | two-pass (default: two-pass)\n"
        << "  --backend <backend>      auto | cpu | hip | cuda (default: auto)\n"
        << "  --beam <N>               Beam width for transducer decode (default: 4)\n"
        << "  --format <fmt>           text | json | srt | vtt (default: text)\n"
        << "  --timestamps             Include segment timestamps in text output\n"
        << "  --language <code>        Optional language hint (e.g. en, ru, es)\n"
        << "  --vad                    Enable energy/model VAD segmentation (default)\n"
        << "  --no-vad                 Disable VAD segmentation\n"
        << "  --chunk-ms <ms>          Streaming chunk size in ms (default: 320)\n"
        << "  --self-test              Run built-in synthetic smoke check\n"
        << "  -h, --help               Show this help message\n";
}

inline bool parse_args(int argc, char** argv, Options& opt, std::string& error) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                error = std::string("missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            opt.help = true;
            return true;
        } else if (arg == "--model") {
            if (const char* v = next("--model")) opt.model_path = v; else return false;
        } else if (arg == "--tokens") {
            if (const char* v = next("--tokens")) opt.tokens_path = v; else return false;
        } else if (arg == "--audio") {
            if (const char* v = next("--audio")) opt.audio_path = v; else return false;
        } else if (arg == "--language") {
            if (const char* v = next("--language")) opt.language = v; else return false;
        } else if (arg == "--mode") {
            const char* v = next("--mode");
            if (!v || !parse_mode(v, opt.mode)) {
                error = "invalid --mode (expected stream|batch|two-pass)";
                return false;
            }
        } else if (arg == "--backend") {
            const char* v = next("--backend");
            if (!v || !parse_backend(v, opt.backend)) {
                error = "invalid --backend (expected auto|cpu|hip|cuda)";
                return false;
            }
        } else if (arg == "--format") {
            const char* v = next("--format");
            if (!v || !parse_format(v, opt.format)) {
                error = "invalid --format (expected text|json|srt|vtt)";
                return false;
            }
        } else if (arg == "--beam") {
            const char* v = next("--beam");
            if (!v) return false;
            opt.beam = std::atoi(v);
            if (opt.beam < 1 || opt.beam > 64) {
                error = "--beam must be in [1, 64]";
                return false;
            }
        } else if (arg == "--chunk-ms") {
            const char* v = next("--chunk-ms");
            if (!v) return false;
            opt.chunk_ms = std::atoi(v);
            if (opt.chunk_ms < 20 || opt.chunk_ms > 10000) {
                error = "--chunk-ms must be in [20, 10000]";
                return false;
            }
        } else if (arg == "--timestamps") {
            opt.timestamps = true;
        } else if (arg == "--vad") {
            opt.vad = true;
        } else if (arg == "--no-vad") {
            opt.vad = false;
        } else if (arg == "--self-test") {
            opt.self_test = true;
        } else {
            error = "unknown option: " + std::string(arg);
            return false;
        }
    }
    return true;
}

}  // namespace strix::tinyasr::cli

int main(int argc, char** argv) {
    using namespace strix::tinyasr::cli;
    Options opt;
    std::string error;
    if (!parse_args(argc, argv, opt, error)) {
        std::cerr << "error: " << error << "\n\n";
        print_usage(std::cerr);
        return 2;
    }
    if (opt.help) {
        print_usage(std::cout);
        return 0;
    }
    if (opt.self_test || (opt.model_path.empty() && opt.audio_path.empty())) {
        if (!opt.self_test) {
            std::cerr << "note: no --model or --audio specified; running --self-test\n";
        }
        return run_self_test(opt);
    }
    if (opt.audio_path.empty()) {
        std::cerr << "error: --audio <file.wav> is required when transcribing\n";
        return 2;
    }

    WavData wav;
    if (!read_wav_file(opt.audio_path, wav, error)) {
        std::cerr << "error: " << error << '\n';
        return 1;
    }
    const Result res = run_transcription(opt, wav);
    if (!res.ok) {
        std::cerr << "error: " << res.error << '\n';
        return 1;
    }
    std::cout << format_result(res, opt.format, opt.timestamps);
    return 0;
}
