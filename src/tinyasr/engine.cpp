#include "strix/tinyasr/engine.hpp"

#include "strix/tinyasr/frontend.hpp"
#include "strix/tinyasr/loader.hpp"
#include "strix/tinyasr/transducer.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::tinyasr {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kTargetSampleRate = 16000;
constexpr std::size_t kMaxSegmentSeconds = 30;
constexpr std::size_t kMaxSegmentSamples = kTargetSampleRate * kMaxSegmentSeconds;

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string trim_ascii(std::string_view s) {
    std::size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first]))) {
        ++first;
    }
    std::size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1]))) {
        --last;
    }
    return std::string(s.substr(first, last - first));
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

std::string format_supported_langs(const std::vector<std::string>& codes) {
    if (codes.empty()) {
        return "(none configured)";
    }
    std::string out;
    for (std::size_t i = 0; i < codes.size(); ++i) {
        if (i) out += ", ";
        out += codes[i];
    }
    return out;
}

struct ResolvedPaths {
    std::string config_path;
    std::string tokens_path;
    std::string model_path;
};

bool try_prefix_paths(const std::string& prefix,
                      const std::string& tokens_override,
                      ResolvedPaths& out) {
    const fs::path cfg_p = prefix + "config.json";
    const fs::path model_p = prefix + "model.safetensors";
    if (!fs::is_regular_file(cfg_p) || !fs::is_regular_file(model_p)) {
        return false;
    }

    fs::path tok_p;
    if (!tokens_override.empty()) {
        tok_p = tokens_override;
    } else if (fs::is_regular_file(prefix + "tokens.json")) {
        tok_p = prefix + "tokens.json";
    } else if (fs::is_regular_file(prefix + "tokens.txt")) {
        tok_p = prefix + "tokens.txt";
    } else {
        return false;
    }
    if (!fs::is_regular_file(tok_p)) {
        return false;
    }

    out.config_path = cfg_p.string();
    out.model_path = model_p.string();
    out.tokens_path = tok_p.string();
    return true;
}

bool resolve_model_paths(const EngineConfig& config,
                         ResolvedPaths& out,
                         std::string& error) {
    if (config.model_path.empty()) {
        error = "EngineConfig.model_path is empty";
        return false;
    }

    const fs::path mp(config.model_path);
    std::error_code ec;

    // 1. Directory containing exact names or checkpoints_float32_<pack>_* prefix.
    if (fs::is_directory(mp, ec) && !ec) {
        const std::string dir_prefix = (mp / "").string();
        if (try_prefix_paths(dir_prefix, config.tokens_path, out)) {
            return true;
        }

        // Scan for checkpoints_float32_<pack>_model.safetensors
        std::vector<std::string> candidates;
        for (const auto& entry : fs::directory_iterator(mp, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            constexpr std::string_view kPrefix = "checkpoints_float32_";
            constexpr std::string_view kSuffix = "model.safetensors";
            if (fname.rfind(kPrefix, 0) == 0 && ends_with(fname, kSuffix)) {
                candidates.push_back(entry.path().string());
            }
        }
        std::sort(candidates.begin(), candidates.end());
        for (const auto& cand : candidates) {
            constexpr std::string_view kSuffix = "model.safetensors";
            const std::string prefix = cand.substr(0, cand.size() - kSuffix.size());
            if (try_prefix_paths(prefix, config.tokens_path, out)) {
                return true;
            }
        }

        error = "could not find config.json / tokens.json / model.safetensors "
                "(or checkpoints_float32_<pack>_* equivalents) in directory: " +
                config.model_path;
        return false;
    }

    // 2. Direct path to model.safetensors (exact or prefixed).
    const std::string mp_str = mp.string();
    constexpr std::string_view kModelSuffix = "model.safetensors";
    if (ends_with(mp_str, kModelSuffix)) {
        const std::string prefix = mp_str.substr(0, mp_str.size() - kModelSuffix.size());
        if (try_prefix_paths(prefix, config.tokens_path, out)) {
            return true;
        }
    }

    // 3. Explicit prefix (e.g. D:/models/TinyASR/weights/checkpoints_float32_en-es-it-pt_).
    if (try_prefix_paths(mp_str, config.tokens_path, out)) {
        return true;
    }

    error = "failed to resolve TinyASR model files from path: " + config.model_path +
            " (expected directory or <prefix>model.safetensors with sibling config.json and tokens.json)";
    return false;
}

class UnsupportedStream final : public Stream {
public:
    void accept_waveform(const float*, std::size_t, int) override {}

    TranscribeResult decode_partial() override {
        TranscribeResult r;
        r.ok = false;
        r.error = "streaming cache not implemented yet (P2 #15)";
        return r;
    }

    TranscribeResult finish() override {
        TranscribeResult r;
        r.ok = false;
        r.error = "streaming cache not implemented yet (P2 #15)";
        return r;
    }
};

class TinyAsrEngineImpl final : public TinyAsrEngine {
public:
    explicit TinyAsrEngineImpl(std::shared_ptr<const TinyAsrWeights> weights)
        : weights_(std::move(weights)),
          fbank_(FrontendConfig{}) {}

    std::future<TranscribeResult> submit(TranscribeRequest request) override {
        std::promise<TranscribeResult> promise;
        promise.set_value(run_request(request));
        return promise.get_future();
    }

    std::unique_ptr<Stream> open_stream(StreamOptions) override {
        return std::make_unique<UnsupportedStream>();
    }

private:
    TranscribeResult run_request(const TranscribeRequest& req) const {
        TranscribeResult out;

        if (!req.samples || req.num_samples == 0) {
            out.error = "input audio is empty";
            return out;
        }
        if (req.sample_rate <= 0) {
            out.error = "invalid sample_rate: must be > 0";
            return out;
        }

        // Validate language strictly (never silently fall back to lang_idx = -1).
        const std::string norm_lang = to_lower_ascii(trim_ascii(req.language));
        if (norm_lang.empty()) {
            out.error = "language is required; supported languages: " +
                        format_supported_langs(weights_->config.lang_codes);
            return out;
        }
        const int32_t lang_idx = weights_->config.lang_index(norm_lang);
        if (lang_idx < 0) {
            out.error = "unknown language '" + norm_lang + "'; supported languages: " +
                        format_supported_langs(weights_->config.lang_codes);
            return out;
        }
        out.language = norm_lang;

        // Resample to 16 kHz with Kaiser-windowed sinc resampler.
        AudioBuffer audio;
        audio.sample_rate = req.sample_rate;
        audio.samples.assign(req.samples, req.samples + req.num_samples);
        if (audio.sample_rate != static_cast<int>(kTargetSampleRate)) {
            audio = resample_to_16k(audio);
        }

        // Segment with shared VAD (when enabled), then split any segment > 30 s.
        std::vector<std::pair<std::size_t, std::size_t>> chunks;
        if (req.use_vad) {
            const auto vad_segs = detect_speech_segments(audio, VadConfig{});
            for (const auto& s : vad_segs) {
                if (s.end_sample <= s.start_sample) continue;
                std::size_t pos = s.start_sample;
                while (pos < s.end_sample) {
                    const std::size_t end = std::min(s.end_sample, pos + kMaxSegmentSamples);
                    chunks.emplace_back(pos, end);
                    pos = end;
                }
            }
        } else {
            std::size_t pos = 0;
            while (pos < audio.samples.size()) {
                const std::size_t end = std::min(audio.samples.size(), pos + kMaxSegmentSamples);
                chunks.emplace_back(pos, end);
                pos = end;
            }
        }

        if (chunks.empty()) {
            out.ok = true;
            return out;
        }

        const int32_t n_mels = fbank_.n_mels();
        const int32_t joiner_dim = weights_->config.joiner_dim;
        std::vector<float> enc_out;
        std::vector<float> enc_proj;
        std::string joined_text;

        for (const auto& [seg_start, seg_end] : chunks) {
            const std::size_t seg_len = seg_end - seg_start;
            if (seg_len == 0) continue;

            const std::vector<float> mel =
                fbank_.compute_features(audio.samples.data() + seg_start, seg_len);
            const int64_t mel_frames =
                n_mels > 0 ? static_cast<int64_t>(mel.size() / static_cast<std::size_t>(n_mels)) : 0;
            if (mel_frames <= 0) continue;

            enc_out.clear();
            int64_t enc_frames = 0;
            encoder_forward(*weights_, mel.data(), mel_frames, nullptr, enc_out, enc_frames, lang_idx);
            if (enc_frames <= 0) continue;

            enc_proj.resize(static_cast<std::size_t>(enc_frames) * static_cast<std::size_t>(joiner_dim));
            linear_forward(enc_out.data(), enc_frames, weights_->joiner.encoder_proj, enc_proj.data());

            TranscriptSegment seg_tr;
            if (req.beam_size <= 1) {
                seg_tr = greedy_decode_projected(*weights_, enc_proj.data(), enc_frames, 3, 0.0f, lang_idx);
            } else {
                BeamSearchConfig bcfg;
                bcfg.beam_size = req.beam_size;
                bcfg.lang_idx = lang_idx;
                seg_tr = modified_beam_search_projected(*weights_, enc_proj.data(), enc_frames, bcfg);
            }

            const std::string seg_text = trim_ascii(seg_tr.text);
            if (seg_text.empty()) continue;

            const double offset_sec = static_cast<double>(seg_start) / static_cast<double>(kTargetSampleRate);
            const double seg_dur_sec = static_cast<double>(seg_len) / static_cast<double>(kTargetSampleRate);
            double start_sec = offset_sec + static_cast<double>(seg_tr.start_ms) / 1000.0;
            double end_sec = offset_sec +
                             (seg_tr.end_ms > 0 ? static_cast<double>(seg_tr.end_ms) / 1000.0 : seg_dur_sec);
            if (end_sec < start_sec) {
                end_sec = start_sec;
            }

            out.segments.push_back(TranscribeSegment{start_sec, end_sec, seg_text});
            if (!joined_text.empty()) {
                joined_text.push_back(' ');
            }
            joined_text += seg_text;
        }

        out.text = std::move(joined_text);
        out.ok = true;
        return out;
    }

    std::shared_ptr<const TinyAsrWeights> weights_;
    FbankExtractor fbank_;
};

std::mutex& engine_cache_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<std::string, std::shared_ptr<TinyAsrEngine>>& engine_cache() {
    static std::unordered_map<std::string, std::shared_ptr<TinyAsrEngine>> cache;
    return cache;
}

}  // namespace

std::unique_ptr<TinyAsrEngine> TinyAsrEngine::open(const EngineConfig& config, std::string& error) {
    ResolvedPaths paths;
    if (!resolve_model_paths(config, paths, error)) {
        return nullptr;
    }

    TinyAsrModelConfig model_cfg;
    if (!model_cfg.load_config_json(paths.config_path, error)) {
        return nullptr;
    }

    auto weights = std::make_shared<TinyAsrWeights>();
    {
        // Scope SafetensorsFile so raw file buffer (~264 MB) is dropped right after load.
        SafetensorsFile st;
        if (!st.open_file(paths.model_path, error)) {
            return nullptr;
        }
        if (!weights->load_from_safetensors(st, model_cfg, error)) {
            return nullptr;
        }
    }

    bool vocab_ok = false;
    if (ends_with(to_lower_ascii(paths.tokens_path), ".txt")) {
        vocab_ok = weights->vocab.load_tokens_txt(paths.tokens_path, error);
    } else {
        vocab_ok = weights->vocab.load_tokens_json(
            paths.tokens_path,
            error,
            model_cfg.shared_vocab_size,
            model_cfg.lang_vocab_size,
            model_cfg.lang_codes,
            model_cfg.eou_id);
    }
    if (!vocab_ok) {
        return nullptr;
    }

    return std::make_unique<TinyAsrEngineImpl>(std::move(weights));
}

TranscribeResult transcribe(const TranscribeRequest& request) {
    TranscribeResult res;
    if (request.model_path.empty()) {
        res.error = "model_path is required";
        return res;
    }

    const std::string key = request.model_path + '\0' + request.tokens_path;
    std::shared_ptr<TinyAsrEngine> engine;
    {
        std::lock_guard<std::mutex> lock(engine_cache_mutex());
        auto& cache = engine_cache();
        auto it = cache.find(key);
        if (it != cache.end()) {
            engine = it->second;
        } else {
            EngineConfig cfg;
            cfg.model_path = request.model_path;
            cfg.tokens_path = request.tokens_path;
            std::string err;
            auto opened = TinyAsrEngine::open(cfg, err);
            if (!opened) {
                res.error = std::move(err);
                return res;
            }
            engine = std::move(opened);
            cache.emplace(key, engine);
        }
    }

    return engine->submit(request).get();
}

}  // namespace strix::tinyasr
