// strix-tinyasr-serve: Lightweight OpenAI-compatible HTTP server for Telegram TinyASR.
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/audio/transcriptions   (multipart/form-data, application/json, or raw WAV/PCM)
//
// Reuses strix::serve::HttpServer and strix::serve::Json with no new external dependencies.

#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
#include "strix/tinyasr/engine.hpp"
#endif

namespace strix::tinyasr::serve_app {

using strix::serve::HttpRequest;
using strix::serve::HttpResponseWriter;
using strix::serve::HttpServer;
using strix::serve::HttpServerConfig;
using strix::serve::Json;

struct ServerOptions {
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string model_path;
    std::string tokens_path;
    std::string mode = "two-pass";
    std::string backend = "auto";
    std::string default_language;
    int beam = 4;
    int chunk_ms = 320;
    bool vad = true;
    bool cors = false;
    bool allow_local_paths = false;
    bool self_test = false;
    bool help = false;
};

struct Segment {
    int id = 0;
    double start_sec = 0.0;
    double end_sec = 0.0;
    std::string text;
};

struct TranscriptionResult {
    bool ok = false;
    std::string text;
    std::string language;
    std::vector<Segment> segments;
    std::string error;
};

inline std::string to_lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

inline std::string trim_ascii(std::string_view s) {
    std::size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    std::size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return std::string(s.substr(begin, end - begin));
}

inline bool parse_mode(std::string_view s, std::string& out) {
    if (s == "stream") { out = "stream"; return true; }
    if (s == "batch") { out = "batch"; return true; }
    if (s == "two-pass" || s == "twopass") { out = "two-pass"; return true; }
    return false;
}

inline bool parse_backend(std::string_view s, std::string& out) {
    if (s == "auto") { out = "auto"; return true; }
    if (s == "cpu") { out = "cpu"; return true; }
    if (s == "hip" || s == "rocm") { out = "hip"; return true; }
    if (s == "cuda") { out = "cuda"; return true; }
    return false;
}

inline std::string resolved_backend(std::string_view requested) {
    if (requested != "auto") return std::string(requested);
#if defined(STRIX_TINYASR_HAS_HIP) && STRIX_TINYASR_HAS_HIP
    return "hip";
#elif defined(STRIX_TINYASR_HAS_CUDA) && STRIX_TINYASR_HAS_CUDA
    return "cuda";
#else
    return "cpu";
#endif
}

inline std::unordered_map<std::string, std::string> parse_query(std::string_view query) {
    std::unordered_map<std::string, std::string> out;
    std::size_t pos = 0;
    while (pos < query.size()) {
        const std::size_t amp = query.find('&', pos);
        const std::string_view part = (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        const std::size_t eq = part.find('=');
        if (eq != std::string_view::npos) {
            out.emplace(to_lower(part.substr(0, eq)), std::string(part.substr(eq + 1)));
        } else if (!part.empty()) {
            out.emplace(to_lower(part), "");
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return out;
}

struct MultipartPart {
    std::string name;
    std::string filename;
    std::string content_type;
    std::string data;
};

inline std::string extract_param(std::string_view header, std::string_view key) {
    const std::string lower = to_lower(header);
    const std::string needle = to_lower(key) + "=";
    std::size_t pos = lower.find(needle);
    if (pos == std::string::npos) return {};
    pos += needle.size();
    while (pos < header.size() && (header[pos] == ' ' || header[pos] == '\t')) ++pos;
    if (pos >= header.size()) return {};
    if (header[pos] == '"') {
        const std::size_t end = header.find('"', pos + 1);
        if (end == std::string_view::npos) return {};
        return std::string(header.substr(pos + 1, end - pos - 1));
    }
    std::size_t end = header.find_first_of("; \r\n", pos);
    if (end == std::string_view::npos) end = header.size();
    return std::string(header.substr(pos, end - pos));
}

inline bool parse_multipart(std::string_view content_type,
                            std::string_view body,
                            std::vector<MultipartPart>& parts,
                            std::string& error) {
    const std::string boundary = extract_param(content_type, "boundary");
    if (boundary.empty()) {
        error = "multipart/form-data missing boundary parameter";
        return false;
    }
    const std::string delim = "--" + boundary;
    std::size_t pos = body.find(delim);
    if (pos == std::string_view::npos) {
        error = "multipart boundary not found in body";
        return false;
    }
    while (pos != std::string_view::npos) {
        pos += delim.size();
        if (pos + 2 <= body.size() && body.substr(pos, 2) == "--") break;  // closing boundary
        if (pos + 2 <= body.size() && body.substr(pos, 2) == "\r\n") pos += 2;
        else if (pos + 1 <= body.size() && body[pos] == '\n') pos += 1;

        const std::size_t header_end = body.find("\r\n\r\n", pos);
        const std::size_t sep_len = (header_end != std::string_view::npos) ? 4 : 2;
        const std::size_t hdr_end = (header_end != std::string_view::npos) ? header_end : body.find("\n\n", pos);
        if (hdr_end == std::string_view::npos) break;

        const std::string_view headers = body.substr(pos, hdr_end - pos);
        const std::size_t data_start = hdr_end + sep_len;
        const std::size_t next_delim = body.find(delim, data_start);
        if (next_delim == std::string_view::npos) {
            error = "unterminated multipart part";
            return false;
        }
        std::size_t data_end = next_delim;
        if (data_end >= data_start + 2 && body.substr(data_end - 2, 2) == "\r\n") data_end -= 2;
        else if (data_end >= data_start + 1 && body[data_end - 1] == '\n') data_end -= 1;

        MultipartPart part;
        part.name = extract_param(headers, "name");
        part.filename = extract_param(headers, "filename");
        part.data.assign(body.substr(data_start, data_end - data_start));
        parts.push_back(std::move(part));
        pos = next_delim;
    }
    return true;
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

inline bool decode_wav_or_pcm(const std::string& bytes,
                              int fallback_rate,
                              std::vector<float>& mono,
                              int& sample_rate,
                              std::string& error) {
    if (bytes.size() >= 44 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
        std::memcmp(bytes.data() + 8, "WAVE", 4) == 0) {
        const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
        const std::size_t size = bytes.size();
        std::uint16_t audio_format = 0, channels = 0, bits = 0;
        std::uint32_t sr = 0;
        const std::uint8_t* pcm = nullptr;
        std::size_t pcm_len = 0;
        std::size_t pos = 12;
        while (pos + 8 <= size) {
            const std::uint8_t* id = data + pos;
            const std::uint32_t csz = read_le32(data + pos + 4);
            pos += 8;
            if (pos + csz > size) {
                if (std::memcmp(id, "data", 4) == 0 && size > pos) {
                    pcm = data + pos;
                    pcm_len = size - pos;
                    break;
                }
                error = "truncated WAV chunk";
                return false;
            }
            if (std::memcmp(id, "fmt ", 4) == 0 && csz >= 16) {
                audio_format = read_le16(data + pos);
                channels = read_le16(data + pos + 2);
                sr = read_le32(data + pos + 4);
                bits = read_le16(data + pos + 14);
            } else if (std::memcmp(id, "data", 4) == 0) {
                pcm = data + pos;
                pcm_len = csz;
            }
            pos += csz + (csz & 1U);
        }
        if (channels == 0 || sr == 0 || !pcm || bits == 0) {
            error = "invalid WAV fmt/data chunks";
            return false;
        }
        const bool supported_fmt =
            (audio_format == 1 && (bits == 16 || bits == 24 || bits == 32)) ||
            (audio_format == 3 && bits == 32);
        if (!supported_fmt) {
            error = "unsupported WAV encoding (expected PCM16/24/32 or float32)";
            return false;
        }
        const std::size_t bps = bits / 8;
        const std::size_t frame_bytes = bps * channels;
        const std::size_t frames = pcm_len / frame_bytes;
        mono.assign(frames, 0.0f);
        sample_rate = static_cast<int>(sr);
        for (std::size_t i = 0; i < frames; ++i) {
            double sum = 0.0;
            for (std::uint16_t ch = 0; ch < channels; ++ch) {
                const std::uint8_t* s = pcm + i * frame_bytes + ch * bps;
                if (audio_format == 1 && bits == 16) {
                    sum += static_cast<double>(static_cast<std::int16_t>(read_le16(s))) / 32768.0;
                } else if (audio_format == 1 && bits == 24) {
                    std::int32_t v = static_cast<std::int32_t>(
                        static_cast<std::uint32_t>(s[0]) |
                        (static_cast<std::uint32_t>(s[1]) << 8) |
                        (static_cast<std::uint32_t>(s[2]) << 16));
                    if (v & 0x800000) v |= ~0xFFFFFF;
                    sum += static_cast<double>(v) / 8388608.0;
                } else if (audio_format == 1 && bits == 32) {
                    std::int32_t v = static_cast<std::int32_t>(read_le32(s));
                    sum += static_cast<double>(v) / 2147483648.0;
                } else {
                    float fv = 0.0f;
                    std::memcpy(&fv, s, sizeof(float));
                    sum += static_cast<double>(fv);
                }
            }
            mono[i] = static_cast<float>(sum / static_cast<double>(channels));
        }
        return true;
    }

    // Fallback: treat body as raw signed 16-bit little-endian mono PCM.
    if (bytes.size() < 2 || (bytes.size() % 2) != 0) {
        error = "raw PCM body must have even non-zero byte length (int16 LE)";
        return false;
    }
    const std::size_t samples = bytes.size() / 2;
    mono.resize(samples);
    sample_rate = fallback_rate > 0 ? fallback_rate : 16000;
    const auto* p = reinterpret_cast<const std::uint8_t*>(bytes.data());
    for (std::size_t i = 0; i < samples; ++i) {
        mono[i] = static_cast<float>(static_cast<std::int16_t>(read_le16(p + i * 2))) / 32768.0f;
    }
    return true;
}

inline bool read_file_bytes(const std::string& path, std::string& out, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        error = "failed to open file: " + path;
        return false;
    }
    const auto end = in.tellg();
    if (end <= 0) {
        error = "file is empty: " + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!in.read(out.data(), static_cast<std::streamsize>(out.size()))) {
        error = "failed to read file: " + path;
        return false;
    }
    return true;
}

inline TranscriptionResult run_transcribe(const ServerOptions& opt,
                                          const std::vector<float>& mono,
                                          int sample_rate,
                                          const std::string& language,
                                          const std::string& mode,
                                          int beam) {
    TranscriptionResult res;
    res.language = language.empty() ? opt.default_language : language;
#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
    strix::tinyasr::TranscribeRequest req;
    req.model_path = opt.model_path;
    req.tokens_path = opt.tokens_path;
    req.samples = mono.data();
    req.num_samples = mono.size();
    req.sample_rate = sample_rate;
    req.beam_size = beam;
    req.mode = mode.empty() ? opt.mode : mode;
    req.backend = resolved_backend(opt.backend);
    req.language = res.language;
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
    (void)mono;
    (void)sample_rate;
    (void)mode;
    (void)beam;
    res.ok = false;
    res.error = "strix-tinyasr-serve built without TinyASR core runtime (STRIX_TINYASR_HAS_CORE=0)";
    return res;
#endif
}

inline Json build_transcription_json(const TranscriptionResult& res) {
    Json root = Json::object();
    root.set("text", Json(res.text));
    root.set("language", Json(res.language));
    Json segs = Json::array();
    for (const auto& s : res.segments) {
        Json item = Json::object();
        item.set("id", Json(static_cast<std::int64_t>(s.id)));
        item.set("start", Json(s.start_sec));
        item.set("end", Json(s.end_sec));
        item.set("text", Json(s.text));
        segs.push(std::move(item));
    }
    root.set("segments", std::move(segs));
    return root;
}

inline void send_json(HttpResponseWriter& w, int status, const Json& j) {
    w.send(status, "application/json", j.dump());
}

inline void send_error(HttpResponseWriter& w, int status, std::string_view message, std::string_view type = "invalid_request_error") {
    Json err = Json::object();
    err.set("message", Json(message));
    err.set("type", Json(type));
    Json root = Json::object();
    root.set("error", std::move(err));
    send_json(w, status, root);
}

inline void handle_request(const ServerOptions& opt, const HttpRequest& req, HttpResponseWriter& w) {
    if (req.method == "GET" && req.path == "/health") {
        Json out = Json::object();
        out.set("status", Json("ok"));
        out.set("model", Json("tinyasr"));
        out.set("mode", Json(opt.mode));
        out.set("backend", Json(resolved_backend(opt.backend)));
#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
        out.set("core_linked", Json(true));
#else
        out.set("core_linked", Json(false));
#endif
        send_json(w, 200, out);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        Json model = Json::object();
        model.set("id", Json("tinyasr"));
        model.set("object", Json("model"));
        model.set("owned_by", Json("strix-halo-engine-lab"));
        model.set("mode", Json(opt.mode));
        model.set("backend", Json(resolved_backend(opt.backend)));
        Json data = Json::array();
        data.push(std::move(model));
        Json out = Json::object();
        out.set("object", Json("list"));
        out.set("data", std::move(data));
        send_json(w, 200, out);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/audio/transcriptions") {
        const auto query = parse_query(req.query);
        const std::string content_type = to_lower(req.header("content-type"));
        std::string language = query.count("language") ? query.at("language") : opt.default_language;
        std::string mode = query.count("mode") ? query.at("mode") : opt.mode;
        int beam = opt.beam;
        int fallback_sr = 16000;
        if (query.count("sample_rate")) fallback_sr = std::max(1, std::atoi(query.at("sample_rate").c_str()));
        std::string audio_bytes;
        std::string error;

        if (content_type.find("multipart/form-data") != std::string::npos) {
            std::vector<MultipartPart> parts;
            if (!parse_multipart(req.header("content-type"), req.body, parts, error)) {
                send_error(w, 400, error);
                return;
            }
            for (const auto& p : parts) {
                if (p.name == "file") audio_bytes = p.data;
                else if (p.name == "language") language = p.data;
                else if (p.name == "mode") mode = p.data;
                else if (p.name == "beam") beam = std::clamp(std::atoi(p.data.c_str()), 1, 64);
                else if (p.name == "sample_rate") fallback_sr = std::max(1, std::atoi(p.data.c_str()));
            }
        } else if (content_type.find("application/json") != std::string::npos) {
            Json body;
            try {
                body = strix::serve::parse_request_json(req.body);
            } catch (const strix::serve::JsonError& e) {
                send_error(w, 400, std::string("invalid JSON: ") + e.what());
                return;
            }
            if (!body.is_object()) {
                send_error(w, 400, "JSON body must be an object");
                return;
            }
            if (const auto* lang = body.find("language"); lang && lang->is_string()) language = lang->as_string();
            if (const auto* m = body.find("mode"); m && m->is_string()) mode = m->as_string();
            if (const auto* b = body.find("beam"); b && b->is_number()) beam = std::clamp(static_cast<int>(b->as_int()), 1, 64);
            if (const auto* sr = body.find("sample_rate"); sr && sr->is_number()) fallback_sr = std::max(1, static_cast<int>(sr->as_int()));
            std::string path;
            if (const auto* p = body.find("audio_path"); p && p->is_string()) path = p->as_string();
            else if (const auto* p2 = body.find("path"); p2 && p2->is_string()) path = p2->as_string();
            else if (const auto* p3 = body.find("file"); p3 && p3->is_string()) path = p3->as_string();
            if (path.empty()) {
                send_error(w, 400, "JSON request requires 'audio_path' (or 'path'/'file')");
                return;
            }
            if (!opt.allow_local_paths) {
                send_error(w, 403, "local file paths are disabled; pass --allow-local-paths to enable", "forbidden");
                return;
            }
            if (!read_file_bytes(path, audio_bytes, error)) {
                send_error(w, 400, error);
                return;
            }
        } else {
            // Raw WAV or PCM16 LE body.
            audio_bytes = req.body;
        }

        if (audio_bytes.empty()) {
            send_error(w, 400, "missing audio payload (provide multipart 'file', JSON 'audio_path', or raw WAV/PCM)");
            return;
        }

        std::vector<float> mono;
        int sample_rate = 16000;
        if (!decode_wav_or_pcm(audio_bytes, fallback_sr, mono, sample_rate, error)) {
            send_error(w, 400, error);
            return;
        }

        const std::string norm_lang = to_lower(trim_ascii(language));
        if (norm_lang.empty()) {
            send_error(w, 400, "language is required", "invalid_request_error");
            return;
        }

        const TranscriptionResult res = run_transcribe(opt, mono, sample_rate, norm_lang, mode, beam);
        if (!res.ok) {
#if defined(STRIX_TINYASR_HAS_CORE) && STRIX_TINYASR_HAS_CORE
            const bool bad_request =
                res.error.rfind("language is required", 0) == 0 ||
                res.error.rfind("unknown language", 0) == 0 ||
                res.error.rfind("input audio is empty", 0) == 0 ||
                res.error.rfind("invalid sample_rate", 0) == 0;
            if (bad_request) {
                send_error(w, 400, res.error, "invalid_request_error");
            } else {
                send_error(w, 500, res.error, "server_error");
            }
#else
            send_error(w, 501, res.error, "server_error");
#endif
            return;
        }
        send_json(w, 200, build_transcription_json(res));
        return;
    }

    send_error(w, 404, "not found", "not_found");
}

inline int run_self_test() {
    // Verify multipart parser and JSON builder without opening a listening socket.
    const std::string ct = "multipart/form-data; boundary=TINYBOUND";
    const std::string body =
        "--TINYBOUND\r\n"
        "Content-Disposition: form-data; name=\"language\"\r\n\r\n"
        "en\r\n"
        "--TINYBOUND\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n"
        "RIFFtest\r\n"
        "--TINYBOUND--\r\n";
    std::vector<MultipartPart> parts;
    std::string err;
    if (!parse_multipart(ct, body, parts, err) || parts.size() != 2) {
        std::cerr << "[self-test] FAIL multipart parse: " << err << '\n';
        return 1;
    }
    TranscriptionResult res;
    res.ok = true;
    res.text = "hello tinyasr";
    res.language = "en";
    res.segments.push_back({0, 0.0, 1.25, "hello tinyasr"});
    const std::string json_text = build_transcription_json(res).dump();
    if (json_text.find("\"text\":\"hello tinyasr\"") == std::string::npos ||
        json_text.find("\"segments\":[") == std::string::npos) {
        std::cerr << "[self-test] FAIL transcription JSON format: " << json_text << '\n';
        return 1;
    }
    // Regression check: WAV with bits in 1..7 must be rejected cleanly (no SIGFPE).
    std::string bad_wav(44, '\0');
    std::memcpy(bad_wav.data(), "RIFF", 4);
    bad_wav[4] = 36;
    std::memcpy(bad_wav.data() + 8, "WAVEfmt ", 8);
    bad_wav[16] = 16;  // fmt chunk size
    bad_wav[20] = 1;   // PCM
    bad_wav[22] = 1;   // channels = 1
    bad_wav[24] = static_cast<char>(0x80); bad_wav[25] = 0x3E;  // sr = 16000
    bad_wav[34] = 4;   // bits = 4 (unsupported; previously caused bps=0 SIGFPE)
    std::memcpy(bad_wav.data() + 36, "data", 4);
    bad_wav[40] = 4;
    std::vector<float> bad_mono;
    int bad_sr = 0;
    if (decode_wav_or_pcm(bad_wav, 16000, bad_mono, bad_sr, err)) {
        std::cerr << "[self-test] FAIL bad WAV (bits=4) should be rejected\n";
        return 1;
    }
    std::cout << "[self-test] PASS multipart=ok json=ok wav_guard=ok routes=/health,/v1/models,/v1/audio/transcriptions\n";
    return 0;
}

inline void print_usage(std::ostream& out) {
    out << "Usage: strix-tinyasr-serve [options]\n"
        << "\n"
        << "Options:\n"
        << "  --host, --bind <addr>    Bind address (default: 127.0.0.1)\n"
        << "  --port <port>            TCP port (default: 8080)\n"
        << "  --model <path>           Model safetensors file or pack directory\n"
        << "  --tokens <tokens.txt>    Tokens file\n"
        << "  --mode <mode>            stream | batch | two-pass (default: two-pass)\n"
        << "  --backend <backend>      auto | cpu | hip | cuda (default: auto)\n"
        << "  --beam <N>               Beam width (default: 4)\n"
        << "  --language <code>        Default language hint\n"
        << "  --vad / --no-vad         Enable/disable VAD (default: enabled)\n"
        << "  --chunk-ms <ms>          Streaming chunk size in ms (default: 320)\n"
        << "  --cors                   Enable Access-Control-Allow-* headers\n"
        << "  --allow-local-paths      Allow JSON requests to read server-side audio paths\n"
        << "  --self-test              Run built-in HTTP parser/schema smoke check\n"
        << "  -h, --help               Show this help message\n";
}

inline bool parse_args(int argc, char** argv, ServerOptions& opt, std::string& error) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                error = std::string("missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") { opt.help = true; return true; }
        else if (arg == "--host" || arg == "--bind") { if (const char* v = next("--host")) opt.host = v; else return false; }
        else if (arg == "--port") {
            const char* v = next("--port");
            if (!v) return false;
            const int p = std::atoi(v);
            if (p < 0 || p > 65535) { error = "invalid --port"; return false; }
            opt.port = static_cast<std::uint16_t>(p);
        } else if (arg == "--model") { if (const char* v = next("--model")) opt.model_path = v; else return false; }
        else if (arg == "--tokens") { if (const char* v = next("--tokens")) opt.tokens_path = v; else return false; }
        else if (arg == "--mode") {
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
        } else if (arg == "--language") { if (const char* v = next("--language")) opt.default_language = v; else return false; }
        else if (arg == "--beam") {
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
        } else if (arg == "--vad") { opt.vad = true; }
        else if (arg == "--no-vad") { opt.vad = false; }
        else if (arg == "--cors") { opt.cors = true; }
        else if (arg == "--allow-local-paths") { opt.allow_local_paths = true; }
        else if (arg == "--self-test") { opt.self_test = true; }
        else { error = "unknown option: " + std::string(arg); return false; }
    }
    return true;
}

static HttpServer* g_server = nullptr;
static std::atomic<bool> g_stopping{false};

inline void handle_signal(int) {
    g_stopping.store(true, std::memory_order_relaxed);
    if (g_server) g_server->stop();
}

}  // namespace strix::tinyasr::serve_app

int main(int argc, char** argv) {
    using namespace strix::tinyasr::serve_app;
    ServerOptions opt;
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
    if (opt.self_test) {
        return run_self_test();
    }

    HttpServerConfig cfg;
    cfg.bind_address = opt.host;
    cfg.port = opt.port;
    cfg.max_body_bytes = 128ULL << 20U;
    cfg.cors = opt.cors;

    HttpServer server(cfg, [&opt](const HttpRequest& req, HttpResponseWriter& w) {
        handle_request(opt, req, w);
    });
    g_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    try {
        server.listen();
        std::cout << "strix-tinyasr-serve listening on http://" << opt.host << ':' << server.port()
                  << " (model=tinyasr, mode=" << opt.mode
                  << ", backend=" << resolved_backend(opt.backend) << ")\n" << std::flush;
        server.serve();
    } catch (const std::exception& e) {
        g_server = nullptr;
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    g_server = nullptr;
    return 0;
}
