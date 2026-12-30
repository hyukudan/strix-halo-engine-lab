#include "strix/tinyasr/loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace strix::tinyasr {

// ---------------------------------------------------------------------------
// FP16 / BF16 conversion helpers
// ---------------------------------------------------------------------------

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_f16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13);
    return static_cast<uint16_t>(h);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

// ---------------------------------------------------------------------------
// DType helpers
// ---------------------------------------------------------------------------

const char* dtype_name(TensorDType dt) noexcept {
    switch (dt) {
        case TensorDType::F32: return "F32";
        case TensorDType::F16: return "F16";
        case TensorDType::BF16: return "BF16";
        case TensorDType::I32: return "I32";
        case TensorDType::I64: return "I64";
        case TensorDType::I8: return "I8";
        case TensorDType::U8: return "U8";
        case TensorDType::I4_PACKED: return "U8";
        default: return "UNKNOWN";
    }
}

TensorDType parse_dtype(const std::string& s) noexcept {
    if (s == "F32") return TensorDType::F32;
    if (s == "F16") return TensorDType::F16;
    if (s == "BF16") return TensorDType::BF16;
    if (s == "I32") return TensorDType::I32;
    if (s == "I64") return TensorDType::I64;
    if (s == "I8") return TensorDType::I8;
    if (s == "U8") return TensorDType::U8;
    if (s == "I4" || s == "I4_PACKED") return TensorDType::I4_PACKED;
    return TensorDType::Unknown;
}

size_t dtype_element_bytes(TensorDType dt) noexcept {
    switch (dt) {
        case TensorDType::F32:
        case TensorDType::I32: return 4;
        case TensorDType::I64: return 8;
        case TensorDType::F16:
        case TensorDType::BF16: return 2;
        case TensorDType::I8:
        case TensorDType::U8:
        case TensorDType::I4_PACKED: return 1;
        default: return 0;
    }
}

int64_t TensorView::numel() const noexcept {
    // P0 #4: 0-D scalar tensor shape [] has 1 element.
    if (shape.empty()) return 1;
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) return 0;
        n *= d;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Minimal dependency-free JSON parser (safetensors header, config.json, tokens.json)
// ---------------------------------------------------------------------------

namespace {

class JsonCursor {
public:
    JsonCursor(const char* data, size_t size) : p_(data), end_(data + size) {}

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    bool consume(char c) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }

    char peek() noexcept {
        skip_ws();
        return p_ < end_ ? *p_ : '\0';
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out, std::string& error) {
        if (end_ - p_ < 4) {
            error = "truncated \\u escape in JSON";
            return false;
        }
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            char h = *p_++;
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else {
                error = "invalid hex digit in \\u escape";
                return false;
            }
        }
        out = cp;
        return true;
    }

    bool parse_string(std::string& out, std::string& error) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') {
            error = "expected '\"' in JSON";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) {
                    error = "truncated escape sequence in JSON";
                    return false;
                }
                char esc = *p_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp, error)) return false;
                        // Handle UTF-16 surrogate pairs
                        if (cp >= 0xD800 && cp <= 0xDBFF && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low, error)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        error = "invalid escape character in JSON";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        error = "unterminated string in JSON";
        return false;
    }

    bool parse_uint64(uint64_t& out, std::string& error) {
        skip_ws();
        if (p_ >= end_ || (*p_ < '0' || *p_ > '9')) {
            error = "expected non-negative integer in JSON";
            return false;
        }
        uint64_t val = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            uint64_t d = static_cast<uint64_t>(*p_ - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10) {
                error = "integer overflow in JSON";
                return false;
            }
            val = val * 10 + d;
            ++p_;
        }
        out = val;
        return true;
    }

    bool parse_int64(int64_t& out, std::string& error) {
        skip_ws();
        bool neg = false;
        if (p_ < end_ && *p_ == '-') {
            neg = true;
            ++p_;
        }
        uint64_t u = 0;
        if (!parse_uint64(u, error)) return false;
        out = neg ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
        return true;
    }

    bool skip_value(std::string& error) {
        char c = peek();
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy, error);
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k, error)) return false;
                if (!consume(':')) { error = "expected ':' in JSON object"; return false; }
                if (!skip_value(error)) return false;
                if (consume('}')) return true;
                if (!consume(',')) { error = "expected ',' or '}' in JSON object"; return false; }
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(error)) return false;
                if (consume(']')) return true;
                if (!consume(',')) { error = "expected ',' or ']' in JSON array"; return false; }
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (c == '-') ++p_;
            while (p_ < end_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' || *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            return true;
        }
        error = "unexpected token in JSON";
        return false;
    }

private:
    const char* p_;
    const char* end_;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

uint64_t read_le_u64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void write_le_u64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

std::string format_shape(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

} // namespace

// ---------------------------------------------------------------------------
// TinyAsrModelConfig
// ---------------------------------------------------------------------------

TinyAsrModelConfig TinyAsrModelConfig::make_zipformer_v9a_en_es_it_pt() {
    TinyAsrModelConfig cfg;
    cfg.architecture = "zipformer";
    cfg.num_mel_bins = 80;
    cfg.subsampling_factor = 4; // 2 in embed * 2 in downsample_output = 25 Hz
    cfg.subsampling_channels = 128;
    cfg.encoder_dim = 512;
    cfg.decoder_dim = 512;
    cfg.joiner_dim = 512;
    cfg.context_size = 2;
    cfg.vocab_size = 4128;
    cfg.shared_vocab_size = 32;
    cfg.lang_vocab_size = 1024;
    cfg.num_langs = 4;
    cfg.num_lang_embeds = 16;
    cfg.blank_id = 0;
    cfg.eou_id = 12;
    cfg.pos_dim = 48;
    cfg.output_downsample_factor = 2;
    cfg.left_context_frames = 128;
    cfg.chunk_size = 16;
    cfg.frame_shift_ms = 10.0f;
    cfg.norm_eps = 0.0f;
    cfg.lang_codes = {"en", "es", "it", "pt"};

    const int32_t layers[6] = {2, 2, 3, 3, 3, 2};
    const int32_t ds[6]     = {1, 2, 4, 8, 4, 2};
    const int32_t ff[6]     = {512, 768, 1024, 1536, 1024, 768};
    const int32_t heads[6]  = {4, 4, 4, 8, 4, 4};
    const int32_t dims[6]   = {192, 256, 384, 512, 384, 256};
    const int32_t qh[6]     = {32, 32, 32, 32, 32, 32};
    const int32_t vh[6]     = {12, 12, 12, 12, 12, 12};
    const int32_t ph[6]     = {4, 4, 4, 4, 4, 4};
    const int32_t ck[6]     = {31, 31, 15, 15, 15, 31};

    cfg.stages.resize(6);
    for (size_t i = 0; i < 6; ++i) {
        auto& s = cfg.stages[i];
        s.num_layers = layers[i];
        s.downsample_factor = ds[i];
        s.d_model = dims[i];
        s.num_heads = heads[i];
        s.query_head_dim = qh[i];
        s.value_head_dim = vh[i];
        s.pos_head_dim = ph[i];
        s.attn_dim = heads[i] * qh[i];
        s.value_dim = heads[i] * vh[i];
        s.ff_dim = ff[i];
        s.conv_kernel = ck[i];
        s.bypass_scale = 0.5f;
    }
    return cfg;
}

bool TinyAsrModelConfig::load_config_json(const std::string& path, std::string& error) {
    std::ifstream ifs(path);
    if (!ifs) {
        error = "failed to open config.json: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_config_json_string(oss.str(), error);
}

bool TinyAsrModelConfig::load_config_json_string(const std::string& content, std::string& error) {
    std::unordered_map<std::string, int64_t> rc;
    std::unordered_map<std::string, std::string> tc;
    std::string arch;

    JsonCursor jc(content.data(), content.size());
    if (!jc.consume('{')) {
        error = "config.json root must be an object";
        return false;
    }
    if (!jc.consume('}')) {
        for (;;) {
            std::string key;
            if (!jc.parse_string(key, error)) return false;
            if (!jc.consume(':')) { error = "expected ':' in config.json"; return false; }
            if (key == "architecture") {
                if (!jc.parse_string(arch, error)) return false;
            } else if (key == "runtime_config") {
                if (!jc.consume('{')) { error = "runtime_config must be object"; return false; }
                if (!jc.consume('}')) {
                    for (;;) {
                        std::string rk;
                        if (!jc.parse_string(rk, error)) return false;
                        if (!jc.consume(':')) { error = "expected ':' in runtime_config"; return false; }
                        int64_t rv = 0;
                        if (!jc.parse_int64(rv, error)) return false;
                        rc[rk] = rv;
                        if (jc.consume('}')) break;
                        if (!jc.consume(',')) { error = "expected ',' or '}' in runtime_config"; return false; }
                    }
                }
            } else if (key == "text_config") {
                if (!jc.consume('{')) { error = "text_config must be object"; return false; }
                if (!jc.consume('}')) {
                    for (;;) {
                        std::string tk, tv;
                        if (!jc.parse_string(tk, error)) return false;
                        if (!jc.consume(':')) { error = "expected ':' in text_config"; return false; }
                        if (!jc.parse_string(tv, error)) return false;
                        tc[tk] = tv;
                        if (jc.consume('}')) break;
                        if (!jc.consume(',')) { error = "expected ',' or '}' in text_config"; return false; }
                    }
                }
            } else {
                if (!jc.skip_value(error)) return false;
            }
            if (jc.consume('}')) break;
            if (!jc.consume(',')) { error = "expected ',' or '}' in config.json"; return false; }
        }
    }

    if (!arch.empty()) architecture = arch;
    auto get_i = [&](const std::string& k, int32_t def) -> int32_t {
        auto it = rc.find(k);
        return it == rc.end() ? def : static_cast<int32_t>(it->second);
    };

    shared_vocab_size = get_i("shared", shared_vocab_size);
    lang_vocab_size = get_i("lang_size", lang_vocab_size);
    num_langs = get_i("n_langs", num_langs);
    vocab_size = get_i("vocab", vocab_size);
    pos_dim = get_i("pos_dim", pos_dim);
    decoder_dim = get_i("decoder_dim", decoder_dim);
    joiner_dim = get_i("joiner_dim", joiner_dim);
    context_size = get_i("context", context_size);
    blank_id = get_i("blank", blank_id);
    left_context_frames = get_i("left_context", left_context_frames);
    chunk_size = get_i("chunk", chunk_size);
    num_mel_bins = 80;
    subsampling_factor = 4;
    output_downsample_factor = 2;
    norm_eps = 0.0f;

    const int32_t n_stacks = get_i("n_stacks", 0);
    if (n_stacks > 0) {
        stages.resize(static_cast<size_t>(n_stacks));
        int32_t max_dim = 0;
        for (int32_t i = 0; i < n_stacks; ++i) {
            const std::string si = "." + std::to_string(i);
            auto& s = stages[static_cast<size_t>(i)];
            s.num_layers = get_i("num_encoder_layers" + si, 2);
            s.downsample_factor = get_i("downsampling_factor" + si, 1);
            s.ff_dim = get_i("feedforward_dim" + si, 512);
            s.num_heads = get_i("num_heads" + si, 4);
            s.d_model = get_i("encoder_dim" + si, 192);
            s.query_head_dim = get_i("query_head_dim" + si, 32);
            s.value_head_dim = get_i("value_head_dim" + si, 12);
            s.pos_head_dim = get_i("pos_head_dim" + si, 4);
            s.attn_dim = s.num_heads * s.query_head_dim;
            s.value_dim = s.num_heads * s.value_head_dim;
            s.conv_kernel = get_i("cnn_module_kernel" + si, 31);
            max_dim = std::max(max_dim, s.d_model);
        }
        encoder_dim = max_dim;
    }

    lang_codes.clear();
    if (num_langs > 0) {
        lang_codes.resize(static_cast<size_t>(num_langs));
        for (int32_t i = 0; i < num_langs; ++i) {
            auto it = tc.find("lang." + std::to_string(i));
            if (it != tc.end()) {
                lang_codes[static_cast<size_t>(i)] = it->second;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// SafetensorsFile
// ---------------------------------------------------------------------------

bool SafetensorsFile::open_file(const std::string& path, std::string& error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        error = "failed to open safetensors file: " + path;
        return false;
    }
    const std::streamsize fsize = ifs.tellg();
    if (fsize < 8) {
        error = "safetensors file too small: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        error = "failed to read safetensors file: " + path;
        return false;
    }
    return open_owned_buffer(std::move(buf), error);
}

bool SafetensorsFile::open_buffer(const uint8_t* data, size_t size, std::string& error) {
    owned_buf_.clear();
    buf_ptr_ = data;
    buf_size_ = size;
    return parse_header(buf_ptr_, buf_size_, error);
}

bool SafetensorsFile::open_owned_buffer(std::vector<uint8_t>&& buf, std::string& error) {
    owned_buf_ = std::move(buf);
    buf_ptr_ = owned_buf_.data();
    buf_size_ = owned_buf_.size();
    return parse_header(buf_ptr_, buf_size_, error);
}

bool SafetensorsFile::parse_header(const uint8_t* data, size_t size, std::string& error) {
    tensors_.clear();
    metadata_.clear();

    if (!data || size < 8) {
        error = "safetensors buffer smaller than 8-byte header length";
        return false;
    }
    const uint64_t header_len = read_le_u64(data);
    if (header_len > size - 8) {
        error = "safetensors header length exceeds buffer size";
        return false;
    }
    payload_offset_ = 8 + header_len;
    const uint64_t payload_size = static_cast<uint64_t>(size) - payload_offset_;

    JsonCursor jc(reinterpret_cast<const char*>(data + 8), static_cast<size_t>(header_len));
    if (!jc.consume('{')) {
        error = "safetensors header must be a JSON object";
        return false;
    }
    if (jc.consume('}')) {
        return true;
    }

    for (;;) {
        std::string key;
        if (!jc.parse_string(key, error)) return false;
        if (!jc.consume(':')) {
            error = "expected ':' after key in safetensors header";
            return false;
        }
        if (key == "__metadata__") {
            if (!jc.consume('{')) {
                error = "__metadata__ must be a JSON object";
                return false;
            }
            if (!jc.consume('}')) {
                for (;;) {
                    std::string mk, mv;
                    if (!jc.parse_string(mk, error)) return false;
                    if (!jc.consume(':')) {
                        error = "expected ':' in __metadata__";
                        return false;
                    }
                    if (!jc.parse_string(mv, error)) return false;
                    metadata_[std::move(mk)] = std::move(mv);
                    if (jc.consume('}')) break;
                    if (!jc.consume(',')) {
                        error = "expected ',' or '}' in __metadata__";
                        return false;
                    }
                }
            }
        } else {
            if (!jc.consume('{')) {
                error = "tensor entry must be a JSON object: " + key;
                return false;
            }
            TensorView tv;
            tv.name = key;
            bool has_dtype = false;
            bool has_shape = false;
            bool has_offsets = false;
            uint64_t off_begin = 0;
            uint64_t off_end = 0;

            if (!jc.consume('}')) {
                for (;;) {
                    std::string field;
                    if (!jc.parse_string(field, error)) return false;
                    if (!jc.consume(':')) {
                        error = "expected ':' in tensor entry: " + key;
                        return false;
                    }
                    if (field == "dtype") {
                        std::string dt_str;
                        if (!jc.parse_string(dt_str, error)) return false;
                        tv.dtype = parse_dtype(dt_str);
                        has_dtype = true;
                    } else if (field == "shape") {
                        if (!jc.consume('[')) {
                            error = "tensor shape must be array: " + key;
                            return false;
                        }
                        if (!jc.consume(']')) {
                            for (;;) {
                                uint64_t dim = 0;
                                if (!jc.parse_uint64(dim, error)) return false;
                                tv.shape.push_back(static_cast<int64_t>(dim));
                                if (jc.consume(']')) break;
                                if (!jc.consume(',')) {
                                    error = "expected ',' or ']' in tensor shape: " + key;
                                    return false;
                                }
                            }
                        }
                        has_shape = true;
                    } else if (field == "data_offsets") {
                        if (!jc.consume('[')) {
                            error = "data_offsets must be array: " + key;
                            return false;
                        }
                        if (!jc.parse_uint64(off_begin, error)) return false;
                        if (!jc.consume(',')) {
                            error = "expected ',' in data_offsets: " + key;
                            return false;
                        }
                        if (!jc.parse_uint64(off_end, error)) return false;
                        if (!jc.consume(']')) {
                            error = "expected ']' in data_offsets: " + key;
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!jc.skip_value(error)) return false;
                    }

                    if (jc.consume('}')) break;
                    if (!jc.consume(',')) {
                        error = "expected ',' or '}' in tensor entry: " + key;
                        return false;
                    }
                }
            }

            if (!has_dtype || !has_shape || !has_offsets) {
                error = "tensor entry missing dtype/shape/data_offsets: " + key;
                return false;
            }
            if (off_end < off_begin || off_end > payload_size) {
                error = "tensor data_offsets out of bounds: " + key;
                return false;
            }
            tv.data_offset = off_begin;
            tv.data_size = off_end - off_begin;
            tv.data = data + payload_offset_ + off_begin;
            tensors_[tv.name] = std::move(tv);
        }

        if (jc.consume('}')) break;
        if (!jc.consume(',')) {
            error = "expected ',' or '}' in safetensors header";
            return false;
        }
    }
    return true;
}

bool SafetensorsFile::contains(const std::string& name) const noexcept {
    return tensors_.find(name) != tensors_.end();
}

const TensorView* SafetensorsFile::find(const std::string& name) const noexcept {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& kv : tensors_) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

bool SafetensorsFile::to_f32(const TensorView& tv, std::vector<float>& out, std::string& error) const {
    const int64_t n = tv.numel();
    if (n == 0 && tv.data_size == 0) {
        out.clear();
        return true;
    }
    const size_t elem_bytes = dtype_element_bytes(tv.dtype);
    if (elem_bytes == 0) {
        error = "unsupported dtype for tensor: " + tv.name;
        return false;
    }
    if (static_cast<uint64_t>(n) * elem_bytes != tv.data_size) {
        error = "tensor byte size mismatch for: " + tv.name;
        return false;
    }

    out.resize(static_cast<size_t>(n));
    switch (tv.dtype) {
        case TensorDType::F32:
            std::memcpy(out.data(), tv.data, static_cast<size_t>(tv.data_size));
            return true;
        case TensorDType::F16:
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, tv.data + i * 2, sizeof(h));
                out[static_cast<size_t>(i)] = f16_to_f32(h);
            }
            return true;
        case TensorDType::BF16:
            for (int64_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, tv.data + i * 2, sizeof(b));
                out[static_cast<size_t>(i)] = bf16_to_f32(b);
            }
            return true;
        case TensorDType::I32:
            for (int64_t i = 0; i < n; ++i) {
                int32_t v = 0;
                std::memcpy(&v, tv.data + i * 4, sizeof(v));
                out[static_cast<size_t>(i)] = static_cast<float>(v);
            }
            return true;
        case TensorDType::I8:
            for (int64_t i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = static_cast<float>(reinterpret_cast<const int8_t*>(tv.data)[i]);
            }
            return true;
        case TensorDType::U8:
            for (int64_t i = 0; i < n; ++i) {
                out[static_cast<size_t>(i)] = static_cast<float>(tv.data[i]);
            }
            return true;
        default:
            error = "cannot convert tensor dtype directly to F32: " + tv.name;
            return false;
    }
}

bool SafetensorsFile::to_f32(const std::string& name, std::vector<float>& out, std::string& error) const {
    const TensorView* tv = find(name);
    if (!tv) {
        error = "tensor not found: " + name;
        return false;
    }
    return to_f32(*tv, out, error);
}

bool write_safetensors_buffer(
    const std::vector<SafetensorsWriteEntry>& entries,
    const std::unordered_map<std::string, std::string>& metadata,
    std::vector<uint8_t>& out,
    std::string& error) {
    std::ostringstream js;
    js << "{";
    bool first = true;

    if (!metadata.empty()) {
        first = false;
        js << "\"__metadata__\":{";
        bool mfirst = true;
        for (const auto& kv : metadata) {
            if (!mfirst) js << ",";
            mfirst = false;
            js << "\"" << json_escape(kv.first) << "\":\"" << json_escape(kv.second) << "\"";
        }
        js << "}";
    }

    uint64_t offset = 0;
    for (const auto& e : entries) {
        if (e.data_size > 0 && !e.data) {
            error = "null data pointer for safetensors entry: " + e.name;
            return false;
        }
        if (!first) js << ",";
        first = false;
        js << "\"" << json_escape(e.name) << "\":{";
        js << "\"dtype\":\"" << dtype_name(e.dtype) << "\",";
        js << "\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i > 0) js << ",";
            js << e.shape[i];
        }
        js << "],\"data_offsets\":[" << offset << "," << (offset + e.data_size) << "]}";
        offset += e.data_size;
    }
    js << "}";

    const std::string header = js.str();
    out.resize(8 + header.size() + static_cast<size_t>(offset));
    write_le_u64(out.data(), static_cast<uint64_t>(header.size()));
    std::memcpy(out.data() + 8, header.data(), header.size());

    size_t write_pos = 8 + header.size();
    for (const auto& e : entries) {
        if (e.data_size > 0) {
            std::memcpy(out.data() + write_pos, e.data, e.data_size);
            write_pos += e.data_size;
        }
    }
    return true;
}

bool write_safetensors_file(
    const std::string& path,
    const std::vector<SafetensorsWriteEntry>& entries,
    const std::unordered_map<std::string, std::string>& metadata,
    std::string& error) {
    std::vector<uint8_t> buf;
    if (!write_safetensors_buffer(entries, metadata, buf, error)) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        error = "failed to open output safetensors file: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ofs) {
        error = "failed to write safetensors file: " + path;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// TinyASR INT4 pack / dequant (symmetric-only, matching TZF)
// ---------------------------------------------------------------------------

bool pack_int4(
    const float* src,
    const std::vector<int64_t>& shape,
    int32_t group_size,
    Int4Tensor& out,
    std::string& error) {
    if (!src || shape.empty() || group_size <= 0) {
        error = "invalid pack_int4 arguments";
        return false;
    }
    const int64_t cols = shape.back();
    if (cols <= 0) {
        error = "pack_int4 requires positive inner dimension";
        return false;
    }
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        if (shape[i] <= 0) {
            error = "pack_int4 requires positive dimensions";
            return false;
        }
        rows *= shape[i];
    }

    const int64_t packed_cols = (cols + 1) / 2;
    const int64_t groups_per_row = (cols + group_size - 1) / group_size;

    out.shape = shape;
    out.group_size = group_size;
    out.packed.assign(static_cast<size_t>(rows * packed_cols), 0);
    out.scales.assign(static_cast<size_t>(rows * groups_per_row), 0.0f);

    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * cols;
        uint8_t* prow = out.packed.data() + r * packed_cols;
        float* sc_row = out.scales.data() + r * groups_per_row;

        for (int64_t g = 0; g < groups_per_row; ++g) {
            const int64_t c0 = g * group_size;
            const int64_t c1 = std::min(cols, c0 + group_size);

            float max_abs = 0.0f;
            for (int64_t c = c0; c < c1; ++c) {
                max_abs = std::max(max_abs, std::fabs(srow[c]));
            }
            const float scale = max_abs > 0.0f ? (max_abs / 7.0f) : 0.0f;
            const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
            sc_row[g] = scale;

            for (int64_t c = c0; c < c1; ++c) {
                int32_t q = 0;
                if (scale > 0.0f) {
                    q = static_cast<int32_t>(std::lrintf(srow[c] * inv_scale));
                    q = std::clamp(q, -7, 7);
                }
                const uint8_t nibble = static_cast<uint8_t>(q + 8);
                const int64_t byte_idx = c >> 1;
                if ((c & 1) == 0) {
                    prow[byte_idx] = static_cast<uint8_t>((prow[byte_idx] & 0xF0u) | (nibble & 0x0Fu));
                } else {
                    prow[byte_idx] = static_cast<uint8_t>((prow[byte_idx] & 0x0Fu) | ((nibble & 0x0Fu) << 4));
                }
            }
        }
    }
    return true;
}

void dequant_int4_row(
    const uint8_t* packed_row,
    const float* scales_row,
    int64_t cols,
    int32_t group_size,
    float* out_row) noexcept {
    for (int64_t c = 0; c < cols; ++c) {
        const uint8_t byte = packed_row[c >> 1];
        const uint8_t nibble = (c & 1) == 0 ? (byte & 0x0Fu) : (byte >> 4);
        const float q = static_cast<float>(static_cast<int32_t>(nibble) - 8);
        const float scale = scales_row[c / group_size];
        out_row[c] = q * scale;
    }
}

bool dequant_int4_bytes(
    const uint8_t* packed,
    const float* scales,
    int64_t rows,
    int64_t cols,
    int32_t group_size,
    std::vector<float>& out,
    std::string& error) {
    if (!packed || !scales || rows <= 0 || cols <= 0 || group_size <= 0) {
        error = "invalid dequant_int4_bytes arguments";
        return false;
    }
    const int64_t packed_cols = (cols + 1) / 2;
    const int64_t groups_per_row = (cols + group_size - 1) / group_size;
    out.resize(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        dequant_int4_row(
            packed + r * packed_cols,
            scales + r * groups_per_row,
            cols,
            group_size,
            out.data() + r * cols);
    }
    return true;
}

bool dequant_int4(const Int4Tensor& q, std::vector<float>& out, std::string& error) {
    if (q.shape.empty() || q.group_size <= 0) {
        error = "invalid Int4Tensor shape or group_size";
        return false;
    }
    const int64_t cols = q.shape.back();
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < q.shape.size(); ++i) {
        rows *= q.shape[i];
    }
    return dequant_int4_bytes(q.packed.data(), q.scales.data(), rows, cols, q.group_size, out, error);
}

// ---------------------------------------------------------------------------
// TokenizerVocab
// ---------------------------------------------------------------------------

bool TokenizerVocab::load_tokens_txt(const std::string& path, std::string& error) {
    std::ifstream ifs(path);
    if (!ifs) {
        error = "failed to open tokens.txt: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_tokens_string(oss.str(), error);
}

bool TokenizerVocab::load_tokens_string(const std::string& content, std::string& error) {
    id_to_piece_.clear();
    piece_to_id_.clear();
    lang_piece_to_id_.clear();
    lang_codes_.clear();
    blank_id_ = 0;
    eou_id_ = -1;

    std::istringstream iss(content);
    std::string line;
    int32_t max_id = -1;
    std::vector<std::pair<std::string, int32_t>> entries;

    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;
        const size_t sp = line.find_last_of(" \t");
        if (sp == std::string::npos) {
            error = "invalid line in tokens.txt: " + line;
            return false;
        }
        std::string piece = line.substr(0, sp);
        int32_t id = -1;
        try {
            id = std::stoi(line.substr(sp + 1));
        } catch (...) {
            error = "invalid token id in tokens.txt: " + line;
            return false;
        }
        if (id < 0) {
            error = "negative token id in tokens.txt: " + line;
            return false;
        }
        max_id = std::max(max_id, id);
        entries.emplace_back(std::move(piece), id);
    }

    if (max_id < 0) {
        error = "empty tokens.txt";
        return false;
    }

    id_to_piece_.assign(static_cast<size_t>(max_id + 1), "");
    for (auto& kv : entries) {
        id_to_piece_[static_cast<size_t>(kv.second)] = kv.first;
        piece_to_id_.emplace(kv.first, kv.second);
        if (kv.first == "<blk>" || kv.first == "<blank>" || kv.first == "<epsilon>") {
            blank_id_ = kv.second;
        } else if (kv.first == "<eou>") {
            eou_id_ = kv.second;
        }
    }
    return true;
}

bool TokenizerVocab::load_tokens_json(
    const std::string& path,
    std::string& error,
    int32_t shared_size,
    int32_t lang_size,
    const std::vector<std::string>& lang_codes,
    int32_t eou_id) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        error = "failed to open tokens.json: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_tokens_json_string(oss.str(), error, shared_size, lang_size, lang_codes, eou_id);
}

bool TokenizerVocab::load_tokens_json_string(
    const std::string& content,
    std::string& error,
    int32_t shared_size,
    int32_t lang_size,
    const std::vector<std::string>& lang_codes,
    int32_t eou_id) {
    id_to_piece_.clear();
    piece_to_id_.clear();
    lang_piece_to_id_.clear();
    shared_size_ = shared_size;
    lang_size_ = lang_size;
    lang_codes_ = lang_codes;
    blank_id_ = 0;
    eou_id_ = eou_id;

    JsonCursor jc(content.data(), content.size());
    if (!jc.consume('[')) {
        error = "tokens.json must be a JSON array";
        return false;
    }
    if (!jc.consume(']')) {
        for (;;) {
            std::string piece;
            if (!jc.parse_string(piece, error)) return false;
            id_to_piece_.push_back(std::move(piece));
            if (jc.consume(']')) break;
            if (!jc.consume(',')) {
                error = "expected ',' or ']' in tokens.json array";
                return false;
            }
        }
    }

    if (id_to_piece_.empty()) {
        error = "empty tokens.json array";
        return false;
    }

    // Override id 12 with <eou> if configured (tokens.json prints '"' for id 12)
    if (eou_id_ >= 0 && static_cast<size_t>(eou_id_) < id_to_piece_.size()) {
        id_to_piece_[static_cast<size_t>(eou_id_)] = "<eou>";
    }

    // Find blank id
    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        if (id_to_piece_[i] == "<blk>" || id_to_piece_[i] == "<blank>" || id_to_piece_[i] == "<epsilon>") {
            blank_id_ = static_cast<int32_t>(i);
            break;
        }
    }

    // Build shared + per-language string->id maps to resolve duplicate strings cleanly
    const int32_t n_langs = std::max(0, static_cast<int32_t>(lang_codes_.size()));
    lang_piece_to_id_.resize(static_cast<size_t>(n_langs));

    for (int32_t id = 0; id < static_cast<int32_t>(id_to_piece_.size()); ++id) {
        const std::string& piece = id_to_piece_[static_cast<size_t>(id)];
        piece_to_id_.emplace(piece, id); // first occurrence wins in fallback map
        if (id < shared_size_) {
            for (int32_t l = 0; l < n_langs; ++l) {
                lang_piece_to_id_[static_cast<size_t>(l)].emplace(piece, id);
            }
        } else if (lang_size_ > 0) {
            const int32_t l = (id - shared_size_) / lang_size_;
            if (l >= 0 && l < n_langs) {
                lang_piece_to_id_[static_cast<size_t>(l)].emplace(piece, id);
            }
        }
    }
    return true;
}

void TokenizerVocab::set_vocab(std::vector<std::string> pieces, int32_t blank_id, int32_t eou_id) {
    id_to_piece_ = std::move(pieces);
    piece_to_id_.clear();
    lang_piece_to_id_.clear();
    lang_codes_.clear();
    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        piece_to_id_.emplace(id_to_piece_[i], static_cast<int32_t>(i));
    }
    blank_id_ = blank_id;
    eou_id_ = eou_id;
}

bool TokenizerVocab::is_special_token(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return true;
    if (id == blank_id_ || (eou_id_ >= 0 && id == eou_id_)) return true;
    const std::string& p = id_to_piece_[static_cast<size_t>(id)];
    if (p == "<blk>" || p == "<blank>" || p == "<epsilon>" ||
        p == "<sos/eos>" || p == "<unk>" || p == "<eou>") {
        return true;
    }
    if (p.rfind("<reserved", 0) == 0 || p.rfind("<dup:", 0) == 0) {
        return true;
    }
    return false;
}

bool TokenizerVocab::is_token_allowed_for_lang(int32_t id, int32_t lang_idx) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return false;
    if (lang_idx < 0 || lang_size_ <= 0) return true;
    // Shared range [0, shared)
    if (id < shared_size_) return true;
    // English range [shared, shared + lang_size)
    if (id >= shared_size_ && id < shared_size_ + lang_size_) return true;
    // Target language range [shared + lang_idx * lang_size, shared + (lang_idx + 1) * lang_size)
    if (lang_idx > 0) {
        const int32_t lo = shared_size_ + lang_idx * lang_size_;
        const int32_t hi = lo + lang_size_;
        if (id >= lo && id < hi) return true;
    }
    return false;
}

std::vector<int32_t> TokenizerVocab::allowed_token_ids_for_lang(int32_t lang_idx) const {
    const int32_t V = static_cast<int32_t>(id_to_piece_.size());
    std::vector<int32_t> ids;
    if (lang_idx < 0 || lang_size_ <= 0 || shared_size_ <= 0) {
        ids.reserve(static_cast<size_t>(V));
        for (int32_t i = 0; i < V; ++i) ids.push_back(i);
        return ids;
    }
    const int32_t en_end = std::min(V, shared_size_ + lang_size_);
    ids.reserve(static_cast<size_t>(en_end + (lang_idx > 0 ? lang_size_ : 0)));
    for (int32_t i = 0; i < en_end; ++i) {
        ids.push_back(i);
    }
    if (lang_idx > 0) {
        const int32_t lo = shared_size_ + lang_idx * lang_size_;
        const int32_t hi = std::min(V, lo + lang_size_);
        for (int32_t i = lo; i < hi; ++i) {
            ids.push_back(i);
        }
    }
    return ids;
}

std::string TokenizerVocab::id_to_string(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) {
        return "";
    }
    return id_to_piece_[static_cast<size_t>(id)];
}

int32_t TokenizerVocab::string_to_id(const std::string& piece, int32_t lang_idx) const {
    if (lang_idx >= 0 && static_cast<size_t>(lang_idx) < lang_piece_to_id_.size()) {
        auto it = lang_piece_to_id_[static_cast<size_t>(lang_idx)].find(piece);
        if (it != lang_piece_to_id_[static_cast<size_t>(lang_idx)].end()) {
            return it->second;
        }
        // Fallback to English slice (shared + en) if not found in lang-specific slice
        if (lang_idx > 0 && !lang_piece_to_id_.empty()) {
            auto eit = lang_piece_to_id_[0].find(piece);
            if (eit != lang_piece_to_id_[0].end()) return eit->second;
        }
    }
    auto it = piece_to_id_.find(piece);
    return it == piece_to_id_.end() ? -1 : it->second;
}

std::string TokenizerVocab::decode_ids(const std::vector<int32_t>& ids) const {
    std::string out;
    const std::string sp_mark = "\xE2\x96\x81"; // U+2581 '▁'
    for (int32_t id : ids) {
        if (is_special_token(id)) continue;
        std::string piece = id_to_string(id);
        size_t pos = 0;
        while ((pos = piece.find(sp_mark, pos)) != std::string::npos) {
            piece.replace(pos, sp_mark.size(), " ");
            pos += 1;
        }
        out += piece;
    }
    const size_t first = out.find_first_not_of(' ');
    if (first == std::string::npos) return "";
    const size_t last = out.find_last_not_of(' ');
    return out.substr(first, last - first + 1);
}

// ---------------------------------------------------------------------------
// Strict safetensors helpers & TinyAsrWeights v9a loader
// ---------------------------------------------------------------------------

namespace {

bool check_shape(
    const TensorView& tv,
    const std::vector<int64_t>& expected,
    std::string& error) {
    if (tv.shape != expected) {
        error = "shape mismatch for tensor '" + tv.name + "': got " +
                format_shape(tv.shape) + ", expected " + format_shape(expected);
        return false;
    }
    return true;
}

bool load_exact_f32(
    const SafetensorsFile& st,
    const std::string& key,
    const std::vector<int64_t>& expected_shape,
    std::vector<float>& out,
    std::unordered_set<std::string>& consumed,
    std::string& error) {
    const TensorView* tv = st.find(key);
    if (!tv) {
        error = "missing required tensor: " + key;
        return false;
    }
    if (!check_shape(*tv, expected_shape, error)) return false;
    if (!st.to_f32(*tv, out, error)) return false;
    consumed.insert(key);
    return true;
}

bool load_tensor_maybe_int4_exact(
    const SafetensorsFile& st,
    const std::string& key,
    const std::vector<int64_t>& expected_shape,
    std::vector<float>& out,
    std::unordered_set<std::string>& consumed,
    std::string& error) {
    const TensorView* tv = st.find(key);
    if (!tv) {
        error = "missing weight tensor: " + key;
        return false;
    }
    const std::string sc_key = key + ".scales";
    const TensorView* scales_tv = st.find(sc_key);
    if (scales_tv && (tv->dtype == TensorDType::U8 || tv->dtype == TensorDType::I4_PACKED)) {
        std::vector<float> scales;
        if (!st.to_f32(*scales_tv, scales, error)) return false;
        if (tv->shape.size() < 2) {
            error = "INT4 tensor must have >= 2 dims: " + key;
            return false;
        }
        if (expected_shape.size() < 2 || tv->shape.size() != expected_shape.size()) {
            error = "INT4 tensor rank mismatch for " + key;
            return false;
        }
        const int64_t expected_cols = expected_shape.back();
        if (expected_cols <= 0) {
            error = "INT4 tensor expected non-positive cols for " + key;
            return false;
        }
        const int64_t expected_packed_cols = (expected_cols + 1) / 2;
        int64_t rows = 1;
        for (size_t i = 0; i + 1 < expected_shape.size(); ++i) {
            if (expected_shape[i] <= 0 || tv->shape[i] != expected_shape[i]) {
                error = "INT4 tensor shape mismatch for " + key;
                return false;
            }
            rows *= tv->shape[i];
        }
        if (tv->shape.back() != expected_packed_cols) {
            error = "INT4 tensor packed column mismatch for " + key +
                    ": got " + std::to_string(tv->shape.back()) +
                    ", expected " + std::to_string(expected_packed_cols);
            return false;
        }
        const int64_t cols = expected_cols;
        const uint64_t expected_bytes =
            static_cast<uint64_t>(rows) * static_cast<uint64_t>(expected_packed_cols);
        if (tv->data_size != expected_bytes) {
            error = "INT4 tensor byte-size mismatch for " + key +
                    ": got " + std::to_string(tv->data_size) +
                    ", expected " + std::to_string(expected_bytes);
            return false;
        }
        if (rows <= 0 || scales.empty() || (static_cast<int64_t>(scales.size()) % rows) != 0) {
            error = "INT4 scales shape mismatch for " + key;
            return false;
        }
        const int64_t gpr = static_cast<int64_t>(scales.size()) / rows;
        if (gpr <= 0 || gpr > cols) {
            error = "INT4 invalid groups-per-row for " + key;
            return false;
        }
        const int32_t group_size = static_cast<int32_t>((cols + gpr - 1) / gpr);
        if (group_size <= 0) {
            error = "INT4 invalid group_size for " + key;
            return false;
        }
        if (!dequant_int4_bytes(tv->data, scales.data(), rows, cols, group_size, out, error)) {
            return false;
        }
        consumed.insert(key);
        consumed.insert(sc_key);
        return true;
    }
    return load_exact_f32(st, key, expected_shape, out, consumed, error);
}

bool load_linear_exact(
    const SafetensorsFile& st,
    const std::string& prefix,
    int32_t in_dim,
    int32_t out_dim,
    bool has_bias,
    LinearWeights& w,
    std::unordered_set<std::string>& consumed,
    std::string& error) {
    w.in_dim = in_dim;
    w.out_dim = out_dim;
    if (!load_tensor_maybe_int4_exact(st, prefix + ".weight", {out_dim, in_dim}, w.weight, consumed, error)) {
        return false;
    }
    if (has_bias) {
        if (!load_exact_f32(st, prefix + ".bias", {out_dim}, w.bias, consumed, error)) {
            return false;
        }
    } else {
        w.bias.clear();
    }
    return true;
}

bool load_bias_norm_exact(
    const SafetensorsFile& st,
    const std::string& prefix,
    int32_t dim,
    BiasNormWeights& w,
    std::unordered_set<std::string>& consumed,
    std::string& error) {
    if (!load_exact_f32(st, prefix + ".bias", {dim}, w.bias, consumed, error)) {
        return false;
    }
    std::vector<float> ls;
    if (!load_exact_f32(st, prefix + ".log_scale", {}, ls, consumed, error)) {
        return false;
    }
    w.log_scale = ls.empty() ? 0.0f : ls[0];
    return true;
}

bool load_conv2d_exact(
    const SafetensorsFile& st,
    const std::string& prefix,
    int32_t out_ch,
    int32_t in_ch,
    int32_t kh,
    int32_t kw,
    int32_t sh,
    int32_t sw,
    int32_t ph,
    int32_t pw,
    int32_t groups,
    Conv2dWeights& w,
    std::unordered_set<std::string>& consumed,
    std::string& error) {
    w.out_ch = out_ch;
    w.in_ch = in_ch;
    w.kh = kh;
    w.kw = kw;
    w.stride_h = sh;
    w.stride_w = sw;
    w.pad_h = ph;
    w.pad_w = pw;
    w.groups = groups;
    if (!load_exact_f32(st, prefix + ".weight", {out_ch, in_ch / groups, kh, kw}, w.weight, consumed, error)) {
        return false;
    }
    if (!load_exact_f32(st, prefix + ".bias", {out_ch}, w.bias, consumed, error)) {
        return false;
    }
    return true;
}

bool load_conv_module_exact(
    const SafetensorsFile& st,
    const std::string& prefix,
    int32_t d_model,
    int32_t chunk_k,
    ZipformerConvModuleWeights& cm,
    std::unordered_set<std::string>& consumed,
    std::string& error) {
    const int32_t causal_k = (chunk_k + 1) / 2;
    if (!load_linear_exact(st, prefix + ".in_proj", d_model, 2 * d_model, true, cm.in_proj, consumed, error)) return false;
    if (!load_linear_exact(st, prefix + ".out_proj", d_model, d_model, true, cm.out_proj, consumed, error)) return false;

    auto& dw = cm.depthwise_conv;
    dw.kernel_size = chunk_k;
    dw.causal_conv.in_ch = d_model;
    dw.causal_conv.out_ch = d_model;
    dw.causal_conv.kernel = causal_k;
    dw.causal_conv.groups = d_model;
    if (!load_exact_f32(st, prefix + ".depthwise_conv.causal_conv.weight", {d_model, 1, causal_k}, dw.causal_conv.weight, consumed, error)) return false;
    if (!load_exact_f32(st, prefix + ".depthwise_conv.causal_conv.bias", {d_model}, dw.causal_conv.bias, consumed, error)) return false;

    dw.chunkwise_conv.in_ch = d_model;
    dw.chunkwise_conv.out_ch = d_model;
    dw.chunkwise_conv.kernel = chunk_k;
    dw.chunkwise_conv.groups = d_model;
    if (!load_exact_f32(st, prefix + ".depthwise_conv.chunkwise_conv.weight", {d_model, 1, chunk_k}, dw.chunkwise_conv.weight, consumed, error)) return false;
    if (!load_exact_f32(st, prefix + ".depthwise_conv.chunkwise_conv.bias", {d_model}, dw.chunkwise_conv.bias, consumed, error)) return false;

    if (!load_exact_f32(st, prefix + ".depthwise_conv.chunkwise_conv_scale", {2, d_model, chunk_k}, dw.chunkwise_conv_scale, consumed, error)) return false;
    return true;
}

bool is_allowlisted_unused_tensor(const std::string& name) {
    // Training-only pruned RNN-T projections
    if (name == "simple_am_proj.weight" || name == "simple_am_proj.bias" ||
        name == "simple_lm_proj.weight" || name == "simple_lm_proj.bias") {
        return true;
    }
    // Dead bypass_scale parameter directly on layers.L (NOT bypass.bypass_scale or bypass_mid.bypass_scale)
    const std::string suffix = ".bypass_scale";
    if (name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        const std::string stem = name.substr(0, name.size() - suffix.size());
        // Live ones end in ".bypass", ".bypass_mid", or ".out_combiner"
        if (stem.size() >= 7 && stem.compare(stem.size() - 7, 7, ".bypass") == 0) return false;
        if (stem.size() >= 11 && stem.compare(stem.size() - 11, 11, ".bypass_mid") == 0) return false;
        if (stem.size() >= 13 && stem.compare(stem.size() - 13, 13, ".out_combiner") == 0) return false;
        if (name.find(".layers.") != std::string::npos) return true;
    }
    return false;
}

struct XorShift32 {
    uint32_t state;
    explicit XorShift32(uint32_t seed) : state(seed ? seed : 0x9E3779B9u) {}
    float next_f32(float scale) noexcept {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        const float u = static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x00800000u) - 1.0f;
        return u * scale;
    }
};

LinearWeights make_linear(int32_t in_d, int32_t out_d, XorShift32& rng, bool with_bias = true) {
    LinearWeights w;
    w.in_dim = in_d;
    w.out_dim = out_d;
    const float scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, in_d)));
    w.weight.resize(static_cast<size_t>(out_d * in_d));
    for (float& v : w.weight) v = rng.next_f32(scale);
    if (with_bias) {
        w.bias.assign(static_cast<size_t>(out_d), 0.0f);
    }
    return w;
}

Conv2dWeights make_conv2d(int32_t in_ch, int32_t out_ch, int32_t kh, int32_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw, int32_t groups, XorShift32& rng) {
    Conv2dWeights w;
    w.in_ch = in_ch;
    w.out_ch = out_ch;
    w.kh = kh;
    w.kw = kw;
    w.stride_h = sh;
    w.stride_w = sw;
    w.pad_h = ph;
    w.pad_w = pw;
    w.groups = groups;
    const int32_t icg = in_ch / groups;
    const float scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, icg * kh * kw)));
    w.weight.resize(static_cast<size_t>(out_ch * icg * kh * kw));
    for (float& v : w.weight) v = rng.next_f32(scale);
    w.bias.assign(static_cast<size_t>(out_ch), 0.0f);
    return w;
}

Conv1dWeights make_conv1d_dw(int32_t ch, int32_t k, XorShift32& rng) {
    Conv1dWeights w;
    w.in_ch = ch;
    w.out_ch = ch;
    w.kernel = k;
    w.groups = ch;
    const float scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, k)));
    w.weight.resize(static_cast<size_t>(ch * k));
    for (float& v : w.weight) v = rng.next_f32(scale);
    w.bias.assign(static_cast<size_t>(ch), 0.0f);
    return w;
}

BiasNormWeights make_bias_norm(int32_t dim) {
    BiasNormWeights bn;
    bn.bias.assign(static_cast<size_t>(dim), 0.0f);
    bn.log_scale = 0.0f;
    return bn;
}

ZipformerConvModuleWeights make_conv_module(int32_t d_model, int32_t chunk_k, XorShift32& rng) {
    ZipformerConvModuleWeights cm;
    cm.in_proj = make_linear(d_model, 2 * d_model, rng, true);
    cm.out_proj = make_linear(d_model, d_model, rng, true);
    const int32_t causal_k = (chunk_k + 1) / 2;
    cm.depthwise_conv.kernel_size = chunk_k;
    cm.depthwise_conv.causal_conv = make_conv1d_dw(d_model, causal_k, rng);
    cm.depthwise_conv.chunkwise_conv = make_conv1d_dw(d_model, chunk_k, rng);
    cm.depthwise_conv.chunkwise_conv_scale.assign(static_cast<size_t>(2 * d_model * chunk_k), 0.0f);
    return cm;
}

} // namespace

bool TinyAsrWeights::load_from_safetensors(
    const SafetensorsFile& st,
    const TinyAsrModelConfig& cfg,
    std::string& error) {
    config = cfg;
    loaded_tensor_count = 0;
    skipped_allowlist_count = 0;

    if (cfg.stages.empty()) {
        error = "config.stages is empty";
        return false;
    }

    std::unordered_set<std::string> consumed;
    consumed.reserve(st.tensors().size());

    // 1) Conv2dSubsampling + ConvNeXt (encoder_embed.*)
    const int32_t c1 = 8;
    const int32_t c2 = 32;
    const int32_t c3 = 128;
    const int32_t out_width = (((cfg.num_mel_bins - 1) / 2) - 1) / 2; // 19 for 80 mels
    const int32_t d0 = cfg.stages[0].d_model;

    if (!load_conv2d_exact(st, "encoder_embed.conv.0", c1, 1, 3, 3, 1, 1, 0, 1, 1, subsampling.conv0, consumed, error)) return false;
    if (!load_conv2d_exact(st, "encoder_embed.conv.4", c2, c1, 3, 3, 2, 2, 0, 0, 1, subsampling.conv1, consumed, error)) return false;
    if (!load_conv2d_exact(st, "encoder_embed.conv.7", c3, c2, 3, 3, 1, 2, 0, 0, 1, subsampling.conv2, consumed, error)) return false;

    subsampling.has_convnext = true;
    if (!load_conv2d_exact(st, "encoder_embed.convnext.depthwise_conv", c3, c3, 7, 7, 1, 1, 3, 3, c3, subsampling.convnext.depthwise_conv, consumed, error)) return false;
    if (!load_conv2d_exact(st, "encoder_embed.convnext.pointwise_conv1", c3 * 3, c3, 1, 1, 1, 1, 0, 0, 1, subsampling.convnext.pointwise_conv1, consumed, error)) return false;
    if (!load_conv2d_exact(st, "encoder_embed.convnext.pointwise_conv2", c3, c3 * 3, 1, 1, 1, 1, 0, 0, 1, subsampling.convnext.pointwise_conv2, consumed, error)) return false;

    if (!load_linear_exact(st, "encoder_embed.out", c3 * out_width, d0, true, subsampling.out_proj, consumed, error)) return false;
    if (!load_bias_norm_exact(st, "encoder_embed.out_norm", d0, subsampling.out_norm, consumed, error)) return false;

    // 2) Language embedding
    if (!load_exact_f32(st, "lang_embed.weight", {cfg.num_lang_embeds, d0}, lang_embed, consumed, error)) return false;

    // 3) 6 Zipformer2 encoder stacks
    stages.resize(cfg.stages.size());
    for (size_t s = 0; s < cfg.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        auto& sw = stages[s];
        sw.downsample_factor = sc.downsample_factor;
        const int32_t d = sc.d_model;
        const int32_t H = sc.num_heads;
        const int32_t qh = sc.query_head_dim;
        const int32_t vh = sc.value_head_dim;
        const int32_t ph = sc.pos_head_dim;
        const int32_t nla_hidden = (3 * d) / 4;
        const int32_t ff1_h = (sc.ff_dim * 3) / 4;
        const int32_t ff2_h = sc.ff_dim;
        const int32_t ff3_h = (sc.ff_dim * 5) / 4;

        const std::string sp = "encoder.encoders." + std::to_string(s);
        std::string layers_prefix;
        if (sc.downsample_factor == 1) {
            layers_prefix = sp + ".layers.";
            sw.downsample_bias.clear();
            sw.out_combiner_bypass_scale.clear();
        } else {
            if (!load_exact_f32(st, sp + ".downsample.bias", {sc.downsample_factor}, sw.downsample_bias, consumed, error)) return false;
            if (!load_exact_f32(st, sp + ".out_combiner.bypass_scale", {d}, sw.out_combiner_bypass_scale, consumed, error)) return false;
            layers_prefix = sp + ".encoder.layers.";
        }

        sw.layers.resize(static_cast<size_t>(sc.num_layers));
        for (int32_t l = 0; l < sc.num_layers; ++l) {
            auto& lw = sw.layers[static_cast<size_t>(l)];
            const std::string lp = layers_prefix + std::to_string(l);

            if (!load_linear_exact(st, lp + ".feed_forward1.in_proj", d, ff1_h, true, lw.ff1.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".feed_forward1.out_proj", ff1_h, d, true, lw.ff1.out_proj, consumed, error)) return false;

            if (!load_linear_exact(st, lp + ".feed_forward2.in_proj", d, ff2_h, true, lw.ff2.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".feed_forward2.out_proj", ff2_h, d, true, lw.ff2.out_proj, consumed, error)) return false;

            if (!load_linear_exact(st, lp + ".feed_forward3.in_proj", d, ff3_h, true, lw.ff3.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".feed_forward3.out_proj", ff3_h, d, true, lw.ff3.out_proj, consumed, error)) return false;

            const int32_t w_in_out = H * (2 * qh + ph);
            if (!load_linear_exact(st, lp + ".self_attn_weights.in_proj", d, w_in_out, true, lw.self_attn_weights.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".self_attn_weights.linear_pos", cfg.pos_dim, H * ph, false, lw.self_attn_weights.linear_pos, consumed, error)) return false;

            if (!load_linear_exact(st, lp + ".nonlin_attention.in_proj", d, 3 * nla_hidden, true, lw.nonlin_attention.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".nonlin_attention.out_proj", nla_hidden, d, true, lw.nonlin_attention.out_proj, consumed, error)) return false;

            if (!load_linear_exact(st, lp + ".self_attn1.in_proj", d, H * vh, true, lw.self_attn1.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".self_attn1.out_proj", H * vh, d, true, lw.self_attn1.out_proj, consumed, error)) return false;

            if (!load_linear_exact(st, lp + ".self_attn2.in_proj", d, H * vh, true, lw.self_attn2.in_proj, consumed, error)) return false;
            if (!load_linear_exact(st, lp + ".self_attn2.out_proj", H * vh, d, true, lw.self_attn2.out_proj, consumed, error)) return false;

            if (!load_conv_module_exact(st, lp + ".conv_module1", d, sc.conv_kernel, lw.conv_module1, consumed, error)) return false;
            if (!load_conv_module_exact(st, lp + ".conv_module2", d, sc.conv_kernel, lw.conv_module2, consumed, error)) return false;

            if (!load_bias_norm_exact(st, lp + ".norm", d, lw.norm, consumed, error)) return false;
            if (!load_exact_f32(st, lp + ".bypass.bypass_scale", {d}, lw.bypass_scale, consumed, error)) return false;
            if (!load_exact_f32(st, lp + ".bypass_mid.bypass_scale", {d}, lw.bypass_mid_scale, consumed, error)) return false;
        }
    }

    // 4) Output downsample
    if (!load_exact_f32(st, "encoder.downsample_output.bias", {cfg.output_downsample_factor}, downsample_output_bias, consumed, error)) {
        return false;
    }

    // 5) Stateless grouped-conv predictor (decoder.*) — 128 groups of 4 for decoder_dim=512
    predictor.vocab_size = cfg.vocab_size;
    predictor.decoder_dim = cfg.decoder_dim;
    predictor.context_size = cfg.context_size;
    if (!load_tensor_maybe_int4_exact(st, "decoder.embedding.weight", {cfg.vocab_size, cfg.decoder_dim}, predictor.embedding, consumed, error)) {
        return false;
    }
    const int32_t dec_groups = (cfg.decoder_dim % 4 == 0) ? (cfg.decoder_dim / 4) : 1;
    const int32_t dec_in_per_group = cfg.decoder_dim / dec_groups;
    predictor.conv.in_ch = cfg.decoder_dim;
    predictor.conv.out_ch = cfg.decoder_dim;
    predictor.conv.kernel = cfg.context_size;
    predictor.conv.groups = dec_groups;
    predictor.conv.bias.clear();
    if (!load_exact_f32(st, "decoder.conv.weight", {cfg.decoder_dim, dec_in_per_group, cfg.context_size}, predictor.conv.weight, consumed, error)) {
        return false;
    }
    predictor.proj = LinearWeights{};

    // 6) Joiner
    if (!load_linear_exact(st, "joiner.encoder_proj", cfg.encoder_dim, cfg.joiner_dim, true, joiner.encoder_proj, consumed, error)) return false;
    if (!load_linear_exact(st, "joiner.decoder_proj", cfg.decoder_dim, cfg.joiner_dim, true, joiner.decoder_proj, consumed, error)) return false;
    if (!load_linear_exact(st, "joiner.output_linear", cfg.joiner_dim, cfg.vocab_size, true, joiner.output_linear, consumed, error)) return false;

    // 7) Verify ZERO unexpected unconsumed tensors (strict check + allow-list)
    for (const auto& kv : st.tensors()) {
        if (consumed.find(kv.first) != consumed.end()) {
            continue;
        }
        if (is_allowlisted_unused_tensor(kv.first)) {
            ++skipped_allowlist_count;
            continue;
        }
        error = "unexpected unconsumed tensor in safetensors: " + kv.first;
        return false;
    }

    loaded_tensor_count = consumed.size();
    return true;
}

TinyAsrWeights TinyAsrWeights::make_synthetic(const TinyAsrModelConfig& cfg, uint32_t seed) {
    TinyAsrWeights w;
    w.config = cfg;
    XorShift32 rng(seed);

    const int32_t c1 = 8;
    const int32_t c2 = 32;
    const int32_t c3 = std::max(8, cfg.subsampling_channels);
    w.subsampling.conv0 = make_conv2d(1, c1, 3, 3, 1, 1, 0, 1, 1, rng);
    w.subsampling.conv1 = make_conv2d(c1, c2, 3, 3, 2, 2, 0, 0, 1, rng);
    w.subsampling.conv2 = make_conv2d(c2, c3, 3, 3, 1, 2, 0, 0, 1, rng);

    w.subsampling.has_convnext = true;
    w.subsampling.convnext.depthwise_conv = make_conv2d(c3, c3, 7, 7, 1, 1, 3, 3, c3, rng);
    w.subsampling.convnext.pointwise_conv1 = make_conv2d(c3, c3 * 3, 1, 1, 1, 1, 0, 0, 1, rng);
    w.subsampling.convnext.pointwise_conv2 = make_conv2d(c3 * 3, c3, 1, 1, 1, 1, 0, 0, 1, rng);

    const int32_t out_width = (((cfg.num_mel_bins - 1) / 2) - 1) / 2;
    const int32_t first_dim = cfg.stages.empty() ? cfg.encoder_dim : cfg.stages[0].d_model;
    w.subsampling.out_proj = make_linear(c3 * std::max(1, out_width), first_dim, rng);
    w.subsampling.out_norm = make_bias_norm(first_dim);

    w.lang_embed.assign(static_cast<size_t>(std::max(1, cfg.num_lang_embeds) * first_dim), 0.0f);
    for (float& v : w.lang_embed) v = rng.next_f32(0.05f);

    w.stages.resize(cfg.stages.size());
    for (size_t s = 0; s < cfg.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        auto& sw = w.stages[s];
        sw.downsample_factor = sc.downsample_factor;
        const int32_t d = sc.d_model;
        const int32_t H = sc.num_heads;
        const int32_t qh = sc.query_head_dim;
        const int32_t vh = sc.value_head_dim;
        const int32_t ph = sc.pos_head_dim;
        const int32_t nla_hidden = std::max(H, (3 * d) / 4);
        const int32_t ff1_h = std::max(1, (sc.ff_dim * 3) / 4);
        const int32_t ff2_h = std::max(1, sc.ff_dim);
        const int32_t ff3_h = std::max(1, (sc.ff_dim * 5) / 4);

        if (sc.downsample_factor > 1) {
            sw.downsample_bias.assign(static_cast<size_t>(sc.downsample_factor), 0.0f);
            sw.out_combiner_bypass_scale.assign(static_cast<size_t>(d), 0.5f);
        }

        sw.layers.resize(static_cast<size_t>(sc.num_layers));
        for (int32_t l = 0; l < sc.num_layers; ++l) {
            auto& lw = sw.layers[static_cast<size_t>(l)];
            lw.ff1.in_proj = make_linear(d, ff1_h, rng);
            lw.ff1.out_proj = make_linear(ff1_h, d, rng);
            lw.ff2.in_proj = make_linear(d, ff2_h, rng);
            lw.ff2.out_proj = make_linear(ff2_h, d, rng);
            lw.ff3.in_proj = make_linear(d, ff3_h, rng);
            lw.ff3.out_proj = make_linear(ff3_h, d, rng);

            lw.self_attn_weights.in_proj = make_linear(d, H * (2 * qh + ph), rng);
            lw.self_attn_weights.linear_pos = make_linear(cfg.pos_dim, H * ph, rng, false);

            lw.nonlin_attention.in_proj = make_linear(d, 3 * nla_hidden, rng);
            lw.nonlin_attention.out_proj = make_linear(nla_hidden, d, rng);

            lw.self_attn1.in_proj = make_linear(d, H * vh, rng);
            lw.self_attn1.out_proj = make_linear(H * vh, d, rng);
            lw.self_attn2.in_proj = make_linear(d, H * vh, rng);
            lw.self_attn2.out_proj = make_linear(H * vh, d, rng);

            const int32_t ck = (sc.conv_kernel % 2 == 1) ? sc.conv_kernel : (sc.conv_kernel + 1);
            lw.conv_module1 = make_conv_module(d, ck, rng);
            lw.conv_module2 = make_conv_module(d, ck, rng);
            lw.norm = make_bias_norm(d);
            lw.bypass_scale.assign(static_cast<size_t>(d), sc.bypass_scale);
            lw.bypass_mid_scale.assign(static_cast<size_t>(d), sc.bypass_scale);
        }
    }

    w.downsample_output_bias.assign(static_cast<size_t>(std::max(1, cfg.output_downsample_factor)), 0.0f);

    w.predictor.vocab_size = cfg.vocab_size;
    w.predictor.decoder_dim = cfg.decoder_dim;
    w.predictor.context_size = cfg.context_size;
    const float emb_scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, cfg.decoder_dim)));
    w.predictor.embedding.resize(static_cast<size_t>(cfg.vocab_size * cfg.decoder_dim));
    for (float& v : w.predictor.embedding) v = rng.next_f32(emb_scale);

    const int32_t dec_groups = (cfg.decoder_dim % 4 == 0) ? (cfg.decoder_dim / 4) : 1;
    const int32_t dec_ipg = cfg.decoder_dim / dec_groups;
    w.predictor.conv.in_ch = cfg.decoder_dim;
    w.predictor.conv.out_ch = cfg.decoder_dim;
    w.predictor.conv.kernel = cfg.context_size;
    w.predictor.conv.groups = dec_groups;
    w.predictor.conv.weight.resize(static_cast<size_t>(cfg.decoder_dim * dec_ipg * cfg.context_size));
    const float conv_scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, dec_ipg * cfg.context_size)));
    for (float& v : w.predictor.conv.weight) v = rng.next_f32(conv_scale);
    w.predictor.conv.bias.clear();
    w.predictor.proj = LinearWeights{};

    w.joiner.encoder_proj = make_linear(cfg.encoder_dim, cfg.joiner_dim, rng);
    w.joiner.decoder_proj = make_linear(cfg.decoder_dim, cfg.joiner_dim, rng);
    w.joiner.output_linear = make_linear(cfg.joiner_dim, cfg.vocab_size, rng);

    std::vector<std::string> pieces;
    pieces.reserve(static_cast<size_t>(cfg.vocab_size));
    for (int32_t i = 0; i < cfg.vocab_size; ++i) {
        if (i == cfg.blank_id) pieces.push_back("<blk>");
        else pieces.push_back("tok" + std::to_string(i));
    }
    w.vocab.set_vocab(std::move(pieces), cfg.blank_id, -1);
    return w;
}

} // namespace strix::tinyasr
