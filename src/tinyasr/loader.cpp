#include "strix/tinyasr/loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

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
            // Subnormal half -> normalized float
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
            return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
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
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // preserve NaN
    }
    // Round-to-nearest-even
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
    if (shape.empty()) return 1;  // scalar tensor
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) return 0;
        n *= d;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Minimal dependency-free JSON parser for safetensors header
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

    bool parse_string(std::string& out, std::string& error) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') {
            error = "expected '\"' in JSON header";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) {
                    error = "truncated escape sequence in JSON header";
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
                        if (end_ - p_ < 4) {
                            error = "truncated \\u escape in JSON header";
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
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        error = "invalid escape character in JSON header";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        error = "unterminated string in JSON header";
        return false;
    }

    bool parse_uint64(uint64_t& out, std::string& error) {
        skip_ws();
        if (p_ >= end_ || (*p_ < '0' || *p_ > '9')) {
            error = "expected non-negative integer in JSON header";
            return false;
        }
        uint64_t val = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            uint64_t d = static_cast<uint64_t>(*p_ - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - d) / 10) {
                error = "integer overflow in JSON header";
                return false;
            }
            val = val * 10 + d;
            ++p_;
        }
        out = val;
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
        error = "unexpected token in JSON header";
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

} // namespace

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
// TinyASR INT4 pack / dequant
// ---------------------------------------------------------------------------

bool pack_int4(
    const float* src,
    const std::vector<int64_t>& shape,
    int32_t group_size,
    Int4QuantMode mode,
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
    out.mode = mode;
    out.packed.assign(static_cast<size_t>(rows * packed_cols), 0);
    out.scales.assign(static_cast<size_t>(rows * groups_per_row), 0.0f);
    if (mode == Int4QuantMode::Asymmetric) {
        out.zeros.assign(static_cast<size_t>(rows * groups_per_row), 0.0f);
    } else {
        out.zeros.clear();
    }

    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * cols;
        uint8_t* prow = out.packed.data() + r * packed_cols;
        float* sc_row = out.scales.data() + r * groups_per_row;
        float* z_row = mode == Int4QuantMode::Asymmetric ? (out.zeros.data() + r * groups_per_row) : nullptr;

        for (int64_t g = 0; g < groups_per_row; ++g) {
            const int64_t c0 = g * group_size;
            const int64_t c1 = std::min(cols, c0 + group_size);

            if (mode == Int4QuantMode::Symmetric) {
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
            } else {
                float min_v = srow[c0];
                float max_v = srow[c0];
                for (int64_t c = c0 + 1; c < c1; ++c) {
                    min_v = std::min(min_v, srow[c]);
                    max_v = std::max(max_v, srow[c]);
                }
                const float range = max_v - min_v;
                const float scale = range > 0.0f ? (range / 15.0f) : 0.0f;
                const float inv_scale = scale > 0.0f ? (1.0f / scale) : 0.0f;
                sc_row[g] = scale;
                z_row[g] = min_v;

                for (int64_t c = c0; c < c1; ++c) {
                    int32_t n = 0;
                    if (scale > 0.0f) {
                        n = static_cast<int32_t>(std::lrintf((srow[c] - min_v) * inv_scale));
                        n = std::clamp(n, 0, 15);
                    }
                    const uint8_t nibble = static_cast<uint8_t>(n);
                    const int64_t byte_idx = c >> 1;
                    if ((c & 1) == 0) {
                        prow[byte_idx] = static_cast<uint8_t>((prow[byte_idx] & 0xF0u) | (nibble & 0x0Fu));
                    } else {
                        prow[byte_idx] = static_cast<uint8_t>((prow[byte_idx] & 0x0Fu) | ((nibble & 0x0Fu) << 4));
                    }
                }
            }
        }
    }
    return true;
}

void dequant_int4_row(
    const uint8_t* packed_row,
    const float* scales_row,
    const float* zeros_row,
    int64_t cols,
    int32_t group_size,
    Int4QuantMode mode,
    float* out_row) noexcept {
    if (mode == Int4QuantMode::Symmetric) {
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t byte = packed_row[c >> 1];
            const uint8_t nibble = (c & 1) == 0 ? (byte & 0x0Fu) : (byte >> 4);
            const float q = static_cast<float>(static_cast<int32_t>(nibble) - 8);
            const float scale = scales_row[c / group_size];
            out_row[c] = q * scale;
        }
    } else {
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t byte = packed_row[c >> 1];
            const uint8_t nibble = (c & 1) == 0 ? (byte & 0x0Fu) : (byte >> 4);
            const int64_t g = c / group_size;
            const float scale = scales_row[g];
            const float zero = zeros_row ? zeros_row[g] : 0.0f;
            out_row[c] = zero + static_cast<float>(nibble) * scale;
        }
    }
}

bool dequant_int4_bytes(
    const uint8_t* packed,
    const float* scales,
    const float* zeros,
    int64_t rows,
    int64_t cols,
    int32_t group_size,
    Int4QuantMode mode,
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
        const float* z_row = zeros ? (zeros + r * groups_per_row) : nullptr;
        dequant_int4_row(
            packed + r * packed_cols,
            scales + r * groups_per_row,
            z_row,
            cols,
            group_size,
            mode,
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
    const float* zeros = (q.mode == Int4QuantMode::Asymmetric && !q.zeros.empty()) ? q.zeros.data() : nullptr;
    return dequant_int4_bytes(q.packed.data(), q.scales.data(), zeros, rows, cols, q.group_size, q.mode, out, error);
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
    blank_id_ = 0;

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
        piece_to_id_[kv.first] = kv.second;
        if (kv.first == "<blk>" || kv.first == "<blank>" || kv.first == "<epsilon>") {
            blank_id_ = kv.second;
        }
    }
    return true;
}

void TokenizerVocab::set_vocab(std::vector<std::string> pieces, int32_t blank_id) {
    id_to_piece_ = std::move(pieces);
    piece_to_id_.clear();
    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        piece_to_id_[id_to_piece_[i]] = static_cast<int32_t>(i);
    }
    blank_id_ = blank_id;
}

std::string TokenizerVocab::id_to_string(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) {
        return "";
    }
    return id_to_piece_[static_cast<size_t>(id)];
}

int32_t TokenizerVocab::string_to_id(const std::string& piece) const {
    auto it = piece_to_id_.find(piece);
    return it == piece_to_id_.end() ? -1 : it->second;
}

std::string TokenizerVocab::decode_ids(const std::vector<int32_t>& ids) const {
    std::string out;
    const std::string sp_mark = "\xE2\x96\x81"; // U+2581 '▁'
    for (int32_t id : ids) {
        if (id == blank_id_) continue;
        std::string piece = id_to_string(id);
        size_t pos = 0;
        while ((pos = piece.find(sp_mark, pos)) != std::string::npos) {
            piece.replace(pos, sp_mark.size(), " ");
            pos += 1;
        }
        out += piece;
    }
    // Trim leading/trailing spaces
    const size_t first = out.find_first_not_of(' ');
    if (first == std::string::npos) return "";
    const size_t last = out.find_last_not_of(' ');
    return out.substr(first, last - first + 1);
}

// ---------------------------------------------------------------------------
// TinyAsrWeights loader & synthetic builder
// ---------------------------------------------------------------------------

namespace {

bool load_tensor_maybe_int4(
    const SafetensorsFile& st,
    const std::string& key,
    std::vector<float>& out,
    std::string& error) {
    const TensorView* tv = st.find(key);
    if (!tv) {
        error = "missing weight tensor: " + key;
        return false;
    }
    const TensorView* scales_tv = st.find(key + ".scales");
    if (scales_tv && (tv->dtype == TensorDType::U8 || tv->dtype == TensorDType::I4_PACKED)) {
        std::vector<float> scales;
        if (!st.to_f32(*scales_tv, scales, error)) return false;
        std::vector<float> zeros;
        const TensorView* zeros_tv = st.find(key + ".zeros");
        Int4QuantMode mode = Int4QuantMode::Symmetric;
        if (zeros_tv) {
            if (!st.to_f32(*zeros_tv, zeros, error)) return false;
            mode = Int4QuantMode::Asymmetric;
        }
        if (tv->shape.size() < 2) {
            error = "INT4 tensor must have >= 2 dims: " + key;
            return false;
        }
        const int64_t cols = tv->shape.back() * 2;
        int64_t rows = 1;
        for (size_t i = 0; i + 1 < tv->shape.size(); ++i) rows *= tv->shape[i];
        const int64_t gpr = static_cast<int64_t>(scales.size()) / rows;
        const int32_t group_size = static_cast<int32_t>((cols + gpr - 1) / gpr);
        return dequant_int4_bytes(
            tv->data,
            scales.data(),
            zeros.empty() ? nullptr : zeros.data(),
            rows,
            cols,
            group_size,
            mode,
            out,
            error);
    }
    return st.to_f32(*tv, out, error);
}

bool load_linear(const SafetensorsFile& st, const std::string& prefix, LinearWeights& w, bool required, std::string& error) {
    const std::string wkey = prefix + ".weight";
    if (!st.contains(wkey)) {
        if (!required) return true;
        error = "missing linear weight: " + wkey;
        return false;
    }
    const TensorView* tv = st.find(wkey);
    if (tv->shape.size() != 2) {
        error = "linear weight must be 2D: " + wkey;
        return false;
    }
    w.out_dim = static_cast<int32_t>(tv->shape[0]);
    const bool is_int4 = st.contains(wkey + ".scales") && (tv->dtype == TensorDType::U8 || tv->dtype == TensorDType::I4_PACKED);
    w.in_dim = static_cast<int32_t>(is_int4 ? tv->shape[1] * 2 : tv->shape[1]);
    if (!load_tensor_maybe_int4(st, wkey, w.weight, error)) return false;

    const std::string bkey = prefix + ".bias";
    if (st.contains(bkey)) {
        if (!st.to_f32(bkey, w.bias, error)) return false;
    } else {
        w.bias.clear();
    }
    return true;
}

bool load_bias_norm(const SafetensorsFile& st, const std::string& prefix, BiasNormWeights& w, std::string& error) {
    if (!st.to_f32(prefix + ".bias", w.bias, error)) return false;
    const std::string ls_key = prefix + ".log_scale";
    if (st.contains(ls_key)) {
        std::vector<float> ls;
        if (!st.to_f32(ls_key, ls, error)) return false;
        w.log_scale = ls.empty() ? 0.0f : ls[0];
    } else {
        w.log_scale = 0.0f;
    }
    return true;
}

bool load_conv2d(const SafetensorsFile& st, const std::string& prefix, Conv2dWeights& w, int32_t sh, int32_t sw, int32_t ph, int32_t pw, std::string& error) {
    const std::string wkey = prefix + ".weight";
    const TensorView* tv = st.find(wkey);
    if (!tv || tv->shape.size() != 4) {
        error = "missing or non-4D conv2d weight: " + wkey;
        return false;
    }
    w.out_ch = static_cast<int32_t>(tv->shape[0]);
    w.in_ch = static_cast<int32_t>(tv->shape[1]);
    w.kh = static_cast<int32_t>(tv->shape[2]);
    w.kw = static_cast<int32_t>(tv->shape[3]);
    w.stride_h = sh;
    w.stride_w = sw;
    w.pad_h = ph;
    w.pad_w = pw;
    if (!st.to_f32(*tv, w.weight, error)) return false;
    if (st.contains(prefix + ".bias")) {
        if (!st.to_f32(prefix + ".bias", w.bias, error)) return false;
    } else {
        w.bias.clear();
    }
    return true;
}

bool load_conv1d(const SafetensorsFile& st, const std::string& prefix, Conv1dWeights& w, int32_t groups, std::string& error) {
    const std::string wkey = prefix + ".weight";
    const TensorView* tv = st.find(wkey);
    if (!tv || tv->shape.size() != 3) {
        error = "missing or non-3D conv1d weight: " + wkey;
        return false;
    }
    w.out_ch = static_cast<int32_t>(tv->shape[0]);
    w.kernel = static_cast<int32_t>(tv->shape[2]);
    w.groups = groups;
    w.in_ch = static_cast<int32_t>(tv->shape[1]) * groups;
    if (!st.to_f32(*tv, w.weight, error)) return false;
    if (st.contains(prefix + ".bias")) {
        if (!st.to_f32(prefix + ".bias", w.bias, error)) return false;
    } else {
        w.bias.clear();
    }
    return true;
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

Conv2dWeights make_conv2d(int32_t in_ch, int32_t out_ch, int32_t kh, int32_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw, XorShift32& rng) {
    Conv2dWeights w;
    w.in_ch = in_ch;
    w.out_ch = out_ch;
    w.kh = kh;
    w.kw = kw;
    w.stride_h = sh;
    w.stride_w = sw;
    w.pad_h = ph;
    w.pad_w = pw;
    const float scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, in_ch * kh * kw)));
    w.weight.resize(static_cast<size_t>(out_ch * in_ch * kh * kw));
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

} // namespace

bool TinyAsrWeights::load_from_safetensors(
    const SafetensorsFile& st,
    const TinyAsrModelConfig& cfg,
    std::string& error) {
    config = cfg;

    if (!load_conv2d(st, "encoder.subsampling.conv0", subsampling.conv0, 2, 2, 1, 1, error)) return false;
    if (!load_conv2d(st, "encoder.subsampling.conv1", subsampling.conv1, 2, 2, 1, 1, error)) return false;
    if (!load_conv2d(st, "encoder.subsampling.conv2", subsampling.conv2, 1, 1, 1, 1, error)) return false;
    if (!load_linear(st, "encoder.subsampling.out_proj", subsampling.out_proj, true, error)) return false;
    if (!load_bias_norm(st, "encoder.subsampling.out_norm", subsampling.out_norm, error)) return false;

    stages.resize(cfg.stages.size());
    for (size_t s = 0; s < cfg.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        auto& sw = stages[s];
        sw.downsample_factor = sc.downsample_factor;
        const std::string sp = "encoder.stages." + std::to_string(s);
        if (!load_linear(st, sp + ".in_proj", sw.in_proj, false, error)) return false;
        if (!load_linear(st, sp + ".out_proj", sw.out_proj, false, error)) return false;
        sw.layers.resize(static_cast<size_t>(sc.num_layers));
        for (int32_t l = 0; l < sc.num_layers; ++l) {
            auto& lw = sw.layers[static_cast<size_t>(l)];
            const std::string lp = sp + ".layers." + std::to_string(l);
            lw.bypass_scale = sc.bypass_scale;
            if (!load_bias_norm(st, lp + ".norm", lw.norm, error)) return false;
            if (!load_linear(st, lp + ".ff1.in_proj", lw.ff1_in, true, error)) return false;
            if (!load_linear(st, lp + ".ff1.out_proj", lw.ff1_out, true, error)) return false;
            if (!load_linear(st, lp + ".attn.q_proj", lw.attn_q_proj, true, error)) return false;
            if (!load_linear(st, lp + ".attn.k_proj", lw.attn_k_proj, true, error)) return false;
            if (!load_linear(st, lp + ".attn.v_proj", lw.attn_v_proj, true, error)) return false;
            if (!load_linear(st, lp + ".attn.pos_proj", lw.attn_pos_proj, true, error)) return false;
            if (!load_linear(st, lp + ".attn.out_proj", lw.attn_out_proj, true, error)) return false;
            if (!load_linear(st, lp + ".conv.in_proj", lw.conv_in_proj, true, error)) return false;
            if (!load_conv1d(st, lp + ".conv.depthwise", lw.conv_depthwise, sc.d_model, error)) return false;
            if (!load_linear(st, lp + ".conv.out_proj", lw.conv_out_proj, true, error)) return false;
            if (!load_linear(st, lp + ".ff2.in_proj", lw.ff2_in, true, error)) return false;
            if (!load_linear(st, lp + ".ff2.out_proj", lw.ff2_out, true, error)) return false;
            if (!load_bias_norm(st, lp + ".final_norm", lw.final_norm, error)) return false;
            if (st.contains(lp + ".bypass_scale")) {
                std::vector<float> bs;
                if (!st.to_f32(lp + ".bypass_scale", bs, error)) return false;
                if (!bs.empty()) lw.bypass_scale = bs[0];
            }
        }
    }

    if (!load_linear(st, "encoder.out_proj", encoder_out_proj, false, error)) return false;

    predictor.vocab_size = cfg.vocab_size;
    predictor.decoder_dim = cfg.decoder_dim;
    predictor.context_size = cfg.context_size;
    if (!load_tensor_maybe_int4(st, "decoder.embedding.weight", predictor.embedding, error)) return false;
    if (!load_conv1d(st, "decoder.conv", predictor.conv, cfg.decoder_dim, error)) return false;
    if (!load_linear(st, "decoder.proj", predictor.proj, false, error)) return false;

    if (!load_linear(st, "joiner.encoder_proj", joiner.encoder_proj, true, error)) return false;
    if (!load_linear(st, "joiner.decoder_proj", joiner.decoder_proj, true, error)) return false;
    if (!load_linear(st, "joiner.output_linear", joiner.output_linear, true, error)) return false;
    return true;
}

TinyAsrWeights TinyAsrWeights::make_synthetic(const TinyAsrModelConfig& cfg, uint32_t seed) {
    TinyAsrWeights w;
    w.config = cfg;
    XorShift32 rng(seed);

    const int32_t c_sub = cfg.subsampling_channels;
    w.subsampling.conv0 = make_conv2d(1, c_sub, 3, 3, 2, 2, 1, 1, rng);
    w.subsampling.conv1 = make_conv2d(c_sub, c_sub, 3, 3, 2, 2, 1, 1, rng);
    w.subsampling.conv2 = make_conv2d(c_sub, c_sub, 3, 3, 1, 1, 1, 1, rng);

    const int32_t f1 = (cfg.num_mel_bins + 2 * 1 - 3) / 2 + 1;
    const int32_t f2 = (f1 + 2 * 1 - 3) / 2 + 1;
    const int32_t sub_flat = c_sub * f2;
    const int32_t first_dim = cfg.stages.empty() ? cfg.encoder_dim : cfg.stages[0].d_model;
    w.subsampling.out_proj = make_linear(sub_flat, first_dim, rng);
    w.subsampling.out_norm = make_bias_norm(first_dim);

    int32_t cur_dim = first_dim;
    w.stages.resize(cfg.stages.size());
    for (size_t s = 0; s < cfg.stages.size(); ++s) {
        const auto& sc = cfg.stages[s];
        auto& sw = w.stages[s];
        sw.downsample_factor = sc.downsample_factor;
        if (cur_dim != sc.d_model) {
            sw.in_proj = make_linear(cur_dim, sc.d_model, rng);
        }
        sw.layers.resize(static_cast<size_t>(sc.num_layers));
        for (int32_t l = 0; l < sc.num_layers; ++l) {
            auto& lw = sw.layers[static_cast<size_t>(l)];
            lw.bypass_scale = sc.bypass_scale;
            lw.norm = make_bias_norm(sc.d_model);
            lw.ff1_in = make_linear(sc.d_model, sc.ff_dim, rng);
            lw.ff1_out = make_linear(sc.ff_dim, sc.d_model, rng);
            lw.attn_q_proj = make_linear(sc.d_model, sc.attn_dim, rng);
            lw.attn_k_proj = make_linear(sc.d_model, sc.attn_dim, rng);
            lw.attn_v_proj = make_linear(sc.d_model, sc.value_dim, rng);
            lw.attn_pos_proj = make_linear(sc.d_model, sc.num_heads * sc.pos_head_dim, rng);
            lw.attn_out_proj = make_linear(sc.value_dim, sc.d_model, rng);
            lw.conv_in_proj = make_linear(sc.d_model, 2 * sc.d_model, rng);
            lw.conv_depthwise = make_conv1d_dw(sc.d_model, sc.conv_kernel, rng);
            lw.conv_out_proj = make_linear(sc.d_model, sc.d_model, rng);
            lw.ff2_in = make_linear(sc.d_model, sc.ff_dim, rng);
            lw.ff2_out = make_linear(sc.ff_dim, sc.d_model, rng);
            lw.final_norm = make_bias_norm(sc.d_model);
        }
        cur_dim = sc.d_model;
    }

    if (cur_dim != cfg.encoder_dim) {
        w.encoder_out_proj = make_linear(cur_dim, cfg.encoder_dim, rng);
    }

    w.predictor.vocab_size = cfg.vocab_size;
    w.predictor.decoder_dim = cfg.decoder_dim;
    w.predictor.context_size = cfg.context_size;
    const float emb_scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, cfg.decoder_dim)));
    w.predictor.embedding.resize(static_cast<size_t>(cfg.vocab_size * cfg.decoder_dim));
    for (float& v : w.predictor.embedding) v = rng.next_f32(emb_scale);
    w.predictor.conv = make_conv1d_dw(cfg.decoder_dim, cfg.context_size, rng);
    w.predictor.proj = make_linear(cfg.decoder_dim, cfg.decoder_dim, rng);

    w.joiner.encoder_proj = make_linear(cfg.encoder_dim, cfg.joiner_dim, rng);
    w.joiner.decoder_proj = make_linear(cfg.decoder_dim, cfg.joiner_dim, rng);
    w.joiner.output_linear = make_linear(cfg.joiner_dim, cfg.vocab_size, rng);

    std::vector<std::string> pieces;
    pieces.reserve(static_cast<size_t>(cfg.vocab_size));
    for (int32_t i = 0; i < cfg.vocab_size; ++i) {
        if (i == cfg.blank_id) pieces.push_back("<blk>");
        else pieces.push_back("tok" + std::to_string(i));
    }
    w.vocab.set_vocab(std::move(pieces), cfg.blank_id);
    return w;
}

} // namespace strix::tinyasr
