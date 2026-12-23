#pragma once

// Reader for h3fx v1 reference fixtures: <set>/manifest.json + one raw little-endian .bin per
// tensor (C order). Host only.
// dtypes: bf16 f16 f32 f64 i8 u8 i16 i32 i64 bool(u8). Each entry carries its sha256.
#include "core/sha256.hpp"
#include "strix/serve/json.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace strix::h3::fixture {

// ---------------------------------------------------------------- minimal JSON
struct Json;
using JsonArray = std::vector<Json>;
using JsonObject = std::vector<std::pair<std::string, Json>>;

struct Json {
    std::variant<std::nullptr_t, bool, double, std::string, std::shared_ptr<JsonArray>,
                 std::shared_ptr<JsonObject>>
        v;
    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_number() const { return std::holds_alternative<double>(v); }
    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<std::shared_ptr<JsonArray>>(v); }
    bool is_object() const { return std::holds_alternative<std::shared_ptr<JsonObject>>(v); }
    double num() const { return std::get<double>(v); }
    const std::string& str() const { return std::get<std::string>(v); }
    const JsonArray& arr() const { return *std::get<std::shared_ptr<JsonArray>>(v); }
    const JsonObject& obj() const { return *std::get<std::shared_ptr<JsonObject>>(v); }
    const Json* find(std::string_view key) const {
        if (!is_object()) return nullptr;
        for (const auto& [k, val] : obj())
            if (k == key) return &val;
        return nullptr;
    }
    const Json& at(std::string_view key) const {
        const Json* j = find(key);
        if (!j) throw std::runtime_error("fixture json: missing key " + std::string(key));
        return *j;
    }
};

namespace detail {
inline Json from_serve_json(const serve::Json& src) {
    Json out;
    switch (src.kind()) {
        case serve::Json::Kind::null:
            out.v = nullptr;
            break;
        case serve::Json::Kind::boolean:
            out.v = src.as_bool();
            break;
        case serve::Json::Kind::number:
            out.v = src.as_double();
            break;
        case serve::Json::Kind::string:
            out.v = src.as_string();
            break;
        case serve::Json::Kind::array: {
            auto a = std::make_shared<JsonArray>();
            a->reserve(src.as_array().size());
            for (const auto& item : src.as_array()) a->push_back(from_serve_json(item));
            out.v = std::move(a);
            break;
        }
        case serve::Json::Kind::object: {
            auto o = std::make_shared<JsonObject>();
            o->reserve(src.as_object().size());
            for (const auto& [k, val] : src.as_object()) o->emplace_back(k, from_serve_json(val));
            out.v = std::move(o);
            break;
        }
    }
    return out;
}
}  // namespace detail

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}
    Json parse() const {
        static constexpr serve::JsonAssetPolicy kPolicy{127U, "fixture json: invalid structure"};
        try {
            return detail::from_serve_json(serve::parse_json_asset(s_, kPolicy));
        } catch (const serve::JsonError& e) {
            throw std::runtime_error(std::string("fixture json: ") + e.what());
        }
    }

private:
    std::string_view s_;
};

using strix::core::sha256_hex;

// ---------------------------------------------------------------- dtypes
enum class DType { bf16, f16, f32, f64, i8, u8, i16, i32, i64, boolean };

inline DType parse_dtype(const std::string& s) {
    static const std::map<std::string, DType> m = {
        {"bf16", DType::bf16}, {"f16", DType::f16}, {"f32", DType::f32}, {"f64", DType::f64},
        {"i8", DType::i8},     {"u8", DType::u8},   {"i16", DType::i16}, {"i32", DType::i32},
        {"i64", DType::i64},   {"bool", DType::boolean}};
    auto it = m.find(s);
    if (it == m.end()) throw std::runtime_error("fixture: unknown dtype " + s);
    return it->second;
}

inline std::size_t dtype_size(DType d) {
    switch (d) {
        case DType::bf16: case DType::f16: case DType::i16: return 2;
        case DType::f32: case DType::i32: return 4;
        case DType::f64: case DType::i64: return 8;
        default: return 1;
    }
}

inline float bf16_to_f32(std::uint16_t b) { return std::bit_cast<float>(std::uint32_t(b) << 16); }

inline float f16_to_f32(std::uint16_t h) {
    std::uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF, out;
    if (e == 0) {
        if (m == 0) {
            out = s << 31;
        } else {
            int ee = -1;
            do { m <<= 1; ++ee; } while ((m & 0x400) == 0);
            out = (s << 31) | (std::uint32_t(127 - 15 - ee) << 23) | ((m & 0x3FF) << 13);
        }
    } else if (e == 31) {
        out = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        out = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    }
    return std::bit_cast<float>(out);
}

static_assert(std::endian::native == std::endian::little, "h3fx fixtures are little-endian");

// ---------------------------------------------------------------- manifest + tensors
struct TensorInfo {
    std::string name, file, sha256, desc;
    DType dtype = DType::f32;
    std::vector<std::int64_t> shape;
    std::uint64_t nbytes = 0;
    std::uint64_t numel() const {
        std::uint64_t n = 1;
        for (auto s : shape) n *= static_cast<std::uint64_t>(s);
        return n;
    }
};

struct Tensor {
    TensorInfo info;
    std::vector<std::uint8_t> bytes;
    template <class T> const T* data() const { return reinterpret_cast<const T*>(bytes.data()); }
    // any float/int dtype widened to float (bf16/f16 exact; i64/f64 may round)
    std::vector<float> to_f32() const {
        std::vector<float> o(info.numel());
        for (std::size_t i = 0; i < o.size(); ++i) {
            const std::uint8_t* p = bytes.data() + i * dtype_size(info.dtype);
            switch (info.dtype) {
                case DType::bf16: { std::uint16_t v; std::memcpy(&v, p, 2); o[i] = bf16_to_f32(v); break; }
                case DType::f16: { std::uint16_t v; std::memcpy(&v, p, 2); o[i] = f16_to_f32(v); break; }
                case DType::f32: std::memcpy(&o[i], p, 4); break;
                case DType::f64: { double v; std::memcpy(&v, p, 8); o[i] = static_cast<float>(v); break; }
                case DType::i8: o[i] = static_cast<float>(static_cast<std::int8_t>(*p)); break;
                case DType::u8: case DType::boolean: o[i] = static_cast<float>(*p); break;
                case DType::i16: { std::int16_t v; std::memcpy(&v, p, 2); o[i] = v; break; }
                case DType::i32: { std::int32_t v; std::memcpy(&v, p, 4); o[i] = static_cast<float>(v); break; }
                case DType::i64: { std::int64_t v; std::memcpy(&v, p, 8); o[i] = static_cast<float>(v); break; }
            }
        }
        return o;
    }
};

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("fixture: cannot open " + path);
    return std::string(std::istreambuf_iterator<char>(f), {});
}

class Manifest {
public:
    std::string dir, set_name;
    Json meta;
    std::vector<TensorInfo> tensors;

    static Manifest load(const std::string& set_dir) {
        Manifest m;
        m.dir = set_dir;
        Json root = JsonParser(read_file(set_dir + "/manifest.json")).parse();
        if (root.at("format").str() != "h3fx") throw std::runtime_error("fixture: not an h3fx manifest");
        if (root.at("version").num() != 1) throw std::runtime_error("fixture: unsupported version");
        m.set_name = root.at("set").str();
        if (const Json* md = root.find("meta")) m.meta = *md;
        for (const Json& e : root.at("tensors").arr()) {
            TensorInfo t;
            t.name = e.at("name").str();
            t.file = e.at("file").str();
            t.dtype = parse_dtype(e.at("dtype").str());
            for (const Json& s : e.at("shape").arr()) t.shape.push_back(static_cast<std::int64_t>(s.num()));
            t.nbytes = static_cast<std::uint64_t>(e.at("nbytes").num());
            t.sha256 = e.at("sha256").str();
            if (const Json* d = e.find("desc")) t.desc = d->str();
            if (t.nbytes != t.numel() * dtype_size(t.dtype))
                throw std::runtime_error("fixture: nbytes/shape mismatch for " + t.name);
            m.tensors.push_back(std::move(t));
        }
        return m;
    }

    const TensorInfo* find(std::string_view name) const {
        for (const auto& t : tensors)
            if (t.name == name) return &t;
        return nullptr;
    }

    Tensor read(std::string_view name, bool verify = true) const {
        const TensorInfo* ti = find(name);
        if (!ti) throw std::runtime_error("fixture: no tensor " + std::string(name));
        Tensor t;
        t.info = *ti;
        std::string raw = read_file(dir + "/" + ti->file);
        if (raw.size() != ti->nbytes) throw std::runtime_error("fixture: size mismatch for " + ti->name);
        t.bytes.assign(raw.begin(), raw.end());
        if (verify && sha256_hex(t.bytes.data(), t.bytes.size()) != ti->sha256)
            throw std::runtime_error("fixture: sha256 mismatch for " + ti->name);
        return t;
    }
};

}  // namespace strix::h3::fixture
