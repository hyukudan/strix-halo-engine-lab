#include "h3/vae/vae_io.hpp"

#include "strix/serve/json.hpp"
#include "strix/weight/admission.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace strix::h3::vae {

namespace {
Json from_serve_json(const serve::Json& src) {
    Json out;
    switch (src.kind()) {
    case serve::Json::Kind::null:
        out.kind = Json::Null;
        break;
    case serve::Json::Kind::boolean:
        out.kind = Json::Bool;
        out.b = src.as_bool();
        break;
    case serve::Json::Kind::number:
        out.kind = Json::Num;
        out.num = src.as_double();
        break;
    case serve::Json::Kind::string:
        out.kind = Json::Str;
        out.str = src.as_string();
        break;
    case serve::Json::Kind::array:
        out.kind = Json::Arr;
        out.arr.reserve(src.as_array().size());
        for (const auto& item : src.as_array()) out.arr.push_back(from_serve_json(item));
        break;
    case serve::Json::Kind::object:
        out.kind = Json::Obj;
        for (const auto& [k, v] : src.as_object()) out.obj[k] = from_serve_json(v);
        break;
    }
    return out;
}
std::string dtype_norm(const std::string& d) {
    if (d == "F16" || d == "float16") return "f16";
    if (d == "F32" || d == "float32") return "f32";
    if (d == "BF16" || d == "bfloat16") return "bf16";
    return d;
}
}  // namespace

const Json* Json::find(const std::string& k) const {
    const auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
}
const Json& Json::operator[](const std::string& k) const {
    const Json* j = find(k);
    if (!j) throw std::runtime_error("json: missing key " + k);
    return *j;
}
Json Json::parse(const std::string& text) {
    return from_serve_json(serve::parse_json(text));
}

std::int64_t TensorInfo::numel() const {
    std::int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
bool file_exists(const std::string& path) { return std::ifstream(path, std::ios::binary).good(); }

namespace {
void pread_exact(const std::string& path, std::uint64_t offset, void* dst, std::uint64_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
#ifdef _WIN32
    const int seek = _fseeki64(f, static_cast<long long>(offset), SEEK_SET);
#else
    const int seek = fseeko(f, static_cast<off_t>(offset), SEEK_SET);
#endif
    const std::size_t got = seek == 0 ? std::fread(dst, 1, bytes, f) : 0;
    std::fclose(f);
    if (got != bytes) throw std::runtime_error("short read " + path);
}
}  // namespace

SafeTensors::SafeTensors(const std::string& path) {
    auto status = weight::open_source(path, source_);
    if (!status) throw std::runtime_error("safetensors: " + status.detail);

    weight::TensorIndex index;
    status = weight::index_safetensors(source_, index, {.allow_legacy_float_dtype_names = true});
    if (!status) throw std::runtime_error("safetensors: " + status.detail);

    const std::map<std::string, std::string> metadata(index.metadata.begin(), index.metadata.end());
    for (const auto& [key, value] : metadata) meta_ += key + "=" + value + "\n";
    for (const auto& tensor : index.tensors) {
        TensorInfo info;
        info.dtype = dtype_norm(tensor.wire_dtype);
        info.shape.assign(tensor.extents.begin(), tensor.extents.end());
        info.offset = tensor.payload.range.offset;
        info.bytes = tensor.payload.range.bytes;
        info.file = path;
        info_.emplace(tensor.name, std::move(info));
    }
}
const TensorInfo& SafeTensors::info(const std::string& name) const {
    const auto it = info_.find(name);
    if (it == info_.end()) throw std::runtime_error("safetensors: missing " + name);
    return it->second;
}
std::vector<std::uint8_t> SafeTensors::read(const std::string& name) const {
    const auto& t = info(name);
    std::vector<std::uint8_t> out(t.bytes);
    read_into(name, out.data(), out.size());
    return out;
}
void SafeTensors::read_into(const std::string& name, void* dst, std::uint64_t capacity) const {
    const auto& t = info(name);
    if (t.bytes > capacity) throw std::runtime_error("safetensors: buffer too small for " + name);
    const auto status = source_->read({t.offset, t.bytes},
                                      {static_cast<weight::Byte*>(dst), static_cast<std::size_t>(t.bytes)});
    if (!status) throw std::runtime_error("safetensors: " + status.detail);
}

Fixture::Fixture(const std::string& dir) : dir_(dir) {
    manifest_ = Json::parse(read_text(dir + "/manifest.json"));
    for (const auto& e : manifest_["tensors"].arr) {
        TensorInfo t;
        t.dtype = dtype_norm(e["dtype"].str);
        for (const auto& d : e["shape"].arr) t.shape.push_back(static_cast<std::int64_t>(d.num));
        t.bytes = static_cast<std::uint64_t>(e["bytes"].num);
        t.file = dir + "/" + e["file"].str;
        t.sha256 = e["sha256"].str;
        info_[e["name"].str] = t;
    }
}
const TensorInfo& Fixture::info(const std::string& name) const {
    const auto it = info_.find(name);
    if (it == info_.end()) throw std::runtime_error("fixture: missing " + name);
    return it->second;
}
std::vector<std::uint8_t> Fixture::raw(const std::string& name) const {
    const auto& t = info(name);
    std::vector<std::uint8_t> out(t.bytes);
    pread_exact(t.file, 0, out.data(), t.bytes);
    return out;
}
std::vector<std::uint16_t> Fixture::f16(const std::string& name) const {
    if (info(name).dtype != "f16") throw std::runtime_error("fixture: " + name + " is not f16");
    const auto r = raw(name);
    std::vector<std::uint16_t> out(r.size() / 2);
    std::memcpy(out.data(), r.data(), r.size());
    return out;
}
std::vector<float> Fixture::f32(const std::string& name) const {
    if (info(name).dtype != "f32") throw std::runtime_error("fixture: " + name + " is not f32");
    const auto r = raw(name);
    std::vector<float> out(r.size() / 4);
    std::memcpy(out.data(), r.data(), r.size());
    return out;
}

}  // namespace strix::h3::vae
