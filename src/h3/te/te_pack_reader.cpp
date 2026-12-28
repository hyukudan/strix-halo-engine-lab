#include "strix/env_flags.hpp"
#include "h3/te/te_pack_reader.hpp"

#include "h3/te/te_sha256.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

namespace strix::h3::te {
namespace {

std::string shape_text(const std::vector<std::int64_t>& s) {
    std::string out = "[";
    for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
    return out + "]";
}

}  // namespace

std::size_t dtype_size(const std::string& dtype) {
    return static_cast<std::size_t>(weight::safetensors_dtype_bytes(dtype));
}

std::int64_t TensorInfo::elements() const {
    std::int64_t n = 1;
    for (const auto d : shape) n *= d;
    return n;
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
    auto status = weight::open_source(path, source_);
    if (!status) throw PackError("te pack: " + status.detail + " in " + path);

    weight::TensorIndex index;
    status = weight::index_safetensors(source_, index);
    if (!status) throw PackError("te pack: " + status.detail + " in " + path);
    for (const auto& tensor : index.tensors) {
        TensorInfo info;
        info.dtype = tensor.wire_dtype;
        info.shape.assign(tensor.extents.begin(), tensor.extents.end());
        info.begin = tensor.payload.range.offset;
        info.end = info.begin + tensor.payload.range.bytes;
        tensors_.emplace(tensor.name, std::move(info));
    }
}

const TensorInfo& SafetensorsFile::info(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw PackError("te pack: missing tensor " + name + " in " + path_);
    return it->second;
}

const TensorInfo& SafetensorsFile::expect(const std::string& name, const std::string& dtype,
                                          const std::vector<std::int64_t>& shape) const {
    const auto& t = info(name);
    if (t.dtype != dtype) throw PackError("te pack: " + name + " has dtype " + t.dtype + ", expected " + dtype);
    if (!shape.empty() && t.shape != shape)
        throw PackError("te pack: " + name + " has shape " + shape_text(t.shape) + ", expected " + shape_text(shape));
    return t;
}

void SafetensorsFile::read(const std::string& name, void* dst, std::size_t capacity) const {
    const auto& t = info(name);
    if (capacity != t.bytes()) throw PackError("te pack: read of " + name + " with a buffer of the wrong size");
    const auto status = source_->read({t.begin, t.bytes()}, {static_cast<weight::Byte*>(dst), capacity});
    if (!status) throw PackError("te pack: " + status.detail + " for " + name);
}

float SafetensorsFile::read_f32_scalar(const std::string& name) const {
    const auto& t = info(name);
    if (t.dtype != "F32" || t.bytes() != 4 || !(t.shape.empty() || t.shape == std::vector<std::int64_t>{1}))
        throw PackError("te pack: " + name + " is not an FP32 scalar");
    float v = 0;
    read(name, &v, sizeof v);
    return v;
}

namespace {

const serve::Json& field(const serve::Json& o, const char* k) {
    const auto* v = o.find(k);
    if (!v) throw PackError(std::string("te pack: te-pack.json misses \"") + k + "\"");
    return *v;
}
std::int64_t int_field(const serve::Json& o, const char* k) {
    const auto& v = field(o, k);
    if (!v.is_number()) throw PackError(std::string("te pack: te-pack.json \"") + k + "\" is not a number");
    return v.as_int();
}
double num_field(const serve::Json& o, const char* k) {
    const auto& v = field(o, k);
    if (!v.is_number()) throw PackError(std::string("te pack: te-pack.json \"") + k + "\" is not a number");
    return v.as_double();
}
bool hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (const char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

}  // namespace

PackManifest read_pack_manifest(const std::string& dir) {
    const std::string path = dir + "/te-pack.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) throw PackError("te pack: cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    if (text.empty() || text.size() > (16U << 20U)) throw PackError("te pack: bad size of " + path);
    serve::Json doc;
    try {
        doc = serve::parse_json_unique(text);  // duplicate keys / invalid UTF-8 rejected
    } catch (const std::exception& e) {
        throw PackError("te pack: te-pack.json: " + std::string(e.what()));
    }
    if (!doc.is_object()) throw PackError("te pack: te-pack.json is not an object");
    PackManifest m;
    m.json_sha256 = sha256_hex(text.data(), text.size());
    const auto& fmt = field(doc, "format");
    if (!fmt.is_string()) throw PackError("te pack: te-pack.json format");
    m.format = fmt.as_string();
    m.n_layers = int_field(doc, "n_layers");
    m.hidden = int_field(doc, "hidden");
    m.ffn = int_field(doc, "ffn");
    m.n_heads = int_field(doc, "n_heads");
    m.n_kv_heads = int_field(doc, "n_kv_heads");
    m.head_dim = int_field(doc, "head_dim");
    m.vocab = int_field(doc, "vocab");
    m.rms_eps = num_field(doc, "rms_eps");
    m.rope_theta = num_field(doc, "rope_theta");
    const auto& fn = field(doc, "final_norm");
    const auto& mi = field(doc, "mrope_interleaved");
    if (!fn.is_bool() || !mi.is_bool()) throw PackError("te pack: te-pack.json final_norm / mrope_interleaved");
    m.final_norm = fn.as_bool();
    m.mrope_interleaved = mi.as_bool();
    const auto& ms = field(doc, "mrope_sections");
    if (!ms.is_array()) throw PackError("te pack: te-pack.json mrope_sections");
    for (const auto& v : ms.as_array()) {
        if (!v.is_number()) throw PackError("te pack: te-pack.json mrope_sections");
        m.mrope_sections.push_back(v.as_int());
    }
    const auto& files = field(doc, "files");
    if (!files.is_object() || files.as_object().empty()) throw PackError("te pack: te-pack.json files");
    for (const auto& [name, e] : files.as_object()) {
        if (name.empty() || name.find('/') != std::string::npos || name.find('\\') != std::string::npos || name[0] == '.')
            throw PackError("te pack: te-pack.json file name " + name);
        PackFileEntry pe;
        const auto& b = field(e, "bytes");
        const auto& h = field(e, "sha256");
        if (!b.is_number() || b.as_int() <= 0 || !h.is_string() || !hex64(h.as_string()))
            throw PackError("te pack: te-pack.json entry " + name);
        pe.bytes = static_cast<std::uint64_t>(b.as_int());
        pe.sha256 = h.as_string();
        m.files.emplace(name, std::move(pe));
    }
    return m;
}

bool pack_hash_verification_enabled() {
    const char* v = strix::envcfg::lookup_unrecorded("STRIX_H3_TE_VERIFY");
    return !(v && v[0] == '0' && v[1] == '\0');
}

void verify_pack_files(const std::string& dir, const PackManifest& m, const std::vector<std::string>& names, bool hash,
                       unsigned threads) {
    for (const auto& n : names) {
        const auto it = m.files.find(n);
        if (it == m.files.end()) throw PackError("te pack: " + n + " is not listed in te-pack.json");
        std::ifstream f(dir + "/" + n, std::ios::binary | std::ios::ate);
        if (!f) throw PackError("te pack: cannot open " + dir + "/" + n);
        const auto size = static_cast<std::uint64_t>(f.tellg());
        if (size != it->second.bytes)
            throw PackError("te pack: " + n + " has " + std::to_string(size) + " bytes, te-pack.json says " +
                            std::to_string(it->second.bytes));
    }
    if (!hash) return;
    std::atomic<std::size_t> next{0};
    std::mutex mu;
    std::string error;
    const auto work = [&] {
        for (;;) {
            const std::size_t i = next++;
            if (i >= names.size()) return;
            std::string got;
            try {
                got = sha256_file_hex(dir + "/" + names[i]);
            } catch (const std::exception& e) {
                const std::lock_guard<std::mutex> g(mu);
                if (error.empty()) error = e.what();
                return;
            }
            if (got != m.files.at(names[i]).sha256) {
                const std::lock_guard<std::mutex> g(mu);
                if (error.empty()) error = names[i] + ": sha256 " + got + " does not match te-pack.json";
            }
        }
    };
    const unsigned nt = std::max(1U, std::min<unsigned>(threads, static_cast<unsigned>(names.size())));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    if (!error.empty()) throw PackError("te pack: " + error);
}

namespace {

bool ends_with_ci(const std::string& s, const char* suffix) {
    const std::size_t n = std::strlen(suffix);
    if (s.size() < n) return false;
    const std::size_t off = s.size() - n;
    for (std::size_t i = 0; i < n; ++i) {
        char a = s[off + i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (a != suffix[i]) return false;
    }
    return true;
}

std::string read_comfy_quant_format(const SafetensorsFile& f, const std::string& base) {
    const std::string key = base + ".comfy_quant";
    if (!f.has(key)) throw PackError("te comfy: missing quantization metadata tensor " + key);
    const auto raw = f.read_vector<std::uint8_t>(key, "U8", {});
    const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
    serve::Json doc;
    try {
        doc = serve::parse_json_unique(text);
    } catch (const std::exception& e) {
        throw PackError("te comfy: invalid JSON in " + key + ": " + e.what());
    }
    if (!doc.is_object()) throw PackError("te comfy: " + key + " is not a JSON object");
    const auto* fmt = doc.find("format");
    if (!fmt || !fmt->is_string()) throw PackError("te comfy: " + key + " missing string \"format\"");
    return fmt->as_string();
}

}  // namespace

bool is_comfy_single_file(const std::string& path) {
    if (!ends_with_ci(path, ".safetensors")) return false;
    std::error_code ec;
    return !std::filesystem::is_directory(path, ec);
}

std::string comfy_header_digest(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw PackError("te comfy: cannot open " + path);
    const auto file_bytes = static_cast<std::uint64_t>(f.tellg());
    if (file_bytes < 8) throw PackError("te comfy: truncated safetensors header in " + path);
    f.seekg(0, std::ios::beg);
    std::uint8_t len_buf[8]{};
    f.read(reinterpret_cast<char*>(len_buf), 8);
    if (!f) throw PackError("te comfy: failed reading header length from " + path);
    std::uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= static_cast<std::uint64_t>(len_buf[i]) << (8U * i);
    if (header_len == 0 || header_len > (64U << 20U) || header_len > file_bytes - 8)
        throw PackError("te comfy: invalid safetensors header length in " + path);
    std::string header(static_cast<std::size_t>(header_len), '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!f) throw PackError("te comfy: failed reading header JSON from " + path);
    Sha256 h;
    h.update(len_buf, sizeof(len_buf));
    h.update(header.data(), header.size());
    h.update(&file_bytes, sizeof(file_bytes));
    return h.finish_hex();
}

void unswizzle_bscale_128x4(const std::uint8_t* src, std::uint8_t* dst, std::int64_t rows, std::int64_t cols) {
    if (rows <= 0 || cols <= 0) throw PackError("te comfy: bscale dimensions must be positive");
    if (rows % 128 != 0 || cols % 4 != 0)
        throw PackError("te comfy: bscale shape [" + std::to_string(rows) + "," + std::to_string(cols) +
                        "] is not divisible by 128x4 tile size");
    const std::int64_t rb = rows / 128;
    const std::int64_t cb = cols / 4;
    for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t rb_i = r >> 7;
        const std::int64_t r4_i = (r >> 5) & 3;
        const std::int64_t r32_i = r & 31;
        std::uint8_t* out_row = dst + r * cols;
        const std::int64_t row_tile_base = rb_i * cb;
        const std::int64_t intra_row = (r32_i * 4 + r4_i) * 4;
        for (std::int64_t cb_i = 0; cb_i < cb; ++cb_i) {
            const std::uint8_t* in_tile = src + (row_tile_base + cb_i) * 512 + intra_row;
            std::memcpy(out_row + cb_i * 4, in_tile, 4);
        }
    }
}

void read_bscale_unswizzled(const SafetensorsFile& f, const std::string& name, std::int64_t rows, std::int64_t cols,
                            std::uint8_t* dst, std::size_t capacity) {
    const auto& t = f.info(name);
    if (t.dtype != "F8_E4M3" && t.dtype != "F8_E4M3FN" && t.dtype != "U8")
        throw PackError("te comfy: " + name + " has dtype " + t.dtype + ", expected F8_E4M3");
    const std::vector<std::int64_t> expected{rows, cols};
    if (t.shape != expected)
        throw PackError("te comfy: " + name + " has shape " + shape_text(t.shape) + ", expected " +
                        shape_text(expected));
    const std::size_t nbytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (capacity != nbytes)
        throw PackError("te comfy: read of " + name + " with a buffer of the wrong size");
    std::vector<std::uint8_t> swizzled(nbytes);
    f.read(name, swizzled.data(), nbytes);
    unswizzle_bscale_128x4(swizzled.data(), dst, rows, cols);
}

std::string comfy_linear_base(int layer, const std::string& short_name) {
    const std::string pre = "model.layers." + std::to_string(layer) + ".";
    if (short_name == "q") return pre + "self_attn.q_proj";
    if (short_name == "k") return pre + "self_attn.k_proj";
    if (short_name == "v") return pre + "self_attn.v_proj";
    if (short_name == "o") return pre + "self_attn.o_proj";
    if (short_name == "gate") return pre + "mlp.gate_proj";
    if (short_name == "up") return pre + "mlp.up_proj";
    if (short_name == "down") return pre + "mlp.down_proj";
    throw PackError("te comfy: unknown linear name " + short_name);
}

std::string comfy_vision_name(const std::string& pack_name) {
    if (pack_name.size() >= 2 && pack_name[0] == 'v' && pack_name[1] == '.')
        return "visual." + pack_name.substr(2);
    throw PackError("te comfy: expected vision tensor name starting with \"v.\", got " + pack_name);
}

PackManifest read_comfy_manifest(const SafetensorsFile& f) {
    const auto& emb = f.expect("model.embed_tokens.weight", "I8", {});
    if (emb.shape.size() != 2 || emb.shape[0] <= 0 || emb.shape[1] <= 0)
        throw PackError("te comfy: model.embed_tokens.weight must be 2D I8 [vocab, hidden]");
    const auto& emb_sc = f.expect("model.embed_tokens.weight_scale", "F32", {});
    if (emb_sc.elements() != emb.shape[0])
        throw PackError("te comfy: model.embed_tokens.weight_scale element count does not match vocab");
    const std::string emb_fmt = read_comfy_quant_format(f, "model.embed_tokens");
    if (emb_fmt != "int8_tensorwise")
        throw PackError("te comfy: model.embed_tokens format is \"" + emb_fmt + "\", expected \"int8_tensorwise\"");

    std::int64_t n_layers = 0;
    while (f.has("model.layers." + std::to_string(n_layers) + ".input_layernorm.weight")) ++n_layers;
    if (n_layers <= 0) throw PackError("te comfy: no model.layers.0.* tensors found in " + f.path());

    const auto& q_norm = f.expect("model.layers.0.self_attn.q_norm.weight", "BF16", {});
    if (q_norm.shape.size() != 1 || q_norm.shape[0] <= 0)
        throw PackError("te comfy: model.layers.0.self_attn.q_norm.weight must be 1D BF16");
    const std::int64_t head_dim = q_norm.shape[0];
    const auto& q_w = f.expect(comfy_linear_base(0, "q") + ".weight", "U8", {});
    const auto& k_w = f.expect(comfy_linear_base(0, "k") + ".weight", "U8", {});
    const auto& gate_w = f.expect(comfy_linear_base(0, "gate") + ".weight", "U8", {});
    if (q_w.shape.size() != 2 || k_w.shape.size() != 2 || gate_w.shape.size() != 2)
        throw PackError("te comfy: layer 0 linear weights must be 2D U8 (packed e2m1)");
    if (q_w.shape[0] % head_dim != 0 || k_w.shape[0] % head_dim != 0)
        throw PackError("te comfy: layer 0 q/k rows are not multiples of head_dim");

    for (const char* name : {"q", "k", "v", "o", "gate", "up", "down"}) {
        const std::string base = comfy_linear_base(0, name);
        const std::string fmt = read_comfy_quant_format(f, base);
        if (fmt != "nvfp4")
            throw PackError("te comfy: " + base + " format is \"" + fmt + "\", expected \"nvfp4\"");
        if (!f.has(base + ".weight_scale") || !f.has(base + ".weight_scale_2"))
            throw PackError("te comfy: " + base + " missing weight_scale or weight_scale_2");
    }
    if (!f.has(comfy_linear_base(0, "o") + ".pre_quant_scale") ||
        !f.has(comfy_linear_base(0, "down") + ".pre_quant_scale"))
        throw PackError("te comfy: layer 0 missing o_proj/down_proj pre_quant_scale");

    PackManifest m;
    m.format = "h3-te-comfy-nvfp4-1";
    m.n_layers = n_layers;
    m.hidden = emb.shape[1];
    m.vocab = emb.shape[0];
    m.ffn = gate_w.shape[0];
    m.head_dim = head_dim;
    m.n_heads = q_w.shape[0] / head_dim;
    m.n_kv_heads = k_w.shape[0] / head_dim;
    m.rms_eps = 1e-6;
    m.rope_theta = 5000000.0;
    m.final_norm = false;
    m.mrope_sections = {24, 20, 20};
    m.mrope_interleaved = true;
    m.json_sha256 = comfy_header_digest(f.path());
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(f.path(), ec);
    if (!ec) m.files.emplace(std::filesystem::path(f.path()).filename().string(), PackFileEntry{bytes, m.json_sha256});
    return m;
}

}  // namespace strix::h3::te
