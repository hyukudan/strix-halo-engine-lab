#include "strix/cli/model_store.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <set>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strix::cli::model_store {
namespace {

namespace fs = std::filesystem;
namespace md = strix::model_description;

std::string env_str(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&value, &len, name) != 0 || !value) return {};
    std::string out(value);
    std::free(value);
    return out;
#else
    const char* value = strix::envcfg::lookup_unrecorded(name);
    return value ? std::string(value) : std::string();
#endif
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

bool eq_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

bool is_hex_lower_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

const md::Value::Table& require_table(const md::Value& v, const std::string& where) {
    const auto* t = std::get_if<md::Value::Table>(&v.data);
    if (!t) throw std::invalid_argument(where + " must be a table");
    return *t;
}

std::string get_string(const md::Value::Table& t, const char* key, const std::string& where, bool required = false) {
    const auto it = t.find(key);
    if (it == t.end()) {
        if (required) throw std::invalid_argument(where + ": missing required key '" + key + "'");
        return {};
    }
    const auto* s = std::get_if<std::string>(&it->second.data);
    if (!s) throw std::invalid_argument(where + ": '" + key + "' must be a string");
    return *s;
}

bool get_bool(const md::Value::Table& t, const char* key, const std::string& where, bool fallback) {
    const auto it = t.find(key);
    if (it == t.end()) return fallback;
    const auto* b = std::get_if<bool>(&it->second.data);
    if (!b) throw std::invalid_argument(where + ": '" + key + "' must be a boolean");
    return *b;
}

std::uint64_t get_u64(const md::Value::Table& t, const char* key, const std::string& where, std::uint64_t fallback = 0) {
    const auto it = t.find(key);
    if (it == t.end()) return fallback;
    const auto* n = std::get_if<std::int64_t>(&it->second.data);
    if (!n || *n < 0) throw std::invalid_argument(where + ": '" + key + "' must be a non-negative integer");
    return static_cast<std::uint64_t>(*n);
}

std::vector<std::string> get_string_array(const md::Value::Table& t, const char* key, const std::string& where) {
    std::vector<std::string> out;
    const auto it = t.find(key);
    if (it == t.end()) return out;
    const auto* arr = std::get_if<md::Value::Array>(&it->second.data);
    if (!arr) throw std::invalid_argument(where + ": '" + key + "' must be an array");
    for (const auto& item : *arr) {
        const auto* s = std::get_if<std::string>(&item.data);
        if (!s) throw std::invalid_argument(where + ": '" + key + "' must contain only strings");
        out.push_back(*s);
    }
    return out;
}

std::string default_hf_url(std::string_view repo, std::string_view revision, std::string_view remote_path) {
    if (repo.empty() || revision.empty() || remote_path.empty()) return {};
    std::string url = "https://huggingface.co/";
    url.append(repo);
    url.append("/resolve/");
    url.append(revision);
    url.push_back('/');
    url.append(remote_path);
    return url;
}

// Compact FIPS 180-4 SHA-256 implementation (zero external dependencies).
struct Sha256 {
    static constexpr std::array<std::uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    std::array<std::uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    std::array<unsigned char, 64> buf{};
    std::size_t buf_len = 0;
    std::uint64_t total_bits = 0;

    static constexpr std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const unsigned char* block) noexcept {
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const unsigned char* data, std::size_t len) noexcept {
        total_bits += static_cast<std::uint64_t>(len) * 8u;
        while (len > 0) {
            const std::size_t take = std::min(len, buf.size() - buf_len);
            std::copy_n(data, take, buf.data() + buf_len);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == buf.size()) {
                compress(buf.data());
                buf_len = 0;
            }
        }
    }

    std::string final_hex() noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::fill(buf.begin() + static_cast<std::ptrdiff_t>(buf_len), buf.end(), static_cast<unsigned char>(0));
            compress(buf.data());
            buf_len = 0;
        }
        std::fill(buf.begin() + static_cast<std::ptrdiff_t>(buf_len), buf.begin() + 56, static_cast<unsigned char>(0));
        for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<unsigned char>((total_bits >> ((7 - i) * 8)) & 0xffu);
        compress(buf.data());
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (std::uint32_t word : h) {
            for (int shift = 28; shift >= 0; shift -= 4) out.push_back(kHex[(word >> shift) & 0xfu]);
        }
        return out;
    }
};

StoreIO default_io() {
    StoreIO io;
    io.exists = [](const fs::path& p) {
        std::error_code ec;
        return fs::is_regular_file(p, ec);
    };
    io.file_size = [](const fs::path& p) -> std::optional<std::uint64_t> {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return std::nullopt;
        const auto sz = fs::file_size(p, ec);
        if (ec) return std::nullopt;
        return static_cast<std::uint64_t>(sz);
    };
    io.sha256_file = [](const fs::path& p) { return sha256_file_hex(p); };
    return io;
}

StoreIO effective_io(const StoreIO& user) {
    StoreIO fallback = default_io();
    StoreIO out;
    out.exists = user.exists ? user.exists : fallback.exists;
    out.file_size = user.file_size ? user.file_size : fallback.file_size;
    out.sha256_file = user.sha256_file ? user.sha256_file : fallback.sha256_file;
    return out;
}

bool is_dos_reserved_name(std::string_view component) noexcept {
    // Strip extension (DOS reserves e.g. AUX.txt, CON.foo, etc.)
    const auto dot = component.find('.');
    const std::string_view stem = (dot == std::string_view::npos) ? component : component.substr(0, dot);
    if (stem.empty()) return false;
    std::string upper;
    upper.reserve(stem.size());
    for (unsigned char c : stem) upper.push_back(static_cast<char>(std::toupper(c)));
    if (upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL") return true;
    if (upper.size() == 4 &&
        (upper.substr(0, 3) == "COM" || upper.substr(0, 3) == "LPT") &&
        upper[3] >= '1' && upper[3] <= '9') {
        return true;
    }
    return false;
}

bool has_profile(const CatalogEntry& entry, std::string_view profile) noexcept {
    if (profile.empty() || eq_icase(profile, entry.default_profile)) return true;
    for (const auto& f : entry.files) {
        for (const auto& p : f.profiles) {
            if (eq_icase(p, profile)) return true;
        }
    }
    return false;
}

bool has_required_model_file(const std::vector<const FileSpec*>& files) noexcept {
    for (const auto* f : files) {
        if (f->role == "model" && f->required) return true;
    }
    return false;
}

std::string resolve_active_profile(const CatalogEntry& entry, std::string_view profile) {
    return profile.empty() ? entry.default_profile : std::string(profile);
}

FileVerification verify_one(const FileSpec& spec, const fs::path& model_dir, const StoreIO& io) {
    FileVerification fv;
    fv.key = spec.key;
    fv.relative_path = spec.path;
    fv.full_path = model_dir / fs::path(spec.path);
    fv.expected_size = spec.size_bytes;
    fv.expected_sha256 = spec.sha256;

    if (!io.exists(fv.full_path)) {
        fv.state = VerifyState::missing;
        fv.message = "missing";
        return fv;
    }
    const auto sz = io.file_size(fv.full_path);
    if (!sz.has_value()) {
        fv.state = VerifyState::io_error;
        fv.message = "failed to stat file";
        return fv;
    }
    fv.actual_size = *sz;
    if (spec.size_bytes > 0 && fv.actual_size != spec.size_bytes) {
        fv.state = VerifyState::size_mismatch;
        fv.message = "size mismatch: expected " + std::to_string(spec.size_bytes) +
                     " bytes, got " + std::to_string(fv.actual_size);
        return fv;
    }
    if (spec.sha256.empty()) {
        fv.state = VerifyState::unverified;
        fv.message = "no pinned sha256 digest (verify against SHA256SUMS manifest)";
        return fv;
    }
    try {
        fv.actual_sha256 = to_lower_ascii(io.sha256_file(fv.full_path));
    } catch (const std::exception& err) {
        fv.state = VerifyState::io_error;
        fv.message = std::string("failed to hash file: ") + err.what();
        return fv;
    }
    if (fv.actual_sha256 != spec.sha256) {
        fv.state = VerifyState::hash_mismatch;
        fv.message = "sha256 mismatch: expected " + spec.sha256 + ", got " + fv.actual_sha256;
        return fv;
    }
    fv.state = VerifyState::ok;
    fv.message = "ok";
    return fv;
}

} // namespace

bool CatalogEntry::matches(std::string_view alias_or_name) const noexcept {
    if (eq_icase(id, alias_or_name) || eq_icase(name, alias_or_name)) return true;
    for (const auto& alias : aliases) {
        if (eq_icase(alias, alias_or_name)) return true;
    }
    return false;
}

std::vector<const FileSpec*> CatalogEntry::files_for_profile(std::string_view profile) const {
    const std::string_view active = profile.empty() ? std::string_view(default_profile) : profile;
    std::vector<const FileSpec*> out;
    for (const auto& f : files) {
        if (f.profiles.empty() ||
            std::any_of(f.profiles.begin(), f.profiles.end(), [&](const std::string& p) { return eq_icase(p, active); })) {
            out.push_back(&f);
        }
    }
    return out;
}

const CatalogEntry* Catalog::find(std::string_view alias_or_name) const noexcept {
    for (const auto& entry : entries) {
        if (entry.matches(alias_or_name)) return &entry;
    }
    return nullptr;
}

const fs::path* ResolveResult::path_for_role(std::string_view role) const noexcept {
    for (const auto& r : resolved) {
        if (r.role == role) return &r.full_path;
    }
    return nullptr;
}

fs::path resolve_store_dir(
    std::string_view strix_model_dir_env,
    std::string_view xdg_data_home_env,
    std::string_view local_app_data_env,
    std::string_view home_env,
    bool is_windows) {
    if (!strix_model_dir_env.empty()) return fs::path(strix_model_dir_env);
    if (is_windows) {
        if (!local_app_data_env.empty()) return fs::path(local_app_data_env) / "strix" / "models";
        if (!home_env.empty()) return fs::path(home_env) / "AppData" / "Local" / "strix" / "models";
        return {};
    }
    if (!xdg_data_home_env.empty()) return fs::path(xdg_data_home_env) / "strix" / "models";
    if (!home_env.empty()) return fs::path(home_env) / ".local" / "share" / "strix" / "models";
    return {};
}

fs::path default_store_dir() {
#ifdef _WIN32
    constexpr bool kWin = true;
    return resolve_store_dir(env_str("STRIX_MODEL_DIR"), {}, env_str("LOCALAPPDATA"), env_str("USERPROFILE"), kWin);
#else
    constexpr bool kWin = false;
    return resolve_store_dir(env_str("STRIX_MODEL_DIR"), env_str("XDG_DATA_HOME"), {}, env_str("HOME"), kWin);
#endif
}

std::string sha256_hex(std::string_view bytes) {
    Sha256 s;
    s.update(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
    return s.final_hex();
}

std::string sha256_file_hex(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file for sha256: " + path.string());
    Sha256 s;
    std::array<char, 65536> buf{};
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = in.gcount();
        if (got > 0) s.update(reinterpret_cast<const unsigned char*>(buf.data()), static_cast<std::size_t>(got));
    }
    if (in.bad()) throw std::runtime_error("I/O error reading file for sha256: " + path.string());
    return s.final_hex();
}

bool is_valid_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64) return false;
    return std::all_of(hex.begin(), hex.end(), is_hex_lower_char);
}

bool is_safe_model_id(std::string_view id) noexcept {
    if (id.empty()) return false;
    auto is_first = [](char c) noexcept {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    };
    auto is_rest = [&](char c) noexcept { return is_first(c) || c == '.'; };
    if (!is_first(id.front())) return false;
    if (id.back() == '.') return false;
    for (char c : id) {
        if (!is_rest(c)) return false;
    }
    if (is_dos_reserved_name(id)) return false;
    return true;
}

bool is_safe_relative_path(std::string_view rel) noexcept {
    if (rel.empty() || rel.front() == '/') return false;
    for (unsigned char c : rel) {
        if (c < 0x20u || c == 0x7fu || c == '\\' || c == ':') return false;
    }
    std::size_t start = 0;
    while (start <= rel.size()) {
        const auto slash = rel.find('/', start);
        const std::string_view part = (slash == std::string_view::npos)
                                          ? rel.substr(start)
                                          : rel.substr(start, slash - start);
        if (part.empty() || part == "." || part == "..") return false;
        if (part.back() == '.' || part.back() == ' ') return false;
        if (is_dos_reserved_name(part)) return false;
        if (slash == std::string_view::npos) break;
        start = slash + 1;
    }
    return true;
}

bool is_safe_download_url(std::string_view url) noexcept {
    std::string_view rest;
    if (url.starts_with("https://")) {
        rest = url.substr(8);
    } else if (url.starts_with("http://")) {
        rest = url.substr(7);
    } else {
        return false;
    }
    if (rest.empty()) return false;
    const char first = rest.front();
    if (first == '/' || first == '?' || first == '#' || first == '@' || first == ':') return false;
    for (unsigned char c : url) {
        if (c <= 0x20u || c >= 0x7fu) return false;
        switch (static_cast<char>(c)) {
            case ';':
            case '|':
            case '&':
            case '`':
            case '$':
            case '<':
            case '>':
            case '(':
            case ')':
            case '{':
            case '}':
            case '\'':
            case '"':
            case '\\':
            case '*':
            case '!':
            case '^':
            case '[':
            case ']':
                return false;
            default:
                break;
        }
    }
    return true;
}

Catalog parse_catalog(const md::ModelDescription& doc) {
    Catalog catalog;
    const auto* schema_val = doc.find("schema");
    const auto* schema_str = schema_val ? std::get_if<std::string>(&schema_val->data) : nullptr;
    if (!schema_str || *schema_str != "strix-catalog/v1") {
        throw std::invalid_argument("catalog: schema must be 'strix-catalog/v1'");
    }
    catalog.schema = *schema_str;

    const auto* models_val = doc.find("models");
    if (!models_val) throw std::invalid_argument("catalog: missing [models.*] tables");
    const std::string models_where = "models";
    const auto& models_table = require_table(*models_val, models_where);

    std::set<std::string> seen_aliases;
    for (const auto& [id, value] : models_table) {
        const std::string where = "catalog.models." + id;
        if (!is_safe_model_id(id)) {
            throw std::invalid_argument(where + ": invalid model id");
        }
        const auto& t = require_table(value, where);
        CatalogEntry entry;
        entry.id = id;
        entry.name = get_string(t, "name", where, true);
        entry.aliases = get_string_array(t, "aliases", where);
        entry.repo = get_string(t, "repo", where, false);
        entry.upstream = get_string(t, "upstream", where, false);
        entry.revision = get_string(t, "revision", where, false);
        if (const auto prof = get_string(t, "default_profile", where, false); !prof.empty()) entry.default_profile = prof;
        entry.description = get_string(t, "description", where, false);

        const std::string id_key = to_lower_ascii(entry.id);
        const std::string name_key = to_lower_ascii(entry.name);
        if (!seen_aliases.insert(id_key).second) {
            throw std::invalid_argument(where + ": duplicate model id/name '" + entry.id + "'");
        }
        if (name_key != id_key && !seen_aliases.insert(name_key).second) {
            throw std::invalid_argument(where + ": duplicate model name '" + entry.name + "'");
        }
        for (const auto& a : entry.aliases) {
            const auto key = to_lower_ascii(a);
            if (!seen_aliases.insert(key).second) {
                throw std::invalid_argument(where + ": duplicate alias '" + a + "'");
            }
        }

        const auto files_it = t.find("files");
        if (files_it != t.end()) {
            const std::string files_where = where + ".files";
            const auto& files_table = require_table(files_it->second, files_where);
            for (const auto& [fkey, fval] : files_table) {
                const std::string fwhere = where + ".files." + fkey;
                const auto& ft = require_table(fval, fwhere);
                FileSpec spec;
                spec.key = fkey;
                spec.path = get_string(ft, "path", fwhere, true);
                if (!is_safe_relative_path(spec.path)) {
                    throw std::invalid_argument(fwhere + ": unsafe file path '" + spec.path + "'");
                }
                spec.role = get_string(ft, "role", fwhere, false);
                if (spec.role.empty()) spec.role = "sidecar";
                spec.repo = get_string(ft, "repo", fwhere, false);
                if (spec.repo.empty()) spec.repo = entry.repo;
                spec.revision = get_string(ft, "revision", fwhere, false);
                if (spec.revision.empty()) spec.revision = entry.revision;
                spec.remote_path = get_string(ft, "remote_path", fwhere, false);
                if (spec.remote_path.empty()) spec.remote_path = spec.path;
                spec.url = get_string(ft, "url", fwhere, false);
                if (spec.url.empty()) spec.url = default_hf_url(spec.repo, spec.revision, spec.remote_path);
                spec.sha256 = to_lower_ascii(get_string(ft, "sha256", fwhere, false));
                if (!spec.sha256.empty() && !is_valid_sha256_hex(spec.sha256)) {
                    throw std::invalid_argument(fwhere + ": invalid sha256 digest '" + spec.sha256 + "'");
                }
                spec.size_bytes = get_u64(ft, "size_bytes", fwhere, 0);
                spec.required = get_bool(ft, "required", fwhere, true);
                spec.profiles = get_string_array(ft, "profiles", fwhere);
                entry.files.push_back(std::move(spec));
            }
        }
        catalog.entries.push_back(std::move(entry));
    }
    return catalog;
}

Catalog load_catalog(const fs::path& path) {
    return parse_catalog(md::load(path.string()));
}

ResolveResult resolve_alias(
    const Catalog& catalog,
    std::string_view alias_or_name,
    const fs::path& store_dir,
    std::string_view profile) {
    ResolveResult result;
    if (store_dir.empty()) {
        result.error = "model store directory is empty; set STRIX_MODEL_DIR or HOME/LOCALAPPDATA";
        return result;
    }
    const auto* entry = catalog.find(alias_or_name);
    if (!entry) {
        result.error = "unknown model alias '" + std::string(alias_or_name) + "'";
        return result;
    }
    result.model_id = entry->id;
    result.model_name = entry->name;
    result.profile = resolve_active_profile(*entry, profile);
    result.model_dir = store_dir / entry->id;

    if (!has_profile(*entry, profile)) {
        result.error = "unknown profile '" + result.profile + "' for model '" + entry->name + "'";
        return result;
    }

    const auto selected = entry->files_for_profile(result.profile);
    if (selected.empty() || !has_required_model_file(selected)) {
        result.error = "model '" + entry->name + "' profile '" + result.profile + "' has no pinned required model file in catalog";
        return result;
    }

    std::error_code ec;
    for (const FileSpec* spec : selected) {
        const fs::path full = result.model_dir / fs::path(spec->path);
        const bool exists = fs::is_regular_file(full, ec);
        if (exists) {
            result.resolved.push_back(ResolvedFile{spec->key, spec->role, spec->path, full, spec->required});
        } else if (spec->required) {
            result.missing_files.push_back(spec->path);
        }
    }

    if (!result.missing_files.empty()) {
        result.error = "model '" + entry->name + "' is incomplete in " + result.model_dir.string() +
                       "; missing " + std::to_string(result.missing_files.size()) + " file(s)";
        return result;
    }
    result.ok = true;
    return result;
}

PullPlan build_pull_plan(
    const CatalogEntry& entry,
    const fs::path& store_dir,
    std::string_view profile,
    const StoreIO& user_io) {
    const StoreIO io = effective_io(user_io);
    PullPlan plan;
    plan.model_id = entry.id;
    plan.model_name = entry.name;
    plan.profile = resolve_active_profile(entry, profile);
    if (store_dir.empty()) {
        plan.error = "model store directory is empty; set STRIX_MODEL_DIR or HOME/LOCALAPPDATA";
        return plan;
    }
    plan.model_dir = store_dir / entry.id;

    if (!has_profile(entry, profile)) {
        plan.error = "unknown profile '" + plan.profile + "' for model '" + entry.name + "'";
        return plan;
    }
    const auto selected = entry.files_for_profile(plan.profile);
    if (selected.empty() || !has_required_model_file(selected)) {
        plan.error = "model '" + entry.name + "' profile '" + plan.profile + "' has no pinned required model file in catalog";
        return plan;
    }

    std::size_t order = 0;
    bool all_verified = true;
    for (const FileSpec* spec : selected) {
        const auto check = verify_one(*spec, plan.model_dir, io);
        PullStep step;
        step.order = order++;
        step.key = spec->key;
        step.role = spec->role;
        step.url = spec->url;
        step.dest_path = check.full_path;
        step.part_path = fs::path(check.full_path.string() + ".part");
        step.expected_size = spec->size_bytes;
        step.expected_sha256 = spec->sha256;
        if (io.exists(step.part_path)) {
            if (const auto psz = io.file_size(step.part_path); psz.has_value()) {
                step.existing_part_bytes = *psz;
            }
        }
        plan.total_expected_bytes += spec->size_bytes;

        if (check.state == VerifyState::ok) {
            step.action = PullAction::skip_verified;
            step.reason = "already verified";
        } else if (check.state == VerifyState::missing) {
            step.action = PullAction::download;
            step.reason = step.existing_part_bytes > 0 ? "resume partial download" : "file missing";
            all_verified = false;
            plan.download_bytes += spec->size_bytes > step.existing_part_bytes
                                     ? spec->size_bytes - step.existing_part_bytes
                                     : spec->size_bytes;
        } else if (check.state == VerifyState::unverified) {
            step.action = PullAction::verify_manifest;
            step.reason = check.message;
            all_verified = false;
        } else {
            step.action = PullAction::redownload_corrupt;
            step.reason = check.message;
            all_verified = false;
            plan.download_bytes += spec->size_bytes;
        }
        plan.steps.push_back(std::move(step));
    }
    plan.already_complete = all_verified;
    return plan;
}

namespace {

#if defined(_WIN32)
std::wstring quote_win32_arg(std::wstring_view arg) {
    std::wstring result(1, L'"');
    std::size_t slashes = 0;
    for (const wchar_t ch : arg) {
        if (ch == L'\\') {
            ++slashes;
            continue;
        }
        result.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        result.push_back(ch);
    }
    result.append(2 * slashes, L'\\');
    result.push_back(L'"');
    return result;
}

bool utf8_to_wide(std::string_view input, std::wstring& out) {
    if (input.empty()) {
        out.clear();
        return true;
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (needed <= 0) return false;
    out.resize(static_cast<std::size_t>(needed));
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, input.data(), static_cast<int>(input.size()), out.data(), needed);
    return written == needed;
}

bool find_curl_executable(std::wstring& out_path) {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = SearchPathW(nullptr, L"curl.exe", nullptr, static_cast<DWORD>(buf.size()), buf.data(), nullptr);
        if (len == 0) return false;
        if (len < buf.size()) {
            buf.resize(len);
            out_path = std::move(buf);
            return true;
        }
        buf.resize(static_cast<std::size_t>(len) + 1);
    }
}
#endif

bool atomic_replace_file(const fs::path& src, const fs::path& dst, std::string& error) {
#if defined(_WIN32)
    if (!MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = GetLastError();
        error = "failed to promote '" + src.string() + "' to '" + dst.string() +
                "' (Win32 error " + std::to_string(err) + ")";
        return false;
    }
    return true;
#else
    std::error_code ec;
    fs::rename(src, dst, ec);
    if (ec) {
        error = "failed to promote '" + src.string() + "' to '" + dst.string() + "': " + ec.message();
        return false;
    }
    return true;
#endif
}

bool verify_part_file(
    const PullStep& step,
    std::uint64_t& out_size,
    std::string& out_sha256,
    std::string& out_error) {
    std::error_code ec;
    if (!fs::is_regular_file(step.part_path, ec)) {
        out_error = "downloaded partial file missing: " + step.part_path.string();
        return false;
    }
    const auto sz = fs::file_size(step.part_path, ec);
    if (ec) {
        out_error = "failed to stat partial file '" + step.part_path.string() + "': " + ec.message();
        return false;
    }
    out_size = static_cast<std::uint64_t>(sz);
    if (step.expected_size > 0 && out_size != step.expected_size) {
        out_error = "size mismatch for '" + step.key + "': expected " + std::to_string(step.expected_size) +
                    " bytes, got " + std::to_string(out_size);
        return false;
    }
    if (!step.expected_sha256.empty()) {
        try {
            out_sha256 = to_lower_ascii(sha256_file_hex(step.part_path));
        } catch (const std::exception& err) {
            out_error = "failed to hash partial file for '" + step.key + "': " + err.what();
            return false;
        }
        if (out_sha256 != step.expected_sha256) {
            out_error = "sha256 mismatch for '" + step.key + "': expected " + step.expected_sha256 +
                        ", got " + out_sha256;
            return false;
        }
    }
    return true;
}

} // namespace

DownloadResult download_with_curl(const DownloadRequest& req) {
    DownloadResult res;
    if (!is_safe_download_url(req.url)) {
        res.error = "refusing unsafe download URL: '" + req.url + "'";
        return res;
    }
    if (req.part_path.empty()) {
        res.error = "download destination part_path is empty";
        return res;
    }
#if defined(_WIN32)
    std::wstring curl_path;
    if (!find_curl_executable(curl_path)) {
        res.backend_unavailable = true;
        res.error = "curl.exe not found on PATH; install curl or fetch the model files manually (see 'strix pull <model> --plan')";
        return res;
    }
    std::wstring wurl;
    if (!utf8_to_wide(req.url, wurl)) {
        res.error = "download URL is not valid UTF-8";
        return res;
    }
    std::vector<std::wstring> args = {
        L"--fail",
        L"--location",
        L"--silent",
        L"--show-error",
    };
    if (req.resume_offset > 0) {
        args.push_back(L"--continue-at");
        args.push_back(L"-");
    }
    args.push_back(L"--output");
    args.push_back(req.part_path.wstring());
    args.push_back(L"--");
    args.push_back(wurl);

    std::wstring cmdline = quote_win32_arg(curl_path);
    for (const auto& a : args) {
        cmdline.push_back(L' ');
        cmdline.append(quote_win32_arg(a));
    }
    cmdline.push_back(L'\0');

    STARTUPINFOW startup{};
    startup.cb = static_cast<DWORD>(sizeof(startup));
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(
            curl_path.c_str(), cmdline.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &child)) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            res.backend_unavailable = true;
            res.error = "curl.exe not found on PATH; install curl or fetch the model files manually (see 'strix pull <model> --plan')";
        } else {
            res.error = "failed to launch curl.exe (Win32 error " + std::to_string(err) + ")";
        }
        return res;
    }
    CloseHandle(child.hThread);
    DWORD code = 0;
    const bool waited = WaitForSingleObject(child.hProcess, INFINITE) == WAIT_OBJECT_0 &&
                        GetExitCodeProcess(child.hProcess, &code);
    const DWORD wait_err = waited ? 0 : GetLastError();
    CloseHandle(child.hProcess);
    if (!waited) {
        res.error = "failed waiting for curl.exe (Win32 error " + std::to_string(wait_err) + ")";
        return res;
    }
    res.exit_code = static_cast<int>(code);
    if (code == 0) {
        res.ok = true;
    } else {
        res.error = "curl.exe failed with exit code " + std::to_string(code) + " for " + req.url;
    }
    return res;
#else
    int err_pipe[2] = {-1, -1};
    if (pipe(err_pipe) != 0) {
        res.error = std::string("failed to create pipe for curl: ") + std::strerror(errno);
        return res;
    }
    (void)fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);

    std::vector<std::string> storage = {
        "curl",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
    };
    if (req.resume_offset > 0) {
        storage.push_back("--continue-at");
        storage.push_back("-");
    }
    storage.push_back("--output");
    storage.push_back(req.part_path.string());
    storage.push_back("--");
    storage.push_back(req.url);

    std::vector<char*> argv;
    argv.reserve(storage.size() + 1);
    for (auto& s : storage) argv.push_back(s.data());
    argv.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) {
        const int err = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        res.error = std::string("failed to fork for curl: ") + std::strerror(err);
        return res;
    }
    if (pid == 0) {
        close(err_pipe[0]);
        execvp("curl", argv.data());
        const int err = errno;
        const auto ignored = write(err_pipe[1], &err, sizeof(err));
        (void)ignored;
        close(err_pipe[1]);
        _exit(127);
    }

    close(err_pipe[1]);
    int child_errno = 0;
    ssize_t nread = 0;
    do {
        nread = read(err_pipe[0], &child_errno, sizeof(child_errno));
    } while (nread < 0 && errno == EINTR);
    close(err_pipe[0]);

    int status = 0;
    pid_t waited = -1;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);

    if (nread == static_cast<ssize_t>(sizeof(child_errno)) && child_errno != 0) {
        if (child_errno == ENOENT || child_errno == EACCES) {
            res.backend_unavailable = true;
            res.error = "curl not found on PATH; install curl or fetch the model files manually (see 'strix pull <model> --plan')";
        } else {
            res.error = std::string("failed to launch curl: ") + std::strerror(child_errno);
        }
        return res;
    }
    if (waited < 0) {
        res.error = std::string("failed waiting for curl: ") + std::strerror(errno);
        return res;
    }
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
        if (res.exit_code == 0) {
            res.ok = true;
        } else {
            res.error = "curl failed with exit code " + std::to_string(res.exit_code) + " for " + req.url;
        }
        return res;
    }
    if (WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
        res.error = "curl terminated by signal " + std::to_string(WTERMSIG(status)) + " for " + req.url;
        return res;
    }
    res.error = "curl ended abnormally for " + req.url;
    return res;
#endif
}

PullExecutionResult execute_pull_plan(const PullPlan& plan, const DownloadFn& user_downloader) {
    PullExecutionResult result;
    if (!plan.error.empty()) {
        result.status = "failed";
        result.error = plan.error;
        return result;
    }
    if (plan.already_complete) {
        result.ok = true;
        result.already_complete = true;
        result.status = "already_complete";
        for (const auto& step : plan.steps) {
            PullStepResult sr;
            sr.order = step.order;
            sr.key = step.key;
            sr.action = step.action;
            sr.status = PullStepStatus::skipped_verified;
            sr.dest_path = step.dest_path;
            sr.final_bytes = step.expected_size;
            sr.actual_sha256 = step.expected_sha256;
            result.steps.push_back(std::move(sr));
        }
        return result;
    }

    const DownloadFn dl = user_downloader ? user_downloader : DownloadFn(download_with_curl);

    for (const auto& step : plan.steps) {
        PullStepResult sr;
        sr.order = step.order;
        sr.key = step.key;
        sr.action = step.action;
        sr.dest_path = step.dest_path;

        if (step.action == PullAction::skip_verified) {
            sr.status = PullStepStatus::skipped_verified;
            sr.final_bytes = step.expected_size;
            sr.actual_sha256 = step.expected_sha256;
            result.steps.push_back(std::move(sr));
            continue;
        }

        if (step.action == PullAction::verify_manifest) {
            sr.status = PullStepStatus::failed;
            sr.error = "cannot verify '" + step.key + "': no pinned sha256 digest in catalog";
            result.status = "failed";
            result.error = sr.error;
            result.steps.push_back(std::move(sr));
            return result;
        }

        if (!is_safe_download_url(step.url)) {
            sr.status = PullStepStatus::failed;
            sr.error = "unsafe or invalid download URL for '" + step.key + "': '" + step.url + "'";
            result.status = "failed";
            result.error = sr.error;
            result.steps.push_back(std::move(sr));
            return result;
        }

        std::error_code ec;
        if (!step.dest_path.parent_path().empty()) {
            fs::create_directories(step.dest_path.parent_path(), ec);
            if (ec) {
                sr.status = PullStepStatus::failed;
                sr.error = "failed to create directory '" + step.dest_path.parent_path().string() + "': " + ec.message();
                result.status = "failed";
                result.error = sr.error;
                result.steps.push_back(std::move(sr));
                return result;
            }
        }

        std::uint64_t resume_offset = 0;
        bool already_staged_valid = false;
        if (step.action == PullAction::redownload_corrupt) {
            fs::remove(step.part_path, ec);
            ec.clear();
        } else if (fs::is_regular_file(step.part_path, ec)) {
            const auto psz = fs::file_size(step.part_path, ec);
            if (!ec) {
                const auto part_bytes = static_cast<std::uint64_t>(psz);
                if (step.expected_size > 0 && part_bytes > step.expected_size) {
                    // Oversized stale .part file; restart cleanly.
                    fs::remove(step.part_path, ec);
                    ec.clear();
                } else if (step.expected_size > 0 && part_bytes == step.expected_size) {
                    // Already has expected byte count; verify before issuing a range request.
                    std::uint64_t verified_size = 0;
                    std::string verified_sha;
                    std::string verify_err;
                    if (verify_part_file(step, verified_size, verified_sha, verify_err)) {
                        already_staged_valid = true;
                        sr.resumed_from_bytes = part_bytes;
                        sr.final_bytes = verified_size;
                        sr.actual_sha256 = std::move(verified_sha);
                    } else {
                        fs::remove(step.part_path, ec);
                        ec.clear();
                    }
                } else {
                    resume_offset = part_bytes;
                }
            }
        }

        if (!already_staged_valid) {
            sr.resumed_from_bytes = resume_offset;
            const DownloadRequest req{step.url, step.part_path, resume_offset, step.expected_size};
            const DownloadResult dl_res = dl(req);
            if (!dl_res.ok) {
                sr.status = PullStepStatus::failed;
                sr.error = dl_res.error.empty() ? ("download failed for '" + step.key + "'") : dl_res.error;
                result.backend_unavailable = dl_res.backend_unavailable;
                result.status = dl_res.backend_unavailable ? "download_backend_unavailable" : "failed";
                result.error = sr.error;
                result.steps.push_back(std::move(sr));
                return result;
            }

            std::uint64_t verified_size = 0;
            std::string verified_sha;
            std::string verify_err;
            if (!verify_part_file(step, verified_size, verified_sha, verify_err)) {
                // Corrupt or mismatched download: remove .part and refuse to touch dest_path.
                fs::remove(step.part_path, ec);
                sr.status = PullStepStatus::failed;
                sr.error = std::move(verify_err);
                result.status = "failed";
                result.error = sr.error;
                result.steps.push_back(std::move(sr));
                return result;
            }
            sr.final_bytes = verified_size;
            sr.actual_sha256 = std::move(verified_sha);
        }

        std::string promote_err;
        if (!atomic_replace_file(step.part_path, step.dest_path, promote_err)) {
            sr.status = PullStepStatus::failed;
            sr.error = std::move(promote_err);
            result.status = "failed";
            result.error = sr.error;
            result.steps.push_back(std::move(sr));
            return result;
        }

        sr.status = PullStepStatus::downloaded;
        result.steps.push_back(std::move(sr));
    }

    result.ok = true;
    result.already_complete = false;
    result.status = "completed";
    return result;
}

ModelVerification verify_model(
    const CatalogEntry& entry,
    const fs::path& store_dir,
    std::string_view profile,
    const StoreIO& user_io) {
    const StoreIO io = effective_io(user_io);
    ModelVerification mv;
    mv.model_id = entry.id;
    mv.model_name = entry.name;
    if (store_dir.empty()) {
        mv.error = "model store directory is empty; set STRIX_MODEL_DIR or HOME/LOCALAPPDATA";
        return mv;
    }
    mv.model_dir = store_dir / entry.id;
    const std::string active = resolve_active_profile(entry, profile);
    if (!has_profile(entry, profile)) {
        mv.error = "unknown profile '" + active + "' for model '" + entry.name + "'";
        return mv;
    }
    const auto selected = entry.files_for_profile(active);
    if (selected.empty() || !has_required_model_file(selected)) {
        mv.error = "model '" + entry.name + "' profile '" + active + "' has no pinned required model file in catalog";
        return mv;
    }
    mv.ok = true;
    for (const FileSpec* spec : selected) {
        auto fv = verify_one(*spec, mv.model_dir, io);
        if (fv.state != VerifyState::ok && spec->required) mv.ok = false;
        mv.files.push_back(std::move(fv));
    }
    return mv;
}

std::vector<InstalledModel> list_installed(const fs::path& store_dir, const Catalog* catalog) {
    std::vector<InstalledModel> out;
    std::error_code ec;
    if (store_dir.empty() || !fs::is_directory(store_dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(store_dir, ec)) {
        if (!entry.is_directory(ec)) continue;
        InstalledModel m;
        m.model_id = entry.path().filename().string();
        m.path = entry.path();
        if (catalog) {
            if (const auto* ce = catalog->find(m.model_id)) {
                m.in_catalog = true;
                m.model_name = ce->name;
            }
        }
        for (const auto& f : fs::recursive_directory_iterator(entry.path(), ec)) {
            if (!f.is_regular_file(ec)) continue;
            ++m.file_count;
            const auto sz = f.file_size(ec);
            if (!ec) m.total_bytes += static_cast<std::uint64_t>(sz);
        }
        out.push_back(std::move(m));
    }
    std::sort(out.begin(), out.end(), [](const InstalledModel& a, const InstalledModel& b) {
        return a.model_id < b.model_id;
    });
    return out;
}

bool remove_model(std::string_view model_id_or_alias, const fs::path& store_dir, const Catalog* catalog) {
    if (store_dir.empty()) {
        throw std::invalid_argument("model store directory is empty; refusing to remove model");
    }
    std::error_code ec;
    std::string id(model_id_or_alias);
    // Do not let a catalog alias shadow an existing literal directory name in the store.
    const bool literal_exists = is_safe_model_id(id) && fs::exists(store_dir / id, ec);
    if (!literal_exists && catalog) {
        if (const auto* ce = catalog->find(model_id_or_alias)) id = ce->id;
    }
    if (!is_safe_model_id(id)) {
        throw std::invalid_argument("unsafe model id for removal: '" + id + "'");
    }
    fs::path norm_store = store_dir.lexically_normal();
    while (!norm_store.has_filename() && norm_store.has_parent_path() && norm_store.parent_path() != norm_store) {
        norm_store = norm_store.parent_path();
    }
    const fs::path target = (norm_store / id).lexically_normal();
    const bool is_direct_child =
        (norm_store == "." ? target.parent_path().empty() : target.parent_path() == norm_store) &&
        target != norm_store && target.filename() == id;
    if (!is_direct_child) {
        throw std::invalid_argument("refusing to remove path outside model store: '" + target.string() + "'");
    }
    if (!fs::exists(target, ec)) return false;
    fs::remove_all(target, ec);
    if (ec) throw std::runtime_error("failed to remove model directory '" + target.string() + "': " + ec.message());
    return true;
}

} // namespace strix::cli::model_store
