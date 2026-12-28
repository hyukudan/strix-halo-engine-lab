#include "strix/tier/hint_prior.hpp"

#include "core/sha256.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace strix::tier {
namespace {

constexpr std::uint8_t kMagic[8] = {'T', 'S', 'H', 'P', 'R', 'I', 'O', '1'};
constexpr std::uint32_t kVersion = 1U;
constexpr std::uint32_t kMaxProvenance = 4096U;
constexpr std::uint32_t kMaxK = 64U;
constexpr std::uint16_t kNoUnit = 0xFFFFU;

void put16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

void put32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}

void put64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFU));
}

std::uint16_t get16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(static_cast<std::uint32_t>(p[0]) |
                                      (static_cast<std::uint32_t>(p[1]) << 8U));
}

std::uint32_t get32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}

std::uint64_t effective_unit_bytes(const HintPriorLayer& layer) {
    if (layer.unit_bytes != 0U) return layer.unit_bytes;
    std::uint64_t sum = 0U;
    for (const auto& part : layer.parts) sum += part.bytes;
    return sum;
}

std::uint64_t current_pid() noexcept {
#ifdef _WIN32
    return static_cast<std::uint64_t>(_getpid());
#else
    return static_cast<std::uint64_t>(getpid());
#endif
}

}  // namespace

void atomic_write_file(const std::string& path, std::span<const std::uint8_t> bytes) {
    if (path.empty()) throw std::invalid_argument("atomic_write_file: empty path");

    static std::atomic<std::uint64_t> seq{0U};
    const std::filesystem::path dst(path);
    const std::string tmp_name = dst.filename().string() + ".tmp." + std::to_string(current_pid()) + "." +
                                 std::to_string(seq.fetch_add(1U, std::memory_order_relaxed));
    const std::filesystem::path tmp = dst.parent_path().empty() ? std::filesystem::path(tmp_name)
                                                                : (dst.parent_path() / tmp_name);

    auto cleanup_tmp = [&]() noexcept {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    };

    try {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot create temporary file " + tmp.string());
        if (!bytes.empty()) {
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        out.flush();
        if (!out) throw std::runtime_error("cannot write temporary file " + tmp.string());
        out.close();
        if (!out) throw std::runtime_error("cannot close temporary file " + tmp.string());

#ifdef _WIN32
        if (!MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            const DWORD err = GetLastError();
            cleanup_tmp();
            throw std::runtime_error("MoveFileExW failed for " + path + " (error " + std::to_string(err) + ")");
        }
#else
        std::error_code ec;
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            cleanup_tmp();
            throw std::runtime_error("atomic rename failed for " + path + ": " + ec.message());
        }
#endif
    } catch (...) {
        cleanup_tmp();
        throw;
    }
}

void atomic_write_file(const std::string& path, std::string_view text) {
    atomic_write_file(path, std::span<const std::uint8_t>(
                                reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

std::array<std::uint8_t, 32> hint_prior_identity(const HintPriorDescriptor& desc) {
    std::vector<std::uint8_t> buf;
    buf.reserve(64U + desc.gated_layers.size() * 64U);
    put32(buf, static_cast<std::uint32_t>(desc.gated_layers.size()));
    for (const auto& l : desc.gated_layers) {
        put32(buf, l.index);
        put32(buf, l.n_units);
        put64(buf, effective_unit_bytes(l));
        for (const auto& p : l.parts) {
            put64(buf, p.offset);
            put64(buf, p.stride != 0U ? p.stride : p.bytes);
            put64(buf, p.bytes);
        }
        for (const std::uint64_t h : l.hash) put64(buf, h);
    }
    core::Sha256 sha;
    if (!buf.empty()) sha.update(buf.data(), buf.size());
    return sha.finish();
}

HintPriorRecorder::HintPriorRecorder(std::uint32_t prior_layers, std::vector<std::uint32_t> layer_units)
    : prior_layers_(prior_layers), layer_units_(std::move(layer_units)) {
    if (prior_layers_ == 0U || prior_layers_ > layer_units_.size())
        throw std::invalid_argument("HintPriorRecorder: prior_layers out of range");
    for (std::uint32_t g = 0U; g < prior_layers_; ++g) {
        if (layer_units_[g] == 0U || layer_units_[g] > 0xFFFEU)
            throw std::invalid_argument("HintPriorRecorder: layer unit count out of u16 range");
    }
}

void HintPriorRecorder::clear() {
    symbols_.clear();
    observations_ = 0U;
}

void HintPriorRecorder::record(std::int32_t token_id, std::uint32_t gated_layer,
                               std::span<const std::uint32_t> experts) {
    if (gated_layer >= prior_layers_) return;
    const std::uint32_t limit = layer_units_[gated_layer];
    auto& per_layer = symbols_[token_id];
    if (per_layer.size() < prior_layers_) per_layer.resize(prior_layers_);
    auto& stats = per_layer[gated_layer];
    ++stats.observations;
    ++observations_;

    // Deduplicate experts within one observation so P(used) <= 1.0.
    std::vector<std::uint32_t> uniq;
    uniq.reserve(experts.size());
    for (const std::uint32_t e : experts) {
        if (e < limit) uniq.push_back(e);
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (const std::uint32_t e : uniq) ++stats.expert_hits[e];
}

std::vector<std::uint8_t> HintPriorRecorder::encode(const HintPriorDescriptor& desc, std::uint32_t k,
                                                    std::string_view provenance) const {
    const std::uint32_t n_gated = static_cast<std::uint32_t>(desc.gated_layers.size());
    if (n_gated == 0U) throw std::invalid_argument("HintPriorRecorder::encode: empty descriptor");
    if (prior_layers_ < 1U || prior_layers_ > n_gated)
        throw std::invalid_argument("HintPriorRecorder::encode: prior_layers exceeds descriptor gated layers");
    if (k < 1U || k > kMaxK)
        throw std::invalid_argument("HintPriorRecorder::encode: k must be in [1, 64]");
    if (provenance.size() > kMaxProvenance)
        throw std::invalid_argument("HintPriorRecorder::encode: provenance exceeds 4096 bytes");
    for (std::uint32_t g = 0U; g < prior_layers_; ++g) {
        if (desc.gated_layers[g].n_units != layer_units_[g])
            throw std::invalid_argument("HintPriorRecorder::encode: descriptor unit count mismatch");
    }

    std::vector<std::int32_t> sorted_syms;
    sorted_syms.reserve(symbols_.size());
    for (const auto& [sym, _] : symbols_) sorted_syms.push_back(sym);
    std::sort(sorted_syms.begin(), sorted_syms.end());

    const auto identity = hint_prior_identity(desc);
    const std::uint64_t lk = std::uint64_t{prior_layers_} * k;
    const std::uint64_t per_sym = 4ULL + 4ULL * lk;

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(16ULL + 4ULL * n_gated + 32ULL + 4ULL + provenance.size() + 12ULL +
                                         per_sym * sorted_syms.size() + 32ULL));

    out.insert(out.end(), std::begin(kMagic), std::end(kMagic));
    put32(out, kVersion);
    put32(out, n_gated);
    for (const auto& l : desc.gated_layers) put32(out, l.n_units);
    out.insert(out.end(), identity.begin(), identity.end());
    put32(out, static_cast<std::uint32_t>(provenance.size()));
    out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(provenance.data()),
               reinterpret_cast<const std::uint8_t*>(provenance.data()) + provenance.size());
    put32(out, prior_layers_);
    put32(out, k);
    put32(out, static_cast<std::uint32_t>(sorted_syms.size()));

    std::vector<std::uint16_t> row_units(static_cast<std::size_t>(lk), kNoUnit);
    std::vector<std::uint16_t> row_probs(static_cast<std::size_t>(lk), 0U);
    struct Entry {
        std::uint32_t unit;
        double prob;
    };
    std::vector<Entry> ranked;

    for (const std::int32_t sym : sorted_syms) {
        std::fill(row_units.begin(), row_units.end(), kNoUnit);
        std::fill(row_probs.begin(), row_probs.end(), 0U);
        const auto& per_layer = symbols_.at(sym);
        for (std::uint32_t g = 0U; g < prior_layers_; ++g) {
            const auto& stats = per_layer[g];
            if (stats.observations == 0U || stats.expert_hits.empty()) continue;
            ranked.clear();
            ranked.reserve(stats.expert_hits.size());
            const double denom = static_cast<double>(stats.observations);
            for (const auto& [u, hits] : stats.expert_hits) {
                const double p = std::clamp(static_cast<double>(hits) / denom, 0.0, 1.0);
                ranked.push_back({u, p});
            }
            std::sort(ranked.begin(), ranked.end(), [](const Entry& a, const Entry& b) {
                if (a.prob != b.prob) return a.prob > b.prob;
                return a.unit < b.unit;
            });
            const std::size_t take = std::min<std::size_t>(k, ranked.size());
            for (std::size_t j = 0U; j < take; ++j) {
                const std::size_t idx = std::size_t{g} * k + j;
                row_units[idx] = static_cast<std::uint16_t>(ranked[j].unit);
                const long q = std::lround(ranked[j].prob * 65535.0);
                row_probs[idx] = static_cast<std::uint16_t>(std::clamp<long>(q, 0L, 65535L));
            }
        }
        put32(out, static_cast<std::uint32_t>(sym));
        for (const std::uint16_t u : row_units) put16(out, u);
        for (const std::uint16_t q : row_probs) put16(out, q);
    }

    core::Sha256 sha;
    sha.update(out.data(), out.size());
    const auto digest = sha.finish();
    out.insert(out.end(), digest.begin(), digest.end());
    return out;
}

void HintPriorRecorder::write_atomic(const std::string& path, const HintPriorDescriptor& desc, std::uint32_t k,
                                     std::string_view provenance) const {
    const auto bytes = encode(desc, k, provenance);
    atomic_write_file(path, bytes);
}

HintPriorSummary validate_hint_prior(std::span<const std::uint8_t> bytes, const HintPriorDescriptor& desc) {
    const std::uint8_t* p = bytes.data();
    const std::uint64_t len = static_cast<std::uint64_t>(bytes.size());
    std::uint64_t at = 0U;
    auto need = [&](std::uint64_t n) {
        if (len < at || len - at < n) throw std::invalid_argument("hint-prior: truncated");
    };
    auto read32 = [&]() {
        need(4U);
        const std::uint32_t v = get32(p + at);
        at += 4U;
        return v;
    };

    need(8U);
    if (std::memcmp(p, kMagic, 8U) != 0) throw std::invalid_argument("hint-prior: bad magic");
    at = 8U;
    if (read32() != kVersion) throw std::invalid_argument("hint-prior: unsupported version");
    const std::uint32_t n_gated = read32();
    if (n_gated != desc.gated_layers.size())
        throw std::invalid_argument("hint-prior: gated layer count mismatch");
    for (std::uint32_t g = 0U; g < n_gated; ++g) {
        if (read32() != desc.gated_layers[g].n_units)
            throw std::invalid_argument("hint-prior: layer unit count mismatch");
    }
    need(32U);
    const auto expected_id = hint_prior_identity(desc);
    if (std::memcmp(p + at, expected_id.data(), 32U) != 0)
        throw std::invalid_argument("hint-prior: descriptor identity mismatch");
    at += 32U;

    const std::uint32_t prov_len = read32();
    if (prov_len > kMaxProvenance) throw std::invalid_argument("hint-prior: provenance too long");
    need(prov_len);
    std::string provenance(reinterpret_cast<const char*>(p + at), prov_len);
    at += prov_len;

    const std::uint32_t layers = read32();
    const std::uint32_t k = read32();
    const std::uint32_t symbols = read32();
    if (layers < 1U || layers > n_gated || k < 1U || k > kMaxK)
        throw std::invalid_argument("hint-prior: layers / k out of range");

    const std::uint64_t lk = std::uint64_t{layers} * k;
    const std::uint64_t per = 4ULL + 4ULL * lk;
    if (len - at < 32ULL)
        throw std::invalid_argument("hint-prior: payload size does not match header");
    const std::uint64_t payload_bytes = len - at - 32ULL;
    if (symbols == 0U ? (payload_bytes != 0ULL)
                      : (payload_bytes / symbols != per || payload_bytes % symbols != 0ULL))
        throw std::invalid_argument("hint-prior: payload size does not match header");

    core::Sha256 sha;
    sha.update(p, static_cast<std::size_t>(len - 32ULL));
    const auto expected_sha = sha.finish();
    if (std::memcmp(expected_sha.data(), p + len - 32ULL, 32U) != 0)
        throw std::invalid_argument("hint-prior: checksum mismatch");

    std::int32_t prev_sym = 0;
    for (std::uint32_t i = 0U; i < symbols; ++i) {
        const std::uint64_t r = at + per * i;
        const std::int32_t sym = static_cast<std::int32_t>(get32(p + r));
        if (i > 0U && sym <= prev_sym)
            throw std::invalid_argument(sym == prev_sym ? "hint-prior: duplicate symbol"
                                                        : "hint-prior: symbols not in strict ascending order");
        prev_sym = sym;
        for (std::uint64_t j = 0U; j < lk; ++j) {
            const std::uint16_t u = get16(p + r + 4ULL + 2ULL * j);
            const std::uint32_t g = static_cast<std::uint32_t>(j / k);
            if (u != kNoUnit && u >= desc.gated_layers[g].n_units)
                throw std::invalid_argument("hint-prior: unit out of range");
        }
    }

    return HintPriorSummary{n_gated, layers, k, symbols, std::move(provenance)};
}

}  // namespace strix::tier
