#include "strix/deploy/cluster_agent.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <bcrypt.h>
#  if defined(_MSC_VER)
#    pragma comment(lib, "bcrypt.lib")
#  endif
#else
#  include <fcntl.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <sys/random.h>
#  endif
#endif

namespace strix::deploy {
namespace {

constexpr std::string_view kCrockfordAlphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

std::string json_quote(std::string_view s) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 32) {
            out += "\\u00";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('"');
    return out;
}

std::string json_string_array(const std::vector<std::string>& items) {
    std::string out = "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += json_quote(items[i]);
    }
    out.push_back(']');
    return out;
}

std::string format_double(double v) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << std::setprecision(6) << v;
    return o.str();
}

bool fill_random_bytes(std::uint8_t* out, std::size_t len, const RandomBytesFn& rng) noexcept {
    if (!out && len > 0) return false;
    if (len == 0) return true;
    try {
        if (rng) return rng(out, len);
    } catch (...) {
        return false;
    }
    return os_random_bytes(out, len);
}

std::optional<std::string> generate_bearer_token(const RandomBytesFn& rng) {
    static constexpr char hex[] = "0123456789abcdef";
    std::array<std::uint8_t, 32> bytes{};
    if (!fill_random_bytes(bytes.data(), bytes.size(), rng)) {
        return std::nullopt;
    }
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const std::uint8_t b : bytes) {
        out.push_back(hex[b >> 4]);
        out.push_back(hex[b & 0x0Fu]);
    }
    return out;
}

// Self-contained FIPS 180-4 SHA-256 implementation (no external crypto dependency).
constexpr std::array<std::uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

int crockford_value(char ch) noexcept {
    const unsigned char u = static_cast<unsigned char>(ch);
    const char c = static_cast<char>(std::toupper(u));
    if (c == 'O') return 0;
    if (c == 'I' || c == 'L') return 1;
    const auto pos = kCrockfordAlphabet.find(c);
    return pos == std::string_view::npos ? -1 : static_cast<int>(pos);
}

int transport_rank(LinkTransport t) noexcept {
    switch (t) {
    case LinkTransport::rdma: return 3;
    case LinkTransport::usb4: return 2;
    case LinkTransport::tcp: return 1;
    case LinkTransport::unknown: return 0;
    }
    return 0;
}

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
// Crypto & encoding helpers
// ---------------------------------------------------------------------------

bool os_random_bytes(std::uint8_t* out, std::size_t len) noexcept {
    if (!out && len > 0) return false;
    if (len == 0) return true;
#if defined(_WIN32)
    constexpr std::size_t kMaxChunk = 0x7FFFFFFFu;
    std::size_t offset = 0;
    while (offset < len) {
        const ULONG chunk = static_cast<ULONG>(std::min(len - offset, kMaxChunk));
        if (BCryptGenRandom(nullptr, out + offset, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
            return false;
        }
        offset += chunk;
    }
    return true;
#else
    std::size_t offset = 0;
#  if defined(__linux__)
    while (offset < len) {
        const ssize_t n = ::getrandom(out + offset, len - offset, 0);
        if (n > 0) {
            offset += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && errno == ENOSYS) break;  // Fallback to /dev/urandom on older kernels.
        return false;
    }
    if (offset == len) return true;
#  endif
    const int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    while (offset < len) {
        const ssize_t n = ::read(fd, out + offset, len - offset);
        if (n > 0) {
            offset += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        ::close(fd);
        return false;
    }
    ::close(fd);
    return true;
#endif
}

bool constant_time_equal(std::string_view a, std::string_view b) noexcept {
    const std::size_t max_len = std::max(a.size(), b.size());
    volatile unsigned char diff = static_cast<unsigned char>((a.size() ^ b.size()) != 0 ? 1u : 0u);
    for (std::size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0u;
}

std::string sha256_hex(std::string_view data) {
    std::array<std::uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    const std::uint64_t bit_len = static_cast<std::uint64_t>(data.size()) * 8ULL;
    std::vector<std::uint8_t> msg(data.begin(), data.end());
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<std::uint8_t>((bit_len >> (i * 8)) & 0xFFu));
    }

    std::array<std::uint32_t, 64> w{};
    for (std::size_t offset = 0; offset < msg.size(); offset += 64u) {
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::size_t j = offset + i * 4u;
            w[i] = (static_cast<std::uint32_t>(msg[j]) << 24) |
                   (static_cast<std::uint32_t>(msg[j + 1]) << 16) |
                   (static_cast<std::uint32_t>(msg[j + 2]) << 8) |
                   static_cast<std::uint32_t>(msg[j + 3]);
        }
        for (std::size_t i = 16u; i < 64u; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t i = 0; i < 64u; ++i) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;

            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const std::uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(hex[(word >> shift) & 0x0Fu]);
        }
    }
    return out;
}

std::optional<std::string> normalize_sha256_hex(std::string_view hex) {
    hex = trim_ascii(hex);
    if (hex.size() != 64u) return std::nullopt;
    std::string out;
    out.reserve(64);
    for (const char ch : hex) {
        const auto c = static_cast<unsigned char>(ch);
        if (!std::isxdigit(c)) return std::nullopt;
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::optional<std::string> generate_join_code_raw(const RandomBytesFn& rng) {
    std::array<std::uint8_t, 5> bytes{};
    if (!fill_random_bytes(bytes.data(), bytes.size(), rng)) {
        return std::nullopt;
    }
    std::uint64_t bits = 0;
    for (const std::uint8_t b : bytes) {
        bits = (bits << 8) | b;
    }
    std::string out;
    out.reserve(9);
    for (int i = 7; i >= 0; --i) {
        out.push_back(kCrockfordAlphabet[(bits >> (i * 5)) & 0x1Fu]);
        if (i == 4) out.push_back('-');
    }
    return out;
}

std::optional<std::string> normalize_join_code(std::string_view code) {
    code = trim_ascii(code);
    std::string symbols;
    symbols.reserve(8);
    for (const char ch : code) {
        if (ch == '-' || ch == ' ') continue;
        const int v = crockford_value(ch);
        if (v < 0) return std::nullopt;
        symbols.push_back(kCrockfordAlphabet[static_cast<std::size_t>(v)]);
    }
    if (symbols.size() != 8u) return std::nullopt;
    return symbols.substr(0, 4) + "-" + symbols.substr(4, 4);
}

std::optional<ParsedJoinTarget> parse_join_target(std::string_view input) {
    input = trim_ascii(input);
    if (input.empty()) return std::nullopt;
    const auto at = input.find('@');
    const std::string_view code_part = at == std::string_view::npos ? input : input.substr(0, at);
    const std::string_view addr_part = at == std::string_view::npos ? std::string_view{} : trim_ascii(input.substr(at + 1));
    if (at != std::string_view::npos && addr_part.empty()) return std::nullopt;
    const auto normalized = normalize_join_code(code_part);
    if (!normalized) return std::nullopt;
    return ParsedJoinTarget{*normalized, std::string(addr_part)};
}

// ---------------------------------------------------------------------------
// JoinCodeGate
// ---------------------------------------------------------------------------

std::string_view join_code_status_name(JoinCodeStatus status) noexcept {
    switch (status) {
    case JoinCodeStatus::valid: return "valid";
    case JoinCodeStatus::invalid_format: return "invalid_format";
    case JoinCodeStatus::mismatch: return "mismatch";
    case JoinCodeStatus::expired: return "expired";
    case JoinCodeStatus::locked_out: return "locked_out";
    case JoinCodeStatus::already_consumed: return "already_consumed";
    case JoinCodeStatus::no_active_code: return "no_active_code";
    }
    return "unknown";
}

std::optional<std::string> JoinCodeGate::issue(std::uint64_t now_unix_s,
                                               std::uint64_t ttl_s,
                                               std::uint32_t max_attempts,
                                               const RandomBytesFn& rng,
                                               std::chrono::steady_clock::time_point now_steady) {
    const auto code = generate_join_code_raw(rng);
    if (!code) {
        return std::nullopt;  // Fail closed: leave gate unarmed/unchanged.
    }
    const std::uint64_t effective_ttl = ttl_s == 0 ? kDefaultTtlSeconds : ttl_s;
    code_hash_ = sha256_hex(*code);
    expires_at_unix_s_ = now_unix_s + effective_ttl;
    expires_at_steady_ = now_steady + std::chrono::seconds(effective_ttl);
    failed_attempts_ = 0;
    max_attempts_ = max_attempts == 0 ? kDefaultMaxAttempts : max_attempts;
    armed_ = true;
    consumed_ = false;
    locked_out_ = false;
    return *code;
}

JoinCodeStatus JoinCodeGate::validate_peek(std::string_view candidate,
                                           std::chrono::steady_clock::time_point now_steady) {
    if (!armed_) return JoinCodeStatus::no_active_code;
    if (consumed_) return JoinCodeStatus::already_consumed;
    if (locked_out_) return JoinCodeStatus::locked_out;
    if (now_steady > expires_at_steady_) return JoinCodeStatus::expired;

    const auto normalized = normalize_join_code(candidate);
    if (!normalized) {
        ++failed_attempts_;
        if (failed_attempts_ >= max_attempts_) locked_out_ = true;
        return locked_out_ ? JoinCodeStatus::locked_out : JoinCodeStatus::invalid_format;
    }

    const std::string candidate_hash = sha256_hex(*normalized);
    if (!constant_time_equal(candidate_hash, code_hash_)) {
        ++failed_attempts_;
        if (failed_attempts_ >= max_attempts_) locked_out_ = true;
        return locked_out_ ? JoinCodeStatus::locked_out : JoinCodeStatus::mismatch;
    }

    return JoinCodeStatus::valid;
}

void JoinCodeGate::consume() noexcept {
    if (armed_) consumed_ = true;
}

JoinCodeStatus JoinCodeGate::verify(std::string_view candidate,
                                    std::chrono::steady_clock::time_point now_steady) {
    const JoinCodeStatus st = validate_peek(candidate, now_steady);
    if (st == JoinCodeStatus::valid) consume();
    return st;
}

void JoinCodeGate::revoke() noexcept {
    armed_ = false;
    consumed_ = false;
    locked_out_ = false;
    code_hash_.clear();
    expires_at_unix_s_ = 0;
    expires_at_steady_ = {};
    failed_attempts_ = 0;
}

bool JoinCodeGate::active(std::chrono::steady_clock::time_point now_steady) const noexcept {
    return armed_ && !consumed_ && !locked_out_ && now_steady <= expires_at_steady_;
}

std::uint32_t JoinCodeGate::attempts_remaining() const noexcept {
    if (failed_attempts_ >= max_attempts_) return 0;
    return max_attempts_ - failed_attempts_;
}

// ---------------------------------------------------------------------------
// PeerAllowlist
// ---------------------------------------------------------------------------

std::string_view discovery_source_name(DiscoverySource source) noexcept {
    switch (source) {
    case DiscoverySource::mdns: return "mdns";
    case DiscoverySource::manual_pin: return "manual_pin";
    case DiscoverySource::join_exchange: return "join_exchange";
    }
    return "unknown";
}

std::string_view trust_status_name(TrustStatus status) noexcept {
    switch (status) {
    case TrustStatus::trusted: return "trusted";
    case TrustStatus::untrusted_peer: return "untrusted_peer";
    case TrustStatus::discovery_only: return "discovery_only";
    case TrustStatus::fingerprint_mismatch: return "fingerprint_mismatch";
    case TrustStatus::duplicate_peer: return "duplicate_peer";
    case TrustStatus::unauthorized: return "unauthorized";
    case TrustStatus::forbidden: return "forbidden";
    }
    return "unknown";
}

bool PeerAllowlist::record_discovered(std::string_view node_id,
                                      std::string_view endpoint,
                                      std::string_view fingerprint,
                                      std::uint64_t now_unix_s) {
    if (node_id.empty()) return false;
    const auto norm_fp = normalize_sha256_hex(fingerprint);
    if (!norm_fp) return false;  // Reject malformed fingerprints from mDNS.

    const std::string key(node_id);
    if (auto it = peers_.find(key); it != peers_.end()) {
        if (it->second.trusted) {
            // Never downgrade or mutate a pinned peer's fingerprint from mDNS traffic.
            return false;
        }
        it->second.endpoint = std::string(endpoint);
        it->second.fingerprint = *norm_fp;
        it->second.updated_at_unix_s = now_unix_s;
        return true;
    }

    // Cap untrusted mDNS cache size by evicting the oldest untrusted record.
    std::size_t untrusted_count = 0;
    auto oldest_untrusted = peers_.end();
    for (auto it = peers_.begin(); it != peers_.end(); ++it) {
        if (!it->second.trusted) {
            ++untrusted_count;
            if (oldest_untrusted == peers_.end() ||
                it->second.updated_at_unix_s < oldest_untrusted->second.updated_at_unix_s) {
                oldest_untrusted = it;
            }
        }
    }
    if (untrusted_count >= kMaxDiscoveredPeers) {
        if (oldest_untrusted == peers_.end()) return false;
        peers_.erase(oldest_untrusted);
    }

    PeerRecord rec;
    rec.node_id = key;
    rec.endpoint = std::string(endpoint);
    rec.fingerprint = *norm_fp;
    rec.source = DiscoverySource::mdns;
    rec.trusted = false;
    rec.updated_at_unix_s = now_unix_s;
    peers_[key] = std::move(rec);
    return true;
}

TrustStatus PeerAllowlist::pin_peer(const NodeIdentity& identity,
                                    std::string_view endpoint,
                                    DiscoverySource source,
                                    std::string_view auth_token_plain,
                                    std::uint64_t now_unix_s) {
    if (source == DiscoverySource::mdns) {
        // mDNS may only discover; it can never grant trust.
        record_discovered(identity.node_id, endpoint, identity.fingerprint, now_unix_s);
        return TrustStatus::discovery_only;
    }
    const auto norm_fp = normalize_sha256_hex(identity.fingerprint);
    if (identity.node_id.empty() || !norm_fp) return TrustStatus::untrusted_peer;

    if (auto it = peers_.find(identity.node_id); it != peers_.end() && it->second.trusted) {
        if (!constant_time_equal(it->second.fingerprint, *norm_fp)) {
            return TrustStatus::fingerprint_mismatch;
        }
        // Never silently overwrite an existing pinned peer's session token on join replay/duplicate.
        if (source == DiscoverySource::join_exchange) {
            return TrustStatus::duplicate_peer;
        }
        it->second.endpoint = std::string(endpoint);
        it->second.source = source;
        if (!auth_token_plain.empty()) {
            it->second.auth_token_hash = sha256_hex(auth_token_plain);
        }
        it->second.updated_at_unix_s = now_unix_s;
        return TrustStatus::trusted;
    }

    PeerRecord rec;
    rec.node_id = identity.node_id;
    rec.fingerprint = *norm_fp;
    rec.endpoint = std::string(endpoint);
    rec.source = source;
    rec.trusted = true;
    rec.auth_token_hash = auth_token_plain.empty() ? std::string{} : sha256_hex(auth_token_plain);
    rec.updated_at_unix_s = now_unix_s;
    peers_[identity.node_id] = std::move(rec);
    return TrustStatus::trusted;
}

TrustStatus PeerAllowlist::verify_pinned(std::string_view node_id,
                                         std::string_view fingerprint) const noexcept {
    const auto it = peers_.find(std::string(node_id));
    if (it == peers_.end()) return TrustStatus::untrusted_peer;
    if (!it->second.trusted || it->second.source == DiscoverySource::mdns) {
        return TrustStatus::discovery_only;
    }
    const auto norm_fp = normalize_sha256_hex(fingerprint);
    if (!norm_fp || !constant_time_equal(it->second.fingerprint, *norm_fp)) {
        return TrustStatus::fingerprint_mismatch;
    }
    return TrustStatus::trusted;
}

TrustStatus PeerAllowlist::authenticate(std::string_view node_id,
                                        std::string_view fingerprint,
                                        std::string_view bearer_token) const noexcept {
    const auto trust = verify_pinned(node_id, fingerprint);
    if (trust != TrustStatus::trusted) return trust;
    if (bearer_token.empty()) return TrustStatus::unauthorized;
    const auto it = peers_.find(std::string(node_id));
    if (it == peers_.end() || it->second.auth_token_hash.empty()) return TrustStatus::unauthorized;
    const std::string token_hash = sha256_hex(bearer_token);
    if (!constant_time_equal(it->second.auth_token_hash, token_hash)) {
        return TrustStatus::unauthorized;
    }
    return TrustStatus::trusted;
}

bool PeerAllowlist::revoke(std::string_view node_id) {
    return peers_.erase(std::string(node_id)) > 0;
}

void PeerAllowlist::clear() noexcept {
    peers_.clear();
}

std::optional<PeerRecord> PeerAllowlist::find(std::string_view node_id) const {
    const auto it = peers_.find(std::string(node_id));
    if (it == peers_.end()) return std::nullopt;
    return it->second;
}

std::vector<PeerRecord> PeerAllowlist::peers() const {
    std::vector<PeerRecord> out;
    out.reserve(peers_.size());
    for (const auto& [_, rec] : peers_) out.push_back(rec);
    return out;
}

// ---------------------------------------------------------------------------
// Measured-link topology generator
// ---------------------------------------------------------------------------

std::string_view link_transport_name(LinkTransport t) noexcept {
    switch (t) {
    case LinkTransport::rdma: return "rdma";
    case LinkTransport::usb4: return "usb4";
    case LinkTransport::tcp: return "tcp";
    case LinkTransport::unknown: return "unknown";
    }
    return "unknown";
}

LinkTransport parse_link_transport(std::string_view s) noexcept {
    if (s == "rdma" || s == "RDMA") return LinkTransport::rdma;
    if (s == "usb4" || s == "USB4" || s == "usb4-auto" || s == "usb4auto") return LinkTransport::usb4;
    if (s == "tcp" || s == "TCP") return LinkTransport::tcp;
    return LinkTransport::unknown;
}

std::string TopologyDecision::to_json() const {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{\"schema\":" << json_quote(kTopologySchemaV1)
      << ",\"ok\":" << (ok ? "true" : "false")
      << ",\"mode\":" << json_quote(mode)
      << ",\"transport\":" << json_quote(link_transport_name(selected_transport))
      << ",\"peer_endpoint\":" << json_quote(peer_endpoint)
      << ",\"measured\":" << (measured ? "true" : "false")
      << ",\"measured_gbps\":" << format_double(measured_gbps)
      << ",\"rtt_us\":" << format_double(rtt_us)
      << ",\"streams\":" << streams
      << ",\"slow_link\":" << (slow_link_warning ? "true" : "false")
      << ",\"reason\":" << json_quote(reason)
      << ",\"warnings\":" << json_string_array(warnings)
      << '}';
    return o.str();
}

TopologyDecision select_cluster_topology(const std::vector<LinkCandidate>& candidates,
                                         std::string_view mode,
                                         bool allow_tcp_fallback) {
    TopologyDecision d;
    d.mode = std::string(mode.empty() ? "replica" : mode);

    std::vector<const LinkCandidate*> usable;
    bool skipped_invalid_metric = false;
    for (const auto& c : candidates) {
        if (c.transport == LinkTransport::unknown || c.peer_endpoint.empty()) continue;
        // Reject non-finite (NaN/inf) or negative rates/RTTs before sorting to guarantee strict weak ordering.
        if (!std::isfinite(c.measured_gbps) || c.measured_gbps < 0.0 ||
            !std::isfinite(c.rtt_us) || c.rtt_us < 0.0) {
            skipped_invalid_metric = true;
            continue;
        }
        if (c.transport == LinkTransport::tcp && !allow_tcp_fallback) continue;
        usable.push_back(&c);
    }

    if (skipped_invalid_metric) {
        d.warnings.push_back("ignored link candidate with non-finite or negative rate/rtt");
    }

    if (usable.empty()) {
        const bool had_tcp = std::any_of(candidates.begin(), candidates.end(), [](const LinkCandidate& c) {
            return c.transport == LinkTransport::tcp && !c.peer_endpoint.empty() &&
                   std::isfinite(c.measured_gbps) && c.measured_gbps >= 0.0 &&
                   std::isfinite(c.rtt_us) && c.rtt_us >= 0.0;
        });
        d.ok = false;
        d.reason = had_tcp && !allow_tcp_fallback
            ? "only slow tcp link available and tcp fallback is disabled"
            : "no usable link candidate reported";
        if (had_tcp) {
            d.slow_link_warning = true;
            d.warnings.push_back("slow link: tcp fallback refused because no qualified rdma/usb4 link is available");
        }
        return d;
    }

    auto better = [](const LinkCandidate* a, const LinkCandidate* b) {
        if (a->measured != b->measured) return a->measured;
        const int ra = transport_rank(a->transport);
        const int rb = transport_rank(b->transport);
        if (ra != rb) return ra > rb;
        if (a->rx_errors_ok != b->rx_errors_ok) return a->rx_errors_ok;
        if (a->measured_gbps != b->measured_gbps) return a->measured_gbps > b->measured_gbps;
        if (a->rtt_us != b->rtt_us) return a->rtt_us < b->rtt_us;
        return a->streams > b->streams;
    };

    std::sort(usable.begin(), usable.end(), better);
    const LinkCandidate* best = usable.front();

    d.ok = true;
    d.selected_transport = best->transport;
    d.peer_endpoint = best->peer_endpoint;
    d.measured_gbps = best->measured_gbps;
    d.rtt_us = best->rtt_us;
    d.streams = best->streams;
    d.measured = best->measured;

    if (!best->measured) {
        d.warnings.push_back("link rate is unmeasured; run link probe before relying on bandwidth estimates");
    }
    if (!best->rx_errors_ok) {
        d.warnings.push_back("link RX errors reported; check cable/port health");
    }
    if (best->transport == LinkTransport::tcp) {
        d.slow_link_warning = true;
        d.warnings.push_back("slow link: fell back to tcp because no qualified rdma or usb4 link is available");
        d.reason = "selected tcp (slow link warning: rdma/usb4 unavailable)";
    } else if (best->transport == LinkTransport::usb4) {
        d.reason = best->measured ? "selected measured usb4 link" : "selected usb4 link (unmeasured)";
    } else {
        d.reason = best->measured ? "selected measured rdma link" : "selected rdma link (unmeasured)";
    }
    return d;
}

// ---------------------------------------------------------------------------
// Pre-load compatibility gate
// ---------------------------------------------------------------------------

CompatibilityResult check_compatibility(const NodeCompatibility& local,
                                        const NodeCompatibility& peer) {
    CompatibilityResult res;
    if (local.build_version.empty() || peer.build_version.empty() ||
        local.build_version != peer.build_version) {
        res.reasons.push_back("build_version mismatch: local='" + local.build_version +
                              "' peer='" + peer.build_version + "'");
    }
    if (local.execution_identity.empty() || peer.execution_identity.empty() ||
        local.execution_identity != peer.execution_identity) {
        res.reasons.push_back("execution_identity mismatch: local='" + local.execution_identity +
                              "' peer='" + peer.execution_identity + "'");
    }
    if (local.model_id.empty() || peer.model_id.empty() || local.model_id != peer.model_id) {
        res.reasons.push_back("model_id mismatch: local='" + local.model_id +
                              "' peer='" + peer.model_id + "'");
    }
    if (local.model_sha256.empty() || peer.model_sha256.empty()) {
        res.reasons.push_back("model_sha256 manifest is empty on one or both nodes");
    } else {
        for (const auto& [asset, local_raw] : local.model_sha256) {
            const auto norm_local = normalize_sha256_hex(local_raw);
            if (!norm_local) {
                res.reasons.push_back("invalid local sha256 for asset '" + asset + "'");
                continue;
            }
            const auto it = peer.model_sha256.find(asset);
            if (it == peer.model_sha256.end()) {
                res.reasons.push_back("missing model asset on peer: '" + asset + "'");
                continue;
            }
            const auto norm_peer = normalize_sha256_hex(it->second);
            if (!norm_peer) {
                res.reasons.push_back("invalid peer sha256 for asset '" + asset + "'");
                continue;
            }
            if (!constant_time_equal(*norm_local, *norm_peer)) {
                res.reasons.push_back("model_sha256 mismatch for asset '" + asset + "'");
            }
        }
        for (const auto& [asset, _] : peer.model_sha256) {
            if (!local.model_sha256.contains(asset)) {
                res.reasons.push_back("unexpected extra model asset on peer: '" + asset + "'");
            }
        }
    }
    res.ok = res.reasons.empty();
    return res;
}

// ---------------------------------------------------------------------------
// ClusterAgent
// ---------------------------------------------------------------------------

std::string_view node_role_name(NodeRole role) noexcept {
    switch (role) {
    case NodeRole::none: return "none";
    case NodeRole::leader: return "leader";
    case NodeRole::member: return "member";
    }
    return "unknown";
}

std::string_view replica_lifecycle_name(ReplicaLifecycle state) noexcept {
    switch (state) {
    case ReplicaLifecycle::joining: return "joining";
    case ReplicaLifecycle::healthy: return "healthy";
    case ReplicaLifecycle::draining: return "draining";
    case ReplicaLifecycle::removed: return "removed";
    }
    return "unknown";
}

std::string AgentResult::to_json() const {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{\"schema\":" << json_quote(kClusterSchemaV1)
      << ",\"op\":" << json_quote(op)
      << ",\"ok\":" << (ok ? "true" : "false")
      << ",\"error_code\":" << json_quote(error_code)
      << ",\"message\":" << json_quote(message)
      << ",\"warnings\":" << json_string_array(warnings);
    if (!join_code.empty()) {
        o << ",\"join_code\":" << json_quote(join_code);
    }
    if (!issued_auth_token.empty()) {
        o << ",\"auth_token\":" << json_quote(issued_auth_token);
    }
    if (!payload_json.empty()) {
        o << ",\"payload\":" << payload_json;
    }
    o << '}';
    return o.str();
}

ClusterAgent::ClusterAgent(NodeIdentity local_identity, NodeCompatibility local_compat)
    : local_identity_(std::move(local_identity)), local_compat_(std::move(local_compat)) {
    if (const auto norm = normalize_sha256_hex(local_identity_.fingerprint)) {
        local_identity_.fingerprint = *norm;
    }
}

AgentResult ClusterAgent::init(std::uint64_t now_unix_s,
                               std::uint64_t join_ttl_s,
                               std::uint32_t max_attempts,
                               const RandomBytesFn& rng,
                               std::chrono::steady_clock::time_point now_steady) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "init";

    const auto code = join_gate_.issue(now_unix_s, join_ttl_s, max_attempts, rng, now_steady);
    if (!code) {
        res.ok = false;
        res.error_code = "rng_failure";
        res.message = "OS CSPRNG failed; refusing to initialize with predictable join code";
        return res;
    }

    role_ = NodeRole::leader;
    res.ok = true;
    res.error_code = "ok";
    res.message = "cluster initialized; share one-time join code with peer";
    res.join_code = *code;

    std::ostringstream p;
    p.imbue(std::locale::classic());
    p << "{\"role\":" << json_quote(node_role_name(role_))
      << ",\"node_id\":" << json_quote(local_identity_.node_id)
      << ",\"fingerprint\":" << json_quote(local_identity_.fingerprint)
      << ",\"join_code_expires_at\":" << join_gate_.expires_at_unix_s()
      << ",\"join_code_max_attempts\":" << join_gate_.max_attempts()
      << '}';
    res.payload_json = p.str();
    return res;
}

AgentResult ClusterAgent::join(const JoinRequest& req,
                               std::uint64_t now_unix_s,
                               const RandomBytesFn& rng,
                               std::chrono::steady_clock::time_point now_steady) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "join";
    if (role_ != NodeRole::leader) {
        res.error_code = "invalid_state";
        res.message = "node is not initialized as a cluster leader";
        return res;
    }

    // Peek only: do NOT consume the join code until all downstream checks & pinning succeed.
    const JoinCodeStatus code_status = join_gate_.validate_peek(req.join_code, now_steady);
    if (code_status != JoinCodeStatus::valid) {
        res.error_code = std::string(join_code_status_name(code_status));
        res.message = "join code rejected: " + res.error_code;
        return res;
    }

    if (req.peer.node_id.empty() || req.peer.node_id == local_identity_.node_id) {
        res.error_code = "invalid_peer";
        res.message = "peer node_id is empty or collides with leader node_id";
        return res;
    }
    if (const auto existing = allowlist_.find(req.peer.node_id); existing && existing->trusted) {
        res.error_code = "duplicate_peer";
        res.message = "peer node_id is already pinned; refusing to overwrite existing credential";
        return res;
    }

    const auto compat = check_compatibility(local_compat_, req.compatibility);
    if (!compat.ok) {
        res.error_code = "compat_mismatch";
        res.message = "pre-load compatibility check failed";
        res.warnings = compat.reasons;
        return res;
    }

    const auto topo = select_cluster_topology(req.links, "replica", req.allow_tcp_fallback);
    if (!topo.ok) {
        res.error_code = "slow_link_refused";
        res.message = topo.reason;
        res.warnings = topo.warnings;
        res.payload_json = topo.to_json();
        return res;
    }

    const auto token = generate_bearer_token(rng);
    if (!token) {
        res.error_code = "rng_failure";
        res.message = "OS CSPRNG failed; refusing to issue predictable auth token";
        return res;
    }

    const TrustStatus trust = allowlist_.pin_peer(
        req.peer, req.peer_endpoint, DiscoverySource::join_exchange, *token, now_unix_s);
    if (trust != TrustStatus::trusted) {
        res.error_code = std::string(trust_status_name(trust));
        res.message = "peer identity pinning failed: " + res.error_code;
        return res;
    }

    // Commit: consume the one-time join code only after everything succeeded.
    join_gate_.consume();

    res.ok = true;
    res.error_code = "ok";
    res.message = "peer joined and identity pinned";
    res.issued_auth_token = *token;
    res.warnings = topo.warnings;

    std::ostringstream p;
    p.imbue(std::locale::classic());
    p << "{\"peer_node_id\":" << json_quote(req.peer.node_id)
      << ",\"peer_endpoint\":" << json_quote(req.peer_endpoint)
      << ",\"trusted\":true"
      << ",\"topology\":" << topo.to_json()
      << '}';
    res.payload_json = p.str();
    return res;
}

AgentResult ClusterAgent::status(std::chrono::steady_clock::time_point now_steady) const {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.ok = true;
    res.op = "status";
    res.error_code = "ok";
    res.message = "ok";

    std::ostringstream p;
    p.imbue(std::locale::classic());
    p << "{\"role\":" << json_quote(node_role_name(role_))
      << ",\"node_id\":" << json_quote(local_identity_.node_id)
      << ",\"fingerprint\":" << json_quote(local_identity_.fingerprint)
      << ",\"join_code_active\":" << (join_gate_.active(now_steady) ? "true" : "false")
      << ",\"join_code_expires_at\":" << join_gate_.expires_at_unix_s()
      << ",\"join_code_attempts_remaining\":" << join_gate_.attempts_remaining()
      << ",\"peers\":[";

    const auto all_peers = allowlist_.peers();
    for (std::size_t i = 0; i < all_peers.size(); ++i) {
        if (i != 0) p << ',';
        const auto& peer = all_peers[i];
        p << "{\"node_id\":" << json_quote(peer.node_id)
          << ",\"fingerprint\":" << json_quote(peer.fingerprint)
          << ",\"endpoint\":" << json_quote(peer.endpoint)
          << ",\"source\":" << json_quote(discovery_source_name(peer.source))
          << ",\"trusted\":" << (peer.trusted ? "true" : "false")
          << '}';
    }
    p << "],\"replicas\":[";
    for (std::size_t i = 0; i < replicas_.size(); ++i) {
        if (i != 0) p << ',';
        const auto& r = replicas_[i];
        p << "{\"worker_instance_id\":" << json_quote(r.worker_instance_id)
          << ",\"endpoint\":" << json_quote(r.endpoint)
          << ",\"node_id\":" << json_quote(r.node_id)
          << ",\"state\":" << json_quote(replica_lifecycle_name(r.state))
          << ",\"in_flight\":" << r.in_flight
          << ",\"topology\":" << r.topology.to_json()
          << '}';
    }
    p << "]}";
    res.payload_json = p.str();
    return res;
}

AgentResult ClusterAgent::leave(std::string_view target_node_id, std::uint64_t /*now_unix_s*/) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "leave";
    if (target_node_id.empty() || target_node_id == local_identity_.node_id) {
        join_gate_.revoke();
        allowlist_.clear();
        replicas_.clear();
        role_ = NodeRole::none;
        res.ok = true;
        res.error_code = "ok";
        res.message = "local node left cluster; all peer tokens revoked";
        return res;
    }

    if (!allowlist_.revoke(target_node_id)) {
        res.error_code = "not_found";
        res.message = "peer not found in allowlist";
        return res;
    }

    replicas_.erase(
        std::remove_if(replicas_.begin(), replicas_.end(), [&](const ManagedReplica& r) {
            return r.node_id == target_node_id;
        }),
        replicas_.end());

    res.ok = true;
    res.error_code = "ok";
    res.message = "peer revoked and removed from cluster";
    return res;
}

TrustStatus ClusterAgent::verify_control_auth_locked(const AuthContext& auth) const {
    return allowlist_.authenticate(auth.caller_node_id, auth.caller_fingerprint, auth.bearer_token);
}

bool ClusterAgent::caller_owns_replica_locked(const AuthContext& auth,
                                              const ManagedReplica& rep) const noexcept {
    return auth.caller_node_id == local_identity_.node_id || auth.caller_node_id == rep.node_id;
}

std::optional<std::size_t> ClusterAgent::find_replica_index_locked(
    std::string_view worker_or_endpoint) const {
    for (std::size_t i = 0; i < replicas_.size(); ++i) {
        if (replicas_[i].worker_instance_id == worker_or_endpoint ||
            replicas_[i].endpoint == worker_or_endpoint) {
            return i;
        }
    }
    return std::nullopt;
}

AgentResult ClusterAgent::add_replica(const AuthContext& auth,
                                      const AddReplicaRequest& req,
                                      std::uint64_t now_unix_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "add_replica";
    if (role_ != NodeRole::leader) {
        res.error_code = "invalid_state";
        res.message = "node is not acting as cluster leader";
        return res;
    }
    const TrustStatus trust = verify_control_auth_locked(auth);
    if (trust != TrustStatus::trusted) {
        res.error_code = std::string(trust_status_name(trust));
        res.message = "add_replica rejected: " + res.error_code;
        return res;
    }
    if (req.worker_instance_id.empty() || req.endpoint.empty()) {
        res.error_code = "invalid_request";
        res.message = "worker_instance_id and endpoint are required";
        return res;
    }
    if (find_replica_index_locked(req.worker_instance_id) || find_replica_index_locked(req.endpoint)) {
        res.error_code = "duplicate_replica";
        res.message = "replica worker_instance_id or endpoint is already registered";
        return res;
    }

    const auto compat = check_compatibility(local_compat_, req.compatibility);
    if (!compat.ok) {
        res.error_code = "compat_mismatch";
        res.message = "replica failed pre-load compatibility gate";
        res.warnings = compat.reasons;
        return res;
    }

    const auto topo = select_cluster_topology(req.links, "replica", req.allow_tcp_fallback);
    if (!topo.ok) {
        res.error_code = "slow_link_refused";
        res.message = topo.reason;
        res.warnings = topo.warnings;
        res.payload_json = topo.to_json();
        return res;
    }

    ManagedReplica rep;
    rep.worker_instance_id = req.worker_instance_id;
    rep.endpoint = req.endpoint;
    rep.node_id = auth.caller_node_id;
    rep.state = req.start_healthy ? ReplicaLifecycle::healthy : ReplicaLifecycle::joining;
    rep.in_flight = 0;
    rep.topology = topo;
    rep.updated_at_unix_s = now_unix_s;
    replicas_.push_back(std::move(rep));

    res.ok = true;
    res.error_code = "ok";
    res.message = "replica added";
    res.warnings = topo.warnings;
    res.payload_json = topo.to_json();
    return res;
}

AgentResult ClusterAgent::mark_replica_healthy(const AuthContext& auth,
                                               std::string_view worker_or_endpoint,
                                               std::uint64_t now_unix_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "mark_replica_healthy";
    if (role_ != NodeRole::leader) {
        res.error_code = "invalid_state";
        res.message = "node is not acting as cluster leader";
        return res;
    }
    const TrustStatus trust = verify_control_auth_locked(auth);
    if (trust != TrustStatus::trusted) {
        res.error_code = std::string(trust_status_name(trust));
        res.message = "mark_replica_healthy rejected: " + res.error_code;
        return res;
    }
    const auto idx = find_replica_index_locked(worker_or_endpoint);
    if (!idx) {
        res.error_code = "not_found";
        res.message = "replica not found";
        return res;
    }
    if (!caller_owns_replica_locked(auth, replicas_[*idx])) {
        res.error_code = "forbidden";
        res.message = "caller does not own replica";
        return res;
    }
    if (replicas_[*idx].state != ReplicaLifecycle::joining &&
        replicas_[*idx].state != ReplicaLifecycle::healthy) {
        res.error_code = "invalid_state";
        res.message = "only joining or healthy replicas can be marked healthy";
        return res;
    }
    replicas_[*idx].state = ReplicaLifecycle::healthy;
    replicas_[*idx].updated_at_unix_s = now_unix_s;

    res.ok = true;
    res.error_code = "ok";
    res.message = "replica marked healthy";
    return res;
}

AgentResult ClusterAgent::drain_replica(const AuthContext& auth,
                                        std::string_view worker_or_endpoint,
                                        std::uint64_t now_unix_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "drain_replica";
    if (role_ != NodeRole::leader) {
        res.error_code = "invalid_state";
        res.message = "node is not acting as cluster leader";
        return res;
    }
    const TrustStatus trust = verify_control_auth_locked(auth);
    if (trust != TrustStatus::trusted) {
        res.error_code = std::string(trust_status_name(trust));
        res.message = "drain_replica rejected: " + res.error_code;
        return res;
    }
    const auto idx = find_replica_index_locked(worker_or_endpoint);
    if (!idx) {
        res.error_code = "not_found";
        res.message = "replica not found";
        return res;
    }
    if (!caller_owns_replica_locked(auth, replicas_[*idx])) {
        res.error_code = "forbidden";
        res.message = "caller does not own replica";
        return res;
    }
    replicas_[*idx].state = ReplicaLifecycle::draining;
    replicas_[*idx].updated_at_unix_s = now_unix_s;

    res.ok = true;
    res.error_code = "ok";
    res.message = "replica set to draining";
    return res;
}

AgentResult ClusterAgent::remove_replica(const AuthContext& auth,
                                         std::string_view worker_or_endpoint,
                                         bool force,
                                         std::uint64_t /*now_unix_s*/) {
    std::lock_guard<std::mutex> lock(mutex_);
    AgentResult res;
    res.op = "remove_replica";
    if (role_ != NodeRole::leader) {
        res.error_code = "invalid_state";
        res.message = "node is not acting as cluster leader";
        return res;
    }
    const TrustStatus trust = verify_control_auth_locked(auth);
    if (trust != TrustStatus::trusted) {
        res.error_code = std::string(trust_status_name(trust));
        res.message = "remove_replica rejected: " + res.error_code;
        return res;
    }
    const auto idx = find_replica_index_locked(worker_or_endpoint);
    if (!idx) {
        res.error_code = "not_found";
        res.message = "replica not found";
        return res;
    }
    if (!caller_owns_replica_locked(auth, replicas_[*idx])) {
        res.error_code = "forbidden";
        res.message = "caller does not own replica";
        return res;
    }
    if (!force && replicas_[*idx].state != ReplicaLifecycle::draining) {
        res.error_code = "not_draining";
        res.message = "replica must be drained before removal (or pass force=true)";
        return res;
    }
    if (!force && replicas_[*idx].in_flight > 0) {
        res.error_code = "in_flight_requests";
        res.message = "replica still has in-flight requests (wait until 0 or pass force=true)";
        return res;
    }
    replicas_.erase(replicas_.begin() + static_cast<std::ptrdiff_t>(*idx));

    res.ok = true;
    res.error_code = "ok";
    res.message = "replica removed";
    return res;
}

bool ClusterAgent::set_replica_in_flight(std::string_view worker_or_endpoint, std::uint64_t in_flight) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto idx = find_replica_index_locked(worker_or_endpoint);
    if (!idx) return false;
    replicas_[*idx].in_flight = in_flight;
    return true;
}

bool ClusterAgent::observe_mdns_peer(std::string_view node_id,
                                     std::string_view endpoint,
                                     std::string_view fingerprint,
                                     std::uint64_t now_unix_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    return allowlist_.record_discovered(node_id, endpoint, fingerprint, now_unix_s);
}

TrustStatus ClusterAgent::pin_peer_manual(const NodeIdentity& identity,
                                          std::string_view endpoint,
                                          std::string_view bearer_token,
                                          std::uint64_t now_unix_s) {
    std::lock_guard<std::mutex> lock(mutex_);
    return allowlist_.pin_peer(identity, endpoint, DiscoverySource::manual_pin, bearer_token, now_unix_s);
}

NodeRole ClusterAgent::role() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return role_;
}

std::vector<ManagedReplica> ClusterAgent::replicas() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return replicas_;
}

} // namespace strix::deploy
