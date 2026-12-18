#pragma once
// Pair agreement on the effective hybrid head (strix/weight/hybrid_rot_lut_overlay.hpp), host-only and backend-neutral.
//
// A hybrid head can decline on one rank only (device memory, a window outside the pack's head, a payload that does not
// verify) and the family then keeps its incumbent head there. Two ranks must never serve one vocabulary from different
// heads, so the family stages the overlay head next to the incumbent, exchanges one fixed-size StagedHead per rank and
// runs decide() on both words BEFORE it releases the incumbent:
//
//   none     neither rank asked for the hybrid head: nothing to do.
//   commit   both ranks staged the same head (pack content digest, role, arithmetic, wide route, routed tag) over
//            windows that tile the vocabulary: both release the incumbent head.
//   decline  at least one rank has no staged head: every rank frees what it staged and keeps the incumbent head (the
//            EXACT reference path), so the pair is never mixed.
//   refuse   the ranks staged different heads (same path, other content, or another role / arithmetic), or disagree on the
//            request itself: the load fails on both ranks with the same reason.
//
// decide() is symmetric: both ranks hold the same two words and compute the same verdict and reason. The wire form is
// 16 32-bit words so a family sends it with its own host exchange. Home: shared (family-neutral).
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace strix::weight::hybrid_rot_lut {

inline constexpr std::string_view kAgreementIdentity = "hybrid-rot-lut-head-agreement-v1";
inline constexpr std::uint32_t kAgreementMagic = 0x31415248U;  // "HRA1"
inline constexpr std::size_t kAgreementWords = 16U;
using AgreementWords = std::array<std::uint32_t, kAgreementWords>;

[[nodiscard]] constexpr std::uint32_t fnv1a32(std::string_view text, std::uint32_t seed = 2166136261U) noexcept {
    for (const char ch : text) seed = (seed ^ static_cast<std::uint8_t>(ch)) * 16777619U;
    return seed;
}

// What one rank holds after it staged the overlay head and verified its window (the incumbent head still resident).
struct StagedHead {
    unsigned rank = 0;
    bool requested = false;          // the hybrid pack request is on on this rank
    bool staged = false;             // a head window is resident and verified; false: declined (its record is written)
    Role role = Role::unknown;       // the pack label of the staged head
    WideRoute wide = WideRoute::off;
    std::uint32_t window_first = 0, window_count = 0;  // this rank's vocabulary rows
    std::uint32_t arithmetic = 0;    // arithmetic_word(): pack identity, head tensor and entry width
    std::uint32_t routed_tag = 0;    // the family's routed-replacement tag (0: none); both ranks must hold the same one
    Digest256 content{};             // the whole pack's content identity
};

// The arithmetic of a staged head: the pack identity label, the tensor it serves and its entry width.
[[nodiscard]] inline std::uint32_t arithmetic_word(std::string_view pack_identity, std::string_view tensor, unsigned bits) {
    std::uint32_t h = fnv1a32(pack_identity);
    h = fnv1a32("|", h);
    h = fnv1a32(tensor, h);
    h = fnv1a32("|", h);
    return fnv1a32(std::to_string(bits), h);
}

[[nodiscard]] inline std::string content_hex(const Digest256& digest, std::size_t digits = 64U) {
    constexpr std::string_view hex = "0123456789abcdef";
    std::string out;
    for (const std::uint8_t byte : digest.bytes) {
        if (out.size() >= digits) break;
        out += hex[byte >> 4U];
        if (out.size() < digits) out += hex[byte & 15U];
    }
    return out;
}

namespace detail {
[[nodiscard]] constexpr std::uint32_t agreement_check(const AgreementWords& w) noexcept {
    std::uint32_t h = 2166136261U;
    for (std::size_t i = 0; i + 1U < w.size(); ++i)
        for (unsigned shift = 0; shift < 32U; shift += 8U) h = (h ^ ((w[i] >> shift) & 0xFFU)) * 16777619U;
    return h;
}
}  // namespace detail

// [0] magic, [1] rank | requested << 8 | staged << 9 | role << 16 | wide << 24, [2] window first, [3] window count,
// [4] arithmetic, [5] routed tag, [6..13] content digest, [14] reserved, [15] check word.
[[nodiscard]] inline AgreementWords encode(const StagedHead& s) noexcept {
    AgreementWords w{};
    w[0] = kAgreementMagic;
    w[1] = (s.rank & 0xFFU) | (s.requested ? 1U << 8U : 0U) | (s.staged ? 1U << 9U : 0U) |
           (static_cast<std::uint32_t>(s.role) << 16U) | (static_cast<std::uint32_t>(s.wide) << 24U);
    w[2] = s.window_first;
    w[3] = s.window_count;
    w[4] = s.arithmetic;
    w[5] = s.routed_tag;
    for (std::size_t i = 0; i < 8U; ++i)
        w[6U + i] = std::uint32_t{s.content.bytes[4U * i]} | (std::uint32_t{s.content.bytes[4U * i + 1U]} << 8U) |
                    (std::uint32_t{s.content.bytes[4U * i + 2U]} << 16U) | (std::uint32_t{s.content.bytes[4U * i + 3U]} << 24U);
    w[15] = detail::agreement_check(w);
    return w;
}
// False for a word with a wrong magic, check word or out-of-range enum (a peer that is not running this exchange).
[[nodiscard]] inline bool decode(const AgreementWords& w, StagedHead& out) noexcept {
    if (w[0] != kAgreementMagic || w[15] != detail::agreement_check(w) || w[14] != 0U) return false;
    const std::uint32_t role = (w[1] >> 16U) & 0xFFU, wide = (w[1] >> 24U) & 0xFFU;
    if (role > static_cast<std::uint32_t>(Role::unknown) || wide > static_cast<std::uint32_t>(WideRoute::f16)) return false;
    out = {};
    out.rank = w[1] & 0xFFU;
    out.requested = (w[1] & (1U << 8U)) != 0U;
    out.staged = (w[1] & (1U << 9U)) != 0U;
    out.role = static_cast<Role>(role);
    out.wide = static_cast<WideRoute>(wide);
    out.window_first = w[2];
    out.window_count = w[3];
    out.arithmetic = w[4];
    out.routed_tag = w[5];
    for (std::size_t i = 0; i < 8U; ++i)
        for (unsigned b = 0; b < 4U; ++b) out.content.bytes[4U * i + b] = static_cast<std::uint8_t>((w[6U + i] >> (8U * b)) & 0xFFU);
    return true;
}

enum class Verdict : std::uint8_t { none, commit, decline, refuse };
[[nodiscard]] constexpr std::string_view verdict_name(Verdict v) noexcept {
    switch (v) {
        case Verdict::none: return "none";
        case Verdict::commit: return "commit";
        case Verdict::decline: return "decline";
        case Verdict::refuse: break;
    }
    return "refuse";
}
struct Decision {
    Verdict verdict = Verdict::none;
    std::string reason;  // empty for none / commit
};

// The pure decision over the two ranks' words (see the file comment). `a` and `b` are in any order: the result is the same.
// `vocab` > 0 additionally requires the two windows to tile [0, vocab) (rank 0 first, then rank 1, equal counts).
[[nodiscard]] inline Decision decide(const StagedHead& a, const StagedHead& b, std::uint64_t vocab = 0U) {
    const StagedHead& lo = a.rank <= b.rank ? a : b;
    const StagedHead& hi = a.rank <= b.rank ? b : a;
    const auto rank = [](const StagedHead& s) { return "rank " + std::to_string(s.rank); };
    if (lo.rank == hi.rank) return {Verdict::refuse, "two ranks report the same rank id " + std::to_string(lo.rank)};
    if (!lo.requested && !hi.requested) return {Verdict::none, {}};
    if (lo.requested != hi.requested)
        return {Verdict::refuse, "the ranks disagree on the hybrid head request (" + rank(lo) + (lo.requested ? " asks, " : " is off, ") +
                                     rank(hi) + (hi.requested ? " asks)" : " is off)")};
    if (!lo.staged || !hi.staged) {
        std::string who;
        if (!lo.staged) who = rank(lo);
        if (!hi.staged) who += (who.empty() ? "" : " and ") + rank(hi);
        return {Verdict::decline, who + (lo.staged || hi.staged ? " declined the hybrid head: every rank keeps the incumbent head"
                                                                  : " declined the hybrid head: the incumbent head stays")};
    }
    if (lo.content.bytes != hi.content.bytes)
        return {Verdict::refuse, "the ranks hold different hybrid pack content (" + content_hex(lo.content, 16U) + " vs " +
                                     content_hex(hi.content, 16U) + ")"};
    if (lo.role != hi.role)
        return {Verdict::refuse, "the ranks serve the hybrid head under different roles (" + std::string(role_name(lo.role)) + " vs " +
                                     std::string(role_name(hi.role)) + ")"};
    if (lo.arithmetic != hi.arithmetic) return {Verdict::refuse, "the ranks hold different hybrid head arithmetic or tensor"};
    if (lo.wide != hi.wide) return {Verdict::refuse, "the ranks run different hybrid wide routes"};
    if (lo.routed_tag != hi.routed_tag) return {Verdict::refuse, "the ranks hold different routed-replacement tags"};
    if (lo.window_count == 0U || lo.window_count != hi.window_count || lo.window_first != 0U ||
        hi.window_first != lo.window_count || (vocab != 0U && std::uint64_t{lo.window_count} * 2U != vocab))
        return {Verdict::refuse, "the ranks' head windows do not tile the vocabulary"};
    return {Verdict::commit, {}};
}

// The request both ranks must share before either loads: what the pack is asked to do, never where it lives (device peers
// may mount the same pack under different paths; its content is agreed after the load). Empty for an off request.
[[nodiscard]] inline std::string request_identity(const Request& r) {
    if (!r.on()) return {};
    std::string out = "hybrid-head-request roles=" + roles_text(r.roles) + " tier=" + std::string(tier_word(r.tier)) +
                      " wide=" + (r.wide == WideRoute::f16 ? "f16" : "off") + " routed=" +
                      ((r.routed || r.routed275) ? std::string(routed_word(r)) : std::string("incumbent")) +
                      (r.exact_opt_in ? " exact_opt_in=1" : "");
    if (r.pin) out += " pin=" + content_hex(*r.pin, 32U);
    if (r.checkpoint) out += " checkpoint=" + content_hex(*r.checkpoint, 32U);
    return out;
}

// The identity both ranks must share, for receipts, the pair hello and the prefix identity. Excludes the per-rank window.
// Empty when the head is not staged.
[[nodiscard]] inline std::string identity_text(const StagedHead& s) {
    if (!s.requested || !s.staged) return {};
    char arith[9];
    constexpr std::string_view hex = "0123456789abcdef";
    for (unsigned i = 0; i < 8U; ++i) arith[i] = hex[(s.arithmetic >> (28U - 4U * i)) & 15U];
    arith[8] = '\0';
    return "hybrid-head role=" + std::string(role_name(s.role)) + " arithmetic=" + arith + " content=" + content_hex(s.content, 32U) +
           " wide=" + (s.wide == WideRoute::f16 ? "f16" : "off") + " routed=" + std::to_string(s.routed_tag);
}

}  // namespace strix::weight::hybrid_rot_lut
