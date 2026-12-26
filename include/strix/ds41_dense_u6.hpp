#pragma once

// Opt-in onfly U6 dense route of the DS41 HIP decode (STRIX_DS41_DENSE_U6, serve --dense-u6-onfly): at load, the dense
// Q8_0 x A8 site tensors of a native Q8_0 checkpoint are requantized to 6-bit codes (requant_q8_to_u6, identity
// ds41-dense-u6-rtn-v1) and packed into U6 rows (pack_rows), the form the packed-overlay sites already read
// (Q8A8View::packed = 6: q8_0_a8 and rn_wide U6 kernels). Bit-changing and unqualified (no quality gate run): opt-in
// only, default off; off leaves every load and kernel unchanged. STRIX_DS41_BASELINE=1 resolves it off.
// Host-only: no HIP types.

#include "strix/ds41_packed.hpp"
#include "strix/env_flags.hpp"

#include <cmath>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::ds41::dense_u6 {

// off: Q8_0 as loaded. dense: the attention and shared-expert sites (q_a, kv, q_b, o_a, o_b, shexp gate/up/down).
// head: dense plus the LM head (output.weight; the drafter's head reads the same rows).
enum class Mode : int { off = 0, dense = 1, head = 2 };

// STRIX_DS41_DENSE_U6 = 0 (default) | 1 | head; any other value is refused.
[[nodiscard]] inline Mode mode_from_env() {
    const char* raw = ::strix::envcfg::text("STRIX_DS41_DENSE_U6");
    const std::string_view v = raw != nullptr ? raw : "";
    Mode m = Mode::off;
    if (v.empty() || v == "0" || v == "off") m = Mode::off;
    else if (v == "1" || v == "on" || v == "dense") m = Mode::dense;
    else if (v == "head") m = Mode::head;
    else throw std::invalid_argument("STRIX_DS41_DENSE_U6: expected 0, 1 or head, got '" + std::string(v) + "'");
    const char* baseline = ::strix::envcfg::text("STRIX_DS41_BASELINE");
    if (m != Mode::off && baseline != nullptr && baseline[0] != '\0' && baseline[0] != '0') {
        std::fprintf(stderr, "ds41 dense u6: off (STRIX_DS41_BASELINE)\n");
        m = Mode::off;
    }
    return m;
}

// The tensors the mode converts (when they are Q8_0 and not already packed from an overlay).
[[nodiscard]] inline bool site(std::string_view n, Mode m) {
    if (m == Mode::off) return false;
    if (n == "output.weight") return m == Mode::head;
    return n.ends_with("attn_q_a.weight") || n.ends_with("attn_q_b.weight") || n.ends_with("attn_kv.weight") ||
           n.ends_with("attn_output_a.weight") || n.ends_with("attn_output_b.weight") || n.ends_with("_shexp.weight");
}

// Suffix of the weight identity (empty when off): keeps the prefix-cache namespace and the pair agreement apart.
[[nodiscard]] inline std::string identity_suffix(Mode m) {
    if (m == Mode::off) return {};
    return std::string(";") + dense_u6_identity + (m == Mode::head ? "+head" : "");
}

// The packed U6 rows of a Q8_0 range (whole rows of `width`), accumulating the requantization statistics.
[[nodiscard]] inline std::vector<std::uint8_t> convert(std::span<const std::uint8_t> q8, std::size_t width, RequantU6Stats& stats) {
    const auto emulated = requant_q8_to_u6(q8, &stats);
    return pack_rows(emulated, width, PackedChoice{PackedKind::u6, {}}, PackedLayout::interleaved);
}

// One load summary line.
inline void report(const char* who, Mode m, std::size_t tensors, std::uint64_t q8_bytes, std::uint64_t u6_bytes, const RequantU6Stats& s) {
    if (m == Mode::off) return;
    std::fprintf(stderr,
                 "%s: dense u6 onfly (%s%s): %zu tensors, %.1f MiB Q8_0 -> %.1f MiB U6, %.2f %% blocks requantized, "
                 "rel rms err %.3e (bit-changing, unqualified)\n",
                 who, dense_u6_identity, m == Mode::head ? "+head" : "", tensors, static_cast<double>(q8_bytes) / 1048576.0,
                 static_cast<double>(u6_bytes) / 1048576.0, s.blocks ? 100.0 * static_cast<double>(s.requantized) / static_cast<double>(s.blocks) : 0.0,
                 s.ref2 > 0.0 ? std::sqrt(s.err2 / s.ref2) : 0.0);
}

}  // namespace strix::ds41::dense_u6
