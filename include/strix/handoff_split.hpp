#pragma once
// strix::handoff split: where to cut a cooperative prefill whose state is produced elsewhere (an RTX prefill service,
// another node) and imported by the decode device. Host only, header only, backend- and model-neutral.
//
// A cooperative import computes prompt rows [0, q) on the decode device (its own prefill, kept as a prefix-cache
// checkpoint at q) while the producer streams only rows [q, P) plus the fixed state; the import restores both. The
// cut q moves work between devices and never changes a bit of the state (both sides are exact by admission), so it
// may be chosen freely. Today the caller passes q by hand and the default is 0: every row crosses the link while the
// decode device idles. The link is the bound on 1 GbE (docs/rtx-state-import.md "Chunk encoding"), so the best cut
// balances the local prefill of [0, q) against the wire time of [q, P):
//
//   local(q)  = q / rate_local(q)                                      (measured local prefill curve, 0 at q = 0)
//   remote(q) = remote_fixed_s + max(wire(q), P / rate_remote)         (wire = bytes after the codec / goodput)
//   wire(q)   = ((P - q) x row_bytes / ratio_rows + fixed_bytes / ratio_fixed) / goodput
//   T(q)      = max(local(q), remote(q));  local only: T = local(P) (no import at all)
//
// Candidates: q = 0, unit, 2 unit, ... < P (q must be a checkpoint position of the consumer), plus local only when
// allowed. The smallest T wins; a tie keeps the smaller q (less work on the busier side). Rates interpolate
// piecewise linearly in log2(rows) and clamp at both ends. Every input is a receipt or a consumer-published fact
// (RtxStateLayout::row_bytes / fixed_bytes, strix/handoff_policy.hpp link classes and codec ratios).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::handoff {

struct RatePoint {
    std::uint64_t rows = 0;
    double tok_s = 0.0;
};

// Rate at `rows` from ascending points: piecewise linear in log2(rows), clamped. Empty points: 0.
[[nodiscard]] inline double split_rate_at(const std::vector<RatePoint>& points, double rows) noexcept {
    if (points.empty()) return 0.0;
    if (!(rows > static_cast<double>(points.front().rows))) return points.front().tok_s;
    for (std::size_t i = 1; i < points.size(); ++i) {
        if (rows <= static_cast<double>(points[i].rows)) {
            const double a = std::log2(static_cast<double>(points[i - 1].rows));
            const double b = std::log2(static_cast<double>(points[i].rows));
            const double t = b > a ? (std::log2(rows) - a) / (b - a) : 1.0;
            return points[i - 1].tok_s + t * (points[i].tok_s - points[i - 1].tok_s);
        }
    }
    return points.back().tok_s;
}

// "ROWS:TOK_S[,ROWS:TOK_S...]" (ascending rows, positive values). Throws std::invalid_argument naming `what`.
[[nodiscard]] inline std::vector<RatePoint> parse_rate_points(std::string_view text, std::string_view what) {
    std::vector<RatePoint> out;
    const auto bad = [&] { return std::invalid_argument(std::string(what) + " needs ROWS:TOK_S[,ROWS:TOK_S...] with ascending rows"); };
    while (!text.empty()) {
        const auto comma = text.find(',');
        const auto item = text.substr(0, comma);
        const auto colon = item.find(':');
        if (colon == std::string_view::npos) throw bad();
        RatePoint p;
        try {
            std::size_t used = 0;
            const std::string rows(item.substr(0, colon)), rate(item.substr(colon + 1));
            // stoull accepts a leading minus sign and wraps it into an unsigned value.
            if (rows.empty() || rows.find_first_not_of("0123456789") != std::string::npos) throw bad();
            p.rows = std::stoull(rows, &used);
            if (used != rows.size()) throw bad();
            p.tok_s = std::stod(rate, &used);
            if (used != rate.size()) throw bad();
        } catch (const std::invalid_argument&) { throw bad(); } catch (const std::out_of_range&) { throw bad(); }
        if (p.rows == 0 || !(p.tok_s > 0.0) || !std::isfinite(p.tok_s) || (!out.empty() && p.rows <= out.back().rows)) throw bad();
        out.push_back(p);
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
        if (text.empty()) throw bad();
    }
    if (out.empty()) throw bad();
    return out;
}

struct SplitModel {
    std::vector<RatePoint> local;     // the decode side's own prefill (one node, or the pair's curve); empty: none
    double rate_remote_tok_s = 0.0;   // producer prefill rate; 0 = the producer never bounds (link-bound)
    double row_bytes = 0.0;           // plain payload bytes of one state row (all row components)
    double fixed_bytes = 0.0;         // plain payload bytes of the fixed state
    double ratio_rows = 1.0, ratio_fixed = 1.0;  // plain / wire of the codec in use (>= 1; identity = 1)
    double goodput_MBps = 0.0;        // link payload rate
    double remote_fixed_s = 0.0;      // producer + import seconds not carried by the bytes (calibration, >= 0)
    std::uint64_t unit = 1;           // q granularity: the consumer's checkpoint interval
};

enum class SplitKind { remote_only, cooperative, local_only };

[[nodiscard]] inline const char* split_kind_name(SplitKind k) noexcept {
    return k == SplitKind::remote_only ? "remote-only" : k == SplitKind::cooperative ? "cooperative" : "local-only";
}

struct SplitPlan {
    SplitKind kind = SplitKind::remote_only;
    std::uint64_t local_rows = 0;  // q (0 for remote only; P for local only)
    double predicted_s = 0.0;      // max(local, remote) of the chosen q
    double local_s = 0.0, remote_s = 0.0;
    double remote_only_s = 0.0;    // the incumbent (q = 0)
    double local_only_s = 0.0;     // 0 when the model has no local curve
};

inline void validate(const SplitModel& m) {
    if (!std::isfinite(m.goodput_MBps) || !std::isfinite(m.row_bytes) || !std::isfinite(m.fixed_bytes) ||
        !std::isfinite(m.ratio_rows) || !std::isfinite(m.ratio_fixed) || !std::isfinite(m.remote_fixed_s) ||
        !std::isfinite(m.rate_remote_tok_s) || !(m.goodput_MBps > 0.0) || !(m.row_bytes >= 0.0) || !(m.fixed_bytes >= 0.0) || !(m.ratio_rows >= 1.0) ||
        !(m.ratio_fixed >= 1.0) || !(m.remote_fixed_s >= 0.0) || !(m.rate_remote_tok_s >= 0.0) || m.unit == 0)
        throw std::invalid_argument("handoff split model: goodput > 0, bytes >= 0, codec ratios >= 1, unit > 0");
    for (std::size_t i = 0; i < m.local.size(); ++i)
        if (m.local[i].rows == 0 || !(m.local[i].tok_s > 0.0) || !std::isfinite(m.local[i].tok_s) || (i && m.local[i].rows <= m.local[i - 1].rows))
            throw std::invalid_argument("handoff split model: local rates need ascending rows and positive tok/s");
}

[[nodiscard]] inline double split_local_s(const SplitModel& m, std::uint64_t q) noexcept {
    if (q == 0) return 0.0;
    const double rate = split_rate_at(m.local, static_cast<double>(q));
    return rate > 0.0 ? static_cast<double>(q) / rate : HUGE_VAL;
}

[[nodiscard]] inline double split_remote_s(const SplitModel& m, std::uint64_t position, std::uint64_t q) noexcept {
    const double rows = static_cast<double>(position - std::min(q, position));
    const double wire_bytes = rows * m.row_bytes / m.ratio_rows + m.fixed_bytes / m.ratio_fixed;
    const double wire_s = wire_bytes / (m.goodput_MBps * 1.0e6);
    const double compute_s = m.rate_remote_tok_s > 0.0 ? static_cast<double>(position) / m.rate_remote_tok_s : 0.0;
    return m.remote_fixed_s + std::max(wire_s, compute_s);
}

// `position` = rows the import covers (P: the consumer computes the last prompt row itself). `allow_local_only`: a
// router that may skip the producer entirely; a producer that was already asked to prefill passes false.
[[nodiscard]] inline SplitPlan choose_split(const SplitModel& m, std::uint64_t position, bool allow_local_only) {
    validate(m);
    if (position == 0) throw std::invalid_argument("handoff split: position must be positive");
    SplitPlan best;
    best.remote_only_s = split_remote_s(m, position, 0);
    best.remote_s = best.predicted_s = best.remote_only_s;
    if (!m.local.empty()) {
        best.local_only_s = split_local_s(m, position);
        for (std::uint64_t q = m.unit; q < position; q += m.unit) {
            const double l = split_local_s(m, q), r = split_remote_s(m, position, q);
            const double t = std::max(l, r);
            if (t < best.predicted_s) {
                best.kind = SplitKind::cooperative;
                best.local_rows = q;
                best.predicted_s = t;
                best.local_s = l;
                best.remote_s = r;
            }
            // Stop before the next checkpoint reaches P or wraps uint64_t.
            if (m.unit >= position - q) break;
        }
        if (allow_local_only && best.local_only_s < best.predicted_s) {
            best.kind = SplitKind::local_only;
            best.local_rows = position;
            best.predicted_s = best.local_s = best.local_only_s;
            best.remote_s = 0.0;
        }
    }
    return best;
}

}  // namespace strix::handoff
