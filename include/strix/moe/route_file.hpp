#pragma once
// MoE route record / replay / null tap: the engine side of the FAST gate v2 (docs: tools/strix-gate/README.md,
// "FAST gate v2"). Backend-neutral host code. A backend binds it in one place: after its router wrote the selected
// expert ids and weights of a call, it copies them to host, calls RouteTap::on_call and copies them back when that
// returns true. With no switch set the tap is inactive and the backend copies nothing.
//
//   STRIX_MOE_ROUTES_OUT=FILE   record free-running ids and weights after any null nudge; with replay, record the
//                               arm's own ids and weights before replay for diagnostics
//   STRIX_MOE_ROUTES_IN=FILE    replay: overwrite ids and weights with the recorded ones, call by call; the layer,
//                               row count and top-k of every call must match the record (else std::runtime_error).
//                               One exception, row-sequence replay: when a call has the record's layer and top-k but
//                               another row count (the arm splits the same token rows into other calls), every
//                               layer replays its own row stream in order from there on and the receipt gains
//                               "rechunked_calls". Only the reference's FINAL layer (greatest layer index) may then be
//                               a trimmed prompt tail, aligned on the end of the arm's first call of that layer; the
//                               receipt counts "tail_unreferenced_rows" (arm rows left on their own routes) and
//                               "tail_dropped_rows" (reference rows not replayed). The gate bounds all three.
//   STRIX_MOE_ROUTE_NULL=L:SEED one-ulp null control: every selected weight of layer L moves by one FP32 ulp, up or
//                               down by a seeded hash (applied after replay)
//   STRIX_MOE_ROUTE_STATS=1     statistics only (never changes ids or weights): per layer the calls, rows, assignments,
//                               distinct experts per call (u_sum) and the rows a one-expert-per-tile grouped GEMM pads
//                               at tile heights 16 and 64; per call width (rows) the calls, u_sum and assignments
//                               (at most kRouteStatsMaxWidths distinct widths, the rest fold into "other"). Adds a
//                               "stats":{...} object to the exit line below. An engine that publishes call views
//                               (RouteViewScope) counts only live rows (cohort padding is never counted) and adds
//                               "padding_rows", "union_bytes" and "visits":[{"visit":V,"image":I,"phase":..,
//                               "route":..,"format":..,"expert_bytes":..,"calls":..,"rows":..,"assignments":..,
//                               "u_sum":..,"pad16":..,"pad64":..,"union_bytes":..}] (u_sum x expert_bytes per call).
//                               A server also returns the receipt in its status view (route_stats_status()).
//   STRIX_MOE_ROUTE_HIST=FILE   route / mass histogram (never changes ids or weights): per (layer, expert) the routed
//                               rows, the sum of the selected weights (mass) and the sum of their squares, after
//                               replay and null; written to FILE as one strix-route-hist/v1 JSON object when the
//                               segment closes (process exit, or the next "{seq}" segment; "{seq}" is resolved as for
//                               the route files). The receipt gains "hist":{"path":..,"cells":..}. A recorded
//                               strix-route-file/v1 gives the same histogram offline (RouteTap::histogram_of_file).
//
// File strix-route-file/v1 (little-endian): 16-byte header "STXROUT1", u32 version 1, u32 0; then per call
// u32 layer, u32 rows, u32 top_k, u32 0, u32 ids[rows * top_k], f32 weights[rows * top_k] (row-major).
// At exit the process tap prints one line `strix-route-file/v1 {json}` on stderr: records written / consumed,
// local route flips per layer (the arm's own ids vs the replayed ones) and the null's nudge count; with
// STRIX_MOE_ROUTE_STATS=1 also "stats":{"layers":[{"layer":L,"calls":..,"rows":..,"assignments":..,"u_sum":..,
// "pad16":..,"pad64":..}],"widths":[{"rows":M,"calls":..,"assignments":..,"u_sum":..}],"other":{...}}.
//
// Sequence segments (one process, several prompts): when STRIX_MOE_ROUTES_OUT or _IN contains "{seq}", the engine calls
// route_tap_sequence(i) before prompt i (0, 1, ...). Each sequence is its own segment: "{seq}" becomes i in both paths,
// every counter (records, flips, null index, stats) restarts and the closing segment prints its own receipt line. A
// process that runs N sequences writes the same files and receipts as N processes that each run one of them with the
// path written out. Without "{seq}" route_tap_sequence() changes nothing (one file and one receipt per process).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/env_flags.hpp"

namespace strix::moe {

inline constexpr char kRouteFileMagic[8] = {'S', 'T', 'X', 'R', 'O', 'U', 'T', '1'};
inline constexpr std::uint32_t kRouteFileVersion = 1;
inline constexpr std::uint32_t kRouteMaxTopK = 64;
inline constexpr std::size_t kRouteStatsMaxWidths = 64;

struct RouteRecordHeader {
    std::uint32_t layer = 0, rows = 0, top_k = 0, flags = 0;
};

// Ids of the set a[0..k) that are missing from b[0..k) (order-free; both sets of one row).
inline std::uint32_t route_set_diff(const std::uint32_t* a, const std::uint32_t* b, std::uint32_t k) {
    std::uint32_t missing = 0;
    for (std::uint32_t i = 0; i < k; ++i)
        if (std::find(b, b + k, a[i]) == b + k) ++missing;
    return missing;
}

inline std::uint64_t route_mix64(std::uint64_t x) {  // splitmix64 finaliser
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

// One FP32 ulp up or down (sign from the seeded hash of index); finite in, finite out; zero moves to +-denorm min.
inline float route_ulp_nudge(float w, std::uint64_t seed, std::uint64_t index) {
    const bool up = (route_mix64(seed ^ route_mix64(index)) & 1U) != 0U;
    const float to = up ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
    const float out = std::nextafter(w, to);
    return std::isfinite(out) ? out : w;
}

// One router call: distinct experts and the rows a grouped tile (one expert per tile) pads at heights 16 and 64.
struct RouteCallStats {
    std::uint32_t assignments = 0, u = 0, pad16 = 0, pad64 = 0;
};

// Pure: ids is rows x top_k row-major. scratch is reused between calls (the tap keeps one; no allocation after warm-up).
inline RouteCallStats route_call_stats(const std::uint32_t* ids, std::uint32_t rows, std::uint32_t top_k,
                                       std::vector<std::uint32_t>& scratch) {
    RouteCallStats r;
    const std::size_t n = static_cast<std::size_t>(rows) * top_k;
    r.assignments = static_cast<std::uint32_t>(n);
    scratch.assign(ids, ids + n);
    std::sort(scratch.begin(), scratch.end());
    for (std::size_t i = 0; i < n;) {
        std::size_t j = i;
        while (j < n && scratch[j] == scratch[i]) ++j;
        const auto c = static_cast<std::uint32_t>(j - i);
        ++r.u;
        r.pad16 += (16U - c % 16U) % 16U;
        r.pad64 += (64U - c % 64U) % 64U;
        i = j;
    }
    return r;
}
inline RouteCallStats route_call_stats(const std::uint32_t* ids, std::uint32_t rows, std::uint32_t top_k) {
    std::vector<std::uint32_t> scratch;
    return route_call_stats(ids, rows, top_k, scratch);
}

// Route / mass histogram strix-route-hist/v1 (plain data, pure): per (layer, expert) the rows routed to the expert,
// the sum of their selected weights (mass) and of the squared weights, accumulated in call order in FP64. A requant
// or placement study reads which experts carry the mass of a workload; the moments of an expert's inputs weigh by it.
struct RouteExpertMass {
    std::uint64_t rows = 0;
    double mass = 0.0, mass2 = 0.0;
    bool operator==(const RouteExpertMass&) const = default;
};
struct RouteHistogram {
    std::map<std::pair<std::uint32_t, std::uint32_t>, RouteExpertMass> cells;  // (layer, expert)
    std::uint64_t calls = 0, rows = 0;
    // ids / weights: one router call, rows x top_k row-major.
    void add(std::uint32_t layer, std::uint32_t call_rows, std::uint32_t top_k, const std::uint32_t* ids, const float* weights) {
        ++calls;
        rows += call_rows;
        const std::size_t n = std::size_t{call_rows} * top_k;
        for (std::size_t i = 0; i < n; ++i) {
            auto& c = cells[{layer, ids[i]}];
            const double w = weights[i];
            ++c.rows;
            c.mass += w;
            c.mass2 += w * w;
        }
    }
    // {"format":"strix-route-hist/v1","calls":..,"rows":..,"cells":[[layer,expert,rows,mass,mass2],...]} in
    // (layer, expert) order; masses printed with 17 significant digits (round-trip).
    [[nodiscard]] std::string json() const {
        std::string s = "{\"format\":\"strix-route-hist/v1\",\"calls\":" + std::to_string(calls) + ",\"rows\":" + std::to_string(rows) +
                        ",\"cells\":[";
        bool first = true;
        char number[64];
        for (const auto& [key, c] : cells) {
            s += first ? "[" : ",[";
            first = false;
            s += std::to_string(key.first) + "," + std::to_string(key.second) + "," + std::to_string(c.rows) + ",";
            std::snprintf(number, sizeof(number), "%.17g", c.mass);
            s += number;
            s += ",";
            std::snprintf(number, sizeof(number), "%.17g", c.mass2);
            s += number;
            s += "]";
        }
        return s + "]}";
    }
    bool operator==(const RouteHistogram&) const = default;
};

// Accumulated sums (plain data). Layer rows carry pad16 / pad64; width rows are keyed by the call's row count.
struct RouteStatsSums {
    std::uint64_t calls = 0, rows = 0, assignments = 0, u_sum = 0, pad16 = 0, pad64 = 0;
};

// The engine's view of one router call, published around its MoE dispatch with RouteViewScope (no scope: the call
// counts every row under its physical layer, as before). Only the statistics read it; record / replay / null always
// see every row of the call.
//   live_rows    rows that belong to a request; the rows after them (empty or not admitted cohort slots, width-class
//                padding) are never counted. kRouteAllRows: every row is live.
//   keyed        also count the call under (visit, image, phase, route): visit = the layer visit of the forward
//                (a model that runs a physical layer twice has two visits), image = the expert image the experts
//                read, expert_bytes = the weight bytes one expert of that image streams (format-exact), so
//                union_bytes = u * expert_bytes is the expert weight traffic the call needs at its route union.
inline constexpr std::uint32_t kRouteAllRows = 0xFFFFFFFFU;
struct RouteCallView {
    std::uint32_t live_rows = kRouteAllRows;
    bool keyed = false;
    std::uint32_t visit = 0, image = 0;
    std::uint64_t expert_bytes = 0;
    const char* format = "";
    const char* phase = "";
    const char* route = "";
};

// Publishes a RouteCallView for the router calls of the current thread until it leaves scope (nests). An engine
// constructs it only while a tap is active, so an inactive tap costs nothing.
class RouteViewScope {
public:
    explicit RouteViewScope(const RouteCallView& view) noexcept : view_(view), previous_(slot()) { slot() = &view_; }
    ~RouteViewScope() { slot() = previous_; }
    RouteViewScope(const RouteViewScope&) = delete;
    RouteViewScope& operator=(const RouteViewScope&) = delete;
    static const RouteCallView* current() noexcept { return slot(); }

private:
    static const RouteCallView*& slot() noexcept {
        thread_local const RouteCallView* current = nullptr;
        return current;
    }
    RouteCallView view_;
    const RouteCallView* previous_;
};

inline constexpr std::size_t kRouteStatsMaxVisits = 4096;
struct RouteVisitKey {
    std::uint32_t visit = 0, image = 0;
    std::string phase, route;
    bool operator<(const RouteVisitKey& o) const {
        if (visit != o.visit) return visit < o.visit;
        if (image != o.image) return image < o.image;
        if (phase != o.phase) return phase < o.phase;
        return route < o.route;
    }
};
struct RouteVisitSums {
    RouteStatsSums sums;
    std::uint64_t expert_bytes = 0, union_bytes = 0;
    std::string format;
};
struct RouteStats {
    std::map<std::uint32_t, RouteStatsSums> layers;
    std::map<std::uint32_t, RouteStatsSums> widths;  // keyed by live rows (at most kRouteStatsMaxWidths entries)
    RouteStatsSums other;                            // widths beyond the cap
    // Filled only by calls that carry a RouteViewScope.
    bool viewed = false;
    std::uint64_t padding_rows = 0;                  // rows past live_rows, never counted
    std::map<RouteVisitKey, RouteVisitSums> visits;  // keyed calls (at most kRouteStatsMaxVisits entries)
    RouteVisitSums other_visits;                     // keyed calls beyond the cap
    std::uint64_t union_bytes = 0;                   // every keyed call
};

struct RouteTapConfig {
    std::string out_path, in_path;
    std::string hist_path;  // STRIX_MOE_ROUTE_HIST: reads ids and weights, never writes them back
    bool null_on = false;
    bool stats_on = false;
    std::uint32_t null_layer = 0;
    std::uint64_t null_seed = 0;
    bool active() const { return !out_path.empty() || !in_path.empty() || null_on || stats_on || !hist_path.empty(); }
    // Statistics only: the tap never writes ids or weights back and reads only the ids (a histogram reads the weights).
    bool stats_only() const { return stats_on && out_path.empty() && in_path.empty() && !null_on && hist_path.empty(); }
};

// "L:SEED" (or "L", seed 0); refuses anything else.
inline void parse_route_null(const std::string& text, RouteTapConfig& c) {
    const auto colon = text.find(':');
    const auto layer = text.substr(0, colon);
    const auto seed = colon == std::string::npos ? std::string("0") : text.substr(colon + 1);
    const auto digits = [](const std::string& s) {
        return !s.empty() && s.size() <= 19 && std::all_of(s.begin(), s.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
    };
    if (!digits(layer) || !digits(seed) || std::stoull(layer) > 0xFFFFFFFFULL)
        throw std::invalid_argument("STRIX_MOE_ROUTE_NULL must be LAYER or LAYER:SEED (decimal), got '" + text + "'");
    c.null_on = true;
    c.null_layer = static_cast<std::uint32_t>(std::stoull(layer));
    c.null_seed = std::stoull(seed);
}

inline RouteTapConfig route_tap_config_from_env() {
    RouteTapConfig c;
    if (const char* v = envcfg::text("STRIX_MOE_ROUTES_OUT"); v && *v) c.out_path = v;
    if (const char* v = envcfg::text("STRIX_MOE_ROUTES_IN"); v && *v) c.in_path = v;
    if (const char* v = envcfg::text("STRIX_MOE_ROUTE_NULL"); v && *v) parse_route_null(v, c);
    c.stats_on = envcfg::flag("STRIX_MOE_ROUTE_STATS", false, EnvFlagMatch::exact);
    if (const char* v = envcfg::text("STRIX_MOE_ROUTE_HIST"); v && *v) c.hist_path = v;
    if (!c.out_path.empty() && c.out_path == c.in_path)
        throw std::invalid_argument("STRIX_MOE_ROUTES_OUT and STRIX_MOE_ROUTES_IN name the same file");
    if (!c.hist_path.empty() && (c.hist_path == c.out_path || c.hist_path == c.in_path))
        throw std::invalid_argument("STRIX_MOE_ROUTE_HIST names a route file");
    return c;
}

class RouteTap {
public:
    explicit RouteTap(RouteTapConfig config)
        : out_pattern_(config.out_path), in_pattern_(config.in_path), hist_pattern_(config.hist_path), config_(std::move(config)) {
        open_segment(0);
    }
    RouteTap(const RouteTap&) = delete;
    RouteTap& operator=(const RouteTap&) = delete;

    bool active() const { return config_.active(); }
    const RouteTapConfig& config() const { return config_; }
    // True when a path names "{seq}": route_tap_sequence() then starts a new segment per prompt.
    bool segmented() const { return has_seq(out_pattern_) || has_seq(in_pattern_) || has_seq(hist_pattern_); }
    std::uint64_t sequence() const { return seq_; }

    // Starts sequence `seq` (call before the prompt's first router call). Segmented: the current segment prints its
    // receipt line (the same line a process prints at exit) and every counter restarts on the new paths. Not
    // segmented, inactive or the current sequence: nothing changes. `sink` receives the closing receipt.
    template <class Sink> void sequence(std::uint64_t seq, Sink&& sink) {
        if (!active() || !segmented() || seq == seq_) return;
        sink(receipt());
        write_histogram();
        std::lock_guard<std::mutex> lock(mutex_);
        if (out_.is_open()) {
            out_.close();
            if (!out_) throw std::runtime_error("route tap: close failed on " + config_.out_path);
        }
        if (in_.is_open()) in_.close();
        out_ = std::ofstream();
        in_ = std::ifstream();
        out_records_ = out_rows_ = in_total_ = in_consumed_ = in_rows_ = nudged_ = null_index_ = 0;
        flips_.clear();
        rechunk_ = false;
        rechunked_calls_ = tail_unreferenced_ = tail_dropped_ = 0;
        pending_.clear();
        stats_ = RouteStats{};
        hist_ = RouteHistogram{};
        seq_ = seq;
        open_segment(seq);
    }
    const RouteStats& stats() const { return stats_; }  // not locked: read after the calls
    const RouteHistogram& histogram() const { return hist_; }  // not locked: read after the calls
    // Writes the current segment's histogram to its STRIX_MOE_ROUTE_HIST file (no-op without one). The process tap
    // calls it at exit and when a "{seq}" segment closes.
    void write_histogram() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (config_.hist_path.empty()) return;
        std::ofstream f(config_.hist_path, std::ios::binary | std::ios::trunc);
        f << hist_.json() << '\n';
        if (!f) throw std::runtime_error("route tap: cannot write the histogram " + config_.hist_path);
    }

    // ids / weights: host copies of one router call, rows x top_k row-major. Returns true when they were changed
    // (replay or null): the backend must copy them back before the experts read them.
    bool on_call(std::uint32_t layer, std::uint32_t rows, std::uint32_t top_k, std::uint32_t* ids, float* weights) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!active()) return false;
        if (rows == 0 || top_k == 0 || top_k > kRouteMaxTopK)
            throw std::invalid_argument("route tap: call with zero rows or an unsupported top-k");
        const std::size_t n = static_cast<std::size_t>(rows) * top_k;
        const RouteRecordHeader h{layer, rows, top_k, 0};
        if (out_.is_open() && in_.is_open()) record_call(h, n, ids, weights);
        bool changed = false;
        if (in_.is_open()) {
            std::uint64_t reference_rows = rows;
            if (rechunk_) {
                reference_rows = take_rows(layer, rows, top_k, ids, weights);
            } else {
                RouteRecordHeader r{};
                in_.read(reinterpret_cast<char*>(&r), sizeof(r));
                if (!in_)
                    throw std::runtime_error("route replay: " + config_.in_path + " exhausted at call " + std::to_string(in_consumed_) +
                                             " (layer " + std::to_string(layer) + "): the arm runs more router calls than the reference");
                if (r.layer == layer && r.rows == rows && r.top_k == top_k) {
                    replay_ids_.resize(n);
                    replay_weights_.resize(n);
                    in_.read(reinterpret_cast<char*>(replay_ids_.data()), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
                    in_.read(reinterpret_cast<char*>(replay_weights_.data()), static_cast<std::streamsize>(n * sizeof(float)));
                    if (!in_) throw std::runtime_error("route replay: truncated record " + std::to_string(in_consumed_));
                    ++in_consumed_;
                } else if (r.layer == layer && r.top_k == top_k) {
                    // The arm splits the same token rows into other calls (another prompt tile or packet): from here on
                    // every layer replays its own row stream in order. A call of another layer than the record's is
                    // a different call order, not a split: it refuses below.
                    enter_rechunk();
                    buffer_record(r);
                    reference_rows = take_rows(layer, rows, top_k, ids, weights);
                } else {
                    throw std::runtime_error("route replay: call " + std::to_string(in_consumed_) + " is layer " + std::to_string(layer) +
                                             " rows " + std::to_string(rows) + " top-k " + std::to_string(top_k) + ", the record has layer " +
                                             std::to_string(r.layer) + " rows " + std::to_string(r.rows) + " top-k " + std::to_string(r.top_k));
                }
            }
            auto& f = flips_[layer];
            for (std::uint32_t row = 0; row < rows; ++row) {
                const auto d = route_set_diff(replay_ids_.data() + std::size_t{row} * top_k, ids + std::size_t{row} * top_k, top_k);
                f.slots += top_k;
                f.ids += d;
                f.rows_changed += d ? 1U : 0U;
            }
            std::memcpy(ids, replay_ids_.data(), n * sizeof(std::uint32_t));
            std::memcpy(weights, replay_weights_.data(), n * sizeof(float));
            in_rows_ += reference_rows;
            changed = true;
        }
        if (config_.null_on && layer == config_.null_layer) {
            for (std::size_t i = 0; i < n; ++i) {
                const float nudged = route_ulp_nudge(weights[i], config_.null_seed, null_index_ + i);
                if (std::bit_cast<std::uint32_t>(nudged) != std::bit_cast<std::uint32_t>(weights[i])) {
                    weights[i] = nudged;
                    ++nudged_;
                    changed = true;
                }
            }
            null_index_ += n;
        }
        if (out_.is_open() && !in_.is_open()) record_call(h, n, ids, weights);
        if (!config_.hist_path.empty()) hist_.add(layer, rows, top_k, ids, weights);  // what the experts read
        if (config_.stats_on) {  // the ids the experts will read (after replay)
            const RouteCallView* view = RouteViewScope::current();
            const std::uint32_t live = view ? std::min(view->live_rows, rows) : rows;  // leading rows; the rest pad
            const auto c = route_call_stats(ids, live, top_k, stats_scratch_);
            const auto add = [&](RouteStatsSums& t) {
                ++t.calls; t.rows += live; t.assignments += c.assignments; t.u_sum += c.u; t.pad16 += c.pad16; t.pad64 += c.pad64;
            };
            add(stats_.layers[layer]);
            const auto w = stats_.widths.find(live);
            if (w != stats_.widths.end()) add(w->second);
            else if (stats_.widths.size() < kRouteStatsMaxWidths) add(stats_.widths[live]);
            else add(stats_.other);
            if (view) {
                stats_.viewed = true;
                stats_.padding_rows += rows - live;
                if (view->keyed) {
                    const RouteVisitKey key{view->visit, view->image, view->phase, view->route};
                    auto at = stats_.visits.find(key);
                    if (at == stats_.visits.end() && stats_.visits.size() < kRouteStatsMaxVisits)
                        at = stats_.visits.emplace(key, RouteVisitSums{}).first;
                    RouteVisitSums& v = at == stats_.visits.end() ? stats_.other_visits : at->second;
                    add(v.sums);
                    const std::uint64_t bytes = std::uint64_t{c.u} * view->expert_bytes;
                    v.union_bytes += bytes;
                    v.expert_bytes = view->expert_bytes;
                    v.format = view->format;
                    stats_.union_bytes += bytes;
                }
            }
        }
        return changed;
    }

    // One JSON object (no newline): the replay / null bookkeeping the gate reads back.
    std::string receipt() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (out_.is_open()) out_.flush();
        std::string s = "{\"version\":1";
        if (!config_.out_path.empty())
            s += ",\"out\":{\"path\":" + quote(config_.out_path) + ",\"records\":" + std::to_string(out_records_) +
                 ",\"rows\":" + std::to_string(out_rows_) + "}";
        if (!config_.in_path.empty()) {
            std::uint64_t slots = 0, ids = 0, rows_changed = 0;
            std::string per;
            for (const auto& [layer, f] : flips_) {
                slots += f.slots; ids += f.ids; rows_changed += f.rows_changed;
                per += (per.empty() ? "" : ",") + std::string("[") + std::to_string(layer) + "," + std::to_string(f.slots) + "," +
                       std::to_string(f.ids) + "]";
            }
            s += ",\"in\":{\"path\":" + quote(config_.in_path) + ",\"records\":" + std::to_string(in_total_) +
                 ",\"consumed\":" + std::to_string(in_consumed_) + ",\"rows\":" + std::to_string(in_rows_) +
                 ",\"complete\":" + (in_consumed_ == in_total_ && pending_empty() ? "true" : "false") +
                 (rechunk_ ? ",\"rechunked_calls\":" + std::to_string(rechunked_calls_) + ",\"tail_unreferenced_rows\":" +
                                 std::to_string(tail_unreferenced_) + ",\"tail_dropped_rows\":" + std::to_string(tail_dropped_)
                           : std::string()) + "}";
            s += ",\"local_flips\":{\"slots\":" + std::to_string(slots) + ",\"ids\":" + std::to_string(ids) +
                 ",\"rows_changed\":" + std::to_string(rows_changed) + ",\"per_layer\":[" + per + "]}";
        }
        if (config_.null_on)
            s += ",\"null\":{\"layer\":" + std::to_string(config_.null_layer) + ",\"seed\":" + std::to_string(config_.null_seed) +
                 ",\"nudged\":" + std::to_string(nudged_) + "}";
        if (config_.stats_on) s += ",\"stats\":" + stats_json();
        if (!config_.hist_path.empty())
            s += ",\"hist\":{\"path\":" + quote(config_.hist_path) + ",\"cells\":" + std::to_string(hist_.cells.size()) + "}";
        return s + "}";
    }

    // Offline replay for diagnostics. The visitor sees the same row-major
    // ID payload written by the tap. The span is valid only during the visit.
    template <class Visitor>
    static void for_each_record_ids(const std::string& path, Visitor&& visitor) {
        std::vector<std::uint32_t> ids;
        scan_records(path, [&](std::ifstream& stream, const RouteRecordHeader& h, std::uint64_t count) {
            if (count > ids.max_size() ||
                count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(std::uint32_t))
                throw std::runtime_error("route tap: record too large in " + path);
            ids.resize(static_cast<std::size_t>(count));
            stream.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(count * sizeof(std::uint32_t)));
            if (!stream) throw std::runtime_error("route tap: truncated record IDs in " + path);
            visitor(h, std::span<const std::uint32_t>(ids));
        });
    }

    // Offline: the histogram of a recorded strix-route-file/v1 (every record, ids and weights as written).
    static RouteHistogram histogram_of_file(const std::string& path) {
        RouteHistogram hist;
        std::vector<std::uint32_t> ids;
        std::vector<float> weights;
        scan_records(path, [&](std::ifstream& stream, const RouteRecordHeader& h, std::uint64_t count) {
            if (count > ids.max_size() ||
                count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(std::uint32_t))
                throw std::runtime_error("route tap: record too large in " + path);
            ids.resize(static_cast<std::size_t>(count));
            weights.resize(static_cast<std::size_t>(count));
            stream.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(count * sizeof(std::uint32_t)));
            stream.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(count * sizeof(float)));
            if (!stream) throw std::runtime_error("route tap: truncated record in " + path);
            hist.add(h.layer, h.rows, h.top_k, ids.data(), weights.data());
        });
        return hist;
    }

    // The process tap (environment switches, read once). Prints its receipt on stderr at exit when active.
    static RouteTap& instance();

private:
    void record_call(const RouteRecordHeader& h, std::size_t n, const std::uint32_t* ids, const float* weights) {
        out_.write(reinterpret_cast<const char*>(&h), sizeof(h));
        out_.write(reinterpret_cast<const char*>(ids), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
        out_.write(reinterpret_cast<const char*>(weights), static_cast<std::streamsize>(n * sizeof(float)));
        if (!out_) throw std::runtime_error("route tap: write failed on " + config_.out_path);
        ++out_records_;
        out_rows_ += h.rows;
    }

    static bool has_seq(const std::string& p) { return p.find("{seq}") != std::string::npos; }
    static std::string segment_path(std::string p, std::uint64_t seq) {
        for (auto at = p.find("{seq}"); at != std::string::npos; at = p.find("{seq}", at)) {
            const auto v = std::to_string(seq);
            p.replace(at, 5, v);
            at += v.size();
        }
        return p;
    }
    // Resolves "{seq}" for sequence `seq` and opens the segment's files (the constructor's former body).
    void open_segment(std::uint64_t seq) {
        config_.out_path = segment_path(out_pattern_, seq);
        config_.in_path = segment_path(in_pattern_, seq);
        config_.hist_path = segment_path(hist_pattern_, seq);
        if (!config_.out_path.empty()) {
            out_.open(config_.out_path, std::ios::binary | std::ios::trunc);
            if (!out_) throw std::runtime_error("route tap: cannot create " + config_.out_path);
            const std::uint32_t head[2] = {kRouteFileVersion, 0};
            out_.write(kRouteFileMagic, 8);
            out_.write(reinterpret_cast<const char*>(head), sizeof(head));
        }
        if (!config_.in_path.empty()) {
            in_.open(config_.in_path, std::ios::binary);
            if (!in_) throw std::runtime_error("route tap: cannot open " + config_.in_path);
            read_file_header(in_, config_.in_path);
            in_total_ = count_records(config_.in_path);
        }
    }

    static std::string sums_json(const RouteStatsSums& t, bool layer_form) {
        std::string s = "\"calls\":" + std::to_string(t.calls);
        if (layer_form) s += ",\"rows\":" + std::to_string(t.rows);
        s += ",\"assignments\":" + std::to_string(t.assignments) + ",\"u_sum\":" + std::to_string(t.u_sum);
        if (layer_form) s += ",\"pad16\":" + std::to_string(t.pad16) + ",\"pad64\":" + std::to_string(t.pad64);
        return s;
    }
    std::string stats_json() const {
        std::string l, w;
        for (const auto& [layer, t] : stats_.layers)
            l += (l.empty() ? "" : ",") + std::string("{\"layer\":") + std::to_string(layer) + "," + sums_json(t, true) + "}";
        for (const auto& [rows, t] : stats_.widths)
            w += (w.empty() ? "" : ",") + std::string("{\"rows\":") + std::to_string(rows) + "," + sums_json(t, false) + "}";
        std::string s = "{\"layers\":[" + l + "],\"widths\":[" + w + "],\"other\":{" + sums_json(stats_.other, false) + "}";
        if (stats_.viewed) {  // only when the engine publishes call views (the incumbent line is unchanged otherwise)
            std::string v;
            for (const auto& [key, t] : stats_.visits)
                v += (v.empty() ? "" : ",") + std::string("{\"visit\":") + std::to_string(key.visit) + ",\"image\":" +
                     std::to_string(key.image) + ",\"phase\":" + quote(key.phase) + ",\"route\":" + quote(key.route) + "," +
                     visit_json(t) + "}";
            s += ",\"padding_rows\":" + std::to_string(stats_.padding_rows) + ",\"union_bytes\":" +
                 std::to_string(stats_.union_bytes) + ",\"visits\":[" + v + "],\"other_visits\":{" +
                 visit_json(stats_.other_visits) + "}";
        }
        return s + "}";
    }
    static std::string visit_json(const RouteVisitSums& t) {
        return "\"format\":" + quote(t.format) + ",\"expert_bytes\":" + std::to_string(t.expert_bytes) + "," +
               sums_json(t.sums, true) + ",\"union_bytes\":" + std::to_string(t.union_bytes);
    }

    struct Flips { std::uint64_t slots = 0, ids = 0, rows_changed = 0; };

    // Appends the payload of record `r` (header already read) to its layer's row stream.
    void buffer_record(const RouteRecordHeader& r) {
        if (r.rows == 0 || r.top_k == 0 || r.top_k > kRouteMaxTopK)
            throw std::runtime_error("route replay: record " + std::to_string(in_consumed_) + " has zero rows or an unsupported top-k");
        auto& q = pending_[r.layer];
        if (q.top_k != 0 && q.top_k != r.top_k)
            throw std::runtime_error("route replay: layer " + std::to_string(r.layer) + " changes top-k inside the record");
        q.top_k = r.top_k;
        const std::size_t n = static_cast<std::size_t>(r.rows) * r.top_k, at = q.ids.size();
        q.ids.resize(at + n);
        q.weights.resize(at + n);
        in_.read(reinterpret_cast<char*>(q.ids.data() + at), static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
        in_.read(reinterpret_cast<char*>(q.weights.data() + at), static_cast<std::streamsize>(n * sizeof(float)));
        if (!in_) throw std::runtime_error("route replay: truncated record " + std::to_string(in_consumed_));
        if (q.first_rows == 0) q.first_rows = r.rows;
        ++in_consumed_;
    }
    // Entering row-sequence replay: the reference's final layer (greatest layer index) is trimmed when it has fewer
    // reference rows than the busiest layer (it routes only the prompt tail the logits read); if the arm has not
    // called it yet, its first call is aligned on the tail's END. No other layer qualifies: a skipped layer, a layer
    // visited twice or a draft head with fewer rows keeps the strict row stream and refuses when the rows run out.
    void enter_rechunk() {
        std::map<std::uint32_t, std::uint64_t> total, before;
        std::uint64_t index = 0;
        static_cast<void>(scan_records(config_.in_path, [&](std::ifstream&, const RouteRecordHeader& h, std::uint64_t) {
            total[h.layer] += h.rows;
            if (index++ < in_consumed_) before[h.layer] += h.rows;
        }));
        std::uint64_t most = 0;
        for (const auto& entry : total) most = std::max(most, entry.second);
        if (!total.empty()) {
            const auto& final_layer = *total.rbegin();
            if (final_layer.second < most && before.find(final_layer.first) == before.end())
                pending_[final_layer.first].tail = true;
        }
        rechunk_ = true;
    }
    // The next `rows` rows of `layer`'s stream into replay_ids_ / replay_weights_, reading records ahead as needed. The
    // reference and the arm must see the same token rows per layer in the same order; only their call split differs.
    // A trimmed layer's first call: the reference tail (its first record, q rows) replays onto the LAST min(rows, q)
    // rows of the call; extra leading rows of the arm keep their own routes (rows no logit reads, counted as
    // unreferenced), extra leading reference rows are skipped (counted as dropped). Returns the reference rows consumed.
    std::uint64_t take_rows(std::uint32_t layer, std::uint32_t rows, std::uint32_t top_k, const std::uint32_t* own_ids,
                            const float* own_weights) {
        const auto buffered = [&] {
            const auto it = pending_.find(layer);
            return it == pending_.end() || it->second.top_k == 0 ? std::size_t{0}
                                                                 : it->second.ids.size() / it->second.top_k - it->second.head;
        };
        const auto read_one = [&] {
            RouteRecordHeader r{};
            in_.read(reinterpret_cast<char*>(&r), sizeof(r));
            if (!in_)
                throw std::runtime_error("route replay: " + config_.in_path + " exhausted at layer " + std::to_string(layer) +
                                         ": the arm routes more rows than the reference");
            buffer_record(r);
        };
        const auto at = pending_.find(layer);
        const bool tail = at != pending_.end() && at->second.tail;
        if (tail)
            while (pending_[layer].first_rows == 0) read_one();
        else
            while (buffered() < rows) read_one();
        auto& q = pending_[layer];
        if (q.top_k != top_k)
            throw std::runtime_error("route replay: layer " + std::to_string(layer) + " top-k " + std::to_string(top_k) +
                                     ", the record has top-k " + std::to_string(q.top_k));
        std::uint32_t own = 0, drop = 0, take = rows;
        if (tail) {
            take = std::min(rows, q.first_rows);
            own = rows - take;
            drop = q.first_rows - take;
            q.tail = false;
            q.head += drop;
            tail_unreferenced_ += own;
            tail_dropped_ += drop;
        }
        replay_ids_.assign(own_ids, own_ids + static_cast<std::size_t>(own) * top_k);
        if (own_weights) replay_weights_.assign(own_weights, own_weights + static_cast<std::size_t>(own) * top_k);
        else replay_weights_.assign(static_cast<std::size_t>(own) * top_k, 0.0F);
        const std::size_t from = q.head * top_k, count = static_cast<std::size_t>(take) * top_k;
        replay_ids_.insert(replay_ids_.end(), q.ids.begin() + static_cast<std::ptrdiff_t>(from),
                           q.ids.begin() + static_cast<std::ptrdiff_t>(from + count));
        replay_weights_.insert(replay_weights_.end(), q.weights.begin() + static_cast<std::ptrdiff_t>(from),
                               q.weights.begin() + static_cast<std::ptrdiff_t>(from + count));
        q.head += take;
        if (q.head * top_k == q.ids.size()) { q.ids.clear(); q.weights.clear(); q.head = 0; }
        ++rechunked_calls_;
        return std::uint64_t{drop} + take;
    }
    bool pending_empty() const {
        for (const auto& entry : pending_)
            if (entry.second.ids.size() != entry.second.head * entry.second.top_k) return false;
        return true;
    }

    static std::string quote(const std::string& v) {
        std::string q = "\"";
        for (const char ch : v) {
            if (ch == '"' || ch == '\\') q += '\\';
            if (static_cast<unsigned char>(ch) < 0x20U) continue;
            q += ch;
        }
        return q + "\"";
    }

    static void read_file_header(std::ifstream& stream, const std::string& path) {
        char magic[8] = {};
        std::uint32_t head[2] = {};
        stream.read(magic, 8);
        stream.read(reinterpret_cast<char*>(head), sizeof(head));
        if (!stream || std::memcmp(magic, kRouteFileMagic, 8) != 0 || head[0] != kRouteFileVersion)
            throw std::runtime_error("route tap: " + path + " is not a strix-route-file/v1");
    }

    template <class Visitor>
    static std::uint64_t scan_records(const std::string& path, Visitor&& visitor) {
        // seekg() may succeed beyond EOF. Validate each record against the
        // actual file length before using its shape or counting it.
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("route tap: cannot inspect " + path);
        const auto end = f.tellg();
        f.seekg(0, std::ios::beg);
        read_file_header(f, path);
        std::uint64_t n = 0;
        while (f.tellg() < end) {
            const auto left = end - f.tellg();
            if (left < static_cast<std::streamoff>(sizeof(RouteRecordHeader)))
                throw std::runtime_error("route tap: partial record header in " + path);
            RouteRecordHeader h{};
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            if (!f || h.rows == 0 || h.top_k == 0 || h.top_k > kRouteMaxTopK || h.flags != 0)
                throw std::runtime_error("route tap: corrupt record in " + path);
            const auto count = std::uint64_t{h.rows} * h.top_k;
            const auto body = count * (sizeof(std::uint32_t) + sizeof(float));
            const auto begin = f.tellg();
            const auto remaining = end - begin;
            if (remaining < 0 || body > static_cast<std::uint64_t>(remaining))
                throw std::runtime_error("route tap: truncated record body in " + path);
            visitor(f, h, count);
            f.seekg(begin + static_cast<std::streamoff>(body));
            if (!f) throw std::runtime_error("route tap: corrupt record offset in " + path);
            ++n;
        }
        return n;
    }

    static std::uint64_t count_records(const std::string& path) {
        return scan_records(path, [](std::ifstream&, const RouteRecordHeader&, std::uint64_t) {});
    }

    std::string out_pattern_, in_pattern_, hist_pattern_;  // as configured ("{seq}" unresolved)
    RouteTapConfig config_;                  // the current segment's resolved paths
    std::uint64_t seq_ = 0;
    std::mutex mutex_;
    std::ofstream out_;
    std::ifstream in_;
    std::uint64_t out_records_ = 0, out_rows_ = 0, in_total_ = 0, in_consumed_ = 0, in_rows_ = 0, nudged_ = 0, null_index_ = 0;
    std::map<std::uint32_t, Flips> flips_;
    std::vector<std::uint32_t> replay_ids_;
    std::vector<float> replay_weights_;
    // Row-sequence replay (engaged at the first record whose row count differs from the call): the records read
    // ahead, per layer, as one row stream; `head` rows of it are already replayed.
    // tail: a trimmed layer (fewer reference rows than the others: only a prompt tail feeds the logits) not called yet;
    // first_rows: rows of its first buffered record (the reference's prompt tail).
    struct LayerRows {
        std::uint32_t top_k = 0, first_rows = 0;
        bool tail = false;
        std::size_t head = 0;
        std::vector<std::uint32_t> ids;
        std::vector<float> weights;
    };
    bool rechunk_ = false;
    std::uint64_t rechunked_calls_ = 0, tail_unreferenced_ = 0, tail_dropped_ = 0;
    std::map<std::uint32_t, LayerRows> pending_;
    RouteStats stats_;
    std::vector<std::uint32_t> stats_scratch_;
    RouteHistogram hist_;
};

namespace detail {
struct RouteTapProcess {
    RouteTap tap{route_tap_config_from_env()};
    RouteTapProcess() = default;
    RouteTapProcess(const RouteTapProcess&) = delete;
    RouteTapProcess& operator=(const RouteTapProcess&) = delete;
    ~RouteTapProcess() {
        if (!tap.active()) return;
        print_receipt(tap.receipt());
        try {
            tap.write_histogram();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strix-route-file/v1: %s\n", e.what());
        }
    }
    static void print_receipt(const std::string& receipt) { std::fprintf(stderr, "strix-route-file/v1 %s\n", receipt.c_str()); }
};
}  // namespace detail

inline RouteTap& RouteTap::instance() {
    static detail::RouteTapProcess process;
    return process.tap;
}

// Engine hook: prompt `seq` of a prompt list starts (see "Sequence segments" above). No-op unless the process tap is
// active and segmented.
inline void route_tap_sequence(std::uint64_t seq) {
    RouteTap& tap = RouteTap::instance();
    tap.sequence(seq, [](const std::string& receipt) { detail::RouteTapProcess::print_receipt(receipt); });
}

// Server status view: the process tap's receipt (the JSON of the exit line, totals so far) when
// STRIX_MOE_ROUTE_STATS=1, else empty. The switch is read once through the same resolver as the tap, so a server
// without it never constructs the tap here.
inline std::string route_stats_status() {
    static const bool stats = route_tap_config_from_env().stats_on;
    return stats ? RouteTap::instance().receipt() : std::string();
}

}  // namespace strix::moe
