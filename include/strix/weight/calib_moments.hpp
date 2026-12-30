#pragma once
// Calibration input statistics of dense linears, host side, any model and backend (off unless an engine is given a
// MomentSet). An engine hands the rows that feed a set of matrices (one named input, e.g. the normalised attention
// input of a layer) to add(); the set keeps H = sum x x^T over every row it saw, which the calibrated low-bit packer
// (strix/weight/host_lowbit_gptq.hpp) reads. An input seen at several points of the forward (a layer visited more than
// once) accumulates all of them. Each input lists its consumers: the checkpoint names of the matrices it feeds.
//
// The set also carries the provenance of its rows (strix/weight/calib_provenance.hpp). Every row belongs to a window:
// the engine registers a calibration window (add_window, which returns its index) and feeds its rows through
// add(window, ...), so each input counts its rows per window. There is no add without a window. write() and read()
// refuse a set in which an input's rows are not all attributed to registered windows; a set without windows cannot be
// packed.
//
// File "strix-calib-moments/v4" (little-endian): the text line "strix-calib-moments/v4 COUNT WINDOWS SHINGLES\n",
// WINDOWS records "window HEX64 TOKENS\n" followed by TOKENS uint32 token ids, SHINGLES uint64 run hashes, then per input the line
// "input NAME WIDTH ROWS ROWS_W0[,ROWS_W1...]|- CONSUMER[,CONSUMER...]\n" (the per-window row counts, one per window,
// summing to ROWS; "-" when there are no windows) followed by WIDTH * (WIDTH + 1) / 2 float32 values, the lower
// triangle of H row by row (row i holds H[i][0..i]). File "strix-calib-moments/v5" (and "diagonal-v2") extends each
// input line with an explicit Kish effective-sample-size suffix " kish=HEX16,HEX16" (IEEE-754 little-endian bit patterns
// of sum_w = sum(g^2) and sum_w2 = sum(g^4), so n_eff = sum_w^2 / sum_w2) or " kish=-" for unweighted inputs in the same
// file. Unweighted sets continue to serialize as v4 / diagonal-v1 for byte-identical compatibility. The token ids are
// the source of the window identities: read() recomputes every window digest and every 32-id run hash from them and
// refuses a file whose stored digests or run hashes disagree, so a file cannot carry an identity that its ids do not
// produce. A v1 file (no provenance), a v2 file (rows not attributed to windows) and a v3 file (identities without
// their ids) are refused.
#include "strix/weight/calib_provenance.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <unordered_set>

namespace strix::weight::calib {

inline constexpr std::string_view kMomentFileTag = "strix-calib-moments/v4";
inline constexpr std::string_view kWeightedMomentFileTag = "strix-calib-moments/v5";

inline constexpr std::string_view kDiagonalMomentFileTag = "strix-calib-moments/diagonal-v1";
inline constexpr std::string_view kWeightedDiagonalMomentFileTag = "strix-calib-moments/diagonal-v2";
enum class MomentLayout { full, diagonal, packed_lower };

// Rank-part input names (MomentSet::join_rank_parts): NAME@rRofW.
inline constexpr std::string_view kRankPartSeparator = "@r";
[[nodiscard]] inline std::string rank_part_name(std::string_view name, unsigned rank, unsigned world) {
    return std::string(name) + std::string(kRankPartSeparator) + std::to_string(rank) + "of" + std::to_string(world);
}

struct InputMoments {
    std::string name;
    std::vector<std::string> consumers;
    std::uint32_t width = 0;
    std::uint64_t rows = 0;
    double sum_w = 0.0;   // sum(g^2) when accumulated with router gates; 0 -> unweighted (effective_rows == rows)
    double sum_w2 = 0.0;  // sum(g^4) when accumulated with router gates
    std::vector<std::uint64_t> window_rows;  // rows per registered window (index = window); sums to rows
    std::vector<double> h;        // full: width x width with lower triangle filled; diagonal: width entries
    std::vector<float> h_packed;  // packed_lower: width * (width + 1) / 2 float32 lower triangle (row-major, j <= i)
    MomentLayout layout = MomentLayout::full;

    [[nodiscard]] static constexpr std::size_t packed_count(std::size_t w) noexcept { return w * (w + 1U) / 2U; }
    [[nodiscard]] bool has_kish_weights() const noexcept { return sum_w > 0.0 && sum_w2 > 0.0; }
    // Kish effective sample size n_eff = (sum g^2)^2 / (sum g^4) when weighted, else raw row count.
    [[nodiscard]] double effective_rows() const noexcept {
        if (rows == 0U) return 0.0;
        if (has_kish_weights()) return (sum_w * sum_w) / sum_w2;
        return static_cast<double>(rows);
    }
    [[nodiscard]] double diagonal(std::size_t column) const {
        if (layout == MomentLayout::diagonal) return h[column];
        if (layout == MomentLayout::packed_lower) return static_cast<double>(h_packed[column * (column + 1U) / 2U + column]);
        return h[column * width + column];
    }
    // Full width x width lower-triangle double matrix (copy for full, lossless widening for packed_lower).
    [[nodiscard]] std::vector<double> expand_full() const {
        if (layout == MomentLayout::full) return h;
        if (layout != MomentLayout::packed_lower)
            throw std::invalid_argument("calibration input " + name + " has diagonal layout, cannot expand to full");
        std::vector<double> out(std::size_t{width} * width, 0.0);
        for (std::size_t i = 0; i < width; ++i) {
            const std::size_t base = i * (i + 1U) / 2U;
            for (std::size_t j = 0; j <= i; ++j) out[i * width + j] = static_cast<double>(h_packed[base + j]);
        }
        return out;
    }
};

class MomentSet {
public:
    // max_moment_bytes bounds the resident moments (bytes_). accumulate() also holds one input's transient `next`
    // buffer outside that bound while it folds a batch in, so the peak is the bound plus one input's moments.
    explicit MomentSet(unsigned threads = 0U, MomentLayout layout = MomentLayout::full,
                       std::size_t max_moment_bytes = std::numeric_limits<std::size_t>::max())
        : threads_(threads ? threads : std::max(1U, std::thread::hardware_concurrency())),
          layout_(layout), max_bytes_(max_moment_bytes) {}

    [[nodiscard]] MomentLayout layout() const noexcept { return layout_; }
    [[nodiscard]] std::size_t moment_bytes() const noexcept { return bytes_; }

    // Publish one layer's moments and release its arrays only after a successful
    // write. Registered windows are reusable when replaying the next layer.
    // Every input handle from the flushed layer expires here.
    void flush_layer(const std::string& path) {
        write(path);
        inputs_.clear();
        index_.clear();
        bytes_ = 0;
    }

    // Declares (once) or re-finds an input; a second declaration must agree on width and consumers.
    InputMoments& declare(std::string_view name, std::uint32_t width, std::span<const std::string> consumers) {
        if (width == 0U || width > 65536U) throw std::invalid_argument("calibration input width out of range");
        const auto found = index_.find(std::string(name));
        if (found != index_.end()) {
            auto& entry = inputs_[found->second];
            if (entry.width != width || !std::equal(entry.consumers.begin(), entry.consumers.end(), consumers.begin(),
                                                    consumers.end()))
                throw std::invalid_argument("calibration input redeclared differently: " + std::string(name));
            return entry;
        }
        const std::size_t need_bytes = entry_bytes(width, layout_);
        if (need_bytes > max_bytes_ - bytes_)
            throw std::runtime_error("calibration moment memory limit exceeded declaring " + std::string(name));
        InputMoments entry;
        entry.name = std::string(name);
        entry.consumers.assign(consumers.begin(), consumers.end());
        entry.width = width;
        entry.layout = layout_;
        if (layout_ == MomentLayout::packed_lower)
            entry.h_packed.assign(InputMoments::packed_count(width), 0.0F);
        else
            entry.h.assign(std::size_t{width} * (layout_ == MomentLayout::diagonal ? 1U : width), 0.0);
        inputs_.push_back(std::move(entry));
        try {
            index_.emplace(inputs_.back().name, inputs_.size() - 1U);
        } catch (...) {
            inputs_.pop_back();
            throw;
        }
        bytes_ += need_bytes;
        return inputs_.back();
    }

    // Adds `rows` rows of width floats (row-major), all produced while the engine ran registered window `window`, to
    // every listed input (all of the same width). Each input gets the same fixed-order sum it would get alone and
    // counts the rows against the window.
    //
    // Strong guarantee: every allocation (per-window counts of each target, the new sums) happens before the first
    // destination changes; the sums and the counts are then published together with non-throwing operations. A throw
    // leaves every input exactly as it was.
    void add(std::size_t window, std::span<InputMoments* const> targets, const float* x, std::size_t rows) {
        if (window >= provenance_.windows().size())
            throw std::invalid_argument("calibration rows added for a window that is not registered");
        if (layout_ == MomentLayout::packed_lower)
            throw std::invalid_argument("calibration packed_lower layout is read/export only; accumulate in full or diagonal");
        if (targets.empty() || rows == 0U) return;
        const auto width = targets.front()->width;
        const auto values = targets.front()->h.size();
        const std::size_t need_bytes = values * sizeof(double);
        for (const auto* t : targets)
            if (t->width != width || t->layout != layout_)
                throw std::invalid_argument("calibration inputs of different widths or layouts");
        if (need_bytes > max_bytes_ - bytes_)
            throw std::runtime_error("calibration moment memory limit exceeded accumulating " + targets.front()->name);
        // Growing counts with zeros changes no serialized byte (write pads the same way).
        for (auto* t : targets)
            if (t->window_rows.size() <= window) t->window_rows.resize(window + 1U, 0U);
        if (prepare_hook_) prepare_hook_(0);
        std::vector<double> next(values, 0.0);
        if (targets.size() == 1U) std::ranges::copy(targets.front()->h, next.begin());
        if (layout_ == MomentLayout::diagonal) {
            for (std::size_t row = 0; row < rows; ++row)
                for (std::size_t col = 0; col < width; ++col) {
                    const double value = x[row * width + col];
                    next[col] += value * value;
                }
        } else {
            lowbit::gptq::accumulate_second_moments(x, rows, width, next, threads_);
        }
        if (prepare_hook_) prepare_hook_(1);
        if (targets.size() == 1U) {
            targets.front()->h.swap(next);
        } else {
            for (auto* t : targets)
                for (std::size_t i = 0; i < values; ++i) t->h[i] += next[i];
        }
        for (auto* t : targets) {
            if (t->has_kish_weights()) {
                t->sum_w += static_cast<double>(rows);
                t->sum_w2 += static_cast<double>(rows);
            }
            t->window_rows[window] += rows;
            t->rows += rows;
        }
    }

    // Adds `rows` routed rows weighted by squared router gates g_r^2 (matching RoutedConeMoments::add_routed),
    // accumulating both H += sum_r g_r^2 x_r x_r^T and the Kish effective-sample-size sums sum_w = sum g_r^2,
    // sum_w2 = sum g_r^4. Strong exception guarantee as add().
    void add_gated(std::size_t window, std::span<InputMoments* const> targets, const float* x, const double* gates,
                   std::size_t rows) {
        if (window >= provenance_.windows().size())
            throw std::invalid_argument("calibration rows added for a window that is not registered");
        if (layout_ == MomentLayout::packed_lower)
            throw std::invalid_argument("calibration packed_lower layout is read/export only; accumulate in full or diagonal");
        if (targets.empty() || rows == 0U) return;
        const auto width = targets.front()->width;
        const auto values = targets.front()->h.size();
        const std::size_t need_bytes = values * sizeof(double);
        for (const auto* t : targets)
            if (t->width != width || t->layout != layout_)
                throw std::invalid_argument("calibration inputs of different widths or layouts");
        if (need_bytes > max_bytes_ - bytes_)
            throw std::runtime_error("calibration moment memory limit exceeded accumulating " + targets.front()->name);
        double batch_w = 0.0, batch_w2 = 0.0;
        for (std::size_t r = 0; r < rows; ++r) {
            const double g = gates[r];
            if (!std::isfinite(g)) throw std::invalid_argument("calibration router gate is not finite");
            const double w = g * g;
            batch_w += w;
            batch_w2 += w * w;
        }
        for (auto* t : targets)
            if (t->window_rows.size() <= window) t->window_rows.resize(window + 1U, 0U);
        if (prepare_hook_) prepare_hook_(0);
        std::vector<double> next(values, 0.0);
        if (targets.size() == 1U) std::ranges::copy(targets.front()->h, next.begin());
        if (layout_ == MomentLayout::diagonal) {
            for (std::size_t row = 0; row < rows; ++row) {
                const double w = gates[row] * gates[row];
                if (w == 0.0) continue;
                for (std::size_t col = 0; col < width; ++col) {
                    const double value = x[row * width + col];
                    next[col] += w * value * value;
                }
            }
        } else {
            for (std::size_t row = 0; row < rows; ++row) {
                const double w = gates[row] * gates[row];
                if (w == 0.0) continue;
                const float* xr = x + row * width;
                for (std::size_t i = 0; i < width; ++i) {
                    const double a = w * static_cast<double>(xr[i]);
                    if (a == 0.0) continue;
                    double* dst = next.data() + i * width;
                    for (std::size_t j = 0; j <= i; ++j) dst[j] += a * static_cast<double>(xr[j]);
                }
            }
        }
        if (prepare_hook_) prepare_hook_(1);
        if (targets.size() == 1U) {
            targets.front()->h.swap(next);
        } else {
            for (auto* t : targets)
                for (std::size_t i = 0; i < values; ++i) t->h[i] += next[i];
        }
        for (auto* t : targets) {
            if (!t->has_kish_weights() && t->rows != 0U) {
                t->sum_w = static_cast<double>(t->rows);
                t->sum_w2 = static_cast<double>(t->rows);
            }
            t->sum_w += batch_w;
            t->sum_w2 += batch_w2;
            t->window_rows[window] += rows;
            t->rows += rows;
        }
    }

    // Publishes a pre-accumulated packed lower triangle (e.g. from RoutedConeMoments) into a packed_lower input with
    // explicit window attribution and optional Kish weight sums (sum_w, sum_w2; both 0 for unweighted pooled inputs).
    void set_packed_moments(InputMoments& target, std::size_t window, std::uint64_t rows, double sum_w, double sum_w2,
                            std::span<const double> lower_packed) {
        if (window >= provenance_.windows().size())
            throw std::invalid_argument("calibration packed moments for a window that is not registered");
        if (layout_ != MomentLayout::packed_lower || target.layout != MomentLayout::packed_lower)
            throw std::invalid_argument("calibration set_packed_moments requires packed_lower layout");
        const std::size_t expected = InputMoments::packed_count(target.width);
        if (!lower_packed.empty() && lower_packed.size() != expected)
            throw std::invalid_argument("calibration packed lower triangle size mismatch");
        if (!std::isfinite(sum_w) || !std::isfinite(sum_w2) || sum_w < 0.0 || sum_w2 < 0.0 ||
            ((sum_w > 0.0) != (sum_w2 > 0.0)))
            throw std::invalid_argument("calibration Kish weight sums must be finite and both zero or both positive");
        if (target.window_rows.size() <= window) target.window_rows.resize(window + 1U, 0U);
        target.h_packed.assign(expected, 0.0F);
        if (!lower_packed.empty()) {
            for (std::size_t i = 0; i < expected; ++i) target.h_packed[i] = static_cast<float>(lower_packed[i]);
        }
        target.rows = rows;
        std::fill(target.window_rows.begin(), target.window_rows.end(), std::uint64_t{0});
        target.window_rows[window] = rows;
        target.sum_w = sum_w;
        target.sum_w2 = sum_w2;
    }
    // Test-only seam: called during add() preparation (stage 0 after the counts are grown, stage 1 after the new sums
    // are computed), before anything is published. A throwing hook simulates an allocation failure. Null in production.
    void set_prepare_hook(void (*hook)(int stage)) noexcept { prepare_hook_ = hook; }

    // Registers one calibration window (the token ids of one sequence the engine runs while the taps feed add());
    // returns its index.
    std::size_t add_window(std::span<const std::uint32_t> ids) {
        window_ids_.reserve(window_ids_.size() + 1U);
        std::vector<std::uint32_t> copy(ids.begin(), ids.end());
        Provenance next = provenance_;
        next.add_window(ids);
        window_ids_.push_back(std::move(copy));  // cannot throw: reserved
        provenance_ = std::move(next);
        return provenance_.windows().size() - 1U;
    }
    // Generation can discover additional input IDs after the initial prompt.
    // Keep the window index stable so its already attributed rows still agree
    // with the completed sequence. Both identities and shingles are rebuilt.
    void extend_window(std::size_t window, std::span<const std::uint32_t> ids) {
        if (window >= window_ids_.size()) throw std::out_of_range("calibration window index");
        if (ids.empty()) return;
        auto combined = window_ids_[window];
        combined.insert(combined.end(), ids.begin(), ids.end());
        Provenance next;
        for (std::size_t i = 0; i < window_ids_.size(); ++i)
            next.add_window(i == window ? combined : window_ids_[i]);
        window_ids_[window].swap(combined);
        provenance_ = std::move(next);
    }
    // Throws std::runtime_error unless every input's rows are all attributed to registered windows.
    void check_attribution(const std::string& where) const {
        const auto windows = provenance_.windows().size();
        for (const auto& e : inputs_) {
            std::uint64_t attributed = 0;
            for (const auto r : e.window_rows) attributed += r;
            if (e.window_rows.size() > windows || attributed != e.rows)
                throw std::runtime_error("calibration input " + e.name + " has " + std::to_string(e.rows) + " rows, " +
                                         std::to_string(attributed) + " attributed to registered windows: " + where);
        }
    }
    // Rank parts of one input (a tensor whose input columns are split by rank, each rank tapping its own columns):
    // "NAME@rRofW" in each rank's file. join_rank_parts(a, b) returns a's set with b's inputs added, every pair
    // NAME@r0of2 (a) + NAME@r1of2 (b) replaced by one input NAME whose columns are rank 0's then rank 1's. A diagonal
    // joins exactly; a full join is block-diagonal (the cross-rank products were never formed), which is what each
    // rank's own column block sees. Both sets must hold the same windows and the parts the same row counts.
    [[nodiscard]] static MomentSet join_rank_parts(
        const MomentSet& a, const MomentSet& b, std::size_t max_bytes = std::numeric_limits<std::size_t>::max()) {
        if (a.layout_ != b.layout_) throw std::invalid_argument("rank join: moment layouts differ");
        if (a.window_ids_ != b.window_ids_) throw std::invalid_argument("rank join: the ranks tapped different windows");
        MomentSet out(a.threads_, a.layout_, max_bytes);
        for (const auto& ids : a.window_ids_) out.add_window(ids);
        const auto copy = [&out](const InputMoments& e, std::string_view name, std::uint32_t width) -> InputMoments& {
            if (out.find(name)) throw std::invalid_argument("rank join: duplicate input " + std::string(name));
            auto& d = out.declare(name, width, e.consumers);
            d.rows = e.rows;
            d.sum_w = e.sum_w;
            d.sum_w2 = e.sum_w2;
            d.window_rows = e.window_rows;
            return d;
        };
        const auto part = [](std::string_view name, unsigned rank) {
            const auto at = name.rfind(kRankPartSeparator);
            const std::string tail = std::string(kRankPartSeparator) + std::to_string(rank) + "of2";
            return at != std::string_view::npos && name.substr(at) == tail ? name.substr(0, at) : std::string_view{};
        };
        std::vector<const InputMoments*> joined_b;
        for (const auto& e : a.inputs_) {
            const auto base = part(e.name, 0);
            if (base.empty()) {
                auto& d = copy(e, e.name, e.width);
                if (a.layout_ == MomentLayout::packed_lower) d.h_packed = e.h_packed;
                else d.h = e.h;
                continue;
            }
            const auto* peer = b.find(rank_part_name(base, 1, 2));
            if (!peer) throw std::invalid_argument("rank join: rank 1 lacks " + std::string(base));
            if (peer->consumers != e.consumers || peer->rows != e.rows || peer->window_rows != e.window_rows ||
                std::bit_cast<std::uint64_t>(peer->sum_w) != std::bit_cast<std::uint64_t>(e.sum_w) ||
                std::bit_cast<std::uint64_t>(peer->sum_w2) != std::bit_cast<std::uint64_t>(e.sum_w2))
                throw std::invalid_argument("rank join: rank parts of " + std::string(base) + " disagree");
            joined_b.push_back(peer);
            const std::size_t w0 = e.width, w1 = peer->width, w = w0 + w1;
            auto& d = copy(e, base, static_cast<std::uint32_t>(w));
            if (a.layout_ == MomentLayout::diagonal) {
                std::ranges::copy(e.h, d.h.begin());
                std::ranges::copy(peer->h, d.h.begin() + static_cast<std::ptrdiff_t>(w0));
            } else if (a.layout_ == MomentLayout::packed_lower) {
                for (std::size_t i = 0; i < w0; ++i)
                    std::copy_n(e.h_packed.begin() + static_cast<std::ptrdiff_t>(i * (i + 1U) / 2U), i + 1U,
                                d.h_packed.begin() + static_cast<std::ptrdiff_t>(i * (i + 1U) / 2U));
                for (std::size_t i = 0; i < w1; ++i)
                    std::copy_n(peer->h_packed.begin() + static_cast<std::ptrdiff_t>(i * (i + 1U) / 2U), i + 1U,
                                d.h_packed.begin() + static_cast<std::ptrdiff_t>((w0 + i) * (w0 + i + 1U) / 2U + w0));
            } else {
                for (std::size_t i = 0; i < w0; ++i)
                    std::copy_n(e.h.begin() + static_cast<std::ptrdiff_t>(i * w0), i + 1U, d.h.begin() + static_cast<std::ptrdiff_t>(i * w));
                for (std::size_t i = 0; i < w1; ++i)
                    std::copy_n(peer->h.begin() + static_cast<std::ptrdiff_t>(i * w1), i + 1U,
                                d.h.begin() + static_cast<std::ptrdiff_t>((w0 + i) * w + w0));
            }
        }
        for (const auto& e : b.inputs_) {
            if (std::ranges::find(joined_b, &e) != joined_b.end()) continue;
            if (!part(e.name, 1).empty()) throw std::invalid_argument("rank join: rank 0 lacks the part of " + e.name);
            auto& d = copy(e, e.name, e.width);
            if (a.layout_ == MomentLayout::packed_lower) d.h_packed = e.h_packed;
            else d.h = e.h;
        }
        out.check_attribution("rank join");
        return out;
    }
    [[nodiscard]] const Provenance& provenance() const noexcept { return provenance_; }

    [[nodiscard]] const std::deque<InputMoments>& inputs() const noexcept { return inputs_; }
    [[nodiscard]] const InputMoments* find(std::string_view name) const {
        const auto found = index_.find(std::string(name));
        return found == index_.end() ? nullptr : &inputs_[found->second];
    }
    // The input that feeds a matrix (checkpoint name), or null.
    [[nodiscard]] const InputMoments* find_consumer(std::string_view tensor) const {
        for (const auto& entry : inputs_)
            for (const auto& c : entry.consumers)
                if (c == tensor) return &entry;
        return nullptr;
    }

    static void write_ids(std::ostream& out, const std::vector<std::uint32_t>& ids) {
        std::array<char, 4> le{};
        for (const auto id : ids) {
            for (unsigned i = 0; i < 4U; ++i) le[i] = static_cast<char>((id >> (8U * i)) & 0xffU);
            out.write(le.data(), static_cast<std::streamsize>(le.size()));
        }
    }

    void write(const std::string& path) const {
        write_partition(path, [](const InputMoments&) { return true; });
    }

    // Export one group of inputs with the same provenance and row
    // attribution as the full capture, from the original moment arrays.
    template <typename Select>
    void write_partition(const std::string& path, Select select) const {
        check_attribution(path);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write calibration moments " + path);
        static constexpr char digits[] = "0123456789abcdef";
        const auto windows = provenance_.windows().size();
        const auto inputs = std::ranges::count_if(inputs_, select);
        const bool weighted = std::ranges::any_of(inputs_, [&](const InputMoments& e) { return select(e) && e.has_kish_weights(); });
        const std::string_view file_tag = layout_ == MomentLayout::diagonal
            ? (weighted ? kWeightedDiagonalMomentFileTag : kDiagonalMomentFileTag)
            : (weighted ? kWeightedMomentFileTag : kMomentFileTag);
        out << file_tag << ' ' << inputs << ' ' << windows << ' '
            << provenance_.shingles().size() << '\n';
        for (const auto& w : provenance_.windows()) {
            out << "window ";
            for (const auto b : w.digest.bytes) out << digits[b >> 4U] << digits[b & 15U];
            out << ' ' << w.tokens << '\n';
            write_ids(out, window_ids_[static_cast<std::size_t>(&w - provenance_.windows().data())]);
        }
        for (const auto h : provenance_.shingles()) {
            std::array<char, 8> le{};
            for (unsigned i = 0; i < 8U; ++i) le[i] = static_cast<char>((h >> (8U * i)) & 0xffU);
            out.write(le.data(), static_cast<std::streamsize>(le.size()));
        }
        const auto write_hex64 = [&](double v) {
            const auto bits = std::bit_cast<std::uint64_t>(v);
            for (int shift = 60; shift >= 0; shift -= 4) out << digits[(bits >> static_cast<unsigned>(shift)) & 15U];
        };
        std::vector<float> row;
        for (const auto& e : inputs_) {
            if (!select(e)) continue;
            out << "input " << e.name << ' ' << e.width << ' ' << e.rows << ' ';
            if (windows == 0U) out << '-';
            for (std::size_t w = 0; w < windows; ++w)
                out << (w ? "," : "") << (w < e.window_rows.size() ? e.window_rows[w] : std::uint64_t{0});
            out << ' ';
            for (std::size_t c = 0; c < e.consumers.size(); ++c) out << (c ? "," : "") << e.consumers[c];
            if (weighted) {
                out << " kish=";
                if (e.has_kish_weights()) {
                    write_hex64(e.sum_w);
                    out << ',';
                    write_hex64(e.sum_w2);
                } else {
                    out << '-';
                }
            }
            out << '\n';
            if (layout_ == MomentLayout::diagonal) {
                row.resize(e.width);
                std::ranges::transform(e.h, row.begin(), [](double value) { return static_cast<float>(value); });
                out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
                continue;
            }
            if (layout_ == MomentLayout::packed_lower) {
                out.write(reinterpret_cast<const char*>(e.h_packed.data()),
                          static_cast<std::streamsize>(e.h_packed.size() * sizeof(float)));
                continue;
            }
            for (std::size_t i = 0; i < e.width; ++i) {
                row.resize(i + 1U);
                for (std::size_t j = 0; j <= i; ++j) row[j] = static_cast<float>(e.h[i * e.width + j]);
                out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
            }
        }
        out.close();
        if (!out) throw std::runtime_error("short write of calibration moments " + path);
    }

    static MomentSet read(const std::string& path,
                          std::size_t max_moment_bytes = std::numeric_limits<std::size_t>::max()) {
        static_assert(sizeof(float) == 4U);
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read calibration moments " + path);
        return read_impl(in, path, max_moment_bytes, false);
    }

    static MomentSet read(std::istream& in, const std::string& path, std::size_t max_moment_bytes) {
        return read_impl(in, path, max_moment_bytes, false);
    }

    // Reads full moment files directly into MomentLayout::packed_lower (float32 lower triangle, 4x less host RAM than
    // MomentLayout::full); diagonal files keep MomentLayout::diagonal. Supports both v4 and v5 (Kish n_eff).
    static MomentSet read_packed(const std::string& path,
                                 std::size_t max_moment_bytes = std::numeric_limits<std::size_t>::max()) {
        static_assert(sizeof(float) == 4U);
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read calibration moments " + path);
        return read_impl(in, path, max_moment_bytes, true);
    }

    // Scan headers in arbitrary file order, seeking past unrelated payloads before allocation.
    static MomentSet read_packed_prefix(const std::string& path, std::string_view prefix) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read calibration moments " + path);
        return read_impl(in, path, std::numeric_limits<std::size_t>::max(), true, prefix);
    }

    static MomentSet read_packed(std::istream& in, const std::string& path, std::size_t max_moment_bytes) {
        return read_impl(in, path, max_moment_bytes, true);
    }

private:
    static std::size_t entry_bytes(std::uint32_t width, MomentLayout layout) noexcept {
        if (layout == MomentLayout::diagonal) return std::size_t{width} * sizeof(double);
        if (layout == MomentLayout::packed_lower) return InputMoments::packed_count(width) * sizeof(float);
        return std::size_t{width} * width * sizeof(double);
    }

    static double parse_hex64(std::string_view s, const std::string& path) {
        if (s.size() != 16U) throw std::runtime_error("malformed calibration Kish weight in " + path);
        std::uint64_t bits = 0;
        for (const char c : s) {
            unsigned nib = 0;
            if (c >= '0' && c <= '9') nib = static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') nib = static_cast<unsigned>(c - 'a' + 10);
            else throw std::runtime_error("malformed calibration Kish weight in " + path);
            bits = (bits << 4U) | nib;
        }
        return std::bit_cast<double>(bits);
    }

    static MomentSet read_impl(std::istream& in, const std::string& path, std::size_t max_moment_bytes, bool prefer_packed,
                               std::string_view prefix = {}) {
        std::string line;
        std::getline(in, line);
        std::istringstream head(line);
        std::string tag;
        std::size_t count = 0, windows = 0, shingles = 0;
        if (!(head >> tag) || tag == "strix-calib-moments/v1")
            throw std::runtime_error("calibration moments without provenance (v1): recapture " + path);
        if (tag == "strix-calib-moments/v3")
            throw std::runtime_error("calibration moments with window identities but not their token ids (v3): recapture " + path);
        if (tag == "strix-calib-moments/v2")
            throw std::runtime_error("calibration moments with rows not attributed to windows (v2): recapture " + path);
        const bool is_full = tag == kMomentFileTag || tag == kWeightedMomentFileTag;
        const bool is_diag = tag == kDiagonalMomentFileTag || tag == kWeightedDiagonalMomentFileTag;
        const bool has_kish_field = tag == kWeightedMomentFileTag || tag == kWeightedDiagonalMomentFileTag;
        if (!(head >> count >> windows >> shingles) || (!is_full && !is_diag))
            throw std::runtime_error("not a calibration moment file: " + path);
        const MomentLayout target_layout = is_diag ? MomentLayout::diagonal
                                                   : (prefer_packed ? MomentLayout::packed_lower : MomentLayout::full);
        MomentSet set(1U, target_layout, max_moment_bytes);
        std::vector<WindowId> ids(windows);
        for (auto& w : ids) {
            std::getline(in, line);
            std::istringstream fields(line);
            std::string word, digest;
            if (!(fields >> word >> digest >> w.tokens) || word != "window" || digest.size() != 64U || w.tokens == 0U)
                throw std::runtime_error("malformed calibration window line in " + path);
            for (std::size_t i = 0; i < 32U; ++i) {
                const auto nib = [&](char c) -> unsigned {
                    if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
                    if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
                    throw std::runtime_error("malformed calibration window digest in " + path);
                };
                w.digest.bytes[i] = static_cast<std::uint8_t>(nib(digest[2U * i]) * 16U + nib(digest[2U * i + 1U]));
            }
            if (w.tokens > (std::uint64_t{1} << 24U)) throw std::runtime_error("calibration window too long in " + path);
            std::vector<std::uint32_t> wid(static_cast<std::size_t>(w.tokens));
            std::array<unsigned char, 4> le{};
            for (auto& id : wid) {
                in.read(reinterpret_cast<char*>(le.data()), static_cast<std::streamsize>(le.size()));
                if (!in) throw std::runtime_error("truncated calibration window token ids in " + path);
                id = 0;
                for (unsigned i = 0; i < 4U; ++i) id |= std::uint32_t{le[i]} << (8U * i);
            }
            set.window_ids_.push_back(std::move(wid));
        }
        std::vector<std::uint64_t> runs(shingles);
        for (auto& h : runs) {
            std::array<unsigned char, 8> le{};
            in.read(reinterpret_cast<char*>(le.data()), static_cast<std::streamsize>(le.size()));
            if (!in) throw std::runtime_error("truncated calibration provenance in " + path);
            h = 0;
            for (unsigned i = 0; i < 8U; ++i) h |= std::uint64_t{le[i]} << (8U * i);
        }
        // The identities come from the ids: the stored digests and run hashes must be what the ids produce.
        Provenance recomputed;
        for (std::size_t w = 0; w < windows; ++w) {
            recomputed.add_window(set.window_ids_[w]);
            if (recomputed.windows()[w].digest.bytes != ids[w].digest.bytes || recomputed.windows()[w].tokens != ids[w].tokens)
                throw std::runtime_error("calibration window " + std::to_string(w) + " digest does not match its token ids in " + path);
        }
        std::sort(runs.begin(), runs.end());
        runs.erase(std::unique(runs.begin(), runs.end()), runs.end());
        if (runs != recomputed.shingles())
            throw std::runtime_error("calibration run hashes do not match the window token ids in " + path);
        set.provenance_ = std::move(recomputed);
        std::vector<float> row;
        std::unordered_set<std::string> skipped;
        for (std::size_t n = 0; n < count; ++n) {
            std::getline(in, line);
            std::istringstream fields(line);
            std::string word, name, counts, consumers;
            std::uint32_t width = 0;
            std::uint64_t rows = 0;
            if (!(fields >> word >> name >> width >> rows >> counts >> consumers) || word != "input" || width == 0U || width > 65536U)
                throw std::runtime_error("malformed calibration input header in " + path);
            double sum_w = 0.0, sum_w2 = 0.0;
            if (has_kish_field) {
                std::string kish;
                if (!(fields >> kish) || !kish.starts_with("kish="))
                    throw std::runtime_error("malformed calibration Kish weight field in " + path);
                const std::string_view spec(kish.data() + 5U, kish.size() - 5U);
                if (spec != "-") {
                    const auto comma = spec.find(',');
                    if (comma == std::string_view::npos)
                        throw std::runtime_error("malformed calibration Kish weight pair in " + path);
                    sum_w = parse_hex64(spec.substr(0, comma), path);
                    sum_w2 = parse_hex64(spec.substr(comma + 1U), path);
                    if (!std::isfinite(sum_w) || !std::isfinite(sum_w2) || !(sum_w > 0.0) || !(sum_w2 > 0.0))
                        throw std::runtime_error("invalid calibration Kish weight values in " + path);
                }
            }
            std::vector<std::string> list;
            for (std::size_t at = 0; at <= consumers.size();) {
                const auto comma = std::min(consumers.find(',', at), consumers.size());
                if (comma > at) list.push_back(consumers.substr(at, comma - at));
                at = comma + 1U;
            }
            const bool selected = name.starts_with(prefix);
            if (selected ? set.find(name) != nullptr : !skipped.insert(name).second)
                throw std::runtime_error("duplicate calibration input " + name + " in " + path);
            InputMoments metadata;
            auto& e = selected ? set.declare(name, width, list) : metadata;
            e.rows = rows;
            e.sum_w = sum_w;
            e.sum_w2 = sum_w2;
            if (counts != "-") {
                for (std::size_t at = 0; at <= counts.size();) {
                    const auto comma = std::min(counts.find(',', at), counts.size());
                    const auto field = counts.substr(at, comma - at);
                    if (field.empty() || field.size() > 19U || field.find_first_not_of("0123456789") != std::string::npos)
                        throw std::runtime_error("malformed calibration window row counts in " + path);
                    e.window_rows.push_back(std::stoull(field));
                    at = comma + 1U;
                }
            }
            if (e.window_rows.size() != (counts == "-" ? std::size_t{0} : windows))
                throw std::runtime_error("calibration input " + name + " counts rows for the wrong number of windows in " + path);
            if (!selected) {
                std::uint64_t attributed = 0;
                for (const auto r : e.window_rows) attributed += r;
                if (attributed != rows) throw std::runtime_error("invalid row attribution for " + name + " in " + path);
                // Touch the last byte so truncation of even the final skipped record fails.
                const auto floats = set.layout_ == MomentLayout::diagonal ? width : InputMoments::packed_count(width);
                const auto disk_bytes = floats * sizeof(float);
                in.seekg(static_cast<std::streamoff>(disk_bytes - 1), std::ios::cur);
                if (in.get() == std::char_traits<char>::eof()) throw std::runtime_error("truncated calibration moments in " + path);
                continue;
            }
            if (set.layout_ == MomentLayout::diagonal) {
                row.resize(width);
                in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
                if (!in) throw std::runtime_error("truncated diagonal calibration moments in " + path);
                std::ranges::copy(row, e.h.begin());
                continue;
            }
            if (set.layout_ == MomentLayout::packed_lower) {
                in.read(reinterpret_cast<char*>(e.h_packed.data()),
                        static_cast<std::streamsize>(e.h_packed.size() * sizeof(float)));
                if (!in) throw std::runtime_error("truncated calibration moments in " + path);
                continue;
            }
            for (std::size_t i = 0; i < width; ++i) {
                row.resize(i + 1U);
                in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
                if (!in) throw std::runtime_error("truncated calibration moments in " + path);
                for (std::size_t j = 0; j <= i; ++j) e.h[i * width + j] = static_cast<double>(row[j]);
            }
        }
        set.check_attribution(path);
        return set;
    }

    unsigned threads_;
    MomentLayout layout_;
    std::size_t max_bytes_, bytes_ = 0;
    Provenance provenance_;
    std::vector<std::vector<std::uint32_t>> window_ids_;  // token ids of each registered window (index = window)
    void (*prepare_hook_)(int) = nullptr;
    std::deque<InputMoments> inputs_;  // stable addresses: callers keep declare() results
    std::map<std::string, std::size_t> index_;
};

// Pack-time guard: a fit or proxy input that no attributed row fed carries a zero covariance, which would make the
// fit a no-op or the proxy error vanish. Throws std::runtime_error naming the input and its role.
inline void require_rows(const InputMoments& input, const std::string& role) {
    std::uint64_t attributed = 0;
    for (const auto r : input.window_rows) attributed += r;
    if (input.rows == 0U || attributed == 0U)
        throw std::runtime_error(role + " statistics input " + input.name + " has no attributed rows: refused");
}

}  // namespace strix::weight::calib
