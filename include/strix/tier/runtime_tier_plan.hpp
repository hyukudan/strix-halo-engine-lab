#pragma once
#include <algorithm>
#include <string_view>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#if __has_include(<tierstream/ts.h>)
#include <tierstream/ts.h>
#endif

namespace strix::model_description {
struct ModelDescription;
}

namespace strix::tier {
using Keys = std::vector<std::uint32_t>;
using View = std::span<const std::uint32_t>;
struct Options {
    std::optional<double> vram_total_gib, ram_total_gib, max_pinned_gib;
    std::optional<std::string> weight_dirs, residency_seed, residency_save;
    std::vector<std::string> pins;
    bool empty() const {
        return !vram_total_gib && !ram_total_gib && !max_pinned_gib && !weight_dirs && !residency_seed &&
               !residency_save && pins.empty();
    }
    bool parse_flag(std::string_view flag, const std::string& value);
};
bool takes_value(std::string_view flag);
double total_gib(std::string_view name, const std::string& value);

struct Profile {
    Keys units, layer_weights, guard_layers, moe_layers, fixed;
};

enum class Evict { lru, scored, auto_ };
enum class SeedMode { none, auto_ };

struct WinpfPolicy {
    bool enable = false;
    std::string prior = "none";
    unsigned prior_layers = 4;
    float prior_pmin = 0.7f;
    bool operator==(const WinpfPolicy&) const = default;
};

struct TierPolicy {
    Evict evict = Evict::scored;
    SeedMode seed = SeedMode::none;
    unsigned landings_per_lookahead = 16;
    unsigned landing_ttl = 4;
    unsigned clean_copies = 0;
    unsigned bank_keep = 2;
    std::optional<unsigned> disk_queue;  // empty = auto
    bool wb_defer = true;
    bool wb_stream = true;
    WinpfPolicy winpf{};
    // Absent hints retain the binding's existing policy. Half-lives count passes,
    // margin reserves a fraction of remaining time, threshold is total variation.
    std::optional<unsigned> heat_half_life_decode{}, heat_half_life_prefill{};
    std::optional<float> hysteresis_ratio{}, landing_deadline_margin{}, topic_shift_threshold{};
    bool operator==(const TierPolicy&) const = default;
};

struct LayerBudget {
    unsigned slots, pins, minimum, maximum;
    double missed_bytes_per_pass;
};

// Repartition an existing full allocation of equal-sized slots. Pins count toward
// the minimum. At most max_moves transfers per observation, ties keep incumbents.
Keys rebalance(std::span<const LayerBudget> layers, std::uint64_t budget,
               double hysteresis_ratio, unsigned max_moves = 1);

class TopicShift {
    std::vector<double> previous_;
    bool armed_ = true;

public:
    void reserve(unsigned width) { previous_.reserve(width); }
    // One instance per stream. Divide heat half-life by the returned multiplier
    // for this window only. Empty traffic leaves history unchanged.
    double observe(View counts, double threshold);
};

struct Landing {
    double probability, ready_in, deadline_in, stall_saved;
};

// Times share a unit and origin (now). ready_in includes queueing.
// Rank descending by expected time saved. Absence means skip this read.
std::optional<double> landing_priority(Landing read, double min_precision, double margin);

// One per prompt arena. Only spare promotion slots move, never pinned or
// decode slots. Freeze each allocation for a sweep so donors retire first.
class PromptFeedback {
    std::optional<float> ratio_, threshold_, margin_;
    unsigned budget_ = 0, half_life_ = 1;
    std::vector<LayerBudget> layers_;
    Keys slots_, counts_;
    std::vector<TopicShift> topics_;
    std::vector<std::vector<double>> heat_;
    double previous_ns_ = 0, interval_ns_ = 0;
    unsigned previous_layer_ = 0;
    void histogram(View routes);

public:
    void configure(const TierPolicy&, unsigned layers, unsigned experts, unsigned spare);
    bool balancing() const { return ratio_.has_value(); }
    bool timing() const { return margin_.has_value(); }
    View allocation() const { return slots_; }
    double step(unsigned layer, View routes, double missed_bytes, double now_ns);
    template<class Ranks> void rank(unsigned layer, Ranks& ranks) const {
        if (heat_.empty()) return;
        const auto& row = heat_.at(layer);
        for (auto& r : ranks) r.score = row.at(r.expert);
        std::sort(ranks.begin(), ranks.end(), [](const auto& a, const auto& b) {
            return a.score == b.score ? a.expert < b.expert : a.score > b.score;
        });
    }
    // Candidates are local expert IDs. Unknown timings preserve the input.
    void land(std::vector<std::int32_t>& ids, View sample, unsigned top_k,
              double read_ns, unsigned queued, unsigned distance);
};

struct WinpfOverrides {
    std::optional<bool> enable;
    std::optional<std::string> prior;
    std::optional<unsigned> prior_layers;
    std::optional<float> prior_pmin;
};

struct Overrides {
    std::optional<Evict> evict;
    std::optional<SeedMode> seed;
    std::optional<unsigned> landings_per_lookahead;
    std::optional<unsigned> landing_ttl;
    std::optional<unsigned> clean_copies;
    std::optional<unsigned> bank_keep;
    // Outer nullopt = not overridden; inner nullopt = explicit "auto"; inner unsigned = explicit depth.
    std::optional<std::optional<unsigned>> disk_queue;
    std::optional<bool> wb_defer;
    std::optional<bool> wb_stream;
    WinpfOverrides winpf{};
};

Evict parse_evict(std::string_view text);
std::string_view to_string(Evict evict) noexcept;
SeedMode parse_seed_mode(std::string_view text);
std::string_view to_string(SeedMode seed) noexcept;
std::optional<unsigned> parse_disk_queue(std::string_view text);
std::string describe(const TierPolicy& policy);

// Resolve [tierstream.policy] and [tierstream.policy.winpf] with precedence:
//   defaults < TOML < platform_defaults < env (STRIX_TIERSTREAM_*, via strix::envcfg) < CLI (overrides).
// Rejects unknown keys and out-of-range values with std::invalid_argument.
TierPolicy resolve(const model_description::ModelDescription& model, const Overrides& overrides = {},
                   const TierPolicy& defaults = {}, const Overrides& platform_defaults = {});

#if __has_include(<tierstream/ts.h>)
inline void apply(const TierPolicy& policy, ts_options& opt) {
    switch (policy.evict) {
    case Evict::lru:
        opt.policy = TS_POLICY_LRU;
        break;
    case Evict::scored:
        opt.policy = TS_POLICY_SCORED;
        break;
    case Evict::auto_:
#if defined(TS_DG_AUTO_EVICT)
        opt.policy = TS_POLICY_SCORED_AUTO;
#else
        opt.policy = TS_POLICY_SCORED;
#endif
        break;
    }
    opt.dg_inclusive_blocks = policy.clean_copies;
#ifdef TS_DG_BANK_KEEP
    opt.dg_bank_keep = policy.bank_keep;
#endif
#ifdef TS_DG_DISK_QUEUE
    if (policy.disk_queue.has_value()) {
        opt.dg_disk_queue = *policy.disk_queue;
    } else {
#ifdef TS_DG_DISK_QUEUE_AUTO
        opt.dg_disk_queue = TS_DG_DISK_QUEUE_AUTO;
#else
        opt.dg_disk_queue = 4U;
#endif
    }
#endif
    opt.dg_wb_defer = policy.wb_defer ? 1U : 0U;
    opt.dg_wb_stream = policy.wb_stream ? 1U : 0U;
#ifdef TS_DG_LANDING
    if (opt.dg_landing_blocks)
        opt.dg_landing_ttl = policy.landing_ttl;
#endif
}
#endif

Profile profile(const model_description::ModelDescription& model);
Keys fixed_keys(const Profile&, const Options&);
using Heat = std::vector<std::uint64_t>;
Keys read_seed(const std::string& path, View units, std::string_view sha, Heat* heat = nullptr);
std::string encode_seed(View keys, View units, std::string_view sha, std::span<const std::uint64_t> heat = {});
Keys seed_from_routes(const std::string& path, const std::string& fold, unsigned layers, unsigned width);

// Global keys use prefix sums of layer widths. EP slices use contiguous local IDs.
struct Slice {
    unsigned width, first, count;
    Keys local(View global) const;
    Keys global(View local_keys) const;
};
Keys order(View seed, View units, View weights, unsigned resident, unsigned pinned, View fixed = {},
           bool skew_aware = false);

// Both keep and make_resident replace a whole layer's protection.
struct Protection {
    std::vector<std::vector<std::int32_t>> rows;
    void assign(View fixed, unsigned width);
    template <class F, class Context> auto apply(F call, Context ctx, int layer, const std::int32_t* ids, int n) const {
        const auto row = static_cast<std::size_t>(layer);
        if (layer < 0 || row >= rows.size() || rows[row].empty()) return call(ctx, layer, ids, n);
        auto merged = rows[row];
        for (int i = 0; i < n; ++i) {
            bool duplicate = false;
            for (auto id : rows[row])
                duplicate |= id == ids[i];
            if (!duplicate) merged.push_back(ids[i]);
        }
        return call(ctx, layer, merged.data(), static_cast<int>(merged.size()));
    }
};
} // namespace strix::tier
