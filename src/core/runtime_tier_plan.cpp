#include "strix/env_flags.hpp"
#include "strix/model_description.hpp"
#include "strix/tier/runtime_tier_plan.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace strix::tier {
namespace {
using model_description::Value;
using Array = Value::Array;
void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
unsigned number(std::string_view s) {
    unsigned x{};
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, x);
    check(result.ec == std::errc{} && result.ptr == end, "invalid tier integer");
    return x;
}
unsigned integer(const Value& v) {
    auto x = std::get<std::int64_t>(v.data);
    check(x >= 0 && x <= UINT32_MAX, "tier integer out of range");
    return static_cast<unsigned>(x);
}
Keys offsets(View units) {
    Keys result{0};
    for (auto n : units) {
        check(n && n <= UINT32_MAX - result.back(), "invalid tier geometry");
        result.push_back(result.back() + n);
    }
    check(!units.empty(), "empty tier geometry");
    return result;
}
unsigned bank(View base, unsigned key) {
    check(key < base.back(), "tier key out of bounds");
    return static_cast<unsigned>(std::upper_bound(base.begin(), base.end(), key) - base.begin() - 1);
}
unsigned key_of(View base, unsigned l, unsigned e) {
    check(l < base.size() - 1 && e < base[l + 1] - base[l], "expert out of bounds");
    return base[l] + e;
}
unsigned pair_key(View base, std::string_view text) {
    auto i = text.find(':');
    check(i != text.npos, "expected layer:expert");
    return key_of(base, number(text.substr(0, i)), number(text.substr(i + 1)));
}
void unique(Keys& ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}
std::vector<std::string> split(const std::string& text, char delimiter) {
    std::istringstream input(text);
    std::vector<std::string> out;
    for (std::string s; std::getline(input, s, delimiter);)
        out.push_back(s);
    return out;
}
std::string geometry(View units, bool compact = false) {
    if (compact && std::all_of(units.begin(), units.end(), [&](auto n) { return n == units.front(); }))
        return std::to_string(units.front());
    std::string s;
    for (auto n : units) {
        if (!s.empty()) s += ',';
        s += std::to_string(n);
    }
    return s;
}
} // namespace

double total_gib(std::string_view name, const std::string& value) {
    if (value == "none" || value == "0") return -1;
    std::size_t end{};
    auto n = std::stod(value, &end);
    if (end != value.size() || !(n > 0 && n <= 65536))
        throw std::invalid_argument("invalid GiB for " + std::string(name));
    return n;
}
bool takes_value(std::string_view flag) {
    return flag == "--vram-total-gib" || flag == "--ram-total-gib" || flag == "--max-pinned-gib" ||
           flag == "--weight-dirs" || flag == "--residency-save" || flag == "--residency-seed" ||
           flag == "--pin-experts";
}
bool Options::parse_flag(std::string_view flag, const std::string& value) {
    if (flag == "--vram-total-gib")
        vram_total_gib = total_gib(flag, value);
    else if (flag == "--ram-total-gib")
        ram_total_gib = total_gib(flag, value);
    else if (flag == "--max-pinned-gib") {
        check(value != "none", "expected pinned GiB");
        max_pinned_gib = value == "0" ? 0 : total_gib(flag, value);
    } else if (flag == "--weight-dirs")
        weight_dirs = value;
    else if (flag == "--residency-save")
        residency_save = value;
    else if (flag == "--residency-seed")
        residency_seed = value;
    else if (flag == "--pin-experts") {
        check(!value.empty() && value.back() != ',', "empty pin list");
        for (auto& s : split(value, ','))
            pins.push_back(s);
    } else
        return false;
    return true;
}

namespace {
unsigned policy_uint(const Value& v, std::string_view key, unsigned lo, unsigned hi) {
    if (!std::holds_alternative<std::int64_t>(v.data))
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " must be an integer");
    const auto x = std::get<std::int64_t>(v.data);
    if (x < static_cast<std::int64_t>(lo) || x > static_cast<std::int64_t>(hi))
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " out of range");
    return static_cast<unsigned>(x);
}

bool policy_bool(const Value& v, std::string_view key) {
    if (!std::holds_alternative<bool>(v.data))
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " must be a boolean");
    return std::get<bool>(v.data);
}

const std::string& policy_string(const Value& v, std::string_view key) {
    if (!std::holds_alternative<std::string>(v.data))
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " must be a string");
    return std::get<std::string>(v.data);
}

float policy_prob(const Value& v, std::string_view key) {
    double x = 0.0;
    if (std::holds_alternative<double>(v.data))
        x = std::get<double>(v.data);
    else if (std::holds_alternative<std::int64_t>(v.data))
        x = static_cast<double>(std::get<std::int64_t>(v.data));
    else
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " must be a number");
    if (!std::isfinite(x) || x < 0.0 || x > 1.0)
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " must be in [0.0, 1.0]");
    return static_cast<float>(x);
}

void check_range(unsigned v, unsigned lo, unsigned hi, std::string_view key) {
    if (v < lo || v > hi)
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " out of range");
}

void check_prob(float v, std::string_view key) {
    if (!std::isfinite(v) || v < 0.0f || v > 1.0f)
        throw std::invalid_argument("tierstream.policy." + std::string(key) + " must be in [0.0, 1.0]");
}

unsigned parse_env_uint(const char* name, std::string_view raw, unsigned lo, unsigned hi) {
    unsigned x{};
    const auto* end = raw.data() + raw.size();
    const auto res = std::from_chars(raw.data(), end, x);
    if (res.ec != std::errc{} || res.ptr != end || x < lo || x > hi)
        throw std::invalid_argument(std::string(name) + "=" + std::string(raw) + ": out of range [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return x;
}

float parse_env_prob(const char* name, const char* raw) {
    char* end = nullptr;
    const double x = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !std::isfinite(x) || x < 0.0 || x > 1.0)
        throw std::invalid_argument(std::string(name) + "=" + std::string(raw) + ": must be in [0.0, 1.0]");
    return static_cast<float>(x);
}
void apply_overrides(TierPolicy& p, const Overrides& overrides) {
    if (overrides.evict) p.evict = *overrides.evict;
    if (overrides.seed) p.seed = *overrides.seed;
    if (overrides.landings_per_lookahead) {
        check_range(*overrides.landings_per_lookahead, 0U, 4096U, "landings_per_lookahead");
        p.landings_per_lookahead = *overrides.landings_per_lookahead;
    }
    if (overrides.landing_ttl) {
        check_range(*overrides.landing_ttl, 0U, 1024U, "landing_ttl");
        p.landing_ttl = *overrides.landing_ttl;
    }
    if (overrides.disk_queue) {
        if (*overrides.disk_queue) check_range(**overrides.disk_queue, 1U, 64U, "disk_queue");
        p.disk_queue = *overrides.disk_queue;
    }
    if (overrides.clean_copies) {
        check_range(*overrides.clean_copies, 0U, 4096U, "clean_copies");
        p.clean_copies = *overrides.clean_copies;
    }
    if (overrides.bank_keep) {
        check_range(*overrides.bank_keep, 0U, 2U, "bank_keep");
        p.bank_keep = *overrides.bank_keep;
    }
    if (overrides.wb_defer) p.wb_defer = *overrides.wb_defer;
    if (overrides.wb_stream) p.wb_stream = *overrides.wb_stream;
    if (overrides.winpf.enable) p.winpf.enable = *overrides.winpf.enable;
    if (overrides.winpf.prior) {
        if (overrides.winpf.prior->empty())
            throw std::invalid_argument("tierstream.policy.winpf.prior must not be empty");
        p.winpf.prior = *overrides.winpf.prior;
    }
    if (overrides.winpf.prior_layers) {
        check_range(*overrides.winpf.prior_layers, 0U, 64U, "winpf.prior_layers");
        p.winpf.prior_layers = *overrides.winpf.prior_layers;
    }
    if (overrides.winpf.prior_pmin) {
        check_prob(*overrides.winpf.prior_pmin, "winpf.prior_pmin");
        p.winpf.prior_pmin = *overrides.winpf.prior_pmin;
    }
}
} // namespace

Evict parse_evict(std::string_view text) {
    if (text == "lru") return Evict::lru;
    if (text == "scored") return Evict::scored;
    if (text == "auto") return Evict::auto_;
    throw std::invalid_argument("invalid tierstream.policy.evict: " + std::string(text));
}

std::string_view to_string(Evict evict) noexcept {
    switch (evict) {
    case Evict::lru: return "lru";
    case Evict::scored: return "scored";
    case Evict::auto_: return "auto";
    }
    return "scored";
}

SeedMode parse_seed_mode(std::string_view text) {
    if (text == "none") return SeedMode::none;
    if (text == "auto") return SeedMode::auto_;
    throw std::invalid_argument("invalid tierstream.policy.seed: " + std::string(text));
}

std::string_view to_string(SeedMode seed) noexcept {
    switch (seed) {
    case SeedMode::none: return "none";
    case SeedMode::auto_: return "auto";
    }
    return "none";
}

std::optional<unsigned> parse_disk_queue(std::string_view text) {
    if (text == "auto") return std::nullopt;
    unsigned x{};
    const auto* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, x);
    if (res.ec != std::errc{} || res.ptr != end || x < 1U || x > 64U)
        throw std::invalid_argument("invalid tierstream.policy.disk_queue: " + std::string(text));
    return x;
}

static void rebalance_into(Keys& slots, std::span<const LayerBudget> layers, std::uint64_t budget,
                           double hysteresis_ratio, unsigned max_moves) {
    check(hysteresis_ratio >= 0 && hysteresis_ratio <= 1, "invalid hysteresis ratio");
    slots.resize(layers.size());
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        check(std::max(layer.pins, layer.minimum) <= layer.slots && layer.slots <= layer.maximum &&
              layer.slots <= budget, "invalid layer allocation");
        check(std::isfinite(layer.missed_bytes_per_pass) && layer.missed_bytes_per_pass >= 0,
              "invalid layer pressure");
        slots[i] = layer.slots;
        budget -= layer.slots;
    }
    check(budget == 0, "layer allocation must exhaust budget");

    // Diminishing returns: flexible slot k is worth pressure/k. Compare the
    // next gain to the last allocated gain, so reversing a move cannot pay
    // under unchanged pressure, even with a zero deadband.
    for (unsigned move = 0; move < max_moves; ++move) {
        auto donor = layers.size(), receiver = layers.size();
        double loss = std::numeric_limits<double>::infinity(), gain = 0;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            const unsigned n = slots[i] - std::max(layer.pins, layer.minimum);
            const double pressure = layer.missed_bytes_per_pass;
            if (n && pressure / n < loss) {
                donor = i;
                loss = pressure / n;
            }
            if (slots[i] < layer.maximum && pressure / (n + 1U) > gain) {
                receiver = i;
                gain = pressure / (n + 1U);
            }
        }
        if (gain <= loss * (1 + hysteresis_ratio)) break;
        --slots[donor];
        ++slots[receiver];
    }
}

Keys rebalance(std::span<const LayerBudget> layers, std::uint64_t budget,
               double hysteresis_ratio, unsigned max_moves) {
    Keys slots;
    rebalance_into(slots, layers, budget, hysteresis_ratio, max_moves);
    return slots;
}

void PromptFeedback::configure(const TierPolicy& policy, unsigned layers, unsigned experts, unsigned spare) {
    check(layers && experts && spare <= experts, "invalid prompt feedback geometry");
    *this = PromptFeedback{};
    ratio_ = policy.hysteresis_ratio;
    threshold_ = policy.topic_shift_threshold;
    margin_ = policy.landing_deadline_margin;
    if (ratio_) {
        budget_ = spare;
        slots_.reserve(layers);
        layers_.reserve(layers);
        for (unsigned l = 0; l < layers; ++l) {
            const unsigned n = spare / layers + unsigned(l < spare % layers);
            slots_.push_back(n);
            layers_.push_back({n, 0, 0, experts, 0});
        }
    }
    if (threshold_ || policy.heat_half_life_prefill) {
        half_life_ = policy.heat_half_life_prefill.value_or(1);
        check(half_life_ != 0, "invalid prompt half-life");
        heat_.assign(layers, std::vector<double>(experts));
        if (threshold_) {
            topics_.resize(layers);
            for (auto& topic : topics_) topic.reserve(experts);
        }
    }
    if (margin_ || !heat_.empty()) counts_.resize(experts);
}

void PromptFeedback::histogram(View routes) {
    std::fill(counts_.begin(), counts_.end(), 0U);
    for (auto id : routes) {
        auto& n = counts_.at(id);
        if (n != UINT32_MAX) ++n;
    }
}

double PromptFeedback::step(unsigned layer, View routes, double missed_bytes, double now_ns) {
    if (ratio_) {
        if (!layer) {
            rebalance_into(slots_, layers_, budget_, *ratio_, 1);
            for (std::size_t i = 0; i < layers_.size(); ++i) {
                layers_[i].slots = slots_[i];
                layers_[i].missed_bytes_per_pass = 0;
            }
        }
        check(std::isfinite(missed_bytes) && missed_bytes >= 0, "invalid prompt pressure");
        layers_.at(layer).missed_bytes_per_pass = missed_bytes;
    }
    if (margin_) {
        interval_ns_ = layer && previous_layer_ == layer - 1 && previous_ns_ > 0 && now_ns > previous_ns_
                           ? now_ns - previous_ns_ : 0;
        previous_layer_ = layer;
        previous_ns_ = now_ns;
    }
    if (heat_.empty() || routes.empty()) return 1;
    histogram(routes);
    const double multiplier = threshold_ ? topics_.at(layer).observe(counts_, *threshold_) : 1;
    auto& row = heat_.at(layer);
    const double decay = std::exp2(-multiplier / half_life_);
    for (std::size_t i = 0; i < row.size(); ++i)
        row[i] = decay * row[i] + (1 - decay) * counts_[i] / static_cast<double>(routes.size());
    return multiplier;
}

void PromptFeedback::land(std::vector<std::int32_t>& ids, View sample, unsigned top_k,
                          double read_ns, unsigned queued, unsigned distance) {
    if (!margin_ || ids.empty() || sample.empty() || !top_k || !(read_ns > 0) ||
        !std::isfinite(read_ns) || !(interval_ns_ > 0)) return;
    histogram(sample);
    const auto score = [&](std::int32_t id, std::size_t position) {
        const double probability = std::min(1.0, double(counts_.at(static_cast<unsigned>(id))) *
                                                   top_k / static_cast<double>(sample.size()));
        return landing_priority({probability, read_ns * (queued + 1.0 + static_cast<double>(position)),
                                 interval_ns_ * distance, read_ns}, 0, *margin_);
    };
    // Equal-size reads, conservative serial queue. Rank at equal queue depth,
    // then charge each accepted read against the remaining deadline.
    std::sort(ids.begin(), ids.end(), [&](auto a, auto b) {
        const auto x = score(a, 0), y = score(b, 0);
        return x == y ? a < b : x > y;
    });
    std::size_t n = 0;
    while (n < ids.size() && score(ids[n], n)) ++n;
    ids.resize(n);
}

double TopicShift::observe(View counts, double threshold) {
    check(threshold >= 0 && threshold <= 1, "invalid shift threshold");
    check(previous_.empty() || counts.size() == previous_.size(), "changed expert count");
    const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
    if (!total) return 1;
    const bool first = previous_.empty();
    previous_.resize(counts.size());
    double distance = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const double probability = counts[i] / total;
        distance += std::abs(previous_[i] - probability);
        previous_[i] = probability;
    }
    distance = std::min(1.0, distance * 0.5);
    if (!first && armed_ && distance > 0 && distance >= threshold) {
        armed_ = false;
        return 1 + distance;
    }
    if (distance <= threshold * 0.5) armed_ = true;
    return 1;
}

std::optional<double> landing_priority(Landing read, double min_precision, double margin) {
    check(min_precision >= 0 && min_precision <= 1 && margin >= 0 && margin <= 1,
          "invalid landing policy");
    if (!(read.probability >= min_precision && read.probability <= 1 &&
          std::isfinite(read.deadline_in) && read.deadline_in > 0 &&
          read.ready_in >= 0 && read.ready_in <= read.deadline_in * (1 - margin) &&
          std::isfinite(read.stall_saved) && read.stall_saved > 0)) return std::nullopt;
    const double score = read.probability * read.stall_saved;
    if (score <= 0) return std::nullopt;
    return score;
}

std::string describe(const TierPolicy& policy) {
    std::ostringstream out;
    out << "evict=" << to_string(policy.evict)
        << " seed=" << to_string(policy.seed)
        << " landings_per_lookahead=" << policy.landings_per_lookahead
        << " landing_ttl=" << policy.landing_ttl
        << " disk_queue=" << (policy.disk_queue ? std::to_string(*policy.disk_queue) : std::string("auto"))
        << " clean_copies=" << policy.clean_copies
        << " bank_keep=" << policy.bank_keep
        << " wb_defer=" << (policy.wb_defer ? "true" : "false")
        << " wb_stream=" << (policy.wb_stream ? "true" : "false")
        << " winpf.enable=" << (policy.winpf.enable ? "true" : "false")
        << " winpf.prior=" << policy.winpf.prior
        << " winpf.prior_layers=" << policy.winpf.prior_layers
        << " winpf.prior_pmin=" << policy.winpf.prior_pmin;
    if (policy.heat_half_life_decode) out << " heat_half_life_decode=" << *policy.heat_half_life_decode;
    if (policy.heat_half_life_prefill) out << " heat_half_life_prefill=" << *policy.heat_half_life_prefill;
    if (policy.hysteresis_ratio) out << " hysteresis_ratio=" << *policy.hysteresis_ratio;
    if (policy.landing_deadline_margin) out << " landing_deadline_margin=" << *policy.landing_deadline_margin;
    if (policy.topic_shift_threshold) out << " topic_shift_threshold=" << *policy.topic_shift_threshold;
    return out.str();
}

TierPolicy resolve(const model_description::ModelDescription& model, const Overrides& overrides,
                   const TierPolicy& defaults, const Overrides& platform_defaults) {
    TierPolicy p = defaults;

    // 1. Validate defaults.
    check_range(p.landings_per_lookahead, 0U, 4096U, "landings_per_lookahead");
    check_range(p.landing_ttl, 0U, 1024U, "landing_ttl");
    check_range(p.clean_copies, 0U, 4096U, "clean_copies");
    check_range(p.bank_keep, 0U, 2U, "bank_keep");
    if (p.disk_queue) check_range(*p.disk_queue, 1U, 64U, "disk_queue");
    check_range(p.winpf.prior_layers, 0U, 64U, "winpf.prior_layers");
    check_prob(p.winpf.prior_pmin, "winpf.prior_pmin");
    if (p.heat_half_life_decode)
        check_range(*p.heat_half_life_decode, 1U, std::numeric_limits<unsigned>::max(), "heat_half_life_decode");
    if (p.heat_half_life_prefill)
        check_range(*p.heat_half_life_prefill, 1U, std::numeric_limits<unsigned>::max(), "heat_half_life_prefill");
    if (p.hysteresis_ratio) check_prob(*p.hysteresis_ratio, "hysteresis_ratio");
    if (p.landing_deadline_margin) check_prob(*p.landing_deadline_margin, "landing_deadline_margin");
    if (p.topic_shift_threshold) check_prob(*p.topic_shift_threshold, "topic_shift_threshold");

    // 2. Apply TOML [tierstream.policy] and [tierstream.policy.winpf].
    if (const auto* policy_val = model.find("tierstream.policy")) {
        if (!std::holds_alternative<Value::Table>(policy_val->data))
            throw std::invalid_argument("tierstream.policy must be a table");
        for (const auto& [key, val] : std::get<Value::Table>(policy_val->data)) {
            if (key == "evict") {
                p.evict = parse_evict(policy_string(val, "evict"));
            } else if (key == "seed") {
                p.seed = parse_seed_mode(policy_string(val, "seed"));
            } else if (key == "landings_per_lookahead") {
                p.landings_per_lookahead = policy_uint(val, "landings_per_lookahead", 0U, 4096U);
            } else if (key == "landing_ttl") {
                p.landing_ttl = policy_uint(val, "landing_ttl", 0U, 1024U);
            } else if (key == "disk_queue") {
                if (std::holds_alternative<std::string>(val.data)) {
                    const auto& s = std::get<std::string>(val.data);
                    if (s != "auto")
                        throw std::invalid_argument("tierstream.policy.disk_queue string must be \"auto\"");
                    p.disk_queue = std::nullopt;
                } else if (std::holds_alternative<std::int64_t>(val.data)) {
                    p.disk_queue = policy_uint(val, "disk_queue", 1U, 64U);
                } else {
                    throw std::invalid_argument("tierstream.policy.disk_queue must be \"auto\" or integer 1..64");
                }
            } else if (key == "clean_copies") {
                p.clean_copies = policy_uint(val, "clean_copies", 0U, 4096U);
            } else if (key == "bank_keep") {
                p.bank_keep = policy_uint(val, "bank_keep", 0U, 2U);
            } else if (key == "wb_defer") {
                p.wb_defer = policy_bool(val, "wb_defer");
            } else if (key == "heat_half_life_decode") {
                p.heat_half_life_decode = policy_uint(val, key, 1U, std::numeric_limits<unsigned>::max());
            } else if (key == "heat_half_life_prefill") {
                p.heat_half_life_prefill = policy_uint(val, key, 1U, std::numeric_limits<unsigned>::max());
            } else if (key == "hysteresis_ratio") {
                p.hysteresis_ratio = policy_prob(val, key);
            } else if (key == "landing_deadline_margin") {
                p.landing_deadline_margin = policy_prob(val, key);
            } else if (key == "topic_shift_threshold") {
                p.topic_shift_threshold = policy_prob(val, key);
            } else if (key == "wb_stream") {
                p.wb_stream = policy_bool(val, "wb_stream");
            } else if (key == "winpf") {
                if (!std::holds_alternative<Value::Table>(val.data))
                    throw std::invalid_argument("tierstream.policy.winpf must be a table");
                for (const auto& [wkey, wval] : std::get<Value::Table>(val.data)) {
                    if (wkey == "enable") {
                        p.winpf.enable = policy_bool(wval, "winpf.enable");
                    } else if (wkey == "prior") {
                        const auto& s = policy_string(wval, "winpf.prior");
                        if (s.empty())
                            throw std::invalid_argument("tierstream.policy.winpf.prior must not be empty");
                        p.winpf.prior = s;
                    } else if (wkey == "prior_layers") {
                        p.winpf.prior_layers = policy_uint(wval, "winpf.prior_layers", 0U, 64U);
                    } else if (wkey == "prior_pmin") {
                        p.winpf.prior_pmin = policy_prob(wval, "winpf.prior_pmin");
                    } else {
                        throw std::invalid_argument("unknown tierstream.policy.winpf key: " + wkey);
                    }
                }
            } else {
                throw std::invalid_argument("unknown tierstream.policy key: " + key);
            }
        }
    }

    // 3. Apply platform / runtime recipe defaults (override TOML baseline; overridden by env and CLI).
    apply_overrides(p, platform_defaults);

    // 4. Apply environment overrides via strix::envcfg (never raw getenv).
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_EVICT"); v && v[0] != '\0')
        p.evict = parse_evict(v);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_SEED"); v && v[0] != '\0')
        p.seed = parse_seed_mode(v);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_LANDINGS_PER_LOOKAHEAD"); v && v[0] != '\0')
        p.landings_per_lookahead = parse_env_uint("STRIX_TIERSTREAM_LANDINGS_PER_LOOKAHEAD", v, 0U, 4096U);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_LANDING_TTL"); v && v[0] != '\0')
        p.landing_ttl = parse_env_uint("STRIX_TIERSTREAM_LANDING_TTL", v, 0U, 1024U);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_DISK_QUEUE"); v && v[0] != '\0')
        p.disk_queue = parse_disk_queue(v);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_CLEAN_COPIES"); v && v[0] != '\0')
        p.clean_copies = parse_env_uint("STRIX_TIERSTREAM_CLEAN_COPIES", v, 0U, 4096U);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_BANK_KEEP"); v && v[0] != '\0')
        p.bank_keep = parse_env_uint("STRIX_TIERSTREAM_BANK_KEEP", v, 0U, 2U);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_WB_DEFER"); v && v[0] != '\0')
        p.wb_defer = strix::envcfg::parse_strict_flag("STRIX_TIERSTREAM_WB_DEFER", v, p.wb_defer);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_WB_STREAM"); v && v[0] != '\0')
        p.wb_stream = strix::envcfg::parse_strict_flag("STRIX_TIERSTREAM_WB_STREAM", v, p.wb_stream);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_WINPF_ENABLE"); v && v[0] != '\0')
        p.winpf.enable = strix::envcfg::parse_strict_flag("STRIX_TIERSTREAM_WINPF_ENABLE", v, p.winpf.enable);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_WINPF_PRIOR"); v && v[0] != '\0')
        p.winpf.prior = v;
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_WINPF_PRIOR_LAYERS"); v && v[0] != '\0')
        p.winpf.prior_layers = parse_env_uint("STRIX_TIERSTREAM_WINPF_PRIOR_LAYERS", v, 0U, 64U);
    if (const char* v = strix::envcfg::text("STRIX_TIERSTREAM_WINPF_PRIOR_PMIN"); v && v[0] != '\0')
        p.winpf.prior_pmin = parse_env_prob("STRIX_TIERSTREAM_WINPF_PRIOR_PMIN", v);

    // 5. Apply CLI overrides (highest precedence).
    apply_overrides(p, overrides);

    return p;
}

Profile profile(const model_description::ModelDescription& model) {
    Profile p;
    auto list = [&](const char* path) {
        Keys ids;
        if (auto v = model.find(path))
            for (auto& x : std::get<Array>(v->data))
                ids.push_back(integer(x));
        return ids;
    };
    auto scalar = [&](std::initializer_list<const char*> names) {
        for (auto name : names)
            if (auto v = model.find(name)) return integer(*v);
        return 0U;
    };
    auto layers = scalar({"dims.layers", "params.n_layers", "layers"});
    auto width = scalar({"tierstream.experts_per_layer", "moe.n_routed_experts", "params.moe.num_experts"});
    p.layer_weights = list("tierstream.layer_weights");
    p.units = list("tierstream.units_per_layer");
    p.moe_layers = list("tierstream.moe_layers");
    const auto* pattern = model.find("params.hybrid_layer_pattern");
    if (!pattern) pattern = model.find("extras.hybrid_layer_pattern");
    if (!pattern) pattern = model.find("hybrid_layer_pattern");
    if (p.moe_layers.empty() && pattern) {
        const auto& text = std::get<std::string>(pattern->data);
        for (unsigned i = 0; i < text.size(); ++i)
            if (text[i] == 'E') {
                check(i != 0, "missing hybrid expert predecessor");
                p.moe_layers.push_back(i - 1);
            }
    } else if (p.moe_layers.empty()) {
        p.moe_layers.resize(p.units.empty() ? layers : p.units.size());
        std::iota(p.moe_layers.begin(), p.moe_layers.end(), 0U);
    }
    const auto banks = p.moe_layers.size() + scalar({"tierstream.extra_banks"});
    if (p.units.empty()) p.units.assign(banks, width);
    check(p.units.size() == banks, "wrong expert bank count");
    for (auto l : p.moe_layers)
        check(!layers || l < layers, "MoE layer out of range");
    auto base = offsets(p.units);
    check(p.layer_weights.empty() || p.layer_weights.size() == p.units.size(), "wrong layer weight count");
    for (auto w : p.layer_weights)
        check(w != 0, "zero layer weight");
    p.guard_layers = list("tierstream.guard_layers");
    for (auto l : list("extras.engram_layer_ids")) {
        if (l) p.guard_layers.push_back(l - 1);
        p.guard_layers.push_back(l);
    }
    unique(p.guard_layers);
    for (auto l : p.guard_layers)
        check(!layers || l < layers, "guard layer out of range");
    for (auto name : {"tierstream.pin_experts", "tierstream.fixed_experts"})
        if (auto v = model.find(name))
            for (auto& x : std::get<Array>(v->data)) {
                const auto& pair = std::get<Array>(x.data);
                check(pair.size() == 2, "expected [layer, expert]");
                p.fixed.push_back(key_of(base, integer(pair[0]), integer(pair[1])));
            }
    for (auto l : list("tierstream.fixed_layers")) {
        check(l < p.units.size(), "fixed layer out of range");
        for (auto k = base[l]; k < base[l + 1]; ++k)
            p.fixed.push_back(k);
    }
    unique(p.fixed);
    return p;
}
Keys fixed_keys(const Profile& p, const Options& opts) {
    auto keys = p.fixed;
    auto base = offsets(p.units);
    for (auto& pin : opts.pins)
        keys.push_back(pair_key(base, pin));
    unique(keys);
    return keys;
}

Keys read_seed(const std::string& path, View units, std::string_view sha, Heat* heat) {
    auto base = offsets(units);
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read residency seed " + path);
    std::string line, format, hash, layers, shape, token;
    std::getline(in, line);
    std::istringstream header(line);
    header >> format >> hash >> layers >> shape;
    bool legacy = format == "ds41-residency-v1";
    const bool canonical = format == "tierstream-residency-v2";
    check(legacy || canonical || format == "tierstream/residency-v2" || format == "residency-v2", "unknown residency format");
    check(hash == "sha256=" + std::string(sha) && layers == "layers=" + std::to_string(units.size()) &&
              (legacy ? shape == "experts=" + std::to_string(units.front()) &&
                            std::all_of(units.begin(), units.end(), [&](auto n) { return n == units.front(); })
                      : canonical ? shape == "experts=" + geometry(units, true)
                      : shape == "units_per_layer=" + geometry(units)),
          "residency model / geometry mismatch");
    std::optional<unsigned> count;
    unsigned pins = 0;
    while (header >> token) {
        if (token.starts_with("n=")) count = number(token.substr(2));
        if (canonical && token.starts_with("pinned=")) pins = number(token.substr(7));
    }
    check(!canonical || count.has_value(), "missing residency count");
    Keys pinned;
    std::vector<bool> is_pin(base.back());
    for (unsigned i = 0; i < pins; ++i) {
        check(bool(in >> token), "missing residency pin");
        auto key = pair_key(base, token);
        check(!is_pin[key], "duplicate residency pin");
        is_pin[key] = true;
        pinned.push_back(key);
    }
    Keys result;
    std::vector<bool> seen(base.back());
    Heat counts(base.back());
    bool scored = false;
    while (in >> token) {
        const auto first = token.find(':');
        const auto split = legacy || first == token.npos ? token.npos : token.find(':', first + 1);
        auto key = legacy ? number(token) : pair_key(base, std::string_view(token).substr(0, split));
        if (result.empty()) scored = split != token.npos;
        check(scored == (split != token.npos), "mixed residency heat");
        if (scored) {
            const auto end = token.data() + token.size();
            const auto parsed = std::from_chars(token.data() + split + 1, end, counts.at(key));
            check(parsed.ec == std::errc{} && parsed.ptr == end, "invalid residency heat");
        }
        check(key < base.back() && !seen[key], "invalid or duplicate residency key");
        seen[key] = true;
        result.push_back(key);
    }
    check(in.eof() && (!result.empty() || !pinned.empty()) && (!count || result.size() == *count), "incomplete residency seed");
    // Equal-size units at uniform transfer cost: the global heat prefix
    // maximizes saved traffic at both cuts. Preserve seed rank on ties.
    if (scored) std::stable_sort(result.begin(), result.end(), [&](auto a, auto b) { return counts[a] > counts[b]; });
    if (!pinned.empty()) {
        for (auto k : result) if (!is_pin[k]) pinned.push_back(k);
        result.swap(pinned);
    }
    if (heat) *heat = std::move(counts);
    return result;
}
std::string encode_seed(View keys, View units, std::string_view sha, std::span<const std::uint64_t> heat) {
    auto base = offsets(units);
    check(heat.empty() || heat.size() == base.back(), "invalid residency heat geometry");
    // The device API can truncate its order at the hot + warm capacity.
    // Keep observed file keys too so the next cut considers their mass.
    Keys ranked(keys.begin(), keys.end());
    std::vector<bool> seen(base.back());
    for (auto k : keys) {
        check(k < base.back() && !seen[k], "invalid or duplicate residency key");
        seen[k] = true;
    }
    for (unsigned k = 0; k < heat.size(); ++k)
        if (heat[k] && !seen[k]) ranked.push_back(k);
    check(!ranked.empty(), "empty residency");
    std::ostringstream out;
    out << "tierstream-residency-v2 sha256=" << sha << " layers=" << units.size()
        << " experts=" << geometry(units, true) << " pinned=0 n=" << ranked.size() << '\n';
    for (auto key : ranked) {
        auto l = bank(base, key);
        out << l << ':' << key - base[l] << ':' << (heat.empty() ? 0 : heat[key]) << '\n';
    }
    return out.str();
}

Keys Slice::local(View global_keys) const {
    check(count && count <= width && first <= width - count, "invalid expert slice");
    Keys result;
    for (auto k : global_keys)
        if (k % width >= first && k % width - first < count) result.push_back(k / width * count + k % width - first);
    return result;
}
Keys Slice::global(View local_keys) const {
    check(count && count <= width && first <= width - count, "invalid expert slice");
    Keys result;
    for (auto k : local_keys) {
        auto key = std::uint64_t(k / count) * width + first + k % count;
        check(key <= UINT32_MAX, "global key overflow");
        result.push_back(static_cast<unsigned>(key));
    }
    return result;
}

Keys order(View seed, View units, View weights, unsigned resident, unsigned pinned, View fixed, bool skew_aware) {
    auto base = offsets(units);
    const auto size = base.back();
    check(resident <= size && pinned <= size - resident && fixed.size() <= resident, "invalid tier sizes");
    check(weights.empty() || weights.size() == units.size(), "wrong layer weight count");
    for (auto w : weights)
        check(w != 0, "zero tier weight");
    Keys result;
    std::vector<bool> seen(size);
    std::vector<Keys> ranked(units.size());
    Keys used(units.size()), allocated(units.size());
    for (auto k : fixed) {
        ++allocated[bank(base, k)];
        check(!seen[k], "duplicate pin");
        seen[k] = true;
        result.push_back(k);
    }
    auto add = [&](unsigned k) {
        check(k < size, "invalid seed key");
        if (seen[k]) return;
        seen[k] = true;
        if (weights.empty())
            result.push_back(k);
        else
            ranked[bank(base, k)].push_back(k);
    };
    // Fix both hot and warm prefixes in global rank order. Only unranked
    // keys compete for the remaining quota when a seed is partial.
    if (skew_aware && !seed.empty()) {
        if (result.size() == resident) std::fill(allocated.begin(), allocated.end(), 0);
        for (auto k : seed) {
            check(k < size, "invalid seed key");
            if (seen[k]) continue;
            seen[k] = true;
            result.push_back(k);
            ++allocated[bank(base, k)];
            if (result.size() == resident || result.size() == resident + pinned)
                std::fill(allocated.begin(), allocated.end(), 0);
        }
    } else {
        for (auto k : seed) add(k);
    }
    for (unsigned k = 0; k < size; ++k)
        add(k);
    // D'Hondt restarts for each tier. Fixed slots count toward the hot quota.
    for (auto limit : {resident, resident + pinned, size}) {
        if (result.size() > limit) continue;
        while (result.size() < limit) {
            auto best = units.size();
            for (unsigned l = 0; l < units.size(); ++l) {
                if (used[l] == ranked[l].size()) continue;
                if (best == units.size() || std::uint64_t(weights[l]) * (1 + allocated[best]) >
                                                std::uint64_t(weights[best]) * (1 + allocated[l]))
                    best = l;
            }
            result.push_back(ranked[best][used[best]++]);
            ++allocated[best];
        }
        std::fill(allocated.begin(), allocated.end(), 0);
    }
    return result;
}
void Protection::assign(View fixed, unsigned width) {
    check(width && width <= INT32_MAX, "invalid protection width");
    rows.clear();
    for (auto k : fixed) {
        if (rows.size() <= k / width) rows.resize(k / width + 1);
        rows[k / width].push_back(static_cast<int>(k % width));
    }
}
Keys seed_from_routes(const std::string& routes, const std::string& seqmod, std::uint32_t L, std::uint32_t E) {
    std::vector<double> freq(std::size_t{L} * E, 0.0);
    const auto mk = split(seqmod, ':');
    const auto M = std::stoul(mk.at(0)), Kf = std::stoul(mk.at(1));
    check(M != 0, "zero route fold");
    std::ifstream rf(routes);
    if (!rf) throw std::runtime_error("cannot read --routes");
    std::string line;
    long seq = -1;
    while (std::getline(rf, line)) {
        if (line.rfind("# seq", 0) == 0) {
            ++seq;
            continue;
        }
        if (line.empty() || line[0] == '#' || (seq >= 0 && static_cast<unsigned long>(seq) % M == Kf)) continue;
        std::istringstream ls(line);
        std::string item;
        while (ls >> item) {
            const auto colon = item.find(':');
            if (colon == std::string::npos) continue;
            const auto l = static_cast<std::uint32_t>(std::stoul(item.substr(0, colon)));
            if (l >= L) continue;
            for (const auto& v : split(item.substr(colon + 1), ',')) {
                const auto e = static_cast<std::uint32_t>(std::stoul(v));
                if (e < E) freq[std::size_t{l} * E + e] += 1.0;
            }
        }
    }
    std::vector<std::uint32_t> idx(std::size_t{L} * E);
    std::iota(idx.begin(), idx.end(), 0U);
    std::stable_sort(idx.begin(), idx.end(), [&](std::uint32_t a, std::uint32_t b) { return freq[a] > freq[b]; });
    return idx;
}

} // namespace strix::tier
