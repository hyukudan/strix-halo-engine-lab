// Lone-lane speculation of the shared cohort decoder (strix/serve/lane_speculation.hpp).
#include "strix/spec/lane/lane_speculation.hpp"

#include "strix/device/gate.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/startup_warmup.hpp"
#include "strix/spec/cost/cost_table_cache.hpp"
#include "strix/spec/device_accept.hpp"
#include "strix/spec/selector/block_setup.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>

namespace strix::serve {
namespace {

// STRIX_SPEC_DEVICE_ACCEPT: the greedy prefix runs through the device-accept body (spec/device_accept.hpp),
// the same contract the device kernel evaluates; off keeps the host prefix. Both give the same count.
std::uint32_t accept_greedy(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
                            std::span<const std::uint32_t> stops) {
    if (spec::device_accept_enabled()) return spec::device_accept_count(drafts, target, stops);
    return static_cast<std::uint32_t>(spec::greedy_matching_prefix(drafts, target, stops));
}

}  // namespace

struct LaneDepthCosts {
    struct Draft {
        std::vector<double> ms;
        std::vector<double> acceptance;
    };
    std::vector<double> verify;
    std::map<std::string, Draft, std::less<>> drafts;
    bool use_draft_seeds = false;
    bool startup = false;
};

std::shared_ptr<const LaneDepthCalibration> lane_depth_calibration(
    std::uint64_t vocabulary, std::string_view engine, const device::Visible& device,
    std::span<const std::filesystem::path> assets, std::string_view program) {
    auto input = std::make_shared<LaneDepthCalibration>();
    input->vocabulary = vocabulary;
    input->key.engine = engine;
    if (!device.uuid.empty() || !device.pci.empty())
        input->key.device = device.arch + ";" + device.uuid + ";" + device.pci + ";" +
            std::to_string(device.memory_bytes) + ";" + std::to_string(device.compute_units);

    const auto system_time = []<class FileTime>(FileTime time) {
        using Clock = typename FileTime::clock;
        if constexpr (requires { Clock::to_sys(time); }) {
            return Clock::to_sys(time);
        } else {
            const auto utc = Clock::to_utc(time);
            using UtcClock = typename decltype(utc)::clock;
            return UtcClock::to_sys(utc);
        }
    };
    // Checkpoint and drafter assets may be single files or directories of shards.
    // Read their metadata, without touching the model payloads during startup.
    std::vector<std::string> files;
    const auto identify = [&](const std::filesystem::path& path) {
        std::error_code ec;
        const auto canonical = std::filesystem::weakly_canonical(path, ec);
        if (ec) return false;
        const auto time = std::filesystem::last_write_time(canonical, ec);
        if (ec) return false;
        std::string id = canonical.string() + ";" + std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
            system_time(time).time_since_epoch()).count());
        if (std::filesystem::is_regular_file(canonical, ec)) {
            const auto bytes = std::filesystem::file_size(canonical, ec);
            if (ec) return false;
            id += ";" + std::to_string(bytes);
        }
        if (ec) return false;
        files.push_back(std::move(id));
        return true;
    };
    for (const auto& asset : assets) {
        if (asset.empty()) continue;
        if (!identify(asset)) {
            input->key.device.clear(); // a missing identity disables cache reuse
            break;
        }
        std::error_code ec;
        if (std::filesystem::is_directory(asset, ec)) {
            auto entry = std::filesystem::directory_iterator(asset, ec);
            for (const auto end = std::filesystem::directory_iterator(); !ec && entry != end; entry.increment(ec)) {
                if (!identify(entry->path())) {
                    input->key.device.clear();
                    break;
                }
            }
        }
        if (ec) input->key.device.clear();
    }
    std::ranges::sort(files);
    std::string model;
    for (const auto& file : files) model += std::to_string(file.size()) + ":" + file;
    input->key.model = cost_table_hash_hex(model);
    input->key.policy = program; // the scheduler adds the admitted width and environment
    return input;
}

std::shared_ptr<const LaneDepthCosts> read_lane_depth_costs(std::istream& in) {
    auto costs = std::make_shared<LaneDepthCosts>();
    std::string line;
    if (!std::getline(in, line) || (line != "strix-lane-depth-cost/v1" && line != "strix-lane-depth-cost/v1\r"))
        throw std::invalid_argument("lane depth calibration: expected strix-lane-depth-cost/v1");
    const auto append = [](std::vector<double>& series, std::size_t row, double ms, std::size_t cap) {
        if (row != series.size() + 1U || row > cap || !std::isfinite(ms) || ms <= 0.0)
            throw std::invalid_argument("lane depth calibration: expected contiguous rows and positive finite costs");
        series.push_back(ms);
    };
    while (std::getline(in, line)) {
        if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string kind;
        if (!(row >> kind)) continue;
        std::size_t depth = 0;
        double ms = 0.0;
        if (kind == "verify" && row >> depth >> ms) {
            append(costs->verify, depth, ms, spec::max_proposal + 1U);
        } else if (kind == "draft") {
            std::string name;
            double acceptance = 0.0;
            if (!(row >> name >> depth >> ms >> acceptance) || !(acceptance >= 0.0 && acceptance <= 1.0))
                throw std::invalid_argument("lane depth calibration: expected draft <arm> <depth> <ms> <acceptance>");
            auto& draft = costs->drafts[name];
            append(draft.ms, depth, ms, spec::max_proposal);
            draft.acceptance.push_back(acceptance);
        } else {
            throw std::invalid_argument("lane depth calibration: expected verify <rows> <ms> or a draft row");
        }
        std::string extra;
        if (row >> extra) throw std::invalid_argument("lane depth calibration: unexpected field");
    }
    if (!in.eof() || costs->verify.empty())
        throw std::invalid_argument("lane depth calibration: could not read verify costs");
    return costs;
}

void bind_lane_depth_costs(CohortConfig::LaneSpeculation& config, bool admitted, const CycleCost* prior) {
    if (!admitted) return;
    const char* path = envcfg::text("STRIX_SERVE_CHAIN_DEPTH_COSTS");
    const bool calibrated = path && *path && std::string_view(path) != "0";
    if (calibrated) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("STRIX_SERVE_CHAIN_DEPTH_COSTS: cannot open calibration");
        config.depth_costs = read_lane_depth_costs(in);
    } else {
        if (!prior || !envcfg::flag("STRIX_SERVE_CHAIN_WORK_PRICING", true, EnvFlagMatch::exact)) return;
        auto costs = std::make_shared<LaneDepthCosts>();
        const auto limit = std::min(config.max_rows, spec::max_proposal + 1U);
        for (std::uint32_t rows = 1U; rows <= limit; ++rows) {
            const auto ms = prior->fixed_ms + prior->lane_ms + prior->row_ms * rows;
            if (!(ms > 0.0) || !std::isfinite(ms))
                throw std::invalid_argument("lane depth work prior: expected positive finite verify costs");
            costs->verify.push_back(ms);
        }
        costs->use_draft_seeds = true;
        config.depth_costs = std::move(costs);
    }
    std::fprintf(stderr, "strix-lane-depth-cost/v1 verify_rows=%zu calibrated_drafters=%zu source=%s\n",
                 config.depth_costs->verify.size(), config.depth_costs->drafts.size(),
                 calibrated ? "table" : "work-prior");
}

LaneSpeculator::Linear::Linear(const Config& config, spec::ChainDrafter* model)
    : selector_([&] {
          spec::ArmSelectorConfig policy;
          policy.clock_ms = config.clock_ms;
          return policy;
      }()) {
    spec::BlockSetup setup;
    setup.dual_sam = config.dual_sam;
    auto& sam = *setup.dual_sam;
    sam.mode = spec::resolve_sam_mode(sam.mode);
    setup.max_rows = sam_verify_limit(config.rows, sam);
    if (sam.enabled()) rows_.reserve(setup.max_rows);
    if (sam.mode == spec::SamMode::standalone) model = nullptr;
    const bool prefer_model = config.prefer_model || sam.mode == spec::SamMode::hybrid;
    if (!config.verify_ms.empty()) {
        setup.seed = [&config, max_rows = setup.max_rows](spec::BlockDrafter& d) {
            d.seed_verify_curve(std::span<const double>(config.verify_ms), max_rows);
        };
    }
    setup.tune = [&](spec::BlockConfig& c) {
        c.copy = config.copy;
        c.proposer.index.capacity = config.lookup_tokens;
        c.clock_ms = config.clock_ms;
    };
    auto& lookup = spec::make_block_drafter(lookup_, setup);
    const auto add_lookup = [&] { selector_.add(lookup, config.copy ? "lookup" : "serial"); };
    if (!model || !prefer_model) add_lookup();
    if (model) {
        setup.tune = [&](spec::BlockConfig& c) {
            c.copy = false;
            c.chain_max_k = config.model_depth;
            c.clock_ms = config.clock_ms;
        };
        setup.chain = [model](spec::BlockConfig&) { return model; };
        selector_.add(spec::make_block_drafter(model_, setup), std::string(config.model_name), 0.0,
                      [this](std::uint64_t, std::uint32_t rows) { return model_ready_ && rows > 1; });
        if (prefer_model) add_lookup();
    }
}

void LaneSpeculator::Linear::start(std::span<const std::uint32_t> prompt, std::uint32_t anchor) {
    selector_.commit(prompt);
    selector_.commit(std::span(&anchor, 1));
    anchor_ = anchor;
}

std::span<const std::uint32_t> LaneSpeculator::Linear::prepare(const spec::StepParams& params, bool model_ready) {
    if (!rows_.empty() || params.max_rows == 0 || params.remaining == 0 || params.tree_rows != 0)
        throw std::logic_error("linear lane: invalid prepare");
    model_ready_ = model_ready;
    context_ = params.context;
    arm_ = selector_.begin_pass(context_, std::min(params.max_rows, params.remaining));
    started_ms_ = selector_.now_ms();
    block_ = selector_.drafter(arm_).next(params);
    rows_.push_back(anchor_);
    rows_.insert(rows_.end(), block_.drafts.begin(), block_.drafts.end());
    return rows_;
}

spec::StepRecord LaneSpeculator::Linear::finish(std::span<const std::uint32_t> greedy,
                                              std::span<const std::uint32_t> stops, double verify_ms,
                                              std::vector<std::uint32_t>& emitted) {
    if (rows_.empty() || greedy.size() != rows_.size())
        throw std::logic_error("linear lane: wrong verify row count");
    const auto accepted = accept_greedy(block_.drafts, greedy, stops);
    const auto kept = greedy.first(accepted + 1);
    selector_.drafter(arm_).observe(block_, accepted, verify_ms, kept, context_);
    selector_.end_pass(arm_, kept, selector_.now_ms() - started_ms_, {}, !block_.drafts.empty());
    anchor_ = kept.back();
    emitted.assign(kept.begin(), kept.end());
    rows_.clear();
    spec::StepRecord record;
    record.source = block_.source;
    record.rows = block_.rows();
    record.proposed = static_cast<std::uint32_t>(block_.drafts.size());
    record.accepted = accepted;
    record.copy = block_.copy;
    record.ext = block_.ext;
    record.emitted = accepted + 1;
    record.verify_ms = verify_ms;
    record.draft_ms = block_.draft_ms;
    selector_.drafter(arm_).recycle_copy(block_);
    return record;
}

void CohortLaneTarget::verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) {
    if (tokens.empty()) throw std::logic_error("cohort lane target: a verify needs the anchor row");
    if (rows_ != 0U) throw std::logic_error("cohort lane target: verify over an uncommitted window");
    const CohortGroup group{lane_, static_cast<std::uint32_t>(tokens.size()), sampler_ != nullptr};
    greedy.assign(tokens.size(), 0U);
    backend_.verify(std::span<const CohortGroup>(&group, 1U), tokens, greedy);
    rows_ = group.rows;
    if (sampler_) {
        try {
            if (!sampler_->rng_digest() && backend_.sample_window(lane_, *sampler_, first_position_, greedy)) {
                device_picks_ = greedy;
                return;
            }
            spec::select_linear_rows(tokens.subspan(1), greedy, [&](std::uint32_t row) {
                const auto position = first_position_ + row;
                if (backend_.samples_policy_on_device(sampler_->policy()))
                    return backend_.sample_row(lane_, row, *sampler_, position);
                return sampler_->decide(backend_.read_row_logits(lane_, row), position, nullptr).token;
            }, stops_);
        } catch (...) {
            try { backend_.discard_verify(); } catch (...) {}
            rows_ = 0;
            throw;
        }
    }
}

void CohortLaneTarget::commit(std::uint32_t k) {
    if (rows_ == 0U || k < 1U || k > rows_) throw std::logic_error("cohort lane target: commit outside the verified window");
    const std::uint32_t keep[1] = {k};
    backend_.commit(keep);
    if (!device_picks_.empty()) {
        for (const auto token : std::span(device_picks_).first(k)) sampler_->count(TokenDecision{token});
        device_picks_.clear();
    }
    rows_ = 0;
}

spec::StepRecord NativeLaneDecoder::step(CohortBackend& backend, NativeLaneDraftPolicy* policy,
                                         const NativeLaneRequest& request) {
    if (request.room == 0U) throw std::logic_error("native lane decode needs a target row");
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](auto start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    spec::StepRecord record;
    kept_ = 0U;
    rows_.assign(1U, request.anchor);
    const bool draft = policy && request.room > 1U && policy->plan(request);
    if (draft) {
        const auto start = Clock::now();
        const CohortProposal proposal{request.lane, request.room - 1U, 0U, request.position, request.anchor,
            request.sampler ? CohortOutput::sampled : CohortOutput::greedy, request.sampler};
        backend.propose_round(std::span(&proposal, 1U));
        drafts_.clear();
        probability_.clear();
        backend.propose(proposal, drafts_, probability_);
        if (drafts_.size() > proposal.room || drafts_.size() != probability_.size())
            throw std::logic_error("native lane decode received an invalid proposal");
        if (!drafts_.empty()) {
            const auto rows = policy->choose_rows(request, probability_);
            if (rows == 0U || rows > drafts_.size() + 1U)
                throw std::logic_error("native lane window exceeds its offer");
            rows_.insert(rows_.end(), drafts_.begin(), drafts_.begin() + (rows - 1U));
        }
        record.draft_ms = elapsed(start);
    }
    CohortLaneTarget target(backend, request.lane, request.sampler);
    target.set_first_position(request.position + 1U);
    target.set_stops(request.stops);
    const auto start = Clock::now();
    target.verify(rows_, top_);
    const auto offered = std::span(rows_).subspan(1U);
    const auto accepted = accept_greedy(offered, top_, request.stops);
    target.commit(accepted + 1U);
    kept_ = accepted + 1U;
    record.verify_ms = elapsed(start);
    record.rows = static_cast<std::uint32_t>(rows_.size());
    record.proposed = record.rows - 1U;
    record.emitted = accepted + 1U;
    record.accepted = accepted;
    record.source = record.proposed != 0U ? spec::Source::model : spec::Source::serial;
    if (policy) policy->observe(request, record);
    return record;
}

void LaneSpeculator::Chain::attach(spec::ChainDrafter* target) {
    engine_ = target;
    if (engine_ && rule_) engine_->set_row_rule(*rule_);
}

void LaneSpeculator::Chain::set_row_rule(const spec::RowRule& rule) {
    rule_ = rule;
    if (engine_) engine_->set_row_rule(rule);
}

void LaneSpeculator::Chain::set_first_position(std::uint64_t position) {
    if (engine_) engine_->set_first_position(position);
}

void LaneSpeculator::Chain::draft(std::span<const std::uint32_t> prefix, std::uint32_t k,
                                  std::vector<std::uint32_t>& out) {
    if (!engine_) throw std::logic_error("lane speculator: chain draft without a model drafter");
    engine_->draft(prefix, k, out);
}

bool LaneSpeculator::Chain::draft_prelaunch(std::span<const std::uint32_t> prefix, std::uint32_t k,
                                            std::vector<std::uint32_t>& out, const spec::PrelaunchFn& launch) {
    if (!engine_) throw std::logic_error("lane speculator: chain draft without a model drafter");
    return engine_->draft_prelaunch(prefix, k, out, launch);
}

void LaneSpeculator::Chain::accept(std::span<const std::uint32_t> emitted) {
    if (engine_) engine_->accept(emitted);
}

bool LaneSpeculator::Chain::defer_draft() noexcept {
    return engine_ ? engine_->defer_draft() : false;
}

std::uint32_t LaneSpeculator::Chain::max_extension(std::uint32_t prefix, std::uint32_t chain_max_k) const noexcept {
    return engine_ ? engine_->max_extension(prefix, chain_max_k) : chain_max_k;
}

void LaneSpeculator::Chain::price_verify(const spec::Arbiter& arbiter, std::uint64_t context, strix::spec::ChainPrice price) {
    if (engine_) engine_->price_verify(arbiter, context, price);
}

std::span<const std::uint32_t> LaneSpeculator::Chain::runner_ups() const {
    return engine_ ? engine_->runner_ups() : std::span<const std::uint32_t>();
}

std::span<const float> LaneSpeculator::Chain::runner_up_gaps() const {
    return engine_ ? engine_->runner_up_gaps() : std::span<const float>();
}

void LaneSpeculator::Chain::accept_path(std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> rows) {
    if (engine_) engine_->accept_path(emitted, rows);
}

namespace {
// The cohort's block setup: the engine's tuning and seeds, the configured probe-loss keys, learned prices (the
// command line's auto mode without a persisted cost table), greedy rows.
spec::BlockSetup lane_setup(const CohortBackend& backend, const CohortConfig::LaneSpeculation& config,
                            std::uint32_t max_rows, spec::ChainDrafter* chain) {
    spec::BlockSetup setup;
    setup.dual_sam = config.dual_sam;
    setup.max_rows = sam_verify_limit(max_rows, config.dual_sam);
    setup.probe_loss = config.probe_loss;
    setup.tune = [&backend](spec::BlockConfig& c) { backend.tune_lane_speculation(c); };
    setup.chain = [chain](spec::BlockConfig&) { return chain; };
    setup.seed = [&backend](spec::BlockDrafter& d) { backend.seed_lane_speculation(d); };
    return setup;
}

void bind_depth_costs(spec::BlockSetup& setup, const LaneDepthCosts& costs, std::string_view name,
                      bool steady_arm = false, std::span<const double> prior = {}, bool separate_lookup = false) {
    const auto found = costs.drafts.find(name);
    const auto* draft = found == costs.drafts.end() ? nullptr : &found->second;
    setup.max_rows = std::min(setup.max_rows, static_cast<std::uint32_t>(costs.verify.size()));
    setup.prices = [&costs, draft, steady_arm, prior, separate_lookup](spec::BlockConfig& c, spec::ChainDrafter* chain) {
        c.fixed_costs = true;
        c.frozen_prices = true;
        c.hybrid = false;  // draft costs apply to proposals from the anchor
        c.arbiter.fixed_verify_ms = costs.verify;
        std::erase_if(c.arbiter.windows, [&](auto rows) { return rows > costs.verify.size(); });
        c.max_block = std::min(c.max_block, c.arbiter.windows.back());
        if (draft) {
            c.chain_max_k = std::min(c.chain_max_k, static_cast<std::uint32_t>(draft->ms.size()));
            c.fixed_chain_ms = draft->ms;
            c.arbiter.model_position_prior = draft->acceptance;
            if (costs.startup && !chain) c.arbiter.fixed_lookup_ms = draft->ms;
        } else if (!costs.use_draft_seeds) {
            c.chain = false;  // a series is required to price this model's drafts
        }
        if (steady_arm && chain) {
            if (c.arbiter.model_position_prior.empty())
                c.arbiter.model_position_prior.assign(prior.begin(), prior.end());
            c.arbiter.separate_model_positions = true;
            if (separate_lookup) c.copy = false;
        }
    };
}

using CalibrationClock = std::chrono::steady_clock;
constexpr std::uint32_t calibration_width = 8U;
constexpr unsigned calibration_warmups = 2U, calibration_samples = 3U;
constexpr unsigned calibration_visits = calibration_warmups + calibration_samples + 2U;

struct LaneCalibrationBudget {
    const std::function<double()>& clock_ms;
    std::chrono::milliseconds limit;
    CalibrationClock::time_point start = CalibrationClock::now();
    double start_ms = now_ms();

    [[nodiscard]] double now_ms() const {
        return clock_ms ? clock_ms() :
            std::chrono::duration<double, std::milli>(CalibrationClock::now().time_since_epoch()).count();
    }

    [[nodiscard]] bool expired() const {
        return CalibrationClock::now() - start >= limit ||
               (clock_ms && now_ms() - start_ms >= static_cast<double>(limit.count()));
    }
};

struct LanePriceSample {
    std::array<double, calibration_samples> samples{};
    unsigned warmed = 0U;
    unsigned count = 0U;

    void add(double ms, bool captured) {
        if (captured) {
            *this = {};
        } else if (std::isfinite(ms) && ms > 0.0) {
            if (warmed < calibration_warmups) ++warmed;
            else samples[count++] = ms;
        }
    }
    [[nodiscard]] bool complete() const { return count == samples.size(); }
    [[nodiscard]] double median_ms() const {
        auto sorted = samples;
        std::ranges::sort(sorted);
        return sorted[sorted.size() / 2U];
    }
    [[nodiscard]] double price(double quantum_ms, bool draft) const {
        if (!complete()) return 0.0;
        const auto units = median_ms() / quantum_ms;
        return quantum_ms * (draft ? std::floor(units) + 0.5 : std::max(1.0, std::round(units)));
    }
};

template<class Trial>
LanePriceSample warm_lane_price(const LaneCalibrationBudget&, Trial&& trial) {
    LanePriceSample sample;
    // Stages run whole: the budget is read only before a stage starts (callers), so a published table always holds
    // the same fixed sample counts (no wall-clock-dependent partial table).
    for (unsigned visit = 0U; visit < calibration_visits && !sample.complete(); ++visit) {
        exec::GraphCaptureWatch capture;
        const auto elapsed = trial();
        sample.add(elapsed, capture.captured());
    }
    return sample;
}

std::string draft_entry(std::string_view arm, std::size_t depth, std::size_t cap) {
    return "d." + std::to_string(cap) + "." + std::to_string(depth) + "." + std::string(arm);
}

std::shared_ptr<LaneDepthCosts> cached_lane_prices(const CostTableCache& cache, std::uint32_t width) {
    const auto data = CostTableCache::read_file(cache.file(), cache.key());
    if (data.status != CostTableLoad::loaded) return {};
    auto costs = std::make_shared<LaneDepthCosts>();
    costs->startup = true;
    for (std::uint32_t rows = 1U; rows <= width; ++rows) {
        const auto entry = data.entries.find("v." + std::to_string(rows));
        if (entry == data.entries.end() || entry->second.samples < calibration_samples) return {};
        costs->verify.push_back(entry->second.ms);
    }
    for (const auto& [name, sample] : data.entries) {
        if (!name.starts_with("d.") || sample.samples < calibration_samples) continue;
        const auto cap_end = name.find('.', 2U);
        if (cap_end == std::string::npos) return {};
        const auto depth_end = name.find('.', cap_end + 1U);
        if (depth_end == std::string::npos || depth_end + 1U == name.size()) return {};
        const auto number = [&](std::size_t begin, std::size_t end) {
            std::uint32_t value = 0;
            const auto parsed = std::from_chars(name.data() + begin, name.data() + end, value);
            return parsed.ec == std::errc{} && parsed.ptr == name.data() + end ? value : 0U;
        };
        const auto cap = number(2U, cap_end);
        const auto depth = number(cap_end + 1U, depth_end);
        if (cap >= width || depth == 0U || depth > cap) return {};
        auto& curve = costs->drafts[name.substr(depth_end + 1U)].ms;
        if (curve.empty()) curve.resize(cap);
        if (curve.size() != cap || curve[depth - 1U] != 0.0) return {};
        curve[depth - 1U] = sample.ms;
    }
    for (const auto& [name, draft] : costs->drafts)
        if (std::ranges::find(draft.ms, 0.0) != draft.ms.end()) return {};
    return costs->drafts.empty() ? nullptr : costs;
}

// A verify wall does not fall with rows: a wider window is the narrower one plus rows. A measured curve that falls
// by more than a price quantum was taken during a stall (e.g. rows 1..6 at 22..44 ms, then rows 7 and 8 at 145 and
// 89 ms): it is not a property of the target. Returns the first width (1-based) priced above its successor, or 0.
std::size_t verify_curve_contradiction(const std::vector<LanePriceSample>& samples, double tolerance_ms) {
    for (std::size_t i = 1U; i < samples.size() && samples[i - 1U].complete() && samples[i].complete(); ++i)
        if (samples[i].median_ms() + tolerance_ms < samples[i - 1U].median_ms()) return i;
    return 0U;
}

std::shared_ptr<LaneDepthCosts> measure_lane_prices(
    CohortBackend& backend, const CohortConfig::LaneSpeculation& config, std::uint32_t width,
    std::uint32_t prompt_slice, const LaneCalibrationBudget& budget, CostTableCache::Entries& entries,
    bool& persist) {
    persist = true;
    // Reserve room for target probes (a second verify stage when the first contradicts itself) and two model
    // arms. Keep checking context room as each additional model sample advances the anchor.
    const auto max_advances = width * calibration_visits * 4U;
    constexpr std::uint32_t lane = 0U;
    bool trial_started = false;
    bool verify_pending = false;
    std::shared_ptr<LaneDepthCosts> costs;
    std::exception_ptr failure;
    try {
        const auto positions = backend.max_positions();
        if (positions <= max_advances + width + 1U || budget.expired()) return {};
        const auto context = std::min({64U, prompt_slice, positions - max_advances - width});
        if (context < 2U) return {};
        const auto prompt = startup_warmup_prompt(context, config.startup_depth_calibration->vocabulary);
        const auto prefill_rows = backend.prefill_emits_first() ? prompt.size() : prompt.size() - 1U;
        const CohortPrefillScope scope{prompt.size(), prompt.size() + max_advances + width, true};
        CohortLaneTarget target(backend, lane);
        std::vector<std::uint32_t> top, drafts, rows = startup_warmup_prompt(width,
            config.startup_depth_calibration->vocabulary, 1U);
        top.reserve(width);
        drafts.reserve(width - 1U);
        auto position = std::uint64_t{prefill_rows};

        trial_started = true;
        if (!backend.live_decode_weight_routes()) (void)backend.request_weight_route_scoped(lane, scope);
        backend.prefill_request(lane, std::span(prompt).first(prefill_rows), true, scope);
        auto anchor = backend.prefill_emits_first() ? backend.prefill_top(lane) : prompt.back();
        if (backend.live_decode_weight_routes()) (void)backend.request_weight_route_scoped(lane, scope);
        const auto verify = [&](std::uint32_t count) {
            rows.front() = anchor;
            const auto start = budget.now_ms();
            verify_pending = true;
            target.verify(std::span(rows).first(count), top);
            target.commit(1U);
            verify_pending = false;
            const auto ms = budget.now_ms() - start;
            anchor = top.front();
            ++position;
            return ms;
        };

        // Warm and measure one physical width at a time. Interleaving cold
        // widths can evict a just-captured program before its first warm replay.
        // The verify widths are the first stage: the budget is read before it starts, so a prompt that exhausted
        // it buys no verify (the empty samples publish no table).
        std::vector<LanePriceSample> verify_samples(width);
        const bool verify_stage = !budget.expired();
        for (std::uint32_t count = 1U; verify_stage && count <= width; ++count)
            verify_samples[count - 1U] = warm_lane_price(budget, [&] { return verify(count); });
        // Choose a power-of-two grid from the speed of the bound target.
        // The slow scalar target gets a coarser grid than a sub-ms GPU pass.
        const auto quantum = [&] {
            return !verify_samples.front().complete() ? 1.0 :
                std::exp2(std::floor(std::log2(std::max(0.012, verify_samples.front().median_ms()) / 12.0)));
        };
        // A contradicting curve is measured once more and each width keeps its cheaper median (a stall only adds
        // time). If the merged curve still contradicts, this process uses it but the cost-table cache does not keep
        // it: a cached table is reused by every later start with the same key.
        if (const auto first = verify_curve_contradiction(verify_samples, quantum()); first != 0U) {
            bool remeasured = false;
            if (!budget.expired()) {
                remeasured = true;
                for (std::uint32_t count = 1U; count <= width; ++count) {
                    auto again = warm_lane_price(budget, [&] { return verify(count); });
                    auto& kept = verify_samples[count - 1U];
                    if (again.complete() && (!kept.complete() || again.median_ms() < kept.median_ms()))
                        kept = again;
                }
            }
            const auto still = verify_curve_contradiction(verify_samples, quantum());
            persist = still == 0U;
            std::fprintf(stderr, "strix-chain-startup-verify-recheck/v1 rows=%zu remeasured=%d contradiction=%zu "
                                 "persist=%d\n", first, remeasured ? 1 : 0, still, persist ? 1 : 0);
        }
        costs = std::make_shared<LaneDepthCosts>();
        costs->startup = true;
        const auto sample_prices = [&](const std::vector<LanePriceSample>& samples,
                                       std::vector<double>& curve, std::string_view arm, double quantum_ms) {
            for (std::size_t i = 0U; i < samples.size(); ++i) {
                const auto price = samples[i].price(quantum_ms, !arm.empty());
                if (price == 0.0) break;
                curve.push_back(price);
                const auto name = arm.empty() ? "v." + std::to_string(i + 1U) : draft_entry(arm, i + 1U, samples.size());
                entries.emplace(name, CostTableEntry{price, samples[i].count});
            }
            return curve.size() == samples.size();
        };

        const auto verify_quantum = quantum();
        if (sample_prices(verify_samples, costs->verify, {}, verify_quantum) && !budget.expired() &&
            backend.lane_speculation_ready(lane)) {
            const auto arms = backend.lane_chain_arms(lane, anchor, position);
            bool complete = !arms.empty();
            for (const auto& arm : arms) {
                if (budget.expired() || !CostTableCache::valid_name(draft_entry(arm.name, width - 1U, width - 1U))) {
                    complete = false;
                    break;
                }
                std::vector<LanePriceSample> samples;
                auto setup = lane_setup(backend, config, width, arm.chain);
                spec::bind_chain_arm(setup, arm, arm.chain);
                std::optional<spec::BlockDrafter> drafter;
                if (arm.chain) {
                    const auto& policy = spec::make_block_drafter(drafter, setup);
                    const auto cap = std::min(width - 1U, policy.chain_max_k());
                    samples.resize(cap);
                    std::uint32_t admitted_depth = 0U;
                    for (std::uint32_t k = 1U; k <= cap; ++k) {
                        samples[k - 1U] = warm_lane_price(budget, [&] {
                            if (position >= scope.positions - width ||
                                (arm.available && !arm.available(position, k + 1U))) return 0.0;
                            drafts.clear();
                            const auto start = budget.now_ms();
                            // The unpriced call runs the same proposal program before any confidence trim.
                            arm.chain->draft({}, k, drafts);
                            const auto elapsed = budget.now_ms() - start;
                            const bool full_offer = drafts.size() == k;
                            if (full_offer) admitted_depth = std::max(admitted_depth, k);
                            // Retire the synthetic window; past the deadline no verify is bought (the stage
                            // still records its fixed sample count).
                            if (!budget.expired()) {
                                (void)verify(1U);
                                for (const auto& follower : arms)
                                    if (follower.chain) follower.chain->accept(std::span(&anchor, 1U));
                            }
                            return full_offer ? elapsed : 0.0;
                        });
                    }
                    // A checkpoint can have a smaller native K than its generic lane tuning.
                    samples.resize(admitted_depth);
                } else if (arm.copy) {
                    setup.prices = [](spec::BlockConfig& c, spec::ChainDrafter*) { c.force_lookup = true; };
                    auto& lookup = spec::make_block_drafter(drafter, setup);
                    const auto pattern = startup_warmup_prompt(2U * width, config.startup_depth_calibration->vocabulary, 2U);
                    for (unsigned i = 0U; i < 4U; ++i) lookup.commit(pattern);
                    lookup.commit(std::span(pattern).first(width));
                    samples.resize(width - 1U);
                    for (std::uint32_t k = 1U; k < width; ++k) {
                        samples[k - 1U] = warm_lane_price(budget, [&] {
                            spec::StepParams params;
                            params.context = position;
                            params.max_rows = params.remaining = k + 1U;
                            const auto start = CalibrationClock::now();
                            const auto plan = lookup.plan(params, true);
                            const auto elapsed = std::chrono::duration<double, std::milli>(
                                CalibrationClock::now() - start).count();
                            return plan.block.copy == k ? elapsed : 0.0;
                        });
                    }
                } else continue;
                // Rounding draft bins to their centers absorbs adjacent small
                // probe variations without rounding a short lookup to zero.
                if (samples.empty() || !sample_prices(samples, costs->drafts[arm.name].ms, arm.name,
                                                      arm.chain ? verify_quantum : verify_quantum / 8.0))
                    complete = false;
            }
            if (!complete) costs.reset();
        } else costs.reset();
    } catch (...) {
        failure = std::current_exception();
    }

    // Cleanup failures are fatal: the backend may still own the transaction
    // or synthetic slot. Keep the trial error in the diagnostic as well.
    try {
        if (verify_pending) backend.discard_verify();
        if (trial_started) backend.release(lane);
    } catch (...) {
        if (failure) {
            try { std::rethrow_exception(failure); }
            catch (const std::exception& error) {
                std::fprintf(stderr, "strix-chain-startup-calibration: %s\n", error.what());
            } catch (...) {}
        }
        throw;
    }
    if (failure) {
        try { std::rethrow_exception(failure); }
        catch (const std::exception& error) {
            std::fprintf(stderr, "strix-chain-startup-calibration: %s\n", error.what());
            return {};
        }
    }
    return costs;
}
}  // namespace

void calibrate_lane_depth(CohortBackend& backend, CohortConfig::LaneSpeculation& config,
                          std::uint32_t max_rows, std::uint32_t prompt_slice) {
    const auto& input = config.startup_depth_calibration;
    if (!input || input->vocabulary < 4U || !config.enabled || config.model_only || config.dual_sam.enabled() ||
        (config.depth_costs && !config.depth_costs->use_draft_seeds) ||
        !envcfg::flag("STRIX_SERVE_CHAIN_STEADY_ARMS", true, EnvFlagMatch::exact) ||
        !envcfg::flag("STRIX_SERVE_CHAIN_STARTUP_CALIBRATION", true, EnvFlagMatch::exact))
        return;
    config.arm_selector.steady_plain_floor = envcfg::flag("STRIX_SERVE_CHAIN_PLAIN_FLOOR", false, EnvFlagMatch::exact);
    const auto width = std::min({calibration_width, max_rows, backend.max_window(0U)});
    if (width < 2U) return;
    const LaneCalibrationBudget budget{config.arm_selector.clock_ms, std::chrono::milliseconds(
        envcfg::number<unsigned>("STRIX_SERVE_CHAIN_CALIBRATION_MS", kChainCalibrationBudgetMs, 1U, 60000U))};

    std::optional<CostTableCache> cache;
    if (!input->key.device.empty()) {
        if (auto directory = cost_table_directory_from_env()) {
            auto key = input->key;
            key.binary = cost_table_executable_identity();
            if (!key.binary.empty()) {
                key.policy = cost_table_policy_identity(key.policy + ";v4;rows=" + std::to_string(width) +
                    ";slice=" + std::to_string(prompt_slice) + ";context=" + std::to_string(backend.max_positions()) +
                    ";slots=" + std::to_string(backend.lanes()));
                cache.emplace(std::move(*directory), std::move(key), CostTableOptions{.recheck_fraction = 0.0,
                                                                                      .keep_first = true,
                                                                                      .keep_first_min_samples = calibration_samples});
            }
        }
    }

    auto costs = cache ? cached_lane_prices(*cache, width) : nullptr;
    const char* source = costs ? "cache" : "device";
    if (!costs) {
        CostTableCache::Entries entries;
        bool persist = true;
        costs = measure_lane_prices(backend, config, width, prompt_slice, budget, entries, persist);
        if (costs && cache && persist) {
            for (const auto& [name, sample] : entries) cache->record(name, sample);
            if (cache->store()) {
                // A concurrent startup may have published the table while we measured.
                if (auto published = cached_lane_prices(*cache, width)) costs = std::move(published);
            }
        }
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(CalibrationClock::now() - budget.start).count();
    const char* reason = costs ? "complete" : budget.expired() ? "budget" : "incomplete";
    std::fprintf(stderr, "strix-chain-startup-calibration/v1 source=%s elapsed_ms=%.3f verify_rows=%zu drafters=%zu "
                         "reason=%s plain_floor=%s\n", costs ? source : "fallback", elapsed,
                 costs ? costs->verify.size() : 0U, costs ? costs->drafts.size() : 0U, reason,
                 config.arm_selector.steady_plain_floor ? (costs ? "on" : "plain") : "off");
    if (!costs) return;
    for (std::size_t i = 0U; i < costs->verify.size(); ++i)
        std::fprintf(stderr, "strix-chain-startup-verify/v1 rows=%zu ms=%.6f\n", i + 1U, costs->verify[i]);
    for (const auto& [name, draft] : costs->drafts)
        for (std::size_t i = 0U; i < draft.ms.size(); ++i)
            std::fprintf(stderr, "strix-chain-startup-draft/v1 arm=%s depth=%zu ms=%.6f\n", name.c_str(), i + 1U, draft.ms[i]);
    config.startup_depth_costs = std::move(costs);
}

std::uint32_t validate_lane_speculation(const CohortBackend& backend, const CohortConfig::LaneSpeculation& config) {
    if (config.max_live == 0U) throw std::invalid_argument("cohort decoder: lane speculation needs max_live >= 1");
    if (config.max_rows < 2U) throw std::invalid_argument("cohort decoder: lane speculation needs max_rows >= 2");
    const std::uint32_t rows = std::max(sam_verify_limit(std::min(config.max_rows, backend.rows_per_forward()),
                                                         config.dual_sam), 1U);
    std::optional<spec::BlockDrafter> probe;
    (void)spec::make_block_drafter(probe, lane_setup(backend, config, rows, nullptr));
    return rows;
}

LaneSpeculator::LaneSpeculator(CohortBackend& backend, std::uint32_t lane, const CohortConfig::LaneSpeculation& config,
                               std::uint32_t max_rows, TokenSampler* sampler, bool use_startup_prices)
    : backend_(backend), lane_(lane), config_(config), max_rows_(max_rows),
      row_rule_(sampler ? spec::RowRule(sampler->policy(), sampler->options().request_identity) : spec::RowRule{}),
      target_(backend, lane, sampler) {
    config_.dual_sam.mode = spec::resolve_sam_mode(config_.dual_sam.mode);
    if (config_.dual_sam.enabled()) {
        config_.startup_depth_costs.reset();
        config_.depth_costs.reset();
    }
    if (sampler || !use_startup_prices) config_.startup_depth_costs.reset();
    if (config_.startup_depth_costs) config_.depth_costs = config_.startup_depth_costs;
    if (sampler) config_.depth_costs.reset();
}

bool LaneSpeculator::chained() const noexcept {
    if (selector_) return std::ranges::any_of(arms_, [](const auto& arm) { return arm->chain.engine() != nullptr; });
    return chain_.engine() != nullptr;
}

const spec::BlockDrafter& LaneSpeculator::drafter() const {
    if (selector_) return selector_->drafter(selector_->active());
    if (!drafter_) throw std::logic_error("lane speculator: not started");
    return *drafter_;
}

std::vector<const spec::BlockDrafter*> LaneSpeculator::drafters() const {
    std::vector<const spec::BlockDrafter*> all;
    if (drafter_) all.push_back(&*drafter_);
    for (const auto& arm : arms_) all.push_back(&*arm->drafter);
    return all;
}

void LaneSpeculator::reset() {
    speculator_.reset();
    selector_.reset();
    arms_.clear();
    drafter_.reset();
    seen_ = 0;
}

void LaneSpeculator::build(bool with_chain) {
    reset();
    auto setup = lane_setup(backend_, config_, max_rows_, with_chain ? &chain_ : nullptr);
    if (config_.depth_costs) bind_depth_costs(setup, *config_.depth_costs, {});
    (void)spec::make_block_drafter(drafter_, setup);
    speculator_.emplace(*drafter_, target_, row_rule_);
}

void LaneSpeculator::build_arms(const std::vector<spec::ChainArm>& offered) {
    reset();
    // The selector runs on the lane drafters' clock (the engine's tuning; default steady_clock, as the command line's).
    spec::BlockConfig tuned;
    backend_.tune_lane_speculation(tuned);
    auto policy = config_.arm_selector;
    if (tuned.clock_ms) policy.clock_ms = tuned.clock_ms;
    const bool calibrated = uses_startup_prices();
    if (calibrated) spec::bind_served_chain_arm_pricing(policy, true, policy.probe_drafts);
    if (!config_.depth_costs || (!calibrated && offered.size() < 2U)) policy.steady_probe_tokens = 0U;
    policy.steady_probe_regret = calibrated;
    policy.steady_plain_floor = calibrated && policy.steady_plain_floor;
    const bool steady = policy.steady_probe_tokens != 0U;
    // Only strip lookup from model arms when an unconditionally available lookup arm
    // is registered; a conditionally gated fallback cannot serve lookup during normal decode.
    const bool separate_lookup = std::ranges::any_of(offered, [](const auto& arm) {
        return !arm.chain && arm.copy && !arm.available;
    });
    selector_.emplace(std::move(policy));
    const auto add = [&](const spec::ChainArm& offer) {
        auto& arm = *arms_.emplace_back(std::make_unique<Arm>());
        arm.name = offer.name;
        arm.has_chain = offer.chain != nullptr;
        arm.chain.attach(offer.chain);
        auto* const chain = arm.has_chain ? &arm.chain : nullptr;
        auto setup = lane_setup(backend_, config_, max_rows_, chain);
        spec::bind_chain_arm(setup, offer, chain);
        if (config_.depth_costs)
            bind_depth_costs(setup, *config_.depth_costs, arm.name, steady, offer.position_prior, separate_lookup);
        (void)spec::make_block_drafter(arm.drafter, setup);
        const auto index = selector_->add(*arm.drafter, offer.name, offer.probe_min_tokens, offer.available,
                                          offer.wins_ties, offer.probe_max_tokens);
        if (offer.base) selector_->set_base(index);
        if (!offer.base && (offer.retired || offer.expired)) selector_->on_retire(index, offer.retired, offer.expired);
    };
    for (const auto& offer : offered) add(offer);
    if (!row_rule_.sampled()) selector_->bind_context_drafters(config_.adaptive_draft, offered);
    if (calibrated) add(spec::ChainArm{.name = "plain", .copy = false, .base = true});
    speculator_.emplace(*selector_, target_, row_rule_);
}

bool LaneSpeculator::same_arms(const std::vector<spec::ChainArm>& offered) const {
    if (offered.size() + (uses_startup_prices() ? 1U : 0U) != arms_.size()) return false;
    for (std::size_t a = 0; a < offered.size(); ++a)
        if (offered[a].name != arms_[a]->name || (offered[a].chain != nullptr) != arms_[a]->has_chain) return false;
    return true;
}

void LaneSpeculator::start(std::uint32_t anchor, std::span<const std::uint32_t> stream, std::size_t prompt_size) {
    if (stream.empty() || stream.back() != anchor)
        throw std::invalid_argument("lane speculator: the stream must end with the anchor");
    if (target_.open()) throw std::logic_error("lane speculator: start over an uncommitted window");
    const std::uint64_t position = stream.size() - 1U;  // committed positions; the anchor is the next row
    if (prompt_size == std::dynamic_extent) prompt_size = stream.size() - 1U;
    if (prompt_size > stream.size()) throw std::invalid_argument("lane speculator: prompt exceeds stream");
    const bool standalone = config_.dual_sam.mode == spec::SamMode::standalone;
    if (!standalone) backend_.lane_observe_stream(lane_, stream);
    // The engine's model drafter, restarted at (anchor, position) when its inputs for the lane are complete.
    const auto restart = [&]() -> spec::ChainDrafter* {
        if (!backend_.lane_speculation_ready(lane_)) {
            ++ready_refusals_;
            return nullptr;
        }
        spec::ChainDrafter* const engine = backend_.lane_chain_drafter(lane_, anchor, position);
        if (!engine) ++chain_refusals_;
        return engine;
    };
    if (standalone) {
        lookup_only_ = true;
        if (!started()) build(false);
    } else if (!started()) {
        if (!backend_.lane_speculation_ready(lane_)) {
            lookup_only_ = true;
            ++ready_refusals_;
        }
        // Two or more arms: the shared selector (the command line's rule: fewer arms = the single drafter).
        auto offered = lookup_only_ ? std::vector<spec::ChainArm>{} : backend_.lane_chain_arms(lane_, anchor, position);
        if (offered.size() >= 2U || (config_.depth_costs && !offered.empty()) ||
            (uses_startup_prices() && config_.arm_selector.steady_plain_floor)) {
            build_arms(offered);
            if (!offered.empty()) ++chain_starts_;
        } else {
            spec::ChainDrafter* const engine =
                lookup_only_ ? nullptr : backend_.lane_chain_drafter(lane_, anchor, position);
            if (!lookup_only_ && !engine) ++chain_refusals_;
            chain_.attach(engine);
            if (engine) ++chain_starts_;
            build(engine != nullptr);
        }
    } else if (selector_) {
        std::vector<spec::ChainArm> offered;
        if (!backend_.lane_speculation_ready(lane_)) {
            ++ready_refusals_;
        } else {
            offered = backend_.lane_chain_arms(lane_, anchor, position);
            if (!same_arms(offered)) {
                ++chain_refusals_;
                offered.clear();
            }
        }
        if (!offered.empty()) {
            for (std::size_t a = 0; a < offered.size(); ++a) arms_[a]->chain.attach(offered[a].chain);
            ++chain_starts_;
        } else {
            // The arms' chains are fixed at construction: a lookup-only lane gets one drafter without a chain (the
            // lookup index is rebuilt from the whole stream below).
            lookup_only_ = true;
            chain_.attach(nullptr);
            if (uses_startup_prices() && config_.arm_selector.steady_plain_floor)
                build_arms({});
            else
                build(false);
        }
    } else if (chain_.engine() != nullptr) {
        if (spec::ChainDrafter* const engine = restart()) {
            chain_.attach(engine);
            ++chain_starts_;
        } else {
            // The BlockDrafter's chain is fixed at construction: a lookup-only lane gets a drafter without one (the
            // lookup index is rebuilt from the whole stream below).
            lookup_only_ = true;
            chain_.attach(nullptr);
            build(false);
        }
    }
    if (seen_ > stream.size()) throw std::logic_error("lane speculator: the stream is shorter than the one it saw");
    const auto publish = [&](std::span<const std::uint32_t> ids) {
        if (selector_) selector_->commit(ids);
        else drafter_->commit(ids);
    };
    if (config_.dual_sam.enabled() && seen_ == 0U) {
        publish(stream.first(prompt_size));
        seen_ = prompt_size;
    }
    publish(stream.subspan(static_cast<std::size_t>(seen_)));
    seen_ = stream.size();
    speculator_->start(anchor);
    active_ = true;
}

spec::StepRecord LaneSpeculator::step(std::vector<std::uint32_t>& out, const spec::StepParams& params) {
    if (!active_ || !speculator_) throw std::logic_error("lane speculator: step while not active");
    const std::size_t before = out.size();
    target_.set_stops(params.stop_tokens);
    const auto record = speculator_->step(out, params);
    seen_ += out.size() - before;  // the drafter committed the emitted ids (the last one is the new anchor)
    return record;
}

spec::BlockSpeculator::Offer LaneSpeculator::offer(const spec::StepParams& params) {
    if (!active_ || target_.open()) throw std::logic_error("lane speculator: offer outside a step boundary");
    return speculator_->offer(params);
}

CohortChainDraft LaneSpeculator::chain_job(spec::BlockSpeculator::Offer& offer) {
    auto& plan = offer.plan;
    auto& wrapper = static_cast<Chain&>(speculator_->prepare_chain(offer));
    return {lane_, *wrapper.engine(), plan.block.drafts, plan.chain_depth, plan.chain_ids,
            plan.chain_wall_ms, drafter()};
}

spec::Block LaneSpeculator::complete(spec::BlockSpeculator::Offer& offer, std::vector<double>& survival) {
    auto block = speculator_->complete(offer);
    survival.resize(block.drafts.size());
    for (std::uint32_t k = 0; k < survival.size(); ++k)
        survival[k] = speculator_->survival(block, k + 1U);
    return block;
}

spec::StepRecord LaneSpeculator::settle(const spec::BlockSpeculator::Offer& offer, spec::Block&& block,
                                       std::span<const std::uint32_t> greedy, std::uint32_t keep, double verify_ms) {
    const auto record = speculator_->settle(offer, std::move(block), greedy, keep, verify_ms);
    seen_ += record.emitted;
    return record;
}

}  // namespace strix::serve
