#pragma once
// Shared driver of the cohort benches (N concurrent requests through the shared multi-request decoder,
// strix/serve/cohort_decode.hpp, on any backend of the shared slot cohort strix/serve/packed_slot_cohort.hpp): request
// workloads, the timed arms, the solo references and the EXACT check (every request's ids equal its solo run). An app
// parses its engine's own arguments, builds the engine and the backend, and calls run().
// Token-id workloads, no tokenizer:
//   --workload prose  random ids (drafts rarely proposed)
//   --workload edit   a random block, a separator, then the block's start (an induction copy: context drafts accepted)
//   --workload mixed  alternating
//   --prompts FILE    one request per line, comma-separated ids (overrides --workload)
// Common arguments: [--lanes N (default: --requests; 1 = one lane, the requests queue)] [--prefill-rows N]
//   [--conc 1,2,4,8] [--draft off,on,pinned,lane,pinned-lane] [--max-tokens 128] [--max-pos 4096] [--workload edit]
//   [--requests 8] [--prior 13.3,0.113,0.13] [--max-seconds 100] [--temperature 0] [--top-k 0] [--top-p 1] [--min-p 0]
//   [--seed 0] [--print-ids]
#include "strix/core/parse_number.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace strix::apps::cohort_bench {

namespace sv = strix::serve;
using Clock = std::chrono::steady_clock;

inline std::vector<std::uint32_t> parse_list(const std::string& s) {
    std::vector<std::uint32_t> out;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(static_cast<std::uint32_t>(std::stoul(t)));
    return out;
}

struct Lcg {
    std::uint64_t s;
    std::uint32_t next(std::uint32_t lo, std::uint32_t hi) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return lo + static_cast<std::uint32_t>((s >> 33U) % (hi - lo));
    }
};

// ids in [lo, hi): the engine's vocabulary range of ordinary tokens
inline std::vector<std::uint32_t> make_prompt(const std::string& kind, std::uint32_t index, std::uint32_t lo = 1000,
                                              std::uint32_t hi = 100000, std::uint32_t separator = 198) {
    Lcg r{0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(index) * 0x100000001b3ULL)};
    std::vector<std::uint32_t> p;
    if (kind == "prose") {
        const std::uint32_t n = r.next(64, 256);
        for (std::uint32_t i = 0; i < n; ++i) p.push_back(r.next(lo, hi));
    } else {
        std::vector<std::uint32_t> block;
        for (std::uint32_t i = 0; i < 160; ++i) block.push_back(r.next(lo, hi));
        p = block;
        p.push_back(separator);
        p.insert(p.end(), block.begin(), block.begin() + 16);
    }
    return p;
}

struct Options {
    std::string workload = "edit", prompts_file;
    std::uint32_t lanes = 0, prefill_rows = 0;
    std::vector<std::uint32_t> conc = {1, 2, 4, 8};
    std::vector<std::string> drafts = {"off", "on"};
    std::uint32_t max_tokens = 128, max_pos = 4096, n_req = 0;
    double max_seconds = 100;
    bool print_ids = false;
    strix::TokenSamplingPolicy sampling;
    sv::CycleCost prior{13.3, 0.113, 0.13, 0.0};

    [[nodiscard]] std::uint32_t max_concurrency() const {
        if (conc.empty()) throw std::invalid_argument("--conc is empty");
        return *std::max_element(conc.begin(), conc.end());
    }
};

enum class CapacityArgs { lanes, automatic };

// engine_arg(arg, next) consumes an engine argument (returns false for an unknown one; next() reads its value).
using EngineArg = std::function<bool(const std::string&, const std::function<std::string()>&)>;
inline Options parse(int argc, char** argv, const EngineArg& engine_arg,
                     CapacityArgs capacity = CapacityArgs::lanes, const std::function<void()>& validate = {}) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const std::function<std::string()> next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        const auto read_sampling_value = [&](auto& value) {
            const auto parsed = core::parse_number<std::remove_reference_t<decltype(value)>>(next());
            if (!parsed) throw std::invalid_argument(a + " has an invalid value");
            value = *parsed;
        };
        if (capacity == CapacityArgs::lanes && a == "--lanes") o.lanes = static_cast<std::uint32_t>(std::stoul(next()));
        else if (capacity == CapacityArgs::lanes && a == "--prefill-rows") o.prefill_rows = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--conc") o.conc = parse_list(next());
        else if (a == "--draft") {
            o.drafts.clear();
            std::stringstream ss(next());
            std::string t;
            while (std::getline(ss, t, ',')) o.drafts.push_back(t);
        } else if (a == "--max-tokens") o.max_tokens = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--max-pos") o.max_pos = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--workload") o.workload = next();
        else if (a == "--prompts") o.prompts_file = next();
        else if (a == "--requests") o.n_req = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--max-seconds") o.max_seconds = std::stod(next());
        else if (a == "--print-ids") o.print_ids = true;
        else if (a == "--temperature") read_sampling_value(o.sampling.temperature);
        else if (a == "--top-k") read_sampling_value(o.sampling.top_k);
        else if (a == "--top-p") read_sampling_value(o.sampling.top_p);
        else if (a == "--min-p") read_sampling_value(o.sampling.min_p);
        else if (a == "--seed") read_sampling_value(o.sampling.seed);
        else if (a == "--prior") {
            const auto t0 = next();
            if (std::sscanf(t0.c_str(), "%lf,%lf,%lf", &o.prior.fixed_ms, &o.prior.row_ms, &o.prior.lane_ms) != 3)
                throw std::invalid_argument("--prior fixed,row,lane");
        } else if (!engine_arg(a, next)) throw std::invalid_argument("unknown argument " + a);
    }
    if (validate) validate();
    strix::validate_token_sampling_policy(o.sampling);
    const auto max_conc = o.max_concurrency();
    if (o.n_req == 0) o.n_req = max_conc;
    if (o.n_req < max_conc) throw std::invalid_argument("--requests below the largest --conc");
    if (o.lanes == 0) o.lanes = o.n_req;
    return o;
}

inline std::vector<sv::CohortRequest> requests(const Options& o, std::uint32_t lo = 1000, std::uint32_t hi = 100000,
                                               std::uint32_t separator = 198) {
    std::vector<sv::CohortRequest> reqs;
    if (!o.prompts_file.empty()) {
        std::ifstream f(o.prompts_file);
        if (!f) throw std::runtime_error("cannot open " + o.prompts_file);
        std::string line;
        while (std::getline(f, line) && reqs.size() < o.n_req)
            if (!line.empty()) reqs.push_back({reqs.size(), parse_list(line), o.max_tokens, {}, o.sampling});
        if (reqs.size() < o.n_req) throw std::runtime_error("--prompts has fewer lines than --requests");
    } else {
        for (std::uint32_t i = 0; i < o.n_req; ++i) {
            const std::string kind = o.workload == "mixed" ? (i % 2 ? "prose" : "edit") : o.workload;
            reqs.push_back({i, make_prompt(kind, i, lo, hi, separator), o.max_tokens, {}, o.sampling});
        }
    }
    return reqs;
}

inline std::uint64_t longest_prompt(const std::vector<sv::CohortRequest>& reqs) {
    std::uint64_t longest = 0;
    for (const auto& r : reqs) longest = std::max<std::uint64_t>(longest, r.prompt.size());
    return longest;
}

struct ArmResult {
    double wall_ms = 0, agg = 0, req_mean = 0, ttft_mean = 0;
    std::uint64_t tokens = 0, steps = 0, rows = 0, drafted = 0, accepted = 0;
    std::uint64_t prompt_groups = 0, grouped_prompts = 0;
    std::map<std::uint64_t, std::vector<std::uint32_t>> ids;
    sv::CycleCost fit{};
    std::uint64_t arm_rounds[3] = {};  // round arms: drafts / context / off rounds
};

struct ArmPolicy {
    std::function<sv::CohortConfig()> configure;
    bool report_prompt_groups = false;
};

// The CohortBackend of a binding: the binding itself, or the shared cohort it holds (cohort()).
template <class Backend>
sv::CohortBackend& cohort_of(Backend& be) {
    if constexpr (requires { be.cohort(); }) return be.cohort();
    else return be;
}

template <class Backend>
ArmResult run_arm(Backend& be, const std::vector<sv::CohortRequest>& reqs, std::uint32_t conc, bool draft,
                  const sv::CycleCost& prior, const ArmPolicy& policy, bool round_arms = true, bool round_drafts = true) {
    auto& drafts = [&]() -> auto& {
        if constexpr (requires { be.set_drafting(draft); }) return be;
        else return be.drafts();
    }();
    drafts.set_drafting(draft);
    drafts.set_round_drafts(round_drafts);
    sv::CohortConfig cfg;
    if (policy.configure) cfg = policy.configure();
    else {
        // A backend with prompt passes of its own takes whole prompt pieces of its served width.
        if constexpr (requires { be.prompt_rows(); }) cfg.prompt_slice = be.prompt_rows();
        if constexpr (requires { be.select_by_live(); }) cfg.lane_speculation.select_by_live = draft && be.select_by_live();
    }
    cfg.context_draft = draft;
    cfg.lane_speculation.enabled = draft;
    cfg.prior = prior;
    cfg.round_arms.enabled = round_arms;
    sv::CohortDecoder dec(cohort_of(be), cfg);
    ArmResult a;
    const auto t0 = Clock::now();
    for (std::uint32_t i = 0; i < conc; ++i) dec.submit(reqs.at(i));
    dec.run();
    a.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    double req_sum = 0, ttft_sum = 0;
    for (auto& r : dec.take_finished()) {
        if (!r.error.empty()) throw std::runtime_error("request " + std::to_string(r.id) + " refused: " + r.error);
        a.tokens += r.ids.size();
        a.drafted += r.drafted;
        a.accepted += r.accepted;
        const double span = r.done_ms - r.submit_ms;
        req_sum += span > 0 ? static_cast<double>(r.ids.size()) * 1000.0 / span : 0.0;
        ttft_sum += r.first_ms - r.submit_ms;
        a.ids[r.id] = std::move(r.ids);
    }
    a.agg = a.wall_ms > 0 ? static_cast<double>(a.tokens) * 1000.0 / a.wall_ms : 0.0;
    a.req_mean = req_sum / conc;
    a.ttft_mean = ttft_sum / conc;
    a.steps = dec.steps();
    a.rows = dec.physical_rows();
    a.prompt_groups = dec.prompt_groups();
    a.grouped_prompts = dec.grouped_prompts();
    a.fit = dec.cost();
    for (std::size_t k = 0; k < 3; ++k) a.arm_rounds[k] = dec.round_arm_rounds(k);
    return a;
}

// Warm (untimed), solo references (draft off, request i alone), then every (draft, C) arm with its ids checked against
// the solo runs. Returns 0 when every arm's ids are equal, 3 otherwise.
template <class Backend>
int run(Backend& be, const Options& o, const std::vector<sv::CohortRequest>& reqs, const ArmPolicy& policy = {}) {
    const auto max_conc = o.max_concurrency();
    if (strix::token_sampling_enabled(o.sampling))
        std::printf("sampling=sampling-v1 temperature=%g top_k=%u top_p=%g min_p=%g seed=%llu\n",
                    static_cast<double>(o.sampling.temperature), o.sampling.top_k, static_cast<double>(o.sampling.top_p),
                    static_cast<double>(o.sampling.min_p), static_cast<unsigned long long>(o.sampling.seed));
    const auto t_start = Clock::now();
    const auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - t_start).count(); };
    {  // warm: drafted windows and the slot prefill path (not timed)
        std::vector<sv::CohortRequest> warm(reqs.begin(), reqs.begin() + max_conc);
        for (auto& w : warm) w.max_tokens = 16;
        (void)run_arm(be, warm, max_conc, true, o.prior, policy);
    }
    std::printf("cohort warm done %.1f s\n", elapsed());
    std::map<std::uint64_t, std::vector<std::uint32_t>> solo;
    for (std::uint32_t i = 0; i < max_conc; ++i) {
        if (elapsed() > o.max_seconds) throw std::runtime_error("inner time limit reached in solo references");
        const std::vector<sv::CohortRequest> one{reqs[i]};
        auto a = run_arm(be, one, 1, false, o.prior, policy);
        std::printf("solo id=%u tokens=%llu tok_s=%.1f ttft_ms=%.1f\n", i, static_cast<unsigned long long>(a.tokens), a.agg, a.ttft_mean);
        solo[i] = a.ids.at(i);
    }
    bool all_equal = true;
    for (const auto& d : o.drafts) {
        for (const auto c : o.conc) {
            if (elapsed() > o.max_seconds) {
                std::printf("SKIP arm draft=%s C=%u (inner time limit)\n", d.c_str(), c);
                all_equal = false;
                continue;
            }
            // "pinned": drafts on with the per-regime round arms off (every round drafts); "pinned-lane" / "lane": the same
            // with each lane's MTP chain drafted on its own (no MTP round)
            const bool lane_mtp = d == "lane" || d == "pinned-lane";
            const auto a = run_arm(be, reqs, c, d != "off", o.prior, policy, d != "pinned" && d != "pinned-lane", !lane_mtp);
            std::uint32_t equal = 0;
            for (const auto& [id, ids] : a.ids) equal += ids == solo.at(id) ? 1U : 0U;
            all_equal = all_equal && equal == c;
            const auto groups = policy.report_prompt_groups
                ? " prompt_groups=" + std::to_string(a.prompt_groups) + " grouped_prompts=" + std::to_string(a.grouped_prompts)
                : std::string{};
            std::printf("arm draft=%s C=%u agg_tok_s=%.1f req_tok_s_mean=%.1f ttft_ms_mean=%.1f wall_ms=%.0f tokens=%llu "
                        "steps=%llu rows_per_step=%.2f drafted=%llu accepted=%llu fit=%.2f/%.3f/%.3f rounds=%llu/%llu/%llu%s ids_equal=%u/%u\n",
                        d.c_str(), c, a.agg, a.req_mean, a.ttft_mean, a.wall_ms, static_cast<unsigned long long>(a.tokens),
                        static_cast<unsigned long long>(a.steps), a.steps ? static_cast<double>(a.rows) / static_cast<double>(a.steps) : 0.0,
                        static_cast<unsigned long long>(a.drafted), static_cast<unsigned long long>(a.accepted), a.fit.fixed_ms,
                        a.fit.row_ms, a.fit.lane_ms, static_cast<unsigned long long>(a.arm_rounds[0]),
                        static_cast<unsigned long long>(a.arm_rounds[1]), static_cast<unsigned long long>(a.arm_rounds[2]), groups.c_str(), equal, c);
            if (o.print_ids)
                for (const auto& [id, ids] : a.ids) {
                    std::printf("ids C=%u request=%llu", c, static_cast<unsigned long long>(id));
                    for (const auto token : ids) std::printf(" %u", token);
                    std::puts("");
                }
            std::fflush(stdout);
        }
    }
    std::printf("COHORT_DONE ids_equal_all=%s elapsed_s=%.1f\n", all_equal ? "yes" : "no", elapsed());
    return all_equal ? 0 : 3;
}

}  // namespace strix::apps::cohort_bench
