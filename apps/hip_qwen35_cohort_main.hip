// strix-hip-qwen35-cohort: N concurrent requests on the qwen35 HIP engine through the shared multi-request decoder
// (strix/serve/cohort_decode.hpp: join / leave at step boundaries, plan_rows-priced verify windows, context drafts), bound
// the way strix-hip-qwen35-serve binds it: serve::PackedSlotCohort over HipEngine's packed slots, per-lane MTP drafts
// from serve::SlotMtpDrafts.
//
// Measures aggregate and per-request tok/s at each concurrency and checks every request's ids against its solo
// run (EXACT: the slot rows are bitwise the slot alone, so ids must be equal). Token-id workloads, no tokenizer:
//   --workload prose  random ids (drafts rarely proposed)
//   --workload edit   a random block, a separator, then the block's start (an induction copy: context drafts accepted)
//   --workload mixed  alternating
//   --prompts FILE    one request per line, comma-separated ids (overrides --workload)
// Usage: strix-hip-qwen35-cohort --model GGUF [--mtp GGUF|none] [--lanes N (default: --requests; 1 = one lane, the
//        requests queue)] [--prefill-rows N] [--paged-kv 0|1 (default 0)] [--packed-rows 16|32|64] [--group-rows N (0 = no
//        prompt groups)]
//        [--conc 1,2,4,8] [--draft off,on,pinned,lane,pinned-lane] [--max-tokens 128] [--max-pos 4096] [--workload edit] [--requests 8]
//        [--prior 13.3,0.113,0.13] [--max-seconds 100]
//        [--temperature 0] [--top-k 0] [--top-p 1] [--min-p 0] [--seed 0] [--print-ids]
#include "strix/env_flags.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace q = strix::qwen35;
namespace sv = strix::serve;
using Clock = std::chrono::steady_clock;

namespace {
// Per-lane MTP drafts of the packed cohort: the model's MTP layer on each slot's own MTP cache, every asked lane drafted in
// one MTP round (HipEngine::mtp_slot_rows). The same binding as strix-hip-qwen35-serve.
using Drafts = sv::SlotMtpDrafts<q::HipEngine, q::HipChainDev>;
using Backend = sv::PackedSlotCohort<q::HipEngine, Drafts>;

std::vector<std::uint32_t> parse_list(const std::string& s) {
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

std::vector<std::uint32_t> make_prompt(const std::string& kind, std::uint32_t index) {
    Lcg r{0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(index) * 0x100000001b3ULL)};
    std::vector<std::uint32_t> p;
    if (kind == "prose") {
        const std::uint32_t n = r.next(64, 256);
        for (std::uint32_t i = 0; i < n; ++i) p.push_back(r.next(1000, 100000));
    } else {
        std::vector<std::uint32_t> block;
        for (std::uint32_t i = 0; i < 160; ++i) block.push_back(r.next(1000, 100000));
        p = block;
        p.push_back(198);  // separator
        p.insert(p.end(), block.begin(), block.begin() + 16);
    }
    return p;
}

struct ArmResult {
    double wall_ms = 0, agg = 0, req_mean = 0, ttft_mean = 0;
    std::uint64_t tokens = 0, steps = 0, rows = 0, drafted = 0, accepted = 0;
    std::map<std::uint64_t, std::vector<std::uint32_t>> ids;
    sv::CycleCost fit{};
    std::uint64_t arm_rounds[3] = {};  // round arms: drafts / context / off rounds
};

// The scheduler the served path runs (strix-hip-qwen35-serve): the engine's prompt passes, mixed prompt rows, prompt groups.
sv::CohortConfig base_config(Backend& be, const q::HipEngine& engine, std::uint32_t packed_rows,
                             const sv::PrefillGroupPolicy& groups) {
    const auto solo = engine.slot_prompt_rows();
    const bool cuttable = solo > packed_rows;  // EXACT prefill may be cut at any row
    const auto passes = sv::packed_short_prompt_passes(solo, packed_rows, engine.slot_group_rows(),
        be.lanes() > 1U && groups.groups(), true, {cuttable ? 1U : 0U, 0U});
    be.set_prompt_passes(passes);
    sv::CohortConfig config;
    config.prompt_slice = solo;
    config.prompt_slice_decoding = cuttable ? packed_rows : 0U;
    config.prompt_group = groups;
    config.burst_admission = passes.group_rows != 0U;
    config.prompt_share = 0;
    config.forward_prompts = true;
    config.price_mixed_rows = strix::envcfg::flag("STRIX_QWEN_LANE_SPEC", false);
    return config;
}

ArmResult run_arm(Backend& be, const sv::CohortConfig& base, const std::vector<sv::CohortRequest>& reqs, std::uint32_t conc,
                  bool draft, const sv::CycleCost& prior, bool round_arms = true, bool round_drafts = true) {
    sv::CohortConfig cfg = base;
    be.drafts().set_drafting(draft);
    be.drafts().set_round_drafts(round_drafts);
    cfg.context_draft = draft;
    cfg.lane_speculation.enabled = draft;
    cfg.prior = prior;
    cfg.round_arms.enabled = round_arms;
    sv::CohortDecoder dec(be, cfg);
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
    a.fit = dec.cost();
    for (std::size_t k = 0; k < 3; ++k) a.arm_rounds[k] = dec.round_arm_rounds(k);
    return a;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model, mtp = "auto", workload = "edit", prompts_file;
        std::uint32_t lanes = 0, prefill_rows = 0, packed_rows = q::HipEngine::max_rows(), group_rows_opt = 0;
        bool paged_kv = false, group_rows_set = false;
        std::vector<std::uint32_t> conc = {1, 2, 4, 8};
        std::vector<std::string> drafts = {"off", "on"};
        std::uint32_t max_tokens = 128, max_pos = 4096, n_req = 0;
        double max_seconds = 100;
        bool print_ids = false;
        strix::TokenSamplingPolicy sampling;
        sv::CycleCost prior{13.3, 0.113, 0.13, 0.0};
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
                return argv[++i];
            };
            const auto read_sampling_value = [&](auto& value) {
                const auto input = next();
                const auto* end = input.data() + input.size();
                const auto parsed = std::from_chars(input.data(), end, value);
                if (parsed.ec != std::errc{} || parsed.ptr != end)
                    throw std::invalid_argument(a + " has an invalid value");
            };
            if (a == "--model") model = next();
            else if (a == "--mtp") mtp = next();
            else if (a == "--lanes") lanes = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--prefill-rows") prefill_rows = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--packed-rows") packed_rows = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--group-rows") {
                group_rows_opt = static_cast<std::uint32_t>(std::stoul(next()));
                group_rows_set = true;
            } else if (a == "--paged-kv") paged_kv = std::stoul(next()) != 0;
            else if (a == "--conc") conc = parse_list(next());
            else if (a == "--draft") {
                drafts.clear();
                std::stringstream ss(next());
                std::string t;
                while (std::getline(ss, t, ',')) drafts.push_back(t);
            } else if (a == "--max-tokens") max_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--max-pos") max_pos = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--workload") workload = next();
            else if (a == "--prompts") prompts_file = next();
            else if (a == "--requests") n_req = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--max-seconds") max_seconds = std::stod(next());
            else if (a == "--print-ids") print_ids = true;
            else if (a == "--temperature") read_sampling_value(sampling.temperature);
            else if (a == "--top-k") read_sampling_value(sampling.top_k);
            else if (a == "--top-p") read_sampling_value(sampling.top_p);
            else if (a == "--min-p") read_sampling_value(sampling.min_p);
            else if (a == "--seed") read_sampling_value(sampling.seed);
            else if (a == "--prior") {
                const auto t0 = next();
                if (std::sscanf(t0.c_str(), "%lf,%lf,%lf", &prior.fixed_ms, &prior.row_ms, &prior.lane_ms) != 3)
                    throw std::invalid_argument("--prior fixed,row,lane");
            } else throw std::invalid_argument("unknown argument " + a);
        }
        if (!q::HipEngine::supports_packed_rows(packed_rows))
            throw std::invalid_argument("--packed-rows expects 16, 32 or 64");
        strix::validate_token_sampling_policy(sampling);
        const bool sampled = strix::token_sampling_enabled(sampling);
        if (conc.empty()) throw std::invalid_argument("--conc is empty");
        const std::uint32_t max_conc = *std::max_element(conc.begin(), conc.end());
        if (n_req == 0) n_req = max_conc;
        if (n_req < max_conc) throw std::invalid_argument("--requests below the largest --conc");

        std::vector<sv::CohortRequest> reqs;
        if (!prompts_file.empty()) {
            std::ifstream f(prompts_file);
            if (!f) throw std::runtime_error("cannot open " + prompts_file);
            std::string line;
            while (std::getline(f, line) && reqs.size() < n_req)
                if (!line.empty()) reqs.push_back({reqs.size(), parse_list(line), max_tokens, {}, sampling});
            if (reqs.size() < n_req) throw std::runtime_error("--prompts has fewer lines than --requests");
        } else {
            for (std::uint32_t i = 0; i < n_req; ++i) {
                const std::string kind = workload == "mixed" ? (i % 2 ? "prose" : "edit") : workload;
                reqs.push_back({i, make_prompt(kind, i), max_tokens, {}, sampling});
            }
        }
        std::uint64_t longest = 0;
        for (const auto& r : reqs) longest = std::max<std::uint64_t>(longest, r.prompt.size());

        const auto t_load = Clock::now();
        q::HipEngineOptions opt;
        opt.quiet = true;
        if (prefill_rows) opt.prefill_rows = prefill_rows;
        opt.packed_rows = packed_rows;
        // No profile in this benchmark: STRIX_QWEN35_DECODE_ATTN_CORE=1 is itself the FAST-class opt-in (default off).
        opt.decode_attn_core = q::decode_attn_core::resolve(std::nullopt);
        opt.packed_paged_kv = paged_kv;  // linear slot K/V (default here): lone prompt groups run the wide prefill window
        opt.max_positions = static_cast<std::uint32_t>(std::max<std::uint64_t>(max_pos, longest + max_tokens + 64U));
        if (model.empty()) throw std::invalid_argument("--model GGUF");
        if (lanes == 0) lanes = n_req;
        if (lanes > std::min(packed_rows, q::HipEngine::max_packed_slots()))
            throw std::invalid_argument("--lanes must stay within the packed row and slot limits");
        constexpr auto default_group_rows = sv::PrefillGroupPolicy::kDefaultMaxRows;
        sv::PrefillGroupPolicy groups = sv::PrefillGroupPolicy::from_env([](const char* name) {
            const char* value = strix::envcfg::text(name);
            return std::string(value ? value : "");
        }, sv::PrefillGroupPolicy::Mode::automatic, default_group_rows + 1U);
        if (group_rows_set) {
            groups.max_rows = group_rows_opt;
            groups.mode = group_rows_opt == 0U ? sv::PrefillGroupPolicy::Mode::off : sv::PrefillGroupPolicy::Mode::automatic;
        }
        if (lanes > 1U && groups.groups()) {
            const auto slot_rows = std::uint64_t{lanes} * opt.max_positions;
            opt.slot_group_rows = static_cast<std::uint32_t>(
                std::min<std::uint64_t>({groups.max_rows, default_group_rows, slot_rows}));
        }
        {  // as the served path: a lone paged prompt takes the wide window (--prefill-rows 16: the packed width)
            const bool wide_paged = !opt.decode_attn_core && strix::envcfg::flag("STRIX_QWEN35_PAGED_PREFILL_WIDE", true);
            const auto windows = q::resolve_slot_prompt_windows(opt.prefill_rows, opt.packed_rows, opt.slot_group_rows,
                                                                opt.packed_paged_kv, wide_paged);
            opt.prefill_rows = windows.prefill_rows;
            opt.slot_group_rows = windows.group_rows;
        }
        auto E = q::HipEngine::from_gguf(model, opt);
        if (mtp == "auto") mtp = q::HipEngine::has_mtp_layer(model) ? model : "none";
        if (mtp != "none") E->load_mtp(mtp);  // before the slots are configured (each slot carries its MTP K/V)
        Backend be(*E, lanes, opt.packed_rows, opt.max_positions,
                   Drafts::Declared{q::HipEngine::mtp_max_rows(), strix::model_data::qwen3_8_27b::drafter::arms});
        const sv::CohortConfig base = base_config(be, *E, opt.packed_rows, groups);
        const double load_s = std::chrono::duration<double>(Clock::now() - t_load).count();
        std::printf("cohort load %.1f s mtp %s prefill_rows %u lanes %u max_pos %u workload %s requests %u max_tokens %u\n", load_s,
                    mtp.c_str(), E->prefill_rows(), lanes, opt.max_positions, prompts_file.empty() ? workload.c_str() : "file", n_req, max_tokens);
        if (sampled) std::printf("sampling=sampling-v1 temperature=%g top_k=%u top_p=%g min_p=%g seed=%llu\n",
                                 static_cast<double>(sampling.temperature), sampling.top_k,
                                 static_cast<double>(sampling.top_p), static_cast<double>(sampling.min_p),
                                 static_cast<unsigned long long>(sampling.seed));
        const auto t_start = Clock::now();
        const auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - t_start).count(); };

        // warm: graph shapes of drafted windows and the slot prefill path (not timed)
        {
            std::vector<sv::CohortRequest> warm(reqs.begin(), reqs.begin() + max_conc);
            for (auto& w : warm) w.max_tokens = 16;
            (void)run_arm(be, base, warm, max_conc, true, prior);
        }
        std::printf("cohort warm done %.1f s\n", elapsed());

        // solo references (draft off): request i alone
        std::map<std::uint64_t, std::vector<std::uint32_t>> solo;
        for (std::uint32_t i = 0; i < max_conc; ++i) {
            if (elapsed() > max_seconds) throw std::runtime_error("inner time limit reached in solo references");
            const std::vector<sv::CohortRequest> one{reqs[i]};
            auto a = run_arm(be, base, one, 1, false, prior);
            std::printf("solo id=%u tokens=%llu tok_s=%.1f ttft_ms=%.1f\n", i, static_cast<unsigned long long>(a.tokens), a.agg, a.ttft_mean);
            solo[i] = a.ids.at(i);
        }
        bool all_equal = true;
        for (const auto& d : drafts) {
            for (const auto c : conc) {
                if (elapsed() > max_seconds) {
                    std::printf("SKIP arm draft=%s C=%u (inner time limit)\n", d.c_str(), c);
                    all_equal = false;
                    continue;
                }
                // "pinned": drafts on with the per-regime round arms off (every round drafts); "pinned-lane" / "lane": the same with
                // each lane's MTP chain drafted on its own (no MTP round)
                const bool lane_mtp = d == "lane" || d == "pinned-lane";
                const auto a = run_arm(be, base, reqs, c, d != "off", prior, d != "pinned" && d != "pinned-lane", !lane_mtp);
                std::uint32_t equal = 0;
                for (const auto& [id, ids] : a.ids) equal += ids == solo.at(id) ? 1U : 0U;
                all_equal = all_equal && equal == c;
                std::printf("arm draft=%s C=%u agg_tok_s=%.1f req_tok_s_mean=%.1f ttft_ms_mean=%.1f wall_ms=%.0f tokens=%llu "
                            "steps=%llu rows_per_step=%.2f drafted=%llu accepted=%llu fit=%.2f/%.3f/%.3f rounds=%llu/%llu/%llu ids_equal=%u/%u\n",
                            d.c_str(), c, a.agg, a.req_mean, a.ttft_mean, a.wall_ms, static_cast<unsigned long long>(a.tokens),
                            static_cast<unsigned long long>(a.steps), a.steps ? static_cast<double>(a.rows) / static_cast<double>(a.steps) : 0.0,
                            static_cast<unsigned long long>(a.drafted), static_cast<unsigned long long>(a.accepted),
                            a.fit.fixed_ms, a.fit.row_ms, a.fit.lane_ms, static_cast<unsigned long long>(a.arm_rounds[0]),
                            static_cast<unsigned long long>(a.arm_rounds[1]), static_cast<unsigned long long>(a.arm_rounds[2]), equal, c);
                if (print_ids)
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
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-hip-qwen35-cohort: %s\n", e.what());
        return 1;
    }
}
