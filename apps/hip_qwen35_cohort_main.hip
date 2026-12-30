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
#include "cohort_bench.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/decode_attn_core.hpp"
#include "strix/qwen35/hip_engine.hpp"
#include "strix/qwen35/hip_spec_defaults.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace q = strix::qwen35;
namespace sv = strix::serve;
namespace cb = strix::apps::cohort_bench;
using cb::Clock;

namespace {
// Per-lane MTP drafts of the packed cohort: the model's MTP layer on each slot's own MTP cache, every asked lane drafted in
// one MTP round (HipEngine::mtp_slot_rows). The same binding as strix-hip-qwen35-serve.
using Drafts = sv::SlotMtpDrafts<q::HipEngine, q::HipChainDev>;
using Backend = sv::PackedSlotCohort<q::HipEngine, Drafts>;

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
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model, mtp = "auto";
        std::uint32_t packed_rows = q::HipEngine::max_rows(), group_rows_opt = 0;
        bool paged_kv = false, group_rows_set = false;
        strix::profile::Name profile = strix::profile::Name::standard;
        const auto o = cb::parse(argc, argv, [&](const std::string& a, const auto& next) {
            if (a == "--model") model = next();
            else if (a == "--mtp") mtp = next();
            else if (a == "--profile") profile = strix::profile::parse(next());
            else if (a == "--packed-rows") packed_rows = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--group-rows") {
                group_rows_opt = static_cast<std::uint32_t>(std::stoul(next()));
                group_rows_set = true;
            } else if (a == "--paged-kv") paged_kv = std::stoul(next()) != 0;
            else return false;
            return true;
        }, cb::CapacityArgs::lanes, [&] {
            if (!q::HipEngine::supports_packed_rows(packed_rows))
                throw std::invalid_argument("--packed-rows expects 16, 32 or 64");
        });
        const auto reqs = cb::requests(o);
        const auto longest = cb::longest_prompt(reqs);

        const auto t_load = Clock::now();
        q::HipEngineOptions opt;
        opt.profile = profile;
        opt.quiet = true;
        if (o.prefill_rows) opt.prefill_rows = o.prefill_rows;
        opt.packed_rows = packed_rows;
        // No profile in this benchmark: STRIX_QWEN35_DECODE_ATTN_CORE=1 is itself the FAST-class opt-in (default off).
        opt.decode_attn_core = q::decode_attn_core::resolve(std::nullopt);
        opt.packed_paged_kv = paged_kv;  // linear slot K/V (default here): lone prompt groups run the wide prefill window
        opt.max_positions = static_cast<std::uint32_t>(std::max<std::uint64_t>(o.max_pos, longest + o.max_tokens + 64U));
        if (model.empty()) throw std::invalid_argument("--model GGUF");
        const auto lanes = o.lanes;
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
                    mtp.c_str(), E->prefill_rows(), lanes, opt.max_positions,
                    o.prompts_file.empty() ? o.workload.c_str() : "file", o.n_req, o.max_tokens);
        return cb::run(be, o, reqs, {[&] { return base; }});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-hip-qwen35-cohort: %s\n", e.what());
        return 1;
    }
}
