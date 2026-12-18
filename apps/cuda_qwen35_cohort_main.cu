// strix-cuda-qwen35-cohort: N concurrent requests on the qwen35 CUDA engine through the shared multi-request decoder
// (strix/serve/cohort_decode.hpp: join / leave at step boundaries, plan_rows-priced verify windows, context drafts).
//
// Measures aggregate and per-request tok/s at each concurrency and checks every request's ids against its solo
// run (EXACT: the slot rows are bitwise the slot alone, so ids must be equal). Token-id workloads, no tokenizer:
//   --workload prose  random ids (drafts rarely proposed)
//   --workload edit   a random block, a separator, then the block's start (an induction copy: context drafts accepted)
//   --workload mixed  alternating
//   --prompts FILE    one request per line, comma-separated ids (overrides --workload)
// Usage: strix-cuda-qwen35-cohort (--model GGUF [--turbo-weights converted|native|onfly|off] | --synthetic q8_0|bf16)
//        [--conc 1,2,4,8] [--draft off,on,pinned,lane,pinned-lane] [--max-tokens 128] [--max-pos 4096] [--workload edit] [--requests 8]
//        [--prior 13.3,0.113,0.13] [--max-seconds 100] [--no-graphs]
//        [--temperature 0] [--top-k 0] [--top-p 1] [--min-p 0] [--seed 0] [--print-ids]
#include "strix/qwen35/cuda_engine.hpp"
#include "../src/qwen35/cuda/cohort_backend.hpp"
#include "cohort_bench.hpp"
#include "strix/env_flags.hpp"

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
sv::CohortConfig base_config(q::CudaCohortBackend& be) {
    sv::CohortConfig cfg;
    cfg.forward_prompts = true;
    cfg.prompt_slice = be.rows_per_forward();
    cfg.prompt_group = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const auto* value = strix::envcfg::text(name);
        return std::string(value ? value : "");
    }, sv::PrefillGroupPolicy::Mode::off).sized_to_pass_if_requested(be.rows_per_forward());
    cfg.burst_admission = cfg.prompt_group.groups();
    return cfg;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model, synth, turbo = "converted";
        bool graphs = true;
        const auto o = cb::parse(argc, argv, [&](const std::string& a, const auto& next) {
            if (a == "--model") model = next();
            else if (a == "--synthetic") synth = next();
            else if (a == "--turbo-weights") turbo = next();
            else if (a == "--no-graphs") graphs = false;
            else return false;
            return true;
        }, cb::CapacityArgs::automatic);
        const auto max_conc = o.max_concurrency();
        if (max_conc > q::cuda_cohort_slot_limit()) throw std::invalid_argument("--conc exceeds the target capacity");
        const auto reqs = cb::requests(o);
        const auto longest = cb::longest_prompt(reqs);

        const auto t_load = Clock::now();
        q::EngineOptions opt;
        if (turbo == "converted") opt.turbo_weights = q::TurboWeights::converted;
        else if (turbo == "native") opt.turbo_weights = q::TurboWeights::native;
        else if (turbo == "onfly") opt.turbo_weights = q::TurboWeights::onfly;
        else if (turbo == "off") opt.turbo_weights = q::TurboWeights::off;
        else throw std::invalid_argument("--turbo-weights expects converted|native|onfly|off");
        opt.use_graphs = graphs;
        opt.max_positions = static_cast<std::uint32_t>(std::max<std::uint64_t>(o.max_pos, longest + o.max_tokens + 64U));
        std::unique_ptr<q::CudaEngine> E;
        if (!model.empty()) E = q::CudaEngine::from_gguf(model, opt);
        else if (!synth.empty()) E = q::CudaEngine::synthetic(q::Config{}, synth == "q8_0" ? q::PackFormat::q8_0 : q::PackFormat::bf16, opt, 0x5eedULL);
        else throw std::invalid_argument("--model or --synthetic");
        q::CudaCohortSlots slots(*E);
        auto be = q::cuda_cohort_backend(slots, max_conc);
        const double load_s = std::chrono::duration<double>(Clock::now() - t_load).count();
        std::printf("cohort load %.1f s identity %s lanes %u max_pos %u workload %s requests %u max_tokens %u\n", load_s,
                    E->identity().c_str(), be.lanes(), opt.max_positions,
                    o.prompts_file.empty() ? o.workload.c_str() : "file", o.n_req, o.max_tokens);
        return cb::run(be, o, reqs, {[&] { return base_config(be); }, true});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-cuda-qwen35-cohort: %s\n", e.what());
        return 1;
    }
}
