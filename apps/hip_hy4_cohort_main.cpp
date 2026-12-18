// strix-hip-hy4-cohort: N concurrent requests on the Hy4 HIP forward through the shared multi-request decoder and the
// shared slot cohort (src/hy4/hip/cohort_backend.hpp): aggregate and per-request tok/s at each concurrency, every
// request's ids checked against its solo run (EXACT: a slot pass's rows are bitwise the slot alone). The shared driver
// apps/cohort_bench.hpp holds the workloads, arms and checks.
// Usage: strix-hip-hy4-cohort --model PART1[,PART2...] [--mtp on|off] [--prompt-rows 2048] [--head-q8 0|1]
//        + the shared arguments of apps/cohort_bench.hpp (--lanes 1 = one lane, the requests queue: the incumbent form).
#include "../src/hy4/hip/cohort_backend.hpp"
#include "cohort_bench.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <string>

namespace hb = strix::hy4::hipbind;
namespace cb = strix::apps::cohort_bench;

int main(int argc, char** argv) {
    try {
        std::string model, mtp = "on";
        std::uint32_t prompt_rows = 4096;  // the one-node FAST row of strix/profiles/hy4.hpp (what serve resolves)
        bool head_q8 = true;
        const auto o = cb::parse(argc, argv, [&](const std::string& a, const std::function<std::string()>& next) {
            if (a == "--model") model = next();
            else if (a == "--mtp") mtp = next();
            else if (a == "--prompt-rows") prompt_rows = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--head-q8") head_q8 = next() == "1";
            else return false;
            return true;
        });
        if (model.empty()) throw std::invalid_argument("--model PART1[,PART2...]");
        if (mtp != "on" && mtp != "off") throw std::invalid_argument("--mtp on|off");
        const auto reqs = cb::requests(o);
        const auto t_load = cb::Clock::now();
        hb::ForwardOptions opt;
        {
            std::stringstream ss(model);
            std::string part;
            while (std::getline(ss, part, ',')) if (!part.empty()) opt.parts.emplace_back(part);
        }
        opt.context = static_cast<std::uint32_t>(std::max<std::uint64_t>(o.max_pos, cb::longest_prompt(reqs) + o.max_tokens + 64U));
        opt.prompt_rows = prompt_rows;
        opt.head_q8 = head_q8;
        const bool wide = o.lanes > hb::rows::kMaxVerifyRows;
        opt.verify_rows = wide ? hb::rows::serve_verify_rows(o.lanes) : hb::rows::kMaxVerifyRows;
        opt.wide_cohort = wide;
        opt.nextn = mtp == "on";
        hb::Forward forward(opt);
        const std::uint32_t prefill_rows = o.prefill_rows ? o.prefill_rows : opt.context;  // whole prompts (the served piece)
        hb::HipCohortBackend be(forward, o.lanes, prefill_rows, false, wide);
        const double load_s = std::chrono::duration<double>(cb::Clock::now() - t_load).count();
        std::printf("cohort load %.1f s mtp %s prompt_rows %u head_q8 %d prefill_rows %u lanes %u max_pos %u slot_bytes %llu workload %s "
                    "requests %u max_tokens %u\n",
                    load_s, mtp.c_str(), prompt_rows, head_q8 ? 1 : 0, prefill_rows, o.lanes, opt.context,
                    static_cast<unsigned long long>(forward.slot_bytes()), o.prompts_file.empty() ? o.workload.c_str() : "file", o.n_req,
                    o.max_tokens);
        return cb::run(be, o, reqs);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-hip-hy4-cohort: %s\n", e.what());
        return 1;
    }
}
