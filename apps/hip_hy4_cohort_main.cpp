// strix-hip-hy4-cohort: N concurrent requests on the Hy4 HIP forward through the shared multi-request decoder and the
// shared slot cohort (src/hy4/hip/cohort_backend.hpp): aggregate and per-request tok/s at each concurrency, every
// request's ids checked against its solo run (EXACT: a slot pass's rows are bitwise the slot alone). The shared driver
// apps/cohort_bench.hpp holds the workloads, arms and checks.
// Usage: strix-hip-hy4-cohort --model PATH_OR_PART1[,PART2...] [--profile exact|fast|turbo] [--mtp on|off]
//        [--dfly FILE|beside|off] [--prompt-rows N] [--head-q8 0|1] [--wide]
//        + the shared arguments of apps/cohort_bench.hpp (--lanes 1 = one lane, the requests queue: the incumbent form).
#include "../src/hy4/hip/cohort_backend.hpp"
#include "cohort_bench.hpp"
#include "strix/hy4/profile_options.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <string>

namespace hb = strix::hy4::hipbind;
namespace cb = strix::apps::cohort_bench;

namespace {

#if defined(__linux__)
std::uint64_t read_proc_kib(const char* path, const char* key) {
    std::ifstream in(path);
    std::string line;
    const std::string prefix(key);
    while (std::getline(in, line)) {
        if (line.rfind(prefix, 0) != 0) continue;
        const auto pos = line.find_first_of("0123456789", prefix.size());
        if (pos == std::string::npos) return 0U;
        return std::stoull(line.substr(pos));
    }
    return 0U;
}
#endif

void print_mem_receipt(const char* tag) {
#if defined(__linux__)
    const double rss_gib = static_cast<double>(read_proc_kib("/proc/self/status", "VmRSS:")) / (1024.0 * 1024.0);
    const double hwm_gib = static_cast<double>(read_proc_kib("/proc/self/status", "VmHWM:")) / (1024.0 * 1024.0);
    const double avail_gib = static_cast<double>(read_proc_kib("/proc/meminfo", "MemAvailable:")) / (1024.0 * 1024.0);
    std::printf("cohort mem[%s] rss_gib=%.2f peak_rss_gib=%.2f mem_avail_gib=%.2f\n", tag, rss_gib, hwm_gib, avail_gib);
    std::fflush(stdout);
#else
    (void)tag;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model, mtp = "on", dfly = "off";
        bool force_wide = false;
        std::vector<std::string> raw_args(argv + 1, argv + argc);
        strix::hy4::apply_model_preset(raw_args);
        strix::profile::Inputs profile_inputs;
        const auto profile_overrides = strix::hy4::take_profile_options(raw_args, profile_inputs);
        std::vector<char*> filtered_argv;
        filtered_argv.reserve(raw_args.size() + 2U);
        filtered_argv.push_back(argv[0]);
        for (auto& s : raw_args) filtered_argv.push_back(s.data());
        filtered_argv.push_back(nullptr);
        const auto o = cb::parse(static_cast<int>(filtered_argv.size() - 1U), filtered_argv.data(),
            [&](const std::string& a, const std::function<std::string()>& next) {
                if (a == "--model") model = next();
                else if (a == "--mtp") mtp = next();
                else if (a == "--dfly") dfly = next();
                else if (a == "--wide") force_wide = true;
                else return false;
                return true;
            });
        if (model.empty()) throw std::invalid_argument("--model PATH_OR_PART1[,PART2...]");
        if (mtp != "on" && mtp != "off") throw std::invalid_argument("--mtp on|off");
        const auto reqs = cb::requests(o);
        const auto t_load = cb::Clock::now();
        hb::ForwardOptions opt;
        {
            std::stringstream ss(model);
            std::string part;
            while (std::getline(ss, part, ',')) if (!part.empty()) opt.parts.emplace_back(part);
        }
        if (opt.parts.empty()) throw std::invalid_argument("--model must list at least one GGUF part");
        opt.context = static_cast<std::uint32_t>(std::max<std::uint64_t>(o.max_pos, cb::longest_prompt(reqs) + o.max_tokens + 64U));
        namespace hp = strix::hy4::profile;
        hipDeviceProp_t prop{};
        int device = 0;
        if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&prop, device) != hipSuccess)
            throw std::runtime_error("could not query the selected HIP device");
        hp::Regime regime{hp::device_of(prop.gcnArchName), hp::Topology::one_node, opt.context > 0U ? opt.context - 1U : 0U};
        regime.slots = o.lanes;
        const auto resolved = hp::resolve(regime, profile_inputs);
        const auto load_profile = strix::hy4::forward_profile(resolved->resolution);
        const std::string profile = std::string(resolved->resolution.word());
        const bool exact = resolved->resolution.profile == strix::profile::Name::standard;
        const std::uint32_t default_prompt_rows = exact ? 0U
            : std::min<std::uint32_t>(4096U, opt.context >= 16U ? (opt.context & ~7U) : 0U);
        const std::uint32_t prompt_rows = profile_overrides.prompt_rows.value_or(load_profile.prompt_rows.value_or(default_prompt_rows));
        const bool head_q8 = profile_overrides.head_q8.value_or(load_profile.head_q8.value_or(!exact));
        opt.prompt_rows = prompt_rows;
        opt.head_q8 = head_q8;
        opt.decode_iu4 = load_profile.decode_iu4;
        opt.decode_q6 = load_profile.decode_q6;
        opt.moe_route_bf16 = load_profile.moe_route_bf16;
        opt.prefill_expert_a8 = resolved->prefill_expert_a8;
        opt.prefill_moe_w4a4 = resolved->prefill_moe_w4a4;
        opt.prompt_q8_f16 = load_profile.prompt_q8_f16;
        opt.pf_router_wmma = load_profile.pf_router_wmma;
        strix::profile::apply(resolved->resolution);
        const bool wide = o.lanes > hb::rows::kMaxVerifyRows || (force_wide && o.lanes > 1U);
        opt.verify_rows = wide ? hb::rows::serve_verify_rows(o.lanes) : hb::rows::kMaxVerifyRows;
        opt.wide_cohort = wide;
        opt.nextn = mtp == "on";
        if (dfly != "off") {
            const auto resolved = strix::hy4::resolve_block_drafter(dfly, opt.parts.front(), true);
            if (!resolved.enabled()) throw std::invalid_argument("--dfly did not resolve a DFly2 shard");
            opt.dfly = resolved.path;
        }
        hb::Forward forward(opt);
        const std::uint32_t prefill_rows = o.prefill_rows ? o.prefill_rows : opt.context;  // whole prompts (the served piece)
        hb::HipCohortBackend be(forward, o.lanes, prefill_rows, false, wide);
        const double load_s = std::chrono::duration<double>(cb::Clock::now() - t_load).count();
        std::printf("cohort load %.1f s profile %s mtp %s dfly %s prompt_rows %u head_q8 %d wide %d verify_rows %u "
                    "prefill_rows %u lanes %u max_pos %u weight_bytes %llu slot_bytes %llu workload %s requests %u max_tokens %u\n",
                    load_s, profile.c_str(), mtp.c_str(), forward.has_dfly() ? "on" : "off", prompt_rows, head_q8 ? 1 : 0,
                    wide ? 1 : 0, opt.verify_rows, prefill_rows, o.lanes, opt.context,
                    static_cast<unsigned long long>(forward.load_report().bytes),
                    static_cast<unsigned long long>(forward.slot_bytes()), o.prompts_file.empty() ? o.workload.c_str() : "file",
                    o.n_req, o.max_tokens);
        print_mem_receipt("post_load");
        const int rc = cb::run(be, o, reqs);
        print_mem_receipt("done");
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-hip-hy4-cohort: %s\n", e.what());
        return 1;
    }
}
