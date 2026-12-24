#pragma once
// Hy4-flash decode route settings shared by the native rank (apps/hy4_rank_main.cpp) and the serve family
// (src/hy4/serve/session_service.cpp): the model only declares its speculative capability; the shared default
// resolver (strix/session/speculation_default.hpp) decides. Host-only.
#include "strix/model_data/hy4_1_flash.hpp"
#include "strix/model_data/hy4_1_flash_int4.hpp"
#include "strix/model_data/hy4_flash.hpp"
#include "strix/model_description.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/spec/draft/drafter_source.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hy4 {

// Exact speculative decode, the same in every tier: the pack's next-token (MTP) block drafts through the shared MtpChain
// (copy / chain / hybrid arms, the Arbiter picks the rows), a verify pass of R rows (each row bitwise the tier's own step,
// the decode head copy included: hy4_hip_rows.inc linear_vrows) emits only the target's greedy ids, so the ids equal the
// tier's plain greedy decode. Hy4 only declares the capability; the shared default resolver decides
// (strix/session/speculation_default.hpp: --no-mtp / STRIX_MTP=0 opt out). Measured faster on the record route
// (strix-hy4-rows --mtp, 11-21, ids == plain): one node code 32.2 / prose 22.93 tok/s vs plain 17.9; TP pair code 47.24.
// The layer split holds no whole model (no block on either stage): unavailable there.
namespace draft_data = ::strix::model_data::hy4_flash::drafter::policy;
inline constexpr char dfly_live_decline[] = "hy4-dfly-requires-one-active-lane";

struct BlockDrafterPolicy {
    bool block = draft_data::block;
    std::string block_sidecar{draft_data::block_sidecar};
};

[[nodiscard]] inline BlockDrafterPolicy block_drafter_policy(std::string_view model_name) {
    if (model_name == ::strix::model_data::hy4_1_flash_int4::name || model_name == "hy4_1_flash_int4") {
        namespace v41_int4 = ::strix::model_data::hy4_1_flash_int4::drafter::policy;
        return {v41_int4::block, std::string(v41_int4::block_sidecar)};
    }
    if (model_name == ::strix::model_data::hy4_1_flash::name || model_name == "hy4_1_flash") {
        namespace v41 = ::strix::model_data::hy4_1_flash::drafter::policy;
        return {v41::block, std::string(v41::block_sidecar)};
    }
    return {draft_data::block, std::string(draft_data::block_sidecar)};
}

[[nodiscard]] inline BlockDrafterPolicy block_drafter_policy(
    const ::strix::model_description::ModelDescription& description,
    std::string_view fallback_model_name = {}) {
    std::string_view resolved_name = fallback_model_name;
    if (const auto* name = description.find("name")) {
        if (const auto* text = std::get_if<std::string>(&name->data)) resolved_name = *text;
    }
    BlockDrafterPolicy policy = block_drafter_policy(resolved_name);
    if (const auto* block = description.find("drafter.policy.block")) {
        if (const auto* flag = std::get_if<bool>(&block->data)) policy.block = *flag;
    }
    if (const auto* sidecar = description.find("drafter.policy.block_sidecar")) {
        if (const auto* text = std::get_if<std::string>(&sidecar->data)) policy.block_sidecar = *text;
    }
    return policy;
}

[[nodiscard]] inline ::strix::spec::ResolvedDrafter resolve_block_drafter(std::string_view option,
    const std::filesystem::path& pack, bool enabled, BlockDrafterPolicy policy = {}) {
    if (option == "off" || !enabled)
        return ::strix::spec::resolve_drafter_file({{}, option == "off", false}, pack, {});
    if ((option.empty() || option == "beside") && !policy.block)
        return ::strix::spec::resolve_drafter_file({{}, false, false}, pack, {});
    return ::strix::spec::resolve_drafter_file(
        {option == "beside" ? std::string_view{} : option, false, policy.block && !pack.empty()},
        pack, policy.block_sidecar);
}

struct SpeculationRun {
    bool block_in_pack = false;          // GGUF <arch>.nextn_predict_layers > 0 (the block ships in the pack)
    bool whole_model = true;             // one node or a tensor-parallel rank (each holds the whole pack)
    bool no_mtp = false;                 // --no-mtp
    const char* environment = nullptr;   // STRIX_MTP
    bool explicit_mtp = false;           // --mtp
    bool per_step_route = false;         // the caller asked for every step's logits / forced tokens / stage timing
};
// The decode-route facts the rank's argument list spells. Only the options named here own a route; the tier, the KV
// storage, the prompt, the generation budget and the context are route-neutral (a launcher adds them to every command).
// `--top 0` (any spelling of the number zero) is the plain production form (device greedy row); any other --top asks for
// every step's logits. Dry-run callers only know the command spelling; the rank supplies the final parsed file state.
// `environment` is the caller's STRIX_MTP value (read through the shared environment home, never here).
struct SpeculationRouteFiles {
    bool teacher_has_ids = true;
    bool dump_has_path = true;
};
[[nodiscard]] inline SpeculationRun speculation_run_from_arguments(const std::vector<std::string>& args,
                                                                   const char* environment,
                                                                   SpeculationRouteFiles files = {}) {
    SpeculationRun run;
    run.environment = environment;
    bool top_route = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        const bool more = i + 1 < args.size();
        if (::strix::session::speculation_opt_out_argument(arg)) run.no_mtp = true;
        else if (arg == "--mtp") run.explicit_mtp = true;
        else if (arg == "--timing" || arg == "--gate-ref") run.per_step_route = true;
        else if (arg == "--top" && more) {
            // Match the rank parser: numeric zero is zero, and the last --top wins.
            top_route = static_cast<std::uint32_t>(std::stoul(args[++i])) != 0U;
        } else if ((arg == "--teacher" || arg == "--dump-logits") && more) {
            run.per_step_route = run.per_step_route ||
                (arg == "--teacher" ? files.teacher_has_ids : files.dump_has_path);
            ++i;
        } else if (more && (::strix::session::speculation_neutral_value_option(arg) ||
                   arg == "--ids-file" || arg == "--gen" || arg == "--layers" || arg == "--context" ||
                   arg == "--prompt-vrows" || arg == "--verify-rows" || arg == "--state-in" ||
                   arg == "--state-out" || arg == "--until" || arg == "--budget" || arg == "--score" ||
                   arg == "--save-at" || arg == "--window-costs" || arg == "--cut" || arg == "--stage-map" ||
                   arg == "--repeat" || arg == "--port" || arg == "--pair-model" || arg == "--pair-receipt" ||
                   arg == "--pair-placement" || arg == "--verify-ms" || arg == "--tp-rank" ||
                   arg == "--tp-transport" || arg == "--tp-trip-us" || arg == "--tp-rates" || arg == "--pipe-guess" ||
                   arg == "--dfly" || arg == "--dfly-arm" || arg == "--dfly-block" || arg == "--dfly-format")) {
            // A value (e.g. an ids file named --no-mtp) is not a route switch.
            ++i;
        }
    }
    run.per_step_route = run.per_step_route || top_route;
    return run;
}
[[nodiscard]] inline ::strix::session::SpeculationCapability speculation_capability(bool available) {
    return {"hy4", available, true, true, false};
}
[[nodiscard]] inline ::strix::session::SpeculationDecision speculation(const SpeculationRun& run) {
    ::strix::session::SpeculationRequest request;
    request.cli_opt_out = run.no_mtp;
    request.environment = run.environment;
    request.explicit_speculation = run.explicit_mtp;
    request.explicit_route = run.per_step_route;
    return ::strix::session::resolve_speculation_default(
        speculation_capability(run.whole_model && (draft_data::lookup || (draft_data::mtp && run.block_in_pack))), request);
}

}  // namespace strix::hy4
