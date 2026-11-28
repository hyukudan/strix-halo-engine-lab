#pragma once

// The drafters of an Inkling 2 Mini run: ONE resolver for the command line (apps/inkling2_mini_gpu_main.hpp) and the
// server (inkling2_mini_serve_device.hpp), so a served request binds the drafters the command line binds for the same
// tier and checkpoint. Two drafters: the block-diffusion drafter directory (DFlash 2, models/inkling2-mini.toml
// [speculation].block_drafter) and the MTP sidecar (DSpark, [speculation].drafter), each beside the checkpoint unless
// named. Where the backend binds the block drafter by default (the tier's [speculation.block_by_default] row: HIP) both
// bind and run under the shared per-regime selector; elsewhere the block drafter binds only when named. An explicit
// --dspark FILE / off excludes the block drafter beside the checkpoint; --dflash off keeps the sidecar alone; --dflash
// DIR without the default row runs the block drafter alone. A drafter beside the checkpoint that the target refuses
// (the validators) is declined with its reason. Host code: the validators carry the target's checks.

#include "strix/model_data/inkling2_mini.hpp"
#include "strix/spec/chain_arm.hpp"
#include "strix/spec/drafter_source.hpp"
#include "inkling2_mini_weight_options.hpp"

#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::inkling2 {

[[nodiscard]] inline std::vector<spec::ChainArm> mini_draft_arms(spec::ChainDrafter* sidecar,
    spec::ChainDrafter* block, bool block_wins_ties, bool hip) {
    const auto order = mini_arm_order(hip);
    std::vector<spec::ChainArm> arms;
    if (block && order.block_first) arms.push_back({block, "dflash2", 0.0, block_wins_ties});
    if (sidecar) arms.push_back({sidecar, "dspark", 0.0, false,
        block && order.block_first ? order.sidecar_probe_max_tokens : std::numeric_limits<double>::infinity()});
    if (block && !order.block_first) arms.push_back({block, "dflash2", 0.0, block_wins_ties});
    if (!arms.empty() && model_data::inkling2_mini::speculation::lookup) arms.push_back({nullptr, "lookup"});
    return arms;
}

struct MiniDrafterRequest {
    std::string_view dflash{};      // --dflash DIR (empty: not named)
    bool dflash_off = false;        // --dflash off
    std::string_view dspark{};      // --dspark FILE (empty: not named)
    bool dspark_off = false;        // --dspark off
    bool speculating = false;       // the run may draft (greedy auto)
    bool block_by_default = false;  // the tier's block_by_default row, where the backend binds it by default (HIP)
};

struct MiniDrafters {
    spec::ResolvedDrafter block;   // the block-diffusion drafter directory
    spec::ResolvedDrafter dspark;  // the MTP sidecar file
};

// Empty when the drafter at `path` binds against this target, else the reason it is declined.
using MiniDrafterProblem = std::function<std::string(const std::filesystem::path&)>;

[[nodiscard]] inline MiniDrafters mini_resolve_drafters(const MiniDrafterRequest& request,
                                                        const std::filesystem::path& checkpoint,
                                                        const MiniDrafterProblem& block_problem,
                                                        const MiniDrafterProblem& dspark_problem) {
    namespace data = model_data::inkling2_mini::speculation;
    const auto validated = [](spec::ResolvedDrafter found, const MiniDrafterProblem& problem) {
        if (found.source == spec::DrafterSource::beside_model && problem)
            if (auto reason = problem(found.path); !reason.empty())
                return spec::decline_drafter(found, std::move(reason));
        return found;
    };
    const bool block_named = !request.dflash.empty(), dspark_named = !request.dspark.empty();
    MiniDrafters drafters;
    drafters.block = validated(
        spec::resolve_drafter_dir(
            {.file = request.dflash,
             .off = request.dflash_off ||
                    (!block_named && (!request.block_by_default || request.dspark_off || dspark_named)),
             .speculating = request.speculating},
            checkpoint, data::block_drafter),
        block_problem);
    drafters.dspark = validated(
        spec::resolve_drafter_file(
            {.file = request.dspark,
             .off = request.dspark_off || (!request.block_by_default && block_named && !dspark_named),
             .speculating = request.speculating},
            checkpoint, data::drafter),
        dspark_problem);
    return drafters;
}

}  // namespace strix::inkling2
