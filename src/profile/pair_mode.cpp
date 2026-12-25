#include "strix/profile/pair_mode.hpp"

#include "strix/profile/model_preset.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace strix::profile {
namespace {
constexpr std::string_view kEnginePairMode[] = {"qwen", "deepseek41"};
}

bool engine_reads_pair_mode(std::string_view family) noexcept {
    return std::ranges::find(kEnginePairMode, family) != std::end(kEnginePairMode);
}

std::optional<serve::Json> resolve_launcher_pair_mode(pair::StartupMode requested, const PairModeFamily& model,
    const model_description::ModelDescription& description, std::optional<Name> tier, multi_device::Query& placement,
    std::string_view resolved_by) {
    namespace md = multi_device;
    using serve::Json;
    const auto policy = md::parse_policy(description);
    const auto refuse = [&](const std::string& why) {
        throw std::invalid_argument("--pair-mode " + std::string(pair::mode_name(requested)) + ": family '" +
                                    std::string(model.family) + "' (" + std::string(model.model) + ") " + why);
    };
    const auto mode = requested == pair::StartupMode::automatic ? pair::StartupMode::replica : requested;
    if (mode == pair::StartupMode::replica) {
        if (!policy.forms.contains(md::Form::replica))
            refuse(policy.version == 0
                ? "declares no replica form: its description has no [multi_device] placement, so no two-worker run "
                  "is declared for it"
                : "declares no replica form in [multi_device]; its declared forms start through --placement or the "
                  "family launcher");
        std::string rule;
        try {
            const auto decision = resolve_replica_router(description, tier, 2, true).placement;
            rule = decision.rule + ": " + decision.reason;
        } catch (const std::invalid_argument& e) { refuse(std::string("cannot run as two replicas: ") + e.what()); }
        auto receipt = Json::object();
        receipt.set("schema", Json("strix-pair-mode/v1"));
        receipt.set("requested", Json(std::string(pair::mode_name(requested))));
        receipt.set("preferred", Json("replica"));
        receipt.set("effective", Json("replica"));
        receipt.set("reason", Json("declared replica form: a whole-model worker behind strix-router (" +
                                   rule + ")"));
        receipt.set("resolved_by", Json(std::string(resolved_by)));
        receipt.set("family", Json(std::string(model.family)));
        return receipt;
    }
    if (mode == pair::StartupMode::disaggregate) {
        if (!policy.forms.contains(md::Form::prefill_decode))
            refuse("declares no prefill_decode form in [multi_device]");
        placement.placement = md::Form::prefill_decode;
    } else {
        constexpr md::Form split_forms[] = {md::Form::hybrid_ep_tp, md::Form::tensor, md::Form::ring, md::Form::layers,
                                            md::Form::rotated, md::Form::grouped, md::Form::rows};
        const auto is_split = [&](md::Form form) { return std::ranges::find(split_forms, form) != std::end(split_forms); };
        // The planner's own choice for two devices when it is a split form, else the first declared one. The
        // question is asked with the launch's own inputs (asset, ready requests, prompt rows, execution), so the
        // form chosen here is the one the final query selects for the same pair.
        md::Query two = placement;
        two.placement.reset();
        two.devices = 2;
        if (tier) two.tier = *tier;
        std::optional<md::Form> form;
        if (const auto chosen = md::resolve(description, policy, two).form; is_split(chosen)) form = chosen;
        for (const auto candidate : split_forms)
            if (!form && policy.forms.contains(candidate)) form = candidate;
        if (!form) refuse("declares no split form in [multi_device]");
        placement.placement = *form;
    }
    placement.devices = std::max<std::uint32_t>(placement.devices, 2U);
    return std::nullopt;
}

} // namespace strix::profile
