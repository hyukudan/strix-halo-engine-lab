#pragma once

#include "strix/spec/arm_selector.hpp"
#include "strix/spec/block_setup.hpp"
#include "strix/spec/chain_arm.hpp"

#include <deque>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace strix::spec {

using ResolveChain = std::function<ChainDrafter*(std::string_view)>;

inline std::vector<ChainArm> bind_declared_arms(std::span<const std::string_view> names, const ResolveChain& resolve,
                                                bool first_only = false) {
    std::vector<ChainArm> arms;
    for (const auto name : names) {
        auto* const chain = name == "lookup" ? nullptr : resolve(name);
        if (!chain && name != "lookup") continue;
        arms.push_back({chain, std::string(name)});
        if (first_only) break;
    }
    return arms;
}

// Bind the arms declared by a model. A missing model drafter is skipped; lookup
// needs only the target's verify window. The primary arm may still use the copy
// and hybrid options in BlockSetup. When ranks share a target, keep the first
// available arm so their verify windows never depend on separate host clocks.
class DeclaredArms {
public:
    DeclaredArms(std::span<const std::string_view> names, const BlockSetup& setup,
                 const ResolveChain& resolve, bool synchronized = false, ArmSelectorConfig policy = {})
        : selector_(std::move(policy)) {
        for (auto& binding : bind_declared_arms(names, resolve, synchronized)) {
            auto arm_setup = setup;
            arm_setup.chain = [chain = binding.chain](BlockConfig&) { return chain; };
            auto& arm = make_block_drafter(drafters_.emplace_back(), arm_setup);
            selector_.add(arm, std::move(binding.name));
        }
    }

    DeclaredArms(const DeclaredArms&) = delete;
    DeclaredArms& operator=(const DeclaredArms&) = delete;

    [[nodiscard]] ArmSelector& selector() { return selector_; }

private:
    std::deque<std::optional<BlockDrafter>> drafters_;
    ArmSelector selector_;
};

}  // namespace strix::spec
