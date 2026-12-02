#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/weight/levers.hpp"

namespace strix::profile {

struct TensorWeights {
    lowprec::TensorWeight head{}, qkvr{}, wo{}, drafter{};
    bool activation8{};
    bool cuda_head_activation8{};
    bool wide_bf16_head{};

    [[nodiscard]] bool head_activation8() const noexcept {
        return activation8 || (cuda_head_activation8 && head == lowprec::TensorWeight::int8_row);
    }

    [[nodiscard]] bool attention() const noexcept {
        return qkvr != lowprec::TensorWeight::bf16 || wo != lowprec::TensorWeight::bf16;
    }

    [[nodiscard]] bool target() const noexcept { return head != lowprec::TensorWeight::bf16 || attention(); }
};

// The role loader only stages the incumbent or compact pack. A selected
// tensor image owns its role and is staged independently from the checkpoint.
struct ResidentWeightRoles {
    weight::RoleStorage compact;
    bool head_replaced{}, attention_replaced{}, gate_replaced{};

    [[nodiscard]] constexpr bool has_compact() const noexcept {
        constexpr auto bf16 = weight::kBf16WeightStorage;
        return !weight::same_id(compact.head, bf16) || !weight::same_id(compact.attention, bf16) ||
               !weight::same_id(compact.gate, bf16);
    }
};

[[nodiscard]] inline ResidentWeightRoles resolve_resident_weight_roles(TensorWeights tensor, weight::RoleStorage compact,
                                                                        bool inherited_pack) {
    ResidentWeightRoles out{compact};
    const auto select = [inherited_pack](bool tensor_selected, weight::FormatId& source, std::string_view role) {
        if (!tensor_selected || weight::same_id(source, weight::kBf16WeightStorage)) return false;
        if (!inherited_pack)
            throw std::invalid_argument("conflicting explicit tensor and " + std::string(source.name) +
                                        " formats for " + std::string(role));
        source = weight::kBf16WeightStorage;
        return true;
    };
    out.head_replaced = select(tensor.head != lowprec::TensorWeight::bf16, out.compact.head, "head");
    out.attention_replaced = select(tensor.attention(), out.compact.attention, "attention projections");
    out.gate_replaced = select(tensor.qkvr != lowprec::TensorWeight::bf16, out.compact.gate, "attention output gate");
    return out;
}

struct TensorWeightLevers {
    std::string_view head, attention, drafter, activation8;
    std::string_view wide_bf16_head{};
};

[[nodiscard]] constexpr Lever tensor_weight_lever(std::string_view name, std::string_view env,
    std::string_view identity, std::span<const LadderRow> bands) {
    const auto qualified = [&](Name tier) {
        return std::ranges::any_of(bands, [&](const auto& band) {
            return band.lever == name && band.tier == tier && band.value == "1" &&
                   band.identity == identity && !band.incumbent && !band.promotion.empty() &&
                   band.speedup > 1.0 + band.noise;
        });
    };
    return {.name = name, .env = env, .option = "", .value = {"", "1", "", "1"}, .builtin = "0",
            .kind = Kind::bit_changing,
            .ready = {false, qualified(Name::fast), false, qualified(Name::turbo)},
            .runnable = {false, true, false, true}, .target = "1", .off = "0",
            .source = "Requires gate v2 and a same-device workload timing per backend",
            .omit_builtin_fingerprint = true,
            .identity = {{{"0", "v1"}, {"1", identity}}},
            .omit_builtin_ladder = true};
}

[[nodiscard]] inline TensorWeights resolve_tensor_weights(const Resolution& tier, TensorWeightLevers levers,
    TensorWeights formats, bool hip) {
    using enum lowprec::TensorWeight;
    const bool lossy = tier.profile == Name::fast || tier.profile == Name::turbo;
    const auto selected = [&](std::string_view name) {
        const auto* entry = tier.find(name);
        if (!entry || entry->value == "0" || entry->value == "off") return false;
        if (entry->value != "1" || !lossy)
            throw std::invalid_argument(std::string(name) + " requires value 1 under FAST or TURBO");
        return true;
    };
    TensorWeights out;
    if (selected(levers.head)) out.head = formats.head;
    if (selected(levers.attention)) {
        out.qkvr = formats.qkvr;
        out.wo = formats.wo;
    }
    if (selected(levers.drafter)) out.drafter = formats.drafter;
    out.activation8 = selected(levers.activation8);
    // CUDA INT8-head activation is part of the head's own versioned identity.
    out.cuda_head_activation8 = !hip && out.head == int8_row;
    out.wide_bf16_head = selected(levers.wide_bf16_head) && !hip;
    if (out.activation8 && !out.target())
        throw std::invalid_argument(std::string(levers.activation8) + " requires a tensor head or attention image");
    // The existing explicit W8A8 combination on a backend with only native INT8 activation uses INT8 images.
    if (out.activation8 && hip) {
        if (out.head != bf16) out.head = int8_row;
        if (out.qkvr != bf16) out.qkvr = int8_row;
        if (out.wo != bf16) out.wo = int8_row;
    }
    return out;
}

} // namespace strix::profile
