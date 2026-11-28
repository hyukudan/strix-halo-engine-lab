#pragma once

#include "strix/engine_profile.hpp"
#include "strix/model_data/ernie_5_5_flash_preview.hpp"

namespace strix::ernie {

// Inspection metadata. The reference execution and native qualification are pending.
inline constexpr profile::Name kDefaultProfile = profile::Name::standard;
inline constexpr std::array<profile::Lever, 0> kProfileRows{};
inline constexpr profile::Engine kProfileEngine{"ernie", "", kProfileRows};

[[nodiscard]] constexpr bool permits_expert_sidecar(profile::Name tier) {
    namespace packs = model_data::ernie_5_5_flash_preview::weights::expert_pack;
    switch (tier) {
    case profile::Name::standard: return packs::exact == "sp2_explicit";
    case profile::Name::fast: return packs::fast == "sp2_explicit";
    case profile::Name::turbo: return packs::turbo == "sp2_explicit";
    default: return false;
    }
}

} // namespace strix::ernie
