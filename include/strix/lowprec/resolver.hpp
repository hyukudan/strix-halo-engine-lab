#pragma once

#include "strix/lowprec/capability.hpp"
#include "strix/lowprec/contract.hpp"
#include "strix/profile/all_on_tier.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

namespace strix::lowprec {

using Tier = profile::all_on::Tier;

enum class Body : std::uint8_t { unavailable, native, reference, dequant_bf16 };

template <class Contract>
struct Candidate {
    Contract contract{};
    std::string_view identity{};
    MatrixClass matrix = MatrixClass::none;
    Tier minimum_tier = Tier::fast;
    bool native_body = false; // The matrix body or, for MatrixClass::none, the reference body is bound.
    bool bf16_fallback = false; // Conversion and a BF16-input, FP32-accumulate body are bound.
    bool quality_passed = false; // Passed admission for minimum_tier in the supplied regime.
    std::uint64_t time_ns = 0;
    std::string_view fallback_identity{};
    bool fallback_quality_passed = false;
};

template <class Contract>
struct Resolution {
    Candidate<Contract> candidate{};
    Body body = Body::unavailable;

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return body != Body::unavailable; }

    [[nodiscard]] constexpr std::string_view identity() const noexcept {
        if (body == Body::unavailable) return {};
        return body == Body::dequant_bf16 ? candidate.fallback_identity : candidate.identity;
    }
};

namespace detail {

template <class Contract>
[[nodiscard]] constexpr Body bound_body(DeviceCaps caps, const Candidate<Contract>& candidate) noexcept {
    if (!candidate.native_body) return Body::unavailable;
    if (candidate.matrix == MatrixClass::none) return Body::reference;
    return caps.supports(candidate.matrix) ? Body::native : Body::unavailable;
}

template <class Contract>
[[nodiscard]] constexpr bool valid_reference(const Candidate<Contract>& reference) noexcept {
    return !reference.identity.empty() && reference.minimum_tier == Tier::exact &&
           valid(reference.contract) && exact_storage(reference.contract);
}

template <class Contract>
[[nodiscard]] constexpr Resolution<Contract> reference_body(
    DeviceCaps caps, const Candidate<Contract>& reference) noexcept {
    const auto body = bound_body(caps, reference);
    if (body == Body::unavailable || !valid_reference(reference)) return {};
    return {reference, body};
}

template <class Contract>
[[nodiscard]] constexpr bool admits(Tier tier, const Candidate<Contract>& candidate) noexcept {
    return (tier == Tier::fast || tier == Tier::turbo) && !candidate.identity.empty() &&
           (candidate.minimum_tier == Tier::fast ||
            (tier == Tier::turbo && candidate.minimum_tier == Tier::turbo)) &&
           valid(candidate.contract);
}

} // namespace detail

// The caller supplies measurements for one device, operation and regime.
// Time zero means unmeasured. The reference wins ties; among equal faster
// measurements the first candidate wins. Both faster tiers start at the
// same reference, and TURBO inherits all candidates admitted by FAST.
template <class Contract>
[[nodiscard]] constexpr Resolution<Contract> resolve(
    DeviceCaps caps, Tier tier, const Candidate<Contract>& exact_reference,
    std::span<const std::type_identity_t<Candidate<Contract>>> candidates) noexcept {
    auto best = detail::reference_body(caps, exact_reference);
    if (tier != Tier::exact && tier != Tier::fast && tier != Tier::turbo) return {};
    if (!best || tier == Tier::exact || exact_reference.time_ns == 0) return best;
    for (const auto& candidate : candidates) {
        if (!detail::admits(tier, candidate) || !candidate.quality_passed ||
            candidate.identity == exact_reference.identity || candidate.time_ns == 0 ||
            candidate.time_ns >= best.candidate.time_ns ||
            detail::bound_body(caps, candidate) != Body::native) continue;
        best = {candidate, Body::native};
    }
    return best;
}

// Fixed storage cannot be replaced with different source bytes. An admitted
// BF16 fallback has its own numerical identity and gate for the same input
// contract. bf16_fallback attests that both conversion and the BF16 body are
// bound in this regime. Timing evidence applies to automatic selection.
template <class Contract>
[[nodiscard]] constexpr Resolution<Contract> resolve_required(
    DeviceCaps caps, Tier tier, const Candidate<Contract>& exact_reference,
    const Candidate<Contract>& candidate) noexcept {
    if ((tier != Tier::exact && tier != Tier::fast && tier != Tier::turbo) ||
        !detail::valid_reference(exact_reference)) return {};
    if (candidate.identity == exact_reference.identity && candidate.contract == exact_reference.contract)
        return detail::reference_body(caps, exact_reference);
    if (!detail::admits(tier, candidate) || candidate.identity == exact_reference.identity) return {};
    const auto body = detail::bound_body(caps, candidate);
    if (body != Body::unavailable && candidate.quality_passed) return {candidate, body};
    if (candidate.contract.accumulate == Accumulate::i32 ||
        !candidate.bf16_fallback || !candidate.fallback_quality_passed || candidate.fallback_identity.empty() ||
        candidate.fallback_identity == candidate.identity || candidate.fallback_identity == exact_reference.identity) return {};
    return {candidate, Body::dequant_bf16};
}

} // namespace strix::lowprec
