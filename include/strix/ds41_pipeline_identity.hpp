#pragma once

// Numerical identity of the stages of a deepseek41 pipeline (strix/ds41-pipeline-v1) and of their composition.
//
// A stage's identity names the arithmetic of the layers it executes and comes from the forward it constructed, never
// from a literal: a forward with the two-rank expert partition runs ds41-expert-tp2-i1152-v1, any other forward
// ds41-exact-v1. The two differ in bits, so a pipeline states both halves:
//  - HELLO.numeric_identity is the identity the FRONT requires of the TAIL, then optional '+' qualifiers; the
//    qualifier `+front=<identity>` states the FRONT's own arithmetic when it differs from the TAIL's.
//  - The TAIL answers with the identity of its forward and refuses (status kStatusNumericIdentity) a HELLO whose
//    required identity is not exactly that, or whose FRONT arithmetic is not one of the stage identities.
//  - The FRONT checks the answer against what it required and reports the composition.
// Host only: no device types.

#include <string>
#include <string_view>

namespace strix::ds41::pipe {

inline constexpr std::string_view kExactIdentity = "ds41-exact-v1";
inline constexpr std::string_view kExpertTpIdentity = "ds41-expert-tp2-i1152-v1";  // ds41::expert_tp::identity
inline constexpr std::string_view kFrontQualifier = "+front=";
inline constexpr unsigned kStatusNumericIdentity = 6;  // HELLO_ACK.status of a refused numerical identity

// The identity of the layers a constructed forward executes (`expert_tp`: the forward's own answer).
[[nodiscard]] constexpr std::string_view stage_numeric_identity(bool expert_tp) noexcept {
    return expert_tp ? kExpertTpIdentity : kExactIdentity;
}
[[nodiscard]] constexpr bool known_stage_identity(std::string_view identity) noexcept {
    return identity == kExactIdentity || identity == kExpertTpIdentity;
}

// A HELLO's declaration: the identity required of the TAIL and the FRONT's own (the same unless qualified).
struct StageDeclaration {
    std::string tail, front;
};
[[nodiscard]] inline StageDeclaration parse_stage_declaration(std::string_view declared) {
    StageDeclaration out;
    const auto plus = declared.find('+');
    out.tail = std::string(declared.substr(0, plus));
    out.front = out.tail;
    for (auto at = plus; at != std::string_view::npos;) {
        const auto next = declared.find('+', at + 1U);
        const auto qualifier = declared.substr(at, next == std::string_view::npos ? next : next - at);
        if (qualifier.starts_with(kFrontQualifier)) out.front = std::string(qualifier.substr(kFrontQualifier.size()));
        at = next;
    }
    return out;
}

// The FRONT's HELLO text: what it requires of the TAIL, and its own arithmetic when that differs.
[[nodiscard]] inline std::string front_hello_identity(std::string_view front, std::string_view required_tail) {
    std::string out(required_tail);
    if (front != required_tail) out.append(kFrontQualifier).append(front);
    return out;
}

// The TAIL's admission of a HELLO: empty when the declared composition is the one this TAIL executes, else the reason.
[[nodiscard]] inline std::string refuse_stage_declaration(std::string_view declared, std::string_view tail) {
    const auto d = parse_stage_declaration(declared);
    if (d.tail != tail)
        return "numeric identity: the FRONT requires " + (d.tail.empty() ? std::string("(none)") : d.tail) + ", this TAIL runs " +
               std::string(tail);
    if (!known_stage_identity(d.front)) return "numeric identity: unknown FRONT arithmetic " + d.front;
    return {};
}

// The FRONT's check of the TAIL's answer: empty when the TAIL runs what the FRONT required.
[[nodiscard]] inline std::string refuse_tail_identity(std::string_view required_tail, std::string_view acked) {
    if (required_tail == acked) return {};
    return "numeric identity: this FRONT requires a " + std::string(required_tail) + " TAIL, the TAIL runs " +
           (acked.empty() ? std::string("(none)") : std::string(acked)) +
           " (name the TAIL's identity with --tail-numeric, or start the TAIL with the matching STRIX_DS41_EXPERT_TP)";
}

// The identity of the whole pipeline: the stages' own when they agree, else both halves by name (a mixed pipeline is
// bitwise neither whole-engine identity).
[[nodiscard]] inline std::string composed_numeric_identity(std::string_view front, std::string_view tail) {
    if (front == tail) return std::string(tail);
    return "ds41-pipeline(front=" + std::string(front) + ";tail=" + std::string(tail) + ")";
}

// --describe-capabilities-json: the numerical profile of the group mode the forward would run.
[[nodiscard]] inline std::string describe_numerical_profile(bool expert_tp) {
    if (expert_tp)
        return std::string(kExpertTpIdentity) +
               " (A8 x Q8_0 sites, routed experts split by intermediate half over the two ranks, (shared + rank 0) + rank 1)";
    return std::string(kExactIdentity) + " (A8 x Q8_0 sites, K-split wo_b, canonical (shared + low) + high)";
}

}  // namespace strix::ds41::pipe
