#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::spec {

struct MtpDecodePolicy {
    std::optional<float> confidence_cut;
    std::optional<float> depth1_confidence_cut;
    std::uint32_t proposal_vocabulary_rows = 0;
    bool proposal_q4_0 = false;
    bool group_by_depth = false;
    bool require_width_identity = false;
};

// The declaration belongs to a particular model. A zero lane count means
// the request's serving regime is unknown at startup.
[[nodiscard]] MtpDecodePolicy mtp_decode_policy(std::string_view declaration, std::string_view device,
    std::uint32_t lanes, bool greedy, bool requested);

// The built-in declaration for the loaded model, or empty for an unbound model.
[[nodiscard]] std::string_view mtp_decode_declaration(std::string_view model) noexcept;

// Compatibility for callers that explicitly bind the Flash Next declaration.
[[nodiscard]] MtpDecodePolicy flash_mtp_decode_policy(std::string_view device, std::uint32_t lanes,
    bool greedy, bool requested);

// Copies at most cap distinct, in-range proposal IDs in ranking order.
// The returned IDs are a map into the target vocabulary, not a replacement for it.
[[nodiscard]] std::vector<std::uint32_t> mtp_proposal_vocabulary(std::span<const std::uint32_t> ranked,
    std::uint32_t vocabulary, std::uint32_t cap);

inline constexpr std::string_view mtp_verify_proof_schema = "strix-mtp-verify-width-v1";
using MtpVerifyWidthProof = std::array<std::string, 2>;  // widths 4 and 8, independently

[[nodiscard]] MtpVerifyWidthProof read_mtp_verify_width_proof(const char* path);

// Greedy window rows (STRIX_MTP_GREEDY_ROWS): each verify window's argmax runs on the window stream after its
// multi-row head, which exists only on the virtual Q8 LM head with row prefetch. Unset = automatic: windows with that
// head take greedy rows, the others keep the per-row selectors (the same argmax over the same target logits, so the same
// tokens; a K-quant head such as the UD packs' Q6_K has no multi-row head). "0" = per-row selectors everywhere; any
// other value requires greedy rows and refuses a window without the multi-row head.
enum class MtpGreedyRows : std::uint8_t { automatic, off, required };
[[nodiscard]] constexpr MtpGreedyRows mtp_greedy_rows_mode(std::string_view value, bool set) noexcept {
    return !set ? MtpGreedyRows::automatic : value == "0" ? MtpGreedyRows::off : MtpGreedyRows::required;
}
[[nodiscard]] inline MtpGreedyRows mtp_greedy_rows_mode(const char* value) noexcept {
    return mtp_greedy_rows_mode(value ? std::string_view(value) : std::string_view(), value != nullptr);
}
// Whether a window attaches greedy rows, and whether its configuration must be refused.
[[nodiscard]] constexpr bool mtp_greedy_rows_attach(MtpGreedyRows mode, bool multi_row_head) noexcept {
    return mode != MtpGreedyRows::off && multi_row_head;
}
[[nodiscard]] constexpr bool mtp_greedy_rows_refused(MtpGreedyRows mode, bool multi_row_head) noexcept {
    return mode == MtpGreedyRows::required && !multi_row_head;
}
// The served cohort verify (HipKnownPrefixWindow::execute_mtp_cohort_chunks) reads a member's argmax from the greedy rows
// its window attached; a member without them (a K-quant head such as UD's Q6_K, or STRIX_MTP_GREEDY_ROWS=0) selects per
// row from its own logits as its single window does (known_window_cohort_member_admitted). The cohort is therefore
// admitted wherever the window itself is: only a configuration the verifier refuses (greedy rows required on a head
// without the multi-row form) is declined, by the HTTP slot admission before listen.
[[nodiscard]] constexpr bool mtp_cohort_verify_admitted(MtpGreedyRows mode, bool multi_row_head) noexcept {
    return !mtp_greedy_rows_refused(mode, multi_row_head);
}
inline constexpr std::string_view mtp_cohort_verify_decline =
    "cohort-verify-greedy-rows: STRIX_MTP_GREEDY_ROWS requires greedy rows and the target head has no multi-row "
    "greedy form (K-quant head)";
[[nodiscard]] bool mtp_verify_width_admitted(std::uint32_t rows, std::string_view identity,
    const MtpVerifyWidthProof& proof) noexcept;

}  // namespace strix::spec
