#pragma once

// STRIX_DS41_DECODE_XPORT=communicator|channel (also 0|1): which implementation carries the pair decode exchanges of
// BatchForward::run_step. `channel` leases the communicator's transport to the shared device-waited xport::Channel for
// the step: producers publish their TX slot on the GPU, consumers wait on the RX flag with a stream wait packet, and the
// host keeps enqueuing instead of spinning in finish() for each of the 80 o_b / MoE half-sum exchanges. Same kernels'
// arithmetic, same canonical order (rank 0's half first): intended bitwise contract. Default channel;
// STRIX_DS41_DECODE_XPORT=communicator (or STRIX_DS41_BASELINE=1) is the rollback.
//
// One rule for every entry point: the pair defaults resolver (CLI and serve, --print-effective-config) and the engine
// both call decode_xport_choice(); there is no second reading of the variable.

#include "strix/lever.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::ds41 {

inline constexpr lever::Decl decode_xport_lever{
    .name = "ds41-decode-xport", .env = "STRIX_DS41_DECODE_XPORT", .exactness = lever::Exactness::bitwise,
    .default_on = true, .regime = {}, .conflicts = {},
    .source = "Qualification requires both-rank Channel route evidence and complete token, logit and state equality against communicator; host selection tests alone do not qualify execution"};

// The value as written ("communicator" / "channel" / "0" / "1" / unset) -> the lever choice. Throws on anything else.
[[nodiscard]] inline lever::Choice decode_xport_choice(const char* value) {
    const std::string_view text = value != nullptr ? std::string_view(value) : std::string_view{};
    const char* normal = value;
    if (text == "communicator") normal = "0";
    else if (text == "channel") normal = "1";
    else if (!text.empty() && text != "0" && text != "1")
        throw std::invalid_argument(std::string(decode_xport_lever.env) + "=" + value + ": expected communicator or channel");
    return lever::select(decode_xport_lever, lever::Inputs{}, normal);
}

[[nodiscard]] inline const char* decode_xport_name(bool channel) noexcept { return channel ? "channel" : "communicator"; }

// Floor of the DS41 decode Channel payload slot (1 MiB): keeps W <= 51 (H = 5120) at the original size while
// sizing wider steps (e.g. W = 64 -> 1.25 MiB) so o_b / half_sum stay on the direct Channel path instead of
// falling off at R >= 52.
inline constexpr std::size_t kMinDecodeChannelCapacity = std::size_t{1} << 20U;

[[nodiscard]] inline std::size_t decode_channel_capacity_bytes(std::size_t max_rows, std::size_t hidden) {
    constexpr std::uint64_t kMax = static_cast<std::uint64_t>(~std::size_t{0});
    const std::uint64_t r = static_cast<std::uint64_t>(max_rows);
    const std::uint64_t h = static_cast<std::uint64_t>(hidden);
    if (h != 0 && r > kMax / h) throw std::overflow_error("deepseek41 decode channel capacity overflow");
    const std::uint64_t elems = r * h;
    if (elems > kMax / sizeof(float)) throw std::overflow_error("deepseek41 decode channel capacity overflow");
    const std::size_t full = static_cast<std::size_t>(elems * sizeof(float));
    return full > kMinDecodeChannelCapacity ? full : kMinDecodeChannelCapacity;
}

// Logit collection does not change the transport. Qualification must fail if a
// selected Channel cannot execute the step, instead of checking the fallback.
inline void check_decode_xport_step(bool selected, bool actual, bool checking_logits) {
    if (selected && !actual && checking_logits)
        throw std::runtime_error("deepseek41 logit qualification requires the selected Channel decode route");
}

} // namespace strix::ds41
