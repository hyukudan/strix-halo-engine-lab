#pragma once

#include <cstdint>
#include <optional>

namespace strix::pair {

enum class FailureReason : std::uint32_t { worker = 1, protocol, deadline, link };

struct Failure {
    static constexpr std::uint32_t unknown_rank = 2;
    std::uint32_t rank;
    FailureReason reason;
    friend bool operator==(Failure, Failure) = default;
};

constexpr const char* failure_name(FailureReason reason) noexcept {
    switch (reason) {
    case FailureReason::worker: return "worker";
    case FailureReason::protocol: return "protocol";
    case FailureReason::deadline: return "deadline";
    case FailureReason::link: return "link";
    }
    return "unknown";
}

constexpr std::uint32_t encode_failure(Failure failure) noexcept {
    return (static_cast<std::uint32_t>(failure.reason) << 8U) | failure.rank;
}

constexpr std::optional<Failure> decode_failure(std::uint32_t code) noexcept {
    const auto rank = code & 0xffU;
    const auto reason = static_cast<FailureReason>(code >> 8U);
    if (rank > Failure::unknown_rank || reason < FailureReason::worker || reason > FailureReason::link ||
        (rank == Failure::unknown_rank) != (reason == FailureReason::link)) return {};
    return Failure{rank, reason};
}

} // namespace strix::pair
