#pragma once
// strix/stage-v1: backend-neutral stage-pipeline wire contract (strictly SDK-free, host-only).
//
// Generalizes the DS41 pipeline wire handshake (HELLO negotiating cut, geometry, backend, numeric identity)
// and residual STEP framing so homogeneous pipelines (e.g. 3x Strix HIP) and heterogeneous pipelines
// (e.g. RTX CUDA + Strix HIP) share one fail-closed link contract.
//
// Invariants enforced fail-closed:
//   - Contiguous layer cuts: upstream.layer_end == downstream.layer_begin (no gaps, no overlaps).
//   - Matching stage_count (>= 2), hidden_dim (> 0), residual dtype/layout (never unspecified), and world_size.
//   - Strict numeric_identity: non-zero and identical across the link when strict validation is enabled.
//   - Heterogeneous backend links (e.g. CUDA -> HIP) are strictly pure pipeline-parallel (tp_size == 1,
//     ep_size == 1, world_size == stage_count); mixed TP/EP across heterogeneous backends is rejected.
//   - StageStepHeader uses a fixed 48-byte little-endian framing with FNV-1a header integrity check and
//     explicit bounds / overflow validation before any payload buffer is sized.

#include "strix/pair/state_owners.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::pair::stage_wire {

inline constexpr std::string_view kProtocol = "strix/stage-v1";
inline constexpr std::uint32_t kMagic = 0x31475453U;  // "STG1" little-endian
inline constexpr std::uint16_t kVersion = 1U;
inline constexpr std::size_t kStepHeaderBytes = 48U;
inline constexpr std::uint64_t kMaxResidualBytes = std::uint64_t{1} << 30U;  // 1 GiB default cap

class WireError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class Backend : std::uint8_t {
    unspecified = 0,
    hip = 1,
    cuda = 2,
    cpu = 3,
};

[[nodiscard]] constexpr std::string_view backend_name(Backend b) noexcept {
    switch (b) {
    case Backend::unspecified: return "unspecified";
    case Backend::hip: return "hip";
    case Backend::cuda: return "cuda";
    case Backend::cpu: return "cpu";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::optional<Backend> parse_backend(std::string_view name) noexcept {
    if (name == "hip") return Backend::hip;
    if (name == "cuda") return Backend::cuda;
    if (name == "cpu") return Backend::cpu;
    return std::nullopt;
}

[[nodiscard]] constexpr std::uint32_t dtype_element_bytes(state::Dtype d) noexcept {
    switch (d) {
    case state::Dtype::f32: return 4U;
    case state::Dtype::bf16: return 2U;
    case state::Dtype::f16: return 2U;
    case state::Dtype::fp8_e4m3: return 1U;
    case state::Dtype::i8: return 1U;
    case state::Dtype::u32: return 4U;
    case state::Dtype::raw_bytes: return 1U;
    case state::Dtype::unspecified:
    case state::Dtype::fp8_block:
    case state::Dtype::fp4_block:
    case state::Dtype::i4:
        return 0U;
    }
    return 0U;
}

[[nodiscard]] constexpr bool is_valid_dtype_wire_value(std::uint8_t raw) noexcept {
    return raw <= static_cast<std::uint8_t>(state::Dtype::raw_bytes);
}

// Checked multiplication for residual payload sizing: token_count * hidden_dim * streams * elem_bytes.
// Returns std::nullopt on overflow, zero element size, or zero dimensions.
[[nodiscard]] constexpr std::optional<std::uint64_t> checked_residual_bytes(
    std::uint32_t token_count, std::uint32_t hidden_dim, state::Dtype dtype, std::uint32_t streams = 1U) noexcept {
    const std::uint32_t elem_bytes = dtype_element_bytes(dtype);
    if (token_count == 0U || hidden_dim == 0U || streams == 0U || elem_bytes == 0U) return std::nullopt;
    const auto mul = [](std::uint64_t a, std::uint64_t b) noexcept -> std::optional<std::uint64_t> {
        if (a != 0U && b > std::numeric_limits<std::uint64_t>::max() / a) return std::nullopt;
        return a * b;
    };
    const auto p0 = mul(token_count, hidden_dim);
    if (!p0) return std::nullopt;
    const auto p1 = mul(*p0, streams);
    if (!p1) return std::nullopt;
    return mul(*p1, elem_bytes);
}

struct StageHello {
    std::uint32_t stage_index = 0;
    std::uint32_t stage_count = 0;  // total stages in pipeline (>= 2)
    std::uint32_t layer_begin = 0;  // inclusive
    std::uint32_t layer_end = 0;    // exclusive
    std::uint32_t hidden_dim = 0;
    state::Dtype dtype = state::Dtype::unspecified;
    state::Layout layout = state::Layout::unspecified;
    Backend backend = Backend::unspecified;
    std::uint64_t numeric_identity = 0;
    std::uint32_t world_size = 1;
    std::uint32_t tp_size = 1;
    std::uint32_t ep_size = 1;
};

struct LinkCheck {
    bool ok = false;
    std::string reason{};
    [[nodiscard]] explicit operator bool() const noexcept { return ok; }
};

namespace detail {

[[nodiscard]] inline LinkCheck fail(std::string msg) {
    return LinkCheck{false, std::move(msg)};
}

[[nodiscard]] inline LinkCheck pass() {
    return LinkCheck{true, {}};
}

inline void put_le16(std::uint8_t* p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
}

inline void put_le32(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16U) & 0xFFU);
    p[3] = static_cast<std::uint8_t>((v >> 24U) & 0xFFU);
}

inline void put_le64(std::uint8_t* p, std::uint64_t v) noexcept {
    for (std::size_t i = 0; i < 8U; ++i) p[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
}

[[nodiscard]] inline std::uint16_t get_le16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(std::uint16_t{p[0]} | (std::uint16_t{p[1]} << 8U));
}

[[nodiscard]] inline std::uint32_t get_le32(const std::uint8_t* p) noexcept {
    return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8U) |
           (std::uint32_t{p[2]} << 16U) | (std::uint32_t{p[3]} << 24U);
}

[[nodiscard]] inline std::uint64_t get_le64(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < 8U; ++i) v |= std::uint64_t{p[i]} << (8U * i);
    return v;
}

[[nodiscard]] inline std::uint32_t fnv1a_32(std::span<const std::uint8_t> data) noexcept {
    std::uint32_t h = 2166136261U;
    for (const std::uint8_t b : data) {
        h ^= b;
        h *= 16777619U;
    }
    return h;
}

}  // namespace detail

// Validates an adjacent upstream -> downstream link in a strix/stage-v1 pipeline.
// Fail-closed on every topology, geometry, wire-type, identity, or heterogeneous parallelism violation.
[[nodiscard]] inline LinkCheck validate_stage_link(const StageHello& upstream, const StageHello& downstream,
                                                   bool strict = true) {
    if (upstream.stage_count < 2U || downstream.stage_count < 2U)
        return detail::fail("stage-v1: stage_count must be >= 2");
    if (upstream.stage_count != downstream.stage_count)
        return detail::fail("stage-v1: stage_count mismatch (" + std::to_string(upstream.stage_count) + " vs " +
                            std::to_string(downstream.stage_count) + ")");
    if (upstream.stage_index >= downstream.stage_index || downstream.stage_index - upstream.stage_index != 1U ||
        downstream.stage_index >= upstream.stage_count)
        return detail::fail("stage-v1: non-adjacent or out-of-range stage indices (" +
                            std::to_string(upstream.stage_index) + " -> " + std::to_string(downstream.stage_index) +
                            " of " + std::to_string(upstream.stage_count) + ")");
    if (upstream.layer_begin >= upstream.layer_end || downstream.layer_begin >= downstream.layer_end)
        return detail::fail("stage-v1: stage layer range must be non-empty [layer_begin, layer_end)");
    if (upstream.layer_end < downstream.layer_begin)
        return detail::fail("stage-v1: layer cut gap (upstream ends at " + std::to_string(upstream.layer_end) +
                            ", downstream begins at " + std::to_string(downstream.layer_begin) + ")");
    if (upstream.layer_end > downstream.layer_begin)
        return detail::fail("stage-v1: layer cut overlap (upstream ends at " + std::to_string(upstream.layer_end) +
                            ", downstream begins at " + std::to_string(downstream.layer_begin) + ")");
    if (upstream.hidden_dim == 0U || downstream.hidden_dim == 0U)
        return detail::fail("stage-v1: hidden_dim must be positive");
    if (upstream.hidden_dim != downstream.hidden_dim)
        return detail::fail("stage-v1: hidden_dim mismatch (" + std::to_string(upstream.hidden_dim) + " vs " +
                            std::to_string(downstream.hidden_dim) + ")");
    if (upstream.dtype == state::Dtype::unspecified || downstream.dtype == state::Dtype::unspecified)
        return detail::fail("stage-v1: residual dtype must be specified");
    if (upstream.dtype != downstream.dtype)
        return detail::fail("stage-v1: residual dtype mismatch (" + std::string(state::dtype_name(upstream.dtype)) +
                            " vs " + std::string(state::dtype_name(downstream.dtype)) + ")");
    if (upstream.layout == state::Layout::unspecified || downstream.layout == state::Layout::unspecified)
        return detail::fail("stage-v1: residual layout must be specified");
    if (upstream.layout != downstream.layout)
        return detail::fail("stage-v1: residual layout mismatch (" + std::string(state::layout_name(upstream.layout)) +
                            " vs " + std::string(state::layout_name(downstream.layout)) + ")");
    if (upstream.backend == Backend::unspecified || downstream.backend == Backend::unspecified)
        return detail::fail("stage-v1: backend must be specified (hip|cuda|cpu)");
    if (upstream.world_size < upstream.stage_count || downstream.world_size < downstream.stage_count)
        return detail::fail("stage-v1: world_size must be >= stage_count");
    if (upstream.world_size != downstream.world_size)
        return detail::fail("stage-v1: world_size mismatch (" + std::to_string(upstream.world_size) + " vs " +
                            std::to_string(downstream.world_size) + ")");
    if (upstream.tp_size == 0U || downstream.tp_size == 0U || upstream.ep_size == 0U || downstream.ep_size == 0U)
        return detail::fail("stage-v1: tp_size and ep_size must be >= 1");
    if (upstream.tp_size != downstream.tp_size || upstream.ep_size != downstream.ep_size)
        return detail::fail("stage-v1: tp_size/ep_size mismatch across stage link");

    const bool heterogeneous = upstream.backend != downstream.backend;
    if (heterogeneous &&
        (upstream.tp_size > 1U || downstream.tp_size > 1U || upstream.ep_size > 1U || downstream.ep_size > 1U ||
         upstream.world_size != upstream.stage_count)) {
        return detail::fail("stage-v1: mixed TP/EP across heterogeneous backends (" +
                            std::string(backend_name(upstream.backend)) + " -> " +
                            std::string(backend_name(downstream.backend)) + ") is rejected");
    }

    if (strict) {
        if (upstream.numeric_identity == 0ULL || downstream.numeric_identity == 0ULL)
            return detail::fail("stage-v1: strict mode requires non-zero numeric_identity");
        if (upstream.numeric_identity != downstream.numeric_identity)
            return detail::fail("stage-v1: numeric_identity mismatch");
    } else if (upstream.numeric_identity != 0ULL && downstream.numeric_identity != 0ULL &&
               upstream.numeric_identity != downstream.numeric_identity) {
        return detail::fail("stage-v1: numeric_identity mismatch");
    }

    return detail::pass();
}

// Validates a complete ordered chain of stages [0 .. stage_count - 1].
[[nodiscard]] inline LinkCheck validate_stage_chain(std::span<const StageHello> stages, bool strict = true) {
    if (stages.size() < 2U) return detail::fail("stage-v1: chain requires at least 2 stages");
    if (stages.front().stage_index != 0U)
        return detail::fail("stage-v1: chain must start at stage_index 0");
    if (stages.front().layer_begin != 0U)
        return detail::fail("stage-v1: chain must start at layer_begin 0");
    if (stages.size() != stages.front().stage_count)
        return detail::fail("stage-v1: chain length does not match stage_count");
    for (std::size_t i = 0; i + 1U < stages.size(); ++i) {
        const auto check = validate_stage_link(stages[i], stages[i + 1U], strict);
        if (!check) return check;
    }
    return detail::pass();
}

// ---- StageStepHeader ----

inline constexpr std::uint32_t kStepFlagNone = 0U;
inline constexpr std::uint32_t kStepFlagPrefill = 1U << 0U;
inline constexpr std::uint32_t kStepFlagDecode = 1U << 1U;
inline constexpr std::uint32_t kStepFlagVerify = 1U << 2U;
inline constexpr std::uint32_t kStepFlagWantLogits = 1U << 3U;
inline constexpr std::uint32_t kStepFlagEndOfSeq = 1U << 4U;

struct StageStepHeader {
    std::uint64_t request_id = 0;
    std::uint64_t step_id = 0;
    std::uint32_t token_count = 0;
    std::uint32_t seq_position = 0;
    state::Dtype residual_dtype = state::Dtype::unspecified;
    std::uint64_t residual_bytes = 0;
    std::uint32_t flags = kStepFlagNone;
};

// Fixed 48-byte little-endian encoding:
//   [0..3]   magic ("STG1")
//   [4..5]   version (1)
//   [6]      residual_dtype
//   [7]      reserved (0)
//   [8..15]  request_id
//   [16..23] step_id
//   [24..27] token_count
//   [28..31] seq_position
//   [32..39] residual_bytes
//   [40..43] flags
//   [44..47] fnv1a_32(bytes[0..44))
[[nodiscard]] inline std::array<std::uint8_t, kStepHeaderBytes> encode_step_header(
    const StageStepHeader& h, std::uint64_t max_residual_bytes = kMaxResidualBytes) {
    if (h.residual_dtype == state::Dtype::unspecified ||
        !is_valid_dtype_wire_value(static_cast<std::uint8_t>(h.residual_dtype)))
        throw WireError("stage-v1 step encode: invalid residual_dtype");
    if (h.token_count == 0U)
        throw WireError("stage-v1 step encode: token_count must be positive");
    if (h.seq_position > std::numeric_limits<std::uint32_t>::max() - h.token_count)
        throw WireError("stage-v1 step encode: seq_position + token_count overflow");
    if (h.residual_bytes == 0U || h.residual_bytes > max_residual_bytes)
        throw WireError("stage-v1 step encode: residual_bytes out of bounds");

    std::array<std::uint8_t, kStepHeaderBytes> out{};
    detail::put_le32(&out[0], kMagic);
    detail::put_le16(&out[4], kVersion);
    out[6] = static_cast<std::uint8_t>(h.residual_dtype);
    out[7] = 0U;
    detail::put_le64(&out[8], h.request_id);
    detail::put_le64(&out[16], h.step_id);
    detail::put_le32(&out[24], h.token_count);
    detail::put_le32(&out[28], h.seq_position);
    detail::put_le64(&out[32], h.residual_bytes);
    detail::put_le32(&out[40], h.flags);
    detail::put_le32(&out[44], detail::fnv1a_32(std::span<const std::uint8_t>(out.data(), 44U)));
    return out;
}

// Decodes a 48-byte StageStepHeader. Throws WireError on truncation, bad magic/version/checksum,
// invalid dtype, zero token_count, seq_position overflow, or residual_bytes outside [1, max_residual_bytes].
[[nodiscard]] inline StageStepHeader decode_step_header(
    std::span<const std::uint8_t> bytes, std::uint64_t max_residual_bytes = kMaxResidualBytes) {
    if (bytes.size() < kStepHeaderBytes)
        throw WireError("stage-v1 step decode: truncated header (" + std::to_string(bytes.size()) + " < " +
                        std::to_string(kStepHeaderBytes) + ")");
    const std::uint32_t magic = detail::get_le32(&bytes[0]);
    if (magic != kMagic)
        throw WireError("stage-v1 step decode: bad magic");
    const std::uint16_t version = detail::get_le16(&bytes[4]);
    if (version != kVersion)
        throw WireError("stage-v1 step decode: unsupported version " + std::to_string(version));
    if (bytes[7] != 0U)
        throw WireError("stage-v1 step decode: non-zero reserved byte");
    const std::uint32_t expected_check = detail::fnv1a_32(bytes.first(44U));
    const std::uint32_t got_check = detail::get_le32(&bytes[44]);
    if (got_check != expected_check)
        throw WireError("stage-v1 step decode: header checksum mismatch");
    const std::uint8_t raw_dtype = bytes[6];
    if (!is_valid_dtype_wire_value(raw_dtype) || raw_dtype == static_cast<std::uint8_t>(state::Dtype::unspecified))
        throw WireError("stage-v1 step decode: invalid residual dtype");

    StageStepHeader h;
    h.residual_dtype = static_cast<state::Dtype>(raw_dtype);
    h.request_id = detail::get_le64(&bytes[8]);
    h.step_id = detail::get_le64(&bytes[16]);
    h.token_count = detail::get_le32(&bytes[24]);
    h.seq_position = detail::get_le32(&bytes[28]);
    h.residual_bytes = detail::get_le64(&bytes[32]);
    h.flags = detail::get_le32(&bytes[40]);

    if (h.token_count == 0U)
        throw WireError("stage-v1 step decode: token_count must be positive");
    if (h.seq_position > std::numeric_limits<std::uint32_t>::max() - h.token_count)
        throw WireError("stage-v1 step decode: seq_position + token_count overflow");
    if (h.residual_bytes == 0U || h.residual_bytes > max_residual_bytes)
        throw WireError("stage-v1 step decode: residual_bytes out of bounds");
    return h;
}

// Validates a decoded StageStepHeader against a negotiated StageHello and step bounds.
[[nodiscard]] inline LinkCheck validate_step_header(
    const StageStepHeader& step, const StageHello& negotiated, std::uint32_t max_tokens,
    std::uint64_t max_residual_bytes = kMaxResidualBytes, std::uint32_t streams = 1U) {
    if (step.token_count == 0U || step.token_count > max_tokens)
        return detail::fail("stage-v1 step: token_count out of bounds");
    if (step.seq_position > std::numeric_limits<std::uint32_t>::max() - step.token_count)
        return detail::fail("stage-v1 step: seq_position + token_count overflow");
    if (step.residual_dtype == state::Dtype::unspecified || step.residual_dtype != negotiated.dtype)
        return detail::fail("stage-v1 step: residual_dtype does not match negotiated link");
    if (step.residual_bytes == 0U || step.residual_bytes > max_residual_bytes)
        return detail::fail("stage-v1 step: residual_bytes out of bounds");
    if (dtype_element_bytes(step.residual_dtype) > 0U) {
        const auto expected = checked_residual_bytes(step.token_count, negotiated.hidden_dim, step.residual_dtype, streams);
        if (!expected)
            return detail::fail("stage-v1 step: residual byte calculation overflow");
        if (step.residual_bytes != *expected)
            return detail::fail("stage-v1 step: residual_bytes mismatch (" + std::to_string(step.residual_bytes) +
                                " vs expected " + std::to_string(*expected) + ")");
    }
    return detail::pass();
}

}  // namespace strix::pair::stage_wire
