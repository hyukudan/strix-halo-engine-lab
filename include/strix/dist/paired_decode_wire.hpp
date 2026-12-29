#pragma once

#include "strix/core/profile_name.hpp"
#include "strix/pair/int8_g256_wire.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::dist::paired_decode {

namespace codec = strix::pair::int8_g256_wire;
using codec::WireFormat;

inline constexpr unsigned max_rows = 32;
enum class Layout { tp2, ep2 }; // ep2 means pure EP, with no remaining TP joins

struct Row {
    std::uint64_t slot{}, position{}, route_checksum{};
    bool operator==(const Row&) const = default;
};

// Out-of-band batch metadata. TURBO includes FAST. Neither flag grants
// direct INT8 capability or changes the per-join payload.
inline constexpr std::uint8_t fast_flag = 1, turbo_flag = 2;

[[nodiscard]] inline profile::Name decode_profile(std::uint8_t flags) {
    switch (flags) {
    case 0: return profile::Name::standard;
    case fast_flag: return profile::Name::fast;
    case fast_flag | turbo_flag: return profile::Name::turbo;
    default: throw std::invalid_argument("invalid paired decode profile flags");
    }
}

// One live token per slot in leader order, independent of prefill dispatch.
class Batch {
public:
    Batch(Layout layout, std::span<const Row> rows, profile::Name tier = profile::Name::fast)
        : layout_(layout), count_(rows.size()) {
        switch (tier) {
        case profile::Name::standard: flags_ = 0; break;
        case profile::Name::fast: flags_ = fast_flag; break;
        case profile::Name::turbo: flags_ = fast_flag | turbo_flag; break;
        default: throw std::invalid_argument("unsupported paired decode profile");
        }
        if ((layout != Layout::tp2 && layout != Layout::ep2) || rows.empty() || count_ > max_rows)
            throw std::invalid_argument("invalid paired decode batch");
        for (std::size_t i = 0; i < count_; ++i) {
            for (std::size_t j = 0; j < i; ++j)
                if (rows[j].slot == rows[i].slot)
                    throw std::invalid_argument("duplicate decode slot");
            rows_[i] = rows[i];
        }
    }

    bool operator==(const Batch&) const = default;
    [[nodiscard]] Layout layout() const noexcept { return layout_; }
    [[nodiscard]] std::uint8_t profile_flags() const noexcept { return flags_; }
    [[nodiscard]] std::span<const Row> rows() const noexcept { return {rows_.data(), count_}; }

private:
    Layout layout_;
    std::uint8_t flags_;
    std::size_t count_;
    std::array<Row, max_rows> rows_{};
};

struct Capabilities {
    bool direct_int8{}; // advertise only with transport support and tier approval
    bool bf16 = true;
};

[[nodiscard]] inline WireFormat negotiate(const Batch& local, Capabilities mine,
                                          const Batch& peer, Capabilities theirs) {
    if (local.profile_flags() != peer.profile_flags())
        throw std::invalid_argument("paired decode profile mismatch");
    if (local != peer) throw std::invalid_argument("paired decode row or route mismatch");
    if (!local.profile_flags()) {
        if (mine.bf16 && theirs.bf16) return WireFormat::bf16;
        throw std::invalid_argument("exact paired decode requires BF16");
    }
    if (mine.direct_int8 && theirs.direct_int8) return WireFormat::int8_g256;
    if (mine.bf16 && theirs.bf16) return WireFormat::bf16;
    throw std::invalid_argument("no common paired decode wire");
}

// Decode rows retain separate G256 scale padding, even within a single batched join.
class Join {
public:
    Join(const Batch& batch, std::uint32_t width) : rows_(batch.rows().size()), width_(width) {
        if (!width || width % codec::kGroupElems)
            throw std::invalid_argument("decode width must contain whole G256 groups");
    }

    [[nodiscard]] std::size_t elements() const noexcept { return rows_ * width_; }
    [[nodiscard]] std::size_t words() const noexcept { return rows_ * codec::wire_words(width_); }

    void pack(std::span<const float> input, std::span<std::uint32_t> wire) const {
        check_sizes(input.size(), wire.size());
        for (float x : input)
            if (!std::isfinite(x) || std::fabs(x) > codec::kMaxScale * 127.0F)
                throw std::invalid_argument("unrepresentable decode value");
        for (std::size_t r = 0; r < rows_; ++r)
            codec::pack_ref(input.data() + r * width_, width_, wire.data() + r * codec::wire_words(width_));
    }

    void unpack(std::span<const std::uint32_t> wire, std::span<float> output) const {
        check_sizes(output.size(), wire.size());
        for (std::size_t r = 0; r < rows_; ++r) {
            const auto* src = wire.data() + r * codec::wire_words(width_);
            for (std::size_t i = 0; i < width_; ++i)
                output[r * width_ + i] = codec::decode_at_ref(src, codec::groups(width_), i);
        }
    }

    // Check each group independently so large rows cannot mask errors in small ones.
    [[nodiscard]] bool within_error(std::span<const float> input, std::span<const float> output) const {
        if (input.size() != elements() || output.size() != elements()) return false;
        for (std::size_t base = 0; base < elements(); base += codec::kGroupElems) {
            float peak = 0, error = 0;
            for (std::size_t i = base; i < base + codec::kGroupElems; ++i) {
                if (!std::isfinite(input[i]) || !std::isfinite(output[i])) return false;
                peak = std::max(peak, std::fabs(input[i]));
                error = std::max(error, std::fabs(input[i] - output[i]));
            }
            // Half a quantization step plus binary16 scale rounding (including subnormals).
            if (error > std::max(peak / 254.0F * 1.001F, 64.0F * codec::kMinScale)) return false;
        }
        return true;
    }

private:
    void check_sizes(std::size_t values, std::size_t packed) const {
        if (values != elements() || packed != words())
            throw std::invalid_argument("paired decode buffer size mismatch");
    }
    std::size_t rows_, width_;
};

struct Payload {
    std::size_t joins, bf16_bytes, int8_bytes;
    [[nodiscard]] std::size_t saved_bytes() const noexcept { return bf16_bytes - int8_bytes; }
};

// Per direction, excluding head and transport framing. TP2 includes expert-only EP
// with TP shared experts. Each MoE join fuses the shared and latent contributions.
[[nodiscard]] inline Payload payload(const Batch& batch, std::uint32_t hidden = 3072,
                                     std::uint32_t latent = 768, std::uint16_t hidden_joins = 44,
                                     std::uint16_t moe_joins = 28) {
    const bool tp = batch.layout() == Layout::tp2;
    if (tp && hidden > UINT32_MAX - latent) throw std::invalid_argument("fused width overflow");
    const Join h(batch, hidden), m(batch, tp ? hidden + latent : latent);
    const std::size_t nh = tp ? hidden_joins : 0;
    return {nh + moe_joins, 2 * (nh * h.elements() + moe_joins * m.elements()),
            sizeof(std::uint32_t) * (nh * h.words() + moe_joins * m.words())};
}

} // namespace strix::dist::paired_decode
