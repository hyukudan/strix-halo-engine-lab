#pragma once
// TP2 exchange format (shared by every pair engine): the element format of the partial rows that cross the link in
// the TP2 all-reduce exchanges of prefill (the partial hidden after attention and after the FFN / MoE).
//
//   f32  (default, every engine): the partials are moved as IEEE-754 binary32, bytes never changed. Bitwise identical
//        to the build without this trait.
//   f16  (FAST only): each rank rounds its own FP32 partial to binary16 (round to nearest even) on the GPU before the
//        send, and BOTH ranks sum the two binary16 partials widened back to binary32 in the same fixed rank order
//        (h + (f32(p0h) + f32(p1h))). The two ranks therefore keep bitwise identical hidden states; the logits change
//        (bit-changing, named FAST policy, quality gate). Wire, TX / RX slot and consumer read bytes are halved.
//
//   bf16 (FAST only): the same rank-order sum using bfloat16 RNE operands.
//
//   i8b64 / i6b64 / i4b64: block-scaled signed partials, with the same rank-order sum.
//
// Packed formats are explicit opt-ins. Both ranks must
// resolve the same value: the value is a bit-changing row of the engine's product profile (exchange_format_lever()),
// so the existing rank agreement of the profile fingerprint compares it at load, and the exchange headers carry the
// message size, so a disagreement that slipped through fails at the first exchange.
// Engines bind it with exchange_format_lever() (profile row), resolve() (one resolver) and the device helpers of
// xport/exchange_format_hip.hpp (pack kernel body, widening loads).
#include "strix/dist/block_partials.hpp"
#include "strix/engine_profile.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::xport {

enum class ExchangeFormat : std::uint32_t { f32 = 0, f16 = 1, bf16 = 2, i8b64 = 3, i6b64 = 4, i4b64 = 5 };

inline constexpr const char* kExchangeFormatEnv = "STRIX_TP2_EXCHANGE_FMT";
inline constexpr const char* kInt8WireEnv = "STRIX_TP2_WIRE_INT8";

inline constexpr const char* exchange_format_name(ExchangeFormat f) {
    switch (f) {
    case ExchangeFormat::f32: return "f32";
    case ExchangeFormat::f16: return "f16";
    case ExchangeFormat::bf16: return "bf16";
    case ExchangeFormat::i8b64: return "i8b64";
    case ExchangeFormat::i6b64: return "i6b64";
    case ExchangeFormat::i4b64: return "i4b64";
    }
    return "unknown";
}

inline constexpr unsigned exchange_block_bits(ExchangeFormat f) {
    switch (f) {
    case ExchangeFormat::i8b64: return 8;
    case ExchangeFormat::i6b64: return 6;
    case ExchangeFormat::i4b64: return 4;
    default: return 0;
    }
}

inline constexpr std::size_t exchange_payload_bytes(ExchangeFormat f, std::size_t rows, std::size_t width) {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (width != 0 && rows > max / width) throw std::overflow_error("TP2 exchange element count overflow");
    const unsigned bits = exchange_block_bits(f);
    const std::size_t elems = rows * width;
    const std::size_t count = bits == 0 ? elems : dist::block_partials::blocks(elems);
    const std::size_t stride = bits == 0 ? (f == ExchangeFormat::f32 ? 4U : 2U)
                                         : dist::block_partials::kScaleBytes + bits * dist::block_partials::kValues / 8;
    if (count > max / stride) throw std::overflow_error("TP2 exchange payload size overflow");
    return count * stride;
}

inline ExchangeFormat parse_exchange_format(const char* raw) {
    if (raw == nullptr || *raw == 0) return ExchangeFormat::f32;
    const std::string_view v(raw);
    if (v == "f32") return ExchangeFormat::f32;
    if (v == "f16") return ExchangeFormat::f16;
    if (v == "bf16") return ExchangeFormat::bf16;
    if (v == "i8b64") return ExchangeFormat::i8b64;
    if (v == "i6b64") return ExchangeFormat::i6b64;
    if (v == "i4b64") return ExchangeFormat::i4b64;
    throw std::invalid_argument(std::string(kExchangeFormatEnv) +
                                " must be f32, f16, bf16, i8b64, i6b64 or i4b64 (got '" + std::string(v) + "')");
}

// Engine descriptors list the block formats their producer and consumer can
// run, and the tier under which each can be selected explicitly.
struct BlockExchangeCapability {
    ExchangeFormat format;
    profile::Name minimum;
};

struct ExchangeFormatChoice {
    ExchangeFormat format = ExchangeFormat::f32;
    std::string reason;  // effective-config / receipt text
};

// The one resolution of an engine: `raw` = the engine's lookup of kExchangeFormatEnv, `fast_policy` = the engine's
// named FAST prefill policy is effective, `policy` = its name (reason text). A 16-bit format without the FAST policy throws.
inline ExchangeFormatChoice resolve_exchange_format(const char* raw, bool fast_policy, std::string_view policy,
                                                     std::span<const BlockExchangeCapability> block_formats = {},
                                                     profile::Name tier = profile::Name::standard, bool baseline = false) {
    ExchangeFormatChoice c;
    c.format = parse_exchange_format(raw);
    if (exchange_block_bits(c.format) != 0) {
        const auto cap = std::ranges::find(block_formats, c.format, &BlockExchangeCapability::format);
        const std::string format_name = exchange_format_name(c.format);
        if (cap == block_formats.end())
            throw std::invalid_argument(std::string(kExchangeFormatEnv) + "=" + format_name + " is unavailable on this engine");
        const bool tier_allows = tier == profile::Name::turbo ||
                                (tier == profile::Name::fast && cap->minimum == profile::Name::fast);
        if (baseline || !tier_allows)
            throw std::invalid_argument(std::string(kExchangeFormatEnv) + "=" + format_name +
                                        " requires --profile " + profile::name(cap->minimum) + " with baseline disabled");
        c.reason = "explicit " + format_name + " under " + profile::name(tier) + " (bit-changing, gate required)";
        return c;
    }
    if (c.format != ExchangeFormat::f32 && !fast_policy)
        throw std::invalid_argument(std::string(kExchangeFormatEnv) + "=" + exchange_format_name(c.format) +
                                    " changes logits: it needs the FAST prefill policy (" +
                                    std::string(policy) + ")");
    c.reason = c.format == ExchangeFormat::f32 ? (raw == nullptr || *raw == 0 ? "default (exact FP32 partials)" : "explicit f32")
                                               : std::string("explicit ") + exchange_format_name(c.format) + " under " + std::string(policy) + " (bit-changing, gate required)";
    return c;
}

// The product-profile row an engine adds to its table: bit-changing, builtin f32, left out of the fingerprint at f32
// (the identity of every engine is unchanged while the row is at its builtin value).
inline constexpr profile::Lever exchange_format_lever() {
    return {"tp2_exchange_fmt", kExchangeFormatEnv, "", {"", "", "", ""}, "f32", profile::Kind::bit_changing,
            {true, false, true, false}, {true, true, true, false}, "", "f32",
            "TP2 prefill partials. f32 exact, f16/bf16 FAST, block-scaled integers pending gate v2", false, {}, true,
            {}, {{{"f32", "v1"}, {"f16", "v1"}, {"bf16", "rne-v1"}, {"i8b64", "maxabs-v1"},
                  {"i6b64", "maxabs-v1"}, {"i4b64", "maxabs-v1"}}}};
}

// Operate on words so host fixtures and the HIP packer use identical rounding.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr std::uint16_t round_exchange_bf16(std::uint32_t word) noexcept {
    const auto top = static_cast<std::uint16_t>(word >> 16U);
    if ((word & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>(top | 0x0040U);
    return numeric::bf16_bits::rne(word);
}
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr bool exchange_bf16_overflow(std::uint32_t word) noexcept {
    const auto magnitude = word & 0x7fffffffU;
    return magnitude >= 0x7f7f8000U && magnitude < 0x7f800000U;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_EXCHANGE_HD __host__ __device__
#else
#define STRIX_EXCHANGE_HD
#endif
// The rank-order sum must stay one binary32 addition of two widened values: a widened block value ends in a multiply
// (ratio * scale), and a contracted multiply-add would give a different sum on a path that contracts than on one that
// does not (device consumer against the host row fold). Clang honours the pragma per expression; GCC takes the option
// per function, so the host loops that inline these helpers carry STRIX_EXCHANGE_NO_CONTRACT themselves.
#if defined(__clang__)
#define STRIX_EXCHANGE_NO_CONTRACT
#define STRIX_EXCHANGE_NO_CONTRACT_SCOPE _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define STRIX_EXCHANGE_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#define STRIX_EXCHANGE_NO_CONTRACT_SCOPE
#else
#define STRIX_EXCHANGE_NO_CONTRACT
#define STRIX_EXCHANGE_NO_CONTRACT_SCOPE
#endif

// Bytes of one wire segment of `elems` values (no overflow check: for sizes already admitted by
// exchange_payload_bytes; usable on the device).
STRIX_EXCHANGE_HD constexpr std::size_t exchange_segment_bytes(ExchangeFormat f, std::size_t elems) noexcept {
    const unsigned bits = exchange_block_bits(f);
    if (bits == 0) return elems * (f == ExchangeFormat::f32 ? 4U : 2U);
    return dist::block_partials::blocks(elems) * (dist::block_partials::kScaleBytes + bits * dist::block_partials::kValues / 8U);
}

// Admission of a message to the device pack / join kernels (exchange_join_hip.hpp). The 16-bit and FP32 kernels move
// whole 4-value packets: their messages are multiples of four values; a block format pads its last scale group. A
// join of a folded exchange reads the FP32 fold slot but is admitted by the message's own wire format (the slot holds
// exactly that many values, so its last packet may be short).
STRIX_EXCHANGE_HD constexpr bool exchange_elems_admitted(ExchangeFormat f, std::size_t elems) noexcept {
    return elems != 0 && (exchange_block_bits(f) != 0 || elems % dist::block_partials::kPacketValues == 0);
}
// A pack in a format that substitutes what it cannot carry must count those values (the count is the only signal that
// the exchange has to be discarded): every format but f32, which carries every word.
STRIX_EXCHANGE_HD constexpr bool exchange_pack_counts_invalid(ExchangeFormat f) noexcept { return f != ExchangeFormat::f32; }

// A split-producer chunk frame (xport/split_frame.hpp) of rows x width values with the head at `head_cols`: the head
// part is its own wire segment and the tail part another, each packed from its first value. With head_cols a multiple
// of the scale group (64) no scale is shared between the two parts, and when the tail is whole groups as well the two
// segments are exactly the bytes of the unsplit message.
struct ExchangeSplit {
    std::size_t head_bytes = 0, tail_bytes = 0;
    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return head_bytes + tail_bytes; }
};
[[nodiscard]] constexpr bool exchange_split_aligned(std::size_t width, std::size_t head_cols) noexcept {
    return head_cols != 0 && head_cols < width && head_cols % dist::block_partials::kValues == 0;
}
[[nodiscard]] constexpr ExchangeSplit exchange_split_bytes(ExchangeFormat f, std::size_t rows, std::size_t width,
                                                            std::size_t head_cols) {
    if (!exchange_split_aligned(width, head_cols))
        throw std::invalid_argument("TP2 exchange split head must be a multiple of 64 columns inside the row");
    return {exchange_payload_bytes(f, rows, head_cols), exchange_payload_bytes(f, rows, width - head_cols)};
}

// binary32 word -> binary16 word, round to nearest even (the device packer's conversion). NaN is quieted and keeps
// the high payload bits; it is outside the exchange contract either way.
STRIX_EXCHANGE_HD constexpr std::uint16_t round_exchange_f16(std::uint32_t word) noexcept {
    const auto sign = static_cast<std::uint16_t>((word >> 16U) & 0x8000U);
    const std::uint32_t mag = word & 0x7fffffffU;
    if (mag > 0x7f800000U) return static_cast<std::uint16_t>(sign | 0x7e00U | ((mag >> 13U) & 0x01ffU));
    if (mag >= 0x47800000U) return static_cast<std::uint16_t>(sign | 0x7c00U);  // 2^16 and above, and infinity
    const std::uint32_t exponent = mag >> 23U;
    if (exponent < 102U) return sign;  // below 2^-25: zero
    const std::uint32_t mantissa = (mag & 0x007fffffU) | 0x00800000U;
    // Normal results drop 13 bits; subnormal results (exponent < 113) drop 126 - exponent, in units of 2^-24.
    const std::uint32_t shift = exponent >= 113U ? 13U : 126U - exponent;
    std::uint32_t half = exponent >= 113U ? ((exponent - 112U) << 10U) + ((mantissa & 0x007fffffU) >> 13U) : mantissa >> shift;
    const std::uint32_t rest = mantissa & ((std::uint32_t{1} << shift) - 1U), tie = std::uint32_t{1} << (shift - 1U);
    half += rest > tie || (rest == tie && (half & 1U) != 0U) ? 1U : 0U;  // a carry moves into the exponent, up to infinity
    return static_cast<std::uint16_t>(sign | half);
}
STRIX_EXCHANGE_HD constexpr bool exchange_f16_overflow(std::uint32_t word) noexcept {
    return (word & 0x7fffffffU) < 0x7f800000U && (round_exchange_f16(word) & 0x7fffU) == 0x7c00U;
}
// binary16 word -> binary32 word, exact.
STRIX_EXCHANGE_HD constexpr std::uint32_t widen_exchange_f16_word(std::uint16_t half) noexcept {
    const std::uint32_t sign = std::uint32_t{half & 0x8000U} << 16U, exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x03ffU;
    if (exponent == 0x1fU) return sign | 0x7f800000U | (mantissa != 0 ? 0x00400000U | (mantissa << 13U) : 0U);
    if (exponent != 0) return sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
    if (mantissa == 0) return sign;
    std::uint32_t biased = 113U;  // the leading one of a subnormal moves up to bit 10
    while ((mantissa & 0x0400U) == 0) {
        mantissa <<= 1U;
        --biased;
    }
    return sign | (biased << 23U) | ((mantissa & 0x03ffU) << 13U);
}
STRIX_EXCHANGE_HD inline float widen_exchange_f16(std::uint16_t half) noexcept {
    return dist::block_partials::word_float(widen_exchange_f16_word(half));
}
STRIX_EXCHANGE_HD inline float widen_exchange_bf16(std::uint16_t half) noexcept {
    return numeric::bf16_bits::bf16_to_float(half);
}

// The one sum of an exchange in every format and on every path: rank 0's widened partial plus rank 1's, one
// binary32 addition. Both ranks evaluate it in this order, so both hold the same bits whatever the wire format.
STRIX_EXCHANGE_HD inline float rank_order_sum(float rank0, float rank1) noexcept {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    return rank0 + rank1;
}

// The operands of a join in rank order: rank 0's partial first on both ranks (this rank's own is `local`). Every
// consumer, device or host, orders its two payloads through this one rule.
template<class Payload>
struct PeerOrder {
    Payload rank0{};
    Payload rank1{};
};
template<class Payload>
STRIX_EXCHANGE_HD constexpr PeerOrder<Payload> peer_order(Payload local, Payload peer, unsigned rank) noexcept {
    return rank == 0 ? PeerOrder<Payload>{local, peer} : PeerOrder<Payload>{peer, local};
}

// Host reference of the device packers: `source` FP32 values -> one wire segment of format `f`. Returns false when a
// value cannot be carried (a nonfinite value in a block format, a finite value that rounds to an infinity in a 16-bit
// one): the device packer counts the same inputs and the exchange is then discarded.
inline bool pack_exchange(ExchangeFormat f, std::span<const float> source, std::span<std::byte> wire) {
    if (wire.size() != exchange_payload_bytes(f, 1, source.size()))
        throw std::invalid_argument("TP2 exchange pack: wire size differs from the format's");
    using dist::block_partials::float_word;
    bool valid = true;
    switch (f) {
    case ExchangeFormat::f32:
        for (std::size_t i = 0; i < source.size(); ++i)
            dist::block_partials::write_word<4>(wire.data() + 4U * i, float_word(source[i]));
        return true;
    case ExchangeFormat::f16:
    case ExchangeFormat::bf16:
        for (std::size_t i = 0; i < source.size(); ++i) {
            const auto word = float_word(source[i]);
            const bool bf = f == ExchangeFormat::bf16;
            valid = valid && !(bf ? exchange_bf16_overflow(word) : exchange_f16_overflow(word));
            dist::block_partials::write_word<2>(wire.data() + 2U * i, bf ? round_exchange_bf16(word) : round_exchange_f16(word));
        }
        return valid;
    case ExchangeFormat::i8b64: return dist::block_partials::pack<8>(source, wire);
    case ExchangeFormat::i6b64: return dist::block_partials::pack<6>(source, wire);
    case ExchangeFormat::i4b64: return dist::block_partials::pack<4>(source, wire);
    }
    throw std::invalid_argument("TP2 exchange pack: unknown format");
}

// Host reference of the consumer's widening loads: one wire segment -> FP32.
inline void widen_exchange(ExchangeFormat f, std::span<const std::byte> wire, std::span<float> out) {
    if (wire.size() != exchange_payload_bytes(f, 1, out.size()))
        throw std::invalid_argument("TP2 exchange widen: wire size differs from the format's");
    using dist::block_partials::read_word;
    switch (f) {
    case ExchangeFormat::f32:
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = dist::block_partials::word_float(read_word<4>(wire.data() + 4U * i));
        return;
    case ExchangeFormat::f16:
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = widen_exchange_f16(static_cast<std::uint16_t>(read_word<2>(wire.data() + 2U * i)));
        return;
    case ExchangeFormat::bf16:
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = widen_exchange_bf16(static_cast<std::uint16_t>(read_word<2>(wire.data() + 2U * i)));
        return;
    case ExchangeFormat::i8b64: return dist::block_partials::unpack<8>(wire, out);
    case ExchangeFormat::i6b64: return dist::block_partials::unpack<6>(wire, out);
    case ExchangeFormat::i4b64: return dist::block_partials::unpack<4>(wire, out);
    }
    throw std::invalid_argument("TP2 exchange widen: unknown format");
}

// Host reference of the in-place local round (hip::enqueue_round): values[i] = widen(pack(values[i])) in a 16-bit
// format, without a wire image. Returns false when pack would have counted a value (a finite overflow).
inline bool round_exchange(ExchangeFormat f, std::span<float> values) {
    if (f != ExchangeFormat::f16 && f != ExchangeFormat::bf16)
        throw std::invalid_argument("TP2 exchange round: elementwise 16-bit formats only");
    bool valid = true;
    for (auto& v : values) {
        const auto word = dist::block_partials::float_word(v);
        if (f == ExchangeFormat::bf16) {
            valid = valid && !exchange_bf16_overflow(word);
            v = widen_exchange_bf16(round_exchange_bf16(word));
        } else {
            valid = valid && !exchange_f16_overflow(word);
            v = widen_exchange_f16(round_exchange_f16(word));
        }
    }
    return valid;
}

// Host reference of the join: out[i] = widen(rank0)[i] + widen(rank1)[i], rank 0 first. `out` holds the element count.
STRIX_EXCHANGE_NO_CONTRACT inline void exchange_peer_sum(ExchangeFormat f, std::span<const std::byte> rank0,
                                                         std::span<const std::byte> rank1, std::span<float> out) {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    constexpr std::size_t kChunk = 4U * dist::block_partials::kValues;  // whole scale groups: chunks widen independently
    float a[kChunk], b[kChunk];
    if (rank0.size() != rank1.size() || rank0.size() != exchange_payload_bytes(f, 1, out.size()))
        throw std::invalid_argument("TP2 exchange sum: wire sizes differ from the format's");
    for (std::size_t first = 0; first < out.size(); first += kChunk) {
        const std::size_t n = std::min(kChunk, out.size() - first);
        const std::size_t at = exchange_segment_bytes(f, first), bytes = exchange_segment_bytes(f, n);
        widen_exchange(f, rank0.subspan(at, bytes), std::span<float>(a, n));
        widen_exchange(f, rank1.subspan(at, bytes), std::span<float>(b, n));
        for (std::size_t i = 0; i < n; ++i) out[first + i] = rank_order_sum(a[i], b[i]);
    }
}

// One receipt line per prefill: format, messages, bytes per message, and the mean wire ms per message of the
// exchange module (host progress thread: header to trailer), measured by the caller.
inline void print_exchange_receipt(unsigned rank, ExchangeFormat f, std::uint64_t messages, std::uint64_t bytes, double wire_s) {
    std::printf("rank %u: tp2 exchange fmt %s: %llu messages, %.1f MB each, wire %.2f ms each (%.3f s total, %.2f GB/s)\n", rank,
                exchange_format_name(f), static_cast<unsigned long long>(messages),
                messages ? static_cast<double>(bytes) / static_cast<double>(messages) / 1e6 : 0.0,
                messages ? wire_s * 1e3 / static_cast<double>(messages) : 0.0, wire_s,
                wire_s > 0 ? static_cast<double>(bytes) / wire_s / 1e9 : 0.0);
}

}  // namespace strix::xport
