#pragma once
// Shared 4-bit symmetric per-group KV cache codec (`KV4`, Basalt v0.10.0 inspiration).
//
// Format (`kv4-sym-g32-f16-v1` / `kv4-sym-g64-f16-v1`):
//   - Group size G = 32 (default) or G = 64 consecutive head features.
//   - Symmetric signed 4-bit codes q in [-7, +7] (strictly symmetric around 0; -8 is never emitted).
//   - Packed two nibbles per byte in two's-complement, low nibble = even index (2j), high nibble = odd index (2j + 1),
//     matching strix/lowprec/format.hpp (Packing::low_nibble_first) and strix/attn/cache_shadow.hpp.
//   - One IEEE binary16 (FP16) scale per group: s = fp16_rne(amax / 7), clamped to max finite FP16 (65504) on overflow.
//   - Decode: x_hat = float(s) * float(q).
//
// Storage size (per element):
//   - Codes payload: 0.5 B/elem (exact 4x smaller than BF16, 2x smaller than FP8).
//   - With per-group FP16 scale:
//       G = 32: 16 B codes + 2 B scale = 18 B / 32 elems (0.5625 B/elem; 3.56x vs BF16, 1.78x vs FP8).
//       G = 64: 32 B codes + 2 B scale = 34 B / 64 elems (0.53125 B/elem; 3.76x vs BF16, 1.88x vs FP8).
//
// Opt-in policy (strictly opt-in / turbo only):
//   - KV4 NEVER changes `exact`, `fast`, `quality`, or default `turbo` behavior.
//   - Until a backend kernel holds a GPU quality/KLD gate v2 receipt, engines must keep KV4 off by default and admit
//     it ONLY under `--profile turbo` with an explicit opt-in (`--kv-cache kv4`, `--kv-cache kv4-g32`,
//     `--kv-cache kv4-g64`, or `STRIX_KV_CACHE=kv4|kv4-g32|kv4-g64`).
//
// Portability:
//   - Zero CUDA/HIP hard dependencies in this header.
//   - Pack/unpack, encode_group, decode_group, dot_group, and axpy_group are annotated for both host and CUDA/HIP
//     device compilation using strix/numeric/f16_bits.hpp.
#include "strix/core/profile_name.hpp"
#include "strix/numeric/f16_bits.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV4_HD __host__ __device__
#define STRIX_KV4_FI __host__ __device__ __forceinline__
#else
#define STRIX_KV4_HD
#define STRIX_KV4_FI inline
#endif

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (!defined(_MSC_VER) || defined(__clang__)))
#define STRIX_KV4_COPY __builtin_memcpy
#else
#define STRIX_KV4_COPY std::memcpy
#endif

namespace strix::core::kv4 {

inline constexpr unsigned kDefaultGroupSize = 32U;
inline constexpr unsigned kAltGroupSize = 64U;
inline constexpr int kCodeMin = -7;
inline constexpr int kCodeMax = 7;
inline constexpr float kQuantMax = 7.0F;
inline constexpr std::uint16_t kMaxFiniteF16Bits = 0x7BFFU;  // 65504.0F

// Status flags returned by encode helpers (bitwise OR across groups).
inline constexpr unsigned flag_ok = 0U;
inline constexpr unsigned flag_nonfinite = 1U;  // input contained NaN or +/-Inf
inline constexpr unsigned flag_overflow = 2U;   // amax / 7 exceeded FP16 max (scale clamped to 65504.0F)

// CLI / environment opt-in contract (strictly opt-in under --profile turbo).
inline constexpr std::string_view kCliFlag = "--kv-cache";
inline constexpr std::string_view kCliWord = "kv4";
inline constexpr std::string_view kCliWordG32 = "kv4-g32";
inline constexpr std::string_view kCliWordG64 = "kv4-g64";
inline constexpr std::string_view kEnvOptIn = "STRIX_KV_CACHE";

[[nodiscard]] STRIX_KV4_HD constexpr bool valid_group_size(unsigned group_size) noexcept {
    return group_size == kDefaultGroupSize || group_size == kAltGroupSize;
}

template <unsigned GroupSize = kDefaultGroupSize>
[[nodiscard]] constexpr std::string_view identity() noexcept {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if constexpr (GroupSize == kDefaultGroupSize) return "kv4-sym-g32-f16-v1";
    else return "kv4-sym-g64-f16-v1";
}

// ---- Storage geometry helpers ----

[[nodiscard]] STRIX_KV4_HD constexpr std::size_t bf16_bytes(std::size_t elements) noexcept {
    return elements * sizeof(std::uint16_t);
}

[[nodiscard]] STRIX_KV4_HD constexpr std::size_t fp8_bytes(std::size_t elements) noexcept {
    return elements * sizeof(std::uint8_t);
}

// Packed 4-bit code bytes (exact 4x smaller than BF16, 2x smaller than FP8 for even element counts).
[[nodiscard]] STRIX_KV4_HD constexpr std::size_t code_bytes(std::size_t elements) noexcept {
    return (elements + 1U) / 2U;
}

[[nodiscard]] STRIX_KV4_HD constexpr std::size_t group_count(std::size_t elements,
                                                             unsigned group_size = kDefaultGroupSize) noexcept {
    return valid_group_size(group_size) && elements % group_size == 0U ? elements / group_size : 0U;
}

[[nodiscard]] STRIX_KV4_HD constexpr std::size_t scale_bytes(std::size_t elements,
                                                             unsigned group_size = kDefaultGroupSize) noexcept {
    return group_count(elements, group_size) * sizeof(std::uint16_t);
}

[[nodiscard]] STRIX_KV4_HD constexpr std::size_t total_bytes(std::size_t elements,
                                                             unsigned group_size = kDefaultGroupSize) noexcept {
    return valid_group_size(group_size) && elements % group_size == 0U
               ? code_bytes(elements) + scale_bytes(elements, group_size)
               : 0U;
}

struct StorageMetrics {
    std::size_t elements = 0;
    unsigned group_size = kDefaultGroupSize;
    std::size_t codes = 0;
    std::size_t scales = 0;
    std::size_t total = 0;
    std::size_t bf16 = 0;
    std::size_t fp8 = 0;
};

[[nodiscard]] STRIX_KV4_HD constexpr StorageMetrics storage_metrics(std::size_t elements,
                                                                    unsigned group_size = kDefaultGroupSize) noexcept {
    if (!valid_group_size(group_size) || elements % group_size != 0U) return {};
    const std::size_t c = code_bytes(elements);
    const std::size_t s = scale_bytes(elements, group_size);
    return {elements, group_size, c, s, c + s, bf16_bytes(elements), fp8_bytes(elements)};
}

// Per-token K+V storage metrics for a layer with `kv_heads` heads of dimension `head_dim`.
[[nodiscard]] STRIX_KV4_HD constexpr StorageMetrics token_kv_metrics(std::uint32_t kv_heads, std::uint32_t head_dim,
                                                                     unsigned group_size = kDefaultGroupSize) noexcept {
    if (kv_heads == 0U || head_dim == 0U || !valid_group_size(group_size) || head_dim % group_size != 0U) return {};
    const std::size_t elements = std::size_t{2U} * kv_heads * head_dim;
    return storage_metrics(elements, group_size);
}

// Theoretical worst-case per-element absolute error bound for a finite group with normal FP16 scale:
// half quantization step (amax / 14) inflated by at most 1 FP16 half-ulp on the scale (2^-10).
[[nodiscard]] STRIX_KV4_HD constexpr double max_abs_error_bound(double group_amax) noexcept {
    return group_amax / 14.0 * (1.0 + 1.0 / 512.0);
}

// ---- Portable scalar bit / rounding primitives (host + CUDA/HIP device) ----

namespace detail {

STRIX_KV4_FI std::uint32_t f32_to_bits(float x) noexcept {
    std::uint32_t u = 0U;
    STRIX_KV4_COPY(&u, &x, sizeof(u));
    return u;
}

STRIX_KV4_FI float bits_to_f32(std::uint32_t u) noexcept {
    float x = 0.0F;
    STRIX_KV4_COPY(&x, &u, sizeof(x));
    return x;
}

STRIX_KV4_FI bool is_finite(float x) noexcept {
    return (f32_to_bits(x) & 0x7F800000U) != 0x7F800000U;
}

STRIX_KV4_FI float abs_f32(float x) noexcept {
    return bits_to_f32(f32_to_bits(x) & 0x7FFFFFFFU);
}

// Round to nearest integer, ties to even (symmetric: rint_even(-x) == -rint_even(x)).
STRIX_KV4_FI float rint_even(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::rintf(x);
#elif defined(_MSC_VER) && !defined(__clang__)
    const float a = abs_f32(x);
    if (!(a < 8388608.0F)) return x;
    const float big = x < 0.0F ? -8388608.0F : 8388608.0F;
    const float t = x + big;
    return t - big;
#else
    return __builtin_rintf(x);
#endif
}

}  // namespace detail

// ---- Device-ready nibble pack/unpack & scale math ----

[[nodiscard]] STRIX_KV4_FI constexpr std::uint8_t pack_pair(int lo, int hi) noexcept {
    return static_cast<std::uint8_t>((static_cast<unsigned>(lo) & 0x0FU) |
                                     ((static_cast<unsigned>(hi) & 0x0FU) << 4U));
}

[[nodiscard]] STRIX_KV4_FI constexpr int unpack_nibble_signed(std::uint8_t nibble) noexcept {
    return static_cast<int>((static_cast<unsigned>(nibble) & 0x0FU) ^ 0x08U) - 8;
}

[[nodiscard]] STRIX_KV4_FI constexpr int unpack_lo(std::uint8_t packed) noexcept {
    return unpack_nibble_signed(packed);
}

[[nodiscard]] STRIX_KV4_FI constexpr int unpack_hi(std::uint8_t packed) noexcept {
    return unpack_nibble_signed(static_cast<std::uint8_t>(packed >> 4U));
}

[[nodiscard]] STRIX_KV4_FI std::uint16_t scale_to_f16(float amax, unsigned& flags) noexcept {
    if (!(amax > 0.0F)) return 0U;
    std::uint16_t bits = ::strix::numeric::f16_bits::f32_to_f16_bits(amax / kQuantMax);
    if ((bits & 0x7C00U) == 0x7C00U) {
        flags |= flag_overflow;
        bits = kMaxFiniteF16Bits;
    }
    return bits;
}

[[nodiscard]] STRIX_KV4_FI float scale_from_f16(std::uint16_t scale_bits) noexcept {
    return ::strix::numeric::f16_bits::f16_bits_to_f32(scale_bits);
}

[[nodiscard]] STRIX_KV4_FI int quantize_code(float x, float scale) noexcept {
    if (!(scale > 0.0F) || x != x) return 0;
    const float u = x / scale;
    const float clamped = u > kQuantMax ? kQuantMax : (u < -kQuantMax ? -kQuantMax : u);
    return static_cast<int>(detail::rint_even(clamped));
}

[[nodiscard]] STRIX_KV4_FI constexpr float dequantize_code(int code, float scale) noexcept {
    return static_cast<float>(code) * scale;
}

[[nodiscard]] STRIX_KV4_FI float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return detail::bits_to_f32(static_cast<std::uint32_t>(bits) << 16U);
}

[[nodiscard]] STRIX_KV4_FI std::uint16_t f32_to_bf16_bits(float x) noexcept {
    const std::uint32_t u = detail::f32_to_bits(x);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    const std::uint32_t bias = 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>((u + bias) >> 16U);
}

// ---- Device-ready per-group encode / decode / dot / axpy ----

// Encodes one group of GroupSize FP32 values into GroupSize/2 packed bytes + 1 FP16 scale.
template <unsigned GroupSize = kDefaultGroupSize>
STRIX_KV4_FI unsigned encode_group(const float* src, std::uint8_t* dst_codes, std::uint16_t& dst_scale_bits) noexcept {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    unsigned flags = flag_ok;
    float amax = 0.0F;
    for (unsigned i = 0U; i < GroupSize; ++i) {
        const float v = src[i];
        if (!detail::is_finite(v)) {
            flags |= flag_nonfinite;
            continue;
        }
        const float a = detail::abs_f32(v);
        if (a > amax) amax = a;
    }
    dst_scale_bits = scale_to_f16(amax, flags);
    const float scale = scale_from_f16(dst_scale_bits);
    for (unsigned j = 0U; j < GroupSize / 2U; ++j) {
        const int lo = quantize_code(src[2U * j], scale);
        const int hi = quantize_code(src[2U * j + 1U], scale);
        dst_codes[j] = pack_pair(lo, hi);
    }
    return flags;
}

// Decodes one group of GroupSize/2 packed bytes + 1 FP16 scale into GroupSize FP32 values.
template <unsigned GroupSize = kDefaultGroupSize>
STRIX_KV4_FI void decode_group(const std::uint8_t* src_codes, std::uint16_t src_scale_bits, float* dst) noexcept {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    const float scale = scale_from_f16(src_scale_bits);
    for (unsigned j = 0U; j < GroupSize / 2U; ++j) {
        const std::uint8_t byte = src_codes[j];
        dst[2U * j] = dequantize_code(unpack_lo(byte), scale);
        dst[2U * j + 1U] = dequantize_code(unpack_hi(byte), scale);
    }
}

// Quantized Q * K dot product over one group (single scale multiply per group).
template <unsigned GroupSize = kDefaultGroupSize>
[[nodiscard]] STRIX_KV4_FI float dot_group(const float* query, const std::uint8_t* key_codes,
                                           std::uint16_t key_scale_bits) noexcept {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    const float scale = scale_from_f16(key_scale_bits);
    if (scale == 0.0F) return 0.0F;
    float acc = 0.0F;
    for (unsigned j = 0U; j < GroupSize / 2U; ++j) {
        const std::uint8_t byte = key_codes[j];
        acc += query[2U * j] * static_cast<float>(unpack_lo(byte));
        acc += query[2U * j + 1U] * static_cast<float>(unpack_hi(byte));
    }
    return acc * scale;
}

// Quantized P * V weighted accumulation over one group: dst_accum[i] += weight * decode(val[i]).
template <unsigned GroupSize = kDefaultGroupSize>
STRIX_KV4_FI void axpy_group(float weight, const std::uint8_t* val_codes, std::uint16_t val_scale_bits,
                             float* dst_accum) noexcept {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    const float ws = weight * scale_from_f16(val_scale_bits);
    if (ws == 0.0F) return;
    for (unsigned j = 0U; j < GroupSize / 2U; ++j) {
        const std::uint8_t byte = val_codes[j];
        dst_accum[2U * j] += ws * static_cast<float>(unpack_lo(byte));
        dst_accum[2U * j + 1U] += ws * static_cast<float>(unpack_hi(byte));
    }
}

// ---- Host reference row helpers (FP32 and BF16) ----

template <unsigned GroupSize = kDefaultGroupSize>
[[nodiscard]] inline unsigned encode_row(std::span<const float> src, std::span<std::uint8_t> dst_codes,
                                         std::span<std::uint16_t> dst_scales) {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if (src.size() % GroupSize != 0U)
        throw std::invalid_argument("kv4::encode_row: length must be a multiple of GroupSize");
    const std::size_t groups = src.size() / GroupSize;
    if (dst_codes.size() < code_bytes(src.size()) || dst_scales.size() < groups)
        throw std::invalid_argument("kv4::encode_row: destination buffer too small");
    unsigned flags = flag_ok;
    for (std::size_t g = 0U; g < groups; ++g) {
        flags |= encode_group<GroupSize>(src.data() + g * GroupSize,
                                         dst_codes.data() + g * (GroupSize / 2U),
                                         dst_scales[g]);
    }
    return flags;
}

template <unsigned GroupSize = kDefaultGroupSize>
inline void decode_row(std::span<const std::uint8_t> src_codes, std::span<const std::uint16_t> src_scales,
                       std::span<float> dst) {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if (dst.size() % GroupSize != 0U)
        throw std::invalid_argument("kv4::decode_row: length must be a multiple of GroupSize");
    const std::size_t groups = dst.size() / GroupSize;
    if (src_codes.size() < code_bytes(dst.size()) || src_scales.size() < groups)
        throw std::invalid_argument("kv4::decode_row: source buffer too small");
    for (std::size_t g = 0U; g < groups; ++g) {
        decode_group<GroupSize>(src_codes.data() + g * (GroupSize / 2U),
                                src_scales[g],
                                dst.data() + g * GroupSize);
    }
}

template <unsigned GroupSize = kDefaultGroupSize>
[[nodiscard]] inline unsigned encode_bf16_row(std::span<const std::uint16_t> src_bf16,
                                              std::span<std::uint8_t> dst_codes,
                                              std::span<std::uint16_t> dst_scales) {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if (src_bf16.size() % GroupSize != 0U)
        throw std::invalid_argument("kv4::encode_bf16_row: length must be a multiple of GroupSize");
    const std::size_t groups = src_bf16.size() / GroupSize;
    if (dst_codes.size() < code_bytes(src_bf16.size()) || dst_scales.size() < groups)
        throw std::invalid_argument("kv4::encode_bf16_row: destination buffer too small");
    unsigned flags = flag_ok;
    float tmp[GroupSize];
    for (std::size_t g = 0U; g < groups; ++g) {
        for (unsigned i = 0U; i < GroupSize; ++i)
            tmp[i] = bf16_bits_to_f32(src_bf16[g * GroupSize + i]);
        flags |= encode_group<GroupSize>(tmp, dst_codes.data() + g * (GroupSize / 2U), dst_scales[g]);
    }
    return flags;
}

template <unsigned GroupSize = kDefaultGroupSize>
inline void decode_bf16_row(std::span<const std::uint8_t> src_codes, std::span<const std::uint16_t> src_scales,
                            std::span<std::uint16_t> dst_bf16) {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if (dst_bf16.size() % GroupSize != 0U)
        throw std::invalid_argument("kv4::decode_bf16_row: length must be a multiple of GroupSize");
    const std::size_t groups = dst_bf16.size() / GroupSize;
    if (src_codes.size() < code_bytes(dst_bf16.size()) || src_scales.size() < groups)
        throw std::invalid_argument("kv4::decode_bf16_row: source buffer too small");
    float tmp[GroupSize];
    for (std::size_t g = 0U; g < groups; ++g) {
        decode_group<GroupSize>(src_codes.data() + g * (GroupSize / 2U), src_scales[g], tmp);
        for (unsigned i = 0U; i < GroupSize; ++i)
            dst_bf16[g * GroupSize + i] = f32_to_bf16_bits(tmp[i]);
    }
}

template <unsigned GroupSize = kDefaultGroupSize>
[[nodiscard]] inline float dot_row(std::span<const float> query, std::span<const std::uint8_t> key_codes,
                                   std::span<const std::uint16_t> key_scales) {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if (query.size() % GroupSize != 0U)
        throw std::invalid_argument("kv4::dot_row: length must be a multiple of GroupSize");
    const std::size_t groups = query.size() / GroupSize;
    if (key_codes.size() < code_bytes(query.size()) || key_scales.size() < groups)
        throw std::invalid_argument("kv4::dot_row: key buffer too small");
    float sum = 0.0F;
    for (std::size_t g = 0U; g < groups; ++g) {
        sum += dot_group<GroupSize>(query.data() + g * GroupSize,
                                    key_codes.data() + g * (GroupSize / 2U),
                                    key_scales[g]);
    }
    return sum;
}

template <unsigned GroupSize = kDefaultGroupSize>
inline void accumulate_v_row(float weight, std::span<const std::uint8_t> val_codes,
                             std::span<const std::uint16_t> val_scales, std::span<float> accum) {
    static_assert(valid_group_size(GroupSize), "KV4 group size must be 32 or 64");
    if (accum.size() % GroupSize != 0U)
        throw std::invalid_argument("kv4::accumulate_v_row: length must be a multiple of GroupSize");
    const std::size_t groups = accum.size() / GroupSize;
    if (val_codes.size() < code_bytes(accum.size()) || val_scales.size() < groups)
        throw std::invalid_argument("kv4::accumulate_v_row: value buffer too small");
    for (std::size_t g = 0U; g < groups; ++g) {
        axpy_group<GroupSize>(weight,
                              val_codes.data() + g * (GroupSize / 2U),
                              val_scales[g],
                              accum.data() + g * GroupSize);
    }
}

// ---- Strictly opt-in policy (`--profile turbo --kv-cache kv4`, never a tier default) ----

enum class Mode : std::uint8_t { off = 0, kv4_g32 = 1, kv4_g64 = 2 };

[[nodiscard]] constexpr unsigned mode_group_size(Mode m) noexcept {
    return m == Mode::kv4_g64 ? kAltGroupSize : m == Mode::kv4_g32 ? kDefaultGroupSize : 0U;
}

[[nodiscard]] constexpr std::string_view mode_identity(Mode m) noexcept {
    switch (m) {
        case Mode::kv4_g32: return identity<kDefaultGroupSize>();
        case Mode::kv4_g64: return identity<kAltGroupSize>();
        case Mode::off: return "off";
    }
    return "off";
}

[[nodiscard]] constexpr std::optional<Mode> parse_opt_in(std::string_view word) noexcept {
    if (word.empty() || word == "off" || word == "native") return Mode::off;
    if (word == kCliWord || word == kCliWordG32) return Mode::kv4_g32;
    if (word == kCliWordG64) return Mode::kv4_g64;
    return std::nullopt;
}

// True only when `--profile turbo` is active AND the caller explicitly opted into KV4.
[[nodiscard]] constexpr bool admits(profile::Name tier, bool explicit_opt_in) noexcept {
    return tier == profile::Name::turbo && explicit_opt_in;
}

struct OptInDecision {
    Mode mode = Mode::off;
    bool explicit_opt_in = false;
    bool refused = false;
    std::string_view reason{};
};

// Resolves an opt-in KV4 request without ever changing exact, fast, quality, or default turbo behavior.
[[nodiscard]] constexpr OptInDecision resolve_opt_in(profile::Name tier,
                                                     std::optional<Mode> explicit_request = std::nullopt) noexcept {
    if (!explicit_request || *explicit_request == Mode::off) {
        return {Mode::off, false, false, "kv4 is opt-in only (tier defaults unchanged)"};
    }
    if (tier == profile::Name::standard || tier == profile::Name::quality) {
        return {Mode::off, false, true, "refused: exact/quality tier requires native KV"};
    }
    if (tier != profile::Name::turbo) {
        return {Mode::off, false, true, "refused: kv4 opt-in requires --profile turbo until GPU gate v2 passes"};
    }
    return {*explicit_request, true, false, "explicit turbo opt-in"};
}

// Consumes `--kv-cache VALUE` or `--kv-cache=VALUE` from argv[i]. Returns false for unrelated arguments.
// Throws std::invalid_argument on missing/unknown value or duplicate setting.
inline bool take_cli_opt_in(int argc, const char* const* argv, int& i, std::optional<Mode>& out) {
    const std::string_view arg(argv[i]);
    std::string_view value;
    if (arg == kCliFlag) {
        if (i + 1 >= argc)
            throw std::invalid_argument("--kv-cache requires a value (native|off|kv4|kv4-g32|kv4-g64)");
        value = argv[++i];
    } else if (arg.starts_with("--kv-cache=")) {
        value = arg.substr(kCliFlag.size() + 1U);
    } else {
        return false;
    }
    if (out.has_value())
        throw std::invalid_argument("--kv-cache: KV cache opt-in is already set");
    const auto parsed = parse_opt_in(value);
    if (!parsed)
        throw std::invalid_argument("--kv-cache expects native|off|kv4|kv4-g32|kv4-g64 (got '" +
                                    std::string(value) + "')");
    out = *parsed;
    return true;
}

}  // namespace strix::core::kv4

#undef STRIX_KV4_HD
#undef STRIX_KV4_FI
#undef STRIX_KV4_COPY
