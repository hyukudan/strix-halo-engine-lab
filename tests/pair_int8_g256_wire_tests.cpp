// Host unit tests for strix/pair/int8_g256_wire.hpp:
// - layout parity with dist::int8_g256_floats for multiples of 256
// - tail handling (arbitrary n not divisible by 256 or 4) and odd-group zero padding
// - round-trip accuracy and min-scale floor (0x1p-24F)
// - place_ref geometry across two ranks, offsets, and row pitches
// - STRIX_TP2_WIRE_INT8 exact env flag + turbo default behavior
#include "strix/pair/int8_g256_wire.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
}  // namespace

int main() {
    namespace w = strix::pair::int8_g256_wire;

    // Geometry parity with dist::int8_g256_floats(elems) = elems / 4 + (elems / 256 + 1) / 2.
    check(w::groups(0U) == 0U && w::wire_words(0U) == 0U && w::wire_bytes(0U) == 0U, "zero elems");
    for (const std::size_t n : {256U, 512U, 768U, 1024U, 1536U, 4096U}) {
        const std::size_t legacy = n / 4U + (n / 256U + 1U) / 2U;
        check(w::wire_words(n) == legacy, "matches legacy int8_g256_floats");
        check(w::wire_bytes(n) == legacy * 4U, "wire bytes = wire words * 4");
    }
    check(w::groups(1U) == 1U && w::wire_words(1U) == 65U, "tail n=1 rounds up to 1 group");
    check(w::groups(257U) == 2U && w::wire_words(257U) == 129U, "tail n=257 rounds up to 2 groups");
    check(w::groups(513U) == 3U && w::wire_words(513U) == 194U, "odd groups=3 pads scale word");

    // Odd group count pads trailing half with zero; round-trip error bounded by max / 127.
    {
        constexpr std::size_t n = 300U;  // 2 groups (even) and test 513 (3 groups, odd)
        std::vector<float> src(n);
        for (std::size_t i = 0; i < n; ++i) src[i] = std::sin(static_cast<float>(i) * 0.13F) * (i < 256U ? 4.0F : 0.5F);
        std::vector<std::uint32_t> wire(w::wire_words(n), 0xDEADBEEFU);
        w::pack_ref(src.data(), n, wire.data());
        const std::size_t g = w::groups(n);
        float max_err_g0 = 0.0F, max_err_g1 = 0.0F;
        for (std::size_t i = 0; i < n; ++i) {
            const float err = std::fabs(w::decode_at_ref(wire.data(), g, i) - src[i]);
            if (i < 256U) max_err_g0 = std::fmax(max_err_g0, err);
            else max_err_g1 = std::fmax(max_err_g1, err);
        }
        check(max_err_g0 < 0.04F && max_err_g1 < 0.01F, "per-group scale bounds round-trip error");

        std::vector<float> odd_src(513U, 0.0F);
        odd_src[512U] = 1.0F;
        std::vector<std::uint32_t> odd_wire(w::wire_words(odd_src.size()), 0xFFFFFFFFU);
        w::pack_ref(odd_src.data(), odd_src.size(), odd_wire.data());
        const auto* scales = reinterpret_cast<const std::uint16_t*>(odd_wire.data() + w::scale_offset_words(3U));
        check(scales[3U] == 0U, "odd group count zeroes padding scale half");
        check(std::fabs(w::decode_at_ref(odd_wire.data(), 3U, 512U) - 1.0F) < 0.01F, "tail element decodes accurately");
    }

    // All-zero group keeps min scale floor (no division by zero / NaN).
    {
        std::vector<float> zeros(256U, 0.0F);
        std::vector<std::uint32_t> wire(w::wire_words(zeros.size()), 0U);
        w::pack_ref(zeros.data(), zeros.size(), wire.data());
        bool ok = true;
        for (std::size_t i = 0; i < zeros.size(); ++i) ok = ok && w::decode_at_ref(wire.data(), 1U, i) == 0.0F;
        check(ok, "all-zero group decodes to exact zeros");
    }

    // place_ref geometry across 2 ranks, non-zero offset, pitch > count, rows = 2.
    {
        constexpr std::size_t slot_elems = 10U, at = 1U, pitch = 4U, count = 3U, cols = 6U;
        constexpr std::uint32_t rows = 2U;
        const std::size_t g = w::groups(slot_elems);
        const std::size_t sw = w::wire_words(slot_elems);
        std::vector<std::uint32_t> wire(2U * sw, 0U);
        for (std::size_t q = 0; q < 2U; ++q) {
            std::vector<float> rank_src(slot_elems, 0.0F);
            for (std::uint32_t r = 0; r < rows; ++r)
                for (std::size_t j = 0; j < count; ++j)
                    rank_src[at + r * pitch + j] = static_cast<float>(100U * q + 10U * r + j);
            w::pack_ref(rank_src.data(), slot_elems, wire.data() + q * sw);
        }
        std::vector<float> full(rows * cols, -1.0F);
        w::place_ref(wire.data(), sw, g, at, pitch, count, rows, full.data(), cols);
        float max_err = 0.0F;
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c) {
                const std::size_t q = c / count, j = c % count;
                const float want = static_cast<float>(100U * q + 10U * r + j);
                max_err = std::fmax(max_err, std::fabs(full[r * cols + c] - want));
            }
        check(max_err < 1.0F, "place_ref places both ranks accurately");
    }

    // Env knob semantics: unset/empty follows turbo default; explicit "1"/"0" overrides.
    set_env("STRIX_TP2_WIRE_INT8", nullptr);
    check(!w::int8_wire_enabled(false), "unset env + non-turbo => off");
    check(w::int8_wire_enabled(true), "unset env + turbo => on");
    set_env("STRIX_TP2_WIRE_INT8", "1");
    check(w::int8_wire_enabled(false), "STRIX_TP2_WIRE_INT8=1 enables outside turbo");
    set_env("STRIX_TP2_WIRE_INT8", "0");
    check(!w::int8_wire_enabled(true), "STRIX_TP2_WIRE_INT8=0 disables inside turbo");
    set_env("STRIX_TP2_WIRE_INT8", "1extra");
    check(!w::int8_wire_enabled(false), "exact match rejects non-exact value");

    static_assert(w::groups(768U) == 3U && w::wire_bytes(768U) == 776U);
    static_assert(w::resolve_decode_wire(w::WireFormat::bf16, 768U, 768U) == w::WireFormat::bf16);
    static_assert(w::resolve_decode_wire(w::WireFormat::int8_g256, 768U, 768U) == w::WireFormat::int8_g256);
    // [R, hidden] AllReduce sum verification including latent-only and fused joins:
    // - exact byte budget (R=1: 257 KiB, R=8: 2.01 MiB, 6.9x smaller than BF16 E0)
    // - 16B slot alignment for both rank 0 and rank 1 slots in [2][aligned_slot_words]
    // - round-trip accuracy, rank-order bitwise determinism, and zero out-of-bounds write overflow
    for (const std::size_t hidden : {768U, 3072U, 3840U, 2688U, 333U}) {
        for (const std::uint32_t R : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 16U, 32U, 64U}) {
            const std::size_t n = w::rows_elems(R, hidden);
            const std::size_t w_bytes = w::wire_bytes(n);
            const std::size_t slot_words = w::aligned_slot_words(n);
            const std::size_t slot_bytes = w::aligned_slot_bytes(n);
            check((slot_bytes % 16U) == 0U && slot_bytes >= w_bytes && slot_bytes < w_bytes + 16U,
                  "aligned_slot_bytes is minimal 16B-aligned stride >= wire_bytes");

            if (hidden == 3072U) {
                const std::uint64_t total_85 =
                    84ULL * w_bytes + 8ULL * R + 2ULL * R * 16ULL * 98ULL;  // 84 AR + 8B/row argmax + i8_bf16 Engram
                const std::uint64_t bf16_e0 = std::uint64_t{R} * 1812488ULL;
                const double ratio = static_cast<double>(bf16_e0) / static_cast<double>(total_85);
                check(ratio > 6.85 && ratio < 6.95, "85-join int8_g256 payload is ~6.9x smaller than BF16 E0");
                if (R == 1U) {
                    check(w_bytes == 3096U && slot_bytes == 3104U && total_85 == 263208ULL,
                          "R=1 hidden=3072 exact wire budget (257.0 KiB total, 3104B 16B-aligned slot)");
                }
                if (R == 8U) {
                    check(w_bytes == 24768U && slot_bytes == 24768U && total_85 == 2105664ULL,
                          "R=8 hidden=3072 exact wire budget (2.01 MiB total, 24768B 16B-aligned slot)");
                }
            }

            // Build rank 0 and rank 1 partials with diverse per-group amplitudes.
            std::vector<float> a(n), b(n);
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t g = i / w::kGroupElems;
                const float amp_a = 0.25F + static_cast<float>((g * 7U + R) % 13U) * 0.5F;
                const float amp_b = 0.20F + static_cast<float>((g * 11U + R * 3U) % 9U) * 0.6F;
                a[i] = std::sin(static_cast<float>(i) * 0.17F + static_cast<float>(R)) * amp_a;
                b[i] = std::cos(static_cast<float>(i) * 0.23F - static_cast<float>(R)) * amp_b;
            }

            // Allocate 16B-aligned [2][slot_words] exchange buffer with trailing canary words.
            constexpr std::uint32_t kWireCanary = 0xA55A5AA5U;
            struct alignas(16) AlignedWord {
                std::uint32_t v[4];
            };
            const std::size_t total_words = 2U * slot_words + 4U;
            std::vector<AlignedWord> raw_wire((total_words + 3U) / 4U);
            auto* wire = reinterpret_cast<std::uint32_t*>(raw_wire.data());
            for (std::size_t i = 0; i < total_words; ++i) wire[i] = kWireCanary;
            std::uint32_t* slot0 = wire;
            std::uint32_t* slot1 = wire + slot_words;
            check((reinterpret_cast<std::uintptr_t>(slot0) & 15U) == 0U &&
                      (reinterpret_cast<std::uintptr_t>(slot1) & 15U) == 0U,
                  "both rank 0 and rank 1 wire slots are 16B aligned");

            w::pack_ref(a.data(), n, slot0);
            w::pack_ref(b.data(), n, slot1);
            // Zero overflow into trailing canary words after slot 1.
            for (std::size_t c = 0; c < 4U; ++c) {
                check(wire[2U * slot_words + c] == kWireCanary, "pack_ref does not overflow past slot 1");
            }

            // Sum in canonical (slot0, slot1) order AND verify commutativity with (slot1, slot0) + canary guard.
            constexpr float kOutCanary = -987654.25F;
            std::vector<float> out01(n + 8U, kOutCanary);
            std::vector<float> out10(n + 8U, kOutCanary);
            w::sum_ref(slot0, slot1, n, out01.data());
            w::sum_ref(slot1, slot0, n, out10.data());

            bool canary_ok = true;
            for (std::size_t c = 0; c < 8U; ++c) {
                canary_ok = canary_ok && out01[n + c] == kOutCanary && out10[n + c] == kOutCanary;
            }
            check(canary_ok, "sum_ref has zero out-of-bounds write overflow");
            check(std::memcmp(out01.data(), out10.data(), n * sizeof(float)) == 0,
                  "sum_ref is bitwise deterministic across rank order");

            double sq_err = 0.0, sq_ref = 0.0;
            bool all_finite = true;
            for (std::size_t i = 0; i < n; ++i) {
                const float ref = a[i] + b[i];
                const float got = out01[i];
                all_finite = all_finite && std::isfinite(got);
                const double d = static_cast<double>(got) - static_cast<double>(ref);
                sq_err += d * d;
                sq_ref += static_cast<double>(ref) * static_cast<double>(ref);
            }
            const double rel_rms = std::sqrt(sq_err / (sq_ref + 1e-12));
            check(all_finite, "sum_ref outputs are all finite");
            check(rel_rms < 0.015, "sum_ref relative RMS error < 1.5% across tested row counts");
        }
    }

    // Overflow & extreme-scale hardening: huge outliers, +/-FLT_MAX, +/-Inf, zeros, subnormals -> 0 NaN, 0 Inf scales.
    {
        constexpr std::size_t n = 512U;
        std::vector<float> extreme_a(n, 0.0F), extreme_b(n, 0.0F);
        extreme_a[0] = 1e9F;                                      // exceeds 65504 * 127 (~8.32e6)
        extreme_a[1] = -1e9F;
        extreme_a[2] = std::numeric_limits<float>::max();
        extreme_a[3] = std::numeric_limits<float>::infinity();
        extreme_a[256] = 1e-10F;                                  // tiny subnormal group
        extreme_b[0] = -8.0e6F;
        extreme_b[1] = 8.0e6F;
        extreme_b[256] = -1e-10F;
        extreme_b[257] = w::kMinScale;

        const std::size_t sw = w::aligned_slot_words(n);
        std::vector<std::uint32_t> wire(2U * sw, 0U);
        w::pack_ref(extreme_a.data(), n, wire.data());
        w::pack_ref(extreme_b.data(), n, wire.data() + sw);

        // Verify no scale encoded as +Inf (0x7C00) or NaN (> 0x7C00).
        const auto* sa = reinterpret_cast<const std::uint16_t*>(wire.data() + w::scale_offset_words(w::groups(n)));
        const auto* sb = reinterpret_cast<const std::uint16_t*>(wire.data() + sw + w::scale_offset_words(w::groups(n)));
        for (std::size_t g = 0; g < w::groups(n); ++g) {
            check((sa[g] & 0x7FFFU) <= 0x7BFFU && (sb[g] & 0x7FFFU) <= 0x7BFFU,
                  "clamped FP16 scale never overflows to Inf or NaN");
        }
        std::vector<float> sum_out(n, 0.0F);
        w::sum_ref(wire.data(), wire.data() + sw, n, sum_out.data());
        bool finite_ok = true;
        for (std::size_t i = 0; i < n; ++i) finite_ok = finite_ok && std::isfinite(sum_out[i]);
        check(finite_ok, "sum_ref produces zero NaN and zero Inf on extreme/outlier inputs");
    }

    // Shared compact decode wire policy (STRIX_TP2_DECODE_COMPACT_WIRE) & symmetric negotiation.
    {
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", nullptr);
        check(w::decode_compact_wire_mode() == w::WireFormat::fp32, "unset decode compact wire => fp32");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "");
        check(w::decode_compact_wire_mode() == w::WireFormat::fp32, "empty decode compact wire => fp32");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "fp32");
        check(w::decode_compact_wire_mode() == w::WireFormat::fp32, "fp32 decode compact wire");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "f32");
        check(w::decode_compact_wire_mode() == w::WireFormat::fp32, "f32 alias decode compact wire");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "bf16");
        check(w::decode_compact_wire_mode() == w::WireFormat::bf16, "bf16 decode compact wire");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "int8");
        check(w::decode_compact_wire_mode() == w::WireFormat::int8_g256, "int8 decode compact wire");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "int8_g256");
        check(w::decode_compact_wire_mode() == w::WireFormat::int8_g256, "int8_g256 alias decode compact wire");
        bool threw = false;
        try {
            (void)w::parse_decode_compact_wire("fp8");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "invalid decode compact wire value throws invalid_argument");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", nullptr);

        // Symmetric 2-bit handshake negotiation: fp32 wins against any peer, (bf16, int8) -> bf16.
        check(w::negotiate_decode_compact_wire(w::WireFormat::fp32, w::WireFormat::int8_g256) == w::WireFormat::fp32,
              "negotiate(fp32, int8) => fp32");
        check(w::negotiate_decode_compact_wire(w::WireFormat::int8_g256, w::WireFormat::fp32) == w::WireFormat::fp32,
              "negotiate(int8, fp32) => fp32");
        check(w::negotiate_decode_compact_wire(w::WireFormat::bf16, w::WireFormat::int8_g256) == w::WireFormat::bf16,
              "negotiate(bf16, int8) => bf16");
        check(w::negotiate_decode_compact_wire(w::WireFormat::int8_g256, w::WireFormat::bf16) == w::WireFormat::bf16,
              "negotiate(int8, bf16) => bf16");
        check(w::negotiate_decode_compact_wire(w::WireFormat::bf16, w::WireFormat::bf16) == w::WireFormat::bf16,
              "negotiate(bf16, bf16) => bf16");
        check(w::negotiate_decode_compact_wire(w::WireFormat::int8_g256, w::WireFormat::int8_g256) == w::WireFormat::int8_g256,
              "negotiate(int8, int8) => int8");
        check(w::decode_decode_compact_wire(3U) == w::WireFormat::fp32, "unknown 2-bit wire code falls back to fp32");

        // Alignment & exact Muse-Glimmer DF_B=16 (16 x 6656) wire sizes.
        constexpr std::size_t muse_df16 = 16U * 6656U;
        check(w::resolve_aligned_wire(w::WireFormat::bf16, muse_df16) == w::WireFormat::bf16,
              "Muse DF_B=16 aligns for bf16");
        check(w::resolve_aligned_wire(w::WireFormat::int8_g256, muse_df16) == w::WireFormat::int8_g256,
              "Muse DF_B=16 aligns for int8_g256");
        check(w::wire_floats(w::WireFormat::bf16, muse_df16) == 53248U,
              "Muse DF_B=16 bf16 wire floats = 53248 (212992 B)");
        check(w::wire_floats(w::WireFormat::int8_g256, muse_df16) == 26832U,
              "Muse DF_B=16 int8_g256 wire floats = 26832 (107328 B)");
        check(w::resolve_aligned_wire(w::WireFormat::bf16, 3328U) == w::WireFormat::fp32,
              "unaligned 3328 elems falls back from bf16 to fp32");

        // Caller-specified BF16 baseline default (for runners whose existing decode wire is BF16)
        // and host-framed decode wire resolution + byte budget verification.
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", nullptr);
        check(w::decode_compact_wire_mode(w::WireFormat::bf16) == w::WireFormat::bf16,
              "unset decode compact wire with bf16 default => bf16");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "");
        check(w::decode_compact_wire_mode(w::WireFormat::bf16) == w::WireFormat::bf16,
              "empty decode compact wire with bf16 default => bf16");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "int8");
        check(w::decode_compact_wire_mode(w::WireFormat::bf16) == w::WireFormat::int8_g256,
              "int8 overrides bf16 default");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", "fp32");
        check(w::decode_compact_wire_mode(w::WireFormat::bf16) == w::WireFormat::fp32,
              "fp32 overrides bf16 default");
        set_env("STRIX_TP2_DECODE_COMPACT_WIRE", nullptr);

        // resolve_decode_wire + wire_payload_bytes across aligned, unaligned, and small payloads.
        check(w::resolve_decode_wire(w::WireFormat::int8_g256, 512U) == w::WireFormat::fp32,
              "resolve_decode_wire < 1024 stays fp32");
        check(w::resolve_decode_wire(w::WireFormat::int8_g256, 1500U) == w::WireFormat::bf16,
              "resolve_decode_wire unaligned >= 1024 downgrades int8 to bf16");
        check(w::resolve_decode_wire(w::WireFormat::int8_g256, 5632U) == w::WireFormat::int8_g256,
              "resolve_decode_wire 5632 aligns for int8_g256");
        check(w::resolve_decode_wire(w::WireFormat::int8_g256, 7168U) == w::WireFormat::int8_g256,
              "resolve_decode_wire 7168 aligns for int8_g256");
        check(w::resolve_decode_wire(w::WireFormat::bf16, 5632U) == w::WireFormat::bf16,
              "resolve_decode_wire 5632 bf16");
        check(w::resolve_decode_wire(w::WireFormat::fp32, 5632U) == w::WireFormat::fp32,
              "resolve_decode_wire 5632 fp32");

        // Exact 92-layer hybrid TP2+EP2 decode wire budget (56x 5632 + 36x 7168):
        // BF16: 1,146,880 B/tok/dir -> INT8_G256: 577,920 B/tok/dir (-49.61%).
        constexpr std::size_t kAttnElems = 5632U;
        constexpr std::size_t kFusedMoeElems = 1536U + 5632U;
        const std::size_t bf16_tok = 56U * w::wire_payload_bytes(w::WireFormat::bf16, kAttnElems) +
                                     36U * w::wire_payload_bytes(w::WireFormat::bf16, kFusedMoeElems);
        const std::size_t int8_tok = 56U * w::wire_payload_bytes(w::WireFormat::int8_g256, kAttnElems) +
                                     36U * w::wire_payload_bytes(w::WireFormat::int8_g256, kFusedMoeElems);
        check(bf16_tok == 1146880U, "92L BF16 decode wire = 1,146,880 B/tok/dir");
        check(int8_tok == 577920U, "92L INT8_G256 decode wire = 577,920 B/tok/dir");
        check((w::wire_payload_bytes(w::WireFormat::int8_g256, kAttnElems) % sizeof(std::uint16_t)) == 0U &&
                  (w::wire_payload_bytes(w::WireFormat::int8_g256, kFusedMoeElems) % sizeof(std::uint16_t)) == 0U,
              "INT8_G256 decode wire payload bytes are exact uint16_t multiples");

        // Bitwise rank-order commutativity and accuracy for 5632 and fused 7168 decode exchanges.
        for (const std::size_t elems : {kAttnElems, kFusedMoeElems}) {
            std::vector<float> r0(elems), r1(elems);
            for (std::size_t i = 0; i < elems; ++i) {
                const float scale = (i < 1536U) ? 0.75F : 1.5F;
                r0[i] = std::sin(static_cast<float>(i) * 0.071F) * scale;
                r1[i] = std::cos(static_cast<float>(i) * 0.113F) * scale;
            }
            std::vector<std::uint32_t> w0(w::wire_words(elems), 0U), w1(w::wire_words(elems), 0U);
            w::pack_ref(r0.data(), elems, w0.data());
            w::pack_ref(r1.data(), elems, w1.data());
            std::vector<float> s01(elems, 0.0F), s10(elems, 0.0F);
            w::sum_ref(w0.data(), w1.data(), elems, s01.data());
            w::sum_ref(w1.data(), w0.data(), elems, s10.data());
            check(std::memcmp(s01.data(), s10.data(), elems * sizeof(float)) == 0,
                  "decode INT8_G256 sum_ref is bitwise identical across rank 0 and rank 1");
            double sq_err = 0.0, sq_ref = 0.0;
            for (std::size_t i = 0; i < elems; ++i) {
                const double ref = static_cast<double>(r0[i]) + static_cast<double>(r1[i]);
                const double diff = static_cast<double>(s01[i]) - ref;
                sq_err += diff * diff;
                sq_ref += ref * ref;
            }
            check(std::sqrt(sq_err / (sq_ref + 1e-12)) < 0.01,
                  "decode INT8_G256 round-trip RMS error < 1% on 5632/7168");
        }
    }

    if (failures != 0) return 1;
    std::printf("pair int8_g256 wire tests: PASS\n");
    return 0;
}
