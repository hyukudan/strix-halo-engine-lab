// TURBO+ onfly INT4 g64: converter bit-exactness against an independent scalar reference, tile layout, resolver
// (CLI and server resolve one request through one function), cache identity and the q6p::iu4 registry.
#include "../apps/qwen_effective_config.hpp"
#include "core/iu4_onfly.hpp"
#include "core/weight_decode.hpp"
#include "strix/qwen_onfly_i4.hpp"
#include "strix/q6p_registry.hpp"

#include <cmath>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <optional>
#include <stdexcept>
#include <utility>

using namespace strix;
namespace {
struct ScopedEnvironment {
    const char* name;
    std::optional<std::string> old;
    ScopedEnvironment(const char* key, const char* value) : name(key) {
        if (const char* previous = envcfg::text(name)) old = previous;
        set(value);
    }
    void set(const char* value) const {
#ifdef _WIN32
        if (_putenv_s(name, value ? value : "") != 0) throw std::runtime_error("test environment update failed");
#else
        if ((value ? setenv(name, value, 1) : unsetenv(name)) != 0) throw std::runtime_error("test environment update failed");
#endif
    }
    ~ScopedEnvironment() { set(old ? old->c_str() : nullptr); }
};
int failures = 0;
void expect(bool ok, const char* message) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}
std::uint32_t lcg(std::uint32_t& s) { s = s * 1664525U + 1013904223U; return s >> 8U; }

// Oracle: nearest binary16 by exhaustive search over the finite values (ties to the even mantissa).
std::uint16_t oracle_f16(float f) {
    std::uint16_t best = 0;
    double best_err = 1e300;
    for (std::uint32_t h = 0; h < 0x7c00U; ++h) {
        const double v = core::onfly::f16_bits_to_f32(static_cast<std::uint16_t>(h));
        const double err = std::fabs(v - static_cast<double>(f));
        if (err < best_err || (err == best_err && !(h & 1U))) { best_err = err; best = static_cast<std::uint16_t>(h); }
    }
    return best;
}
int clamp_rne(float x, int lo) {  // independent round-half-even
    const double fl = std::floor(static_cast<double>(x));
    const double fr = static_cast<double>(x) - fl;
    int q = static_cast<int>(fl);
    if (fr > 0.5 || (fr == 0.5 && (q & 1))) ++q;
    return q < lo ? lo : (q > 7 ? 7 : q);
}
// Synthetic packed Q8_0 with per-block scales, using the Qwen4 input widths
// and a partial output tile. Measure dense output error against the Q8_0 rows.
void decode_iu4_fixture(std::size_t k) {
    constexpr std::size_t outputs = 65;
    constexpr unsigned activation_rows = 8;
    const auto row_bytes = core::onfly::q8_row_bytes(k);
    std::vector<std::uint8_t> source(outputs * row_bytes);
    std::uint32_t seed = 41;
    for (std::size_t block = 0; block < source.size(); block += 34) {
        const auto scale = core::onfly::f32_to_f16_bits(0x1p-12f * static_cast<float>(1U + lcg(seed) % 17U));
        source[block] = static_cast<std::uint8_t>(scale);
        source[block + 1U] = static_cast<std::uint8_t>(scale >> 8U);
        for (std::size_t j = 0; j < 32U; ++j)
            source[block + 2U + j] = static_cast<std::uint8_t>(static_cast<int>(lcg(seed) % 255U) - 127);
    }
    const auto copy = core::onfly::convert_q8_0_host(source.data(), outputs, k, onfly_i4::kScaleMse);
    const auto padded = core::onfly::padded_outputs(outputs);
    std::vector<float> activations(activation_rows * k);
    for (auto& x : activations) x = 0x1p-7f * static_cast<float>(static_cast<int>(lcg(seed) % 255U) - 127);
    double ref_energy = 0.0, error_energy = 0.0, wrong_sign_energy = 0.0;
    for (unsigned row = 0; row < activation_rows; ++row) {
        for (std::size_t c = 0; c < outputs; ++c) {
            double reference = 0.0, projected = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                const auto* block = source.data() + c * row_bytes + j / 32U * 34U;
                const auto scale = core::onfly::f16_bits_to_f32(static_cast<std::uint16_t>(block[0] | block[1] << 8U));
                const auto byte = ((j / 16U * (padded / 16U) + c / 16U) * 16U + c % 16U) * 8U + (j % 16U) / 2U;
                const auto four = static_cast<int>((copy.packed[byte] >> (j % 2U * 4U)) & 15U);
                const auto four_scale = core::onfly::f16_bits_to_f32(copy.scales[c * (k / 64U) + j / 64U]);
                const double x = activations[row * k + j];
                reference += x * static_cast<std::int8_t>(block[2U + j % 32U]) * scale;
                projected += x * (four < 8 ? four : four - 16) * four_scale;
            }
            ref_energy += reference * reference;
            error_energy += (projected - reference) * (projected - reference);
            wrong_sign_energy += (projected + reference) * (projected + reference);
        }
    }
    const auto nrmse = std::sqrt(error_energy / ref_energy);
    std::cout << "decode IU4 fixture K=" << k << " NRMSE=" << nrmse << '\n';
    expect(std::isfinite(nrmse) && nrmse < 0.16, "IU4 projection fixture matches the Q8_0 error envelope");
    expect(std::sqrt(wrong_sign_energy / ref_energy) > 0.16, "IU4 fixture rejects a sign-inverted projection");
}
// A partly copied launch (the all-Q8 GDN window: qkv, z copied; beta, alpha not) splits into an INT4 and a Q8_0 launch
// in which every output keeps its original segment and row, and only a partly copied launch splits.
void segment_split_fixture() {
    namespace rows = strix::core::iu4_rows;
    const std::uint32_t first[5] = {0U, 8192U, 12288U, 12320U, 12352U};  // qkv 8192, z 4096, beta 32, alpha 32
    const auto window = rows::split_segments(4U, 0b0011U);
    expect(window.partial() && window.copied_count == 2U && window.rest_count == 2U && window.copied[0] == 0U &&
           window.copied[1] == 1U && window.rest[0] == 2U && window.rest[1] == 3U, "GDN window: qkv/z INT4, beta/alpha Q8_0");
    expect(!rows::split_segments(4U, 0b1111U).partial() && !rows::split_segments(4U, 0U).partial() &&
           !rows::split_segments(1U, 1U).partial(), "full, empty and one-segment launches do not split");
    const auto mixed = rows::split_segments(4U, 0b0101U);
    expect(mixed.copied[0] == 0U && mixed.copied[1] == 2U && mixed.rest[0] == 1U && mixed.rest[1] == 3U,
           "split keeps segment order");
    bool threw = false;
    try { static_cast<void>(rows::split_segments(rows::kMaxSplitSegments + 1U, 1U)); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "split refuses more segments than it can hold");
    std::uint32_t seen[12352] = {};
    for (const auto& [order, count] : {std::pair{window.copied.data(), window.copied_count}, std::pair{window.rest.data(), window.rest_count}}) {
        std::uint32_t sub[5] = {};
        rows::subset_first(first, order, count, sub);
        for (unsigned i = 0U; i < count; ++i)
            for (std::uint32_t j = sub[i]; j < sub[i + 1U]; ++j) ++seen[first[order[i]] + (j - sub[i])];
    }
    bool once = true;
    for (const auto n : seen) once = once && n == 1U;
    expect(once, "every original output is produced exactly once, by its own segment row");
    std::cout << "IU4 segment split fixture ok\n";
}
}  // namespace

void calibrated_gdn_fixture() {
    ScopedEnvironment opt("STRIX_QWEN_GDN_IN_I4", nullptr);
    const auto matrix = [](const char* name, std::uint64_t k, std::uint64_t n) {
        ManifestTensor t;
        t.name = name;
        t.dimensions = {k, n};
        t.ggml_type = 8U;
        t.byte_size = n * core::onfly::q8_row_bytes(k);
        return t;
    };
    const auto tiled = [](const ManifestTensor& t) {
        return qwen_decode_q4_layout(t) == q6p::iu4::Layout::tiled;
    };
    // Qwen4-35B-A3B: Q and K each have 16 x 128 channels, V and gate each have 32 x 128.
    const auto qkv = matrix("blk.0.attn_qkv.weight", 2048, 8192);
    const auto gate = matrix("blk.0.attn_gate.weight", 2048, 4096);
    const auto out = matrix("blk.0.ssm_out.weight", 4096, 2048);
    const auto shared = matrix("blk.0.ffn_up_shexp.weight", 2048, 512);
    for (const char* value : {"", "0", "1"}) {
        opt.set(*value ? value : nullptr);
        const bool enabled = *value == '1';
        expect(tiled(qkv) == enabled && tiled(gate) == enabled, "calibrated GDN inputs require opt-in");
        expect(tiled(out) && tiled(shared), "GDN output and shared expert remain eligible");
        expect(!qwen_decode_q4_layout(matrix("blk.3.attn_q.weight", 2048, 4096)), "QSA excluded");
    }
    auto bad = gate;
    --bad.byte_size;
    expect(!qwen_decode_q4_layout(bad), "truncated GDN input excluded");
    expect(!qwen_decode_q4_layout(matrix("blk.0.attn_gate.weight", 3072, 4096)), "unsupported K excluded");
    // Predicted weight reads saved across 30 GDN blocks, including tiled scales and padding.
    const auto saved = [&](const ManifestTensor& t) {
        return tiled(t) ? t.byte_size - core::onfly::copy_bytes(t.dimensions[1], t.dimensions[0]) : 0U;
    };
    const auto inputs = 30U * (saved(qkv) + saved(gate));
    expect(inputs == 401080320U && inputs + 30U * saved(out) == 534773760U, "GDN weight byte savings");
}

int main() {
    calibrated_gdn_fixture();
    segment_split_fixture();
    decode_iu4_fixture(2048U);
    decode_iu4_fixture(4096U);
    // Decode Q4 pack: the HC down tensor of every core HC geometry ([rank][hidden * streams]: flash-next 10240 x 320,
    // Qwen4 8192 x 256) takes the Q4G64 layout; a mixed shape or an HC up tensor does not.
    {
        const auto hc = [](const char* name, std::uint64_t k, std::uint64_t n) {
            ManifestTensor t;
            t.name = name; t.dimensions = {k, n}; t.ggml_type = 8U; t.byte_size = n * (k / 32U) * 34U;
            return strix::qwen_decode_q4_layout(t);
        };
        const auto q4 = strix::q6p::iu4::Layout::q4_g64;
        expect(hc("blk.3.hc_attn_down.weight", 10240U, 320U) == q4, "flash-next HC down Q4G64");
        expect(hc("blk.3.hc_ffn_down.weight", 8192U, 256U) == q4, "Qwen4 HC down Q4G64");
        expect(!hc("blk.3.hc_ffn_down.weight", 8192U, 320U).has_value(), "mixed HC down shape stays Q8_0");
        expect(!hc("blk.3.hc_ffn_up.weight", 8192U, 256U).has_value(), "HC up stays Q8_0");
    }
    // binary16 software conversion: all finite halves round-trip; hand-checked rounding cases; oracle on random floats.
    for (std::uint32_t h = 0; h < 0x7c00U; ++h)
        if (core::onfly::f32_to_f16_bits(core::onfly::f16_bits_to_f32(static_cast<std::uint16_t>(h))) != h) { expect(false, "f16 round trip"); break; }
    expect(core::onfly::f32_to_f16_bits(1.0f) == 0x3c00U, "f16 one");
    expect(core::onfly::f32_to_f16_bits(0x1p-25f) == 0U, "f16 tie to even (zero)");
    expect(core::onfly::f32_to_f16_bits(1.5f * 0x1p-24f) == 2U, "f16 tie to even (two)");
    expect(core::onfly::f32_to_f16_bits(65504.0f) == 0x7bffU, "f16 max");
    std::uint32_t seed = 7;
    for (int i = 0; i < 300; ++i) {
        const float f = (static_cast<float>(lcg(seed) % 20001U) - 10000.0f) * 0x1p-12f * static_cast<float>(1 + lcg(seed) % 4U);
        const float a = std::fabs(f);
        if (core::onfly::f32_to_f16_bits(a) != oracle_f16(a)) { expect(false, "f16 versus exhaustive oracle"); break; }
    }

    // Converter: N = 70 (padded to 128), K = 192 (3 groups), both scale rules.
    constexpr std::size_t N = 70, K = 192;
    std::vector<std::uint8_t> q8(N * K / 32U * 34U);
    for (std::size_t c = 0; c < N; ++c)
        for (std::size_t b = 0; b < K / 32U; ++b) {
            auto* blk = q8.data() + (c * (K / 32U) + b) * 34U;
            const std::uint16_t d = core::onfly::f32_to_f16_bits(0.001f * static_cast<float>(1 + lcg(seed) % 40U));
            blk[0] = static_cast<std::uint8_t>(d & 255U); blk[1] = static_cast<std::uint8_t>(d >> 8U);
            for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(lcg(seed) % 255U) - 127));
        }
    for (std::size_t g = 0; g < K / 64U; ++g) {  // an all-zero group and a one-sided group
        for (int b = 0; b < 2; ++b) std::memset(q8.data() + (3U * (K / 32U) + 2U * g + b) * 34U + 2U, 0, 32);
        break;
    }
    for (int j = 0; j < 32; ++j) q8[(5U * (K / 32U) + 2U) * 34U + 2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(j + 1));
    for (const int rule : {core::iu4_scale_rule_legacy, core::iu4_scale_rule_fast_full}) {
        const auto copy = core::onfly::convert_q8_0_host(q8.data(), N, K, rule);
        const std::size_t padded = core::onfly::padded_outputs(N);
        expect(padded == 128U && copy.packed.size() == padded * K / 2U && copy.scales.size() == padded * (K / 64U), "copy sizes");
        bool exact = true, pad_zero = true;
        for (std::size_t c = 0; c < N && exact; ++c)
            for (std::size_t g = 0; g < K / 64U && exact; ++g) {
                float w[64];
                float pos = 0, neg = 0, amax = 0;
                for (int j = 0; j < 64; ++j) {
                    const std::uint8_t* blk = q8.data() + (c * (K / 32U) + 2U * g + j / 32) * 34U;
                    const float d = core::onfly::f16_bits_to_f32(static_cast<std::uint16_t>(blk[0] | (blk[1] << 8)));
                    w[j] = d * static_cast<float>(static_cast<std::int8_t>(blk[2 + j % 32]));
                    pos = std::fmax(pos, w[j]); neg = std::fmax(neg, -w[j]); amax = std::fmax(amax, std::fabs(w[j]));
                }
                float s;
                if (rule == core::iu4_scale_rule_fast_full) {
                    const float a = pos / 7.0f, b = neg / 8.0f, base = a > b ? a : b;
                    s = base == 0.0f ? 1.0f : std::fmax(0.9f * base, 0x1p-24f);
                } else s = amax == 0.0f ? 1.0f : std::fmax(amax / 7.0f, 0x1p-24f);
                const std::uint16_t sb = oracle_f16(s);
                const float inv = 1.0f / core::onfly::f16_bits_to_f32(sb);
                if (copy.scales[c * (K / 64U) + g] != sb) { exact = false; expect(false, "scale bits"); }
                for (int j = 0; j < 64; ++j) {
                    const int q = clamp_rne(w[j] * inv, rule == core::iu4_scale_rule_fast_full ? -8 : -7);
                    const std::size_t k = g * 64U + static_cast<std::size_t>(j);
                    // [K/16][N/16][column within tile][K within tile / 2]
                    const std::size_t byte = ((k / 16U * (padded / 16U) + c / 16U) * 16U + c % 16U) * 8U + (k % 16U) / 2U;
                    const int got = core::iu4_unpack(copy.packed[byte], static_cast<int>(k & 1U));
                    if (got != q) { exact = false; expect(false, "nibble"); break; }
                }
            }
        expect(exact, "converter equals the independent scalar reference");
        for (std::size_t c = N; c < padded; ++c)
            for (std::size_t g = 0; g < K / 64U; ++g) pad_zero = pad_zero && copy.scales[c * (K / 64U) + g] == 0;
        expect(pad_zero, "pad columns have scale 0");
        // A calibrated pack stores the same values as strix.q4_g64 rows (128-weight superblocks: 64 code bytes, even
        // element in the low nibble, then the FP16 scales of the two halves): the relayout gives the copy byte for byte.
        {
            constexpr std::size_t K2 = 256;
            std::vector<std::uint8_t> q8b(N * K2 / 32U * 34U);
            std::uint32_t seed2 = 7U;
            for (std::size_t b = 0; b < N * K2 / 32U; ++b) {
                auto* blk = q8b.data() + b * 34U;
                const auto d = core::onfly::f32_to_f16_bits(0x1p-9f * static_cast<float>(1U + lcg(seed2) % 64U));
                blk[0] = static_cast<std::uint8_t>(d & 255U); blk[1] = static_cast<std::uint8_t>(d >> 8U);
                for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(lcg(seed2) % 255U) - 127));
            }
            const auto ref = core::onfly::convert_q8_0_host(q8b.data(), N, K2, rule);
            const std::size_t row_bytes = K2 / 128U * 68U;
            std::vector<std::uint8_t> q4(N * row_bytes, 0), relaid(core::onfly::copy_bytes(N, K2), 0xA5);
            for (std::size_t c = 0; c < N; ++c)
                for (std::size_t k = 0; k < K2; k += 2U) {
                    const std::size_t byte = ((k / 16U * (padded / 16U) + c / 16U) * 16U + c % 16U) * 8U + (k % 16U) / 2U;
                    q4[c * row_bytes + k / 128U * 68U + (k % 128U) / 2U] = ref.packed[byte];
                }
            for (std::size_t c = 0; c < N; ++c)
                for (std::size_t g = 0; g < K2 / 64U; ++g) {
                    const std::uint16_t sb = ref.scales[c * (K2 / 64U) + g];
                    std::uint8_t* at = q4.data() + c * row_bytes + g / 2U * 68U + 64U + 2U * (g % 2U);
                    at[0] = static_cast<std::uint8_t>(sb & 255U);
                    at[1] = static_cast<std::uint8_t>(sb >> 8U);
                }
            core::onfly::q4_g64_to_copy(q4.data(), N, K2, relaid.data());
            const bool packed_same = std::memcmp(relaid.data(), ref.packed.data(), ref.packed.size()) == 0;
            const bool scales_same = std::memcmp(relaid.data() + ref.packed.size(), ref.scales.data(), ref.scales.size() * 2U) == 0;
            expect(packed_same && scales_same, "q4_g64 relayout equals the IU4 copy (codes and scales, pad columns zero)");
        }
    }

    // MSE clip search: equals an independent search over the same candidates and never has more squared error than the
    // fast full range rule summed over every group (0.90 is one of the candidates).
    {
        const auto mse = core::onfly::convert_q8_0_host(q8.data(), N, K, core::iu4_scale_rule_mse);
        const auto full = core::onfly::convert_q8_0_host(q8.data(), N, K, core::iu4_scale_rule_fast_full);
        const std::size_t padded = core::onfly::padded_outputs(N);
        double err_mse = 0, err_full = 0;
        bool same = true;
        for (std::size_t c = 0; c < N; ++c)
            for (std::size_t g = 0; g < K / 64U; ++g) {
                float w[64], pos = 0, neg = 0;
                core::onfly::dequant_q8_group(q8.data() + c * core::onfly::q8_row_bytes(K), static_cast<unsigned>(g), w);
                for (float x : w) { pos = std::fmax(pos, x); neg = std::fmax(neg, -x); }
                const float base = std::fmax(pos / 7.0f, neg / 8.0f);
                std::uint16_t want = oracle_f16(1.0f);
                float best = -1.0f;
                for (int i = 0; base != 0.0f && i < 21; ++i) {
                    const std::uint16_t cb = oracle_f16(std::fmax((1.0f - 0.02f * static_cast<float>(i)) * base, 0x1p-24f));
                    const float cs = core::onfly::f16_bits_to_f32(cb);
                    float e = 0.0f;
                    for (float x : w) { const float d = x - cs * static_cast<float>(clamp_rne(x * (1.0f / cs), -8)); e += d * d; }
                    if (best < 0.0f || e < best) { best = e; want = cb; }
                }
                same = same && mse.scales[c * (K / 64U) + g] == want;
                const auto group_err = [&](const core::onfly::HostCopy& cp) {
                    const float s = core::onfly::f16_bits_to_f32(cp.scales[c * (K / 64U) + g]);
                    double e = 0;
                    for (int j = 0; j < 64; ++j) {
                        const std::size_t k = g * 64U + static_cast<std::size_t>(j);
                        const std::size_t byte = ((k / 16U * (padded / 16U) + c / 16U) * 16U + c % 16U) * 8U + (k % 16U) / 2U;
                        const double d = static_cast<double>(w[j]) -
                                         static_cast<double>(s) * static_cast<double>(core::iu4_unpack(cp.packed[byte], static_cast<int>(k & 1U)));
                        e += d * d;
                    }
                    return e;
                };
                err_mse += group_err(mse);
                err_full += group_err(full);
            }
        expect(same, "mse rule equals the independent clip search");
        expect(err_mse <= err_full, "mse rule error <= fast full range error");
        std::printf("onfly mse/full squared error ratio %.4f\n", err_full > 0 ? err_mse / err_full : 1.0);
    }

    // Sub-switch resolver: native default, onfly (decided by the profile weights) via CLI or environment gives the same value.
    const auto no_env = [](const char*) -> const char* { return nullptr; };
    expect(!onfly_i4::resolve({}, no_env, false).active() && onfly_i4::resolve({}, no_env, false).identity().empty(), "native default has no identity");
    const auto via_cli = onfly_i4::resolve({"gdn_in,qsa_io", "legacy", ""}, no_env, true);
    const auto via_env = onfly_i4::resolve({}, [](const char* n) -> const char* {
        const std::string name = n;
        if (name == "STRIX_TURBO_ONFLY_GROUPS") return "gdn_in,qsa_io";
        if (name == "STRIX_TURBO_ONFLY_SCALE") return "legacy";
        return nullptr;
    }, true);
    expect(via_cli.identity() == via_env.identity() && via_cli.active() && via_cli.groups == 5U, "CLI and environment resolve to the same value");
    expect(via_cli.identity() != onfly_i4::resolve({}, no_env, true).identity(), "groups and rule enter the identity");
    for (const auto& bad : {onfly_i4::Request{"nope", "", ""}, onfly_i4::Request{"", "fast", ""}}) {
        bool refused = false;
        try { (void)onfly_i4::resolve(bad, no_env, true); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "unsupported request refused with a reason");
    }
    expect(onfly_i4::classify("blk.3.attn_qkv.weight") == onfly_i4::gdn_in && onfly_i4::classify("blk.3.ssm_out.weight") == onfly_i4::gdn_out &&
           onfly_i4::classify("blk.3.attn_output.weight") == onfly_i4::qsa_io && onfly_i4::classify("blk.3.ffn_down_shexp.weight") == onfly_i4::shared_expert &&
           onfly_i4::classify("blk.3.ffn_gate_inp.weight") == 0U && onfly_i4::classify("token_embd.weight") == 0U, "tensor groups");

    // The loader and admission reserve the same consumed images. A mixed-layer
    // manifest catches unused copies being counted even when every shape is a
    // valid Q8 matrix: shared-down K640 has no small-row IU4 consumer.
    ModelManifest copy_manifest;
    const auto add_projection = [&](const std::string& name, std::uint64_t k, std::uint64_t n) {
        ManifestTensor t;
        t.name = name; t.dimensions = {k, n}; t.ggml_type = 8U;
        t.byte_size = n * (k / 32U) * 34U;
        copy_manifest.tensors.push_back(t);
    };
    for (unsigned layer = 0; layer < 48U; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        if (layer < 36U) {
            add_projection(prefix + "attn_qkv.weight", 2560U, 10240U);
            add_projection(prefix + "attn_gate.weight", 2560U, 6144U);
            add_projection(prefix + "ssm_out.weight", 6144U, 2560U);
        } else {
            add_projection(prefix + "attn_q.weight", 2560U, 12288U);
            add_projection(prefix + "attn_k.weight", 2560U, 512U);
            add_projection(prefix + "attn_v.weight", 2560U, 512U);
            add_projection(prefix + "attn_output.weight", 6144U, 2560U);
        }
        add_projection(prefix + "ffn_gate_shexp.weight", 2560U, 640U);
        add_projection(prefix + "ffn_up_shexp.weight", 2560U, 640U);
        add_projection(prefix + "ffn_down_shexp.weight", 640U, 2560U);
    }
    const auto all_copies = onfly_i4::resolve({}, no_env, true);
    std::size_t copied_tensors = 0;
    std::uint64_t loader_copy_bytes = 0;
    for (const auto& t : copy_manifest.tensors) if (qwen_onfly_i4_candidate(t, all_copies)) {
        ++copied_tensors;
        loader_copy_bytes += core::onfly::copy_bytes(t.dimensions[1], t.dimensions[0]);
    }
    expect(copy_manifest.tensors.size() == 300U && copied_tensors == 252U, "only consumed projection tensors get copies");
    expect(loader_copy_bytes == 1504051200ULL && qwen_onfly_i4_reservation(copy_manifest, all_copies) == loader_copy_bytes,
           "reservation matches loader-selected images without unused shared-down copies");

    // Per-layer allocation: kept blocks keep every candidate tensor at Q8_0; the other blocks are unchanged; the
    // reservation follows the loader selection; the keep list enters the identity; CLI == environment.
    expect(onfly_i4::parse_keep_layers("") == 0U && onfly_i4::parse_keep_layers("none") == 0U &&
           onfly_i4::parse_keep_layers("0,5,20-22,63") == ((1ULL << 0) | (1ULL << 5) | (7ULL << 20) | (1ULL << 63)), "keep-layer list parse");
    expect(onfly_i4::block_of("blk.12.attn_qkv.weight") == 12 && onfly_i4::block_of("blk.0.ssm_out.weight") == 0 &&
           onfly_i4::block_of("token_embd.weight") == -1 && onfly_i4::block_of("blk..x") == -1 && onfly_i4::block_of("blk.7") == -1,
           "block index of a tensor name");
    for (const char* bad : {"64", "a", "3-1", "1,,2", "-2", "100"}) {
        bool refused = false;
        try { (void)onfly_i4::parse_keep_layers(bad); } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "bad keep-layer list refused with a reason");
    }
    const auto keep_cli = onfly_i4::resolve({"gdn_in", "", "1,4-5"}, no_env, true);
    const auto keep_env = onfly_i4::resolve({}, [](const char* n) -> const char* {
        const std::string name = n;
        if (name == "STRIX_TURBO_ONFLY_GROUPS") return "gdn_in";
        if (name == "STRIX_TURBO_ONFLY_KEEP_LAYERS") return "1,4-5";
        return nullptr;
    }, true);
    const auto keep_none = onfly_i4::resolve({"gdn_in", "", ""}, no_env, true);
    expect(keep_cli.keep_layers == 0x32U && keep_cli.identity() == keep_env.identity() && keep_cli.identity() != keep_none.identity() &&
           keep_none.identity().find("-k") == std::string::npos, "keep list enters the identity, CLI == environment, empty list = old identity");
    std::size_t kept = 0, moved = 0;
    std::uint64_t keep_bytes = 0;
    for (const auto& t : copy_manifest.tensors) {
        const bool before = qwen_onfly_i4_candidate(t, keep_none), after = qwen_onfly_i4_candidate(t, keep_cli);
        const int block = onfly_i4::block_of(t.name);
        if (before && !after) ++kept;
        if (!before && after) ++moved;
        if (before && after != (block != 1 && block != 4 && block != 5)) ++moved;
        if (after) keep_bytes += core::onfly::copy_bytes(t.dimensions[1], t.dimensions[0]);
    }
    expect(kept == 6U && moved == 0U && qwen_onfly_i4_reservation(copy_manifest, keep_cli) == keep_bytes,
           "kept blocks keep Q8_0 (gdn_in: 2 tensors x 3 blocks), others unchanged, reservation follows");
    expect(qwen_onfly_i4_reservation(copy_manifest, onfly_i4::resolve({}, no_env, false)) == 0U,
           "native reserves no INT4 images");

    // One resolver for the CLI and the server: the same request through Options + environment (what both build) agrees,
    // the identity enters the cache argv, native keeps the historical argv.
    const auto options_for = [](std::vector<std::string> extra) {
        std::vector<std::string> args{"decoder", "target.gguf", "1", "2", "3", "--generate", "4"};
        args.insert(args.end(), extra.begin(), extra.end());
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        return decode_cli::parse_options(static_cast<int>(argv.size()), argv.data());
    };
    const auto cli = decode_cli::initialize_prefill_config({options_for({"--profile", "turbo", "--turbo-weights", "onfly", "--turbo-onfly-groups=gdn_in,gdn_out"}), {}});
    const auto serve = decode_cli::initialize_prefill_config({options_for({"--profile", "turbo", "--turbo-weights", "onfly"}), {{"STRIX_TURBO_ONFLY_GROUPS", "gdn_in,gdn_out"}}});
    const auto native = decode_cli::initialize_prefill_config({options_for({}), {}});
    {
        namespace p = strix::qwen::profile;
        const auto run = [&](p::Name tier, const char* value, bool http = false, std::uint32_t http_batch = 0U) {
            auto options = options_for({});
            options.http_serve = http;
            options.http_batch = http_batch;
            p::Inputs inputs;
            inputs.env = [value](const char* key) -> const char* {
                return std::string_view(key) == "STRIX_QWEN_DECODE_IU4" ? value : nullptr;
            };
            // The explicit =1 is a candidate (gate v2 FAIL): it runs only under the shared pending admission.
            inputs.allow_pending = value && std::string_view(value) == "1";
            options.product_profile = p::resolve(tier, inputs);
            return decode_cli::initialize_prefill_config({options, {}});
        };
        for (const auto tier : {p::Name::turbo, p::Name::fast}) {
            {
                p::Inputs unpended;
                unpended.env = [](const char* key) -> const char* {
                    return std::string_view(key) == "STRIX_QWEN_DECODE_IU4" ? "1" : nullptr;
                };
                bool refused = false;
                try { (void)p::resolve(tier, unpended); } catch (const std::invalid_argument&) { refused = true; }
                // TURBO is qualified with the calibrated pack (gate v2 TURBO PASS); FAST stays a candidate.
                expect(refused == (tier == p::Name::fast), "explicit IU4 needs pending admission in FAST only");
            }
            const auto off = run(tier, nullptr);
            const auto explicit_off = run(tier, "0");
            const auto on = run(tier, "1");
            // Unset == =0 in both tiers here: FAST is opt-in, and the TURBO cell runs only with a ladder timing receipt
            // (none is registered) and its pack beside the model.
            constexpr bool tier_default = false;
            expect(!explicit_off.options.turbo.active() && off.options.qwen_decode_iu4 == tier_default &&
                   off.options.turbo.active() == tier_default &&
                   (tier_default || off.options.product_profile.fingerprint() == explicit_off.options.product_profile.fingerprint()),
                   "IU4 is opt-in in FAST and TURBO: unset keeps the incumbent profile fingerprint (= the explicit 0)");
            expect(on.options.qwen_decode_iu4 && on.options.turbo.active() &&
                   on.options.turbo.scale_rule == onfly_i4::kScaleMse &&
                   on.options.turbo.row_reduction.effective == core::iu4_rows::RowReduction::canonical &&
                   on.options.product_profile.fingerprint() != explicit_off.options.product_profile.fingerprint() &&
                   on.options.turbo.identity() == (tier_default ? off.options.turbo.identity() : on.options.turbo.identity()),
                   "IU4 binds MSE conversion and canonical rows with a separate fingerprint");
            expect(on.options.turbo.single_row && on.options.turbo.identity().ends_with("-iu4-g64g96-gc32-v1-r1"),
                   "explicit IU4 candidate serves the plain one-row step and names it in its identity");
        }
        {
            // Joint TURBO 4-bit dense + int8 KV: the IU4 copies replace dense weight reads only, so decode_iu4 runs with
            // kv-int8-tok-v1 (it threw before); the calibrated decode_q4 / q6p predicate keeps native KV.
            auto options = options_for({"--kv", "int8"});
            options.qsa_fast_int8 = true;  // the int8 fast prefill QSA loaders (STRIX_QSA_FAST_INT8 or the TURBO default)
            p::Inputs inputs;
            inputs.env = [](const char* key) -> const char* {
                return std::string_view(key) == "STRIX_QWEN_DECODE_IU4" ? "1" : nullptr;
            };
            inputs.allow_pending = true;  // the IU4 candidate runs only under the shared pending admission
            options.product_profile = p::resolve(p::Name::turbo, inputs);
            const auto joint = decode_cli::initialize_prefill_config({options, {}});
            expect(joint.options.qwen_decode_iu4 && joint.options.turbo.single_row &&
                   joint.options.attention_kv_storage == AttentionKvStorage::int8_token,
                   "decode_iu4 composes with the int8 KV");
            expect(decode_cli::qwen_decode_q4_cli(joint.options, true) && !decode_cli::qwen_decode_q4_cli(joint.options),
                   "the IU4 predicate admits int8 KV; decode_q4 / q6p keep native KV");
            auto bf16 = options_for({});
            expect(decode_cli::qwen_decode_q4_cli(bf16, true) && decode_cli::qwen_decode_q4_cli(bf16),
                   "native KV: both predicates admit the same run");
        }
        {
            // decode_iu4 qualification scope: the governed group / keep-layer selections reach the IU4 copies (one
            // resolver for CLI and server: both pass the same environment map); unset keeps every group and layer.
            auto options = options_for({});
            p::Inputs inputs;
            inputs.env = [](const char* key) -> const char* {
                return std::string_view(key) == "STRIX_QWEN_DECODE_IU4" ? "1" : nullptr;
            };
            inputs.allow_pending = true;  // the IU4 candidate runs only under the shared pending admission
            options.product_profile = p::resolve(p::Name::turbo, inputs);
            const auto scoped = decode_cli::initialize_prefill_config({options, {{"STRIX_TURBO_ONFLY_GROUPS", "gdn_out,shared_expert"},
                {"STRIX_TURBO_ONFLY_KEEP_LAYERS", "0,39"}}});
            const auto full = decode_cli::initialize_prefill_config({options, {}});
            expect(scoped.options.qwen_decode_iu4 && scoped.options.turbo.groups == (onfly_i4::gdn_out | onfly_i4::shared_expert) &&
                   scoped.options.turbo.keeps_layer(0U) && scoped.options.turbo.keeps_layer(39U) &&
                   !scoped.options.turbo.keeps_layer(1U) && scoped.options.turbo.scale_rule == onfly_i4::kScaleMse,
                   "decode_iu4 honours the scoped groups and kept layers");
            expect(full.options.turbo.groups == onfly_i4::all_groups && full.options.turbo.keep_layers == 0U &&
                   scoped.options.turbo.identity() != full.options.turbo.identity(),
                   "unscoped decode_iu4 converts every group and layer; the scope enters the identity");
            const auto captured = decode_cli::requested_prefill_environment([](const char* name) -> const char* {
                const std::string_view n(name);
                return n == "STRIX_TURBO_ONFLY_KEEP_LAYERS" ? "0,39" : n == "STRIX_TURBO_ONFLY_GROUPS" ? "gdn_out" : nullptr;
            });
            expect(captured.contains("STRIX_TURBO_ONFLY_KEEP_LAYERS") && captured.contains("STRIX_TURBO_ONFLY_GROUPS"),
                   "the process environment capture carries both scope keys to the resolver");
        }
        {
            // Calibrated decode_iu4 pack (STRIX_QWEN_DECODE_IU4_PACK): FAST and TURBO serve converted copies under the
            // row (same loader / registry / rows kernel as --turbo-weights converted); the pack's content identity
            // enters the fingerprint (two packs never share a cache space with each other or with the RTN copies); a
            // missing file and a pack without the row are refused; the environment capture carries the key.
            namespace fs = std::filesystem;
            const auto dir = fs::temp_directory_path() / "strix-onfly-i4-tests-iu4-pack";
            fs::create_directories(dir / "a");
            fs::create_directories(dir / "b");
            const auto pack_a = (dir / "a" / "qwen4.lowbit-pack").string(), pack_b = (dir / "b" / "qwen4.lowbit-pack").string();
            { std::ofstream(pack_a, std::ios::binary) << "pack-a"; }
            { std::ofstream(pack_b, std::ios::binary) << "pack-b"; }
            const auto expect_throws = [](const auto& body, const char* message) {
                bool refused = false;
                try { body(); } catch (const std::invalid_argument&) { refused = true; }
                expect(refused, message);
            };
            for (const auto tier : {p::Name::fast, p::Name::turbo}) {
                auto options = options_for({});
                p::Inputs inputs;
                inputs.env = [](const char* key) -> const char* {
                    return std::string_view(key) == "STRIX_QWEN_DECODE_IU4" ? "1" : nullptr;
                };
                inputs.allow_pending = true;  // the IU4 candidate runs only under the shared pending admission
                options.product_profile = p::resolve(tier, inputs);
                const auto rtn = decode_cli::initialize_prefill_config({options, {}});
                const auto a = decode_cli::initialize_prefill_config({options, {{"STRIX_QWEN_DECODE_IU4_PACK", pack_a}}});
                const auto b = decode_cli::initialize_prefill_config({options, {{"STRIX_QWEN_DECODE_IU4_PACK", pack_b}}});
                expect(a.options.qwen_decode_iu4 && a.options.turbo.converted() && a.options.turbo.pack == pack_a &&
                       a.options.turbo.single_row && a.options.turbo.groups == onfly_i4::all_groups &&
                       rtn.options.turbo.source == onfly_i4::Source::onfly && rtn.options.product_profile.decode_iu4_pack_identity.empty(),
                       "decode_iu4 with a pack serves the converted copies on the plain step and the windows");
                expect(a.options.product_profile.decode_iu4_pack_identity.size() == 64U &&
                       a.options.product_profile.decode_iu4_pack_identity != b.options.product_profile.decode_iu4_pack_identity &&
                       a.options.product_profile.fingerprint() != b.options.product_profile.fingerprint() &&
                       a.options.product_profile.fingerprint() != rtn.options.product_profile.fingerprint() &&
                       a.options.turbo.identity() != rtn.options.turbo.identity(),
                       "the pack content identity enters the profile fingerprint and the weight identity");
                expect(a.options.product_profile.json().find(a.options.product_profile.decode_iu4_pack_identity) != std::string::npos,
                       "the effective configuration names the pack identity on the decode_iu4 row");
                expect_throws([&] { (void)decode_cli::initialize_prefill_config({options, {{"STRIX_QWEN_DECODE_IU4_PACK",
                                    (dir / "absent.lowbit-pack").string()}}}); },
                              "a missing decode_iu4 pack is refused");
                auto off = options_for({});
                off.product_profile = p::resolve(tier, {});
                expect_throws([&] { (void)decode_cli::initialize_prefill_config({off, {{"STRIX_QWEN_DECODE_IU4_PACK", pack_a}}}); },
                              "a decode_iu4 pack without the row is refused");
            }
            const auto captured = decode_cli::requested_prefill_environment([&](const char* name) -> const char* {
                return std::string_view(name) == "STRIX_QWEN_DECODE_IU4_PACK" ? pack_a.c_str() : nullptr;
            });
            expect(captured.contains("STRIX_QWEN_DECODE_IU4_PACK"), "the environment capture carries the decode_iu4 pack");
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
        {
            // decode_q6p=2: q6p32-mse-v2 dense copies (head Q8_0) under fast|turbo; EXACT refuses; unknown values throw.
            const auto q6 = [&](p::Name tier, const char* value) {
                auto options = options_for({});
                p::Inputs inputs;
                inputs.allow_pending = true;  // FAST decode_q6p is runnable, not ready, until its gate v2 receipt
                inputs.env = [value](const char* key) -> const char* {
                    return std::string_view(key) == "STRIX_QWEN_DECODE_Q6P" ? value : nullptr;
                };
                options.product_profile = p::resolve(tier, inputs);
                return decode_cli::initialize_prefill_config({options, {}});
            };
            const auto v2 = q6(p::Name::fast, "2");
            const auto v1 = q6(p::Name::fast, "1");
            expect(v2.options.qwen_decode_q6p && v2.options.qwen_decode_q6p_v2 && v1.options.qwen_decode_q6p &&
                   !v1.options.qwen_decode_q6p_v2 &&
                   v2.options.product_profile.fingerprint() != v1.options.product_profile.fingerprint(),
                   "decode_q6p=2 selects the mse-v2 dense copies with its own fingerprint");
            bool refused = false, bad = false;
            try { static_cast<void>(q6(p::Name::standard, "2")); } catch (const std::invalid_argument&) { refused = true; }
            try { static_cast<void>(q6(p::Name::fast, "3")); } catch (const std::invalid_argument&) { bad = true; }
            expect(refused && bad, "decode_q6p=2 is refused under EXACT; an unknown value throws");
        }
        for (const auto tier : {p::Name::standard, p::Name::quality, p::Name::turbo}) {
            bool refused = false;
            // TURBO: explicit =1 on batched HTTP serving (cohort windows) is refused.
            try { static_cast<void>(run(tier, "1", tier == p::Name::turbo, tier == p::Name::turbo ? 1U : 0U)); }
            catch (const std::invalid_argument&) { refused = true; }
            expect(refused, "IU4 candidate is refused in EXACT, quality and batched HTTP");
        }
        {
            // The single HTTP route (http_batch 0) admits the same IU4 binding as the CLI; =0 stays off.
            const auto served = run(p::Name::turbo, "1", true);
            const auto cli_on = run(p::Name::turbo, "1");
            expect(served.options.qwen_decode_iu4 && served.options.turbo.single_row &&
                   served.options.turbo.identity() == cli_on.options.turbo.identity(),
                   "single HTTP route binds the CLI IU4 copies");
            const auto served_off = run(p::Name::turbo, "0", true);
            expect(!served_off.options.qwen_decode_iu4 && !served_off.options.turbo.active(), "=0 keeps the single HTTP route native");
        }
    }
    expect(cli.options.turbo.identity() == serve.options.turbo.identity() && cli.options.turbo.active(), "CLI and server resolve the same effective turbo value");
    expect(cli.options.product_profile.onfly.identity() == cli.options.turbo.identity() &&
           serve.options.product_profile.onfly.identity() == serve.options.turbo.identity(), "capabilities retain the resolved request");
    expect(decode_cli::effective_prefill_argv(cli.options) == decode_cli::effective_prefill_argv(serve.options), "CLI and server give the same cache argv");
    expect(decode_cli::effective_prefill_argv(cli.options) != decode_cli::effective_prefill_argv(native.options), "onfly never shares a cache key with native");
    expect(!native.options.turbo.active(), "native default");
    expect(!cli.options.turbo.single_row && !serve.options.turbo.single_row,
           "the incumbent --turbo-weights onfly binding keeps window-only copies");
    const auto& cli_rows = cli.options.turbo.row_decode;
    const auto& serve_rows = serve.options.turbo.row_decode;
    using RowsPolicy = core::iu4_rows::SingleDecodePolicy;
    expect(cli_rows.requested == serve_rows.requested && cli_rows.effective == serve_rows.effective &&
           cli_rows.reason == serve_rows.reason && cli_rows.effective == RowsPolicy::automatic,
           "CLI and server use one automatic row-decode resolver");
    expect(native.options.turbo.row_decode.effective == RowsPolicy::split &&
           native.options.turbo.row_decode.reason == "native-weights", "native row-decode disabled");
    const auto split_rows = decode_cli::initialize_prefill_config({options_for({"--profile", "turbo", "--turbo-weights", "onfly"}),
        {{"STRIX_IU4_R8_SINGLE_DECODE", "0"}}});
    expect(split_rows.options.turbo.row_decode.effective == RowsPolicy::split &&
           split_rows.options.turbo.row_decode.reason == "explicit-off", "row-decode off switch resolved");
    const auto force_rows = core::iu4_rows::resolve_single_decode_policy(true, "force");
    expect(force_rows.effective == RowsPolicy::force && force_rows.reason == "diagnostic-force", "row-decode diagnostic force");
    expect(core::iu4_rows::measured_single_decode_device("gfx1151:xnack-", 32) &&
           !core::iu4_rows::measured_single_decode_device("gfx1150", 32) &&
           !core::iu4_rows::measured_single_decode_device("gfx1151", 64), "only measured device qualifies automatically");
    for (const unsigned rows : {7U, 8U}) {
        expect(core::iu4_rows::single_decode_applies(rows, 96U, cli_rows.effective, 2560U, true),
               "measured G96 output shape selected");
        expect(!core::iu4_rows::single_decode_applies(rows, 96U, cli_rows.effective, 2560U, false) &&
               !core::iu4_rows::single_decode_applies(rows, 96U, cli_rows.effective, 4096U, true) &&
               !core::iu4_rows::single_decode_applies(rows, 40U, cli_rows.effective, 2560U, true),
               "unqualified device, shape and losing regime keep split rows");
    }
    expect(core::iu4_rows::single_decode_applies(8U, 40U, force_rows.effective, 10240U, false),
           "diagnostic force remains available for losing and unqualified regimes");
    const auto row_receipt = decode_cli::effective_config_json(cli);
    expect(row_receipt.find("\"row_decode\":{\"requested\":\"auto\",\"effective\":\"auto\",\"enabled\":true") != std::string::npos &&
           row_receipt.find("pending-device-and-shape") != std::string::npos, "receipt reports automatic conditional plan");
    expect(decode_cli::effective_config_json(native).find("\"effective\":\"split\",\"enabled\":false,\"reason\":\"native-weights\"") !=
           std::string::npos, "receipt reports native row-decode disabled");
    using Reduction = core::iu4_rows::RowReduction;
    {
        const ScopedEnvironment reduction_env("STRIX_IU4_ROW_REDUCTION", "canonical");
        const ScopedEnvironment single_env("STRIX_IU4_R8_SINGLE_DECODE", "force");
        for (const char* setting : {"0", "force"}) {
            single_env.set(setting);
            const auto captured = decode_cli::requested_prefill_environment();
            const auto resolved = decode_cli::initialize_prefill_config({
                options_for({"--profile", "turbo", "--turbo-weights", "onfly"}), captured});
            const auto& turbo = resolved.options.turbo;
            expect(turbo.row_reduction.effective == Reduction::canonical &&
                   turbo.row_decode.effective == core::iu4_rows::parse_single_decode_policy(setting),
                   "actual startup environment reaches the IU4 resolver");
            expect(turbo.identity().find("iu4-g64g96-gc32-v1") != std::string::npos &&
                   decode_cli::effective_prefill_argv(resolved.options) != decode_cli::effective_prefill_argv(cli.options),
                   "captured canonical policy changes the cache identity");
            core::iu4_rows::configure_execution_policy({turbo.row_decode.effective, turbo.row_reduction.effective});
            single_env.set("auto");
            envcfg::record("STRIX_IU4_R8_SINGLE_DECODE", "auto", "dispatch-must-not-register");
            for (unsigned i = 0; i < 100U; ++i) {
                const auto& execution = core::iu4_rows::execution_policy();
                expect(execution.single_decode == turbo.row_decode.effective && execution.reduction == turbo.row_reduction.effective,
                       "dispatch policy stays identical to resolved startup despite later environment changes");
            }
            for (const auto& entry : envcfg::registered())
                if (entry.name == "STRIX_IU4_R8_SINGLE_DECODE")
                    expect(entry.value == "dispatch-must-not-register", "dispatch reads do not rewrite the environment registry");
        }
    }
    const auto canonical_cli = decode_cli::initialize_prefill_config({options_for({"--profile", "turbo", "--turbo-weights", "onfly"}),
        {{"STRIX_IU4_ROW_REDUCTION", "canonical"}}});
    const auto canonical_serve = decode_cli::initialize_prefill_config({options_for({"--profile", "turbo", "--turbo-weights", "onfly"}),
        {{"STRIX_IU4_ROW_REDUCTION", "canonical"}}});
    expect(canonical_cli.options.turbo.row_reduction.effective == Reduction::canonical &&
           canonical_cli.options.turbo.row_reduction.effective == canonical_serve.options.turbo.row_reduction.effective &&
           decode_cli::effective_prefill_argv(canonical_cli.options) == decode_cli::effective_prefill_argv(canonical_serve.options),
           "CLI and server share the canonical reduction contract and cache identity");
    const auto legacy_cli = decode_cli::initialize_prefill_config({options_for({"--profile", "turbo", "--turbo-weights", "onfly",
        "--turbo-onfly-groups=gdn_in,gdn_out"}), {{"STRIX_IU4_ROW_REDUCTION", "legacy"}}});
    expect(canonical_cli.options.turbo.identity().find("iu4-g64g96-gc32-v1") != std::string::npos &&
           canonical_cli.options.turbo.identity() == onfly_i4::resolve({}, no_env, true).identity(),
           "canonical reduction is the default numerical identity");
    expect(cli.options.turbo.row_reduction.effective == Reduction::canonical &&
           cli.options.turbo.identity() == std::string(onfly_i4::kIdentity) + "-g3-full-iu4-g64g96-gc32-v1",
           "default identity names the row-invariant contract");
    expect(legacy_cli.options.turbo.row_reduction.effective == Reduction::legacy &&
           legacy_cli.options.turbo.identity() == std::string(onfly_i4::kIdentity) + "-g3-full" &&
           decode_cli::effective_prefill_argv(legacy_cli.options) != decode_cli::effective_prefill_argv(cli.options),
           "explicit legacy keeps its historical identity and a separate cache identity");
    // MTP composes with the low-bit rows: the plan of every G64/G96 site is the same at 1..8 rows (verify windows), so
    // each row of a window sums the same K groups per wave in the same order as the one-row decode step.
    for (const unsigned groups : {16U, 32U, 40U, 48U, 64U, 96U, 128U, 144U}) {
        expect(core::iu4_rows::supports_groups(groups), "every planned K / 64 is a supported group count");
        // The rows kernel's static contract (hip_q8_rows_iu4.hpp project_rows_iu4_kernel) at every row count it serves.
        for (unsigned rows = 1U; rows <= 8U; ++rows)
            for (const auto reduction : {Reduction::legacy, Reduction::canonical}) {
                const auto p = core::iu4_rows::iu4_plan(rows, groups, reduction);
                expect(groups % p.GC == 0U && p.GC % p.S == 0U && (p.GC / p.S) % 2U == 0U && rows * p.GC * 128U <= 40U * 1024U &&
                           p.GC * 128U >= p.S * 256U,
                       "IU4 rows plan satisfies the kernel contract");
            }
        const auto one = core::iu4_rows::iu4_plan(1U, groups, core::iu4_rows::parse_row_reduction(""));
        for (unsigned rows = 2U; rows <= 8U; ++rows) {
            const auto plan = core::iu4_rows::iu4_plan(rows, groups, core::iu4_rows::parse_row_reduction(""));
            expect(plan.S == one.S && plan.GC == one.GC, "default reduction: verify-window rows reduce like the decode step");
        }
    }
    expect(onfly_i4::weight_format_value_option("--turbo-onfly-groups") && onfly_i4::weight_format_value_option("--turbo-onfly-scale-rule") &&
           onfly_i4::weight_format_inline_option("--turbo-onfly-groups=gdn_in") && !onfly_i4::weight_format_inline_option("--turbo-onfly-groupsx") &&
           !onfly_i4::weight_format_value_option("--turbo-onfly"), "onfly sub-switches are weight-format options (speculation neutral)");
    const auto canonical_native = decode_cli::initialize_prefill_config({options_for({}), {{"STRIX_IU4_ROW_REDUCTION", "canonical"}}});
    expect(!canonical_native.options.turbo.row_reduction.active && canonical_native.options.turbo.identity().empty() &&
           decode_cli::effective_prefill_argv(canonical_native.options) == decode_cli::effective_prefill_argv(native.options),
           "canonical request cannot change native arithmetic or historical argv");
    for (unsigned rows = 1U; rows <= 8U; ++rows) for (const unsigned groups : {64U, 96U}) {
        const auto plan = core::iu4_rows::iu4_plan(rows, groups, Reduction::canonical);
        expect(plan.S == 8U && plan.GC == 32U, "canonical reductions keep identical waves and K chunking at every row count");
    }
    expect(!core::iu4_rows::supports_groups(24U) && !core::iu4_rows::supports_groups(136U), "no plan, no IU4 dispatch");
    expect(core::iu4_rows::iu4_plan(8U, 48U).S == 4U && core::iu4_rows::iu4_plan(8U, 48U).GC == 24U &&
           core::iu4_rows::iu4_plan(1U, 16U).GC == 16U, "G48 runs two 24-group passes, G16 one pass, at every row count");
    expect(core::iu4_rows::iu4_plan(1U, 96U).GC == 96U && core::iu4_rows::iu4_plan(1U, 64U).GC == 64U &&
           core::iu4_rows::iu4_plan(8U, 96U).GC == 32U, "legacy row-dependent plan preserved");
    expect(decode_cli::effective_config_json(canonical_cli).find("\"contract\":\"iu4-g64g96-gc32-v1\",\"quality_gate_pending\":true") !=
           std::string::npos, "receipt names the pending-gate numerical contract");
    bool invalid_reduction = false;
    try { static_cast<void>(core::iu4_rows::parse_row_reduction("unknown")); }
    catch (const std::invalid_argument&) { invalid_reduction = true; }
    expect(invalid_reduction, "invalid reduction policy is refused");

    // Registry.
    int tensor = 0;
    const auto backing = std::make_shared<std::array<unsigned char, 8>>();
    auto* copy = backing->data();
    expect(q6p::iu4::find(&tensor) == nullptr && q6p::iu4::count() == 0, "registry empty");
    q6p::iu4::register_tensor(&tensor, {copy, 70, 192, backing});
    const auto found = q6p::iu4::find(&tensor);
    expect(found && found->rows == 70 && found->cols == 192 && q6p::iu4::count() == 1, "registered copy found");
    q6p::iu4::unregister_tensor(&tensor, copy + 1);
    expect(q6p::iu4::find(&tensor) != nullptr, "unregister of another owner's copy is a no-op");
    q6p::iu4::unregister_tensor(&tensor, copy);
    expect(q6p::iu4::find(&tensor) == nullptr && q6p::iu4::count() == 0, "retired");

    // Plain one-row decode detour: only single-row IU4 copies of a launchable shape, never the window-only copies.
    expect(!q6p::single_row_copy(&tensor, 2048, 70), "no copy keeps the incumbent one-row kernel");
    q6p::iu4::register_tensor(&tensor, {copy, 70, 2048, backing});
    expect(!q6p::single_row_copy(&tensor, 2048, 70), "a window-only IU4 copy keeps the incumbent one-row kernel");
    q6p::iu4::unregister_tensor(&tensor, copy);
    q6p::iu4::register_tensor(&tensor, {copy, 70, 2048, backing, q6p::iu4::Layout::tiled, false, true});
    expect(q6p::single_row_copy(&tensor, 2048, 70), "a single-row IU4 copy takes the one-row q8_rows site");
    expect(!q6p::single_row_copy(&tensor, 2048, 71) && !q6p::single_row_copy(&tensor, 4096, 70),
           "the one-row detour is shape checked");
    {
        const q6p::iu4::SuspendScope reference;
        expect(!q6p::single_row_copy(&tensor, 2048, 70), "prompt / reference rows keep the Q8_0 one-row kernel");
    }
    q6p::iu4::unregister_tensor(&tensor, copy);
    q6p::iu4::register_tensor(&tensor, {copy, 70, 192, backing, q6p::iu4::Layout::tiled, false, true});
    expect(!q6p::single_row_copy(&tensor, 192, 70), "K without an instantiated row plan keeps the incumbent kernel");
    q6p::iu4::unregister_tensor(&tensor, copy);
    expect(q6p::iu4::count() == 0, "single-row fixtures retired");

    // Rotated copies (iu4r-h256-v1): only the rows launcher (find_rows) sees them; plain consumers never do.
    q6p::iu4::register_tensor(&tensor, {copy, 70, 2048, backing, q6p::iu4::Layout::tiled_h256, false, true});
    expect(!q6p::iu4::find(&tensor) && !q6p::iu4::find_q4_g64(&tensor, 70, 2048), "a rotated copy is invisible to plain consumers");
    {
        const auto rows = q6p::iu4::find_rows(&tensor);
        expect(rows && rows->layout == q6p::iu4::Layout::tiled_h256, "the rows launcher finds the rotated copy");
    }
    expect(q6p::iu4::tiled_count() == 1U, "a rotated copy counts as a rows copy");
    expect(q6p::single_row_copy(&tensor, 2048, 70), "a single-row rotated copy takes the one-row q8_rows site");
    // A graph replay that captured this rows launch (GDN IU4 islands) stays live for the rotated copy, and only for it.
    expect(q6p::iu4::rows_copy_current(&tensor, copy), "a captured rotated rows copy is current");
    expect(!q6p::iu4::rows_copy_current(&tensor, copy + 1), "another base is not the captured copy");
    q6p::iu4::unregister_tensor(&tensor, copy);
    expect(!q6p::iu4::rows_copy_current(&tensor, copy), "a retired rotated copy is not current");
    expect(q6p::iu4::tiled_count() == 0U && q6p::iu4::count() == 0U, "rotated copy retired");
    q6p::iu4::register_tensor(&tensor, {copy, 70, 2048, backing, q6p::iu4::Layout::tiled, false, true});
    expect(q6p::iu4::rows_copy_current(&tensor, copy), "a captured plain rows copy is current");
    q6p::iu4::unregister_tensor(&tensor, copy);
    q6p::iu4::register_tensor(&tensor, {copy, 70, 256, backing, q6p::iu4::Layout::q4_g64});
    expect(!q6p::iu4::rows_copy_current(&tensor, copy), "a row Q4 copy is not a rows copy");
    q6p::iu4::unregister_tensor(&tensor, copy);

    q6p::iu4::register_tensor(&tensor, {copy, 70, 256, backing, q6p::iu4::Layout::q4_g64});
    expect(!q6p::iu4::find(&tensor) && !q6p::iu4::find_q4_g64(&tensor, 70, 128), "row Q4 is layout and shape checked");
    expect(!q6p::iu4::find_rows(&tensor), "row Q4 is not a rows-kernel copy");
    expect(q6p::iu4::find_q4_g64(&tensor, 70, 256) != nullptr, "row Q4 is visible to compatible decode sites");
    {
        const q6p::iu4::SuspendScope reference;
        expect(!q6p::iu4::find_q4_g64(&tensor, 70, 256), "row Q4 is suspended for reference arithmetic");
    }
    q6p::iu4::unregister_tensor(&tensor, copy);

    {
        using Storage = weight::Q4G64Storage;
        constexpr unsigned width = 256U;
        std::array<std::uint8_t, Storage::row_bytes(width)> row{};
        for (unsigned block = 0; block < 2U; ++block) {
            auto* data = row.data() + block * Storage::bytes;
            for (unsigned i = 0; i < Storage::low_bytes; ++i)
                data[i] = static_cast<std::uint8_t>((2U * i + block) % 16U | ((2U * i + 1U + block) % 16U) << 4U);
            for (unsigned group = 0; group < Storage::groups; ++group) {
                data[Storage::scale_offset + 2U * group] = static_cast<std::uint8_t>(block + group);
                data[Storage::scale_offset + 2U * group + 1U] = 0x3CU;
            }
        }
        const auto check_fragments = [&]<unsigned Count>() {
            for (unsigned k = 0; k < width; k += Count) {
                const auto* block = row.data() + (k / Storage::elements) * Storage::bytes;
                const unsigned local = k % Storage::elements;
                const core::weight_decode::Q4G64Fragment<Count> fragment(row.data(), k);
                expect(fragment.scale == Storage::scale_bits(block, local / Storage::group), "Q4 fragment group scale");
                for (unsigned j = 0; j < Count; ++j)
                    expect(static_cast<std::int8_t>(fragment.codes >> (8U * j)) == Storage::code(block, local + j),
                           "Q4 fragment sign extends the corresponding nibble");
            }
        };
        check_fragments.template operator()<4U>();
        check_fragments.template operator()<8U>();
    }

    {  // BF16 -> Q8_0 load-time transcode (core::convert_bf16_q8_0 runs quantise_q8_0_block): ggml quantize_row_q8_0_ref
        // rule against an independent oracle (exhaustive nearest FP16 for d, round half away from zero for q).
        constexpr std::size_t BN = 3U, BK = 96U;
        std::vector<std::uint16_t> wb(BN * BK);
        std::uint32_t bseed = 77U;
        for (auto& v : wb) {
            const float f = (static_cast<float>(lcg(bseed) % 20001U) - 10000.0f) * 1e-5f * (1.0f + static_cast<float>(lcg(bseed) % 7U));
            std::uint32_t u;
            std::memcpy(&u, &f, 4);
            v = static_cast<std::uint16_t>(u >> 16U);  // truncation is fine: any BF16 value is a valid input
        }
        for (std::size_t j = 0; j < 32U; ++j) wb[32U + j] = 0U;  // an all-zero block -> d = 0, q = 0
        const auto bq8 = core::onfly::bf16_to_q8_0_host(wb.data(), BN, BK);
        expect(bq8.size() == BN * (BK / 32U) * 34U, "bf16 -> q8_0 size");
        bool same = true;
        for (std::size_t b = 0; b < BN * (BK / 32U) && same; ++b) {
            float x[32], amax = 0.0f;
            for (unsigned j = 0; j < 32U; ++j) {
                x[j] = core::onfly::bf16_bits_to_f32(wb[b * 32U + j]);
                amax = std::fmax(amax, std::fabs(x[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            const std::uint16_t dh = oracle_f16(d);
            same = bq8[b * 34U] == (dh & 0xffU) && bq8[b * 34U + 1U] == (dh >> 8U);
            for (unsigned j = 0; j < 32U && same; ++j) {
                const long q = std::lround(static_cast<double>(x[j] * id));
                same = static_cast<std::int8_t>(bq8[b * 34U + 2U + j]) == q && q >= -127 && q <= 127;
            }
        }
        expect(same, "bf16 -> q8_0 equals the independent ggml-rule oracle");
        bool zero = bq8[34U] == 0U && bq8[35U] == 0U;
        for (unsigned j = 0; j < 32U; ++j) zero = zero && bq8[36U + j] == 0U;
        expect(zero, "all-zero block -> d 0, q 0");
    }

    {
        // Calibration tap site ids (last: the tap stays open for the process): a partly copied launch (GDN input:
        // qkv and z copied, beta and alpha Q8_0 without a copy) records for its copied segments in segment order; a
        // non-Q8_0 segment is never named; a launch without a named segment records nothing.
        namespace fs = std::filesystem;
        const auto dir = fs::temp_directory_path() / "strix-onfly-i4-tests-tap";
        std::error_code ec;
        fs::remove_all(dir, ec);
        q6p::iu4::tap_open(dir.string());
        static const unsigned char qkv[1] = {}, z[1] = {}, beta[1] = {}, alpha[1] = {};
        const auto id_qkv = q6p::iu4::tap_name(qkv, "blk.0.attn_qkv.weight", 8192U, 2048U);
        const auto id_z = q6p::iu4::tap_name(z, "blk.0.attn_gate.weight", 4096U, 2048U);
        const unsigned char* const site[4] = {qkv, z, beta, alpha};
        const std::uint32_t q8_types[4] = {0U, 0U, 0U, 0U}, typed[4] = {0U, 12U, 0U, 0U};
        std::uint32_t ids[4] = {};
        const unsigned named = q6p::iu4::tap_site_ids(site, q8_types, 4U, ids);
        expect(named == 2U && ids[0] == id_qkv && ids[1] == id_z && id_qkv != id_z,
               "a partly copied site records for its copied segments, in segment order");
        expect(q6p::iu4::tap_site_ids(site, typed, 4U, ids) == 1U && ids[0] == id_qkv,
               "a non-Q8_0 segment is never named");
        expect(q6p::iu4::tap_site_ids(site + 2, q8_types, 2U, ids) == 0U, "a site without a copy records nothing");
    }

#if defined(__linux__)
    {  // head_q4 codes the Q8_0 bytes of the model FILE at the tensor's offset (not a runtime binding address)
        constexpr std::uint64_t rows = 3, width = 128, offset = 100, row_q8 = width / 32U * 34U;
        std::vector<std::uint8_t> file_q8(rows * row_q8);
        for (std::size_t b = 0; b < file_q8.size() / 34U; ++b) {
            file_q8[b * 34U] = 0x00; file_q8[b * 34U + 1U] = static_cast<std::uint8_t>(b % 2U ? 0x3c : 0x38);  // fp16 1.0 / 0.5
            for (std::size_t j = 0; j < 32U; ++j)
                file_q8[b * 34U + 2U + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(((b * 37U + j * 11U) % 255U) - 127U));
        }
        const auto path = std::filesystem::temp_directory_path() / "strix-head-q4-from-file.bin";
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            const std::vector<char> pad(offset, '\x5a'), tail(64, '\x33');
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            out.write(reinterpret_cast<const char*>(file_q8.data()), static_cast<std::streamsize>(file_q8.size()));
            out.write(tail.data(), static_cast<std::streamsize>(tail.size()));
        }
        AllocationGenerationSource generations;
        {
            const auto mapped = MappedModelFile::open_read_only(path, "head.bin", generations);
            ManifestTensor head;
            head.name = "output.weight";
            head.dimensions = {width, rows};
            head.ggml_type = 8U;
            head.byte_size = file_q8.size();
            head.absolute_offset = offset;
            const auto coded = qwen_head_q4_from_file(mapped, head);
            std::vector<std::uint8_t> want(weight::Q4G64Storage::row_bytes(width) * rows);
            const auto status = weight::transcode_q8_0_lowbit(std::as_bytes(std::span(file_q8)), rows, width,
                weight::kQ4G64WeightStorage, std::as_writable_bytes(std::span(want)));
            expect(static_cast<bool>(status) && coded == want, "head_q4 codes the file bytes at the tensor offset");
            head.absolute_offset = mapped.bytes() - 8U;
            bool refused = false;
            try { static_cast<void>(qwen_head_q4_from_file(mapped, head)); } catch (const std::out_of_range&) { refused = true; }
            expect(refused, "a head range beyond the file is refused before any code is produced");
        }
        std::filesystem::remove(path);
    }
#endif

    if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
    std::cout << "onfly i4 host tests passed\n";
    return 0;
}
