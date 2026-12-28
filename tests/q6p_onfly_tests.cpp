// Host checks of the load-time Q8_0 -> Q6P32 requantisation (src/core/q6p_onfly.hpp) used by the FAST decode row
// decode_q6p, and of the Qwen tensor selection / census (include/strix/hip_onfly_q6p.hpp).
#include "core/q6p_onfly.hpp"
#include "strix/hip_onfly_q6p.hpp"
#include "strix/q6p_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

namespace {
namespace co = strix::core::onfly;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

struct Lcg {  // platform-independent stream
    std::uint32_t state;
    float uniform() {
        state = state * 1664525U + 1013904223U;
        return static_cast<float>(state >> 8U) * 0x1p-24F;
    }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0F) * 1.7320508F; }
};

// Q8_0 block of w (d = amax / 127 as an f16, codes rint(w / d)), the form of a production Q8_0 tensor.
void q8_block(const float (&w)[32], std::uint8_t* out) {
    float amax = 0.0F;
    for (float v : w) amax = std::fmax(amax, std::fabs(v));
    const std::uint16_t bits = co::f32_to_f16_bits(amax / 127.0F);
    const float d = co::f16_bits_to_f32(bits);
    std::memcpy(out, &bits, 2U);
    for (unsigned e = 0; e < 32U; ++e) {
        const float q = d != 0.0F ? std::nearbyint(w[e] / d) : 0.0F;
        out[2U + e] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(std::fmax(-127.0F, std::fmin(127.0F, q)))));
    }
}
float block_d(const std::uint8_t* b) {
    std::uint16_t bits;
    std::memcpy(&bits, b, 2U);
    return co::f16_bits_to_f32(bits);
}
float block_w(const std::uint8_t* b, unsigned e) { return block_d(b) * static_cast<float>(static_cast<std::int8_t>(b[2U + e])); }

void chunked_layout_matches_two_pass() {
    namespace q8 = strix::q8_decode;
    // Exercise every possible final chunk, including a partial four-row input tile.
    for (std::uint32_t tail = 0; tail < 8; ++tail) {
        const auto matrix = q8::Matrix::from_shape((8U + tail) * 32U, 5U + tail % 4U);
        const auto cols = matrix.blocks * 32U;
        std::vector<std::uint8_t> source(matrix.bytes()), coded(matrix.bytes());
        std::vector<std::uint8_t> staged(matrix.staging_bytes());
        Lcg rng{123U + tail};
        for (std::size_t offset = 0; offset < source.size(); offset += co::kQ8Block) {
            float values[32];
            for (float& x : values) x = rng.normal();
            q8_block(values, source.data() + offset);
            if ((offset / co::kQ8Block) % 3U == 0) {
                for (std::size_t j = 2; j < co::kQ8Block; ++j)
                    source[offset + j] = static_cast<std::uint8_t>((source[offset + j] & 63U) - 32U);
            }
        }
        auto planes = source;
        q8::repack_in_place(matrix, planes, staged, q8::Layout::planes4);
        for (const auto rule : {co::Q6Weight::magnitude2, co::Q6Weight::uniform}) {
            const auto count = co::requantize_q8_0_rows_q6(source.data(), cols, 0, matrix.rows, coded.data(), rule);
            std::vector<std::uint8_t> expected(strix::q6p::q6p32_bytes(matrix.rows, cols));
            check(strix::q6p::to_q6p32(coded.data(), matrix.rows, cols, expected.data()), "control pack failed");
            for (auto layout : {q8::Layout::native, q8::Layout::planes4}) {
                const auto& input = layout == q8::Layout::native ? source : planes;
                std::vector<std::uint8_t> guarded(expected.size() + 2U, 0xcc);
                auto out = std::span(guarded).subspan(1, expected.size());
                std::uint64_t left = 0, right = 0;
                check(co::pack_q6p32_rows(matrix, layout, input, out, 3, matrix.rows, rule, right) &&
                      co::pack_q6p32_rows(matrix, layout, input, out, 0, 3, rule, left), "chunked pack failed");
                check(left + right == count && std::equal(expected.begin(), expected.end(), out.begin()) &&
                      guarded.front() == 0xcc && guarded.back() == 0xcc, "split conversion bytes or verbatim count differ");
                check(!co::pack_q6p32_rows(matrix, layout, input, out.first(out.size() - 1), 0, 1, rule, left),
                      "short output accepted");
            }
        }
    }
}

void verbatim_blocks_are_identical() {
    // An emulated checkpoint: every code already in [-32, 31] (zero block and all-zero codes included).
    constexpr std::uint64_t rows = 3, cols = 64;
    std::vector<std::uint8_t> q8(rows * cols / 32U * 34U), out(q8.size()), q6(strix::q6p::q6p32_bytes(rows, cols)), back(q8.size());
    Lcg rng{7U};
    for (std::uint64_t b = 0; b < rows * cols / 32U; ++b) {
        auto* block = q8.data() + b * 34U;
        const auto bits = static_cast<std::uint16_t>(b == 0 ? 0U : co::f32_to_f16_bits(0.01F * static_cast<float>(b)));
        std::memcpy(block, &bits, 2U);
        for (unsigned e = 0; e < 32U; ++e) {
            const int q = b == 1 ? 0 : static_cast<int>(rng.uniform() * 64.0F) - 32;
            block[2U + e] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q < -32 ? -32 : q > 31 ? 31 : q));
        }
    }
    const auto verbatim = co::requantize_q8_0_rows_q6(q8.data(), cols, 0, rows, out.data());
    check(verbatim == rows * cols / 32U, "every 6-bit block is copied verbatim");
    check(out == q8, "verbatim conversion keeps the bytes (pack path identity)");
    check(strix::q6p::to_q6p32(out.data(), rows, cols, q6.data()), "verbatim result lays out as Q6P32");
    strix::q6p::to_q8_0(q6.data(), rows, cols, back.data());
    check(back == q8, "Q6P32 round trip returns the emulated Q8_0 bytes");
}

// Every valid code at every lane, including the final short 256-weight chunk.
void exhaustive_pack_layout() {
    constexpr std::uint64_t rows = 64U, cols = 288U, blocks = cols / 32U;
    std::vector<std::uint8_t> q8(rows * blocks * 34U), back(q8.size());
    std::vector<std::uint8_t> q6(strix::q6p::q6p32_bytes(rows, cols));
    for (std::uint64_t row = 0; row < rows; ++row)
        for (std::uint64_t b = 0; b < blocks; ++b) {
            auto* p = q8.data() + (row * blocks + b) * 34U;
            p[0] = static_cast<std::uint8_t>(row + b);
            p[1] = static_cast<std::uint8_t>(0x30U + b);
            for (unsigned e = 0; e < 32U; ++e) {
                const int code = static_cast<int>((row + b + e) % 64U) - 32;
                p[2U + e] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
            }
        }
    check(strix::q6p::to_q6p32(q8.data(), rows, cols, q6.data()), "all six-bit codes pack");
    strix::q6p::to_q8_0(q6.data(), rows, cols, back.data());
    check(back == q8, "all codes and scale bytes survive full and short chunk packing");
}

void requantised_blocks() {
    constexpr std::uint64_t rows = 64, cols = 2560;
    const std::uint64_t blocks = rows * cols / 32U;
    std::vector<std::uint8_t> q8(blocks * 34U), out(q8.size()), q6(strix::q6p::q6p32_bytes(rows, cols)), back(q8.size());
    Lcg rng{12345U};
    for (std::uint64_t b = 0; b < blocks; ++b) {
        float w[32];
        const float scale = 0.002F + 0.03F * rng.uniform();
        for (auto& v : w) v = scale * rng.normal();
        if (b % 97U == 0U) w[b % 32U] *= 6.0F;  // outlier blocks
        q8_block(w, q8.data() + b * 34U);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto verbatim = co::requantize_q8_0_rows_q6(q8.data(), cols, 0, rows, out.data());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("requantise: %llu blocks (%llu verbatim) in %.3f s = %.1f MB/s of Q8_0 per thread\n",
        static_cast<unsigned long long>(blocks), static_cast<unsigned long long>(verbatim), seconds,
        static_cast<double>(q8.size()) / 1e6 / seconds);
    check(verbatim < blocks / 10U, "production-like Q8_0 blocks need requantisation");
    bool range = true, bound = true;
    double err = 0.0, err_rtn = 0.0, energy = 0.0, werr = 0.0, werr_rtn = 0.0;
    for (std::uint64_t b = 0; b < blocks; ++b) {
        const auto* in = q8.data() + b * 34U;
        const auto* o = out.data() + b * 34U;
        const float d = block_d(o);
        float amax = 0.0F;
        for (unsigned e = 0; e < 32U; ++e) amax = std::fmax(amax, std::fabs(block_w(in, e)));
        const float drtn = co::f16_bits_to_f32(co::f32_to_f16_bits(amax / 31.0F));
        for (unsigned e = 0; e < 32U; ++e) {
            const int q = static_cast<std::int8_t>(o[2U + e]);
            range = range && q >= co::kQ6Min && q <= co::kQ6Max;
            const float w = block_w(in, e), r = w - d * static_cast<float>(q);
            // Unclipped codes are rint(w / d) against the stored f16 scale: at most half a step away.
            if (d != 0.0F && std::fabs(w / d) <= 31.5F) bound = bound && std::fabs(r) <= 0.5F * std::fabs(d) * (1.0F + 1e-5F) + 1e-12F;
            const float rr = drtn != 0.0F ? w - drtn * std::fmax(-31.0F, std::fmin(31.0F, std::nearbyint(w / drtn))) : w;
            err += static_cast<double>(r) * r;
            err_rtn += static_cast<double>(rr) * rr;
            werr += static_cast<double>(w) * w * r * r;
            werr_rtn += static_cast<double>(w) * w * rr * rr;
            energy += static_cast<double>(w) * w;
        }
    }
    const double rel = std::sqrt(err / energy), rel_rtn = std::sqrt(err_rtn / energy);
    std::printf("relative RMS error: search %.5f, plain RTN amax/31 %.5f\n", rel, rel_rtn);
    check(range, "every code lies in [-32, 31]");
    check(bound, "unclipped weights stay within half a step of the stored scale");
    std::printf("w^2-weighted error ratio search / RTN: %.4f\n", werr / werr_rtn);
    check(werr <= werr_rtn * 1.05, "the w^2-weighted search is no worse than plain RTN (amax / 31)");
    check(rel <= rel_rtn * 1.25, "plain error stays at the RTN level");
    check(rel < 0.03, "6-bit error level (relative RMS < 3 %)");
    check(strix::q6p::to_q6p32(out.data(), rows, cols, q6.data()), "requantised tensor lays out as Q6P32");
    strix::q6p::to_q8_0(q6.data(), rows, cols, back.data());
    check(back == out, "Q6P32 layout round trip is lossless");
    // Row ranges are independent (the loader splits rows across threads).
    std::vector<std::uint8_t> split(q8.size());
    (void)co::requantize_q8_0_rows_q6(q8.data(), cols, 0, 17, split.data());
    (void)co::requantize_q8_0_rows_q6(q8.data(), cols, 17, rows, split.data());
    check(split == out, "row-range split gives the same bytes");

    // q6p32-mse-v2 (uniform weight, wider clip grid): codes in range, the same verbatim rule, the same row-split
    // independence, and a lower plain (isotropic-input) squared error than the w^2 rule and plain RTN.
    std::vector<std::uint8_t> uni(q8.size()), uni_split(q8.size());
    const auto uni_verbatim = co::requantize_q8_0_rows_q6(q8.data(), cols, 0, rows, uni.data(), co::Q6Weight::uniform);
    check(uni_verbatim == verbatim, "uniform rule copies the same 6-bit blocks verbatim");
    double err_uni = 0.0;
    bool uni_range = true;
    for (std::uint64_t b = 0; b < blocks; ++b) {
        const auto* in = q8.data() + b * 34U;
        const auto* o = uni.data() + b * 34U;
        const float d = block_d(o);
        for (unsigned e = 0; e < 32U; ++e) {
            const int q = static_cast<std::int8_t>(o[2U + e]);
            uni_range = uni_range && q >= co::kQ6Min && q <= co::kQ6Max;
            const float r = block_w(in, e) - d * static_cast<float>(q);
            err_uni += static_cast<double>(r) * r;
        }
    }
    std::printf("plain squared error ratio uniform / w^2: %.4f, uniform / RTN: %.4f\n", err_uni / err, err_uni / err_rtn);
    check(uni_range, "uniform rule: every code lies in [-32, 31]");
    check(err_uni < err, "uniform rule: lower plain squared error than the w^2 rule");
    check(err_uni < err_rtn, "uniform rule: lower plain squared error than plain RTN (amax / 31)");
    check(co::q6_method(co::Q6Weight::uniform) == "q6p32-mse-v2" && co::q6_method(co::Q6Weight::magnitude2) == co::kQ6Method,
        "rule identities");
    (void)co::requantize_q8_0_rows_q6(q8.data(), cols, 0, 29, uni_split.data(), co::Q6Weight::uniform);
    (void)co::requantize_q8_0_rows_q6(q8.data(), cols, 29, rows, uni_split.data(), co::Q6Weight::uniform);
    check(uni_split == uni, "uniform rule: row-range split gives the same bytes");
    check(strix::q6p::to_q6p32(uni.data(), rows, cols, q6.data()), "uniform-rule tensor lays out as Q6P32");
}

strix::ManifestTensor tensor(const char* name, std::uint32_t type, std::uint64_t k, std::uint64_t n) {
    strix::ManifestTensor t;
    t.name = name;
    t.ggml_type = type;
    t.dimensions = {k, n};
    t.byte_size = type == 8U ? n * (k / 32U) * 34U : n * k;
    return t;
}

void qwen_selection_and_census() {
    namespace s = strix;
    check(s::qwen_onfly_q6p_candidate(tensor("blk.0.attn_qkv.weight", 8U, 2560, 12288)), "GDN in is selected");
    check(s::qwen_onfly_q6p_candidate(tensor("blk.3.attn_output.weight", 8U, 4096, 2560)), "QSA output is selected");
    check(s::qwen_onfly_q6p_candidate(tensor("blk.0.ssm_out.weight", 8U, 4096, 2560)), "GDN out is selected");
    check(s::qwen_onfly_q6p_candidate(tensor("blk.0.ffn_down_shexp.weight", 8U, 512, 2560)), "shared expert is selected");
    check(s::qwen_onfly_q6p_candidate(tensor("output.weight", 8U, 2560, 151936)), "LM head is selected");
    check(!s::qwen_onfly_q6p_candidate(tensor("blk.0.ffn_gate_exps.weight", 8U, 2560, 512)), "routed experts are not selected");
    check(!s::qwen_onfly_q6p_candidate(tensor("blk.0.attn_qkv.weight", 12U, 2560, 12288)), "a non-Q8_0 tensor is not selected");
    check(!s::qwen_onfly_q6p_candidate(tensor("blk.0.hc_proj.weight", 8U, 2560, 2560)), "HC stays Q8_0");
    s::ModelManifest manifest;
    manifest.tensors = {tensor("blk.0.attn_qkv.weight", 8U, 2560, 12288), tensor("output.weight", 8U, 2560, 151936),
        tensor("blk.0.ffn_gate_exps.weight", 8U, 2560, 512)};
    const auto plan = s::plan_onfly_q6p(manifest, &s::qwen_onfly_q6p_candidate);
    const std::uint64_t copy = s::q6p::q6p32_bytes(12288, 2560) + s::q6p::q6p32_bytes(151936, 2560);
    check(plan.tensors == 2U && plan.device_bytes == copy, "census counts the selected copies");
    check(plan.source_bytes == manifest.tensors[0].byte_size + manifest.tensors[1].byte_size, "census counts the Q8_0 source");
    check(plan.device_bytes * 34U == plan.source_bytes * 26U, "Q6P32 copies are 26/34 of the Q8_0 bytes");
    check(plan.setup_host_bytes == manifest.tensors[1].byte_size + s::q6p::q6p32_bytes(151936, 2560), "host staging = largest tensor");
    check(s::plan_onfly_q6p(manifest, nullptr).device_bytes == 0U, "off: no copies");
}
void lossy_copies_hidden_from_exact_golden() {
    namespace q6p = strix::q6p;
    static const unsigned char lossy_original[64] = {}, exact_original[64] = {}, copy[64] = {};
    q6p::register_tensor(lossy_original, {copy, 2U, 32U, q6p::Kind::q6p32, true});
    q6p::register_tensor(exact_original, {copy, 2U, 32U, q6p::Kind::q6p32, false});
    check(q6p::find(lossy_original) && q6p::registered(lossy_original), "a lossy copy serves decode");
    {
        const q6p::iu4::SuspendScope golden;
        check(!q6p::find(lossy_original) && !q6p::registered(lossy_original), "the exact golden replay does not see a lossy copy");
        check(q6p::find(exact_original) && q6p::registered(exact_original), "an exact (pack) copy stays visible to the golden");
    }
    check(q6p::find(lossy_original) != nullptr, "the lossy copy returns after the golden scope");
    q6p::unregister_tensor(lossy_original, copy);
    q6p::unregister_tensor(exact_original, copy);
}
// The cohort planner's lossy-registration term counts only copies a Q8 row form reads (Q6P32 kinds): a BF16 router copy
// (of an F32 original) leaves the exact wide rows admitted.
void q8_copy_count_ignores_bf16_router_copies() {
    namespace q6p = strix::q6p;
    static const unsigned char router_original[64] = {}, q8_original[64] = {}, tiled_original[64] = {}, copy[64] = {};
    const auto base = q6p::q8_copy_count();
    q6p::register_tensor(router_original, {copy, 2U, 32U, q6p::Kind::bf16});
    check(q6p::q8_copy_count() == base, "a BF16 router copy is not a Q8 copy");
    check(q6p::registered_count() >= 1U, "the BF16 copy is registered");
    q6p::register_tensor(q8_original, {copy, 2U, 32U, q6p::Kind::q6p32, true});
    q6p::register_tensor(tiled_original, {copy, 2U, 32U, q6p::Kind::q6p32_tiled});
    check(q6p::q8_copy_count() == base + 2U, "Q6P32 and tiled Q6P32 copies count");
    q6p::unregister_tensor(q8_original, copy);
    q6p::unregister_tensor(tiled_original, copy);
    q6p::unregister_tensor(router_original, copy);
    check(q6p::q8_copy_count() == base, "unregistered copies leave the count");
}

// The lossy copies run only in a lossy tier; an explicit request under EXACT / quality refuses (never silently changes
// EXACT ids: t2 11-30 showed the unguarded switch converting under --profile exact).
void tier_admission() {
    using strix::OnflyQ6pAdmission;
    for (unsigned mask = 0U; mask < 16U; ++mask) {
        const bool requested = (mask & 1U) != 0U, lossy = (mask & 2U) != 0U, registry = (mask & 4U) != 0U,
                   pack = (mask & 8U) != 0U;
        const auto a = strix::admit_onfly_q6p(requested, lossy, registry, pack);
        const auto want = !requested || !registry || pack ? OnflyQ6pAdmission::off
            : lossy ? OnflyQ6pAdmission::on : OnflyQ6pAdmission::refused;
        check(a == want, "decode Q6P32 tier admission table");
        check(!(a == OnflyQ6pAdmission::on && !lossy), "EXACT / quality never run the lossy copies");
    }
}

void q6p_slice_lookup_matches_row_shares() {
    namespace q6p = strix::q6p;
    constexpr std::uint32_t rows = 16U, cols = 64U;
    constexpr std::size_t q8_row = (cols / 32U) * 34U;
    constexpr std::size_t q6_row = q6p::q6p32_bytes(1U, cols);
    static const unsigned char q8_buf[rows * q8_row] = {};
    static const unsigned char q6_buf[rows * q6_row] = {};
    q6p::register_tensor(q8_buf, {q6_buf, rows, cols, q6p::Kind::q6p32, true});
    const auto r0 = q6p::find_q6p32_slice(q8_buf, 8U, cols, false);
    check(r0 && r0->base == q6_buf && r0->rows == 8U && r0->cols == cols, "TP rank-0 half slice resolves to base");
    const auto r1 = q6p::find_q6p32_slice(q8_buf + 8U * q8_row, 8U, cols, false);
    check(r1 && r1->base == q6_buf + 8U * q6_row && r1->rows == 8U && r1->cols == cols,
          "TP rank-1 half slice resolves to shifted Q6P32 base");
    const auto full = q6p::find_q6p32_slice(q8_buf, rows, cols, false);
    check(full && full->base == q6_buf && full->rows == rows, "full tensor resolves through slice lookup");
    check(!q6p::find_q6p32_slice(q8_buf + 1U, 8U, cols, false), "unaligned offset rejected");
    check(!q6p::find_q6p32_slice(q8_buf + 10U * q8_row, 8U, cols, false), "overflowing row range rejected");
    check(!q6p::find_q6p32_slice(q8_buf, 8U, cols + 32U, false), "mismatched column count rejected");
    {
        const q6p::iu4::SuspendScope golden;
        check(!q6p::find_q6p32_slice(q8_buf + 8U * q8_row, 8U, cols, false), "golden scope hides lossy slice");
    }
    q6p::unregister_tensor(q8_buf, q6_buf);
    check(!q6p::find_q6p32_slice(q8_buf + 8U * q8_row, 8U, cols, false), "unregistered slice returns nullopt");
}
}  // namespace

int main() {
    tier_admission();
    lossy_copies_hidden_from_exact_golden();
    q8_copy_count_ignores_bf16_router_copies();
    q6p_slice_lookup_matches_row_shares();
    verbatim_blocks_are_identical();
    chunked_layout_matches_two_pass();
    exhaustive_pack_layout();
    requantised_blocks();
    qwen_selection_and_census();
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("q6p onfly tests: all passed\n");
    return 0;
}
