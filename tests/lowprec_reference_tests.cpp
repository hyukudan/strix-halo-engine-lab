#include "strix/lowprec/reference.hpp"

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace strix::lowprec;

constexpr Operand grouped(Format format, unsigned width, ScaleEncoding scale = ScaleEncoding::fp32) {
    return {format, {ScaleGranularity::group, scale, width}};
}

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool bits_equal(float left, float right) {
    return std::bit_cast<std::uint32_t>(left) == std::bit_cast<std::uint32_t>(right);
}

OperandView operand_view(const void* data, const void* scales = nullptr) {
    OperandView view;
    view.data = data;
    view.scales = scales;
    return view;
}

void scalar_packing() {
    const auto bf16 = pack_reference({Format::bf16}, std::array{1.0F + 0x1p-8F, 1.0F + 0x1.8p-7F, -0.0F}, 1, 3);
    check(bf16.codes == std::vector<std::uint8_t>{0x80, 0x3f, 0x82, 0x3f, 0, 0x80},
          "BF16 ties or little-endian bytes");
    const auto fp16 = pack_reference({Format::fp16},
        std::array{1.0F + 0x1p-11F, 1.0F + 0x1.8p-10F, -0.0F, 0x1p-24F, 65520.0F}, 1, 5);
    check(fp16.codes == std::vector<std::uint8_t>{0, 0x3c, 2, 0x3c, 0, 0x80, 1, 0, 0, 0x7c},
          "FP16 ties, subnormal, or overflow bytes");
    const auto f16_values = unpack_reference(fp16.operand, fp16.view(), 1, 5);
    check(bits_equal(f16_values[2], -0.0F) && f16_values[3] == 0x1p-24F && std::isinf(f16_values[4]),
          "FP16 special values did not widen correctly");

    const auto float_bits = std::uint32_t{0xffc12345};
    const auto fp32 = pack_reference({Format::fp32}, std::array{std::bit_cast<float>(float_bits), -0.0F}, 1, 2);
    check(fp32.codes == std::vector<std::uint8_t>{0x45, 0x23, 0xc1, 0xff, 0, 0, 0, 0x80},
          "FP32 packing changed NaN payload or zero sign");
    const auto f32_values = unpack_reference(fp32.operand, fp32.view(), 1, 2);
    check(std::bit_cast<std::uint32_t>(f32_values[0]) == float_bits && bits_equal(f32_values[1], -0.0F),
          "FP32 unpack changed bits");

    const auto e4 = pack_reference({Format::fp8_e4m3}, std::array{1.0625F, 1.1875F, -0.0F, 500.0F, 0x1p-9F}, 1, 5);
    check(e4.codes == std::vector<std::uint8_t>{0x38, 0x3a, 0x80, 0x7e, 1}, "E4M3 packing");
    const auto e4_values = unpack_reference(e4.operand, e4.view(), 1, 5);
    check(e4_values[0] == 1.0F && e4_values[1] == 1.25F && bits_equal(e4_values[2], -0.0F) &&
          e4_values[3] == 448.0F && e4_values[4] == 0x1p-9F, "E4M3 widening");

    const auto e5 = pack_reference({Format::fp8_e5m2},
        std::array{1.125F, 1.375F, -0.0F, 0x1p-17F, 0x1.8p-16F, 61439.0F, 61440.0F}, 1, 7);
    check(e5.codes == std::vector<std::uint8_t>{0x3c, 0x3e, 0x80, 0, 2, 0x7b, 0x7c}, "E5M2 packing");
    const auto e5_values = unpack_reference(e5.operand, e5.view(), 1, 7);
    check(e5_values[1] == 1.5F && e5_values[4] == 0x1p-15F && e5_values[5] == 57344.0F &&
          std::isinf(e5_values[6]), "E5M2 widening");
}

void scaled_packing() {
    const auto i4 = pack_reference(grouped(Format::int4, 4), std::array{7.0F, -7.0F, 2.5F, 3.5F, -7.0F}, 1, 5);
    check(i4.codes == std::vector<std::uint8_t>{0x97, 0x42, 0x09}, "I4 nibbles, rounding, or odd tail");
    check(i4.scales == std::vector<std::uint8_t>{0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f}, "I4 scale bytes");
    check(unpack_reference(i4.operand, i4.view(), 1, 5) == std::vector<float>{7, -7, 2, 4, -7}, "I4 unpack");
    const auto i8 = pack_reference(grouped(Format::int8, 4, ScaleEncoding::fp16),
                                   std::array{127.0F, -127.0F, 2.5F, -3.5F}, 1, 4);
    check(i8.codes == std::vector<std::uint8_t>{127, 129, 2, 252}, "I8 signed codes or rounding");
    check(i8.scales == std::vector<std::uint8_t>{0, 0x3c}, "I8 FP16 scale bytes");
    check(unpack_reference(i8.operand, i8.view(), 1, 4) == std::vector<float>{127, -127, 2, -4}, "I8 unpack");

    const auto channel = pack_reference({Format::int8, {ScaleGranularity::channel, ScaleEncoding::fp32}},
                                        std::array{127.0F, 254.0F, -127.0F, -254.0F}, 2, 2);
    check(channel.scales.size() == 8 && channel.scale_stride == 0U &&
          unpack_reference(channel.operand, channel.view(), 2, 2) == std::vector<float>{127, 254, -127, -254},
          "column-indexed scale plane");
    const auto fp8 = pack_reference(grouped(Format::fp8_e4m3, 2, ScaleEncoding::e8m0),
                                   std::array{448.0F, 256.0F, 896.0F, -512.0F}, 1, 4);
    check(fp8.scales == std::vector<std::uint8_t>{127, 128} &&
          fp8.codes == std::vector<std::uint8_t>{0x7e, 0x78, 0x7e, 0xf8}, "E8M0 scale or scaled E4M3 bytes");
    check(unpack_reference(fp8.operand, fp8.view(), 1, 4) == std::vector<float>{448, 256, 896, -512},
          "E8M0 scaled E4M3 values");

    const int saved_mode = std::fegetround();
    check(std::fesetround(FE_UPWARD) == 0, "set non-nearest rounding");
    const auto same = pack_reference(i8.operand, std::array{127.0F, -127.0F, 2.5F, -3.5F}, 1, 4);
    const int restored_mode = std::fegetround();
    (void)std::fesetround(saved_mode);
    check(restored_mode == FE_UPWARD && same.codes == i8.codes && same.scales == i8.scales, "rounding mode isolation");
}

void nvfp4_packing() {
    const auto zero = pack_reference({Format::nvfp4}, std::array<float, 16>{}, 1, 16);
    check(zero.codes == std::vector<std::uint8_t>(8) && zero.scales == std::vector<std::uint8_t>{0} &&
          zero.outer_scales == std::vector<float>{1.0F}, "NVFP4 zero block storage");
    check(unpack_reference(zero.operand, zero.view(), 1, 16) == std::vector<float>(16), "NVFP4 zero decode");
    const auto tail = pack_reference({Format::nvfp4}, std::array<float, 17>{}, 1, 17);
    check(tail.code_stride == 9U && tail.scale_stride == 2U &&
          unpack_reference(tail.operand, tail.view(), 1, 17) == std::vector<float>(17), "NVFP4 partial block");

    const std::array<std::uint8_t, 8> codes{0x81, 0xf7, 0x65, 0x43};
    const std::uint8_t block_scale = 0x40;
    const float outer_scale = 0.25F;
    auto view = operand_view(codes.data(), &block_scale);
    view.outer_scales = &outer_scale;
    const auto decoded = unpack_reference({Format::nvfp4}, view, 1, 16);
    check(decoded[0] == 0.25F && bits_equal(decoded[1], -0.0F) && decoded[2] == 3.0F && decoded[3] == -3.0F &&
          decoded[4] == 1.5F && decoded[5] == 2.0F && decoded[6] == 0.75F && decoded[7] == 1.0F,
          "NVFP4 fixture nibble order or scale combination");
}

void sp_packing() {
    for (const auto format : {Format::sp2, Format::sp3, Format::sp4, Format::sp4t}) {
        const auto info = format_info(format);
        const auto packed = pack_reference({format}, std::array<float, 128>{}, 1, 128);
        const auto code_zero_value = format == Format::sp3 ? std::uint8_t{3} : std::uint8_t{1};
        check(packed.codes == std::vector<std::uint8_t>(info.block_bytes) &&
              packed.metadata[0] == 1U && packed.metadata[1] == info.bits_per_value &&
              packed.metadata[2] == 5U && packed.metadata[4] == 0U && packed.metadata[8] == code_zero_value,
              "Strix Pack zero block or header bytes");
        check(unpack_reference(packed.operand, packed.view(), 1, 128) == std::vector<float>(128, code_zero_value),
              "Strix Pack code zero value");

        auto fixture = packed;
        if (format == Format::sp3) {
            fixture.codes[0] = 3; // Largest magnitude at position zero.
            fixture.codes[32] = 1; // SP3 sign plane.
        } else {
            fixture.codes[0] = static_cast<std::uint8_t>((1U << info.bits_per_value) - 1U);
        }
        fixture.codes[info.block_bytes - 4U] = 8; // First scale is 2.
        const auto decoded = unpack_reference(fixture.operand, fixture.view(), 1, 128);
        const float top = format == Format::sp2 ? 3.0F : format == Format::sp3 ? 30.0F : 24.0F;
        check(decoded[0] == -2.0F * top && decoded[1] == 2.0F * code_zero_value && decoded[32] == code_zero_value,
              "Strix Pack signed code planes or inline scale");
    }
}

void q4k_a8() {
    std::array<std::uint8_t, 144> block{};
    block[1] = 0x3c; // FP16 step base 1.
    block[3] = 0x38; // FP16 minimum base 0.5.
    block[4] = 2;
    block[5] = 3;
    block[8] = 2;
    for (std::size_t i = 16; i < 48; ++i) block[i] = 0x43;
    const auto view = operand_view(block.data());
    const Operand q4k{Format::q4k_a8};
    const auto weights = unpack_reference(q4k, view, 1, 256);
    check(weights[0] == 5.0F && weights[31] == 5.0F && weights[32] == 12.0F && weights[64] == 0.0F,
          "Q4K affine decode");
    const auto packed = pack_reference(q4k, std::array<float, 256>{}, 1, 256);
    check(packed.codes == std::vector<std::uint8_t>(144), "Q4K zero block packing");
    std::array<float, 256> fit{};
    fit[0] = 882.0F;
    fit[1] = -63.0F;
    fit[128] = 448.0F;
    fit[129] = -32.0F;
    const auto affine = pack_reference(q4k, fit, 1, 256);
    check(affine.codes[1] == 0x3c && affine.codes[3] == 0x3c &&
          affine.codes[4] == 0xbf && affine.codes[8] == 0xbf && affine.codes[12] == 0 &&
          affine.codes[16] == 0x0f && affine.codes[80] == 0x0f,
          "Q4K nonzero factors or nibble planes");
    check(unpack_reference(q4k, affine.view(), 1, 256) == std::vector<float>(fit.begin(), fit.end()),
          "Q4K affine fixture did not round-trip");

    std::array<std::int8_t, 256> activation{};
    activation.fill(2);
    std::array<float, 8> scales{};
    scales.fill(0.5F);
    float dot = -1.0F;
    gemm_q_reference({grouped(Format::int8, 32), q4k, Accumulate::i32_then_fp32},
                     {operand_view(activation.data(), scales.data()), view, {&dot}, 1, 1, 256});
    check(dot == 544.0F, "Q4K/A8 dot forgot the zero-point correction or paired scales");
}

void integer_gemm() {
    const std::array<std::int8_t, 5> a{2, -3, 4, -1, 3};
    const std::array<std::uint8_t, 3> b{0x78, 0xe1, 0x0d};
    const std::array a_scales{0.5F, 2.0F, 4.0F};
    const std::array b_scales{0.25F, 0.5F};
    const auto a_view = operand_view(a.data(), a_scales.data());
    const auto b_view = operand_view(b.data(), b_scales.data());
    GemmQContract contract{grouped(Format::int8, 2), grouped(Format::int4, 4), Accumulate::i32_then_fp32};
    std::array dot{0.0F, 77.0F};
    gemm_q_reference(contract, {a_view, b_view, {dot.data(), sizeof(dot)}, 1, 1, 5});
    check(dot[0] == -19.625F && dot[1] == 77.0F, "integer group-boundary union or padded output");
    std::uint16_t bf16_dot{};
    contract.output = Format::bf16;
    gemm_q_reference(contract, {a_view, b_view, {&bf16_dot}, 1, 1, 5});
    check(bf16_dot == 0xc19d, "integer dot BF16 output");
    contract.accumulate = Accumulate::i32;
    contract.output = Format::int32;
    std::int32_t raw{};
    gemm_q_reference(contract, {a_view, b_view, {&raw}, 1, 1, 5});
    check(raw == -40, "raw integer dot applied scales");
    const std::vector<std::int8_t> many(131072U, -128);
    const float unit_scale = 1.0F;
    const auto many_view = operand_view(many.data(), &unit_scale);
    contract.a = grouped(Format::int8, static_cast<unsigned>(many.size()));
    contract.b = contract.a;
    try {
        gemm_q_reference(contract, {many_view, many_view, {&raw}, 1, 1, many.size()});
        check(false, "raw integer overflow went undetected");
    } catch (const std::overflow_error&) {
        check(raw == -40, "integer overflow overwrote the destination");
    }
}

void floating_gemm() {
    // The middle word of each A row is padding between the logical columns.
    const std::array<std::uint16_t, 6> a{0x3f80, 0xffff, 0x4000, 0xbf80, 0xffff, 0x4040};
    const std::array<std::uint16_t, 4> b{0x3800, 0x4000, 0x4400, 0xbc00};
    auto a_view = operand_view(a.data());
    a_view.column_stride_bytes = 4U;
    auto b_view = operand_view(b.data());
    std::array out{99.0F, 99.0F, 77.0F, 99.0F, 99.0F, 77.0F};
    gemm_q_reference({{Format::bf16}, {Format::fp16}}, {a_view, b_view, {out.data(), 12}, 2, 2, 2});
    check(out == std::array{4.5F, 2.0F, 77.0F, 5.5F, -7.0F, 77.0F}, "A times B transpose with strided columns");

    const std::array left{1.0F, 0x1.8p-10F};
    const std::array right{1.0F, 1.0F};
    std::uint16_t result{};
    gemm_q_reference({{Format::fp32}, {Format::fp32}, Accumulate::fp32, Rounding::toward_zero, Format::fp16},
                     {operand_view(left.data()), operand_view(right.data()), {&result}, 1, 1, 2});
    check(result == 0x3c02, "FP16 store is nearest-even regardless of operand conversion");
}

void kv_positions_and_heads() {
    const std::array<float, 8> queries{};
    const std::array<float, 6> keys{};
    const std::array values{2.0F, 4.0F, 6.0F, 10.0F, 14.0F, 18.0F};
    const std::array<std::uint32_t, 4> map{2, 0, 99, 1};
    const std::array<std::uint32_t, 2> limits{4, 1};
    std::array<float, 16> output;
    output.fill(-1.0F);
    KvQReadArgs args{};
    args.q = operand_view(queries.data());
    args.k = operand_view(keys.data());
    args.v = operand_view(values.data());
    args.q.plane_stride_bytes = 2U * sizeof(float);
    args.k.plane_stride_bytes = 3U * sizeof(float);
    args.v.plane_stride_bytes = 3U * sizeof(float);
    args.output = {output.data(), 2U * sizeof(float), 4U * sizeof(float)};
    args.query_rows = 2;
    args.kv_rows = map.size();
    args.query_heads = 4;
    args.kv_heads = 2;
    args.head_dim = args.value_dim = 1;
    args.query_position = 5;
    args.kv_position = 4;
    args.window = 2;
    args.selection = {map.data(), 3, limits.data()};
    const Operand f32{Format::fp32};
    kv_q_reference({f32, f32, f32}, args);
    check(output == std::array{4.0F, -1.0F, 0.0F, -1.0F, 4.0F, -1.0F, 0.0F, -1.0F,
                                14.0F, -1.0F, 0.0F, -1.0F, 14.0F, -1.0F, 0.0F, -1.0F},
          "KV positional window, per-query limit, grouped heads, or output padding");
    args.causal = false;
    args.query_rows = 1;
    args.kv_rows = 3;
    args.query_heads = args.kv_heads = 1;
    kv_q_reference({f32, f32, f32}, args);
    check(output[0] == 4.0F, "out-of-extent physical KV row was not masked");
}

void kv_numeric_paths() {
    const std::array queries{7.0F, 0.0F};
    const std::array<std::uint8_t, 2> keys{0, 1};
    const std::array<std::uint8_t, 2> values{1, 3};
    const std::array key_scales{1.0F, 1.0F / 7.0F};
    const std::array value_scales{14.0F, 7.0F};
    float output = -1.0F;
    KvQReadArgs args{};
    args.q = operand_view(queries.data());
    args.k = operand_view(keys.data(), key_scales.data());
    args.v = operand_view(values.data(), value_scales.data());
    args.output = {&output};
    args.query_rows = args.query_heads = args.kv_heads = args.value_dim = 1;
    args.head_dim = args.kv_rows = 2;
    args.causal = false;
    args.softmax_scale = std::log(2.0F);
    const Operand f32{Format::fp32};
    const auto i4 = grouped(Format::int4, 16);
    const KvQReadContract native{f32, i4, i4, Accumulate::i32_then_fp32, Rounding::nearest_even_saturate};
    kv_q_reference(native, args);
    check(output == 56.0F / 3.0F, "KV integer query and probability quantization");
    kv_q_bf16_fallback_reference(native, args);
    check(std::fabs(output - 56.0F / 3.0F) < 0.015F, "KV BF16 fallback");

    const std::array query{1.0F};
    std::array<float, 17> full_keys{};
    std::array<float, 17> full_values{};
    full_keys.back() = 1.0F;
    full_values.back() = 17.0F;
    args.q = operand_view(query.data());
    args.k = operand_view(full_keys.data());
    args.v = operand_view(full_values.data());
    args.head_dim = 1;
    args.kv_rows = full_keys.size();
    args.softmax_scale = 1.0F;
    kv_q_reference({f32, f32, f32}, args);
    const float expected = 17.0F / (16.0F * std::exp(-1.0F) + 1.0F);
    check(bits_equal(output, expected), "KV online rescaling across the 16-row tile boundary");
    args.kv_rows = 0;
    args.k = {};
    args.v = {};
    kv_q_reference({f32, f32, f32}, args);
    check(bits_equal(output, 0.0F), "empty KV range did not write positive zero");
}

void kv_float_codes() {
    const auto query = std::array{1.0F};
    const std::uint8_t key_code = 0;
    const float unit = 1.0F;
    const std::array<std::uint8_t, 2> e4_values{0x38, 0xb8};
    std::array<float, 2> out{};
    KvQReadArgs args{};
    args.q = operand_view(query.data());
    args.k = operand_view(&key_code, &unit);
    args.v = operand_view(e4_values.data(), &unit);
    args.output = {out.data()};
    args.query_rows = args.kv_rows = args.query_heads = args.kv_heads = args.head_dim = 1;
    args.value_dim = out.size();
    const Operand f32{Format::fp32};
    const Operand e4{Format::fp8_e4m3, {ScaleGranularity::token_head, ScaleEncoding::fp32}};
    kv_q_reference({f32, e4, e4, Accumulate::fp32, Rounding::nearest_even_saturate}, args);
    check(out == std::array{1.0F, -1.0F}, "FP8 KV probability product");

    const std::uint8_t e2_values = 0xa2;
    const std::uint8_t block_scale = 0x38;
    const float outer = 0.5F;
    args.k = operand_view(&key_code, &block_scale);
    args.v = operand_view(&e2_values, &block_scale);
    args.k.outer_scales = args.v.outer_scales = &outer;
    const Operand nvfp4{Format::nvfp4};
    kv_q_reference({f32, nvfp4, nvfp4, Accumulate::fp32, Rounding::nearest_even_saturate}, args);
    check(out == std::array{0.5F, -0.5F}, "NVFP4 KV block and outer scales");
}

}  // namespace

int main() {
    try {
        scalar_packing();
        scaled_packing();
        nvfp4_packing();
        sp_packing();
        q4k_a8();
        integer_gemm();
        floating_gemm();
        kv_positions_and_heads();
        kv_numeric_paths();
        kv_float_codes();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "low-precision reference: %s\n", error.what());
        return 1;
    }
}
