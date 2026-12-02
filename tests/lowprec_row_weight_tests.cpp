#include "strix/lowprec/row_weight.hpp"
#include "strix/lowprec/row_weight_plan.hpp"
#include "strix/lowprec/tensor_projection.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

namespace lp = strix::lowprec;
namespace w = strix::weight;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void pack_cases() {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr std::array rows{127.0F, -128.0F, 0.5F, 1.5F, nan, -0.0F, 0.0F, 0.0F, 0.0F, nan};
    auto a = lp::pack_row_weights(lp::int8_row_weight, std::span<const float>(rows), 2U, 4U, 5U);
    require(a.codes == std::vector<std::uint8_t>{126, 129, 0, 1, 0, 0, 0, 0} &&
            a.scales[0] == 128.0F / 127.0F && a.scales[1] == 1.0F, "pitched INT8 and zero row");
    constexpr std::array tie{127.0F, -127.0F, 0.5F, -0.5F, 1.5F, -1.5F, 2.5F, -2.5F};
    a = lp::pack_row_weights(lp::int8_row_weight, std::span<const float>(tie), 1U, tie.size());
    require(a.codes == std::vector<std::uint8_t>{127, 129, 0, 0, 2, 254, 2, 254}, "signed RN-even codes");
    a.codes[0] = 0x80U;
    lp::operand::Bound bound;
    require(lp::operand::bind(a.operand, a.view(), a.rows, a.columns, bound) &&
            lp::operand::code(bound, 0U, 0U) == -128, "decoder keeps signed minimum");

    constexpr std::array fp8{448.0F, -448.0F, 0x1p-10F, 0x1.8p-9F, -0.0F};
    const auto b = lp::pack_row_weights(lp::e4m3_row_weight, std::span<const float>(fp8), 1U, fp8.size());
    require(b.codes == std::vector<std::uint8_t>{0x7e, 0xfe, 0, 2, 0x80} && b.scales[0] == 1.0F,
            "E4M3 finite maximum, subnormal ties and signed zero");
    std::array<std::uint8_t, 4> canary{1U, 2U, 3U, 4U};
    bool rejected = false;
    try {
        (void)lp::encode_row_weight(lp::int8_row_weight, std::span<const float>(rows).subspan(1, 4), canary);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && canary == std::array<std::uint8_t, 4>{1U, 2U, 3U, 4U}, "nonfinite row refuses before writing");
}

void e4m3_scaled_midpoints() {
    namespace sf = w::scalar_float;
    const w::lowbit::NearestRounding rounding;
    for (float scale : {std::numeric_limits<float>::denorm_min(), 0x1p-90F, 0.0071F, 0.0025F, 1.0F, 113.0F, 0x1p80F}) {
        for (unsigned bits = 0U; bits < 0x7f80U; ++bits) {
            const double x = sf::u2f(bits << 16U);
            const auto exact = w::microscaled::detail::nearest_scaled_code<sf::e4m3, 0x7e>(x, scale);
            require(lp::detail::e4m3_scaled(x, scale, 1.0 / double{scale}) == exact, "E4M3 BF16 code equivalence");
        }
        for (unsigned code = 0U; code < 0x7eU; ++code) {
            const double mid = 0.5 * (double{sf::e4m3(static_cast<std::uint8_t>(code))} +
                                      double{sf::e4m3(static_cast<std::uint8_t>(code + 1U))}) * scale;
            for (double x : {std::nextafter(mid, 0.0), mid, std::nextafter(mid, std::numeric_limits<double>::infinity())}) {
                const auto exact = w::microscaled::detail::nearest_scaled_code<sf::e4m3, 0x7e>(x, scale);
                require(lp::detail::e4m3_scaled(x, scale, 1.0 / double{scale}) == exact, "E4M3 midpoint identity");
            }
        }
    }
}

void source_and_sizes() {
    const std::array<std::uint16_t, 6> weights{0x42feU, 0x3f00U, 0x3fc0U, 0x0000U, 0x8000U, 0x0000U};
    std::array<w::Byte, 12> le{};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        le[2U * i] = static_cast<w::Byte>(weights[i] & 0xffU);
        le[2U * i + 1U] = static_cast<w::Byte>(weights[i] >> 8U);
    }
    const w::Slice source{w::memory_source(le), {0U, le.size()}};
    const auto layout = lp::row_weight_image_layout(lp::int8_row_weight, 2U, 3U);
    require(layout.bytes == 16U && layout.scale_offset == 8U, "aligned scales and exact accounting");
    std::vector<w::Byte> image(layout.bytes, w::Byte{0xff});
    const auto upload = [&](std::size_t offset, std::span<const w::Byte> bytes) -> w::Status {
        std::ranges::copy(bytes, image.data() + offset);
        return {w::Error::ok, {}};
    };
    require(static_cast<bool>(lp::stage_bf16_row_weights(lp::int8_row_weight, source, 2U, 3U, upload)),
            "stage checkpoint BF16");
    require(image[0] == w::Byte{127} && image[1] == w::Byte{0} && image[2] == w::Byte{2} &&
            image[6] == w::Byte{0} && image[7] == w::Byte{0}, "packed codes, canonically zero alignment padding");
    lp::operand::Bound bound;
    require(lp::operand::bind(lp::int8_row_weight, layout.view(image.data(), 3U), 2U, 3U, bound) &&
            lp::operand::scale(bound, 0U, 0U) == 1.0F && lp::operand::scale(bound, 1U, 0U) == 1.0F,
            "FP32 little-endian scale planes");
    w::Digest256 i8, e4m3, reshaped;
    require(lp::row_weight_source_fingerprint(lp::int8_row_weight, source, 2U, 3U, i8) &&
            lp::row_weight_source_fingerprint(lp::e4m3_row_weight, source, 2U, 3U, e4m3) &&
            lp::row_weight_source_fingerprint(lp::int8_row_weight, source, 3U, 2U, reshaped) &&
            i8.bytes != e4m3.bytes && i8.bytes != reshaped.bytes, "pack identity includes format and geometry");

    constexpr auto max = std::numeric_limits<std::size_t>::max();
    require(lp::row_weight_storage(lp::e4m3_row_weight, max, 32U).bytes() == 0U, "byte extent overflow");
    std::size_t total{};
    const std::array sizes{layout.bytes, le.size(), std::size_t{72}};
    require(lp::weight_storage_total(sizes, total) && total == 100U, "co-resident allocation accounting");
    const std::array overflow{max, std::size_t{1}};
    require(!lp::weight_storage_total(overflow, total) && total == 100U, "budget failure does not publish");
}

void plans_and_resolution() {
    constexpr auto plan = lp::row_weight_plan(2U, 3U, 17U, 3U);
    static_assert(plan.scratch_bytes == 72U && plan.range(0U).first == 0U && plan.range(0U).end == 6U &&
                  plan.range(1U).first == 6U && plan.range(1U).end == 12U && plan.range(2U).end == 17U);
    constexpr lp::GemmQContract contract{lp::Operand{lp::Format::bf16}, lp::e4m3_row_weight};
    constexpr lp::GemmQContract reference{lp::Operand{lp::Format::bf16}, lp::Operand{lp::Format::bf16}};
    static_assert(lp::row_weight_matrix(contract) == lp::MatrixClass::bf16);
    const lp::Candidate<lp::GemmQContract> exact{reference, "source", lp::MatrixClass::bf16, lp::Tier::exact,
                                               true, false, false, 100U};
    const lp::Candidate<lp::GemmQContract> candidate{contract, "mixed", lp::row_weight_matrix(contract),
        lp::Tier::fast, false, true, false, 50U, "fixed-bf16", true};
    auto caps = lp::capabilities(lp::Device::sm_120);
    require(lp::resolve(caps, lp::Tier::fast, exact, std::span{&candidate, 1U}).identity() == "source",
            "compiled operation body and quality are independent of device support");
    require(lp::resolve_required(caps, lp::Tier::fast, exact, candidate).identity() == "fixed-bf16",
            "fixed storage has its own fallback identity");
    require(!lp::resolve_required(caps, lp::Tier::exact, exact, candidate), "EXACT refuses a lossy pack");
}

void tensor_projection_capabilities() {
    using enum lp::TensorWeight;
    constexpr auto cuda = lp::capabilities(lp::Device::sm_120);
    constexpr auto halo = lp::capabilities(lp::Device::gfx1151);
    const auto* int8 = lp::tensor_projection_capability(int8_row, cuda, 2304);
    const auto* hip_int8 = lp::tensor_projection_capability(int8_row, halo, 2304);
    const auto* hip_e4m3 = lp::tensor_projection_capability(e4m3_row, halo, 2304);
    const auto* w6 = lp::tensor_projection_capability(w6_group32, halo, 2304);
    require(int8 && int8->split_k && int8->pdl && int8->k_alignment == 0U &&
            w6 && w6->split_k && !w6->pdl && w6->k_alignment == 32U, "native projection contract");
    const auto* cuda_w6 = lp::tensor_projection_capability(w6_group32, cuda, 2304);
    require(cuda_w6 && cuda_w6->split_k && cuda_w6->pdl && cuda_w6->k_alignment == 32U &&
            !lp::tensor_projection_capability(w6_group32, cuda, 2305U), "CUDA W6 split-K and K alignment");
    using enum lp::TensorSchedule;
    require(lp::tensor_projection_live_splits(w6_attention_output, 1U, 3072U, 8U) == 4U &&
            lp::tensor_projection_live_splits(w6_attention_output, 16U, 3072U, 8U) == 4U &&
            lp::tensor_projection_live_splits(w6_attention_output, 17U, 3072U, 8U) == 1U &&
            lp::tensor_projection_live_splits(w6_attention_output, 4U, 1152U + 32U, 8U) == 1U &&
            lp::tensor_projection_live_splits(w6_decode, 1U, 2304U, 8U) == 8U &&
            lp::tensor_projection_live_splits(incumbent, 17U, 3072U, 8U) == 8U, "W6 output split-K regime");
    for (const auto rows : {1U, 8U, 16U, 17U, 32U, 64U}) {
        require(lp::tensor_projection_live_splits(w6_attention_output, rows, 3072U, 8U, true) == 4U &&
                lp::tensor_projection_live_splits(w6_attention_output, rows, 1184U, 8U, true) == 1U,
                "candidate W6 output K order is independent of M");
    }
    require(hip_int8 && hip_int8->split_k && !hip_int8->pdl &&
            !lp::tensor_projection_capability(int8_row, halo, 2305), "HIP row INT8 WMMA uses aligned K");
    require(hip_e4m3 && hip_e4m3->split_k && !hip_e4m3->pdl && hip_e4m3->k_alignment == 32U &&
            !lp::tensor_projection_capability(e4m3_row, halo, 2305), "HIP row E4M3 WMMA uses aligned K");
    require(!lp::tensor_projection_capability(e4m3_row, lp::capabilities(lp::Device::cdna3), 2304) &&
            !lp::tensor_projection_capability(w8_group32, halo, 2305) &&
            !lp::tensor_projection_capability(bf16, cuda, 2304), "formats, device and group layout are checked");
    constexpr auto small = lp::TensorActivation::bf16;
    constexpr auto i8 = lp::TensorActivation::int8_row;
    constexpr auto f8 = lp::TensorActivation::e4m3_row;
    require(lp::tensor_w8a8_activation(int8_row, cuda, 2304U) == i8 &&
            lp::tensor_w8a8_activation(e4m3_row, cuda, 2305U) == f8 &&
            lp::tensor_w8a8_activation(int8_row, halo, 2304U) == i8 &&
            lp::tensor_w8a8_activation(e4m3_row, halo, 2304U) == small &&
            lp::tensor_w8a8_activation(w8_group32, halo, 2304U) == small &&
            lp::tensor_w8a8_activation(int8_row, halo, 2305U) == small, "W8A8 capability and tails");
    require(lp::tensor_w8a8_activation(int8_row, cuda, lp::kTensorInt8DotMaxK) == i8 &&
            lp::tensor_w8a8_activation(int8_row, cuda, lp::kTensorInt8DotMaxK + 1U) == small,
            "W8A8 signed accumulator bound");
    require(lp::tensor_cuda_fp8_attention(e4m3_row, attention, cuda, 2304U) &&
            !lp::tensor_cuda_fp8_attention(e4m3_row, incumbent, cuda, 2304U) &&
            !lp::tensor_cuda_fp8_attention(e4m3_row, attention, cuda, 2305U) &&
            !lp::tensor_cuda_fp8_attention(e4m3_row, attention, halo, 2304U) &&
            !lp::tensor_cuda_fp8_attention(int8_row, attention, cuda, 2304U),
            "CUDA FP8 activation selection is specific to aligned attention");
    require(lp::tensor_projection_activation(f8, 16U) == small &&
            lp::tensor_projection_activation(f8, 17U) == f8 &&
            lp::tensor_projection_activation(i8, 64U) == i8 &&
            lp::tensor_projection_activation(small, 64U) == small, "W8A8 threshold and OFF");
    require(lp::tensor_projection_activation(f8, 0U, true) == small &&
            lp::tensor_projection_activation(f8, 1U, true) == f8 &&
            lp::tensor_projection_activation(f8, 64U, true) == f8, "native FP8 attention uses one A format across M");
    require(lp::tensor_projection_splits(200058, 2304, 188, 32) == 1U &&
            lp::tensor_projection_splits(2304, 2304, 188, 32) == 8U &&
            lp::tensor_projection_splits(2304, 1152, 20, 128) == 4U, "long head and narrow split-K shapes");
}

void nvfp4_outer_pitches() {
    constexpr lp::Operand row_outer{lp::Format::nvfp4,
        {lp::ScaleGranularity::group, lp::ScaleEncoding::e4m3, 16U, lp::ScaleGranularity::row}};
    std::array<std::uint8_t, 32> codes{};
    codes.fill(0x22U);
    constexpr std::array<std::uint8_t, 4> scales{0x38U, 0x38U, 0x38U, 0x38U};
    constexpr std::array outer{1.0F, -1.0F, 2.0F, -1.0F, 3.0F, -1.0F, 4.0F};
    lp::OperandView view{codes.data(), scales.data(), outer.data(), nullptr, 8U, 16U, 1U, 2U,
                         0U, 2U * sizeof(float), 4U * sizeof(float)};
    lp::operand::Bound bound;
    require(lp::operand::bind(row_outer, view, 2U, 16U, bound, 2U), "bind independent NVFP4 outer planes");
    require(lp::operand::value(bound, 1U, 0U, 1U) == 4.0F && lp::operand::outer_scale(bound, 0U, 1U) == 3.0F,
            "operator reads per-plane row outer factors");
    view.outer_plane_stride_bytes = 0U;
    require(lp::operand::bind(row_outer, view, 2U, 16U, bound, 2U) &&
            lp::operand::value(bound, 1U, 0U, 1U) == 2.0F, "legacy outer plane broadcast");
    view.outer_plane_stride_bytes = 2U * sizeof(float); // plane 1 of row 0 is row 1 of plane 0
    require(!lp::operand::bind(row_outer, view, 2U, 16U, bound, 2U), "overlapping outer planes refused");
}

void interleaved_operands() {
    constexpr std::array<std::uint16_t, 8> values{0x3f80U, 0x4000U, 0x4040U, 0x4080U,
                                                 0x40a0U, 0x40c0U, 0x40e0U, 0x4100U};
    lp::OperandView view{values.data(), nullptr, nullptr, nullptr, 8U, 4U};
    lp::operand::Bound bound;
    require(lp::operand::bind(lp::Operand{lp::Format::bf16}, view, 2U, 2U, bound, 2U) &&
            lp::operand::value(bound, 1U, 0U, 1U) == 7.0F, "interleaved row-major head planes");
    view.row_stride_bytes = 6U;
    require(!lp::operand::bind(lp::Operand{lp::Format::bf16}, view, 2U, 2U, bound, 2U),
            "reject interleaved rows with overlapping heads");
}

} // namespace

int main() try {
    pack_cases();
    e4m3_scaled_midpoints();
    source_and_sizes();
    plans_and_resolution();
    tensor_projection_capabilities();
    nvfp4_outer_pitches();
    interleaved_operands();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
