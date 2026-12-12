#include "strix/lowprec/prefill_gemm.hpp"
#include "strix/lowprec/resolver.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {

using namespace strix::lowprec;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
}

constexpr Operand kInt8{Format::int8, {ScaleGranularity::group, ScaleEncoding::fp32, 32}};
constexpr Operand kInt4{Format::int4, {ScaleGranularity::group, ScaleEncoding::fp16, 64}};
constexpr Operand kFp8Token{Format::fp8_e4m3, {ScaleGranularity::token_head, ScaleEncoding::fp32}};
constexpr Operand kNvfp4{Format::nvfp4};
constexpr auto kHip = capabilities(Device::gfx1151);
constexpr auto kCuda = capabilities(Device::sm_120);
constexpr auto kCpu = capabilities(Device::cpu_reference);

void formats() {
    constexpr std::array all_formats{
        Format::bf16, Format::fp16, Format::int8, Format::int4, Format::fp8_e4m3, Format::fp8_e5m2,
        Format::nvfp4, Format::sp2, Format::sp3, Format::sp4, Format::sp4t, Format::q4k_a8,
        Format::fp32, Format::int32,
    };
    for (const auto item : all_formats) {
        const auto info = format_info(item);
        check(!info.name.empty() && info.bits_per_value > 0U &&
                  info.block_elements > 0U && info.block_bytes > 0U, "format has a complete descriptor");
    }
    check(format_info(Format::int4).packing == Packing::low_nibble_first &&
              format_info(Format::int4).block_elements == 2U &&
              format_info(Format::int4).block_bytes == 1U, "signed INT4 packing");
    check(format_info(Format::nvfp4).block_elements == 16U &&
              format_info(Format::nvfp4).block_bytes == 8U &&
              kNvfp4.scales == Scale{ScaleGranularity::group, ScaleEncoding::e4m3, 16,
                                     ScaleGranularity::tensor}, "NVFP4 codes and separate scales");
    check(format_info(Format::sp2).block_bytes == 36U && format_info(Format::sp3).block_bytes == 52U &&
              format_info(Format::sp4).block_bytes == 68U && format_info(Format::sp4t).block_bytes == 68U &&
              Operand{Format::sp2}.scales.group_size == 32U, "SP layouts preserve storage geometry");
    check(format_info(Format::q4k_a8).block_elements == 256U &&
              format_info(Format::q4k_a8).block_bytes == 144U, "Q4K_A8 preserves existing weight blocks");
    check(valid(kInt8) && valid(kInt4) && valid(kFp8Token) && valid(kNvfp4), "valid scale layouts");
    check(!valid(Operand{Format::int4}) &&
              !valid(Operand{Format::int4, {ScaleGranularity::group, ScaleEncoding::fp32, 3}}) &&
              !valid(Operand{Format::nvfp4, {ScaleGranularity::group, ScaleEncoding::e4m3, 32,
                                            ScaleGranularity::tensor}}) &&
              !valid(Operand{Format::bf16, {ScaleGranularity::row, ScaleEncoding::fp32}}) &&
              !valid(Operand{static_cast<Format>(255)}), "invalid scale or format metadata is rejected");
}

void devices() {
    using enum MatrixClass;
    check(kHip.supports(bf16) && kHip.supports(fp16) && kHip.supports(iu8) && kHip.supports(iu4) &&
              !kHip.supports(fp8_e4m3) && !kHip.supports(nvfp4), "RDNA 3.5 matrix classes");
    check(kCuda.supports(bf16) && kCuda.supports(fp16) && kCuda.supports(int8) &&
              kCuda.supports(fp8_e4m3) && kCuda.supports(fp8_e5m2) && kCuda.supports(nvfp4) &&
              !kCuda.supports(iu4), "SM120 matrix classes");
    check(kCpu.scalar_reference && !kCpu.supports(bf16), "CPU uses a software reference");
    const auto rdna4 = capabilities(device_for_gfx("gfx1201:xnack-"));
    const auto cdna3 = capabilities(device_for_gfx("gfx942:sramecc+"));
    const auto cdna4 = capabilities(device_for_gfx("gfx950"));
    check(rdna4.family == InstructionFamily::rdna_wmma && rdna4.sparse_wmma && rdna4.supports(fp8_e4m3),
          "RDNA 4 adds FP8 and sparse WMMA");
    check(cdna3.family == InstructionFamily::cdna_mfma && cdna3.supports(fp8_e4m3_fnuz) &&
              !cdna3.supports(fp8_e4m3), "CDNA 3 does not read standard FP8 as FNUZ");
    check(cdna4.supports(fp8_e4m3) && cdna4.supports(mxfp4) && cdna4.supports(fp6),
          "CDNA 4 supports standard FP8 and microscaled narrow formats");
    check(capabilities(device_for_sm(8, 6)).supports(int4) &&
              !capabilities(device_for_sm(8, 6)).supports(fp8_e4m3) &&
              capabilities(device_for_sm(8, 9)).supports(fp8_e4m3), "SM80 and SM89 capabilities differ");
    check(capabilities(device_for_sm(9, 0)).family == InstructionFamily::nv_wgmma &&
              capabilities(device_for_sm(10, 0)).supports(nvfp4), "newer matrix instruction families");
    check(kHip.instruction_tile(iu8) == InstructionTile{16, 16, 16} &&
              kCuda.instruction_tile(nvfp4) == InstructionTile{16, 8, 64} &&
              kHip.instruction_tile(fp8_e4m3) == InstructionTile{}, "instruction tile follows the admitted class");
    check(device_for_sm(12, 0) == Device::sm_120 && device_for_sm(12, 1) == Device::sm_121 &&
              device_for_sm(12, 2) == Device::unknown &&
              capabilities(Device::sm_121).instruction_tile(nvfp4) == kCuda.instruction_tile(nvfp4),
          "shared instruction shapes retain exact SM identities");
    check(device_for_gfx("gfx1150") == Device::gfx1150 && device_for_gfx("gfx1151:xnack-") == Device::gfx1151 &&
              device_for_gfx("gfx1152") == Device::gfx1152 && device_for_gfx("gfx1153") == Device::gfx1153 &&
              device_for_gfx("gfx1159") == Device::unknown, "distinct and unknown RDNA 3.5 targets");
    for (const auto target : {Device::gfx1150, Device::gfx1151, Device::gfx1152, Device::gfx1153}) {
        const auto caps = capabilities(target);
        check(caps.device == target && caps.supports(iu4) && !caps.supports(fp8_e4m3) &&
                  matches_device(Device::rdna35, target) && has_prefill_gemm(PrefillGemm::grouped_iu4a4, caps),
              "explicit family-wide IU4 bodies remain available on RDNA 3.5");
    }
    check(device_for_gfx("gfx11510") == Device::unknown && device_for_sm(13, 0) == Device::unknown &&
              !kCuda.supports(none) && !kCuda.supports(static_cast<MatrixClass>(255)), "unknown classes fail closed");
}

static_assert(has_prefill_gemm(PrefillGemm::row_e4m3, kCuda));
static_assert(has_prefill_gemm(PrefillGemm::grouped_nvfp4, kCuda));
static_assert(has_prefill_gemm(PrefillGemm::grouped_mxfp8, kCuda));
static_assert(has_prefill_gemm(PrefillGemm::grouped_iu4a4, kHip));
static_assert(!has_prefill_gemm(PrefillGemm::grouped_iu4a4, kCuda));
static_assert(!has_prefill_gemm(PrefillGemm::row_e4m3, capabilities(Device::sm_89)));
static_assert(!has_prefill_gemm(PrefillGemm::grouped_nvfp4, kHip));
static_assert(valid(kPrefillE4m3Rows) && valid(kPrefillMxfp8Groups) && valid(kPrefillIu4Groups));

void contracts() {
    constexpr GemmQContract q4k_a8{kInt8, Operand{Format::q4k_a8}, Accumulate::i32_then_fp32};
    constexpr GemmQContract wrong_q4k{kInt4, Operand{Format::q4k_a8}, Accumulate::i32_then_fp32};
    constexpr GemmQContract raw{kInt8, kInt4, Accumulate::i32, Rounding::none, Format::int32};
    constexpr GemmQContract raw_as_float{kInt8, kInt4, Accumulate::i32};
    constexpr KvQReadContract kv{Operand{Format::fp32}, kFp8Token, kNvfp4,
                                 Accumulate::fp32, Rounding::nearest_even_saturate};
    check(valid(q4k_a8) && !valid(wrong_q4k) && !exact_storage(q4k_a8), "Q4K_A8 requires group-32 A8");
    check(valid(raw) && !valid(raw_as_float) && !valid(Operand{Format::int32}), "raw dots require INT32 output");
    check(valid(GemmQContract{}) && exact_storage(GemmQContract{}) && valid(kv) && !exact_storage(kv),
          "GEMM and mixed-cache attention distinguish exact and lossy storage");
}

void operand_reads() {
    constexpr Operand grouped{Format::int4, {ScaleGranularity::group, ScaleEncoding::fp32, 2}};
    const std::array<std::uint8_t, 4> codes{0x7fU, 0x18U, 0xa2U, 0x03U};
    const std::array scales{0.5F, 4.0F, 2.0F, 0.25F};
    OperandView encoded{};
    encoded.data = codes.data();
    encoded.scales = scales.data();
    operand::Bound bound{};
    const bool bound_ok = operand::bind(grouped, encoded, 2, 4, bound);
    check(bound_ok, "bind normalizes packed codes and scale rows");
    if (bound_ok) {
        check(bound.view.row_stride_bytes == 2U && bound.view.scale_row_stride_bytes == 2U * sizeof(float),
              "tight strides are in bytes");
        check(operand::code(bound, 0, 0) == -1 && operand::code(bound, 0, 1) == 7 &&
                  operand::value(bound, 0, 2) == -32.0F && operand::value(bound, 1, 1) == -12.0F,
              "INT4 decodes signed even and odd nibbles with independent group and row scales");
    }
    encoded.row_stride_bytes = 1U;
    check(!operand::bind(grouped, encoded, 2, 4, bound), "code stride must cover the packed row");
    encoded.row_stride_bytes = 0U;
    encoded.column_stride_bytes = 1U;
    check(!operand::bind(grouped, encoded, 2, 4, bound), "packed nibbles cannot have a scalar column stride");

    const std::array<std::uint8_t, 4> half{0x00U, 0x3cU, 0x00U, 0xc0U};
    OperandView planes{};
    planes.data = half.data();
    planes.plane_stride_bytes = 2U;
    const bool planes_ok = operand::bind(Operand{Format::fp16}, planes, 1, 1, bound, 2);
    check(planes_ok, "separate scalar planes");
    if (planes_ok)
        check(operand::value(bound, 0, 0, 0) == 1.0F && operand::value(bound, 0, 0, 1) == -2.0F,
              "read honors the byte stride between planes");

    const std::array<std::uint8_t, 1> nv_codes{0xe2U};
    const std::array<std::uint8_t, 1> nv_scales{0x40U};
    const float outer = 0.5F;
    const bool nv_ok = operand::bind(kNvfp4, {nv_codes.data(), nv_scales.data(), &outer}, 1, 2, bound);
    check(nv_ok, "a partial NVFP4 group takes a block scale and an outer scale");
    if (nv_ok)
        check(operand::raw_code(bound, 0, 1) == 0xeU && operand::raw_scale(bound, 0, 1) == 0x40U &&
                  operand::value(bound, 0, 0) == 1.0F && operand::value(bound, 0, 1) == -4.0F,
              "NVFP4 applies the block multiplier and the outer multiplier");

    std::array<std::uint8_t, 36> sp_codes{};
    std::array<std::uint8_t, 16> sp_header{1, 2, 5, 0, 0, 0, 0, 0, 1, 3};
    sp_codes[0] = 0x07U;
    const bool sp_ok = operand::bind(Operand{Format::sp2}, {sp_codes.data(), nullptr, nullptr, sp_header.data()},
                                     1, 128, bound);
    check(sp_ok, "SP block and encoded tensor header");
    if (sp_ok)
        check(operand::value(bound, 0, 0) == -3.0F && operand::value(bound, 0, 1) == 3.0F,
              "SP decodes the sign and tensor magnitude table");

    std::array<std::uint8_t, 144> q4k_codes{};
    q4k_codes[1] = 0x3cU; // FP16 d = 1.
    q4k_codes[3] = 0x38U; // FP16 dmin = 0.5.
    q4k_codes[4] = 2;
    q4k_codes[5] = 3;
    q4k_codes[8] = 4;
    q4k_codes[9] = 2;
    q4k_codes[16] = 0x73U;
    const bool q4k_ok = operand::bind(Operand{Format::q4k_a8}, {q4k_codes.data()}, 1, 256, bound);
    check(q4k_ok, "bind the Q4K weight side of Q4K_A8");
    if (q4k_ok)
        check(operand::value(bound, 0, 0) == 4.0F && operand::value(bound, 0, 32) == 20.0F,
              "Q4K half-block nibbles use their own affine factors");
}

void gemm_resolution() {
    // Synthetic times exercise ordering only.
    constexpr Candidate<GemmQContract> reference{
        {}, "gemm-bf16@1", MatrixClass::bf16, Tier::exact, true, false, false, 100};
    constexpr Candidate<GemmQContract> iu8{
        {kInt8, kInt8, Accumulate::i32_then_fp32}, "gemm-iu8@1", MatrixClass::iu8,
        Tier::fast, true, false, true, 70};
    constexpr Candidate<GemmQContract> fp8{
        {kFp8Token, kFp8Token}, "gemm-fp8@1", MatrixClass::fp8_e4m3, Tier::fast, true, false, true, 60};
    constexpr Candidate<GemmQContract> nvfp4{
        {kNvfp4, kNvfp4}, "gemm-nvfp4@1", MatrixClass::nvfp4, Tier::turbo, true, true, true, 40,
        "gemm-nvfp4-bf16@1", true};
    auto slower_turbo = nvfp4;
    slower_turbo.time_ns = 80;
    auto failed = iu8;
    failed.quality_passed = false;
    failed.time_ns = 1;
    auto unbound = iu8;
    unbound.native_body = false;
    unbound.time_ns = 2;
    const std::array candidates{nvfp4, failed, unbound, fp8, iu8, slower_turbo};

    check(resolve(kCuda, Tier::exact, reference, candidates).identity() == reference.identity,
          "EXACT preserves the exact reference");
    check(resolve(kHip, Tier::fast, reference, candidates).identity() == iu8.identity,
          "FAST uses qualified bound IU8 on RDNA 3.5");
    check(resolve(kCuda, Tier::fast, reference, candidates).identity() == fp8.identity,
          "FAST uses FP8 without admitting TURBO NVFP4");
    check(resolve(kCuda, Tier::turbo, reference, candidates).identity() == nvfp4.identity,
          "TURBO uses faster qualified NVFP4");
    check(resolve(kCuda, Tier::turbo, reference, std::array{slower_turbo, fp8}).identity() == fp8.identity,
          "TURBO inherits FAST when the additional candidate is slower");
    check(resolve(kHip, Tier::turbo, reference, std::array{fp8, nvfp4}).identity() == reference.identity,
          "automatic resolution skips nonnative forms even with a fallback");

    auto unmeasured = reference;
    unmeasured.time_ns = 0;
    check(resolve(kHip, Tier::fast, unmeasured, candidates).identity() == reference.identity,
          "no promotion without comparable measurement");
    auto false_exact = iu8;
    false_exact.minimum_tier = Tier::exact;
    check(!resolve(kHip, Tier::exact, false_exact, candidates), "lossy storage cannot be the EXACT reference");
    auto cpu_reference = reference;
    cpu_reference.matrix = MatrixClass::none;
    check(resolve(kCpu, Tier::exact, cpu_reference, candidates).body == Body::reference,
          "an explicitly bound CPU reference needs no matrix class");
}

void kv_resolution() {
    constexpr Candidate<KvQReadContract> reference{
        {}, "kv-bf16@1", MatrixClass::bf16, Tier::exact, true, false, false, 100};
    constexpr Candidate<KvQReadContract> fp8{
        {Operand{Format::bf16}, kFp8Token, kFp8Token}, "kv-fp8@1", MatrixClass::fp8_e4m3,
        Tier::fast, true, true, true, 60, "kv-fp8-dequant-bf16@1", true};
    check(resolve(kCuda, Tier::fast, reference, std::array{fp8}).identity() == fp8.identity,
          "automatic selection handles attention contracts");
    const auto native = resolve_required(kCuda, Tier::fast, reference, fp8);
    const auto fallback = resolve_required(kHip, Tier::fast, reference, fp8);
    check(native.body == Body::native && native.identity() == fp8.identity, "fixed storage keeps an admitted native body");
    check(fallback.body == Body::dequant_bf16 && fallback.identity() == fp8.fallback_identity &&
              fallback.candidate.contract == fp8.contract, "fallback retains the stored format and reports its identity");
    check(resolve_required(capabilities(Device::unknown), Tier::fast, reference, fp8).body == Body::dequant_bf16,
          "an explicitly bound portable fallback covers unknown devices");
    check(!resolve_required(kHip, Tier::exact, reference, fp8), "EXACT rejects a lossy fixed-storage request");
    auto unqualified = fp8;
    unqualified.fallback_quality_passed = false;
    check(!resolve_required(kHip, Tier::fast, reference, unqualified), "native quality never transfers to fallback");
    unqualified.fallback_quality_passed = true;
    unqualified.fallback_identity = fp8.identity;
    check(!resolve_required(kHip, Tier::fast, reference, unqualified), "fallback needs a distinct identity");
}

void raw_resolution() {
    constexpr Candidate<GemmQContract> reference{
        {}, "gemm-bf16@1", MatrixClass::bf16, Tier::exact, true};
    constexpr Candidate<GemmQContract> raw{
        {kInt8, kInt8, Accumulate::i32, Rounding::none, Format::int32}, "gemm-raw@1", MatrixClass::iu8,
        Tier::fast, true, true, true, 0, "gemm-raw-bf16@1", true};
    check(resolve_required(kHip, Tier::fast, reference, raw).body == Body::native,
          "native raw integer dot");
    check(!resolve_required(kCuda, Tier::fast, reference, raw), "BF16 fallback cannot implement raw integer semantics");
}

} // namespace

int main() {
    formats();
    devices();
    contracts();
    operand_reads();
    gemm_resolution();
    kv_resolution();
    raw_resolution();
    return failures == 0 ? 0 : 1;
}
