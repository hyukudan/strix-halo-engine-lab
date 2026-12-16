// Device parity fixture of rot-lut4-g32-v1 and rot-lut6-g32-v1 (core/lowprec_hip/rot_lut4_g32_kernels.hpp), no model:
//   byte select    the device instruction == the contract's selector rule for every selector 0 .. 15 (the 16-entry
//                  codebook decode stands on selectors 8 .. 15), on sources that tell every selector from every other;
//   input pack     device A8 codes / scales and FP16 rows == the host reference, bit for bit;
//   integer        rows_valu (M = 1 .. 4) == tile_iu8_multi (1 .. 4 input tiles per workgroup and two workgroups along
//                  the rows: M = 1, 2, 3, 4, 5, 16, 17, 33, 64, 96) == the one-wave reference kernel below == the host
//                  reference, bit for bit, for every input row against every output of >= 1000 random tiles per
//                  width, both bit widths; a launch writes its own rows and nothing else;
//   FP16           tile_f16 with 1, 2, 4 and 8 waves == the one-wave reference kernel below, bit for bit, and that
//                  result within a bound of the double reference of the same FP16 operands.
// On a device without the RDNA3-layout tensor instructions the tensor schedules are not launched: the fixture checks
// that their launchers refuse with hipErrorNotSupported, prints a SKIP line, and compares the lane schedule and the
// input packs with the host reference.
#include "core/iu4r.hpp"
#include "ops/glu/glu_device.hpp"
#include "core/lowprec_hip/rot_lut4_g32_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace kr = strix::core::rot_lut_g32;
namespace a8 = strix::core::iu4r_a8;

static_assert(kr::shape_admitted(65535U * 16U, 65535U, 256U));
static_assert(!kr::shape_admitted(65535U * 16U + 1U, 1U, 256U));
static_assert(!kr::shape_admitted(~0U, 1U, 256U));

bool ok(hipError_t status, const char* what) {
    if (status == hipSuccess) return true;
    std::printf("FAIL %s: %s\n", what, hipGetErrorString(status));
    return false;
}

// A host vector mirrored on the device.
template <class T>
struct Mirror {
    std::vector<T> host;
    T* device = nullptr;
    explicit Mirror(std::size_t n) : host(n) {}
    Mirror(const Mirror&) = delete;
    Mirror& operator=(const Mirror&) = delete;
    ~Mirror() {
        if (device) (void)hipFree(device);
    }
    bool up() {
        if (!device && !ok(hipMalloc(&device, host.size() * sizeof(T)), "hipMalloc")) return false;
        return ok(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    bool down() { return ok(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost), "download"); }
};

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

// ---------------------------------------------------------------------------------------------------------------------
// Byte-select probe: 10 source pairs x 32 selector words. Lanes 0 .. 15 use one selector in all four bytes, lanes
// 16 .. 31 four different ones.
//
// Sources. Source s < 8 has byte s negative and the other seven positive; source 8 has every byte negative and
// source 9 none. The eight bytes of a source are all different and none is 0x00 or 0xff. So selectors 0 .. 7 return
// eight different bytes of every source; a sign-fill selector returns 0xff on exactly the one-hot source of the byte
// it extends (and on source 8), which is a different source for each of the eight bytes, so a device that extended
// any byte other than the contract's is seen; selector 12 is 0x00 and 13 .. 15 are 0xff on every source, which no
// source byte and no sign fill is (a fill is 0x00 on source 9 and 0xff on source 8).
constexpr unsigned kProbeSources = 10U;
constexpr std::uint64_t probe_source(unsigned source) {
    std::uint64_t value = 0;
    for (unsigned byte = 0; byte < 8U; ++byte) {
        const bool negative = source == 8U || source == byte;
        value |= std::uint64_t{(16U * byte + 1U + source) | (negative ? 0x80U : 0U)} << (8U * byte);
    }
    return value;
}
constexpr std::uint32_t probe_hi(unsigned source) { return static_cast<std::uint32_t>(probe_source(source) >> 32U); }
constexpr std::uint32_t probe_lo(unsigned source) { return static_cast<std::uint32_t>(probe_source(source)); }
// Sources (bit s) in which source byte `byte` is negative.
constexpr unsigned probe_sign_column(unsigned byte) {
    unsigned column = 0;
    for (unsigned source = 0; source < kProbeSources; ++source)
        column |= static_cast<unsigned>((probe_source(source) >> (8U * byte + 7U)) & 1U) << source;
    return column;
}
constexpr bool probe_sign_columns_differ() {
    for (unsigned a = 0; a < 8U; ++a)
        for (unsigned b = 0; b < a; ++b)
            if (probe_sign_column(a) == probe_sign_column(b)) return false;
    return true;
}
// Under the contract rule every two selectors of 0 .. 13 answer differently on at least one source (13, 14 and 15 are
// the same constant by the rule and cannot differ).
constexpr bool probe_separates_selectors() {
    for (unsigned a = 0; a < 14U; ++a)
        for (unsigned b = 0; b < a; ++b) {
            bool differ = false;
            for (unsigned source = 0; source < kProbeSources; ++source)
                differ = differ || ((rl::byte_select_model(probe_hi(source), probe_lo(source), a) ^
                                     rl::byte_select_model(probe_hi(source), probe_lo(source), b)) & 255U) != 0U;
            if (!differ) return false;
        }
    return true;
}
static_assert(probe_sign_columns_differ(), "the sign columns of the eight source bytes are pairwise different");
static_assert(probe_separates_selectors(), "the probe sources tell every selector from every other");

struct ProbeArgs {
    std::uint32_t hi[kProbeSources], lo[kProbeSources];
    std::uint32_t* out;  // kProbeSources x 32
};
constexpr std::uint32_t probe_selector(unsigned lane) {
    const unsigned s = lane % 16U;
    return lane < 16U ? s * 0x01010101U : s | (((s + 5U) % 16U) << 8U) | (((s + 10U) % 16U) << 16U) | (((s + 15U) % 16U) << 24U);
}
__global__ __launch_bounds__(32) void probe_byte_select(ProbeArgs p) {
    p.out[blockIdx.x * 32U + threadIdx.x] = rl::byte_select(p.hi[blockIdx.x], p.lo[blockIdx.x], probe_selector(threadIdx.x));
}
bool probe() {
    ProbeArgs p{};
    for (unsigned source = 0; source < kProbeSources; ++source) {
        p.hi[source] = probe_hi(source);
        p.lo[source] = probe_lo(source);
    }
    Mirror<std::uint32_t> out(kProbeSources * 32U);
    if (!out.up()) return false;
    p.out = out.device;
    STRIX_HIP_LAUNCH_GGL(Wave32, probe_byte_select, dim3(kProbeSources), dim3(32U), 0U, nullptr, p);
    if (!ok(hipGetLastError(), "probe_byte_select") || !ok(hipDeviceSynchronize(), "sync") || !out.down()) return false;
    bool all = true;
    for (unsigned source = 0; source < kProbeSources; ++source)
        for (unsigned lane = 0; lane < 32U; ++lane) {
            const std::uint32_t expected = rl::byte_select_model(p.hi[source], p.lo[source], probe_selector(lane));
            if (out.host[source * 32U + lane] == expected) continue;
            std::printf("FAIL byte select: source %08x:%08x selector %08x gave %08x, the contract says %08x\n", p.hi[source],
                        p.lo[source], probe_selector(lane), out.host[source * 32U + lane], expected);
            all = false;
        }
    std::printf("%s byte select == contract rule for selectors 0..15 (%u sources x 32 selector words: one-hot signs, all "
                "negative, all positive)\n",
                all ? "PASS" : "FAIL", kProbeSources);
    return all;
}

// ---------------------------------------------------------------------------------------------------------------------
// The FP16 evaluation as one wave per 16 x 16 output tile, every lane reading its own 16 table entries per K16 step:
// the plain statement of acc = wmma(a, b, acc) in ascending K that tile_f16 must reproduce for any number of waves.
template <unsigned Bits>
__global__ __launch_bounds__(32) void reference_tile_f16(kr::F16Args p) {
    using S = rl::Storage<Bits>;
    __shared__ std::uint16_t lut[rl::kTiers << Bits];
    const unsigned lane = threadIdx.x, lane_column = lane % 16U, lane_row = lane / 16U;
#pragma unroll
    for (unsigned i = 0; i < (rl::kTiers << Bits) / 32U; ++i) lut[i * 32U + lane] = p.lut[i * 32U + lane];
    __syncthreads();
    const unsigned output = blockIdx.x * 16U + lane_column, input = blockIdx.y * 16U + lane_column;
    const unsigned first_input = blockIdx.y * 16U + lane_row;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(has_output ? output : 0U) * S::row_bytes(p.width);
    const std::uint16_t* x = p.input + static_cast<std::size_t>(has_input ? input : 0U) * p.width;
    kr::Float8 acc{};
    for (unsigned k16 = 0; k16 < p.width / 16U; ++k16) {
        const kr::Bits16x16 b = kr::f16_fragment<Bits>(row + static_cast<std::size_t>(k16 / 16U) * S::tile_bytes, k16 % 16U, lut);
        kr::Bits16x16 a;
        __builtin_memcpy(&a, x + static_cast<std::size_t>(k16) * 16U, sizeof(a));
        acc = STRIX_HIP_WMMA_F16(__builtin_bit_cast(kr::Half16, a), __builtin_bit_cast(kr::Half16, b), acc);
    }
    if (!has_output) return;
    const float row_scale = p.row_scale[output];
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned m = first_input + 2U * e;
        if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[e] * row_scale;
    }
}

// The integer tensor schedule as one wave per 16 x 16 output tile that reads and decodes its own stored words from
// global memory and converts every group sum with the integer conversion: the plain statement of the identity that
// tile_iu8_multi must reproduce with its staged words, its half-wave decode and its exact group float.
template <unsigned Bits>
__global__ __launch_bounds__(32) void reference_tile_iu8(kr::IntegerArgs<Bits> p) {
    using S = rl::Storage<Bits>;
    const unsigned lane = threadIdx.x, lane_column = lane % 16U, lane_row = lane / 16U;
    const unsigned output = blockIdx.x * 16U + lane_column, input = blockIdx.y * 16U + lane_column;
    const unsigned first_input = blockIdx.y * 16U + lane_row;
    const unsigned blocks = p.width / rl::kTile;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(has_output ? output : 0U) * S::row_bytes(p.width);
    const auto* codes = p.codes + static_cast<std::size_t>(has_input ? input : 0U) * (p.width / 8U);
    const float row_scale = p.row_scale[has_output ? output : 0U];
    kr::Float8 acc{};
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tile = row + static_cast<std::size_t>(block) * S::tile_bytes;
        const std::uint32_t tiers = kr::load_word(tile + S::tier_offset);
        kr::Float8 tile_sum{};
#pragma unroll 1
        for (unsigned g = 0; g < rl::kGroups; ++g) {
            std::uint32_t low[4], high[2] = {0U, 0U};
            __builtin_memcpy(low, tile + 16U * g, sizeof(low));
            if constexpr (Bits == 6U) __builtin_memcpy(high, tile + S::low_bytes + 8U * g, sizeof(high));
            strix::core::iu8_wmma::Accumulator sum{};
#pragma unroll
            for (unsigned step = 0; step < 2U; ++step) {
                const unsigned word = 2U * step;
                const rl::LevelWords w0 = rl::decode_group_word(low, high, word, p.table);
                const rl::LevelWords w1 = rl::decode_group_word(low, high, word + 1U, p.table);
                const auto a0 = codes[block * 32U + 4U * g + word], a1 = codes[block * 32U + 4U * g + word + 1U];
                const strix::core::iu8_wmma::Fragment b{__builtin_bit_cast(int, w0.even), __builtin_bit_cast(int, w0.odd),
                                                        __builtin_bit_cast(int, w1.even), __builtin_bit_cast(int, w1.odd)};
                const strix::core::iu8_wmma::Fragment a{__builtin_bit_cast(int, a0.even), __builtin_bit_cast(int, a0.odd),
                                                        __builtin_bit_cast(int, a1.even), __builtin_bit_cast(int, a1.odd)};
                sum = strix::core::iu8_wmma::signed_k16(a, b, sum);
            }
            const unsigned tier = (tiers >> (4U * g)) & 15U;
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) tile_sum[e] = rl::fold_group(tier, sum[e], tile_sum[e]);
        }
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned m = first_input + 2U * e;
            acc[e] = rl::fold_tile(tile_sum[e], row_scale, p.scales[static_cast<std::size_t>(m < p.inputs ? m : 0U) * blocks + block], acc[e]);
        }
    }
    if (!has_output) return;
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned m = first_input + 2U * e;
        if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[e];
    }
}

// tensor = the device runs tile_iu8_multi and tile_f16 (kr::tensor_schedules_available()).
template <unsigned Bits>
bool run(unsigned width, unsigned outputs, const rl::Header<Bits>& header, std::mt19937& rng, bool tensor) {
    // kIntegerInputs: more than one workgroup of 64 input rows, the second one ragged (rows 64 .. 95 of 64 .. 127).
    constexpr unsigned kInputs = 128U, kIntegerInputs = 96U;
    const unsigned blocks = width / rl::kTile;
    // Random tiles: every code and tier pattern is admissible, so the bytes are drawn directly.
    rl::Image<Bits> image(header, outputs, width);
    std::uniform_real_distribution<float> scale(0.5e-3F, 4.0e-3F);
    for (auto& b : image.tiles) b = static_cast<std::uint8_t>(rng());
    for (auto& s : image.row_scale) s = scale(rng);
    std::normal_distribution<float> nd(0.0F, 1.25F);
    Mirror<float> input(std::size_t{kInputs} * width);
    for (auto& v : input.host) v = nd(rng);
    for (unsigned j = 0; j < rl::kTile; ++j) input.host[std::size_t{7U} * width + j] = 0.0F;  // an all-zero block
    std::vector<float> rotated = input.host;
    strix::core::iu4r::rotate_rows(rotated.data(), kInputs, width);
    const auto reference_pack = rl::pack_activations(rotated.data(), kInputs, width);
    const auto reference_f16 = rl::pack_activations_fp16(rotated.data(), kInputs, width);
    const auto lut = rl::fp16_lut(header);

    Mirror<std::uint8_t> tiles(image.tiles.size());
    Mirror<float> row_scale(outputs), scales(std::size_t{kInputs} * blocks);
    Mirror<a8::ActivationWords> codes(std::size_t{kInputs} * (width / 8U));
    Mirror<std::uint16_t> input16(std::size_t{kInputs} * width), lut16(lut.size());
    Mirror<float> out_tile(std::size_t{kInputs} * outputs), out_rows(std::size_t{kInputs} * outputs);
    Mirror<float> out_f16(std::size_t{kInputs} * outputs), out_waves(std::size_t{kInputs} * outputs);
    tiles.host = image.tiles;
    row_scale.host = image.row_scale;
    lut16.host.assign(lut.begin(), lut.end());
    if (!input.up() || !tiles.up() || !row_scale.up() || !scales.up() || !codes.up() || !input16.up() || !lut16.up() ||
        !out_tile.up() || !out_rows.up() || !out_f16.up() || !out_waves.up())
        return false;

    // Input packs (plain, fused clamped SwiGLU -> A8, and split-half -> A8 with half_width = width / 2).
    const unsigned half_width = width / 2U;
    Mirror<float> gate(std::size_t{kInputs} * width), up(std::size_t{kInputs} * width);
    Mirror<float> first_half(std::size_t{kInputs} * half_width), second_half(std::size_t{kInputs} * half_width);
    for (std::size_t i = 0; i < gate.host.size(); ++i) {
        gate.host[i] = nd(rng);
        up.host[i] = nd(rng);
    }
    for (std::size_t m = 0; m < kInputs; ++m) {
        std::memcpy(first_half.host.data() + m * half_width, input.host.data() + m * width, half_width * sizeof(float));
        std::memcpy(second_half.host.data() + m * half_width, input.host.data() + m * width + half_width,
                    half_width * sizeof(float));
    }
    constexpr float kSwigluLimit = 7.0F;
    std::vector<float> swiglu_rot(gate.host.size());
    for (std::size_t i = 0; i < swiglu_rot.size(); ++i)
        swiglu_rot[i] = strix::ops::glu::swiglu<strix::ops::glu::DeclaredExp, strix::ops::glu::Round::none>(
            gate.host[i], up.host[i], kSwigluLimit);
    strix::core::iu4r::rotate_rows(swiglu_rot.data(), kInputs, width);
    const auto reference_swiglu = rl::pack_activations(swiglu_rot.data(), kInputs, width);
    Mirror<a8::ActivationWords> swiglu_codes(std::size_t{kInputs} * (width / 8U));
    Mirror<float> swiglu_scales(std::size_t{kInputs} * blocks);
    Mirror<a8::ActivationWords> halves_codes(std::size_t{kInputs} * (width / 8U));
    Mirror<float> halves_scales(std::size_t{kInputs} * blocks);
    if (!gate.up() || !up.up() || !first_half.up() || !second_half.up() || !swiglu_codes.up() || !swiglu_scales.up() ||
        !halves_codes.up() || !halves_scales.up())
        return false;

    if (!ok(kr::launch_pack_a8({input.device, codes.device, scales.device, kInputs, width}, nullptr), "pack_a8") ||
        !ok(kr::launch_pack_swiglu_a8({gate.device, up.device, kSwigluLimit, swiglu_codes.device, swiglu_scales.device,
                                       kInputs, width}, nullptr), "pack_swiglu_a8") ||
        !ok(kr::launch_pack_a8_halves({first_half.device, second_half.device, halves_codes.device, halves_scales.device,
                                       kInputs, half_width}, nullptr), "pack_a8_halves") ||
        !ok(kr::launch_pack_f16({input.device, input16.device, kInputs, width}, nullptr), "pack_f16") ||
        !ok(hipDeviceSynchronize(), "sync") || !codes.down() || !scales.down() || !swiglu_codes.down() ||
        !swiglu_scales.down() || !halves_codes.down() || !halves_scales.down() || !input16.down())
        return false;
    // Same device operation and rounding as enqueue_swiglu_f32, with an explicit FP32 store.
    Mirror<float> materialized(gate.host.size()), separate_scales(swiglu_scales.host.size());
    Mirror<a8::ActivationWords> separate_codes(swiglu_codes.host.size());
    if (!materialized.up() || !separate_codes.up() || !separate_scales.up()) return false;
    strix::ops::glu::launch_swiglu<strix::ops::glu::DeclaredExp, strix::ops::glu::Round::none>(
        gate.device, up.device, gate.host.size(), kSwigluLimit, materialized.device, nullptr);
    if (!ok(hipGetLastError(), "swiglu_f32") ||
        !ok(kr::launch_pack_a8({materialized.device, separate_codes.device, separate_scales.device, kInputs, width},
                               nullptr), "separate pack_a8") ||
        !separate_codes.down() || !separate_scales.down()) return false;
    bool pack = true, pack_halves = true;
    bool pack_swiglu = std::memcmp(separate_codes.host.data(), swiglu_codes.host.data(),
                                   separate_codes.host.size() * sizeof(a8::ActivationWords)) == 0 &&
                       std::memcmp(separate_scales.host.data(), swiglu_scales.host.data(),
                                   separate_scales.host.size() * sizeof(float)) == 0;
    for (std::size_t m = 0; m < kInputs; ++m) {
        for (std::size_t b = 0; b < blocks; ++b) {
            pack = pack && same_bits(scales.host[m * blocks + b], reference_pack.scales[m * blocks + b]);
            pack_swiglu = pack_swiglu && same_bits(swiglu_scales.host[m * blocks + b], reference_swiglu.scales[m * blocks + b]);
            pack_halves = pack_halves && same_bits(halves_scales.host[m * blocks + b], reference_pack.scales[m * blocks + b]);
        }
        for (std::size_t j = 0; j < width; ++j) {
            const auto words = codes.host[m * (width / 8U) + j / 8U];
            const auto byte = static_cast<std::int8_t>((j % 2U ? words.odd : words.even) >> (8U * ((j % 8U) / 2U)));
            pack = pack && byte == reference_pack.codes[m * width + j];
            const auto swords = swiglu_codes.host[m * (width / 8U) + j / 8U];
            const auto sbyte = static_cast<std::int8_t>((j % 2U ? swords.odd : swords.even) >> (8U * ((j % 8U) / 2U)));
            pack_swiglu = pack_swiglu && sbyte == reference_swiglu.codes[m * width + j];
            const auto hwords = halves_codes.host[m * (width / 8U) + j / 8U];
            const auto hbyte = static_cast<std::int8_t>((j % 2U ? hwords.odd : hwords.even) >> (8U * ((j % 8U) / 2U)));
            pack_halves = pack_halves && hbyte == reference_pack.codes[m * width + j];
        }
    }
    const bool pack16 = input16.host == reference_f16;
    if (!pack) std::printf("FAIL A8 input pack differs from the host reference (K=%u)\n", width);
    if (!pack_swiglu) std::printf("FAIL SwiGLU A8 input pack differs from the host reference (K=%u)\n", width);
    if (!pack_halves) std::printf("FAIL halves A8 input pack differs from the host reference (K=%u)\n", width);
    if (!pack16) std::printf("FAIL FP16 input pack differs from the host reference (K=%u)\n", width);
    pack = pack && pack_swiglu && pack_halves;

    // Tensor schedule at M = 64 against the level-table reference, and at ragged row counts.
    kr::IntegerArgs<Bits> integer{tiles.device, row_scale.device, rl::device_table(header), codes.device, scales.device,
                                  out_tile.device, outputs, kIntegerInputs, width};
    bool host_equal = true, ragged = true;
    // The tensor schedule loads a group's words as aligned words: tiles off a 4-byte boundary are refused on every
    // device, before the capability check and without a launch. The lane schedule has no such precondition.
    bool aligned = true;
    for (const std::size_t offset : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto p = integer;
        p.tiles = tiles.device + offset;
        aligned = aligned && kr::launch_tile_iu8(p, nullptr) == hipErrorInvalidValue;
    }
    if (!aligned) std::printf("FAIL tile_iu8 accepts tiles that are not 4-byte aligned (lut%u K=%u)\n", Bits, width);
    bool multi = true;
    if (tensor) {
        // The one-wave reference kernel on all rows against the level-table host reference ...
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, reference_tile_iu8<Bits>, dim3((outputs + 15U) / 16U, (kIntegerInputs + 15U) / 16U), dim3(32U),
                             0U, nullptr, integer);
        if (!ok(hipGetLastError(), "reference_tile_iu8") || !ok(hipDeviceSynchronize(), "sync") || !out_tile.down()) return false;
        for (std::size_t m0 = 0; host_equal && m0 < kIntegerInputs; m0 += 16U)
            for (std::size_t n0 = 0; host_equal && n0 < outputs; n0 += 16U) {
                float reference[256];
                rl::reference_tile16(image, n0, reference_pack, m0, reference);
                for (std::size_t m = m0; host_equal && m < m0 + 16U; ++m)
                    for (std::size_t n = n0; host_equal && n < std::min<std::size_t>(outputs, n0 + 16U); ++n)
                        host_equal = same_bits(out_tile.host[m * outputs + n], reference[(m - m0) * 16U + (n - n0)]);
            }
        if (!host_equal) std::printf("FAIL reference_tile_iu8 differs from the host reference (lut%u K=%u)\n", Bits, width);
        // ... and tile_iu8_multi against it at every number of input tiles per workgroup (1 .. 4), at ragged row counts
        // and over two workgroups along the rows. A launch writes rows [0, inputs) and nothing beyond them.
        for (const unsigned inputs : {1U, 2U, 3U, 4U, 5U, 16U, 17U, 33U, 48U, 64U, 65U, 96U}) {
            auto p = integer;
            p.inputs = inputs;
            p.out = out_rows.device;
            std::fill(out_rows.host.begin(), out_rows.host.end(), -1.0F);
            if (!out_rows.up() || !ok(kr::launch_tile_iu8(p, nullptr), "tile_iu8_multi") || !ok(hipDeviceSynchronize(), "sync") ||
                !out_rows.down())
                return false;
            bool equal = std::memcmp(out_rows.host.data(), out_tile.host.data(), std::size_t{inputs} * outputs * sizeof(float)) == 0;
            for (std::size_t i = std::size_t{inputs} * outputs; equal && i < out_rows.host.size(); ++i) equal = out_rows.host[i] == -1.0F;
            if (!equal) std::printf("FAIL tile_iu8_multi inputs=%u != one-wave reference (lut%u K=%u)\n", inputs, Bits, width);
            multi = multi && equal;
        }
        // The dispatcher: the lane schedule up to kLaneScheduleRows rows, the tensor schedule above, the same bits.
        for (const unsigned inputs : {kr::kLaneScheduleRows, kr::kLaneScheduleRows + 1U, kr::kMaxRowsValu + 1U}) {
            auto p = integer;
            p.inputs = inputs;
            p.out = out_rows.device;
            if (!ok(kr::launch_integer(p, nullptr), "launch_integer") || !ok(hipDeviceSynchronize(), "sync") || !out_rows.down())
                return false;
            ragged = ragged && std::memcmp(out_rows.host.data(), out_tile.host.data(), std::size_t{inputs} * outputs * sizeof(float)) == 0;
        }
        if (!ragged) std::printf("FAIL launch_integer depends on the schedule it picks (lut%u K=%u)\n", Bits, width);
    } else {
        // No tensor schedule on this device: both tensor launchers must refuse with an error code and launch nothing,
        // and the lane schedule below is compared with the host statement of the same identity instead.
        const kr::F16Args refused{tiles.device, row_scale.device, lut16.device, input16.device, out_f16.device, outputs, kInputs, width};
        host_equal = kr::launch_integer(integer, nullptr) == hipErrorNotSupported &&
                     kr::launch_tile_f16<Bits>(refused, nullptr) == hipErrorNotSupported;
        if (!host_equal) std::printf("FAIL the tensor launchers do not refuse with hipErrorNotSupported (lut%u K=%u)\n", Bits, width);
        for (std::size_t m = 0; m < kIntegerInputs; ++m)
            for (std::size_t n = 0; n < outputs; ++n) out_tile.host[m * outputs + n] = rl::reference_dot_lanes(image, n, reference_pack, m);
    }

    // Lane schedule: M = 1 for every input row, then M = 2, 3, 4 on consecutive rows; each against the tensor reference
    // (the host reference where the device has no tensor schedule).
    bool lanes = true;
    for (unsigned rows = 1U; rows <= kr::kMaxRowsValu; ++rows)
        for (unsigned first = 0; first + rows <= kIntegerInputs; first += rows) {
            auto p = integer;
            p.inputs = rows;
            p.codes = codes.device + std::size_t{first} * (width / 8U);
            p.scales = scales.device + std::size_t{first} * blocks;
            p.out = out_rows.device + std::size_t{first} * outputs;
            if (!ok(kr::launch_rows_valu(p, nullptr), "rows_valu")) return false;
            if (first + 2U * rows > kIntegerInputs) {
                if (!ok(hipDeviceSynchronize(), "sync") || !out_rows.down()) return false;
                const std::size_t count = std::size_t{first + rows} * outputs;
                const bool equal = std::memcmp(out_rows.host.data(), out_tile.host.data(), count * sizeof(float)) == 0;
                if (!equal) std::printf("FAIL rows_valu<%u> != %s (lut%u K=%u)\n", rows, tensor ? "tile_iu8" : "host reference", Bits, width);
                lanes = lanes && equal;
            }
        }
    if (!tensor) {
        const bool all = pack && pack16 && host_equal && lanes;
        std::printf("%s rot-lut%u-g32 K=%u outputs=%u tiles=%u inputs=%u: pack=bitwise M1..%u==host bitwise, tensor launchers "
                    "refused; tile_iu8 and tile_f16 not run\n",
                    all ? "PASS" : "FAIL", Bits, width, outputs, outputs * blocks, kInputs, kr::kMaxRowsValu);
        return all;
    }

    // FP16 evaluation: the one-wave reference kernel against the double reference of the same operands ...
    const kr::F16Args f16_args{tiles.device, row_scale.device, lut16.device, input16.device, out_f16.device, outputs, kInputs, width};
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, reference_tile_f16<Bits>, dim3((outputs + 15U) / 16U, (kInputs + 15U) / 16U), dim3(32U), 0U,
                         nullptr, f16_args);
    if (!ok(hipGetLastError(), "reference_tile_f16") || !ok(hipDeviceSynchronize(), "sync") || !out_f16.down()) return false;
    bool f16 = true;
    double worst = 0.0;
    for (std::size_t m = 0; m < kInputs; ++m)
        for (std::size_t n = 0; n < outputs; ++n) {
            double magnitude = 0.0;
            for (std::size_t j = 0; j < width; ++j)
                magnitude += std::fabs(static_cast<double>(strix::weight::ieee_half::decode(lut[(image.tier(n, j) << Bits) | image.code(n, j)])) *
                                       static_cast<double>(strix::weight::ieee_half::decode(reference_f16[m * width + j])));
            magnitude *= static_cast<double>(image.row_scale[n]);
            const double reference = rl::reference_dot_fp16(image, n, reference_f16.data() + m * width);
            const double error = std::fabs(static_cast<double>(out_f16.host[m * outputs + n]) - reference) / (magnitude + 1e-30);
            worst = std::max(worst, error);
            // Exact FP16 products summed in FP32 in any order, then one scale product: (K + 4) 2^-24 of the absolute sum.
            f16 = f16 && error <= static_cast<double>(width + 4U) * 0x1p-24;
        }
    if (!f16) std::printf("FAIL reference_tile_f16 beyond the FP32 summation bound (lut%u K=%u, worst %.3g)\n", Bits, width, worst);
    // ... and tile_f16 against it, bit for bit: every wave count on all rows, the automatic choice on ragged row counts.
    bool waves_equal = true;
    const auto compare_waves = [&](unsigned inputs, unsigned waves) {
        auto p = f16_args;
        p.inputs = inputs;
        p.out = out_waves.device;
        std::fill(out_waves.host.begin(), out_waves.host.end(), -1.0F);
        if (!out_waves.up() || !ok(kr::launch_tile_f16<Bits>(p, nullptr, waves), "tile_f16") || !ok(hipDeviceSynchronize(), "sync") ||
            !out_waves.down())
            return false;
        bool equal = std::memcmp(out_waves.host.data(), out_f16.host.data(), std::size_t{inputs} * outputs * sizeof(float)) == 0;
        for (std::size_t i = std::size_t{inputs} * outputs; equal && i < out_waves.host.size(); ++i) equal = out_waves.host[i] == -1.0F;
        if (!equal) std::printf("FAIL tile_f16 waves=%u inputs=%u != one-wave reference (lut%u K=%u)\n", waves, inputs, Bits, width);
        waves_equal = waves_equal && equal;
        return true;
    };
    for (const unsigned waves : {1U, 2U, 4U, 8U})
        if (!compare_waves(kInputs, waves)) return false;
    for (const unsigned inputs : {1U, 16U, 17U, 37U, 64U, 65U, 113U})
        if (!compare_waves(inputs, 0U)) return false;

    const bool all = pack && pack16 && aligned && host_equal && multi && ragged && lanes && f16 && waves_equal;
    std::printf("%s rot-lut%u-g32 K=%u outputs=%u tiles=%u inputs=%u: pack=bitwise rows_valu M1..%u==tile_iu8_multi M1..96==host bitwise, "
                "f16 waves 1/2/4/8==reference bitwise, f16 worst %.3g of |sum|\n",
                all ? "PASS" : "FAIL", Bits, width, outputs, outputs * blocks, kInputs, kr::kMaxRowsValu, worst);
    return all;
}

}  // namespace

int main() {
    // Nothing here may leave main as an exception: a refused launch or a failed device call is a FAIL line and exit 1.
    try {
        std::mt19937 rng(20261209U);
        rl::Lut4Header fitted;
        fitted.table = {6, 19, 32, 46, 60, 77, 98, 127};
        rl::Lut6Header six, dense;
        for (unsigned i = 0; i < 32U; ++i) {
            six.table[i] = static_cast<std::int8_t>(3 + 4 * static_cast<int>(i));     // 3 .. 127
            dense.table[i] = static_cast<std::int8_t>(96 + static_cast<int>(i));      // 96 .. 127
        }
        const bool tensor = kr::tensor_schedules_available();
        if (!tensor) {
            const auto reason = kr::tensor_schedules_refusal();
            std::printf("SKIP tile_iu8 and tile_f16 on this device (%.*s): byte select, input packs and rows_valu against the host "
                        "reference only\n",
                        static_cast<int>(reason.size()), reason.data());
        }
        bool all = probe();
        all = run<4>(2048U, 125U, rl::Lut4Header{rl::kVersion, 0, rl::kDefaultLut4Table}, rng, tensor) && all;  // 1000 tiles
        all = run<4>(512U, 501U, fitted, rng, tensor) && all;                                                 // 1002 tiles
        all = run<4>(256U, 19U, fitted, rng, tensor) && all;                                                  // one tile per row, ragged N
        all = run<6>(2048U, 125U, six, rng, tensor) && all;
        all = run<6>(512U, 501U, dense, rng, tensor) && all;
        all = run<6>(256U, 19U, six, rng, tensor) && all;
        // A final unpaired K256 tile, a partial output wave and ragged activation rows.
        all = run<4>(768U, 17U, fitted, rng, tensor) && all;
        all = run<6>(768U, 17U, dense, rng, tensor) && all;
        return all ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
    } catch (...) {
        std::printf("FAIL unknown exception\n");
    }
    return 1;
}
