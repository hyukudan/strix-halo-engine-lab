// Host tests of the Intel backend scaffold: binary16 rounding, the dense-q8a8 reference kernel, the xpu-smi parser,
// arch selection and the no-SYCL stubs. No device, no oneAPI toolchain.
#include "intel/arch/xe2/caps.hpp"
#include "intel/core/backend.hpp"
#include "intel/core/reference.hpp"
#include "strix/device/intel_enumerator.hpp"

#include <cmath>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _MSC_VER
#include <crtdbg.h>
#endif

namespace {
using namespace strix;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void half_rounding() {
    namespace h = intel::fp16;
    require(h::from_float(1.0F) == 0x3c00U, "1.0");
    require(h::from_float(-2.0F) == 0xc000U, "-2.0");
    require(h::from_float(65504.0F) == 0x7bffU, "max finite");
    require(h::from_float(65519.0F) == 0x7bffU, "below the inf boundary");
    require(h::from_float(65520.0F) == 0x7c00U, "inf boundary");
    require(h::from_float(std::numeric_limits<float>::infinity()) == 0x7c00U, "inf");
    require((h::from_float(std::numeric_limits<float>::quiet_NaN()) & 0x7c00U) == 0x7c00U &&
                (h::from_float(std::numeric_limits<float>::quiet_NaN()) & 0x3ffU) != 0U, "nan");
    require(h::from_float(1.0F + 1.0F / 2048.0F) == 0x3c00U, "tie to even (down)");
    require(h::from_float(1.0F + 3.0F / 2048.0F) == 0x3c02U, "tie to even (up)");
    require(h::from_float(std::ldexp(1.0F, -24)) == 0x0001U, "smallest subnormal");
    require(h::from_float(std::ldexp(1.0F, -25)) == 0x0000U, "half of smallest subnormal ties to zero");
    require(h::from_float(std::ldexp(1.0F, -14)) == 0x0400U, "smallest normal");
    require(h::from_float(-0.0F) == 0x8000U, "-0");
    for (std::uint32_t b = 0; b < 0x10000U; ++b) {  // every finite half round-trips
        const auto bits = static_cast<std::uint16_t>(b);
        if ((bits & 0x7c00U) == 0x7c00U) continue;
        require(h::from_float(h::to_float(bits)) == bits, "round trip");
    }
}

void dense_reference() {
    const std::uint32_t in = 128, count = 3, rows = 2, x_stride = 160, blocks = in / 32;
    const std::uint32_t k_bytes = 34, row_bytes = k_bytes + blocks * 34 + 6;  // a K part offset and row padding
    std::vector<std::uint8_t> weight(count * row_bytes, 0xee);
    std::vector<std::int8_t> codes(rows * x_stride);
    std::vector<float> deltas(rows * (x_stride / 32));
    for (std::uint32_t o = 0; o < count; ++o)
        for (std::uint32_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = weight.data() + o * row_bytes + k_bytes + b * 34;
            const std::uint16_t d = intel::fp16::from_float(0.0625F * static_cast<float>(1 + (o + b) % 3));
            std::memcpy(blk, &d, 2);
            for (std::uint32_t j = 0; j < 32; ++j) blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>((static_cast<int>(o * 7 + b * 5 + j * 3) % 255) - 127));
        }
    for (std::uint32_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::int8_t>((static_cast<int>(i * 11) % 255) - 127);
    for (std::uint32_t i = 0; i < deltas.size(); ++i) deltas[i] = 0.01F * static_cast<float>(1 + i % 4);
    const std::uint32_t out_stride = 4;
    std::vector<float> out(rows * out_stride, 7.0F);
    intel::dense::Q8A8View v;
    v.weight = weight.data();
    v.codes = codes.data();
    v.deltas = deltas.data();
    v.out = out.data();
    v.row_bytes = row_bytes;
    v.k_bytes = k_bytes;
    v.in = in;
    v.count = count;
    v.rows = rows;
    v.x_stride = x_stride;
    v.out_stride = out_stride;
    require(intel::dense::supported(v), "view supported");
    intel::dense::run_reference(v);
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t o = 0; o < count; ++o) {
            double want = 0.0;
            for (std::uint32_t k = 0; k < in; ++k) {
                const std::uint8_t* blk = weight.data() + o * row_bytes + k_bytes + (k / 32) * 34;
                std::uint16_t d = 0;
                std::memcpy(&d, blk, 2);
                const float w16 = intel::fp16::round(static_cast<float>(static_cast<std::int8_t>(blk[2 + k % 32])) * intel::fp16::to_float(d));
                const float a16 = intel::fp16::round(static_cast<float>(codes[r * x_stride + k]) * deltas[r * (x_stride / 32) + k / 32]);
                want += static_cast<double>(w16) * static_cast<double>(a16);
            }
            const float got = out[r * out_stride + o];
            require(std::fabs(static_cast<double>(got) - want) <= 1e-4 * (1.0 + std::fabs(want)), "reference sum");
        }
        require(out[r * out_stride + 3] == 7.0F, "padding column untouched");
    }
    const auto first = out;
    v.accumulate = 1;
    intel::dense::run_reference(v);
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t o = 0; o < count; ++o) require(out[r * out_stride + o] == first[r * out_stride + o] * 2.0F, "accumulate");
    v.in = 96;
    require(!intel::dense::supported(v), "in % 128 refused");
}

void listing() {
    const char* csv =
        "Device ID,Device Name,UUID,PCI Device ID,PCI BDF Address,Memory Physical Size\n"
        "0,\"Intel(R) Arc(TM) B580 Graphics\",00000000-0000-0003-0000-0000e20b8086,0xe20b,0000:03:00.0,12216.00 MiB\n"
        "1,Intel(R) Arc(TM) 140V GPU (16GB),00000000-0000-0000-0000-000064a08086,0x64a0,0000:00:02.0,16 GiB\r\n";
    const auto v = device::parse_xpu_smi(csv);
    require(v.size() == 2, "two devices");
    require(v[0].ordinal == 0 && v[0].vendor == device::Vendor::intel, "ordinal and vendor");
    require(v[0].name == "Intel(R) Arc(TM) B580 Graphics", "quoted name");
    require(v[0].arch == "xe2-bmg" && !v[0].integrated, "discrete arch");
    require(v[0].pci == "0000:03:00.0", "pci");
    require(v[0].memory_bytes == 12216ULL << 20, "memory MiB");
    require(v[0].uuid == "00000000-0000-0003-0000-0000e20b8086", "uuid");
    require(v[1].arch == "xe2-lnl" && v[1].integrated, "integrated arch");
    require(v[1].memory_bytes == 16ULL << 30, "memory GiB");
    require(device::parse_xpu_smi("").empty(), "empty listing");
    require(device::intel_arch_from_device_id(0xb080U) == "xe3-ptl", "ptl");
    require(device::intel_arch_from_device_id(0x56a0U).empty(), "Alchemist is not a target");
    require(device::level_zero_selector(1) == "level_zero:1", "selector");
}

void discovery() {
    require(std::string_view(device::xpu_smi_discovery_command) == "xpu-smi discovery --dump 1,2,4,11,16,24",
            "discovery must request physical memory and PCI device ID");
    const std::string header = "Device ID, Device Name, SOC UUID, PCI BDF Address, Memory Physical Size, PCI Device ID\r\n";
    const std::string first = "8,\"Arc, \"\"A\"\"\",abbc0000000000000000000000000000,03:00.0,12.5 GiB,0XE20B\n";
    const auto visible = device::parse_xpu_smi(header + first);
    require(visible.size() == 1 && visible[0].ordinal == 8 && visible[0].name == "Arc, \"A\"" &&
            visible[0].uuid == "abbc0000-0000-0000-0000-000000000000" && visible[0].pci == "0000:03:00.0" &&
            visible[0].memory_bytes == (25ULL << 29) && visible[0].arch == "xe2-bmg", "physical inventory");
    const auto unknown = device::parse_xpu_smi(header + "0,Card,,04:00.0,128,56a0\n");
    require(unknown.size() == 1 && unknown[0].arch.empty(), "unknown PCI family remains unknown");
    require(device::intel_arch_from_device_id(0x1e20bU).empty(), "wide PCI IDs cannot alias Xe2");
    const auto deny = [](const std::string& csv, std::string_view reason) {
        try { (void)device::parse_xpu_smi(csv); }
        catch (const std::invalid_argument& error) {
            require(std::string_view(error.what()).find(reason) != std::string_view::npos, "inventory diagnostic");
            return;
        }
        require(false, "bad inventory accepted");
    };
    deny("Device ID,Device Name,SOC UUID,GFX Firmware Version,PCI BDF Address,Memory Bus Width\n",
         "incomplete inventory");
    deny("Device ID,Device Name,PCI Device ID,Memory Physical Size\n", "incomplete inventory");
    deny("Device ID,Device Name,UUID,PCI Device ID,Device ID,Memory Physical Size\n", "duplicate");
    deny(header + "2,card,,03:00.0,100\n", "incomplete");
    deny(header + "2,card,,,100,e20b\n", "missing UUID");
    deny(header + "2,\"card,,03:00.0,100,e20b\n", "quote");
    deny(header + "2,\"card\"junk,,03:00.0,100,e20b\n", "quoted data");
    deny(header + "2,card,,03:00.0,,e20b\n", "missing memory");
    deny(header + "2x,card,,03:00.0,100,e20b\n", "index");
    for (const auto* id : {"", "0x", "0x1e20b", "E20Btail", "-1", "e20b.0", "1000000000000000000"})
        deny(header + "0,card,,03:00.0,100," + id + "\n", "PCI device ID");
    for (const auto* row : {"8,B,,04:00.0,1,e20b", "1,B,,0000:03:00.0,1,e20b",
                            "1,B,ABBC0000-0000-0000-0000-000000000000,04:00.0,1,e20b"})
        deny(header + first + row + "\n", "duplicate");
}

void dense_boundaries_and_bits() {
    std::uint8_t weight[136]{};
    std::int8_t codes[128]{};
    float deltas[4]{4096.0F, 1.0F, 4096.0F, 1.0F};
    float out = 0.0F;
    intel::dense::Q8A8View v{weight, codes, deltas, &out, 136, 0, 128, 1, 1, 128, 1, 0};
    require(intel::dense::supported(v), "exact row boundary accepted");
    v.k_bytes = 0xffffffe0U;
    require(!intel::dense::supported(v), "wrapped K offset rejected");
    v.k_bytes = 1;
    require(!intel::dense::supported(v), "one byte beyond row rejected");
    v.k_bytes = 0;
    v.in = v.x_stride = 0xffffff80U;
    v.row_bytes = 0xffffffffU;
    require(!intel::dense::supported(v), "wrapped block product rejected");
    v.in = v.x_stride = 128;
    v.k_bytes = 0xffffffffU - 136U;
    require(intel::dense::supported(v), "max row exact fit accepted without execution");
    ++v.k_bytes;
    require(!intel::dense::supported(v), "max row overflow rejected");
    v.k_bytes = 0;
    v.row_bytes = 136;
    v.rows = 0;
    require(!intel::dense::supported(v), "zero rows rejected");
    v.rows = 1;
    v.count = 0;
    require(!intel::dense::supported(v), "zero count rejected");
    v.count = 1;
    v.in = 0;
    require(!intel::dense::supported(v), "zero input rejected");
    v.in = 128;
    // Literal half encodings; ascending FP32 gives ((2^24 + 1) - 2^24) + 1 = 1,
    // whereas a double accumulator gives 2. No conversion helper supplies the expectation.
    for (std::size_t b = 0; b < 4; ++b) {
        const std::uint16_t bits = b % 2 == 0 ? 0x6c00U : 0x3c00U;
        std::memcpy(weight + b * 34, &bits, sizeof bits);
        weight[b * 34 + 2] = b == 2 ? 0xffU : 1U;
        codes[b * 32] = 1;
    }
    intel::dense::run_reference(v);
    require(std::bit_cast<std::uint32_t>(out) == 0x3f800000U, "ascending FP32 bits");
    v.accumulate = 1;
    intel::dense::run_reference(v);
    require(std::bit_cast<std::uint32_t>(out) == 0x40000000U, "accumulated FP32 bits");
}

void memory_boundaries() {
    const auto parse = [](const char* size) {
        return device::parse_xpu_smi(std::string("Device ID,Device Name,PCI BDF,PCI Device ID,Memory Physical Size\n"
                                                 "0,card,03:00.0,e20b,") + size + "\n");
    };
    for (const char* size : {"nan MiB", "inf MiB", "-inf GiB", "-1 MiB", "1e300 GiB", "1e309 MiB",
                             "17179869184 GiB", "18014398509481984 KiB", "1 MiBextra", "8 mbits", "1 Gib/s"}) {
        bool refused = false;
        try { (void)parse(size); } catch (const std::invalid_argument&) { refused = true; }
        require(refused, "nonfinite/overflow memory rejected");
    }
    require(parse("0 MiB")[0].memory_bytes == 0, "zero memory");
    require(parse("2")[0].memory_bytes == 2097152 && parse("2 mIb")[0].memory_bytes == 2097152, "default MiB");
    require(parse("2MB")[0].memory_bytes == 2000000 && parse("1.5 GB")[0].memory_bytes == 1500000000, "SI memory");
    require(parse("1 kB")[0].memory_bytes == 1000 && parse("1 KiB")[0].memory_bytes == 1024, "kB and KiB");
    require(parse("0.00048828125 KiB")[0].memory_bytes == 1, "half byte rounds up");
    require(parse("18014398509481982 KiB")[0].memory_bytes == 0xfffffffffffff800ULL, "below 2^64 accepted");
}

void arch_and_stubs() {
    require(intel::arch::xe2::kSubgroup == 16U, "sub-group");
    if (intel::sycl_built()) return;  // the stubs below describe the build without SYCL
    intel::Queue q;
    intel::Capabilities caps;
    require(intel::open_queue(0, &q, &caps) == intel::Status::not_built && q.impl == nullptr, "open_queue stub");
    void* p = &q;
    require(intel::allocate(q, intel::MemoryKind::shared, 64, &p) == intel::Status::not_built && p == nullptr, "allocate stub");
    require(intel::synchronize(q) == intel::Status::not_built, "synchronize stub");
    require(intel::enqueue_dense_q8a8(q, intel::dense::Q8A8View{}) == intel::Status::unsupported, "invalid view first");
    require(std::string(intel::status_name(intel::Status::not_built)) == "not_built", "status name");
}

void linear_plan() {
    using intel::LinearPath;
    using intel::LinearPolicy;
    using intel::Status;
    using namespace intel::arch::xe2;
    constexpr auto draft = LinearPolicy::xmx_fp16_f32_v1;
    intel::Capabilities caps;
    caps.arch = "xe2-bmg";
    caps.device_usm = true;
    caps.subgroup = kSubgroup;
    const auto missing = intel::plan_linear(Status::unsupported, caps, draft, 1, kMatN, kMatK);
    require(missing.path == LinearPath::refused && missing.reason == "no eligible Intel Level Zero GPU", "no device");
    require(intel::plan_linear(Status::ok, caps, draft, 1, kMatN, kMatK).path == LinearPath::reference,
            "architecture and subgroup alone cannot admit joint matrix");
    caps.xmx = true;
    caps.subgroup = 8;
    require(intel::plan_linear(Status::ok, caps, draft, 1, kMatN, kMatK).path == LinearPath::reference,
            "wrong subgroup");
    caps.subgroup = kSubgroup;
    const auto gemv = intel::plan_linear(Status::ok, caps, draft, 1, kMatN, kMatK);
    require(gemv.path == LinearPath::xmx && gemv.padded_batch == kMatM, "GEMV padded to one tile");
    const auto batch = intel::plan_linear(Status::ok, caps, draft, kMatM + 1U, kMatN, kMatK);
    require(batch.path == LinearPath::xmx && batch.padded_batch == 2U * kMatM, "batch padded to next tile");
    require(intel::plan_linear(Status::ok, caps, LinearPolicy::reference, 1, kMatN, kMatK).path == LinearPath::reference,
            "draft stays off by default");
    require(intel::plan_linear(Status::ok, caps, draft, 1, kMatN + 1U, kMatK).path == LinearPath::reference &&
            intel::plan_linear(Status::ok, caps, draft, 1, kMatN, kMatK + 1U).path == LinearPath::reference,
            "untiled dimensions use reference");
    require(intel::plan_linear(Status::ok, caps, draft, std::numeric_limits<std::size_t>::max(), kMatN, kMatK).path ==
            LinearPath::reference, "overflow uses reference");
    require(packed_b_offset(0, 1, kMatN) == 2 && packed_b_offset(1, 1, kMatN) == 3 &&
            packed_b_offset(2, 0, kMatN) == 2U * kMatN &&
            packed_b_offset(kMatK - 1U, kMatN - 1U, kMatN) == kMatK * kMatN - 1U, "packed B offsets");

    std::array<float, 6> matrix{};
    require(intel::linear_batch({matrix, 3, 2}, 4, 6) == 2U, "FP32 row layout");
    bool rejected = false;
    try { (void)intel::linear_batch({matrix, 3, 2}, 4, 5); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "short output refused");
}

void reference_admission() {
    using intel::Status;
    intel::Capabilities caps;
    require(intel::reference_refusal(Status::unsupported, caps) == "no eligible Intel Level Zero GPU", "no device reason");
    require(intel::reference_refusal(Status::device_error, caps) == "failed to open the Level Zero GPU queue", "open failure reason");
    require(!intel::reference_refusal(Status::ok, caps).empty(), "unknown architecture refused");
    caps.arch = "xe2-bmg";
    require(intel::reference_refusal(Status::ok, caps) == "Intel reference requires device USM allocations", "USM reason");
    caps.device_usm = true;
    require(intel::reference_refusal(Status::ok, caps).empty(), "Arc reference admits without XMX");
    caps.integrated = true;
    require(!intel::reference_refusal(Status::ok, caps).empty(), "integrated refused");
    if (!intel::sycl_built()) {
        bool declined = false;
        try { (void)intel::open_reference(); }
        catch (const std::runtime_error& error) {
            declined = std::string_view(error.what()) == intel::reference_refusal(Status::not_built, caps);
        }
        require(declined, "host-only open must refuse with reason");
    }

    std::array<std::uint8_t, 68> packed{};
    require(intel::q8_weight_grid_bytes({packed.data(), 2, 32, 34}) == packed.size(), "packed rows");
    packed[1] = 0x3cU; // 1.0 half scale
    packed[2] = 0xfdU; // -3 signed code
    require(intel::dense::q8_row_dot<false>(packed.data(), 32, [](std::uint32_t, std::uint32_t lane) {
        return lane == 0U ? 2.0F : 0.0F;
    }) == -6.0F, "Q8-by-F32 dot");
    bool rejected = false;
    try { (void)intel::q8_weight_grid_bytes({packed.data(), 2, 32, 35}); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "wrong matrix pitch refused");

    std::array<float, 8> query{};
    std::array<float, 6> keys{}, values{};
    core::DenseAttentionRow row{query, keys, values, 3, 4, 1, 2};
    require(intel::attention_score_elements(row, query.size()) == 12, "GQA score extent");
    row.kv_heads = 3;
    rejected = false;
    try { (void)intel::attention_score_elements(row, query.size()); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid grouping refused");
    row.kv_heads = 1;
    row.positions = std::numeric_limits<std::size_t>::max();
    rejected = false;
    try { (void)intel::attention_score_elements(row, query.size()); }
    catch (const std::overflow_error&) { rejected = true; }
    require(rejected, "context extent overflow refused");
}

void reference_options(bool enabled) {
    const auto options = intel::reference_options();
    require(options.batch_submissions == enabled && options.reuse_scratch == enabled &&
            options.print_stats == enabled && options.gather_image_limit == (enabled ? 65536U : 0U),
            "Intel reference schedule overrides");
}
} // namespace

int main(int argc, char** argv) {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        const std::string name = argc == 2 ? argv[1] : "";
        if (name == "dense") dense_boundaries_and_bits();
        else if (name == "memory") memory_boundaries();
        else if (name == "discovery") discovery();
        else if (name == "reference") reference_admission();
        else if (name == "schedule-on") reference_options(true);
        else if (name == "schedule-off") reference_options(false);
        else if (name == "linear-plan") linear_plan();
        else {
            require(name.empty(), "unknown test name");
            half_rounding();
            dense_reference();
            listing();
            arch_and_stubs();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "intel backend host tests: FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("intel backend host tests: ok (sycl %s)\n", strix::intel::sycl_built() ? "built" : "absent");
    return 0;
}
