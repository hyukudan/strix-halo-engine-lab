#include "strix/launch_dispatch.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/exec/catalog.hpp"
// X1 and D4 headers coexist in one translation unit (no shared type names).
#include "strix/exec/compiler.hpp"
#include "strix/exec/program.hpp"

#include "strix/device/runtime.hpp"
#include "strix/weight/registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace catalog_test {
strix::cuda::arch::ModuleImages native_images();
strix::cuda::arch::ModuleImages mixed_images();
} // namespace catalog_test

namespace {

using namespace strix::exec;
namespace device = strix::device;
namespace graph = strix::graph;
namespace lowprec = strix::lowprec;
namespace weight = strix::weight;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct BindingFixture {
    const LauncherRef* expected = nullptr;
    unsigned calls = 0;
};

int enqueue(void* binding, void* stream) { return binding == stream ? 0 : 1; }

EntryLaunch resolve(void* context, const LauncherRef& launcher, const LaunchSite& site) {
    auto& fixture = *static_cast<BindingFixture*>(context);
    if (&launcher != fixture.expected || site.backend_args != context) return {};
    ++fixture.calls;
    return {enqueue, context};
}

// The first bootstrap_count entries are the incumbent bootstrap rows (generated first, in manifest order); entries
// imported from package fragments after them carry their own declared cost / workspace contracts.
void check_entries(Backend backend, device::ArchMask arch, device::ArchMask other_arch, std::size_t expected_count,
                   std::size_t bootstrap_count) {
    const auto& catalog = Catalog::builtin(backend);
    const auto entries = Catalog::builtin_entries(backend);
    require(entries.size() == expected_count && catalog.size() == entries.size(), "unexpected builtin key count");
    BindingFixture fixture;
    EntryBinder arena{resolve, &fixture};
    device::Profile profile{};
    profile.memory_gbytes_ps = 1;
    profile.peaks.fp32 = 1;
    profile.peaks.fp16 = 2;
    profile.peaks.bf16 = 4;

    const auto& weights = weight::builtin_registry();
    std::size_t index = 0;
    for (const auto& entry : entries) {
        const bool bootstrap = index++ < bootstrap_count;
        const auto found = catalog.find(entry.key, arch);
        require(found.size() == 1 && found.front() == &entry, "key must resolve uniquely to its original entry");
        require(catalog.find(entry.key, other_arch).empty(), "wrong architecture must miss");
        require(catalog.find(entry.key, device::ArchMask::none).empty(), "unknown architecture must miss");
        require(entry.reference == ReferenceClass::base && !entry.identity.empty(), "missing BASE identity");
        require(entry.key.weight.name.empty() || weight::find_format(weights, entry.key.weight),
                "weight format absent from the registry");

        LaunchSite site;
        site.rows = std::array{1U, 2U, 9U, 33U}.at(static_cast<std::size_t>(entry.key.rows));
        site.backend_args = &fixture;
        site.weight_bytes = entry.key.weight.name.empty() ? 0U : 1000U;
        site.state_bytes = 1000;
        site.macs = 500000;
        site.launches = 2;
        site.scratch = {4096, 128};
        const EntryCost cost = entry.cost(site, profile);
        require(cost.weight_bytes == site.weight_bytes && cost.state_bytes == site.state_bytes && cost.macs == site.macs,
                "cost lost site measurements");
        if (bootstrap) {
            require(cost.us == (site.weight_bytes == 0 ? 1.0 : 2.0) && cost.launches == site.launches,
                    "cost lost profile units");
            WorkspaceNeed reported{};
            entry.workspace(site, reported);
            require(reported.bytes == site.scratch.bytes && reported.alignment == site.scratch.alignment,
                    "scratch requirements changed");
        }

        fixture.expected = entry.launcher;
        const auto bound = entry.bind(site, arena);
        require(bound && bound.enqueue(bound.binding, &fixture) == 0, "host launcher binding did not resolve");
        site.rows = 0;
        require(!entry.bind(site, arena), "zero rows reached the resolver");
    }
    require(fixture.calls == entries.size(), "each valid builtin site must bind exactly once");
}

void check_named_keys() {
    using enum RowsClass;
    using enum OperandClass;
    const auto& cuda = Catalog::builtin(Backend::cuda);
    const auto& hip = Catalog::builtin(Backend::hip);
    const device::Capabilities sm120{12, 0};
    const KernelKey bf16{graph::Op::linear, "rows", weight::kBf16WeightStorage, f32_fma, r9_32};
    const auto direct = cuda.find(bf16, sm120);
    require(direct.size() == 1 && direct.front()->launcher->symbol == "strix::cuda_core::dense_rows" &&
            direct.front()->launcher->mode == "fp32", "CUDA FP32 dense launcher");
    const KernelKey mma{graph::Op::linear, "rows.multi", weight::kQ8WeightStorage, bf16_mma, r2_8};
    const auto grouped = cuda.find(mma, sm120);
    require(grouped.size() == 1 && grouped.front()->launcher->symbol == "strix::cuda_core::dense_mma_launch" &&
            grouped.front()->launcher->mode == "mma3", "CUDA MMA3 dense launcher");
    const KernelKey nvfp4{graph::Op::linear, "rows.multi", {"gguf.nvfp4_tile.strix", 1}, f16_mma, r1};
    const auto w4a16 = cuda.find(nvfp4, sm120);
    require(w4a16.size() == 1 && w4a16.front()->launcher->symbol == "strix::cuda_core::nvfp4_dense_rows_multi" &&
            !w4a16.front()->capturable, "CUDA NVFP4 W4A16 multi launcher and scratch guard");
    require(cuda.find(bf16, device::Capabilities{8, 9}).size() == 1, "SM89 dense rows");
    require(cuda.find(nvfp4, device::Capabilities{12, 1}).size() == 1 &&
            cuda.find(nvfp4, device::Capabilities{12, 2}).empty() &&
            cuda.find(nvfp4, device::Capabilities{8, 9}).empty(), "CUDA 12.x exact lookup");
    for (const auto& format : {weight::FormatId{"nvidia.nvfp4", 1},
                               weight::FormatId{"block.mxfp8.e4m3-e8m0.g32", 1}}) {
        const KernelKey tail{graph::Op::combine, "microscaled.packed_down_combine_tail.k8", format, f32_fma, r1};
        const auto found = cuda.find(tail, sm120);
        require(found.size() == 1 &&
                found.front()->launcher->symbol == "strix::moe_core::microscaled_r1::launch_down_combine_tail" &&
                found.front()->launcher->mode == "r1.k8.conv4_residual", "CUDA fused down-combine tail launcher");
    }
    const KernelKey tall_bf16{graph::Op::linear, "tall", weight::kBf16WeightStorage, bf16_mma, tall};
    const auto tall_bf16_hit = cuda.find(tall_bf16, sm120);
    require(tall_bf16_hit.size() == 1 &&
            tall_bf16_hit.front()->launcher->symbol == "strix::cuda_core::dense_big_gemm" &&
            tall_bf16_hit.front()->launcher->mode == "bf16.terms3" &&
            cuda.find(tall_bf16, device::Capabilities{8, 9}).size() == 1,
            "CUDA tall BF16 launcher on SM120 and SM89");
    const KernelKey tall_fp4{graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1}, fp4_mma, tall};
    const auto tall_fp4_hit = cuda.find(tall_fp4, sm120);
    require(tall_fp4_hit.size() == 1 &&
            tall_fp4_hit.front()->launcher->symbol == "strix::cuda::core::nvfp4::tile::gemm_enqueue" &&
            cuda.find(tall_fp4, device::Capabilities{12, 1}).size() == 1 &&
            cuda.find(tall_fp4, device::Capabilities{8, 9}).empty(),
            "CUDA tall NVFP4 FP4 MMA launcher requires SM120/SM121");

    LaunchSite compute_site{};
    compute_site.macs = 1000000;
    device::Profile profile{};
    require(std::isinf(grouped.front()->cost(compute_site, profile).us), "missing compute peak must be unpriced");
    profile.peaks.bf16 = 2;
    profile.peaks.fp32 = 1;
    require(grouped.front()->cost(compute_site, profile).us == 1 && direct.front()->cost(compute_site, profile).us == 2,
            "compute cost must select the matching operand peak");

    const auto hip_arch = device::arch_mask("gfx1151");
    const auto gemv = hip.find(bf16, hip_arch);
    require(gemv.size() == 1 && gemv.front()->launcher->symbol == "strix::core::dense_linear::enqueue_bf16_tight_rows",
            "HIP direct BF16 GEMV launcher");
    const KernelKey hip_int4_gu{graph::Op::linear, "q4k_a8.gate_up", {"strix.int4_g128", 1}, f32_fma, r1};
    const KernelKey hip_int4_dn{graph::Op::linear, "q4k_a8.down", {"strix.int4_g128", 1}, f32_fma, r1};
    require(hip.find(hip_int4_gu, hip_arch).size() == 1 &&
            hip.find(hip_int4_gu, hip_arch).front()->launcher->symbol == "strix::moe_q4k_a8::enqueue_probe" &&
            hip.find(hip_int4_dn, hip_arch).size() == 1 &&
            hip.find(hip_int4_dn, hip_arch).front()->launcher->symbol == "strix::moe_q4k_a8::enqueue_down_rawdots",
            "HIP int4_g128 routed MoE decode launchers");
    BindingFixture fixture{gemv.front()->launcher, 0};
    EntryBinder arena{resolve, &fixture};
    LaunchSite site{};
    site.backend_args = &fixture;
    site.rows = 16;
    require(static_cast<bool>(gemv.front()->bind(site, arena)), "HIP direct GEMV row 16");
    site.rows = 17;
    require(!gemv.front()->bind(site, arena), "HIP direct GEMV row 17 is outside this partial rows class");
    site.rows = 8;
    require(!gemv.front()->bind(site, arena) && fixture.calls == 1, "wrong row class must decline before binding");
    require(device::arch_mask("sm_120a") == device::ArchMask::sm120 &&
            device::arch_mask("sm_121a") == device::ArchMask::sm121 &&
            device::arch_mask("sm_121") == device::ArchMask::sm121 &&
            device::arch_mask("sm_122") == device::ArchMask::none &&
            device::arch_mask("gfx0000") == device::ArchMask::none, "architecture mapping");
}

void check_target_images() {
    using device::ArchMask;
    using device::Capabilities;
    using strix::cuda::arch::Feature;
    using strix::cuda::arch::ModuleImages;
    const auto& catalog = Catalog::builtin(Backend::cuda);
    const auto entries = Catalog::builtin_entries(Backend::cuda);
    const auto feature_only = catalog_test::native_images();
    const auto linked = catalog_test::mixed_images();
    require(!feature_only.sm89 && !feature_only.sm120 && !feature_only.sm121 && !feature_only.pdl &&
            !feature_only.nvfp4.sm120 && feature_only.nvfp4.sm121,
            "a feature object sees only its own native image");
    require(linked.sm89 && linked.sm120 && !linked.sm121 && linked.pdl &&
            !linked.nvfp4.sm120 && linked.nvfp4.sm121,
            "a module inherits linked native images separately from real portable targets");
    const ModuleImages all{true, true, true, {true, true}, true};
    const Capabilities ada{8, 9, false, false, all};
    const Capabilities sm120{12, 0, true, true, all};
    const Capabilities sm121{12, 1, true, true, all};
    require(device::arch_mask("sm_89") == ArchMask::sm89 && device::arch_mask("sm_121") == ArchMask::sm121 &&
            device::arch_mask("sm_121a") == ArchMask::sm121 && device::arch_mask("sm_122") == ArchMask::none &&
            device::arch_mask("sm_1200") == ArchMask::none, "exact CUDA target names");
    const auto declared = [&](const KernelKey& key, Capabilities target) {
        const auto match = catalog.find(key, target);
        return match.size() == 1 ? match.front() : nullptr;
    };
    std::size_t portable = 0, native = 0, dependent = 0;
    for (const auto& entry : entries) {
        const auto& key = entry.key;
        const auto feature = entry.launcher->feature;
        const auto incumbent = catalog.find(key, sm120);
        const auto next = catalog.find(key, sm121);
        const auto older = catalog.find(key, ada);
        require(incumbent.size() == 1 && incumbent.front() == &entry &&
                declared(key, Capabilities{12, 0}) == &entry, "SM120 inventory and callbacks changed");
        require(next.size() == 1 && next.front()->arch == ArchMask::sm121 &&
                next.front()->identity.starts_with("cuda-sm121-") && next.front()->launcher == entry.launcher &&
                next.front()->cost == entry.cost && next.front()->workspace == entry.workspace &&
                next.front()->bind == entry.bind && next.front()->exact == entry.exact &&
                declared(key, Capabilities{12, 1}) == next.front(), "SM121 variant metadata");
        require(catalog.find(key, Capabilities{12, 2, true, true, all}).empty() &&
                catalog.find(key, Capabilities{8, 6, false, false, all}).empty() &&
                catalog.find(key, Capabilities{12, 1, true, true, ModuleImages{}}).empty(),
                "unknown targets and missing module images must decline");
        require(catalog.find(key, Capabilities{12, 1, true, true, linked}).empty() ==
                    (feature != Feature::native_nvfp4) &&
                catalog.find(key, Capabilities{12, 0, true, true, linked}).empty() ==
                    (feature == Feature::native_nvfp4),
                "feature-only and portable-only modules must remain distinct");
        auto build = sm121;
        build.module = ModuleImages{false, true, false, {true, false}, true};
        require(catalog.find(key, build).empty(), "SM121 cannot borrow any SM120 image");
        build = sm120;
        build.module = ModuleImages{false, false, true, {false, true}, true};
        require(catalog.find(key, build).empty(), "SM120 cannot borrow any SM121 image");
        build = sm121;
        build.module->nvfp4.sm121 = false;
        require(catalog.find(key, build).empty() == (feature == Feature::native_nvfp4),
                "only native arithmetic needs the feature-specific image");
        build = sm121;
        build.pdl = false;
        require(catalog.find(key, build).empty() == (feature == Feature::pdl), "runtime PDL availability");
        build = sm121;
        build.module->pdl = false;
        require(catalog.find(key, build).empty() == (feature == Feature::pdl), "module PDL availability");
        if (feature == Feature::portable) {
            ++portable;
            require(older.size() == 1 && older.front()->arch == ArchMask::sm89 &&
                    older.front()->identity.starts_with("cuda-sm89-") && older.front()->launcher == entry.launcher &&
                    declared(key, Capabilities{8, 9}) == older.front(), "SM89 portable variant");
        } else {
            if (feature == Feature::native_nvfp4) ++native;
            if (feature == Feature::pdl) ++dependent;
            require(older.empty() && catalog.find(key, Capabilities{8, 9}).empty(),
                    "SM89 cannot use PDL or native block scaling");
        }
    }
    require(portable == 156 && dependent == 8 && native == 18, "CUDA launcher feature census");

    const auto& hip = Catalog::builtin(Backend::hip);
    Capabilities wave{};
    wave.hip_arch = "gfx1151:xnack-";
    wave.wave_size = 32;
    const auto& first = Catalog::builtin_entries(Backend::hip).front();
    const auto found = hip.find(first.key, wave);
    require(found.size() == 1 && found.front() == &first, "qualified RDNA 3.5 target with feature suffix");
    for (const auto invalid : {"gfx1151:xnack+:xnack-", "gfx1151:sramecc-:sramecc+", "gfx1151:gfx1152", "gfx1151:"}) {
        wave.hip_arch = invalid;
        require(hip.find(first.key, wave).empty() && device::arch_mask(invalid) == ArchMask::none &&
                lowprec::device_for_gfx(invalid) == lowprec::Device::unknown,
                "invalid target qualifiers cannot select an exact or family body");
    }
    wave.hip_arch = "gfx1151:sramecc-:xnack-";
    require(hip.find(first.key, wave).size() == 1, "signed feature pairs retain the target identity");
    wave.wave_size = 64;
    require(hip.find(first.key, wave).empty(), "incompatible HIP wave");
    wave.wave_size = 32;
    wave.major = 12;
    require(hip.find(first.key, wave).empty(), "conflicting backend facts");
    wave.major = 0;
    for (const auto name : {"gfx1150", "gfx1152", "gfx1153", "gfx1159", "gfx11510"}) {
        wave.hip_arch = name;
        require(hip.find(first.key, wave).empty(), "an ISA family cannot select the gfx1151 body");
    }
    require(device::arch_mask("gfx1150") == ArchMask::gfx1150 && device::arch_mask("gfx1152") == ArchMask::gfx1152 &&
            device::arch_mask("gfx1153") == ArchMask::gfx1153 && device::arch_mask("gfx1159") == ArchMask::none,
            "known and unknown RDNA targets");
    require(device::arch_mask("gfx1200") == ArchMask::gfx1200 && device::arch_mask("gfx1201") == ArchMask::gfx1201 &&
            device::arch_mask("gfx1200:xnack-") == ArchMask::gfx1200 &&
            device::arch_mask("gfx942") == ArchMask::gfx942 && device::arch_mask("gfx950") == ArchMask::gfx950 &&
            device::arch_mask("gfx950:sramecc+") == ArchMask::gfx950 &&
            device::arch_mask("sm_100") == ArchMask::sm100 && device::arch_mask("sm_100a") == ArchMask::sm100 &&
            device::arch_mask("sm_103") == ArchMask::sm103 && device::arch_mask("sm_103a") == ArchMask::sm103 &&
            device::arch_mask("sm_130") == ArchMask::sm130 && device::arch_mask("sm_130a") == ArchMask::sm130,
            "future HIP and CUDA target names");

    // Future architectures match entries registered for their ArchMask (without borrowing gfx1151/sm120 entries).
    Catalog future;
    auto entry_gfx1200 = first;
    entry_gfx1200.arch = ArchMask::gfx1200;
    entry_gfx1200.identity = "hip-gfx1200-future-v1";
    auto entry_gfx950 = first;
    entry_gfx950.arch = ArchMask::gfx950;
    entry_gfx950.identity = "hip-gfx950-future-v1";
    auto entry_sm100 = entries.front();
    entry_sm100.arch = ArchMask::sm100;
    entry_sm100.identity = "cuda-sm100-future-v1";
    auto entry_sm103 = entries.front();
    entry_sm103.arch = ArchMask::sm103;
    entry_sm103.identity = "cuda-sm103-future-v1";
    auto entry_sm130 = entries.front();
    entry_sm130.arch = ArchMask::sm130;
    entry_sm130.identity = "cuda-sm130-future-v1";
    const std::array future_hip{entry_gfx1200, entry_gfx950};
    const std::array future_cuda{entry_sm100, entry_sm103, entry_sm130};
    future.add(future_hip);
    future.add(future_cuda);

    Capabilities rdna4{};
    rdna4.hip_arch = "gfx1200";
    rdna4.wave_size = 32;
    require(future.find(first.key, rdna4).size() == 1 && future.find(first.key, rdna4).front()->arch == ArchMask::gfx1200,
            "gfx1200 capability lookup");
    require(hip.find(first.key, rdna4).empty(), "gfx1200 must not borrow gfx1151 builtin entry");
    rdna4.wave_size = 64;
    require(future.find(first.key, rdna4).empty(), "gfx1200 requires wave32");

    Capabilities cdna4{};
    cdna4.hip_arch = "gfx950:sramecc+";
    cdna4.wave_size = 64;
    require(future.find(first.key, cdna4).size() == 1 && future.find(first.key, cdna4).front()->arch == ArchMask::gfx950,
            "gfx950 capability lookup");
    cdna4.wave_size = 32;
    require(future.find(first.key, cdna4).empty(), "gfx950 requires wave64");

    require(future.find(entries.front().key, Capabilities{10, 0}).size() == 1 &&
            future.find(entries.front().key, Capabilities{10, 0}).front()->arch == ArchMask::sm100 &&
            future.find(entries.front().key, Capabilities{10, 3}).size() == 1 &&
            future.find(entries.front().key, Capabilities{10, 3}).front()->arch == ArchMask::sm103 &&
            future.find(entries.front().key, Capabilities{13, 0}).size() == 1 &&
            future.find(entries.front().key, Capabilities{13, 0}).front()->arch == ArchMask::sm130,
            "sm_100/sm_103/sm_130 capability lookup");
}

void check_launchsite_cost_scratch() {
    // New CUDA cost-only binding sites must not allocate scratch or change default launch metadata.
    const LaunchSite site{.weight_bytes = 64U, .state_bytes = 32U, .macs = 128U,
                          .scratch = {}, .bytes_written = 16U};
    require(site.scratch.bytes == 0 && site.scratch.alignment == 1 &&
            site.launches == 1 && site.rows == 1 && site.backend_args == nullptr &&
            site.bytes_written == 16U, "CUDA cost-only LaunchSite default/scratch changed");
}

void check_operation_capabilities() {
    using lowprec::Device;
    using lowprec::Tier;
    using weight::DecoderFormat;
    using enum OperandClass;

    const auto hip = lowprec::operation_capabilities(
        {graph::Op::linear, DecoderFormat::q8_0, f32_fma, Tier::exact, Device::gfx1151});
    // Two compiled Q8_0 linear forms: the dense rows GEMV and the per-head rows of the decode heads.
    const auto hip_form = [&](std::string_view form) {
        for (const auto& c : hip) if (c.form == form) return &c;
        return static_cast<const lowprec::OperationCapability*>(nullptr);
    };
    const auto* hip_rows = hip_form("rows");
    const auto* hip_heads = hip_form("rows.heads");
    require(hip.size() == 2 && hip_rows && hip_heads && hip_rows->backend == Backend::hip &&
            hip_rows->identity == "hip-gfx1151-dense-rows-q8-fp32-v1" && !hip_rows->requires_qualification &&
            hip_heads->backend == Backend::hip && hip_heads->identity == "hip-gfx1151-dense-rows-heads-q8-r1-v1" &&
            !hip_heads->requires_qualification, "EXACT HIP rows identity");
    require(lowprec::operation_capabilities(
        {graph::Op::linear, DecoderFormat::q8_0, fp4_mma, Tier::exact, Device::gfx1151}).empty(),
        "activation class participates in the capability key");
    require(lowprec::operation_capabilities(
        {graph::Op::linear, DecoderFormat::q8_0, f32_fma, Tier::exact, Device::unknown}).empty(),
        "unknown device must decline");

    for (const auto sibling : {Device::rdna35, Device::gfx1150, Device::gfx1152, Device::gfx1153})
        require(lowprec::operation_capabilities(
            {graph::Op::linear, DecoderFormat::q8_0, f32_fma, Tier::exact, sibling}).empty(),
            "a hardware class alone cannot advertise exact gfx1151 operations");
    for (const auto target : {Device::sm_89, Device::sm_120, Device::sm_121}) {
        const auto rows = lowprec::operation_capabilities(
            {graph::Op::linear, DecoderFormat::q8_0, f32_fma, Tier::exact, target});
        const auto prefix = target == Device::sm_89 ? "cuda-sm89-" :
                            target == Device::sm_120 ? "cuda-sm120-" : "cuda-sm121-";
        require(!rows.empty() && std::all_of(rows.begin(), rows.end(), [&](const auto& row) {
            return row.identity.starts_with(prefix);
        }), "exact CUDA operation identity");
    }
    const auto trellis = lowprec::operation_capabilities(
        {graph::Op::linear, DecoderFormat::exl3_transport, f32_fma, Tier::exact, Device::gfx1151});
    require(trellis.size() == 1 && trellis.front().identity == "g4-exl3-v1" &&
            !trellis.front().requires_qualification, "transport EXACT identity");
    require(lowprec::operation_capabilities(
        {graph::Op::linear, DecoderFormat::exl3, f32_fma, Tier::exact, Device::gfx1151}).empty(),
        "transport and sidecar formats have distinct capability keys");

    const auto cuda = lowprec::operation_capabilities(
        {graph::Op::linear, DecoderFormat::nvfp4_tile, f16_mma, Tier::turbo, Device::sm_120});
    require(!cuda.empty() && cuda.front().backend == Backend::cuda &&
            cuda.front().requires_qualification, "CUDA tiled NVFP4 requires qualification");
    for (const auto tier : {Tier::exact, Tier::fast}) {
        require(lowprec::operation_capabilities(
            {graph::Op::linear, DecoderFormat::nvfp4_tile, f16_mma, tier, Device::sm_120}).empty(),
            "tiled NVFP4 is TURBO only");
    }
}

void check_add() {
    const auto entries = Catalog::builtin_entries(Backend::cuda);
    const auto& entry = entries.front();
    Catalog custom;
    custom.add(entries.first(1));
    const auto prior = custom.find(entry.key, entry.arch);
    auto other_target = entry;
    other_target.arch = device::ArchMask::sm121;
    other_target.identity = "cuda-sm121-test-v1";
    auto overlap = other_target;
    overlap.arch = device::ArchMask::sm121 | device::ArchMask::sm89;
    overlap.identity = "cuda-ambiguous-test-v1";
    const std::array ambiguous{other_target, overlap};
    try {
        custom.add(ambiguous);
        throw std::runtime_error("overlapping targets accepted");
    } catch (const std::invalid_argument&) {
        require(custom.find(entry.key, overlap.arch).empty(), "failed variant addition was partially published");
    }
    custom.add(std::span{&other_target, 1U});
    require(custom.find(entry.key, other_target.arch).front() == &other_target && custom.size() == 1 &&
            custom.find(entry.key, entry.arch | other_target.arch).front() == &entry && prior.front() == &entry,
            "disjoint target variants keep original spans, key count and fixed-mask preference");
    auto reused = other_target;
    reused.arch = device::ArchMask::sm89;
    try {
        custom.add(std::span{&reused, 1U});
        throw std::runtime_error("duplicate implementation identity accepted");
    } catch (const std::invalid_argument&) {
        require(custom.find(entry.key, reused.arch).empty(), "reused identity was published");
    }
    auto other_math = entry;
    other_math.key.math = Math::ieee_cr;
    auto other_revision = entry;
    ++other_revision.key.weight.revision;
    const std::array duplicate{other_math, entry};
    try {
        custom.add(duplicate);
        throw std::runtime_error("duplicate addition accepted");
    } catch (const std::invalid_argument&) {
        require(custom.find(other_math.key, entry.arch).empty() && custom.size() == 1, "partial duplicate addition");
    }
    custom.add(std::span{&other_math, 1U});
    custom.add(std::span{&other_revision, 1U});
    require(entry.key != other_math.key && custom.find(other_math.key, entry.arch).front() == &other_math &&
            custom.find(other_revision.key, entry.arch).front() == &other_revision && prior.front() == &entry,
            "math and format revision must participate in the key while earlier lookups stay valid");
    auto unresolved = entry;
    unresolved.key.prologue = 1;
    unresolved.bind = nullptr;
    try {
        custom.add(std::span{&unresolved, 1U});
        throw std::runtime_error("incomplete entry accepted");
    } catch (const std::invalid_argument&) {
        require(custom.find(unresolved.key, entry.arch).empty(), "incomplete entry was published");
    }
}

void check_calibrated_cost_and_profiles() {
    using enum OperandClass;
    using device::ArchMask;

    // 1. operand_peak_tops covers a4_imma (2x int8 on RDNA 3.5 when fp4 == 0, fp4 on Blackwell),
    //    f16_hilo (fp16), and i8_dp4a (4x fp32 when enabled, 0 when disabled).
    const auto halo = default_arch_profile(ArchMask::gfx1151);
    require(halo.arch == "gfx1151" && halo.memory_gbytes_ps == 243.0 && halo.unified && !halo.unmeasured &&
                halo.units == 40U && halo.peaks.fp32 == 29.7 && halo.peaks.int8 == 59.4 &&
                halo.peaks.int4 == 118.8,
            "gfx1151 default arch profile mismatch");
    require(operand_peak_tops(a8_imma, halo.peaks) == 59.4, "gfx1151 a8_imma peak mismatch");
    require(std::abs(operand_peak_tops(a4_imma, halo.peaks) - 118.8) < 1e-9,
            "gfx1151 a4_imma must reflect 2x int8 (118.8 TOPS) IU4 WMMA ceiling");
    require(operand_peak_tops(f16_hilo, halo.peaks) == 59.4, "f16_hilo must use fp16 peak");
    require(operand_peak_tops(i8_dp4a, halo.peaks, false) == 0.0 &&
                std::abs(operand_peak_tops(i8_dp4a, halo.peaks, true) - 4.0 * 29.7) < 1e-9,
            "i8_dp4a peak must honor dp4a_from_fp32");

    const auto bw = default_arch_profile(ArchMask::sm120);
    require(bw.arch == "sm_120" && !bw.unmeasured && bw.memory_gbytes_ps == 1792.0 && bw.peaks.fp4 == 2000.0 &&
                operand_peak_tops(a4_imma, bw.peaks) == 2000.0 &&
                operand_peak_tops(fp4_mma, bw.peaks) == 2000.0,
            "sm120 default arch profile and fp4/a4 peak mismatch");
    require(default_arch_profile(ArchMask::gfx1201).memory_gbytes_ps == 640.0 &&
                default_arch_profile(ArchMask::gfx1201).unmeasured &&
                default_arch_profile(ArchMask::sm89).memory_gbytes_ps == 1008.0 &&
                default_arch_profile(ArchMask::sm89).unmeasured &&
                default_arch_profile(ArchMask::sm121).unified &&
                default_arch_profile(ArchMask::sm121).unmeasured,
            "sibling default arch profiles mismatch");

    // 1b. CDNA3 (gfx942) vs CDNA4 (gfx950) must be separated honestly and labeled unmeasured.
    const auto cdna3 = default_arch_profile(ArchMask::gfx942);
    const auto cdna4 = default_arch_profile(ArchMask::gfx950);
    require(cdna3.arch == "gfx942" && cdna3.unmeasured && !cdna3.note.empty() && cdna3.units == 304U &&
                cdna3.memory_gbytes_ps == 5300.0 && cdna3.peaks.fp4 == 0.0 && cdna3.peaks.fp8 == 2614.0 &&
                operand_peak_tops(fp4_mma, cdna3.peaks) == 0.0,
            "gfx942 default profile must reflect unmeasured CDNA3 (304 CUs, no native FP4)");
    require(cdna4.arch == "gfx950" && cdna4.unmeasured && !cdna4.note.empty() && cdna4.units == 256U &&
                cdna4.memory_gbytes_ps == 8000.0 && cdna4.peaks.fp4 == 9228.0 && cdna4.peaks.bf16 == 2309.0 &&
                cdna4.units != cdna3.units && cdna4.memory_gbytes_ps != cdna3.memory_gbytes_ps &&
                operand_peak_tops(fp4_mma, cdna4.peaks) == 9228.0,
            "gfx950 default profile must be distinct from gfx942 (256 CUs, HBM3E, native FP4, unmeasured)");

    // 1c. Unknown, unprofiled, or ambiguous architecture masks must return a conservative
    //     unqualified fallback (zero rates, unmeasured=true), never Blackwell defaults.
    for (const auto unknown_mask : {ArchMask::none, ArchMask::sm100, ArchMask::sm103, ArchMask::sm130,
                                    static_cast<ArchMask>(1U << 30U), ArchMask::gfx942 | ArchMask::gfx950,
                                    ArchMask::gfx1151 | ArchMask::sm120}) {
        const auto unk = default_arch_profile(unknown_mask);
        require(unk.unmeasured && !unk.unified && unk.units == 0U && unk.memory_gbytes_ps == 0.0 &&
                    unk.peaks.fp32 == 0.0 && unk.peaks.fp16 == 0.0 && unk.peaks.bf16 == 0.0 &&
                    unk.peaks.fp8 == 0.0 && unk.peaks.fp4 == 0.0 && unk.peaks.int8 == 0.0 && unk.peaks.int4 == 0.0,
                "unknown/unprofiled/ambiguous arch must use conservative unqualified zero-rate fallback");
    }

    // 2. calibrated_cost prices unpriced_single_launch entries via operand roofline fallback,
    //    applies launch overhead, efficiency scaling, and bytes_written.
    const auto& cuda = Catalog::builtin(Backend::cuda);
    const KernelKey f32_group{graph::Op::linear, "r1.bf16_image.group", weight::kBf16WeightStorage, f32_fma, RowsClass::r1};
    const KernelKey mma_group{graph::Op::linear, "r1.bf16_image.group", weight::kBf16WeightStorage, bf16_mma, RowsClass::r1};
    const auto f32_found = cuda.find(f32_group, ArchMask::sm120);
    const auto mma_found = cuda.find(mma_group, ArchMask::sm120);
    require(f32_found.size() == 1 && mma_found.size() == 1, "expected both r1.bf16_image.group CUDA entries");

    LaunchSite site{};
    site.macs = 500ULL * 1000000ULL; // 1 GFLOP
    require(std::isinf(f32_found.front()->cost(site, bw).us) && std::isinf(mma_found.front()->cost(site, bw).us),
            "raw unpriced_single_launch entries stay +inf for legacy callers");
    const auto f32_cal = calibrated_cost(*f32_found.front(), site, bw);
    const auto mma_cal = calibrated_cost(*mma_found.front(), site, bw);
    require(std::abs(f32_cal.us - 8.0) < 1e-9 && std::abs(mma_cal.us - 2.0) < 1e-9,
            "calibrated_cost must price unpriced entries with matching operand peak (8us f32 vs 2us bf16)");

    CostCalibration disabled{};
    disabled.price_unpriced_fallback = false;
    require(std::isinf(calibrated_cost(*mma_found.front(), site, bw, disabled).us),
            "disabling price_unpriced_fallback must preserve +inf");

    // Launch overhead, efficiency, and bytes_written on a roofline-priced entry.
    const KernelKey rows_key{graph::Op::linear, "rows", weight::kBf16WeightStorage, f32_fma, RowsClass::r1};
    const auto rows_found = cuda.find(rows_key, ArchMask::sm120);
    require(rows_found.size() == 1, "expected CUDA dense rows entry");
    LaunchSite rw_site{};
    rw_site.weight_bytes = 500U;
    rw_site.state_bytes = 250U;
    rw_site.bytes_written = 250U; // total 1000 bytes
    rw_site.launches = 2U;
    device::Profile unit{};
    unit.memory_gbytes_ps = 1.0; // 1000 bytes / 1 GB/s = 1.0 us
    unit.peaks.fp32 = 1.0;
    CostCalibration cal{};
    cal.launch_overhead_us = 3.0;
    cal.bandwidth_efficiency = 0.5; // effective 0.5 GB/s -> 2.0 us memory + 2 * 3.0 us launch = 8.0 us
    const auto rw_cost = calibrated_cost(*rows_found.front(), rw_site, unit, cal);
    require(std::abs(rw_cost.us - 8.0) < 1e-9 && rw_cost.bytes_written == 250U && rw_cost.launches == 2U,
            "calibrated_cost must include launch_overhead_us, bandwidth_efficiency, and bytes_written");
    require(std::isinf(calibrated_cost(*rows_found.front(), rw_site, default_arch_profile(ArchMask::none)).us),
            "calibrated_cost on conservative unknown-arch profile must stay unpriced (+inf)");
}

} // namespace

int main() {
    try {
        check_entries(Backend::cuda, device::ArchMask::sm120, device::ArchMask::gfx1151, 182, 54);
        check_entries(Backend::hip, device::ArchMask::gfx1151, device::ArchMask::sm120, 136, 25);
        check_named_keys();
        check_target_images();
        const strix::ExecutionLauncher native{.key = "fixture", .implementation_identity = 1U,
            .function = [](const strix::ExecutionDispatchContext&, void*) {}};
        using strix::SerialOp;
        for (const SerialOp op : {SerialOp::token_embedding, SerialOp::position_prepare, SerialOp::hyper_expand,
                                  SerialOp::ple, SerialOp::attn_hyper_mix, SerialOp::gated_delta_net,
                                  SerialOp::indexed_attention, SerialOp::attn_inject, SerialOp::mlp_hyper_mix,
                                  SerialOp::moe_route, SerialOp::moe_experts, SerialOp::shared_expert,
                                  SerialOp::moe_combine, SerialOp::mlp_inject, SerialOp::final_hyper_mix,
                                  SerialOp::lm_head}) {
            strix::ExecutionKernelBinding binding;
            binding.op = op;
            require(bind_hip_serial_stage(binding, 1U, &native) == &native, "missing typed HIP serial stage");
            require(bind_hip_serial_stage_for_arch(binding, 1U, &native, device::ArchMask::gfx1151) == &native,
                    "explicit gfx1151 serial stage binding must match default");
            for (const std::uint32_t rows : {2U, 8U, 9U, 32U, 33U, 4096U}) {
                require(bind_hip_serial_stage(binding, rows, &native) == &native,
                        "window / prompt rows class missing a typed HIP serial stage");
                require(bind_hip_serial_stage_for_arch(binding, rows, &native, device::ArchMask::gfx1151) == &native,
                        "explicit gfx1151 window / prompt rows class missing a typed HIP serial stage");
            }
            for (const auto unsupported :
                 {device::ArchMask::none, device::ArchMask::gfx1150, device::ArchMask::gfx1200,
                  device::ArchMask::gfx1201, device::ArchMask::gfx942, device::ArchMask::gfx950,
                  device::ArchMask::sm120, device::ArchMask::gfx1151 | device::ArchMask::gfx950}) {
                require(!bind_hip_serial_stage_for_arch(binding, 1U, &native, unsupported),
                        "unsupported or mixed arch mask must refuse HIP serial stage binding");
            }
            require(!bind_hip_serial_stage(binding, 0U, &native), "empty site admitted by serial stage");
            require(!bind_hip_serial_stage(binding, 1U, nullptr), "stage admitted without a launcher");
            require(!bind_hip_serial_stage_for_arch(binding, 0U, &native, device::ArchMask::gfx1151),
                    "empty site admitted by arch-aware serial stage");
            require(!bind_hip_serial_stage_for_arch(binding, 1U, nullptr, device::ArchMask::gfx1151),
                    "null launcher admitted by arch-aware serial stage");
        }
        {
            const bool enable_catalogue = true;
            const strix::SerialLauncherBinder legacy_binder = enable_catalogue ? bind_hip_serial_stage : nullptr;
            require(legacy_binder == bind_hip_serial_stage,
                    "bind_hip_serial_stage must stay unambiguously convertible to SerialLauncherBinder");
            strix::ExecutionKernelBinding binding;
            binding.op = SerialOp::lm_head;
            device::Capabilities caps{};
            caps.hip_arch = "gfx1151:xnack-";
            caps.wave_size = 32U;
            require(bind_hip_serial_stage_for_arch(binding, 1U, &native, caps) == &native,
                    "qualified gfx1151 capabilities must bind HIP serial stage");
            caps.wave_size = 64U;
            require(!bind_hip_serial_stage_for_arch(binding, 1U, &native, caps),
                    "wrong wave size must refuse HIP serial stage");
            caps.hip_arch = "gfx950:sramecc+";
            caps.wave_size = 64U;
            require(!bind_hip_serial_stage_for_arch(binding, 1U, &native, caps),
                    "unqualified gfx950 capabilities must refuse HIP serial stage");
            caps.hip_arch = "gfx942";
            require(!bind_hip_serial_stage_for_arch(binding, 1U, &native, caps),
                    "unqualified gfx942 capabilities must refuse HIP serial stage");
            require(!bind_hip_serial_stage_for_arch(binding, 1U, &native, device::Capabilities{12, 0}),
                    "CUDA capabilities must refuse HIP serial stage");
            require(!bind_hip_serial_stage_for_arch(binding, 1U, &native, device::Capabilities{}),
                    "empty capabilities must refuse HIP serial stage");
        }
        check_launchsite_cost_scratch();
        check_calibrated_cost_and_profiles();
        check_add();
        check_operation_capabilities();
        require(Catalog::builtin(Backend::cpu).size() == 0 && Catalog::builtin(Backend::sycl).size() == 0,
                "unexpected CPU or SYCL builtin");
        std::cout << "PASS exec_catalog: 182 CUDA keys, 136 HIP keys, host bindings and cost fields\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL exec_catalog: " << error.what() << '\n';
        return 1;
    }
}
