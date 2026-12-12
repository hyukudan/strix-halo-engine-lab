#include "strix/lowprec/capability.hpp"

#include "strix/exec/catalog.hpp"
#include "strix/lowprec/trellis_identity.hpp"
#include "strix/weight/decoder.hpp"

namespace strix::lowprec {
namespace {

struct TrellisCapability {
    graph::Op operation;
    weight::DecoderFormat format;
    exec::OperandClass activation;
    Tier minimum_tier;
    Device device;
    OperationCapability binding;
};

// These native forms are reached through their existing launchers. The
// transformed transport and the sidecar ring are distinct storage layouts.
constexpr TrellisCapability trellis_capabilities[] = {
    {graph::Op::linear, weight::DecoderFormat::exl3_transport, exec::OperandClass::f32_fma,
     Tier::exact, Device::gfx1151, {exec::Backend::hip, "trellis.linear", exec::RowsClass::r1,
                                  trellis::transport_v1, false}},
    {graph::Op::linear, weight::DecoderFormat::exl3_transport, exec::OperandClass::f32_fma,
     Tier::fast, Device::gfx1151, {exec::Backend::hip, "trellis.linear", exec::RowsClass::r2_8,
                                 trellis::transport_v2, true}},
    {graph::Op::linear, weight::DecoderFormat::exl3_transport, exec::OperandClass::f32_fma,
     Tier::fast, Device::gfx1151, {exec::Backend::hip, "trellis.linear", exec::RowsClass::r2_8,
                                 trellis::transport_v3, true}},
    {graph::Op::linear, weight::DecoderFormat::exl3_transport, exec::OperandClass::f16_mma,
     Tier::fast, Device::gfx1151, {exec::Backend::hip, "trellis.prefill", exec::RowsClass::tall,
                                 trellis::transport_wmma_v1, true}},
    {graph::Op::elementwise, weight::DecoderFormat::exl3, exec::OperandClass::f32_fma,
     Tier::exact, Device::sm_120, {exec::Backend::cuda, "trellis.decode", exec::RowsClass::r1,
                                 "cuda-exl3-mul1-decode-v1", false}},
};

} // namespace

std::vector<OperationCapability> operation_capabilities(OperationKey key) {
    using device::ArchMask;
    using exec::Backend;
    using weight::DecoderFormat;

    if (key.tier != Tier::exact && key.tier != Tier::fast && key.tier != Tier::turbo) return {};
    const bool tiled_nvfp4 = key.format == DecoderFormat::nvfp4_tile;
    const auto storage = tiled_nvfp4 ? weight::FormatId{"gguf.nvfp4_tile.strix", 1} : weight::decoder_format(key.format).id;
    if (key.format != DecoderFormat::none && storage.name.empty()) return {};

    Backend backend;
    ArchMask arch;
    switch (key.device) {
        case Device::gfx1151: backend = Backend::hip; arch = ArchMask::gfx1151; break;
        case Device::sm_89: backend = Backend::cuda; arch = ArchMask::sm89; break;
        case Device::sm_120: backend = Backend::cuda; arch = ArchMask::sm120; break;
        case Device::sm_121: backend = Backend::cuda; arch = ArchMask::sm121; break;
        default: return {};
    }

    std::vector<OperationCapability> result;
    const auto& catalog = exec::Catalog::builtin(backend);
    for (const auto& row : exec::Catalog::builtin_entries(backend)) {
        const auto& candidate = row.key;
        if (candidate.op != key.operation ||
            candidate.act != key.activation || candidate.weight.name != storage.name ||
            candidate.weight.revision != storage.revision) continue;

        const auto variants = catalog.find(candidate, arch);
        if (variants.empty()) continue;
        const auto& entry = *variants.front();
        const bool gated = tiled_nvfp4 || entry.exact == lever::Exactness::bit_changing;
        if (gated && key.tier == Tier::exact) continue;
        if (tiled_nvfp4 && key.tier != Tier::turbo) continue;
        result.push_back({backend, candidate.form, candidate.rows, entry.identity, gated});
    }
    for (const auto& entry : trellis_capabilities) {
        if (entry.operation == key.operation && entry.format == key.format && entry.activation == key.activation &&
            entry.device == key.device && entry.minimum_tier <= key.tier) result.push_back(entry.binding);
    }
    return result;
}

} // namespace strix::lowprec
