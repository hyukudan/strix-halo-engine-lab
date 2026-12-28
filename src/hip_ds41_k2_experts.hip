// deepseek41 trellis routed experts on the shared trellis MoE family (see hip_ds41_k2_experts.hpp). Compile with
// -ffp-contract=off (engine flags): the finishes keep the library's operation order.
#include "strix/hip_ds41_k2_experts.hpp"

#include "strix/env_flags.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/split_trellis_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::ds41::k2 {
namespace {

namespace kernels = strix::moe_core::split_trellis;

constexpr int kWaves = 4;   // waves per gate/up and down CTA (one 16-column tile column each)
constexpr int kDepth = 8;   // k tiles in flight per wave (R1 single depth of the strix-trellis S4 configuration)
constexpr unsigned kStageHalves = 1024;  // LDS halves per CTA: >= the 128-blocks covering a gate split, >= a down split
constexpr unsigned kRowHalves = 576;     // LDS halves per row of the routed form: >= a gate split and a down split
constexpr unsigned kRouteExperts = 1024;  // LDS route table of build_route_chunks_kernel (DS41: 384 experts, 192 at EP2)
constexpr unsigned kRouteThreads = 256;
constexpr unsigned kGateGroupSplitHalves = 320;  // LDS halves per gate split a grouped CTA admits (DS41: H 5120 / 16 splits)

// Opt-in launch geometry of the decode / verify chunk kernels (Chunk 8), read once per process. Both keep every bit:
//   STRIX_DS41_K2_GATE_GROUP = 2 | 4   one gate/up wave streams that many consecutive gate splits (gate_splits / G CTAs
//                                       along y) and stores each split's partial on its own (default 1: one split per CTA)
//   STRIX_DS41_K2_TIGHT_CHUNKS = 1     launch min(entries, chunk bound) chunk slots: a chunk holds at least one entry, so
//                                       the slots past the entries are the ones that return on the chunk count
struct ChunkGeometry {
    unsigned gate_group = 1;
    bool tight = false;
};
const ChunkGeometry& chunk_geometry() {
    static const ChunkGeometry geometry = [] {
        ChunkGeometry g;
        const int group = envcfg::integer("STRIX_DS41_K2_GATE_GROUP", 1);
        g.gate_group = group == 2 || group == 4 ? static_cast<unsigned>(group) : 1U;
        g.tight = envcfg::flag("STRIX_DS41_K2_TIGHT_CHUNKS", false);
        return g;
    }();
    return geometry;
}
// The admitted gate group of a layer: the requested one when it divides the gate splits and its rows fit the LDS stage.
unsigned gate_group(const DeviceLayer& L, unsigned requested) {
    const unsigned gate_ch = L.hidden / L.plan.gate_splits;
    return L.plan.gate_splits % requested == 0U && gate_ch <= kGateGroupSplitHalves ? requested : 1U;
}

// The routing view of an expert-parallel rank's layer (moe_core::split_trellis::route_shard_v): the same image, read
// from global ids.
struct ShardLayer : DeviceLayer {
    static constexpr bool route_shard = true;
};
static_assert(kernels::route_shard_v<ShardLayer> && !kernels::route_shard_v<DeviceLayer>);

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("ds41 k2 experts: ") + what + ": " + hipGetErrorString(e));
}

// Geometry checks and the pointers of a layer whose device image starts at `memory` (LayerLayout part order + desc).
DeviceLayer place(const LayerLayout& layout, void* memory) {
    DeviceLayer L;
    L.layer = layout.layer;
    L.expert_first = layout.expert_first;
    L.expert_count = layout.expert_count;
    L.hidden = layout.geometry.hidden;
    L.inter = layout.geometry.inter;
    L.local = layout.slice.count;
    L.bits = layout.uniform_bits;
    L.plan = split_plan(layout.geometry, layout.slice);
    L.tile_bytes = L.bits != 0U ? std::uint64_t{L.hidden} * L.local * L.bits / 8U : 0U;
    if (L.bits != 0U && !admitted_bits(L.bits)) throw std::runtime_error("ds41 k2 experts: the device form is K1 / K2 only");
    for (const auto b : layout.bits)
        if (!admitted_bits(b)) throw std::runtime_error("ds41 k2 experts: a matrix of K" + std::to_string(b) + " (K1 / K2 only)");
    if (L.hidden % (16U * kWaves) != 0U || L.local % (16U * kWaves) != 0U || L.local % 128U != 0U)
        throw std::runtime_error("ds41 k2 experts: H / I range not a multiple of the CTA tile columns");
    const unsigned gate_ch = L.hidden / L.plan.gate_splits;
    const unsigned down_ch = L.inter / L.plan.down_splits;
    if ((gate_ch + 254U) / 128U * 128U > kStageHalves || down_ch > kStageHalves || gate_ch > kRowHalves || down_ch > kRowHalves ||
        gate_ch % 16U != 0U || down_ch % 16U != 0U)
        throw std::runtime_error("ds41 k2 experts: split widths do not fit the LDS stage");
    L.memory = memory;
    L.bytes = layout.bytes() + 8U * layout.bits.size();
    auto* base = static_cast<std::uint8_t*>(memory);
    auto at = [&](Part p) { return base + layout.part_offset(p); };
    L.gate = reinterpret_cast<const std::uint32_t*>(at(Part::gate));
    L.up = reinterpret_cast<const std::uint32_t*>(at(Part::up));
    L.down = reinterpret_cast<const std::uint32_t*>(at(Part::down));
    L.gate_suh = reinterpret_cast<const std::uint16_t*>(at(Part::gate_suh));
    L.up_suh = reinterpret_cast<const std::uint16_t*>(at(Part::up_suh));
    L.down_suh = reinterpret_cast<const std::uint16_t*>(at(Part::down_suh));
    L.gate_svh = reinterpret_cast<const std::uint16_t*>(at(Part::gate_svh));
    L.up_svh = reinterpret_cast<const std::uint16_t*>(at(Part::up_svh));
    L.down_svh = reinterpret_cast<const std::uint16_t*>(at(Part::down_svh));
    L.desc = reinterpret_cast<const std::uint64_t*>(base + layout.bytes());
    return L;
}

// Every part size is a multiple of 8 bytes for the DS41 geometry (tiles: 32 K bytes per tile, vectors: 2 x 128-aligned
// lengths), so the descriptor table after the parts is 8-byte aligned; checked.
void* allocate(const LayerLayout& layout) {
    if (layout.bytes() % 8U != 0U) throw std::runtime_error("ds41 k2 experts: layer image not 8-byte aligned");
    void* memory = nullptr;
    check(hipMalloc(&memory, layout.bytes() + 8U * layout.bits.size()), "hipMalloc");
    const auto desc = layout.descriptors();
    check(hipMemcpy(static_cast<std::uint8_t*>(memory) + layout.bytes(), desc.data(), 8U * desc.size(), hipMemcpyHostToDevice),
          "descriptor upload");
    return memory;
}

template <int Bits> void launch_entries(const DecodeView& v, hipStream_t s) {
    const DeviceLayer& L = *v.layer;
    const unsigned entries = v.rows * v.top_k;
    const dim3 gate_grid(L.local / 16U / kWaves, L.plan.gate_splits, entries * 2U);
    kernels::gate_up_kernel<DeviceLayer, Bits, kWaves, kDepth, kStageHalves>
        <<<gate_grid, 32 * kWaves, 0, s>>>(L, v.x, v.ids, v.top_k, v.gu_part);
    check(hipGetLastError(), "gate/up launch");
    kernels::finish_gate_up_kernel<DeviceLayer><<<dim3(L.local / 128U, entries), 32, 0, s>>>(
        L, v.ids, v.swiglu_limit, v.gu_part, v.h);
    check(hipGetLastError(), "finish launch");
    const dim3 down_grid(L.hidden / 16U / kWaves, L.plan.down_end - L.plan.down_first, entries);
    kernels::down_kernel<DeviceLayer, Bits, kWaves, kDepth, kStageHalves>
        <<<down_grid, 32 * kWaves, 0, s>>>(L, v.ids, v.h, v.down_part,
            moe_core::decode_wide_down_stage(v.rows));
    check(hipGetLastError(), "down launch");
}

// Workspace carving (256-byte aligned parts from `base`; null base: sizes only).
struct Carver {
    void* base;
    std::size_t at = 0;
    template <class T> T* take(std::size_t bytes) {
        const std::size_t off = at;
        at += (bytes + 255U) / 256U * 256U;
        return base != nullptr ? reinterpret_cast<T*>(static_cast<std::uint8_t*>(base) + off) : nullptr;
    }
};
// Route chunk tables of `entries` routes in chunks of up to max_r rows. A shard (expert-parallel rank: global ids of every
// rank's experts) also holds the routed entry count at counts[expert_count + 1] (build_route_chunks_kernel on ShardLayer).
kernels::RouteChunks route_parts(Carver& w, const DeviceLayer& L, std::uint32_t entries, unsigned max_r, bool shard) {
    kernels::RouteChunks rc;
    const unsigned chunks = kernels::max_route_chunks(entries, L.expert_count, max_r);
    rc.counts = w.take<std::uint32_t>(4U * (std::size_t{L.expert_count} + (shard ? 2U : 1U)));
    rc.offsets = w.take<std::uint32_t>(4U * std::size_t{L.expert_count});
    rc.cursor = w.take<std::uint32_t>(4U * std::size_t{L.expert_count});
    rc.order = w.take<std::uint32_t>(4U * std::size_t{entries});
    rc.chunk_expert = w.take<std::uint32_t>(4U * std::size_t{chunks});
    rc.chunk_first = w.take<std::uint32_t>(4U * std::size_t{chunks});
    rc.chunk_n = w.take<std::uint32_t>(4U * std::size_t{chunks});
    return rc;
}

// Routed workspace parts (256-byte aligned): route chunks, gu_part, h, down_part.
struct RoutedParts {
    kernels::RouteChunks rc;
    float* gu_part = nullptr;
    _Float16* h = nullptr;
    float* down_part = nullptr;
    std::size_t bytes = 0;
};
RoutedParts routed_parts(const DeviceLayer& L, std::uint32_t entries, void* base, bool shard = false) {
    RoutedParts p;
    Carver w{base};
    p.rc = route_parts(w, L, entries, kRowChunk, shard);
    p.gu_part = w.take<float>(4U * gu_part_floats(L, entries));
    p.h = w.take<_Float16>(2U * std::size_t{entries} * L.local);
    p.down_part = w.take<float>(4U * down_part_floats(L, entries));
    p.bytes = w.at;
    return p;
}

// FP16 WMMA prompt workspace (256-byte aligned): route chunks of up to wmma_prefill::kRows rows, the transformed inputs
// xt [entries][2][H] F16 and h [entries][local] F16; no split partials.
struct WmmaParts {
    kernels::RouteChunks rc;
    _Float16* xt = nullptr;
    _Float16* h = nullptr;
    std::size_t bytes = 0;
};
// Cache across workspace sizing and launch. Restart to change the experiment.
bool fold_xt() {
    static const bool enabled = envcfg::flag("STRIX_DS41_K2_WMMA_FOLD_XT", false);
    return enabled;
}

WmmaParts wmma_parts(const DeviceLayer& L, std::uint32_t entries, void* base, bool shard) {
    WmmaParts p;
    Carver w{base};
    p.rc = route_parts(w, L, entries, kernels::wmma_prefill::kRows, shard);
    if (!fold_xt()) p.xt = w.take<_Float16>(2U * 2U * std::size_t{entries} * L.hidden);
    p.h = w.take<_Float16>(2U * std::size_t{entries} * L.local);
    p.bytes = w.at;
    return p;
}

// Chunk list of the routes (route_parts) on the stream. A shard lists only its own experts' entries (one launch).
template <int Chunk> void launch_route_chunks(const DeviceLayer& L, const std::uint32_t* ids, unsigned entries, const kernels::RouteChunks& rc,
                                              hipStream_t s, bool shard) {
    if (shard) {
        if (L.expert_count > kRouteExperts) throw std::runtime_error("ds41 k2 experts: an expert shard above the LDS route table");
        kernels::build_route_chunks_kernel<ShardLayer, Chunk, kRouteExperts, kRouteThreads><<<1, kRouteThreads, 0, s>>>(
            ShardLayer{L}, ids, entries, rc);
    } else if (L.expert_count <= kRouteExperts) {  // one launch: LDS counts, parallel prefix, scatter (same chunk list)
        kernels::build_route_chunks_kernel<DeviceLayer, Chunk, kRouteExperts, kRouteThreads><<<1, kRouteThreads, 0, s>>>(L, ids, entries, rc);
    } else {
        check(hipMemsetAsync(rc.counts, 0, 4U * (std::size_t{L.expert_count} + 1U), s), "route counts clear");
        kernels::count_routes_kernel<DeviceLayer><<<(entries + 255U) / 256U, 256, 0, s>>>(L, ids, entries, rc);
        kernels::plan_chunks_kernel<DeviceLayer, Chunk><<<1, 32, 0, s>>>(L, rc);
        kernels::scatter_routes_kernel<DeviceLayer><<<(entries + 255U) / 256U, 256, 0, s>>>(L, ids, entries, rc);
    }
    check(hipGetLastError(), "route launches");
}

template <int Bits> void launch_routed(const RoutedView& v, const RoutedParts& p, hipStream_t s) {
    constexpr int kChunk = static_cast<int>(kRowChunk);
    const DeviceLayer& L = *v.layer;
    const unsigned entries = v.rows * v.top_k;
    const unsigned chunks = kernels::max_route_chunks(entries, L.expert_count, kRowChunk);
    launch_route_chunks<kChunk>(L, v.ids, entries, p.rc, s, v.shard);
    const ChunkGeometry& geometry = chunk_geometry();
    const unsigned launch = geometry.tight ? std::min(chunks, entries) : chunks;
    const unsigned group = gate_group(L, geometry.gate_group);
    const auto gate_up = [&](auto g) {
        constexpr unsigned G = decltype(g)::value;
        constexpr unsigned Halves = kernels::gate_group_row_halves(G, kRowHalves, kGateGroupSplitHalves);
        kernels::gate_up_rows_kernel<DeviceLayer, Bits, kChunk, kWaves, kDepth, Halves, G>
            <<<dim3(L.local / 16U / kWaves, L.plan.gate_splits / G, launch * 2U), 32 * kWaves, 0, s>>>(L, v.x, v.top_k, p.rc, p.gu_part);
    };
    if (group == 4U) gate_up(std::integral_constant<unsigned, 4>{});
    else if (group == 2U) gate_up(std::integral_constant<unsigned, 2>{});
    else gate_up(std::integral_constant<unsigned, 1>{});
    check(hipGetLastError(), "routed gate/up launch");
    kernels::finish_gate_up_rows_kernel<DeviceLayer, kChunk><<<dim3(L.local / 128U, launch * kRowChunk), 32, 0, s>>>(
        L, p.rc, v.swiglu_limit, p.gu_part, p.h);
    check(hipGetLastError(), "routed finish launch");
    kernels::down_rows_kernel<DeviceLayer, Bits, kChunk, kWaves, kDepth, kRowHalves>
        <<<dim3(L.hidden / 16U / kWaves, L.plan.down_end - L.plan.down_first, launch), 32 * kWaves, 0, s>>>(L, p.rc, p.h, p.down_part);
    check(hipGetLastError(), "routed down launch");
    kernels::finish_down_rows_raw_kernel<DeviceLayer, kChunk><<<dim3(L.hidden / 128U, launch * kRowChunk), 32, 0, s>>>(
        L, p.rc, p.down_part, v.raw);
    check(hipGetLastError(), "routed down finish launch");
}

// The WMMA prompt form streams every k tile of each matrix: a layer holding the whole I range of its experts (one node,
// or an expert-parallel rank: expert_first only offsets the expert index) whose sizes are whole 128-blocks.
bool wmma_admitted(const DeviceLayer& L) noexcept {
    return L.local == L.inter && L.plan.down_k_tile0 == 0U && L.hidden % 128U == 0U && L.local % 128U == 0U &&
           (L.hidden / 16U) % 4U == 0U && (L.inter / 16U) % 4U == 0U;
}

template <int Bits> void launch_wmma(const RoutedView& v, const WmmaParts& p, hipStream_t s) {
    namespace wp = kernels::wmma_prefill;
    const DeviceLayer& L = *v.layer;
    const unsigned entries = v.rows * v.top_k;
    const unsigned chunks = kernels::max_route_chunks(entries, L.expert_count, wp::kRows);
    launch_route_chunks<static_cast<int>(wp::kRows)>(L, v.ids, entries, p.rc, s, v.shard);
    if (fold_xt()) {
        kernels::wmma_gate_up_kernel<DeviceLayer, Bits><<<dim3(L.local / 128U, chunks), wp::kThreads, 0, s>>>(
            L, p.rc, v.swiglu_limit, wp::RoutedInput{v.x, v.top_k}, p.h);
    } else {
        const dim3 transform_grid((L.hidden / 128U + wp::kWaves - 1U) / wp::kWaves, entries);
        if (v.shard)
            kernels::wmma_transform_kernel<ShardLayer><<<transform_grid, wp::kThreads, 0, s>>>(ShardLayer{L}, v.x, v.ids, v.top_k, p.rc, p.xt);
        else
            kernels::wmma_transform_kernel<DeviceLayer><<<transform_grid, wp::kThreads, 0, s>>>(L, v.x, v.ids, v.top_k, p.rc, p.xt);
        check(hipGetLastError(), "wmma transform launch");
        kernels::wmma_gate_up_kernel<DeviceLayer, Bits><<<dim3(L.local / 128U, chunks), wp::kThreads, 0, s>>>(L, p.rc, v.swiglu_limit, p.xt, p.h);
    }
    check(hipGetLastError(), "wmma gate/up launch");
    kernels::wmma_down_kernel<DeviceLayer, Bits><<<dim3(L.hidden / 128U, chunks), wp::kThreads, 0, s>>>(L, p.rc, p.h, v.raw);
    check(hipGetLastError(), "wmma down launch");
}

}  // namespace

DeviceLayer upload_layer(const LayerImage& image) {
    const LayerLayout& layout = image.layout;
    void* memory = allocate(layout);
    DeviceLayer L;
    try {
        L = place(layout, memory);
        // One copy per part, straight from the image's vectors (no staging copy of the layer).
        const void* src[part_count] = {image.gate.data(), image.up.data(), image.down.data(), image.gate_suh.data(), image.up_suh.data(),
                                       image.down_suh.data(), image.gate_svh.data(), image.up_svh.data(), image.down_svh.data()};
        for (std::size_t i = 0; i < part_count; ++i) {
            const std::uint64_t n = layout.part_bytes[i];
            if (n != 0U)
                check(hipMemcpy(static_cast<std::uint8_t*>(memory) + layout.part_offset(static_cast<Part>(i)), src[i], n, hipMemcpyHostToDevice),
                      "upload");
        }
    } catch (...) {
        (void)hipFree(memory);
        throw;
    }
    return L;
}

DeviceLayer upload_layer(Pack& pack, std::uint32_t layer, const RankSlice& s, std::uint32_t first, std::uint32_t count) {
    const LayerLayout layout = pack.plan_layer(layer, s, first, count);
    void* memory = allocate(layout);
    DeviceLayer L;
    try {
        L = place(layout, memory);
        auto* base = static_cast<std::uint8_t*>(memory);
        pack.stream_layer(layout, [&](Part p, std::uint64_t offset, const std::uint8_t* data, std::uint64_t bytes) {
            // One tensor's bytes (<= 2.9 MB at DS41 K2) per copy: pageable source, synchronous, the host blob is reused next.
            check(hipMemcpy(base + layout.part_offset(p) + offset, data, bytes, hipMemcpyHostToDevice), "streamed upload");
        });
    } catch (...) {
        (void)hipFree(memory);
        throw;
    }
    return L;
}

void free_layer(DeviceLayer& layer) noexcept {
    if (layer.memory != nullptr) (void)hipFree(layer.memory);
    layer = DeviceLayer{};
}

std::size_t gu_part_floats(const DeviceLayer& layer, std::uint32_t entries) noexcept {
    return std::size_t{entries} * 2U * layer.plan.gate_splits * layer.local;
}
std::size_t down_part_floats(const DeviceLayer& layer, std::uint32_t entries) noexcept {
    return std::size_t{entries} * layer.plan.down_splits * layer.hidden;
}

void enqueue_k2_experts(const DecodeView& v, void* stream) {
    hip::arch::require_current_device(hip::arch::LaunchRequirement::Rdna3Layout);
    const auto s = static_cast<hipStream_t>(stream);
    if (v.rows * v.top_k == 0U) return;
    switch (v.layer->bits) {
    case 1: launch_entries<1>(v, s); break;
    case 2: launch_entries<2>(v, s); break;
    default: launch_entries<kernels::kMixedBits>(v, s); break;
    }
}

void enqueue_k2_down_finish(const DecodeView& v, void* stream) {
    hip::arch::require_current_device(hip::arch::LaunchRequirement::Rdna3Layout);
    const DeviceLayer& L = *v.layer;
    if (v.rows == 0U) return;
    const auto s = static_cast<hipStream_t>(stream);
    kernels::finish_down_kernel<DeviceLayer><<<dim3(L.hidden / 128U, v.rows), 32, 0, s>>>(
        L, v.ids, v.weights, v.top_k, v.down_part, v.y);
    check(hipGetLastError(), "down finish launch");
}

std::size_t routed_workspace_bytes(const DeviceLayer& layer, std::uint32_t entries, bool shard) noexcept {
    return routed_parts(layer, entries, nullptr, shard).bytes;
}

void enqueue_routed(const RoutedView& v, void* stream) {
    hip::arch::require_current_device(hip::arch::LaunchRequirement::Rdna3Layout);
    const auto s = static_cast<hipStream_t>(stream);
    const unsigned entries = v.rows * v.top_k;
    if (entries == 0U) return;
    const RoutedParts p = routed_parts(*v.layer, entries, v.workspace, v.shard);
    if (p.bytes > v.workspace_bytes) throw std::runtime_error("ds41 k2 experts: routed workspace too small");
    switch (v.layer->bits) {
    case 1: launch_routed<1>(v, p, s); break;
    case 2: launch_routed<2>(v, p, s); break;
    default: launch_routed<kernels::kMixedBits>(v, p, s); break;
    }
}

// The FP16 WMMA prompt form (k21-wmma-f16-v2) of one pass: the raw slots of enqueue_routed with full-K WMMA sums.
static void enqueue_wmma(const RoutedView& v, void* stream) {
    hip::arch::require_current_device(hip::arch::LaunchRequirement::Rdna3Layout);
    const auto s = static_cast<hipStream_t>(stream);
    const unsigned entries = v.rows * v.top_k;
    if (entries == 0U) return;
    if (!wmma_admitted(*v.layer)) throw std::runtime_error("ds41 k2 experts: the WMMA prompt form needs a full-I layer");
    const WmmaParts p = wmma_parts(*v.layer, entries, v.workspace, v.shard);
    if (p.bytes > v.workspace_bytes) throw std::runtime_error("ds41 k2 experts: WMMA workspace too small");
    switch (v.layer->bits) {
    case 1: launch_wmma<1>(v, p, s); break;
    case 2: launch_wmma<2>(v, p, s); break;
    default: launch_wmma<kernels::kMixedBits>(v, p, s); break;
    }
}

// Passes of at least this many rows run the WMMA form of a WMMA share; shorter ones the scalar routed form.
constexpr std::uint32_t kWmmaMinRows = 16;

// Workspace of a prefill share of `rows` rows per pass: a WMMA share also holds the scalar form of a short last pass.
static std::size_t prefill_workspace_bytes(const DeviceLayer& layer, std::uint32_t rows, std::uint32_t top_k, bool wmma, bool shard) {
    if (!wmma) return routed_workspace_bytes(layer, rows * top_k, shard);
    return std::max(wmma_parts(layer, rows * top_k, nullptr, shard).bytes,
                    routed_workspace_bytes(layer, std::min(rows, kWmmaMinRows - 1U) * top_k, shard));
}

// ---------------------------------------------------------------- Experts (engine bank)

std::pair<std::uint32_t, std::uint32_t> expert_range(const Experts::Options& o) {
    if (o.ranks == 0U || o.ranks > 2U) throw std::invalid_argument("ds41 k2 experts: one node or two expert-parallel ranks");
    const std::uint32_t end = o.expert_end == 0U ? o.geometry.experts : o.expert_end;
    if (o.expert_first >= end || end > o.geometry.experts)
        throw std::invalid_argument("ds41 k2 experts: expert range outside the pack's experts");
    if ((o.ranks == 1U) != (o.expert_first == 0U && end == o.geometry.experts))
        throw std::invalid_argument("ds41 k2 experts: one node binds every expert, an expert-parallel rank a proper range");
    return {o.expert_first, end};
}

struct Experts::Banks {
    std::uint32_t first_layer = 0;
    std::uint32_t ranks = 1;  // Options::ranks; 2: this rank's expert shard, routed from global ids (RoutedView::shard)
    std::vector<DeviceLayer> layers;  // [layer - first_layer]; memory null = not bound
    std::uint64_t bytes = 0;
    ~Banks() {
        for (auto& L : layers) free_layer(L);
    }
};

Experts::~Experts() { release(); }
Experts::Experts(Experts&& o) noexcept { *this = std::move(o); }
Experts& Experts::operator=(Experts&& o) noexcept {
    if (this != &o) {
        release();
        wmma_ = std::exchange(o.wmma_, false);
        banks_ = std::move(o.banks_);
        workspace_ = std::exchange(o.workspace_, nullptr);
        workspace_bytes_ = std::exchange(o.workspace_bytes_, 0U);
        max_rows_ = std::exchange(o.max_rows_, 0U);
        top_k_ = std::exchange(o.top_k_, 0U);
    }
    return *this;
}

void Experts::release() noexcept {
    wmma_ = false;
    if (workspace_ != nullptr) (void)hipFree(workspace_);
    workspace_ = nullptr;
    workspace_bytes_ = 0;
    banks_.reset();
}

void Experts::load(const Options& o) {
    release();
    if (o.layers <= o.first_layer) throw std::invalid_argument("ds41 k2 experts: empty layer range");
    if (o.max_rows == 0U || o.top_k == 0U) throw std::invalid_argument("ds41 k2 experts: max_rows and top_k must be positive");
    auto banks = std::make_shared<Banks>();
    banks->first_layer = o.first_layer;
    banks->layers.resize(o.layers - o.first_layer);
    const auto range = expert_range(o);
    const std::uint32_t expert_count = range.second - range.first;
    banks->ranks = o.ranks;
    Pack pack(o.pack, o.geometry);
    const RankSlice slice = rank_slice(o.geometry, 0, 1);  // expert parallel: every rank holds whole experts
    std::array<std::uint64_t, 3> by_bits{};
    for (std::uint32_t l = o.first_layer; l < o.layers; ++l) {
        auto& L = banks->layers[l - o.first_layer];
        L = upload_layer(pack, l, slice, range.first, expert_count);
        banks->bytes += L.bytes;
        const auto lay = pack.plan_layer(l, slice, range.first, expert_count);
        const auto n = lay.matrices_by_bits();
        for (std::size_t b = 0; b < 3; ++b) by_bits[b] += n[b];
    }
    banks_ = std::move(banks);
    max_rows_ = o.max_rows;
    top_k_ = o.top_k;
    workspace_bytes_ = routed_workspace_bytes(banks_->layers.front(), max_rows_ * top_k_, shard());
    check(hipMalloc(&workspace_, workspace_bytes_), "routed workspace");
    if (o.verbose)
        std::fprintf(stderr, "ds41 k2 experts: %s layers [%u, %u) experts [%u, %u) from %s: %.2f GiB (K2 %llu, K1 %llu matrices), "
                     "workspace %.1f MiB (%u rows / pass), base routed tensors not loaded\n",
                     identity().c_str(), o.first_layer, o.layers, range.first, range.second, o.pack.string().c_str(),
                     static_cast<double>(banks_->bytes) / 1073741824.0, static_cast<unsigned long long>(by_bits[2]),
                     static_cast<unsigned long long>(by_bits[1]), static_cast<double>(workspace_bytes_) / 1048576.0, max_rows_);
}

Experts Experts::share(std::uint32_t max_rows) const {
    if (!active()) throw std::logic_error("ds41 k2 experts: share of an inactive bank");
    Experts out;
    out.banks_ = banks_;
    out.max_rows_ = std::max(1U, max_rows);
    out.top_k_ = top_k_;
    out.workspace_bytes_ = routed_workspace_bytes(banks_->layers.front(), out.max_rows_ * top_k_, shard());
    check(hipMalloc(&out.workspace_, out.workspace_bytes_), "routed workspace");
    return out;
}

Experts Experts::share_prefill(std::uint32_t rows, std::uint64_t budget, std::uint64_t slot_bytes_per_row, bool wmma) const {
    if (!active() || !rows || rows > 2048U) throw std::invalid_argument("ds41 k2 experts: invalid prefill share");
    if (wmma && !wmma_admitted(banks_->layers.front())) throw std::invalid_argument("ds41 k2 experts: WMMA prefill needs a full-I bank");
    for (;; rows = smaller_pass(rows)) {
        const auto bytes = prefill_workspace_bytes(banks_->layers.front(), rows, top_k_, wmma, shard());
        if (rows <= 64U || bytes > budget || slot_bytes_per_row > (budget - bytes) / rows) {
            if (rows > 64U) continue;
            if (const auto need = bytes + std::uint64_t{rows} * slot_bytes_per_row; need > budget)
                std::fprintf(stderr, "ds41 k2 prefill: warning: %u rows per pass need %llu bytes over a budget of %llu (no smaller "
                             "width; allocated unchecked)\n", rows, static_cast<unsigned long long>(need),
                             static_cast<unsigned long long>(budget));
        }
        Experts out;
        out.banks_ = banks_;
        out.top_k_ = top_k_;
        out.wmma_ = wmma;
        out.max_rows_ = rows;
        out.workspace_bytes_ = bytes;
        const auto status = hipMalloc(&out.workspace_, bytes);
        if (status == hipSuccess) return out;
        if (rows <= 64U || status != hipErrorOutOfMemory) check(status, "prefill routed workspace");
        if (const auto last = hipGetLastError(); last != status) check(last, "prefill routed workspace retry");
    }
}

std::uint64_t Experts::prefill_share_bytes(std::uint32_t rows, std::uint64_t slot_bytes_per_row, bool wmma) const {
    if (!active()) return 0U;
    return prefill_workspace_bytes(banks_->layers.front(), rows, top_k_, wmma, shard()) + std::uint64_t{rows} * slot_bytes_per_row;
}

bool Experts::replaces(std::uint32_t layer) const noexcept {
    return banks_ != nullptr && layer >= banks_->first_layer && layer - banks_->first_layer < banks_->layers.size() &&
           banks_->layers[layer - banks_->first_layer].memory != nullptr;
}

bool Experts::covers_layers(std::uint32_t first, std::uint32_t end) const noexcept {
    for (std::uint32_t l = first; l < end; ++l)
        if (!replaces(l)) return false;
    return first < end;
}

std::uint64_t Experts::device_bytes() const noexcept { return banks_ != nullptr ? banks_->bytes : 0U; }

bool Experts::shard() const noexcept { return banks_ != nullptr && banks_->ranks > 1U; }

std::uint32_t Experts::layer_bits(std::uint32_t layer) const noexcept {
    return replaces(layer) ? banks_->layers[layer - banks_->first_layer].bits : 0U;
}

std::string Experts::identity_suffix() const {
    if (!active()) return {};
    bool k1 = false, k2 = false, mixed = false;
    for (const auto& L : banks_->layers) {
        if (L.memory == nullptr) continue;
        k1 = k1 || L.bits == 1U;
        k2 = k2 || L.bits == 2U;
        mixed = mixed || L.bits == 0U;
    }
    return mixed || (k1 && k2) ? ":k21" : k1 ? ":k1" : ":k2";
}

std::string Experts::identity() const {
    const auto suffix = identity_suffix();
    const std::uint32_t bits = suffix == ":k2" ? 2U : suffix == ":k1" ? 1U : 0U;
    return shard() ? ep_step_identity(banks_->ranks, bits) : step_identity(1, bits);
}

void Experts::enqueue(std::uint32_t layer, const float* x, const std::uint32_t* ids, float* raw, std::uint32_t rows, float swiglu_limit,
                      void* stream) const {
    hip::arch::require_current_device(hip::arch::LaunchRequirement::Rdna3Layout);
    if (!replaces(layer)) throw std::invalid_argument("ds41 k2 experts: layer " + std::to_string(layer) + " is not bound");
    const DeviceLayer& L = banks_->layers[layer - banks_->first_layer];
    static const bool direct_r1 = envcfg::flag("STRIX_DS41_K2_DIRECT_R1", false);
    if (rows == 1U && direct_r1 && !shard()) {  // the direct decode view reads every entry: one node only
        const auto p = routed_parts(L, top_k_, workspace_);
        // The decode view reads the same in-range global IDs through their signed counterpart.
        const DecodeView v{&L, rows, top_k_, swiglu_limit, x, reinterpret_cast<const std::int32_t*>(ids),
                           nullptr, p.gu_part, p.h, p.down_part, nullptr};
        enqueue_k2_experts(v, stream);
        kernels::finish_down_rows_raw_kernel<DeviceLayer, 1>
            <<<dim3(L.hidden / 128U, top_k_), 32, 0, static_cast<hipStream_t>(stream)>>>(L, ids, p.down_part, raw);
        check(hipGetLastError(), "direct raw finish launch");
        return;
    }
    for (std::uint32_t r0 = 0; r0 < rows; r0 += max_rows_) {
        const std::uint32_t n = std::min(max_rows_, rows - r0);
        RoutedView v;
        v.layer = &L;
        v.rows = n;
        v.top_k = top_k_;
        v.swiglu_limit = swiglu_limit;
        v.x = x + std::size_t{r0} * L.hidden;
        v.ids = ids + std::size_t{r0} * top_k_;
        v.raw = raw + std::size_t{r0} * top_k_ * L.hidden;
        v.workspace = workspace_;
        v.workspace_bytes = workspace_bytes_;
        v.shard = shard();
        if (wmma_ && n >= kWmmaMinRows) enqueue_wmma(v, stream);
        else enqueue_routed(v, stream);
    }
}

}  // namespace strix::ds41::k2
