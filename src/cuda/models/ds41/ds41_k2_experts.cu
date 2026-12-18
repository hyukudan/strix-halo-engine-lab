// deepseek41 CUDA routed experts from a K2 / K1 / mixed trellis pack (strix/cuda/ds41_k2_experts.hpp).
#include "strix/cuda/ds41_k2_experts.hpp"
#include "strix/ds41_k2_slim.hpp"

#include "../../core/trellis_experts.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::ds41::cuda {
namespace {

namespace tx = ::strix::cuda::core::trellis_experts;
static_assert(k2::desc_bits_shift == tx::kDescBitsShift, "the pack's descriptor word is the shared kernels' word");

void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 k2 experts: ") + what + ": " + cudaGetErrorString(e));
}

struct DeviceMemory {
    void* p = nullptr;
    std::size_t n = 0;
    void allocate(std::size_t bytes, const char* what) {
        ok(cudaMalloc(&p, bytes), what);
        n = bytes;
    }
    ~DeviceMemory() {
        if (p) cudaFree(p);
    }
    DeviceMemory() = default;
    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;
};

// Route arrays (MoeRoutes) of `rows` rows of top_k entries in one allocation.
struct RouteArrays {
    DeviceMemory mem;
    MoeRoutes r;
    static std::size_t bytes(std::uint32_t rows, std::uint32_t top_k) {
        const std::size_t n = std::size_t{rows} * top_k;
        return 4U * (4U * n + (n + 1U) + rows + 2U);
    }
    void allocate(std::uint32_t rows, std::uint32_t top_k) {
        const std::size_t n = std::size_t{rows} * top_k;
        mem.allocate(bytes(rows, top_k), "route arrays");
        auto* p = static_cast<std::uint32_t*>(mem.p);
        r.experts = p;
        r.rows = p + n;
        r.slots = p + 2U * n;
        r.order = p + 3U * n;
        r.begins = p + 4U * n;
        r.low_counts = p + 5U * n + 1U;
        r.counts = p + 5U * n + 1U + rows;
    }
};

}  // namespace

struct K2Experts::Impl {
    Options o;
    struct Layer {
        DeviceMemory mem;
        tx::Table table;
        std::uint32_t uniform_bits = 0;
        std::array<std::uint64_t, 3> by_bits{};
    };
    std::vector<std::unique_ptr<Layer>> layers;  // [layer - first_layer]
    RouteArrays all, pass, wide;  // wide: the admitted prompt passes (admit_prompt_passes)
    DeviceMemory scratch, work, wide_work;
    std::uint32_t wide_rows = 0;  // > pass_rows once admitted
    std::size_t image_bytes = 0, work_bytes = 0;
    std::uint32_t uniform_bits = 0;  // K of every matrix of every layer, else 0
    std::array<std::uint64_t, 3> by_bits{};
};

K2Experts::K2Experts() : m_(std::make_unique<Impl>()) {}
K2Experts::~K2Experts() = default;

bool K2Experts::active() const noexcept { return !m_->layers.empty(); }

void K2Experts::load(const Options& o) {
    if (o.pack.empty()) throw std::invalid_argument("ds41 k2 experts: no pack");
    if (o.first_layer >= o.end_layer) throw std::invalid_argument("ds41 k2 experts: layer range");
    if (o.top_k == 0U || o.capacity_rows == 0U || o.pass_rows == 0U || o.pass_rows > o.capacity_rows ||
        std::size_t{o.pass_rows} * o.top_k > 4096U)
        throw std::invalid_argument("ds41 k2 experts: capacity / pass rows (pass_rows * top_k <= 4096)");
    m_ = std::make_unique<Impl>();
    auto& m = *m_;
    m.o = o;
    k2::Pack pack(o.pack, o.geometry);
    const k2::RankSlice slice = k2::rank_slice(o.geometry, 0, 1);
    const k2::SplitPlan plan = k2::split_plan(o.geometry, slice);
    bool first = true;
    for (std::uint32_t layer = o.first_layer; layer < o.end_layer; ++layer) {
        auto L = std::make_unique<Impl::Layer>();
        const k2::LayerLayout layout = pack.plan_layer(layer, slice);
        const std::uint64_t parts = layout.bytes();
        if (parts % 8U != 0U) throw std::runtime_error("ds41 k2 experts: layer image not 8-byte aligned");
        const std::vector<std::uint64_t> desc = layout.descriptors();
        L->mem.allocate(static_cast<std::size_t>(parts + 8U * desc.size()), "layer image");
        auto* base = static_cast<std::uint8_t*>(L->mem.p);
        pack.stream_layer(layout, [&](k2::Part p, std::uint64_t offset, const std::uint8_t* data, std::uint64_t bytes) {
            ok(cudaMemcpy(base + layout.part_offset(p) + offset, data, static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice), "part upload");
        });
        ok(cudaMemcpy(base + parts, desc.data(), 8U * desc.size(), cudaMemcpyHostToDevice), "descriptor upload");
        tx::Table& t = L->table;
        t.desc = reinterpret_cast<const std::uint64_t*>(base + parts);
        for (std::size_t mi = 0; mi < 3U; ++mi) {
            t.tiles[mi] = base + layout.part_offset(static_cast<k2::Part>(mi));
            t.suh[mi] = reinterpret_cast<const std::uint16_t*>(base + layout.part_offset(static_cast<k2::Part>(3U + mi)));
            t.svh[mi] = reinterpret_cast<const std::uint16_t*>(base + layout.part_offset(static_cast<k2::Part>(6U + mi)));
        }
        t.hidden = o.geometry.hidden;
        t.inter = o.geometry.inter;
        t.mma = o.mma;
        t.mma_min_rows = o.mma_min_rows;
        t.gate_splits = o.mma ? 1U : plan.gate_splits;
        t.down_splits = o.mma ? 1U : plan.down_splits;
        tx::validate(t);
        L->uniform_bits = layout.uniform_bits;
        L->by_bits = layout.matrices_by_bits();
        for (std::size_t k = 0; k < 3U; ++k) m.by_bits[k] += L->by_bits[k];
        if (first) m.uniform_bits = layout.uniform_bits;
        else if (m.uniform_bits != layout.uniform_bits) m.uniform_bits = 0;
        first = false;
        m.image_bytes += L->mem.n;
        m.layers.push_back(std::move(L));
    }
    m.all.allocate(o.capacity_rows, o.top_k);
    m.pass.allocate(o.pass_rows, o.top_k);
    m.scratch.allocate(4U * std::size_t{o.geometry.experts}, "route scratch");
    const std::uint32_t entries = o.pass_rows * o.top_k;
    m.work.allocate(tx::workspace_bytes(m.layers.front()->table, entries), "trellis workspace");
    m.work_bytes = m.all.mem.n + m.pass.mem.n + m.scratch.n + m.work.n;
    if (o.verbose) std::fprintf(stderr, "%s\n", describe().c_str());
}

void K2Experts::enqueue(const CudaMoeSite& site) const {
    const auto& m = *m_;
    const auto& o = m.o;
    if (site.layer < o.first_layer || site.layer >= o.end_layer) throw std::out_of_range("ds41 k2 experts: layer outside the pack range");
    if (site.rows == 0U) return;
    if (site.rows > o.capacity_rows) throw std::invalid_argument("ds41 k2 experts: site rows above capacity");
    if (!site.x_f32 || !site.raw || !site.y || !site.shared) throw std::invalid_argument("ds41 k2 experts: site needs x_f32, raw, shared and y");
    const auto& L = *m.layers[site.layer - o.first_layer];
    const cudaStream_t st = site.stream;
    const std::uint32_t R = site.rows, K = o.top_k, H = o.geometry.hidden, E = o.geometry.experts;
    // a site wider than the load-time pass uses the admitted prompt passes when there are any
    const bool wide = m.wide_rows > o.pass_rows && R > o.pass_rows;
    const std::uint32_t pass_rows = wide ? m.wide_rows : o.pass_rows;
    const RouteArrays& pass = wide ? m.wide : m.pass;
    void* const work = wide ? m.wide_work.p : m.work.p;
    MoeRoutesView rv;
    rv.ids = site.ids;
    rv.rows = R;
    rv.top_k = K;
    rv.experts = E;
    rv.split = E / 2U;
    rv.scratch = static_cast<std::uint32_t*>(m.scratch.p);
    rv.out = m.all.r;
    const auto join_shared = [&] {
        if (site.shared_expert) site.shared_expert(st);
        else if (site.shared_join) ok(cudaStreamWaitEvent(st, site.shared_join, 0), "shared join");
    };
    enqueue_moe_routes(rv, st);
    for (std::uint32_t p0 = 0; p0 < R; p0 += pass_rows) {
        const std::uint32_t n = std::min(pass_rows, R - p0);
        MoeRoutes use = m.all.r;
        if (n != R) {
            MoeRoutesView pv = rv;
            pv.ids = site.ids + std::size_t{p0} * K;
            pv.rows = n;
            pv.out = pass.r;
            enqueue_moe_routes(pv, st);
            use = pass.r;
        }
        tx::View v;
        v.table = L.table;
        if (n <= o.window_rows) v.table.mma_min_rows = 0U;  // windows: the exact kernels (per-group dispatch is for prompts)
        v.groups.experts = use.experts;
        v.groups.begins = use.begins;
        v.groups.rows = use.rows;
        v.groups.slots = use.slots;
        v.groups.counts = use.counts;
        v.groups.max_union = std::min(n * K, E);
        v.x = site.x_f32 + std::size_t{p0} * H;
        v.ids = site.ids + std::size_t{p0} * K;
        v.entries = n * K;
        v.limit = o.limit;
        v.raw = site.raw + std::size_t{p0} * K * H;
        v.workspace = work;
        if (n == R) {
            tx::enqueue_partials(v, st);
            join_shared();
            tx::enqueue_combine(v, {site.shared, site.weights, use.order, use.low_counts, K, site.y,
                                    site.hc_residual, site.hc_mixes, site.hc_out, site.hc_pre_carry}, st);
            return;
        }
        tx::enqueue(v, st);
    }
    join_shared();
    MoeCombineView c;
    c.raw = site.raw;
    c.shared = site.shared;
    c.weights = site.weights;
    c.order = m.all.r.order;
    c.low_counts = m.all.r.low_counts;
    c.rows = R;
    c.top_k = K;
    c.hidden = H;
    c.out = site.y;
    c.hc_residual = site.hc_residual;
    c.hc_mixes = site.hc_mixes;
    c.hc_out = site.hc_out;
    c.hc_pre_carry = site.hc_pre_carry;
    enqueue_moe_combine(c, st);
}

void K2Experts::bind(CudaPrefillOptions& o) const {
    const auto& k = m_->o;
    if (!active()) throw std::logic_error("ds41 k2 experts: bind before load");
    if (o.expert_tp || o.routed_overlay || (o.prompt_rows && !o.decode_only))
        throw std::invalid_argument("ds41 k2 experts: not with expert_tp, a routed overlay or a prompt sweep (prompt tiles: decode-only routed prompts)");
    if (o.first_layer < k.first_layer || o.end_layer > k.end_layer) throw std::invalid_argument("ds41 k2 experts: the pack does not cover the object's layers");
    if (std::max(o.moe_chunk_rows, o.step_capacity()) > k.capacity_rows)
        throw std::invalid_argument("ds41 k2 experts: capacity below the object's MoE chunk / step rows");
    o.routed_site = [this](const CudaMoeSite& s) { enqueue(s); };
    o.routed_slim_banks = k2::slim_binder(k.pack);
    o.routed_site_owns_workspace = true;
    o.routed_site_graphs = true;  // fixed buffers per layer: every launch stays valid across replays
    o.routed_site_epoch = 0x4b32U;
    o.tiers.assign(o.end_layer, ExpertTier::file);
    o.slots = 0;
    o.expert_residency = false;
    o.xfer_group_experts = 0;
    o.xfer_piece_mib = 0;
    o.host_promote = false;
    o.host_expert_gib = 0.0;
    o.host_tier_implicit = false;
    o.auto_budget = false;
    o.device_expert_gib = 0.0;
    o.fast_moe = false;
}

std::uint32_t K2Experts::admit_prompt_passes(std::uint32_t rows, std::size_t reserve_bytes, std::size_t cap_bytes) {
    auto& m = *m_;
    if (!active()) throw std::logic_error("ds41 k2 experts: admission before load");
    if (m.wide_rows) throw std::logic_error("ds41 k2 experts: prompt passes already admitted");
    const auto& o = m.o;
    rows = std::min(rows, o.capacity_rows);
    if (rows <= o.pass_rows) return o.pass_rows;
    const auto need = [&](std::uint32_t r) {
        return RouteArrays::bytes(r, o.top_k) + 1024U + tx::workspace_bytes(m.layers.front()->table, r * o.top_k);
    };
    ok(cudaDeviceSynchronize(), "admission sync");
    std::size_t free_b = 0, total_b = 0;
    ok(cudaMemGetInfo(&free_b, &total_b), "admission free memory");
    std::size_t room = free_b > reserve_bytes ? free_b - reserve_bytes : 0U;
    if (cap_bytes) room = std::min(room, cap_bytes);
    // the widest pass that fits, in steps of 8 rows (need() grows with the rows)
    std::uint32_t admitted = rows;
    while (admitted > o.pass_rows && need(admitted) > room) admitted = admitted > o.pass_rows + 8U ? (admitted - 1U) / 8U * 8U : o.pass_rows;
    if (o.verbose)
        std::fprintf(stderr, "{\"event\":\"k2_prompt_passes\",\"requested_rows\":%u,\"admitted_rows\":%u,\"bytes\":%zu,\"free_bytes\":%zu,"
                             "\"reserve_bytes\":%zu,\"cap_bytes\":%zu}\n",
                     rows, admitted, admitted > o.pass_rows ? need(admitted) : std::size_t{0}, free_b, reserve_bytes, cap_bytes);
    if (admitted <= o.pass_rows) return o.pass_rows;
    m.wide.allocate(admitted, o.top_k);
    m.wide_work.allocate(tx::workspace_bytes(m.layers.front()->table, admitted * o.top_k), "wide trellis workspace");
    m.wide_rows = admitted;
    m.work_bytes += m.wide.mem.n + m.wide_work.n;
    return admitted;
}

std::uint32_t K2Experts::prompt_pass_rows() const noexcept { return m_->wide_rows ? m_->wide_rows : m_->o.pass_rows; }

std::size_t K2Experts::device_bytes() const noexcept { return m_->image_bytes; }
std::size_t K2Experts::workspace_bytes() const noexcept { return m_->work_bytes; }

std::string K2Experts::identity() const {
    const auto& o = m_->o;
    const std::string core = o.mma ? tx::kMmaIdentity : o.mma_min_rows ? std::string(tx::kMixedIdentity) + ":" + std::to_string(o.mma_min_rows) : tx::kIdentity;
    return k2::step_identity(1, m_->uniform_bits) + ";" + core;
}

std::string K2Experts::describe() const {
    const auto& m = *m_;
    std::ostringstream s;
    s << "{\"event\":\"k2_experts\",\"layers\":[" << m.o.first_layer << "," << m.o.end_layer << "],\"matrices_k1\":" << m.by_bits[1]
      << ",\"matrices_k2\":" << m.by_bits[2] << ",\"device_gib\":" << double(m.image_bytes) / double(1ULL << 30)
      << ",\"workspace_gib\":" << double(m.work_bytes) / double(1ULL << 30) << ",\"pass_rows\":" << m.o.pass_rows
      << ",\"capacity_rows\":" << m.o.capacity_rows << ",\"prompt_pass_rows\":" << prompt_pass_rows()
      << ",\"mma_min_rows\":" << m.o.mma_min_rows << ",\"identity\":\"" << identity() << "\"}";
    return s.str();
}

std::filesystem::path k2_pack_from(const std::string& cli, const std::filesystem::path& gguf) {
    std::filesystem::path pack = cli.empty() ? k2::pack_from_env() : std::filesystem::path(cli);
    if (!pack.empty()) k2::require_source_revision(pack, gguf);
    return pack;
}

}  // namespace strix::ds41::cuda
