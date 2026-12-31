#include "strix/ds41_k2_experts.hpp"

#include "strix/ds41_checkpoint_revision.hpp"
#include "strix/ds41_trellis.hpp"

#include "moe_core/exl3_lane_window.hpp"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace strix::ds41::k2 {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("ds41 k2 experts: " + what); }

constexpr Part suh_part(Mat m) noexcept { return static_cast<Part>(3U + static_cast<unsigned>(m)); }
constexpr Part svh_part(Mat m) noexcept { return static_cast<Part>(6U + static_cast<unsigned>(m)); }

// suh / svh lengths per expert of a matrix (the rank's slice on the intermediate side).
std::uint64_t suh_length(const Geometry& g, const RankSlice& s, Mat m) noexcept { return m == Mat::down ? s.count : g.hidden; }
std::uint64_t svh_length(const Geometry& g, const RankSlice& s, Mat m) noexcept { return m == Mat::down ? g.hidden : s.count; }

}  // namespace

const char* mat_suffix(Mat m) noexcept {
    switch (m) {
    case Mat::gate: return "w1";
    case Mat::up: return "w3";
    case Mat::down: return "w2";
    }
    return "w1";
}

std::string pack_name(std::uint32_t layer, std::uint32_t expert, Mat m) {
    return "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + mat_suffix(m);
}

RankSlice rank_slice(const Geometry& g, std::uint32_t rank, std::uint32_t ranks) {
    if (ranks == 0U || rank >= ranks) fail("rank " + std::to_string(rank) + " of " + std::to_string(ranks));
    if (g.inter % ranks != 0U || (g.inter / ranks) % 128U != 0U || g.hidden % 128U != 0U)
        fail("I = " + std::to_string(g.inter) + " over " + std::to_string(ranks) + " ranks is not 128-aligned");
    RankSlice s;
    s.rank = rank;
    s.ranks = ranks;
    s.count = g.inter / ranks;
    s.first = rank * s.count;
    return s;
}

SplitPlan split_plan(const Geometry& g, const RankSlice& s) {
    SplitPlan p;
    p.gate_splits = moe_core::split_policy::vector_splits(g.hidden, g.inter);
    p.down_splits = moe_core::split_policy::vector_splits(g.inter, g.hidden);
    const std::uint32_t kt = g.inter / 16U;
    // The split boundaries are kt * j / splits (stream_column_lds_u); the rank's range must be a union of whole splits.
    // With more splits than k tiles several j share a boundary (empty splits): both ends take the first j, so the
    // empty splits at a rank boundary belong to the next rank and no split is run by two ranks.
    bool first_found = false, end_found = false;
    for (std::uint32_t j = 0; j <= p.down_splits; ++j) {
        const std::uint32_t at = kt * j / p.down_splits * 16U;
        if (at == s.first && !first_found) { p.down_first = j; first_found = true; }
        if (at == s.first + s.count && !end_found) { p.down_end = j; end_found = true; }
    }
    if (!first_found || !end_found || p.down_first >= p.down_end)
        fail("rank range [" + std::to_string(s.first) + ", " + std::to_string(s.first + s.count) + ") is not a union of the " +
             std::to_string(p.down_splits) + " down splits of I = " + std::to_string(g.inter));
    // Gate/up: the rank's output columns must be whole 16-column tiles; its 16 splits over H are the single-node ones.
    if (s.first % 16U != 0U || s.count % 16U != 0U) fail("rank range not tile-aligned");
    p.down_k_tile0 = s.first / 16U;
    return p;
}

std::uint64_t expert_bytes(const Geometry& g, const RankSlice& s, const std::array<std::uint32_t, 3>& bits) {
    const std::uint64_t h = g.hidden, n = s.count;
    return h * n * (std::uint64_t{bits[0]} + bits[1] + bits[2]) / 8U + 2U * (2U * (h + n) + (n + h));
}

std::uint64_t layer_bytes(const Geometry& g, const RankSlice& s, std::uint32_t experts) {
    return expert_bytes(g, s, {g.bits, g.bits, g.bits}) * experts;
}

std::uint64_t LayerLayout::matrix_bytes(std::uint32_t local_expert, Mat m) const noexcept {
    return std::uint64_t{geometry.hidden} * slice.count * matrix_bits(local_expert, m) / 8U;
}

std::uint64_t LayerLayout::part_offset(Part p) const noexcept {
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(p); ++i) at += part_bytes[i];
    return at;
}

std::uint64_t LayerLayout::bytes() const noexcept { return part_offset(Part::down_svh) + part_bytes[part_count - 1U]; }

std::vector<std::uint64_t> LayerLayout::descriptors() const {
    std::vector<std::uint64_t> d(bits.size());
    for (std::size_t i = 0; i < d.size(); ++i) d[i] = make_desc(offsets[i], bits[i]);
    return d;
}

std::array<std::uint64_t, 3> LayerLayout::matrices_by_bits() const noexcept {
    std::array<std::uint64_t, 3> n{};
    for (const auto b : bits)
        if (b < 3U) ++n[b];
    return n;
}

std::uint64_t LayerImage::bytes() const noexcept {
    return gate.size() + up.size() + down.size() +
           2U * (gate_suh.size() + up_suh.size() + down_suh.size() + gate_svh.size() + up_svh.size() + down_svh.size());
}

Pack::Pack(std::filesystem::path root, Geometry g) : root_(std::move(root)), geometry_(g) {
    if (!std::filesystem::is_directory(root_)) fail("pack directory " + root_.string() + " not found");
    if (g.bits > 8U) fail("K " + std::to_string(g.bits));
}

Pack::~Pack() = default;

TrellisPack& Pack::layer_pack(std::uint32_t layer) {
    auto dir = root_ / ("L" + std::to_string(layer));
    if (!std::filesystem::is_directory(dir)) dir = root_;
    auto& p = packs_[dir];
    if (!p) p = std::make_unique<TrellisPack>(dir);
    return *p;
}

LayerLayout Pack::plan_layer(std::uint32_t layer, const RankSlice& s, std::uint32_t first, std::uint32_t count) {
    const Geometry& g = geometry_;
    if (first >= g.experts) fail("expert " + std::to_string(first) + " of " + std::to_string(g.experts));
    if (count == 0U) count = g.experts - first;
    if (count > g.experts - first) fail("experts past " + std::to_string(g.experts));
    (void)split_plan(g, s);  // the rank range must keep the single-node split chains
    auto& pack = layer_pack(layer);
    LayerLayout out;
    out.layer = layer;
    out.expert_first = first;
    out.expert_count = count;
    out.geometry = g;
    out.slice = s;
    out.bits.resize(std::size_t{count} * 3U);
    out.offsets.resize(std::size_t{count} * 3U);
    std::array<std::uint64_t, 3> region{};
    bool uniform = true;
    for (std::uint32_t e = 0; e < count; ++e)
        for (const Mat m : {Mat::gate, Mat::up, Mat::down}) {
            const std::string name = pack_name(layer, first + e, m);
            const auto info = pack.info(name);
            if (!info) fail("no " + name + " in " + pack.dir().string());
            const bool gu = m != Mat::down;
            const std::uint32_t rows = gu ? g.inter : g.hidden, columns = gu ? g.hidden : g.inter;
            const bool k_ok = g.bits != 0U ? info->bits == g.bits : admitted_bits(info->bits);
            if (!k_ok || info->rows != rows || info->columns != columns)
                fail(name + ": K" + std::to_string(info->bits) + " " + std::to_string(info->rows) + " x " + std::to_string(info->columns) +
                     ", expected " + (g.bits != 0U ? "K" + std::to_string(g.bits) : std::string("K1 or K2")) + " " + std::to_string(rows) +
                     " x " + std::to_string(columns));
            const std::size_t i = std::size_t{e} * 3U + static_cast<std::size_t>(m);
            out.bits[i] = static_cast<std::uint8_t>(info->bits);
            if (out.bits[i] != out.bits[0]) uniform = false;
            const auto mi = static_cast<std::size_t>(m);
            out.offsets[i] = region[mi];
            region[mi] += std::uint64_t{g.hidden} * s.count * info->bits / 8U;
        }
    out.uniform_bits = uniform ? out.bits[0] : 0U;
    for (const Mat m : {Mat::gate, Mat::up, Mat::down}) {
        out.part_bytes[static_cast<std::size_t>(m)] = region[static_cast<std::size_t>(m)];
        out.part_bytes[static_cast<std::size_t>(suh_part(m))] = 2U * suh_length(g, s, m) * count;
        out.part_bytes[static_cast<std::size_t>(svh_part(m))] = 2U * svh_length(g, s, m) * count;
    }
    return out;
}

void Pack::stream_layer(const LayerLayout& L, const PartSink& sink) {
    const Geometry& g = L.geometry;
    const RankSlice& s = L.slice;
    auto& pack = layer_pack(L.layer);
    for (std::uint32_t e = 0; e < L.expert_count; ++e)
        for (const Mat m : {Mat::gate, Mat::up, Mat::down}) {
            const std::string name = pack_name(L.layer, L.expert_first + e, m);
            const bool gu = m != Mat::down;
            TrellisSlice slice;
            if (s.ranks > 1U) {
                slice.kind = gu ? TrellisSlice::Kind::rows : TrellisSlice::Kind::columns;
                slice.first = s.first;
                slice.count = s.count;
            }
            const TrellisHostBlob b = pack.load(name, slice);  // checks the mul1 marker, suh / svh types and sizes
            if (b.bits != L.matrix_bits(e, m) || b.trellis_bytes != L.matrix_bytes(e, m))
                fail(name + ": K" + std::to_string(b.bits) + " / " + std::to_string(b.trellis_bytes) + " bytes changed since the layout was planned");
            const std::uint64_t su = 2U * suh_length(g, s, m), sv = 2U * svh_length(g, s, m);
            if (b.suh_bytes != su || b.svh_bytes != sv) fail(name + ": suh / svh slice bytes");
            sink(static_cast<Part>(m), L.matrix_offset(e, m), b.blob.data() + b.trellis_offset, b.trellis_bytes);
            sink(suh_part(m), su * e, b.blob.data() + b.suh_offset, su);
            sink(svh_part(m), sv * e, b.blob.data() + b.svh_offset, sv);
        }
}

LayerImage Pack::load_layer(std::uint32_t layer, const RankSlice& s, std::uint32_t first, std::uint32_t count) {
    LayerImage out;
    out.layout = plan_layer(layer, s, first, count);
    const LayerLayout& L = out.layout;
    out.layer = L.layer;
    out.expert_first = L.expert_first;
    out.expert_count = L.expert_count;
    out.geometry = L.geometry;
    out.slice = s;
    if (L.uniform_bits != 0U) {
        out.gate_tile_bytes = std::uint64_t{L.geometry.hidden} * s.count * L.uniform_bits / 8U;
        out.down_tile_bytes = out.gate_tile_bytes;
    }
    std::vector<std::uint8_t>* tiles[3] = {&out.gate, &out.up, &out.down};
    std::vector<std::uint16_t>* vecs[6] = {&out.gate_suh, &out.up_suh, &out.down_suh, &out.gate_svh, &out.up_svh, &out.down_svh};
    for (std::size_t i = 0; i < 3; ++i) tiles[i]->resize(static_cast<std::size_t>(L.part_bytes[i]));
    for (std::size_t i = 0; i < 6; ++i) vecs[i]->resize(static_cast<std::size_t>(L.part_bytes[3U + i] / 2U));
    stream_layer(L, [&](Part p, std::uint64_t offset, const std::uint8_t* data, std::uint64_t bytes) {
        const auto pi = static_cast<std::size_t>(p);
        auto* dst = pi < 3U ? tiles[pi]->data() : reinterpret_cast<std::uint8_t*>(vecs[pi - 3U]->data());
        std::memcpy(dst + offset, data, static_cast<std::size_t>(bytes));
    });
    return out;
}

std::string step_identity(std::uint32_t ranks, std::uint32_t uniform_bits) {
    const char* id = uniform_bits == 2U ? identity : uniform_bits == 1U ? identity_k1 : identity_mixed;
    return std::string(id) + (ranks > 1U ? ":tp" + std::to_string(ranks) : ":single");
}

std::string ep_step_identity(std::uint32_t ranks, std::uint32_t uniform_bits) {
    const char* id = uniform_bits == 2U ? identity : uniform_bits == 1U ? identity_k1 : identity_mixed;
    return std::string(id) + ":ep" + std::to_string(ranks);
}

std::uint64_t planned_device_bytes(const std::filesystem::path& root, const Geometry& g, std::uint32_t first_layer,
                                   std::uint32_t end_layer, std::uint32_t expert_first, std::uint32_t expert_count) {
    Pack pack(root, g);
    const RankSlice s = rank_slice(g, 0, 1);
    std::uint64_t total = 0;
    for (std::uint32_t l = first_layer; l < end_layer; ++l) {
        const auto layout = pack.plan_layer(l, s, expert_first, expert_count);
        total += layout.bytes() + 8U * layout.bits.size();
    }
    return total;
}

std::string pack_fingerprint(const std::filesystem::path& root) { return trellis_dir_fingerprint(root, true); }

void require_source_revision(const std::filesystem::path& root, const std::filesystem::path& gguf) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(root / "source_revision.txt", ec) && !std::filesystem::is_regular_file(root / "SOURCE_REVISION", ec))
        throw std::invalid_argument("ds41 k2 experts: pack '" + root.string() +
                                    "' is missing source_revision.txt / SOURCE_REVISION (cannot verify compatibility with base file " +
                                    gguf.filename().string() + ")");
    const std::string pack_rev = deepseek41::read_trellis_dir_source_revision(root);
    if (pack_rev.find_first_not_of(" \t\r\n") == std::string::npos)
        throw std::invalid_argument("ds41 k2 experts: pack '" + root.string() +
                                    "' has an empty source_revision.txt / SOURCE_REVISION (cannot verify compatibility with base file " +
                                    gguf.filename().string() + ")");
    const std::string base_rev = deepseek41::read_gguf_source_revision(gguf);
    auto name = root;
    if (!name.has_filename()) name = name.parent_path();  // "dir/" -> "dir"
    if (!deepseek41::pack_matches_base_revision(base_rev, gguf.string(), pack_rev, name.filename().string()))
        throw std::invalid_argument("ds41 k2 experts: pack '" + root.string() + "' checkpoint source revision mismatch (pack='" +
                                    (pack_rev.empty() ? std::string("<empty>") : pack_rev) + "', base='" +
                                    (base_rev.empty() ? deepseek41::infer_source_revision_from_filename(gguf.string()) : base_rev) +
                                    "', base file " + gguf.filename().string() + ")");
}

std::string slim_banks_receipt(const std::filesystem::path& root, const Geometry& g, std::uint32_t layers) {
    if (layers == 0U) fail("a slim target binds no layer");
    Pack pack(root, g);
    const RankSlice s = rank_slice(g, 0, 1);
    std::uint32_t bits = 0;
    for (std::uint32_t l = 0; l < layers; ++l) {
        LayerLayout layout;
        try {
            layout = pack.plan_layer(l, s);
        } catch (const std::exception& e) {
            fail("the pack " + root.string() + " does not bind layer " + std::to_string(l) + " of the slim target: " + e.what());
        }
        bits = l == 0U ? layout.uniform_bits : bits == layout.uniform_bits ? bits : 0U;
    }
    return "k2:" + step_identity(1, bits) + ":" + pack_fingerprint(root);
}

std::filesystem::path pack_from_env() {
    if (!lever::select(decode_k2_experts_lever, {}).on) return {};
    const char* root = envcfg::text(pack_env);
    if (root == nullptr || *root == '\0') fail(std::string(decode_k2_experts_lever.env) + "=1 needs " + pack_env + "=<pack directory>");
    std::filesystem::path p(root);
    if (!std::filesystem::is_directory(p)) fail(std::string(pack_env) + "=" + p.string() + ": not a directory");
    return p;
}

}  // namespace strix::ds41::k2
