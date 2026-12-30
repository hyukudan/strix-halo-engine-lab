// Host tests of the deepseek41 K2 routed-expert loader (ds41_k2_experts.hpp) and of the shared EXL3 reader traits it
// relies on (moe_core/exl3_lane_window.hpp): lane window words for K 1..8 against a bit-level count, the split plan of
// the single-node and two-rank forms, a synthetic K2 pack written as safetensors and read back per rank (tile bytes,
// suh / svh slices bitwise against an independent extraction), the refusals (K3 tensor, wrong codebook, missing expert),
// byte accounting and the lever row.
#include "strix/ds41_checkpoint_revision.hpp"
#include "strix/ds41_k2_experts.hpp"

#include "moe_core/exl3_lane_window.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

namespace k2 = strix::ds41::k2;
namespace lw = strix::moe_core::lane_window;

// Words a lane touches, counted bit by bit from the window start (independent of the trait's closed form).
unsigned words_by_bits(int bits, unsigned lane) {
    const unsigned start = (lane * 8U + 1U) * static_cast<unsigned>(bits) + 256U * static_cast<unsigned>(bits) - 16U;
    unsigned last = 0;
    for (unsigned j = 0; j < 8U; ++j)
        for (unsigned b = 0; b < 16U; ++b) {
            const unsigned word = (start + j * static_cast<unsigned>(bits) + b) / 32U - start / 32U;
            if (word > last) last = word;
        }
    return last + 1U;
}

void test_lane_window() {
    for (int bits = 1; bits <= 8; ++bits) {
        bool third = false;
        for (unsigned lane = 0; lane < 32U; ++lane) {
            CHECK(lw::words(bits, lane) == words_by_bits(bits, lane));
            third = third || words_by_bits(bits, lane) == 3U;
        }
        CHECK(lw::needs_third_word(bits) == third);
        CHECK(lw::needs_third_word(bits) == (bits >= 5));
    }
    // K3 shifts named in exl3_trellis.hpp LdsRingU, K2 shifts of the K2 reader.
    CHECK(lw::shift(3, 0) == 19U && lw::shift(3, 1) == 11U && lw::shift(3, 2) == 3U && lw::shift(3, 3) == 27U);
    CHECK(lw::shift(2, 0) == 18U && lw::shift(2, 1) == 2U);
    std::puts("PASS lane window: K1..K4 two words, K5..K8 three (all 32 lanes, bit count)");
}

void test_split_plan() {
    const k2::Geometry g{};  // DS41: H 5120, I 2304, 384 experts, K2
    const auto one = k2::split_plan(g, k2::rank_slice(g, 0, 1));
    CHECK(one.gate_splits == 16U && one.down_splits == 4U && one.down_first == 0U && one.down_end == 4U && one.down_k_tile0 == 0U);
    const auto r0 = k2::split_plan(g, k2::rank_slice(g, 0, 2));
    const auto r1 = k2::split_plan(g, k2::rank_slice(g, 1, 2));
    CHECK(r0.down_first == 0U && r0.down_end == 2U && r1.down_first == 2U && r1.down_end == 4U && r1.down_k_tile0 == 72U);
    CHECK(r1.gate_splits == one.gate_splits && r1.down_splits == one.down_splits);
    bool threw = false;
    try {
        (void)k2::rank_slice(g, 0, 3);  // 768 per rank: 128-aligned, but 768 is not a down split boundary
        (void)k2::split_plan(g, k2::rank_slice(g, 0, 3));
    } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    // Bytes: one layer, all experts.
    CHECK(k2::layer_bytes(g, k2::rank_slice(g, 0, 1), 384) == 3414491136ULL);
    CHECK(k2::layer_bytes(g, k2::rank_slice(g, 1, 2), 384) == 1713143808ULL);
    std::puts("PASS split plan: 16 gate / 4 down splits, rank 1 = splits [2, 4) from k tile 72; 3.414 GB/layer, 1.713 GB/layer/rank");
}

// ---- synthetic pack
struct Tensor {
    std::string name, dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> data;
};

void write_safetensors(const std::filesystem::path& file, const std::vector<Tensor>& ts) {
    std::string header = "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < ts.size(); ++i) {
        header += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < ts[i].shape.size(); ++d) header += (d ? "," : "") + std::to_string(ts[i].shape[d]);
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].data.size()) + "]}";
        off += ts[i].data.size();
    }
    header += "}";
    while (header.size() % 8U != 0U) header += ' ';
    std::ofstream f(file, std::ios::binary);
    const std::uint64_t n = header.size();
    unsigned char len[8];
    for (int b = 0; b < 8; ++b) len[b] = static_cast<unsigned char>((n >> (8 * b)) & 255U);
    f.write(reinterpret_cast<const char*>(len), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
}

std::vector<std::uint8_t> random_bytes(std::mt19937& rng, std::size_t n) {
    std::vector<std::uint8_t> v(n);
    for (auto& b : v) b = static_cast<std::uint8_t>(rng() & 255U);
    return v;
}

struct Mat {
    std::vector<std::uint8_t> trellis, suh, svh;
};

void add_linear(std::vector<Tensor>& ts, const std::string& name, std::uint32_t in, std::uint32_t out, std::uint32_t bits, const Mat& m,
                std::uint32_t marker = 0x83DCD12DU) {
    ts.push_back({name + ".trellis", "I16", {in / 16U, out / 16U, 16U * bits}, m.trellis});
    ts.push_back({name + ".suh", "F16", {in}, m.suh});
    ts.push_back({name + ".svh", "F16", {out}, m.svh});
    std::vector<std::uint8_t> mk(4);
    for (int b = 0; b < 4; ++b) mk[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>((marker >> (8 * b)) & 255U);
    ts.push_back({name + ".mul1", "I32", {}, mk});
}

// Independent extraction: tiles (k, n) of a [in/16][out/16] tile grid, k in [k0, k1), n in [n0, n1), in k-major order.
std::vector<std::uint8_t> tiles(const std::vector<std::uint8_t>& t, std::uint32_t out, std::uint32_t bits, std::uint32_t k0, std::uint32_t k1,
                                std::uint32_t n0, std::uint32_t n1) {
    const std::size_t tile = 32U * bits, per_k = out / 16U;
    std::vector<std::uint8_t> v;
    for (std::uint32_t k = k0; k < k1; ++k)
        for (std::uint32_t n = n0; n < n1; ++n) v.insert(v.end(), t.begin() + static_cast<std::ptrdiff_t>((k * per_k + n) * tile),
                                                          t.begin() + static_cast<std::ptrdiff_t>((k * per_k + n + 1) * tile));
    return v;
}

std::vector<std::uint16_t> halves(const std::vector<std::uint8_t>& b, std::uint32_t first, std::uint32_t count) {
    std::vector<std::uint16_t> v(count);
    std::memcpy(v.data(), b.data() + 2U * first, 2U * count);
    return v;
}

void test_pack() {
    const k2::Geometry g{256, 256, 3, 2};
    const auto root = std::filesystem::temp_directory_path() / ("strix-k2-pack-test-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(root / "L0");
    std::filesystem::create_directories(root / "L1");
    std::mt19937 rng(1234);
    Mat m[3][3];  // [expert][gate, up, down]
    std::vector<Tensor> ts;
    for (std::uint32_t e = 0; e < g.experts; ++e)
        for (int w = 0; w < 3; ++w) {
            const std::uint32_t in = w < 2 ? g.hidden : g.inter, out = w < 2 ? g.inter : g.hidden;
            m[e][w] = {random_bytes(rng, std::size_t{in} * out * g.bits / 8U), random_bytes(rng, 2U * in), random_bytes(rng, 2U * out)};
            add_linear(ts, k2::pack_name(0, e, static_cast<k2::Mat>(w)), in, out, g.bits, m[e][w]);
        }
    write_safetensors(root / "L0" / "x.L0.c00.safetensors", ts);
    // L1: expert 0 complete, expert 1 gate stored as K3, expert 2 up with a wrong codebook marker.
    std::vector<Tensor> bad;
    for (int w = 0; w < 3; ++w) add_linear(bad, k2::pack_name(1, 0, static_cast<k2::Mat>(w)), w < 2 ? g.hidden : g.inter, w < 2 ? g.inter : g.hidden, 2, m[0][w]);
    add_linear(bad, k2::pack_name(1, 1, k2::Mat::gate), g.hidden, g.inter, 3,
               {random_bytes(rng, std::size_t{g.hidden} * g.inter * 3U / 8U), m[1][0].suh, m[1][0].svh});
    add_linear(bad, k2::pack_name(1, 2, k2::Mat::gate), g.hidden, g.inter, 2, m[2][0]);
    add_linear(bad, k2::pack_name(1, 2, k2::Mat::up), g.hidden, g.inter, 2, m[2][1], 0x12345678U);
    add_linear(bad, k2::pack_name(1, 2, k2::Mat::down), g.inter, g.hidden, 2, m[2][2]);
    write_safetensors(root / "L1" / "x.L1.c00.safetensors", bad);
    {
        k2::Pack pack(root, g);
        for (std::uint32_t ranks : {1U, 2U})
            for (std::uint32_t rank = 0; rank < ranks; ++rank) {
                const auto s = k2::rank_slice(g, rank, ranks);
                const auto img = pack.load_layer(0, s);
                CHECK(img.expert_count == 3U && img.gate_tile_bytes == std::uint64_t{g.hidden} * s.count * g.bits / 8U);
                CHECK(img.bytes() == k2::layer_bytes(g, s, 3));
                std::vector<std::uint8_t> gate, up, down;
                std::vector<std::uint16_t> gsuh, usuh, dsuh, gsvh, usvh, dsvh;
                for (std::uint32_t e = 0; e < 3; ++e) {
                    const auto a = tiles(m[e][0].trellis, g.inter, g.bits, 0, g.hidden / 16U, s.first / 16U, (s.first + s.count) / 16U);
                    const auto b = tiles(m[e][1].trellis, g.inter, g.bits, 0, g.hidden / 16U, s.first / 16U, (s.first + s.count) / 16U);
                    const auto c = tiles(m[e][2].trellis, g.hidden, g.bits, s.first / 16U, (s.first + s.count) / 16U, 0, g.hidden / 16U);
                    gate.insert(gate.end(), a.begin(), a.end());
                    up.insert(up.end(), b.begin(), b.end());
                    down.insert(down.end(), c.begin(), c.end());
                    for (auto [dst, src, f, n] : {std::tuple{&gsuh, &m[e][0].suh, 0U, g.hidden}, std::tuple{&usuh, &m[e][1].suh, 0U, g.hidden},
                                                  std::tuple{&dsuh, &m[e][2].suh, s.first, s.count}, std::tuple{&gsvh, &m[e][0].svh, s.first, s.count},
                                                  std::tuple{&usvh, &m[e][1].svh, s.first, s.count}, std::tuple{&dsvh, &m[e][2].svh, 0U, g.hidden}}) {
                        const auto h = halves(*src, f, n);
                        dst->insert(dst->end(), h.begin(), h.end());
                    }
                }
                CHECK(img.gate == gate && img.up == up && img.down == down);
                CHECK(img.gate_suh == gsuh && img.up_suh == usuh && img.down_suh == dsuh);
                CHECK(img.gate_svh == gsvh && img.up_svh == usvh && img.down_svh == dsvh);
            }
        const auto sub = pack.load_layer(0, k2::rank_slice(g, 1, 2), 1, 1);  // one expert
        CHECK(sub.expert_first == 1U && sub.expert_count == 1U && sub.gate.size() == sub.gate_tile_bytes);
        const auto one = pack.load_layer(1, k2::rank_slice(g, 0, 2), 0, 1);  // L1 expert 0 is valid
        CHECK(one.expert_count == 1U);
        auto refused = [&](std::uint32_t layer, std::uint32_t first, const char* what) {
            try {
                (void)pack.load_layer(layer, k2::rank_slice(g, 0, 1), first, 1);
            } catch (const std::exception& ex) {
                return std::string(ex.what()).find(what) != std::string::npos;
            }
            return false;
        };
        CHECK(refused(1, 1, "K3"));       // a K3 tensor in a K2 pack
        CHECK(refused(1, 2, "mul1"));     // wrong codebook marker
        CHECK(refused(0, 3, "expert 3"));  // past the experts
        k2::Pack wide(root, k2::Geometry{256, 256, 4, 2});
        bool missing = false;
        try {
            (void)wide.load_layer(0, k2::rank_slice(g, 0, 1), 3, 1);
        } catch (const std::exception& ex) { missing = std::string(ex.what()).find("no layers.0.ffn.experts.3.w1") != std::string::npos; }
        CHECK(missing);
    }
    std::error_code ec;
    std::filesystem::remove_all(root, ec);  // the test's own temporary pack
    std::puts("PASS synthetic K2 pack: per-rank tiles / suh / svh bitwise, refusals (K3, codebook, missing, range)");
}

// K1 and per-(expert, matrix) K2+K1 packs (Geometry bits 0): headers-only layout (K, offsets, part sizes, descriptor
// words), the per-rank image bitwise against an independent extraction with each matrix's own K, uniform detection,
// byte accounting against the K mix, refusal of a K3 matrix, and the identities of the three forms.
void test_mixed_pack() {
    const k2::Geometry g{256, 256, 4, 0};
    const auto root = std::filesystem::temp_directory_path() / ("strix-k21-pack-test-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(root / "L0");
    std::filesystem::create_directories(root / "L1");
    std::filesystem::create_directories(root / "L2");
    std::mt19937 rng(4321);
    // L0: mixed (w2 K2 everywhere, gate/up K1 on odd experts); L1: all K1; L2: expert 3 down stored as K3.
    const auto mixed_bits = [](std::uint32_t e, int w) { return w == 2 || e % 2U == 0U ? 2U : 1U; };
    Mat m[4][3];
    std::vector<Tensor> l0, l1, l2;
    for (std::uint32_t e = 0; e < g.experts; ++e)
        for (int w = 0; w < 3; ++w) {
            const std::uint32_t in = w < 2 ? g.hidden : g.inter, out = w < 2 ? g.inter : g.hidden, b = mixed_bits(e, w);
            m[e][w] = {random_bytes(rng, std::size_t{in} * out * b / 8U), random_bytes(rng, 2U * in), random_bytes(rng, 2U * out)};
            add_linear(l0, k2::pack_name(0, e, static_cast<k2::Mat>(w)), in, out, b, m[e][w]);
            add_linear(l1, k2::pack_name(1, e, static_cast<k2::Mat>(w)), in, out, 1,
                       {random_bytes(rng, std::size_t{in} * out / 8U), m[e][w].suh, m[e][w].svh});
            const std::uint32_t b2 = e == 3U && w == 2 ? 3U : 2U;
            add_linear(l2, k2::pack_name(2, e, static_cast<k2::Mat>(w)), in, out, b2,
                       {random_bytes(rng, std::size_t{in} * out * b2 / 8U), m[e][w].suh, m[e][w].svh});
        }
    write_safetensors(root / "L0" / "x.L0.c00.safetensors", l0);
    write_safetensors(root / "L1" / "x.L1.c00.safetensors", l1);
    write_safetensors(root / "L2" / "x.L2.c00.safetensors", l2);
    {
        k2::Pack pack(root, g);
        for (std::uint32_t ranks : {1U, 2U})
            for (std::uint32_t rank = 0; rank < ranks; ++rank) {
                const auto s = k2::rank_slice(g, rank, ranks);
                const auto lay = pack.plan_layer(0, s);
                CHECK(lay.uniform_bits == 0U && lay.expert_count == 4U);
                std::uint64_t at[3] = {0, 0, 0}, expected_bytes = 0;
                for (std::uint32_t e = 0; e < 4; ++e) {
                    for (int w = 0; w < 3; ++w) {
                        const auto mat = static_cast<k2::Mat>(w);
                        CHECK(lay.matrix_bits(e, mat) == mixed_bits(e, w));
                        CHECK(lay.matrix_offset(e, mat) == at[w]);
                        CHECK(lay.matrix_bytes(e, mat) == std::uint64_t{g.hidden} * s.count * mixed_bits(e, w) / 8U);
                        const auto d = lay.descriptors()[std::size_t{e} * 3U + static_cast<std::size_t>(w)];
                        CHECK((d >> k2::desc_bits_shift) == mixed_bits(e, w) && (d & k2::desc_offset_mask) == at[w]);
                        at[w] += lay.matrix_bytes(e, mat);
                    }
                    expected_bytes += k2::expert_bytes(g, s, {mixed_bits(e, 0), mixed_bits(e, 1), mixed_bits(e, 2)});
                }
                CHECK(lay.part_bytes[0] == at[0] && lay.part_bytes[1] == at[1] && lay.part_bytes[2] == at[2]);
                CHECK(lay.bytes() == expected_bytes);
                CHECK(lay.part_offset(k2::Part::up) == at[0] && lay.part_offset(k2::Part::down) == at[0] + at[1]);
                const auto counts = lay.matrices_by_bits();
                CHECK(counts[1] == 4U && counts[2] == 8U);  // gate/up of experts 1 and 3
                const auto img = pack.load_layer(0, s);
                CHECK(img.gate_tile_bytes == 0U && img.bytes() == expected_bytes);
                std::vector<std::uint8_t> gate, up, down;
                std::vector<std::uint16_t> dsuh, gsvh;
                for (std::uint32_t e = 0; e < 4; ++e) {
                    const auto a = tiles(m[e][0].trellis, g.inter, mixed_bits(e, 0), 0, g.hidden / 16U, s.first / 16U, (s.first + s.count) / 16U);
                    const auto b = tiles(m[e][1].trellis, g.inter, mixed_bits(e, 1), 0, g.hidden / 16U, s.first / 16U, (s.first + s.count) / 16U);
                    const auto c = tiles(m[e][2].trellis, g.hidden, mixed_bits(e, 2), s.first / 16U, (s.first + s.count) / 16U, 0, g.hidden / 16U);
                    gate.insert(gate.end(), a.begin(), a.end());
                    up.insert(up.end(), b.begin(), b.end());
                    down.insert(down.end(), c.begin(), c.end());
                    const auto h1 = halves(m[e][2].suh, s.first, s.count), h2 = halves(m[e][0].svh, s.first, s.count);
                    dsuh.insert(dsuh.end(), h1.begin(), h1.end());
                    gsvh.insert(gsvh.end(), h2.begin(), h2.end());
                }
                CHECK(img.gate == gate && img.up == up && img.down == down);
                CHECK(img.down_suh == dsuh && img.gate_svh == gsvh);
            }
        const auto k1 = pack.plan_layer(1, k2::rank_slice(g, 0, 1));
        CHECK(k1.uniform_bits == 1U && k1.bytes() == k2::layer_bytes({256, 256, 4, 1}, k2::rank_slice(g, 0, 1), 4));
        bool refused = false;
        try {
            (void)pack.plan_layer(2, k2::rank_slice(g, 0, 1));
        } catch (const std::exception& ex) { refused = std::string(ex.what()).find("K3") != std::string::npos; }
        CHECK(refused);
        // Headers-only device bytes: the images and one descriptor word per (expert, matrix).
        CHECK(k2::planned_device_bytes(root, g, 0, 2) ==
              pack.plan_layer(0, k2::rank_slice(g, 0, 1)).bytes() + k1.bytes() + 2U * 8U * 12U);
        // A strict K2 geometry still refuses the K1 matrices of the mixed layer (the incumbent contract).
        k2::Pack strict(root, k2::Geometry{256, 256, 4, 2});
        bool k2_only = false;
        try {
            (void)strict.plan_layer(0, k2::rank_slice(g, 0, 1));
        } catch (const std::exception& ex) { k2_only = std::string(ex.what()).find("K1") != std::string::npos; }
        CHECK(k2_only);
    }
    // A slim target's routed banks: every layer [0, layers) must plan; the receipt names the K mix and the pack content.
    const auto receipt = k2::slim_banks_receipt(root, g, 2);
    CHECK(receipt == "k2:ds41-expert-k21-v1:single:" + k2::pack_fingerprint(root));
    CHECK(k2::pack_fingerprint(root).starts_with("files:"));
    bool slim_refused = false;
    try {
        (void)k2::slim_banks_receipt(root, g, 3);
    } catch (const std::exception& ex) { slim_refused = std::string(ex.what()).find("layer 2") != std::string::npos; }
    CHECK(slim_refused);
    bool no_layer = false;
    try {
        (void)k2::slim_banks_receipt(root, g, 4);  // L3 missing (L2 refused first)
    } catch (const std::exception&) { no_layer = true; }
    CHECK(no_layer);
    {  // the fingerprint follows the layer directories and prefers the <root>.sha256 manifest
        const auto before = k2::pack_fingerprint(root);
        { std::ofstream(root / "L1" / "extra.bin", std::ios::binary) << "x"; }
        CHECK(k2::pack_fingerprint(root) != before);
        std::filesystem::remove(root / "L1" / "extra.bin");
        CHECK(k2::pack_fingerprint(root) == before);
        const auto manifest = root.parent_path() / (root.filename().string() + ".sha256");
        { std::ofstream(manifest, std::ios::binary) << "00  L0/x.L0.c00.safetensors\n"; }
        CHECK(k2::pack_fingerprint(root).starts_with("sha256-manifest:"));
        std::filesystem::remove(manifest);
    }
    {  // the source revision file is required and must match the base model
        const auto ok_1214 = std::filesystem::path("DeepSeek-V4.1-Flash-1214-slim-base.gguf");
        const auto base_1017 = std::filesystem::path("DeepSeek-V4.1-Flash-1017-Q2.gguf");
        const auto refuses = [&](const std::filesystem::path& gguf, std::string_view needle) {
            try {
                k2::require_source_revision(root, gguf);
            } catch (const std::invalid_argument& ex) { return std::string(ex.what()).find(needle) != std::string::npos; }
            return false;
        };
        CHECK(refuses(ok_1214, "missing source_revision.txt") && refuses(base_1017, "missing source_revision.txt"));
        { std::ofstream(root / "source_revision.txt") << "  \r\n"; }
        CHECK(refuses(ok_1214, "empty source_revision.txt"));
        { std::ofstream(root / "source_revision.txt") << strix::deepseek41::pinned_source_revision_1214 << "\n"; }
        CHECK(!refuses(ok_1214, "revision mismatch"));
        CHECK(refuses(base_1017, "revision mismatch"));
        { std::ofstream(root / "source_revision.txt") << "0000000000000000000000000000000000000000\n"; }
        CHECK(refuses(ok_1214, "revision mismatch"));
        std::filesystem::remove(root / "source_revision.txt");
    }
    std::error_code ec;
    std::filesystem::remove_all(root, ec);  // the test's own temporary pack
    CHECK(k2::step_identity(1, 1) == "ds41-expert-k1-v1:single" && k2::step_identity(1, 0) == "ds41-expert-k21-v1:single");
    CHECK(k2::admitted_bits(1) && k2::admitted_bits(2) && !k2::admitted_bits(0) && !k2::admitted_bits(3));
    std::puts("PASS K1 / K2+K1 packs: per-matrix K, offsets and descriptors, per-rank images bitwise, uniform K1 detection, "
              "K3 refusal, planned device bytes, identities, slim receipt, fingerprint, source revision");
}

void test_lever() {
    const auto& row = k2::decode_k2_experts_lever;
    CHECK(row.name == std::string_view("decode_k2_experts") && row.exactness == strix::lever::Exactness::bit_changing && !row.default_on);
    CHECK(!strix::lever::select(row, {}, nullptr).on);
    CHECK(strix::lever::select(row, {}, nullptr).origin == strix::lever::Origin::gate_closed);
    CHECK(strix::lever::select(row, {}, "1").on);
    CHECK(!strix::lever::select(row, {}, nullptr, true).on);  // gate open: still default off until timing promotes it
    static constexpr strix::lever::Decl table[] = {k2::decode_k2_experts_lever};
    static_assert(strix::lever::valid(table));
    CHECK(k2::step_identity(2) == "ds41-expert-k2-v1:tp2" && k2::step_identity(1) == "ds41-expert-k2-v1:single");
    std::puts("PASS lever row decode_k2_experts: bit_changing, default off, explicit switch selects it");
}

}  // namespace

int main() {
    using strix::ds41::k2::smaller_pass;
    static_assert(smaller_pass(1024) == 512 && smaller_pass(512) == 256 && smaller_pass(256) == 128);
    static_assert(smaller_pass(129) == 128 && smaller_pass(128) == 64 && smaller_pass(64) == 0 && smaller_pass(7) == 0);
    test_lane_window();
    test_split_plan();
    test_pack();
    test_mixed_pack();
    test_lever();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("ds41 k2 experts tests: PASS");
    return 0;
}
