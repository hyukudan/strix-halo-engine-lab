// Hy4-flash / Hy4.1-flash DFly2 naming map (include/strix/weight/hy4_dfly_map.hpp) on the shared tensor_map checker,
// through the shared safetensors index: synthetic shards for v4.0 (87 tensors) and v4.1 (91 tensors) are each claimed once
// with no error; wrong shapes, missing tensors, incoherent confidence widths, and foreign tensors are reported. With a path
// argument, the real official shard header (v4.0 or v4.1) is auto-detected and checked.
#include "strix/weight/hy4_dfly_map.hpp"
#include "strix/weight/source.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace tmap = strix::weight::tensor_map;
namespace w = strix::weight;

namespace {
#define DM_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

struct Named { std::string name; std::vector<std::uint64_t> shape; };  // stored order (outer axis first)

std::vector<Named> expand_table(std::span<const tmap::Entry> table, const tmap::Model& m) {
    std::vector<Named> out;
    for (const auto& e : table) {
        const bool layered = e.layers != tmap::Layers::global;
        for (std::uint32_t l = 0; l < (layered ? m.blocks : 1U); ++l) {
            Named n{tmap::expand(e.name, layered ? std::int64_t(l) : -1), {}};
            for (const auto& x : e.dims) {
                if (x.a == tmap::Sym::none) break;
                n.shape.insert(n.shape.begin(), m.resolve(x.a, l) * m.resolve(x.b, l));  // GGUF order -> stored order
            }
            out.push_back(std::move(n));
        }
    }
    return out;
}

std::vector<w::Byte> write_shard(const std::vector<Named>& ts) {
    std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::uint64_t off = 0;
    for (const auto& t : ts) {
        std::uint64_t n = 2;
        std::string shape;
        for (const auto d : t.shape) { n *= d; shape += (shape.empty() ? "" : ",") + std::to_string(d); }
        h += ",\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(off) + "," +
             std::to_string(off + n) + "]}";
        off += n;
    }
    h += "}";
    std::vector<w::Byte> file(8 + h.size() + off, w::Byte{0});
    std::uint64_t len = h.size();
    for (int i = 0; i < 8; ++i) file[std::size_t(i)] = w::Byte(std::uint8_t(len >> (8 * i)));
    std::memcpy(file.data() + 8, h.data(), h.size());
    return file;
}

tmap::Result check_bytes(const std::vector<w::Byte>& file, std::span<const tmap::Entry> table, const tmap::Model& m,
                         std::size_t* count = nullptr, tmap::Hy4DflyInspection* inspected = nullptr) {
    w::TensorIndex index;
    const auto st = w::index_safetensors(w::memory_source(file), index);
    DM_CHECK(bool(st), "index_safetensors: %s", st.detail.c_str());
    std::string error;
    if (inspected) DM_CHECK(tmap::inspect_hy4_dfly2(index, *inspected, error), "inspect: %s", error.c_str());
    std::vector<strix::gguf::TensorInfo> infos;
    DM_CHECK(tmap::safetensors_infos(index, infos, error), "%s", error.c_str());
    if (count) *count = infos.size();
    return tmap::check(infos, table, m);
}

tmap::Model small_model() {
    tmap::Model m = tmap::hy4_dfly2_model();
    const auto set = [&m](tmap::Sym s, std::uint64_t v) { m.value[static_cast<std::size_t>(s)] = v; };
    set(tmap::Sym::hidden, 8); set(tmap::Sym::heads, 2); set(tmap::Sym::q_lora, 4); set(tmap::Sym::kv_lora, 4);
    set(tmap::Sym::kv_a, 6); set(tmap::Sym::qk_nope, 3); set(tmap::Sym::qk_head, 5); set(tmap::Sym::v_head, 4);
    set(tmap::Sym::kv_b_head, 7); set(tmap::Sym::dense_ff, 12);
    return m;
}

tmap::Model small_v41_model() {
    tmap::Model m = small_model();
    const auto set = [&m](tmap::Sym s, std::uint64_t v) { m.value[static_cast<std::size_t>(s)] = v; };
    set(tmap::Sym::vocab, 32);
    set(tmap::Sym::lc_ff, 8);
    set(tmap::Sym::lc_rank, 4);
    set(tmap::Sym::lc_slots, 7);
    set(tmap::Sym::confidence_in, 12);  // hidden (8) + lc_rank (4)
    return m;
}
}  // namespace

int main(int argc, char** argv) {
    // 1. Hy4-flash DFly2 v4.0 (87 tensors, slot0, hidden_correction)
    {
        const auto m = small_model();
        auto ts = expand_table(tmap::hy4_dfly2_table(), m);
        DM_CHECK(ts.size() == 87, "v4.0 table expands to %zu tensors (expected 87)", ts.size());
        std::size_t n = 0;
        tmap::Hy4DflyInspection info;
        auto r = check_bytes(write_shard(ts), tmap::hy4_dfly2_table(), m, &n, &info);
        DM_CHECK(r.ok() && r.claims.size() == 87 && n == 87, "clean v4.0 shard: %s", r.ok() ? "claims" : r.errors[0].c_str());
        DM_CHECK(info.version == tmap::Hy4DflyVersion::v4_0 && !info.fuse012 && info.has_hidden_correction &&
                 !info.has_logit_correction && !info.confidence_with_lc && info.block_size == 6,
                 "v4.0 inspection flags");

        auto bad = ts;
        for (auto& t : bad)
            if (t.name == "model.dfly_layers.3.self_attn.kv_b_proj.weight") t.shape[0] += 1;
        DM_CHECK(!check_bytes(write_shard(bad), tmap::hy4_dfly2_table(), m).ok(), "a wrong kv_b shape must be reported");
        bad = ts;
        bad.pop_back();
        DM_CHECK(!check_bytes(write_shard(bad), tmap::hy4_dfly2_table(), m).ok(), "a missing tensor must be reported");
        bad = ts;
        bad.push_back({"model.dfly_layers.5.mlp.up_proj.weight", {12, 8}});
        DM_CHECK(!check_bytes(write_shard(bad), tmap::hy4_dfly2_table(), m).ok(), "a sixth draft layer must be reported");
    }

    // 2. Hy4.1-flash DFly2 v4.1 (91 tensors: fuse012 + logit_correction + LC confidence head, no hidden_correction)
    {
        const auto m = small_v41_model();
        auto ts = expand_table(tmap::hy4_dfly2_v41_table(), m);
        DM_CHECK(ts.size() == 91, "v4.1 table expands to %zu tensors (expected 91)", ts.size());
        std::size_t n = 0;
        tmap::Hy4DflyInspection info;
        auto r = check_bytes(write_shard(ts), tmap::hy4_dfly2_v41_table(), m, &n, &info);
        DM_CHECK(r.ok() && r.claims.size() == 91 && n == 91, "clean v4.1 shard: %s", r.ok() ? "claims" : r.errors[0].c_str());
        DM_CHECK(info.version == tmap::Hy4DflyVersion::v4_1 && info.fuse012 && !info.has_hidden_correction &&
                 info.has_logit_correction && info.confidence_with_lc && info.attn_post_proj_norm &&
                 info.block_size == 7 && info.lc_rank == 4 && info.lc_ff == 8 && info.lc_slots == 7 &&
                 info.vocab == 32 && info.confidence_in == 12,
                 "v4.1 inspection flags");
        DM_CHECK(tmap::hy4_dfly2_table_for(info).size() == tmap::hy4_dfly2_v41_table().size(), "v4.1 table dispatch");

        // Wrong logit_correction rank shape must be reported
        auto bad = ts;
        for (auto& t : bad)
            if (t.name == "model.dfly_layers.logit_correction.down_proj.weight") t.shape[0] += 1;
        DM_CHECK(!check_bytes(write_shard(bad), tmap::hy4_dfly2_v41_table(), m).ok(), "wrong lc down_proj shape must be reported");

        // Wrong confidence_head width must be reported by tensor_map checker
        bad = ts;
        for (auto& t : bad)
            if (t.name == "model.dfly_layers.confidence_head.proj.weight") t.shape[1] = 8;
        DM_CHECK(!check_bytes(write_shard(bad), tmap::hy4_dfly2_v41_table(), m).ok(), "wrong v4.1 confidence width must be reported");

        // Incoherent confidence_head width (neither hidden nor hidden + lc_rank) must be rejected by inspect_hy4_dfly2
        bad = ts;
        for (auto& t : bad)
            if (t.name == "model.dfly_layers.confidence_head.proj.weight") t.shape[1] = 10;
        {
            w::TensorIndex bad_idx;
            const auto st = w::index_safetensors(w::memory_source(write_shard(bad)), bad_idx);
            DM_CHECK(bool(st), "index incoherent confidence shard");
            tmap::Hy4DflyInspection bad_info;
            std::string err;
            DM_CHECK(!tmap::inspect_hy4_dfly2(bad_idx, bad_info, err),
                     "inspect_hy4_dfly2 must reject incoherent confidence width");
        }
    }

    // 3. Quantized Hy4.1-flash-INT4 DFly2 v4.1 layout (FP8 block + INT4 g128 packed logit_correction + own FP8 lm_head)
    {
        std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
        std::uint64_t off = 0;
        const auto add = [&](const char* name, const char* dtype, std::initializer_list<std::uint64_t> shape,
                             std::uint64_t elem_bytes) {
            std::uint64_t bytes = elem_bytes;
            std::string sh;
            for (const auto d : shape) {
                bytes *= d;
                sh += (sh.empty() ? "" : ",") + std::to_string(d);
            }
            hdr += std::string(",\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + sh +
                   "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
        };
        add("model.dfly_layers.0.input_layernorm.weight", "BF16", {128}, 2);
        add("model.dfly_layers.0.mlp.gate_proj.weight", "F8_E4M3", {256, 128}, 1);
        add("model.dfly_layers.0.mlp.gate_proj.weight_scale", "BF16", {2, 1}, 2);
        add("model.dfly_layers.0.self_attn.post_proj_norm.weight", "BF16", {128}, 2);
        add("model.dfly_layers.mtp_fusion.gate1", "BF16", {128}, 2);
        add("model.dfly_layers.mtp_fusion.gate2", "BF16", {128}, 2);
        add("model.dfly_layers.logit_correction.down_proj.weight_packed", "I32", {128, 32}, 4);  // [128, 256/8]
        add("model.dfly_layers.logit_correction.out_proj.weight_packed", "I32", {1024, 16}, 4);  // [1024, 128/8]
        add("model.dfly_layers.logit_correction.slot_scale", "BF16", {7}, 2);
        add("model.dfly_layers.lm_head.weight", "F8_E4M3", {1024, 128}, 1);
        add("model.dfly_layers.lm_head.weight_scale", "BF16", {8, 1}, 2);
        add("model.dfly_layers.confidence_head.proj.weight", "BF16", {1, 256}, 2);
        hdr += "}";
        std::vector<w::Byte> file(8 + hdr.size() + off, w::Byte{0});
        const std::uint64_t hlen = hdr.size();
        for (int i = 0; i < 8; ++i) file[std::size_t(i)] = w::Byte(std::uint8_t(hlen >> (8 * i)));
        std::memcpy(file.data() + 8, hdr.data(), hdr.size());
        w::TensorIndex idx;
        DM_CHECK(bool(w::index_safetensors(w::memory_source(file), idx)), "index quantized v4.1 shard");
        tmap::Hy4DflyInspection qinfo;
        std::string qerr;
        DM_CHECK(tmap::inspect_hy4_dfly2(idx, qinfo, qerr), "inspect quantized v4.1 shard: %s", qerr.c_str());
        DM_CHECK(qinfo.version == tmap::Hy4DflyVersion::v4_1 && qinfo.layers == 1 && qinfo.hidden == 128 &&
                 qinfo.ff == 256 && qinfo.fuse012 && qinfo.attn_post_proj_norm && qinfo.has_logit_correction &&
                 qinfo.lc_rank == 128 && qinfo.lc_ff == 256 && qinfo.lc_slots == 7 && qinfo.vocab == 1024 &&
                 qinfo.has_own_lm_head && qinfo.confidence_with_lc && qinfo.block_size == 7,
                 "quantized v4.1 inspection fields");
    }

    // 3b. Packed confidence_head.proj.weight_packed inspection and validation (logical width, row count, ambiguity)
    {
        const auto build_packed_conf = [&](std::uint64_t rows, std::uint64_t packed_cols, bool also_unpacked) {
            std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
            std::uint64_t off = 0;
            const auto add = [&](const char* name, const char* dtype, std::initializer_list<std::uint64_t> shape,
                                 std::uint64_t elem_bytes) {
                std::uint64_t bytes = elem_bytes;
                std::string sh;
                for (const auto d : shape) {
                    bytes *= d;
                    sh += (sh.empty() ? "" : ",") + std::to_string(d);
                }
                hdr += std::string(",\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + sh +
                       "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
                off += bytes;
            };
            add("model.dfly_layers.0.input_layernorm.weight", "BF16", {128}, 2);
            add("model.dfly_layers.0.mlp.gate_proj.weight_packed", "I32", {256, 16}, 4);
            add("model.dfly_layers.0.self_attn.post_proj_norm.weight", "BF16", {128}, 2);
            add("model.dfly_layers.mtp_fusion.gate1", "BF16", {128}, 2);
            add("model.dfly_layers.mtp_fusion.gate2", "BF16", {128}, 2);
            add("model.dfly_layers.logit_correction.down_proj.weight_packed", "I32", {128, 32}, 4);
            add("model.dfly_layers.logit_correction.out_proj.weight_packed", "I32", {1024, 16}, 4);
            add("model.dfly_layers.logit_correction.slot_scale", "BF16", {7}, 2);
            add("model.dfly_layers.confidence_head.proj.weight_packed", "I32", {rows, packed_cols}, 4);
            if (also_unpacked) add("model.dfly_layers.confidence_head.proj.weight", "BF16", {1, 256}, 2);
            hdr += "}";
            std::vector<w::Byte> file(8 + hdr.size() + off, w::Byte{0});
            const std::uint64_t hlen = hdr.size();
            for (int i = 0; i < 8; ++i) file[std::size_t(i)] = w::Byte(std::uint8_t(hlen >> (8 * i)));
            std::memcpy(file.data() + 8, hdr.data(), hdr.size());
            w::TensorIndex idx;
            DM_CHECK(bool(w::index_safetensors(w::memory_source(file), idx)), "index packed confidence shard");
            return idx;
        };
        tmap::Hy4DflyInspection pinfo;
        std::string perr;
        DM_CHECK(tmap::inspect_hy4_dfly2(build_packed_conf(1, 32, false), pinfo, perr),
                 "packed confidence_head.proj.weight_packed [1, 32] -> 256 must pass: %s", perr.c_str());
        DM_CHECK(pinfo.has_confidence_head && pinfo.confidence_in == 256U && pinfo.confidence_with_lc,
                 "packed confidence_head inspection flags");
        DM_CHECK(!tmap::inspect_hy4_dfly2(build_packed_conf(2, 32, false), pinfo, perr),
                 "packed confidence_head with rows != 1 must be rejected");
        DM_CHECK(!tmap::inspect_hy4_dfly2(build_packed_conf(1, 48, false), pinfo, perr),
                 "packed confidence_head with incoherent logical width 384 must be rejected");
        DM_CHECK(!tmap::inspect_hy4_dfly2(build_packed_conf(1, 32, true), pinfo, perr),
                 "ambiguous confidence_head weight and weight_packed must be rejected");
    }

    if (argc > 1) {  // official shard (v4.0 or v4.1): header only is read (index_safetensors), at full geometry
        std::shared_ptr<const w::Source> src;
        const auto st = w::open_source(argv[1], src);
        DM_CHECK(bool(st), "open %s: %s", argv[1], st.detail.c_str());
        w::TensorIndex index;
        const auto ix = w::index_safetensors(src, index);
        DM_CHECK(bool(ix), "index: %s", ix.detail.c_str());
        tmap::Hy4DflyInspection info;
        std::string error;
        DM_CHECK(tmap::inspect_hy4_dfly2(index, info, error), "inspect: %s", error.c_str());
        std::vector<strix::gguf::TensorInfo> infos;
        DM_CHECK(tmap::safetensors_infos(index, infos, error), "%s", error.c_str());
        const auto table = tmap::hy4_dfly2_table_for(info);
        const auto model = info.version == tmap::Hy4DflyVersion::v4_1 ? tmap::hy4_dfly2_v41_model() : tmap::hy4_dfly2_model();
        const auto real = tmap::check(infos, table, model);
        for (std::size_t i = 0; i < real.errors.size() && i < 8; ++i) std::fprintf(stderr, "  %s\n", real.errors[i].c_str());
        const std::size_t expected = info.version == tmap::Hy4DflyVersion::v4_1 ? 91U : 87U;
        DM_CHECK(real.ok() && infos.size() == expected, "official shard: %zu tensors (expected %zu), %zu errors",
                 infos.size(), expected, real.errors.size());
        std::printf("official DFly2 %s shard: %zu tensors claimed, block=%u, fuse012=%d, hc=%d, lc=%d (rank=%u ff=%u slots=%u), conf_w=%u\n",
                    info.version == tmap::Hy4DflyVersion::v4_1 ? "v4.1" : "v4.0", infos.size(), info.block_size,
                    int(info.fuse012), int(info.has_hidden_correction), int(info.has_logit_correction),
                    info.lc_rank, info.lc_ff, info.lc_slots, info.confidence_in);
    }
    std::printf("hy4 dfly2 map tests PASS\n");
    return 0;
}
