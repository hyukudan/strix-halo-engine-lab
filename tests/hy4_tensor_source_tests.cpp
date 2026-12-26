// Hy4 PR-C runtime TensorSource & 4-table BF16 Engram host unit tests (+ optional --real-model-dir read-only smoke test).
//
// Coverage:
//   1. Exact NumPy PCG64 + SeedSequence Engram multiplier reproduction (all 12 Hy4.1 kHy4Mult values bit-for-bit).
//   2. 4-file multi-table Engram RowReader (192 B/row BF16, payload cache disjointness across identical file offsets)
//      + engram::decode_row & engram::row_prep_reference(head_rms_bf16) for RowScale::bf16.
//   3. GGUF TensorSource (2-part split GGUF) bit-for-bit byte identity against direct GGUF reads.
//   4. PackCheckpoint TensorSource on a synthetic multi-shard HF checkpoint:
//        - fused rank-3 INT4 g128 gate_up/down streaming into native 68 B/group blocks (preserving sub-FP16 1.4e-8 scales!)
//        - per-expert rank-2 INT4 g128 streaming into native 68 B/group blocks
//        - bounded single-expert chunk streaming (never materializing a full expert bank)
//        - kv_b_proj split + K per-head transpose matching hy4_dfly_pack.cpp:101-112
//        - FP8 128x128 (BF16 scale) and BF16 linear -> Q8_0 transcoding + identity_tag()
//        - Engram concat (engram_kv keys 0..3 then value, engram_kv_b), fold (engram_gate = norm_key * norm_query),
//          stack (engram_hc_scale, engram_lookup_norm), and multi-file BF16 Engram RowReader
//        - HF config.json / generation_config.json / tokenizer_config.json / chat_template.jinja loading helpers
//   5. Optional read-only smoke test against D:\models\hy4.1-flash-int4 (--real-model-dir PATH).
#include "strix/engram/row_prep.hpp"
#include "strix/engram/row_reader.hpp"
#include "strix/engram/spec.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/hy4/hf_assets.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/numeric/declared.hpp"
#include "strix/weight/compressed_tensors.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/hy4_hf_map.hpp"
#include "strix/weight/pack_source.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
namespace hy4 = strix::hy4;
namespace w = strix::weight;
namespace g128 = strix::weight::int4_g128;
namespace sf = strix::weight::scalar_float;

namespace {

#define PRC_CHECK(cond, ...)                                                           \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

bool same_bits(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(std::string_view tag) {
        path = fs::temp_directory_path() / (std::string("strix_hy4_prc_") + std::string(tag));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_bytes(const fs::path& p, std::span<const std::uint8_t> data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    PRC_CHECK(bool(out), "cannot write %s", p.string().c_str());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    PRC_CHECK(bool(out), "write failed %s", p.string().c_str());
}

void write_text(const fs::path& p, std::string_view text) {
    write_bytes(p, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

std::vector<std::uint8_t> read_file_slice(const fs::path& p, std::uint64_t offset, std::uint64_t bytes) {
    std::ifstream in(p, std::ios::binary);
    PRC_CHECK(bool(in), "cannot open %s", p.string().c_str());
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
    if (bytes != 0U) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    PRC_CHECK(bool(in), "short read on %s", p.string().c_str());
    return out;
}

std::vector<std::uint8_t> encode_bf16(std::span<const float> vals) {
    std::vector<std::uint8_t> out(vals.size() * 2U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        g128::write_u16_le(out.data() + i * 2U, sf::bf16_encode(vals[i]));
    }
    return out;
}

std::vector<std::uint8_t> encode_f32(std::span<const float> vals) {
    std::vector<std::uint8_t> out(vals.size() * 4U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        g128::write_u32_le(out.data() + i * 4U, sf::f2u(vals[i]));
    }
    return out;
}

std::vector<std::uint8_t> encode_i32(std::span<const std::int32_t> vals) {
    std::vector<std::uint8_t> out(vals.size() * 4U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        g128::write_u32_le(out.data() + i * 4U, static_cast<std::uint32_t>(vals[i]));
    }
    return out;
}

std::vector<std::uint8_t> encode_i64_pair(std::int64_t a, std::int64_t b) {
    std::vector<std::uint8_t> out(16U);
    std::memcpy(out.data(), &a, 8U);
    std::memcpy(out.data() + 8U, &b, 8U);
    return out;
}

std::vector<float> decode_f32_vec(std::span<const std::uint8_t> bytes) {
    PRC_CHECK(bytes.size() % 4U == 0U, "f32 byte length");
    std::vector<float> out(bytes.size() / 4U);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = sf::u2f(g128::read_u32_le(bytes.data() + i * 4U));
    }
    return out;
}

std::vector<float> decode_q8_matrix(std::span<const std::uint8_t> q8, std::size_t rows, std::size_t cols) {
    const std::size_t rbytes = (cols / 32U) * 34U;
    PRC_CHECK(q8.size() == rows * rbytes, "q8 matrix byte size");
    std::vector<float> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        strix::ggml_dequant::dequantize_row(
            8U, std::as_bytes(q8.subspan(r * rbytes, rbytes)), std::span<float>(out.data() + r * cols, cols));
    }
    return out;
}

// ---- Test 1: Exact NumPy PCG64 + SeedSequence multipliers ----
void test_engram_multipliers_exact() {
    const std::array<std::uint32_t, 4> layers{1U, 11U, 21U, 31U};
    const std::vector<std::int64_t> expected{
        81853575799317LL, 39690085502883LL, 24229915018165LL,
        19457948045719LL, 44729556510419LL, 84779352922315LL,
        72974230057307LL, 21530602121221LL, 55998057243097LL,
        29128509562787LL, 16745155128523LL, 22474588302733LL,
    };
    const auto got = hy4::compute_hy4_engram_multipliers(0ULL, layers, 3U, 92620ULL);
    PRC_CHECK(got == expected, "engram multipliers differ from official Hy4.1 reference");
    std::printf("[PASS] test_engram_multipliers_exact (12/12 exact)\n");
}

// ---- Test 2: 4-table multi-file BF16 Engram RowReader (192 B/row) + decode_row / row_prep_reference ----
void test_engram_4table_bf16_reader_and_prep() {
    using namespace strix::engram;
    const RowFormat fmt{96U, RowScale::bf16};
    PRC_CHECK(fmt.bytes() == 192U, "BF16 96-element row must be 192 bytes (got %u)", fmt.bytes());

    ScopedTempDir tmp("engram4");
    constexpr std::size_t kRowsPerTable = 64U;
    std::vector<Table> tables;
    std::vector<std::vector<std::uint8_t>> file_bytes(4U);

    // Intentionally place all 4 tables at the EXACT SAME file_offset (128) in 4 distinct files
    // to verify PayloadCache keys by (file_index, offset) and never aliases across files!
    constexpr std::uint64_t kSharedOffset = 128U;
    // Pad past the last 4 KiB page boundary so Windows FILE_FLAG_NO_BUFFERING reads full pages cleanly.
    const std::size_t kFileSize = ((static_cast<std::size_t>(kSharedOffset) + kRowsPerTable * 192U + 4095U) & ~std::size_t{4095}) + 4096U;
    for (std::uint32_t t = 0; t < 4U; ++t) {
        file_bytes[t].assign(kFileSize, 0U);
        for (std::size_t r = 0; r < kRowsPerTable; ++r) {
            for (std::size_t j = 0; j < 96U; ++j) {
                const float val = static_cast<float>(t + 1U) * 0.25F +
                                  static_cast<float>(r) * 0.015625F -
                                  static_cast<float>(j) * 0.0078125F;
                const std::uint16_t bits = sf::bf16_encode(val);
                const std::size_t pos = static_cast<std::size_t>(kSharedOffset) + r * 192U + j * 2U;
                g128::write_u16_le(file_bytes[t].data() + pos, bits);
            }
        }
        const fs::path fp = tmp.path / ("engram_shard_" + std::to_string(t) + ".bin");
        write_bytes(fp, file_bytes[t]);
        tables.push_back(Table{kSharedOffset, kRowsPerTable, fp});
    }

    for (bool direct_io : {false, true}) {
        ReaderOptions opts;
        opts.row_bytes = 192U;
        opts.threads = 2U;
        opts.direct_io = direct_io;
        opts.payload_cache_bytes = 64ULL << 10U;
        RowReader reader(tables, opts);
        PRC_CHECK(reader.table_count() == 4U, "expected 4 tables");
        PRC_CHECK(reader.row_bytes() == 192U, "expected 192 B/row");

        // Mixed-file batch hitting the exact same row=5 in all 4 tables (same file_offset!).
        std::vector<RowRequest> reqs;
        for (std::uint32_t t = 0; t < 4U; ++t) {
            reqs.push_back({t, 0U});
            reqs.push_back({t, 5U});
            reqs.push_back({t, 63U});
        }
        // Repeat request to exercise PayloadCache hits.
        reqs.push_back({2U, 5U});

        std::vector<std::uint8_t> out(reqs.size() * 192U);
        reader.read(reqs, out);
        // Second read exercises warm cache across all 4 files.
        std::vector<std::uint8_t> out2(reqs.size() * 192U);
        reader.read(reqs, out2);
        PRC_CHECK(out == out2, "cached 4-table read mismatch");

        for (std::size_t i = 0; i < reqs.size(); ++i) {
            const auto& r = reqs[i];
            const std::size_t expect_off = static_cast<std::size_t>(kSharedOffset + r.row * 192U);
            PRC_CHECK(std::memcmp(out.data() + i * 192U, file_bytes[r.table].data() + expect_off, 192U) == 0,
                      "4-table byte mismatch at req %zu (table=%u row=%llu)", i, r.table,
                      static_cast<unsigned long long>(r.row));
        }

        // Verify decode_row & row_prep_reference (decode, decode_bf16, head_rms_bf16).
        std::vector<float> decoded(96U);
        decode_row(fmt, std::span<const std::uint8_t>(out.data(), 192U), decoded);
        for (std::size_t j = 0; j < 96U; ++j) {
            const float expect = sf::bf16_round(0.25F - static_cast<float>(j) * 0.0078125F);
            PRC_CHECK(same_bits(decoded[j], expect), "BF16 decode_row mismatch at j=%zu", j);
        }

        std::vector<float> norm_w(4U * 96U, 0.75F);
        std::vector<float> prep_out(4U * 96U);
        RowPrepView pv;
        pv.form = RowPrepForm::head_rms_bf16;
        pv.fmt = fmt;
        pv.rows = out.data();
        pv.row_count = 4U;
        pv.out = prep_out.data();
        pv.norm_weight = norm_w.data();
        pv.heads = 4U;
        pv.eps = 0x1p-23F;
        row_prep_reference(pv);
        for (std::size_t r = 0; r < 4U; ++r) {
            std::vector<float> row_f(96U), ref(96U);
            decode_row(fmt, std::span<const std::uint8_t>(out.data() + r * 192U, 192U), row_f);
            head_rms_row_reference(row_f.data(), 96U, norm_w.data() + r * 96U, 0x1p-23F, ref.data());
            for (std::size_t j = 0; j < 96U; ++j) {
                PRC_CHECK(same_bits(prep_out[r * 96U + j], ref[j]), "BF16 head_rms_bf16 mismatch");
            }
        }
    }
    std::printf("[PASS] test_engram_4table_bf16_reader_and_prep\n");
}

// ---- Minimal GGUF v3 writer for split GGUF identity test ----
struct GgufBuilder {
    std::vector<std::uint8_t> kv_bytes;
    std::uint64_t kv_count = 0;
    struct TensorEntry {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint32_t ggml_type = 0;
        std::vector<std::uint8_t> data;
    };
    std::vector<TensorEntry> tensors;

    static void push_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
        const std::size_t at = b.size();
        b.resize(at + 4U);
        g128::write_u32_le(b.data() + at, v);
    }
    static void push_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
        const std::size_t at = b.size();
        b.resize(at + 8U);
        for (unsigned i = 0; i < 8U; ++i) b[at + i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
    }
    static void push_str(std::vector<std::uint8_t>& b, std::string_view s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_u32(std::string_view key, std::uint32_t v) {
        push_str(kv_bytes, key);
        push_u32(kv_bytes, 4U);  // UINT32
        push_u32(kv_bytes, v);
        ++kv_count;
    }
    void kv_f32(std::string_view key, float v) {
        push_str(kv_bytes, key);
        push_u32(kv_bytes, 6U);  // FLOAT32
        push_u32(kv_bytes, sf::f2u(v));
        ++kv_count;
    }
    void kv_str(std::string_view key, std::string_view v) {
        push_str(kv_bytes, key);
        push_u32(kv_bytes, 8U);  // STRING
        push_str(kv_bytes, v);
        ++kv_count;
    }
    void kv_u64_arr(std::string_view key, std::span<const std::uint64_t> arr) {
        push_str(kv_bytes, key);
        push_u32(kv_bytes, 9U);   // ARRAY
        push_u32(kv_bytes, 10U);  // UINT64
        push_u64(kv_bytes, arr.size());
        for (const auto v : arr) push_u64(kv_bytes, v);
        ++kv_count;
    }
    void kv_f32_arr(std::string_view key, std::span<const float> arr) {
        push_str(kv_bytes, key);
        push_u32(kv_bytes, 9U);  // ARRAY
        push_u32(kv_bytes, 6U);  // FLOAT32
        push_u64(kv_bytes, arr.size());
        for (const auto v : arr) push_u32(kv_bytes, sf::f2u(v));
        ++kv_count;
    }
    void add_tensor(std::string name, std::vector<std::uint64_t> dims, std::uint32_t type, std::vector<std::uint8_t> data) {
        tensors.push_back({std::move(name), std::move(dims), type, std::move(data)});
    }
    void write(const fs::path& out_path) const {
        std::vector<std::uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        push_u32(out, 3U);
        push_u64(out, tensors.size());
        push_u64(out, kv_count);
        out.insert(out.end(), kv_bytes.begin(), kv_bytes.end());
        constexpr std::uint64_t kAlign = 32U;
        const auto align_up = [](std::uint64_t x) { return (x + kAlign - 1U) & ~(kAlign - 1U); };
        std::uint64_t rel = 0U;
        for (const auto& t : tensors) {
            push_str(out, t.name);
            push_u32(out, static_cast<std::uint32_t>(t.dims.size()));
            for (const auto d : t.dims) push_u64(out, d);
            push_u32(out, t.ggml_type);
            push_u64(out, rel);
            rel += align_up(t.data.size());
        }
        out.resize(static_cast<std::size_t>(align_up(out.size())), 0U);
        for (const auto& t : tensors) {
            out.insert(out.end(), t.data.begin(), t.data.end());
            out.resize(static_cast<std::size_t>(align_up(out.size())), 0U);
        }
        write_bytes(out_path, out);
    }
};

// ---- Test 3: GGUF TensorSource byte-for-byte identity across split parts ----
void test_gguf_tensor_source_byte_identity() {
    ScopedTempDir tmp("gguf_split");
    const auto cfg = hy4::Config::tiny();

    GgufBuilder p1, p2;
    const auto put_meta = [&](GgufBuilder& b) {
        b.kv_str("general.architecture", "hy_v4_flash");
        b.kv_u32("hy_v4_flash.block_count", cfg.layers);
        b.kv_u32("hy_v4_flash.nextn_predict_layers", 0U);
        b.kv_u32("hy_v4_flash.embedding_length", cfg.hidden);
        b.kv_u32("hy_v4_flash.vocab_size", cfg.vocab);
        b.kv_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", cfg.rms_eps);
        b.kv_f32("hy_v4_flash.hyper_connection.epsilon", cfg.hc_eps);
        b.kv_u32("hy_v4_flash.attention.q_lora_rank", cfg.q_lora);
        b.kv_u32("hy_v4_flash.attention.kv_lora_rank", cfg.kv_lora);
        b.kv_u32("hy_v4_flash.rope.dimension_count", cfg.qk_rope);
        b.kv_u32("hy_v4_flash.attention.key_length_mla", cfg.qk_head());
        b.kv_u32("hy_v4_flash.attention.value_length_mla", cfg.v_head);
        b.kv_f32("hy_v4_flash.rope.freq_base", cfg.rope_theta_indexed);
        b.kv_f32("hy_v4_flash.rope.freq_base_swa", cfg.rope_theta_sliding);
        b.kv_u32("hy_v4_flash.attention.sliding_window", cfg.window);
        b.kv_u32("hy_v4_flash.attention.indexer.head_count", cfg.index_heads);
        b.kv_u32("hy_v4_flash.attention.indexer.key_length", cfg.index_dim);
        b.kv_u32("hy_v4_flash.attention.indexer.kpool", cfg.index_ratio);
        b.kv_u32("hy_v4_flash.attention.indexer.top_k", cfg.index_groups * cfg.index_ratio);
        b.kv_u32("hy_v4_flash.expert_count", cfg.experts);
        b.kv_u32("hy_v4_flash.expert_used_count", cfg.top_k);
        b.kv_u32("hy_v4_flash.expert_latent_length", cfg.latent);
        b.kv_u32("hy_v4_flash.expert_feed_forward_length", cfg.expert_ff);
        b.kv_u32("hy_v4_flash.expert_shared_count", cfg.shared_ff / cfg.expert_ff);
        b.kv_u32("hy_v4_flash.feed_forward_length", cfg.dense_ff);
        b.kv_f32("hy_v4_flash.expert_weights_scale", cfg.routed_scale);
        const std::array<float, 1> clamp{cfg.swiglu_limit};
        b.kv_f32_arr("hy_v4_flash.swiglu_clamp_exp", clamp);
        std::vector<std::uint64_t> idx_u64(cfg.indexed.begin(), cfg.indexed.end());
        std::vector<std::uint64_t> heads_u64(cfg.heads.begin(), cfg.heads.end());
        b.kv_u64_arr("hy_v4_flash.attention.indexer.types", idx_u64);
        b.kv_u64_arr("hy_v4_flash.attention.head_count", heads_u64);
        b.kv_u32("hy_v4_flash.leading_dense_block_count", 1U);
        std::vector<std::uint64_t> el(cfg.engram_layers.begin(), cfg.engram_layers.end());
        b.kv_u64_arr("hy_v4_flash.ple.layers", el);
        b.kv_u32("hy_v4_flash.ple.ngram_size", cfg.ngram);
        b.kv_u32("hy_v4_flash.ple.heads_per_ngram", cfg.heads_per_ngram);
        b.kv_u32("hy_v4_flash.embedding_length_per_layer_input", cfg.engram_dim);
        std::vector<std::uint64_t> mult(cfg.engram_mult.begin(), cfg.engram_mult.end());
        b.kv_u64_arr("hy_v4_flash.ple.layer_multipliers", mult);
        b.kv_u64_arr("hy_v4_flash.ple.head_offsets", cfg.head_offsets);
        b.kv_u64_arr("hy_v4_flash.ple.head_vocab_sizes", cfg.head_sizes);
        b.kv_u32("hy_v4_flash.engram.pad_token_id", cfg.pad_token);
        std::vector<std::uint64_t> tm(cfg.token_map.begin(), cfg.token_map.end());
        b.kv_u64_arr("hy_v4_flash.engram.token_map", tm);
    };
    put_meta(p1);
    p2.kv_str("general.architecture", "hy_v4_flash");

    std::vector<std::uint8_t> norm_bytes(cfg.hidden * 4U), q8_bytes(64U * (64U / 32U) * 34U), engram_bytes(cfg.engram_dim * 199U);
    for (std::size_t i = 0; i < norm_bytes.size(); ++i) norm_bytes[i] = static_cast<std::uint8_t>((i * 13U + 7U) & 0xFFU);
    for (std::size_t i = 0; i < q8_bytes.size(); ++i) q8_bytes[i] = static_cast<std::uint8_t>((i * 29U + 3U) & 0xFFU);
    for (std::size_t i = 0; i < engram_bytes.size(); ++i) engram_bytes[i] = static_cast<std::uint8_t>((i * 17U + 5U) & 0xFFU);

    p1.add_tensor("blk.0.attn_norm.weight", {cfg.hidden}, 0U, norm_bytes);
    p1.add_tensor("blk.0.attn_q_a.weight", {64U, 64U}, 8U, q8_bytes);
    p2.add_tensor("output_norm.weight", {cfg.hidden}, 0U, norm_bytes);
    p2.add_tensor("per_layer_token_embd.weight", {cfg.engram_dim, 199U}, 24U, engram_bytes);

    const fs::path f1 = tmp.path / "hy4-00001-of-00002.gguf";
    const fs::path f2 = tmp.path / "hy4-00002-of-00002.gguf";
    p1.write(f1);
    p2.write(f2);

    const std::array<fs::path, 2> parts{f1, f2};
    const auto src = hy4::open_hy4_tensor_source(parts);
    PRC_CHECK(src->kind() == hy4::TensorSourceKind::gguf, "expected GGUF kind");
    PRC_CHECK(src->identity_tag().empty(), "GGUF source must have empty identity_tag");
    PRC_CHECK(src->tensors().size() == 3U, "expected 3 resident tensors (engram table separated)");
    PRC_CHECK(src->engram_tables().tables.size() == 1U, "expected 1 GGUF engram table");
    PRC_CHECK(src->engram_tables().row_format.elements == cfg.engram_dim &&
              src->engram_tables().row_format.scale == strix::engram::RowScale::none,
              "GGUF engram row format mismatch");

    // Verify exact byte-for-byte identity against direct gguf::read_file + pread.
    for (const auto& part : parts) {
        const auto info = strix::gguf::read_file(part);
        for (const auto& ti : info.tensors) {
            if (ti.name == "per_layer_token_embd.weight") {
                const auto& tbl = src->engram_tables().tables.front();
                PRC_CHECK(tbl.file == part && tbl.file_offset == ti.absolute_offset && tbl.rows == ti.dimensions[1],
                          "GGUF engram table offset/rows mismatch");
                continue;
            }
            const auto* desc = src->find(ti.name);
            PRC_CHECK(desc != nullptr, "missing GGUF tensor %s", ti.name.c_str());
            PRC_CHECK(desc->ggml_type == ti.ggml_type && desc->dims == ti.dimensions && desc->byte_size == ti.byte_size,
                      "GGUF descriptor mismatch for %s", ti.name.c_str());
            const auto loc = src->gguf_location(ti.name);
            PRC_CHECK(loc.has_value() && loc->part_path == part && loc->absolute_offset == ti.absolute_offset,
                      "GGUF location mismatch for %s", ti.name.c_str());
            const auto direct = read_file_slice(part, ti.absolute_offset, ti.byte_size);
            const auto streamed = src->read_tensor(ti.name);
            PRC_CHECK(streamed == direct, "GGUF byte identity mismatch for %s", ti.name.c_str());
        }
    }
    // Verify split GGUF content-file expansion and byte accounting.
    {
        const auto cfiles = hy4::hy4_model_content_files(parts);
        PRC_CHECK(cfiles.size() == 2U && cfiles[0].logical_name == "0" && cfiles[1].logical_name == "1" &&
                  cfiles[0].path == f1 && cfiles[1].path == f2, "split GGUF content files mismatch");
        const auto total_bytes = hy4::hy4_model_content_bytes(parts);
        PRC_CHECK(total_bytes == fs::file_size(f1) + fs::file_size(f2), "split GGUF content bytes mismatch");
    }
    std::printf("[PASS] test_gguf_tensor_source_byte_identity\n");
}

// ---- Synthetic safetensors builder for Test 4 ----
struct StTensor {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

void write_safetensors_file(const fs::path& p, const std::vector<StTensor>& tensors) {
    std::string hdr = "{";
    std::uint64_t off = 0U;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0U) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0U) hdr += ",";
            hdr += std::to_string(t.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    std::vector<std::uint8_t> file(8U + hdr.size() + static_cast<std::size_t>(off));
    const std::uint64_t hlen = hdr.size();
    for (unsigned i = 0; i < 8U; ++i) file[i] = static_cast<std::uint8_t>((hlen >> (8U * i)) & 0xFFU);
    std::memcpy(file.data() + 8U, hdr.data(), hdr.size());
    std::size_t cur = 8U + hdr.size();
    for (const auto& t : tensors) {
        if (!t.bytes.empty()) {
            std::memcpy(file.data() + cur, t.bytes.data(), t.bytes.size());
            cur += t.bytes.size();
        }
    }
    write_bytes(p, file);
}

// ---- Test 4: PackCheckpoint streaming loader + transforms + 68 B/group + 4-table BF16 Engram ----
void test_pack_checkpoint_streaming_and_transforms() {
    ScopedTempDir tmp("pack_mini");

    // Mini Hy4 geometry (all linear input dims multiples of 32; expert dims multiples of 128).
    constexpr std::uint32_t kHidden = 128U;
    constexpr std::uint32_t kVocab = 64U;
    constexpr std::uint32_t kLayers = 3U;  // L0: DSA+dense, L1: SWA+MoE(fused)+Engram, L2: DSA+MoE(per-expert)+Engram
    constexpr std::uint32_t kDsaHeads = 2U;
    constexpr std::uint32_t kSwaHeads = 4U;
    constexpr std::uint32_t kQLora = 64U;
    constexpr std::uint32_t kKvLora = 64U;
    constexpr std::uint32_t kNope = 32U;
    constexpr std::uint32_t kRope = 32U;
    constexpr std::uint32_t kVHead = 32U;
    constexpr std::uint32_t kDenseFf = 128U;
    constexpr std::uint32_t kExperts = 4U;
    constexpr std::uint32_t kLatent = 128U;
    constexpr std::uint32_t kExpertFf = 128U;
    constexpr std::uint32_t kIdxHeads = 2U;
    constexpr std::uint32_t kIdxDim = 32U;
    constexpr std::uint32_t kIdxRatio = 4U;
    constexpr std::uint32_t kEngramDim = 16U;     // 4 * 16 = 64 (multiple of 32!), 32 B/row BF16
    constexpr std::uint32_t kEngramIn = 4U * kEngramDim;

    // 1. Write config.json, generation_config.json, tokenizer_config.json, chat_template.jinja.
    const std::string config_json = R"json({
      "model_type": "hy_v4_flash",
      "text_config": {
        "model_type": "hy_v4_flash",
        "hidden_size": 128,
        "vocab_size": 64,
        "num_hidden_layers": 3,
        "first_k_dense_replace": 1,
        "num_attention_heads": 2,
        "swa_num_attention_heads": 4,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "intermediate_size": 128,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "routed_expert_hidden_size": 128,
        "routed_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "hc_mult": 4,
        "index_n_heads": 2,
        "index_head_dim": 32,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 4,
        "sliding_window": 16,
        "max_position_embeddings": 32768,
        "bos_token_id": 0,
        "eos_token_id": 120025,
        "pad_token_id": 2,
        "engram_pad_id": 2,
        "engram_seed": 0,
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 32,
        "engram_layer_ids": [2, 3],
        "engram_layer_head_vocab_sizes": {
          "2": [[13, 17], [19, 23]],
          "3": [[29, 31], [37, 41]]
        },
        "layer_types": ["deepseek_sparse_attention", "sliding_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "sparse", "sparse"],
        "rope_parameters": {
          "deepseek_sparse_attention": {"rope_theta": 10000000},
          "sliding_attention": {"rope_theta": 10000}
        },
        "num_nextn_predict_layers": 0
      },
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "quantization_status": "compressed",
        "config_groups": {
          "linear_fp8": {
            "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128], "symmetric": true, "dynamic": false},
            "targets": ["re:.*model\\.layers\\.\\d+\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$"],
            "format": "float-quantized"
          },
          "moe_int4": {
            "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": true, "dynamic": false},
            "targets": ["re:.*model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(?:down_proj|gate_proj|up_proj)$"],
            "format": "pack-quantized"
          }
        },
        "ignore": [
          "re:.*model\\.layers\\.0\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$"
        ]
      }
    })json";
    write_text(tmp.path / "config.json", config_json);
    write_text(tmp.path / "generation_config.json", R"json({"eos_token_id":120025,"temperature":0.9,"top_p":1.0,"top_k":-1})json");
    write_text(tmp.path / "tokenizer_config.json", R"json({"eos_token":"<｜hy_end:opensource｜>"})json");
    write_text(tmp.path / "chat_template.jinja", "{%- set HYTK = ':opensource' %}\n{%- elif reasoning_effort not in ['no_think', 'high'] %}\n");

    // 2. Build deterministic synthetic tensor payloads.
    std::uint32_t rng = 1234567U;
    const auto next_f = [&](float scale) {
        rng = rng * 1664525U + 1013904223U;
        const float u = static_cast<float>(rng >> 8U) / static_cast<float>(1U << 24U);
        return sf::bf16_round((u * 2.0F - 1.0F) * scale);
    };
    const auto make_bf16_vec = [&](std::size_t n, float scale) {
        std::vector<float> v(n);
        for (auto& x : v) x = next_f(scale);
        return v;
    };

    std::vector<StTensor> main_tensors;
    std::vector<StTensor> engram1_tensors, engram2_tensors;

    const auto add_bf16 = [&](std::vector<StTensor>& dst, std::string name, std::vector<std::uint64_t> shape, std::span<const float> vals) {
        dst.push_back({std::move(name), "BF16", std::move(shape), encode_bf16(vals)});
    };
    const auto add_f32 = [&](std::vector<StTensor>& dst, std::string name, std::vector<std::uint64_t> shape, std::span<const float> vals) {
        dst.push_back({std::move(name), "F32", std::move(shape), encode_f32(vals)});
    };

    // Global tensors.
    add_bf16(main_tensors, "model.embed_tokens.weight", {kVocab, kHidden}, make_bf16_vec(kVocab * kHidden, 0.5F));
    add_bf16(main_tensors, "lm_head.weight", {kVocab, kHidden}, make_bf16_vec(kVocab * kHidden, 0.5F));
    add_bf16(main_tensors, "model.norm.weight", {kHidden}, make_bf16_vec(kHidden, 1.0F));
    add_f32(main_tensors, "model.hc_head.hc_head_fn", {4U, 4U * kHidden}, make_bf16_vec(4U * 4U * kHidden, 0.1F));
    add_f32(main_tensors, "model.hc_head.hc_head_base", {4U}, make_bf16_vec(4U, 0.5F));
    add_f32(main_tensors, "model.hc_head.hc_head_scale", {1U}, std::array<float, 1>{0.25F});

    // Save ground truth for checks!
    std::vector<float> l1_kvb_ref;
    std::vector<float> l1_fp8_qb_ref;
    std::vector<std::uint8_t> l1_gu_packed_bytes, l1_gu_scale_bytes, l1_dn_packed_bytes, l1_dn_scale_bytes;
    std::vector<std::vector<std::uint8_t>> l2_gate_packed(kExperts), l2_gate_scale(kExperts);
    std::vector<std::vector<float>> l1_key_projs_w(4U), l1_key_projs_b(4U), l1_norm_k(4U), l1_norm_q(4U), l1_hc_scales(4U), l1_lookup_norms(4U);
    std::vector<float> l1_val_proj_w, l1_val_proj_b, l1_pre_gamma;
    std::vector<std::uint8_t> l1_engram_table_bytes, l2_engram_table_bytes;

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string lp = "model.layers." + std::to_string(l) + ".";
        const bool is_dsa = (l != 1U);
        const bool is_dense = (l == 0U);
        const std::uint32_t H = is_dsa ? kDsaHeads : kSwaHeads;

        add_bf16(main_tensors, lp + "input_layernorm.weight", {kHidden}, make_bf16_vec(kHidden, 1.0F));
        add_bf16(main_tensors, lp + "post_attention_layernorm.weight", {kHidden}, make_bf16_vec(kHidden, 1.0F));
        add_bf16(main_tensors, lp + "self_attn.q_a_layernorm.weight", {kQLora}, make_bf16_vec(kQLora, 1.0F));
        add_bf16(main_tensors, lp + "self_attn.kv_a_layernorm.weight", {kKvLora}, make_bf16_vec(kKvLora, 1.0F));
        add_bf16(main_tensors, lp + "self_attn.post_proj_norm.weight", {kHidden}, make_bf16_vec(kHidden, 1.0F));
        if (is_dense) add_bf16(main_tensors, lp + "mlp.post_fc2_norm.weight", {kHidden}, make_bf16_vec(kHidden, 1.0F));
        else add_bf16(main_tensors, lp + "mlp.combine_output_norm.weight", {kHidden}, make_bf16_vec(kHidden, 1.0F));
        add_f32(main_tensors, lp + "self_attn.learnable_sink_param", {H}, make_bf16_vec(H, 1.0F));

        for (const char* hc : {"hc_attn_layer", "hc_mlp_layer"}) {
            add_f32(main_tensors, lp + hc + ".hc_pre.hc_fn", {8U, 4U * kHidden}, make_bf16_vec(8U * 4U * kHidden, 0.1F));
            add_f32(main_tensors, lp + hc + ".hc_pre.hc_base", {8U}, make_bf16_vec(8U, 0.5F));
            add_f32(main_tensors, lp + hc + ".hc_pre.hc_scale", {2U}, make_bf16_vec(2U, 0.5F));
        }

        add_bf16(main_tensors, lp + "self_attn.q_a_proj.weight", {kQLora, kHidden}, make_bf16_vec(kQLora * kHidden, 0.3F));
        add_bf16(main_tensors, lp + "self_attn.kv_a_proj_with_mqa.weight", {kKvLora + kRope, kHidden},
                 make_bf16_vec((kKvLora + kRope) * kHidden, 0.3F));
        const auto kvb_vals = make_bf16_vec(H * (kNope + kVHead) * kKvLora, 0.5F);
        if (l == 1U) l1_kvb_ref = kvb_vals;
        add_bf16(main_tensors, lp + "self_attn.kv_b_proj.weight", {H * (kNope + kVHead), kKvLora}, kvb_vals);

        const auto add_fp8_or_bf16_linear = [&](std::string mod, std::uint64_t rows, std::uint64_t cols, bool save_qb) {
            if (l == 0U) {
                add_bf16(main_tensors, mod + ".weight", {rows, cols}, make_bf16_vec(rows * cols, 0.3F));
                return;
            }
            const std::uint64_t sr = (rows + 127U) / 128U;
            const std::uint64_t sc = (cols + 127U) / 128U;
            std::vector<std::uint8_t> codes(rows * cols);
            std::vector<float> scales(sr * sc);
            for (auto& s : scales) s = sf::bf16_round(0.02F + std::fabs(next_f(0.05F)));
            std::vector<float> dense(rows * cols);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < cols; ++c) {
                    const float v = next_f(1.5F);
                    const std::uint8_t code = sf::e4m3_encode(v);
                    codes[r * cols + c] = code;
                    dense[r * cols + c] = sf::e4m3(code) * scales[(r / 128U) * sc + (c / 128U)];
                }
            }
            if (save_qb) l1_fp8_qb_ref = dense;
            main_tensors.push_back({mod + ".weight", "F8_E4M3", {rows, cols}, std::move(codes)});
            main_tensors.push_back({mod + ".weight_scale", "BF16", {sr, sc}, encode_bf16(scales)});
        };
        add_fp8_or_bf16_linear(lp + "self_attn.q_b_proj", H * (kNope + kRope), kQLora, l == 1U);
        add_fp8_or_bf16_linear(lp + "self_attn.linear_gate", H * kVHead, kHidden, false);
        add_fp8_or_bf16_linear(lp + "self_attn.o_proj", kHidden, H * kVHead, false);

        if (is_dsa) {
            const std::string ip = lp + "self_attn.compressed_indexer.";
            add_bf16(main_tensors, ip + "token_key_norm.weight", {kIdxDim}, make_bf16_vec(kIdxDim, 1.0F));
            add_f32(main_tensors, ip + "intra_group_ape", {kIdxRatio, kIdxDim}, make_bf16_vec(kIdxRatio * kIdxDim, 0.2F));
            add_f32(main_tensors, ip + "key_norm.weight", {kIdxDim}, make_bf16_vec(kIdxDim, 1.0F));
            add_bf16(main_tensors, ip + "token_key_projection.weight", {kIdxDim, kHidden}, make_bf16_vec(kIdxDim * kHidden, 0.2F));
            add_bf16(main_tensors, ip + "query_projection.weight", {kIdxHeads * kIdxDim, kQLora},
                     make_bf16_vec(kIdxHeads * kIdxDim * kQLora, 0.2F));
            add_bf16(main_tensors, ip + "head_weight_projection.weight", {kIdxHeads, kHidden},
                     make_bf16_vec(kIdxHeads * kHidden, 0.2F));
            add_f32(main_tensors, ip + "key_gate_projection.weight", {kIdxDim, kIdxDim}, make_bf16_vec(kIdxDim * kIdxDim, 0.2F));
            add_f32(main_tensors, ip + "key_value_projection.weight", {kIdxDim, kIdxDim}, make_bf16_vec(kIdxDim * kIdxDim, 0.2F));
        }

        if (is_dense) {
            add_bf16(main_tensors, lp + "mlp.gate_proj.weight", {kDenseFf, kHidden}, make_bf16_vec(kDenseFf * kHidden, 0.2F));
            add_bf16(main_tensors, lp + "mlp.up_proj.weight", {kDenseFf, kHidden}, make_bf16_vec(kDenseFf * kHidden, 0.2F));
            add_bf16(main_tensors, lp + "mlp.down_proj.weight", {kHidden, kDenseFf}, make_bf16_vec(kHidden * kDenseFf, 0.2F));
        } else {
            add_bf16(main_tensors, lp + "mlp.gate.weight", {kExperts, kHidden}, make_bf16_vec(kExperts * kHidden, 0.2F));
            add_f32(main_tensors, lp + "mlp.gate.e_score_correction_bias", {kExperts}, make_bf16_vec(kExperts, 0.1F));
            add_bf16(main_tensors, lp + "mlp.routed_expert_down_proj.weight", {kLatent, kHidden}, make_bf16_vec(kLatent * kHidden, 0.2F));
            add_bf16(main_tensors, lp + "mlp.routed_expert_up_proj.weight", {kHidden, kLatent}, make_bf16_vec(kHidden * kLatent, 0.2F));
            add_bf16(main_tensors, lp + "mlp.shared_experts.gate_proj.weight", {kExpertFf, kHidden}, make_bf16_vec(kExpertFf * kHidden, 0.2F));
            add_bf16(main_tensors, lp + "mlp.shared_experts.up_proj.weight", {kExpertFf, kHidden}, make_bf16_vec(kExpertFf * kHidden, 0.2F));
            add_bf16(main_tensors, lp + "mlp.shared_experts.down_proj.weight", {kHidden, kExpertFf}, make_bf16_vec(kHidden * kExpertFf, 0.2F));

            const auto make_packed = [&](std::size_t rows, std::size_t cols) {
                const std::size_t words = rows * (cols / 8U);
                std::vector<std::uint8_t> out(words * 4U);
                for (std::size_t i = 0; i < words; ++i) {
                    int q[8];
                    for (int j = 0; j < 8; ++j) {
                        rng = rng * 1664525U + 1013904223U;
                        q[j] = static_cast<int>((rng >> 28U) & 0xFU) - 8;
                    }
                    g128::write_u32_le(out.data() + i * 4U, g128::pack_8_signed(q));
                }
                return out;
            };
            const auto make_scales_with_sub_fp16 = [&](std::size_t count) {
                std::vector<float> s(count);
                for (std::size_t i = 0; i < count; ++i) {
                    // Inject 1.4e-8 BF16 scales (which underflow FP16!) on every 17th entry!
                    s[i] = (i % 17U == 0U) ? sf::bf16_round(1.4e-8F) : sf::bf16_round(0.005F + std::fabs(next_f(0.01F)));
                }
                return encode_bf16(s);
            };

            if (l == 1U) {
                // Fused rank-3 bank (matching official Hy4.1-flash-INT4 layout!).
                l1_gu_packed_bytes = make_packed(kExperts * 2U * kExpertFf, kLatent);
                l1_gu_scale_bytes = make_scales_with_sub_fp16(kExperts * 2U * kExpertFf * (kLatent / 128U));
                l1_dn_packed_bytes = make_packed(kExperts * kLatent, kExpertFf);
                l1_dn_scale_bytes = make_scales_with_sub_fp16(kExperts * kLatent * (kExpertFf / 128U));
                main_tensors.push_back({lp + "mlp.experts.gate_up_proj_packed", "I32", {kExperts, 2U * kExpertFf, kLatent / 8U}, l1_gu_packed_bytes});
                main_tensors.push_back({lp + "mlp.experts.gate_up_proj_scale", "BF16", {kExperts, 2U * kExpertFf, kLatent / 128U}, l1_gu_scale_bytes});
                main_tensors.push_back({lp + "mlp.experts.down_proj_packed", "I32", {kExperts, kLatent, kExpertFf / 8U}, l1_dn_packed_bytes});
                main_tensors.push_back({lp + "mlp.experts.down_proj_scale", "BF16", {kExperts, kLatent, kExpertFf / 128U}, l1_dn_scale_bytes});
            } else {
                // Per-expert rank-2 layout.
                for (std::uint32_t e = 0; e < kExperts; ++e) {
                    const std::string ex = lp + "mlp.experts." + std::to_string(e) + ".";
                    for (const auto& [pname, er, ec] : std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 3>{
                             {{"gate_proj", kExpertFf, kLatent}, {"up_proj", kExpertFf, kLatent}, {"down_proj", kLatent, kExpertFf}}}) {
                        auto pk = make_packed(er, ec);
                        auto sc = make_scales_with_sub_fp16(er * (ec / 128U));
                        if (std::string_view(pname) == "gate_proj") {
                            l2_gate_packed[e] = pk;
                            l2_gate_scale[e] = sc;
                        }
                        main_tensors.push_back({ex + pname + ".weight_packed", "I32", {er, ec / 8U}, std::move(pk)});
                        main_tensors.push_back({ex + pname + ".weight_scale", "BF16", {er, ec / 128U}, std::move(sc)});
                        main_tensors.push_back({ex + pname + ".weight_shape", "I64", {2U}, encode_i64_pair(static_cast<std::int64_t>(er), static_cast<std::int64_t>(ec))});
                    }
                }
            }
        }
    }

    // Engram layers 1 and 2 (each with its own Engram table shard!).
    std::vector<std::int32_t> lookup_table(kVocab);
    for (std::uint32_t i = 0; i < kVocab; ++i) lookup_table[i] = static_cast<std::int32_t>(i % 47U);

    for (const auto& [layer, rows, target_vec] : std::array<std::tuple<std::uint32_t, std::uint64_t, std::vector<StTensor>*>, 2>{
             {{1U, 13U + 17U + 19U + 23U, &engram1_tensors},
              {2U, 29U + 31U + 37U + 41U, &engram2_tensors}}}) {
        const std::string ep = "model.layers." + std::to_string(layer) + ".engram_layer.";
        main_tensors.push_back({ep + "lookup_table", "I32", {kVocab}, encode_i32(lookup_table)});
        const auto table_vals = make_bf16_vec(static_cast<std::size_t>(rows) * kEngramDim, 0.5F);
        const auto table_bytes = encode_bf16(table_vals);
        if (layer == 1U) l1_engram_table_bytes = table_bytes;
        else l2_engram_table_bytes = table_bytes;
        target_vec->push_back({ep + "multi_head_embedding.embedding.weight", "BF16", {rows, kEngramDim}, table_bytes});

        const auto vp_w = make_bf16_vec(kHidden * kEngramIn, 0.25F);
        const auto vp_b = make_bf16_vec(kHidden, 0.2F);
        const auto pg = make_bf16_vec(kHidden, 1.0F);
        if (layer == 1U) { l1_val_proj_w = vp_w; l1_val_proj_b = vp_b; l1_pre_gamma = pg; }
        add_bf16(main_tensors, ep + "value_proj.weight", {kHidden, kEngramIn}, vp_w);
        add_bf16(main_tensors, ep + "value_proj.bias", {kHidden}, vp_b);
        add_bf16(main_tensors, ep + "unified_pre_gamma", {kHidden}, pg);

        for (std::uint32_t c = 0; c < 4U; ++c) {
            const auto kw = make_bf16_vec(kHidden * kEngramIn, 0.25F);
            const auto kb = make_bf16_vec(kHidden, 0.2F);
            const auto nk = make_bf16_vec(kHidden, 1.0F);
            const auto nq = make_bf16_vec(kHidden, 1.0F);
            const auto sc = make_bf16_vec(kHidden, 0.2F);
            if (layer == 1U) {
                l1_key_projs_w[c] = kw;
                l1_key_projs_b[c] = kb;
                l1_norm_k[c] = nk;
                l1_norm_q[c] = nq;
                l1_hc_scales[c] = sc;
            }
            add_bf16(main_tensors, ep + "key_projs." + std::to_string(c) + ".weight", {kHidden, kEngramIn}, kw);
            add_bf16(main_tensors, ep + "key_projs." + std::to_string(c) + ".bias", {kHidden}, kb);
            add_bf16(main_tensors, ep + "norm_key." + std::to_string(c) + ".weight", {kHidden}, nk);
            add_bf16(main_tensors, ep + "norm_query." + std::to_string(c) + ".weight", {kHidden}, nq);
            add_bf16(main_tensors, ep + "unified_per_hc_scales." + std::to_string(c), {kHidden}, sc);
        }
        for (std::uint32_t hd = 0; hd < 4U; ++hd) {
            const auto ln = make_bf16_vec(kEngramDim, 1.0F);
            if (layer == 1U) l1_lookup_norms[hd] = ln;
            add_bf16(main_tensors, ep + "lookup_per_head_norms." + std::to_string(hd) + ".weight", {kEngramDim}, ln);
        }
    }

    // Write 3 shards + model.safetensors.index.json.
    const std::string s0 = "model-00001-of-00003.safetensors";
    const std::string s1 = "model-00002-of-00003.safetensors";
    const std::string s2 = "model-00003-of-00003.safetensors";
    write_safetensors_file(tmp.path / s0, main_tensors);
    write_safetensors_file(tmp.path / s1, engram1_tensors);
    write_safetensors_file(tmp.path / s2, engram2_tensors);

    std::uint64_t total_tensor_bytes = 0U;
    std::string wm_json;
    bool first_wm = true;
    const auto emit_wm = [&](const std::vector<StTensor>& ts, const std::string& shard) {
        for (const auto& t : ts) {
            if (!first_wm) wm_json += ",";
            first_wm = false;
            wm_json += "\"" + t.name + "\":\"" + shard + "\"";
            total_tensor_bytes += t.bytes.size();
        }
    };
    emit_wm(main_tensors, s0);
    emit_wm(engram1_tensors, s1);
    emit_wm(engram2_tensors, s2);
    const std::string index_json = "{\"metadata\":{\"total_size\":" + std::to_string(total_tensor_bytes) +
                                   "},\"weight_map\":{" + wm_json + "}}";
    write_text(tmp.path / "model.safetensors.index.json", index_json);

    // 3. Open via open_hy4_tensor_source() and verify everything!
    const std::array<fs::path, 1> dir_parts{tmp.path};
    const auto src = hy4::open_hy4_tensor_source(dir_parts);
    PRC_CHECK(src->kind() == hy4::TensorSourceKind::pack_checkpoint, "expected pack_checkpoint kind");
    PRC_CHECK(src->identity_tag() == "pack-int4-g128+q8_0-linears-v1", "unexpected identity_tag: %s",
              src->identity_tag().c_str());
    PRC_CHECK(src->config().layers == 3U && src->config().hidden == kHidden && src->config().engram_layers == (std::vector<std::uint32_t>{1U, 2U}),
              "parsed HF config mismatch");

    // 3a. Verify streaming chunk bound + bit-exact native 68 B/group decode on Layer 1 fused gate_up/down (including 1.4e-8 scales!).
    const std::size_t exp_bytes = kExpertFf * g128::row_block_bytes(kLatent);
    for (const auto& [tname, half] : std::array<std::pair<const char*, std::size_t>, 2>{
             {{"blk.1.ffn_gate_exps.weight", 0U}, {"blk.1.ffn_up_exps.weight", kExpertFf}}}) {
        const auto* desc = src->find(tname);
        PRC_CHECK(desc != nullptr && desc->encoding == hy4::TensorEncoding::int4_g128 &&
                  desc->ggml_type == hy4::kTensorTypeInt4G128 && desc->byte_size == kExperts * exp_bytes,
                  "bad expert descriptor for %s", tname);
        std::vector<std::uint8_t> streamed(static_cast<std::size_t>(desc->byte_size));
        std::size_t chunks = 0U, max_chunk = 0U;
        src->stream_tensor(tname, [&](std::uint64_t off, std::span<const std::uint8_t> chunk) {
            ++chunks;
            max_chunk = std::max(max_chunk, chunk.size());
            std::memcpy(streamed.data() + off, chunk.data(), chunk.size());
        });
        PRC_CHECK(chunks == kExperts && max_chunk == exp_bytes,
                  "expert stream must emit 1 expert per chunk (got %zu chunks, max %zu vs %zu)", chunks, max_chunk, exp_bytes);

        const std::size_t code_row_b = (kLatent / 8U) * 4U;
        const std::size_t scale_row_b = (kLatent / 128U) * 2U;
        std::vector<float> from_blocks(kLatent), from_wire(kLatent);
        for (std::size_t e = 0; e < kExperts; ++e) {
            for (std::size_t r = 0; r < kExpertFf; ++r) {
                const std::size_t src_row = e * (2U * kExpertFf) + half + r;
                PRC_CHECK(g128::unpack_wire_row(
                              std::span<const std::uint8_t>(l1_gu_packed_bytes.data() + src_row * code_row_b, code_row_b),
                              std::span<const std::uint8_t>(l1_gu_scale_bytes.data() + src_row * scale_row_b, scale_row_b),
                              g128::ScaleDtype::bf16, kLatent, from_wire),
                          "wire unpack");
                PRC_CHECK(g128::decode_row_blocks(
                              std::span<const std::uint8_t>(streamed.data() + (e * kExpertFf + r) * g128::row_block_bytes(kLatent),
                                                            g128::row_block_bytes(kLatent)),
                              kLatent, from_blocks),
                          "68B row block decode");
                for (std::size_t c = 0; c < kLatent; ++c) {
                    PRC_CHECK(same_bits(from_blocks[c], from_wire[c]),
                              "%s bit mismatch at e=%zu r=%zu c=%zu", tname, e, r, c);
                }
            }
        }
    }

    // 3b. Verify Layer 2 per-expert INT4 g128 streaming into native 68 B/group blocks!
    {
        const auto streamed = src->read_tensor("blk.2.ffn_gate_exps.weight");
        const std::size_t code_row_b = (kLatent / 8U) * 4U;
        const std::size_t scale_row_b = (kLatent / 128U) * 2U;
        std::vector<float> from_blocks(kLatent), from_wire(kLatent);
        for (std::size_t e = 0; e < kExperts; ++e) {
            for (std::size_t r = 0; r < kExpertFf; ++r) {
                PRC_CHECK(g128::unpack_wire_row(
                              std::span<const std::uint8_t>(l2_gate_packed[e].data() + r * code_row_b, code_row_b),
                              std::span<const std::uint8_t>(l2_gate_scale[e].data() + r * scale_row_b, scale_row_b),
                              g128::ScaleDtype::bf16, kLatent, from_wire),
                          "L2 wire unpack");
                PRC_CHECK(g128::decode_row_blocks(
                              std::span<const std::uint8_t>(streamed.data() + (e * kExpertFf + r) * g128::row_block_bytes(kLatent),
                                                            g128::row_block_bytes(kLatent)),
                              kLatent, from_blocks),
                          "L2 68B decode");
                for (std::size_t c = 0; c < kLatent; ++c) {
                    PRC_CHECK(same_bits(from_blocks[c], from_wire[c]), "L2 per-expert mismatch");
                }
            }
        }
    }

    // 3c. Verify kv_b_proj split + K per-head transpose (matching hy4_dfly_pack.cpp:101-112).
    {
        const auto kb_q8 = src->read_tensor("blk.1.attn_k_b.weight");
        const auto vb_q8 = src->read_tensor("blk.1.attn_v_b.weight");
        const auto kb = decode_q8_matrix(kb_q8, kSwaHeads * kKvLora, kNope);
        const auto vb = decode_q8_matrix(vb_q8, kSwaHeads * kVHead, kKvLora);
        float max_k_err = 0.0F, max_v_err = 0.0F;
        for (std::size_t hd = 0; hd < kSwaHeads; ++hd) {
            const float* src_hd = l1_kvb_ref.data() + hd * (kNope + kVHead) * kKvLora;
            for (std::size_t j = 0; j < kKvLora; ++j) {
                for (std::size_t n = 0; n < kNope; ++n) {
                    const float want = src_hd[n * kKvLora + j];
                    const float got = kb[(hd * kKvLora + j) * kNope + n];
                    max_k_err = std::max(max_k_err, std::fabs(got - want));
                }
            }
            for (std::size_t e = 0; e < kVHead; ++e) {
                for (std::size_t j = 0; j < kKvLora; ++j) {
                    const float want = src_hd[(kNope + e) * kKvLora + j];
                    const float got = vb[(hd * kVHead + e) * kKvLora + j];
                    max_v_err = std::max(max_v_err, std::fabs(got - want));
                }
            }
        }
        PRC_CHECK(max_k_err < 0.01F && max_v_err < 0.01F,
                  "kv_b split/transpose error too large: max_k=%.6f max_v=%.6f", max_k_err, max_v_err);
    }

    // 3d. Verify FP8 128x128 -> Q8_0 transcode on Layer 1 q_b_proj.
    {
        const auto qb_q8 = src->read_tensor("blk.1.attn_q_b.weight");
        const auto qb = decode_q8_matrix(qb_q8, kSwaHeads * (kNope + kRope), kQLora);
        float max_err = 0.0F;
        for (std::size_t i = 0; i < qb.size(); ++i) max_err = std::max(max_err, std::fabs(qb[i] - l1_fp8_qb_ref[i]));
        PRC_CHECK(max_err < 0.01F, "FP8->Q8_0 max_err=%.6f", max_err);
    }

    // 3e. Verify Engram concat / fold / stack transforms on Layer 1.
    {
        // engram_kv_b: keys 0..3 then value
        const auto kvb = decode_f32_vec(src->read_tensor("blk.1.engram_kv_b.weight"));
        PRC_CHECK(kvb.size() == 5U * kHidden, "engram_kv_b size");
        for (std::size_t c = 0; c < 4U; ++c) {
            for (std::size_t i = 0; i < kHidden; ++i)
                PRC_CHECK(same_bits(kvb[c * kHidden + i], l1_key_projs_b[c][i]), "engram_kv_b key %zu mismatch", c);
        }
        for (std::size_t i = 0; i < kHidden; ++i)
            PRC_CHECK(same_bits(kvb[4U * kHidden + i], l1_val_proj_b[i]), "engram_kv_b value mismatch");

        // engram_kv: Q8_0 rows [key0, key1, key2, key3, value]
        const auto kv = decode_q8_matrix(src->read_tensor("blk.1.engram_kv.weight"), 5U * kHidden, kEngramIn);
        float max_kv_err = 0.0F;
        for (std::size_t b = 0; b < 5U; ++b) {
            const auto& ref = (b < 4U) ? l1_key_projs_w[b] : l1_val_proj_w;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                max_kv_err = std::max(max_kv_err, std::fabs(kv[b * kHidden * kEngramIn + i] - ref[i]));
            }
        }
        PRC_CHECK(max_kv_err < 0.01F, "engram_kv concat error=%.6f", max_kv_err);

        // engram_gate: folded norm_key[c][i] * norm_query[c][i]
        const auto gate = decode_f32_vec(src->read_tensor("blk.1.engram_gate.weight"));
        PRC_CHECK(gate.size() == 4U * kHidden, "engram_gate size");
        for (std::size_t c = 0; c < 4U; ++c) {
            for (std::size_t i = 0; i < kHidden; ++i) {
                PRC_CHECK(same_bits(gate[c * kHidden + i], l1_norm_k[c][i] * l1_norm_q[c][i]),
                          "engram_gate fold mismatch at c=%zu i=%zu", c, i);
            }
        }

        // engram_hc_scale: stacked unified_per_hc_scales[0..3]
        const auto hc_sc = decode_f32_vec(src->read_tensor("blk.1.engram_hc_scale.weight"));
        for (std::size_t c = 0; c < 4U; ++c) {
            for (std::size_t i = 0; i < kHidden; ++i)
                PRC_CHECK(same_bits(hc_sc[c * kHidden + i], l1_hc_scales[c][i]), "engram_hc_scale stack mismatch");
        }

        // engram_lookup_norm: stacked lookup_per_head_norms[0..3]
        const auto ln = decode_f32_vec(src->read_tensor("blk.1.engram_lookup_norm.weight"));
        for (std::size_t hd = 0; hd < 4U; ++hd) {
            for (std::size_t i = 0; i < kEngramDim; ++i)
                PRC_CHECK(same_bits(ln[hd * kEngramDim + i], l1_lookup_norms[hd][i]), "engram_lookup_norm stack mismatch");
        }

        // engram_pre_gamma
        const auto pg = decode_f32_vec(src->read_tensor("blk.1.engram_pre_gamma.weight"));
        for (std::size_t i = 0; i < kHidden; ++i)
            PRC_CHECK(same_bits(pg[i], l1_pre_gamma[i]), "engram_pre_gamma mismatch");
    }

    // 3f. Verify multi-file BF16 Engram tables via RowReader!
    {
        const auto& et = src->engram_tables();
        PRC_CHECK(et.tables.size() == 2U, "expected 2 engram tables");
        PRC_CHECK(et.row_format.elements == kEngramDim && et.row_format.scale == strix::engram::RowScale::bf16,
                  "expected BF16 engram row format");
        strix::engram::RowReader reader(et.tables, {.row_bytes = et.row_format.bytes(), .threads = 2U, .direct_io = false});
        std::vector<strix::engram::RowRequest> reqs{{0U, 7U}, {1U, 11U}};
        std::vector<std::uint8_t> got(reqs.size() * et.row_format.bytes());
        reader.read(reqs, got);
        const std::size_t rb = et.row_format.bytes();
        PRC_CHECK(std::memcmp(got.data(), l1_engram_table_bytes.data() + 7U * rb, rb) == 0, "engram table 0 row 7 mismatch");
        PRC_CHECK(std::memcmp(got.data() + rb, l2_engram_table_bytes.data() + 11U * rb, rb) == 0, "engram table 1 row 11 mismatch");
    }

    // 3g. Verify HF checkpoint asset helpers (config, generation_config, chat_template).
    {
        const auto assets = hy4::load_hf_checkpoint_assets(tmp.path);
        PRC_CHECK(assets.context_length == 32768ULL && assets.eos_token_id == 120025U &&
                  assets.chat_dialect.suffix == ":opensource" &&
                  assets.chat_dialect.efforts == (std::vector<std::string>{"no_think", "high"}) &&
                  assets.has_generation_config && assets.temperature && std::fabs(*assets.temperature - 0.9) < 1e-6,
                  "HF checkpoint assets mismatch");
    }

    // 3h. Verify P1-1 content hashing & size accounting on HF dir vs index.json vs shard mutation.
    {
        const std::array<fs::path, 1> idx_parts{tmp.path / "model.safetensors.index.json"};
        const auto dir_files = hy4::hy4_model_content_files(dir_parts);
        const auto idx_files = hy4::hy4_model_content_files(idx_parts);
        PRC_CHECK(dir_files.size() == 5U && idx_files.size() == 5U, "expected config + index + 3 shards (got %zu)", dir_files.size());
        for (std::size_t i = 0; i < dir_files.size(); ++i) {
            PRC_CHECK(dir_files[i].logical_name == idx_files[i].logical_name && dir_files[i].path == idx_files[i].path,
                      "dir vs index.json file list mismatch at %zu", i);
        }
        const auto expected_bytes = fs::file_size(tmp.path / "config.json") +
                                    fs::file_size(tmp.path / "model.safetensors.index.json") +
                                    fs::file_size(tmp.path / s0) + fs::file_size(tmp.path / s1) + fs::file_size(tmp.path / s2);
        PRC_CHECK(hy4::hy4_model_content_bytes(dir_parts) == expected_bytes &&
                  hy4::hy4_model_content_bytes(idx_parts) == expected_bytes,
                  "HF content byte sum mismatch");
        const auto id_dir = strix::build_model_content_identity(dir_files);
        const auto id_idx = strix::build_model_content_identity(idx_files);
        PRC_CHECK(id_dir == id_idx, "dir and index.json must produce identical model_sha256");

        // Mutating 1 byte of shard s1 (leaving model.safetensors.index.json untouched) MUST change model_sha256!
        {
            std::vector<std::uint8_t> s1_bytes = read_file_slice(tmp.path / s1, 0U, fs::file_size(tmp.path / s1));
            PRC_CHECK(!s1_bytes.empty(), "empty shard s1");
            s1_bytes.back() ^= 0x01U;
            write_bytes(tmp.path / s1, s1_bytes);
            const auto id_mutated = strix::build_model_content_identity(hy4::hy4_model_content_files(idx_parts));
            PRC_CHECK(!(id_mutated == id_idx), "shard mutation must change index.json content identity");
            s1_bytes.back() ^= 0x01U;
            write_bytes(tmp.path / s1, s1_bytes);
        }

        // Single safetensors shard path works and includes sibling config.json.
        const std::array<fs::path, 1> single_shard{tmp.path / s0};
        const auto single_files = hy4::hy4_model_content_files(single_shard);
        PRC_CHECK(single_files.size() == 2U, "single shard should include config.json + shard");

        // Path traversal in weight_map must be rejected.
        ScopedTempDir bad_tmp("bad_manifest");
        write_text(bad_tmp.path / "model.safetensors.index.json",
                   R"json({"weight_map":{"w":"../escape.safetensors"}})json");
        bool threw = false;
        try { (void)hy4::hy4_model_content_files(std::array<fs::path, 1>{bad_tmp.path}); }
        catch (const std::exception&) { threw = true; }
        PRC_CHECK(threw, "path traversal in weight_map must fail");
    }

    // 3i. Verify P1-2: num_nextn_predict_layers > 0 in HF config.json is clamped to 0 until NextN cataloging exists.
    {
        std::string nextn_cfg = config_json;
        const auto pos = nextn_cfg.find("\"num_nextn_predict_layers\": 0");
        PRC_CHECK(pos != std::string::npos, "missing num_nextn_predict_layers token");
        nextn_cfg.replace(pos, std::strlen("\"num_nextn_predict_layers\": 0"), "\"num_nextn_predict_layers\": 1");
        write_text(tmp.path / "config.json", nextn_cfg);
        const auto assets_nextn = hy4::load_hf_checkpoint_assets(tmp.path);
        PRC_CHECK(assets_nextn.num_nextn_predict_layers == 0U,
                  "HF assets must clamp num_nextn_predict_layers to 0");
        const auto src_nextn = hy4::open_hy4_tensor_source(dir_parts);
        PRC_CHECK(src_nextn->config().nextn == 0U,
                  "PackTensorSource must clamp config().nextn to 0");
        write_text(tmp.path / "config.json", config_json);
    }

    std::printf("[PASS] test_pack_checkpoint_streaming_and_transforms\n");
}

// ---- Test 4b: P2-3 validation & FP8 128x128 kv_b_proj / engram_kv + expert bank error handling ----
void test_pack_checkpoint_validation_and_fp8_kv_engram() {
    ScopedTempDir tmp("pack_p23");

    constexpr std::uint32_t kHidden = 128U;
    constexpr std::uint32_t kVocab = 64U;
    constexpr std::uint32_t kHeads = 2U;
    constexpr std::uint32_t kQLora = 64U;
    constexpr std::uint32_t kKvLora = 64U;
    constexpr std::uint32_t kNope = 32U;
    constexpr std::uint32_t kRope = 32U;
    constexpr std::uint32_t kVHead = 32U;
    constexpr std::uint32_t kExperts = 3U;
    constexpr std::uint32_t kLatent = 128U;
    constexpr std::uint32_t kExpertFf = 128U;
    constexpr std::uint32_t kEngramDim = 16U;
    constexpr std::uint32_t kEngramIn = 4U * kEngramDim;

    // Config WITHOUT quantization_config (tests PackMatrixSource::bind FP8 fallback + all-expert validation).
    const std::string cfg_no_q = R"json({
      "model_type": "hy_v4_flash",
      "text_config": {
        "model_type": "hy_v4_flash",
        "hidden_size": 128,
        "vocab_size": 64,
        "num_hidden_layers": 1,
        "first_k_dense_replace": 0,
        "num_attention_heads": 2,
        "swa_num_attention_heads": 2,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "intermediate_size": 128,
        "n_routed_experts": 3,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "routed_expert_hidden_size": 128,
        "routed_scaling_factor": 1.0,
        "swiglu_limit": 10.0,
        "hc_mult": 4,
        "index_n_heads": 2,
        "index_head_dim": 32,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 4,
        "sliding_window": 16,
        "max_position_embeddings": 4096,
        "engram_seed": 0,
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 32,
        "engram_layer_ids": [1],
        "engram_layer_head_vocab_sizes": { "1": [[5, 7], [11, 13]] },
        "layer_types": ["sliding_attention"],
        "mlp_layer_types": ["sparse"],
        "rope_parameters": {
          "deepseek_sparse_attention": {"rope_theta": 10000000},
          "sliding_attention": {"rope_theta": 10000}
        }
      }
    })json";

    std::uint32_t rng = 98765U;
    const auto next_f = [&](float scale) {
        rng = rng * 1664525U + 1013904223U;
        const float u = static_cast<float>(rng >> 8U) / static_cast<float>(1U << 24U);
        return sf::bf16_round((u * 2.0F - 1.0F) * scale);
    };
    const auto make_vec = [&](std::size_t n, float scale) {
        std::vector<float> v(n);
        for (auto& x : v) x = next_f(scale);
        return v;
    };
    const auto make_fp8_pair = [&](std::vector<StTensor>& dst, const std::string& mod,
                                   std::uint64_t rows, std::uint64_t cols, std::vector<float>& ref_out) {
        const std::uint64_t sr = (rows + 127U) / 128U;
        const std::uint64_t sc = (cols + 127U) / 128U;
        std::vector<std::uint8_t> codes(rows * cols);
        std::vector<float> scales(sr * sc);
        for (auto& s : scales) s = sf::bf16_round(0.03F + std::fabs(next_f(0.04F)));
        ref_out.resize(rows * cols);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const std::uint8_t code = sf::e4m3_encode(next_f(1.5F));
                codes[r * cols + c] = code;
                ref_out[r * cols + c] = sf::e4m3(code) * scales[(r / 128U) * sc + (c / 128U)];
            }
        }
        dst.push_back({mod + ".weight", "F8_E4M3", {rows, cols}, std::move(codes)});
        dst.push_back({mod + ".weight_scale_inv", "BF16", {sr, sc}, encode_bf16(scales)});
    };
    const auto make_packed = [&](std::size_t rows, std::size_t cols) {
        std::vector<std::uint8_t> out(rows * (cols / 8U) * 4U, 0x88U);
        return out;
    };
    const auto make_scales = [&](std::size_t count) {
        std::vector<float> s(count, 0.01F);
        return encode_bf16(s);
    };

    const auto build_base_tensors = [&](std::vector<float>& kvb_fp8_ref, std::vector<float>& eng_k0_fp8_ref,
                                        std::vector<float>& eng_v_fp8_ref) {
        std::vector<StTensor> ts;
        const auto add_bf16 = [&](std::string name, std::vector<std::uint64_t> shape, std::span<const float> v) {
            ts.push_back({std::move(name), "BF16", std::move(shape), encode_bf16(v)});
        };
        const auto add_f32 = [&](std::string name, std::vector<std::uint64_t> shape, std::span<const float> v) {
            ts.push_back({std::move(name), "F32", std::move(shape), encode_f32(v)});
        };
        add_bf16("model.embed_tokens.weight", {kVocab, kHidden}, make_vec(kVocab * kHidden, 0.5F));
        add_bf16("lm_head.weight", {kVocab, kHidden}, make_vec(kVocab * kHidden, 0.5F));
        add_bf16("model.norm.weight", {kHidden}, make_vec(kHidden, 1.0F));
        add_f32("model.hc_head.hc_head_fn", {4U, 4U * kHidden}, make_vec(16U * kHidden, 0.1F));
        add_f32("model.hc_head.hc_head_base", {4U}, make_vec(4U, 0.5F));
        add_f32("model.hc_head.hc_head_scale", {1U}, std::array<float, 1>{0.25F});

        const std::string lp = "model.layers.0.";
        add_bf16(lp + "input_layernorm.weight", {kHidden}, make_vec(kHidden, 1.0F));
        add_bf16(lp + "post_attention_layernorm.weight", {kHidden}, make_vec(kHidden, 1.0F));
        add_bf16(lp + "self_attn.q_a_layernorm.weight", {kQLora}, make_vec(kQLora, 1.0F));
        add_bf16(lp + "self_attn.kv_a_layernorm.weight", {kKvLora}, make_vec(kKvLora, 1.0F));
        add_bf16(lp + "self_attn.post_proj_norm.weight", {kHidden}, make_vec(kHidden, 1.0F));
        add_bf16(lp + "mlp.combine_output_norm.weight", {kHidden}, make_vec(kHidden, 1.0F));
        add_f32(lp + "self_attn.learnable_sink_param", {kHeads}, make_vec(kHeads, 1.0F));
        for (const char* hc : {"hc_attn_layer", "hc_mlp_layer"}) {
            add_f32(lp + hc + ".hc_pre.hc_fn", {8U, 4U * kHidden}, make_vec(32U * kHidden, 0.1F));
            add_f32(lp + hc + ".hc_pre.hc_base", {8U}, make_vec(8U, 0.5F));
            add_f32(lp + hc + ".hc_pre.hc_scale", {2U}, make_vec(2U, 0.5F));
        }
        add_bf16(lp + "self_attn.q_a_proj.weight", {kQLora, kHidden}, make_vec(kQLora * kHidden, 0.3F));
        add_bf16(lp + "self_attn.kv_a_proj_with_mqa.weight", {kKvLora + kRope, kHidden}, make_vec((kKvLora + kRope) * kHidden, 0.3F));
        add_bf16(lp + "self_attn.q_b_proj.weight", {kHeads * (kNope + kRope), kQLora}, make_vec(kHeads * (kNope + kRope) * kQLora, 0.3F));
        add_bf16(lp + "self_attn.linear_gate.weight", {kHeads * kVHead, kHidden}, make_vec(kHeads * kVHead * kHidden, 0.3F));
        add_bf16(lp + "self_attn.o_proj.weight", {kHidden, kHeads * kVHead}, make_vec(kHidden * kHeads * kVHead, 0.3F));
        // FP8 128x128 kv_b_proj!
        make_fp8_pair(ts, lp + "self_attn.kv_b_proj", kHeads * (kNope + kVHead), kKvLora, kvb_fp8_ref);

        add_bf16(lp + "mlp.gate.weight", {kExperts, kHidden}, make_vec(kExperts * kHidden, 0.2F));
        add_f32(lp + "mlp.gate.e_score_correction_bias", {kExperts}, make_vec(kExperts, 0.1F));
        add_bf16(lp + "mlp.routed_expert_down_proj.weight", {kLatent, kHidden}, make_vec(kLatent * kHidden, 0.2F));
        add_bf16(lp + "mlp.routed_expert_up_proj.weight", {kHidden, kLatent}, make_vec(kHidden * kLatent, 0.2F));
        add_bf16(lp + "mlp.shared_experts.gate_proj.weight", {kExpertFf, kHidden}, make_vec(kExpertFf * kHidden, 0.2F));
        add_bf16(lp + "mlp.shared_experts.up_proj.weight", {kExpertFf, kHidden}, make_vec(kExpertFf * kHidden, 0.2F));
        add_bf16(lp + "mlp.shared_experts.down_proj.weight", {kHidden, kExpertFf}, make_vec(kHidden * kExpertFf, 0.2F));

        const std::string ep = lp + "engram_layer.";
        std::vector<std::int32_t> lt(kVocab, 0);
        ts.push_back({ep + "lookup_table", "I32", {kVocab}, encode_i32(lt)});
        ts.push_back({ep + "multi_head_embedding.embedding.weight", "BF16", {36U, kEngramDim},
                      encode_bf16(make_vec(36U * kEngramDim, 0.5F))});
        // FP8 128x128 on engram key_projs.0 and value_proj, BF16 on key_projs.1..3!
        make_fp8_pair(ts, ep + "key_projs.0", kHidden, kEngramIn, eng_k0_fp8_ref);
        make_fp8_pair(ts, ep + "value_proj", kHidden, kEngramIn, eng_v_fp8_ref);
        add_bf16(ep + "value_proj.bias", {kHidden}, make_vec(kHidden, 0.1F));
        add_bf16(ep + "unified_pre_gamma", {kHidden}, make_vec(kHidden, 1.0F));
        for (std::uint32_t c = 0; c < 4U; ++c) {
            if (c > 0U) add_bf16(ep + "key_projs." + std::to_string(c) + ".weight", {kHidden, kEngramIn}, make_vec(kHidden * kEngramIn, 0.2F));
            add_bf16(ep + "key_projs." + std::to_string(c) + ".bias", {kHidden}, make_vec(kHidden, 0.1F));
            add_bf16(ep + "norm_key." + std::to_string(c) + ".weight", {kHidden}, make_vec(kHidden, 1.0F));
            add_bf16(ep + "norm_query." + std::to_string(c) + ".weight", {kHidden}, make_vec(kHidden, 1.0F));
            add_bf16(ep + "unified_per_hc_scales." + std::to_string(c), {kHidden}, make_vec(kHidden, 0.2F));
            add_bf16(ep + "lookup_per_head_norms." + std::to_string(c) + ".weight", {kEngramDim}, make_vec(kEngramDim, 1.0F));
        }
        return ts;
    };

    const auto write_single = [&](const fs::path& dir, const std::vector<StTensor>& ts) {
        fs::create_directories(dir);
        write_text(dir / "config.json", cfg_no_q);
        write_safetensors_file(dir / "model.safetensors", ts);
        return dir / "model.safetensors";
    };

    // Case 1: Valid checkpoint with FP8 128x128 kv_b_proj + FP8 128x128 engram_kv + per-expert 0..2.
    {
        std::vector<float> kvb_ref, eng_k0_ref, eng_v_ref;
        auto ts = build_base_tensors(kvb_ref, eng_k0_ref, eng_v_ref);
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            const std::string ex = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
            for (const auto& [pname, er, ec] : std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 3>{
                     {{"gate_proj", kExpertFf, kLatent}, {"up_proj", kExpertFf, kLatent}, {"down_proj", kLatent, kExpertFf}}}) {
                ts.push_back({ex + pname + ".weight_packed", "I32", {er, ec / 8U}, make_packed(er, ec)});
                ts.push_back({ex + pname + ".weight_scale", "BF16", {er, ec / 128U}, make_scales(er * (ec / 128U))});
            }
        }
        const auto shard = write_single(tmp.path / "fp8_ok", ts);
        const auto src = hy4::open_hy4_tensor_source(std::array<fs::path, 1>{shard});

        // Verify FP8 kv_b_proj K transpose and V slice match ground truth within Q8_0 tolerance.
        const auto kb = decode_q8_matrix(src->read_tensor("blk.0.attn_k_b.weight"), kHeads * kKvLora, kNope);
        const auto vb = decode_q8_matrix(src->read_tensor("blk.0.attn_v_b.weight"), kHeads * kVHead, kKvLora);
        float max_k = 0.0F, max_v = 0.0F;
        for (std::size_t hd = 0; hd < kHeads; ++hd) {
            const float* base = kvb_ref.data() + hd * (kNope + kVHead) * kKvLora;
            for (std::size_t j = 0; j < kKvLora; ++j)
                for (std::size_t n = 0; n < kNope; ++n)
                    max_k = std::max(max_k, std::fabs(kb[(hd * kKvLora + j) * kNope + n] - base[n * kKvLora + j]));
            for (std::size_t v = 0; v < kVHead; ++v)
                for (std::size_t j = 0; j < kKvLora; ++j)
                    max_v = std::max(max_v, std::fabs(vb[(hd * kVHead + v) * kKvLora + j] - base[(kNope + v) * kKvLora + j]));
        }
        PRC_CHECK(max_k < 0.01F && max_v < 0.01F, "FP8 kv_b_proj decode error too large: k=%.6f v=%.6f", max_k, max_v);

        // Verify FP8 engram_kv (block 0 = key_projs.0, block 4 = value_proj) matches ground truth!
        const auto ekv = decode_q8_matrix(src->read_tensor("blk.0.engram_kv.weight"), 5U * kHidden, kEngramIn);
        float max_e0 = 0.0F, max_ev = 0.0F;
        for (std::size_t i = 0; i < eng_k0_ref.size(); ++i) {
            max_e0 = std::max(max_e0, std::fabs(ekv[i] - eng_k0_ref[i]));
            max_ev = std::max(max_ev, std::fabs(ekv[4U * kHidden * kEngramIn + i] - eng_v_ref[i]));
        }
        PRC_CHECK(max_e0 < 0.01F && max_ev < 0.01F, "FP8 engram_kv decode error too large: k0=%.6f v=%.6f", max_e0, max_ev);
    }

    // Case 2: Half-present fused expert bank (gate_up_proj_packed without down_proj_packed) throws explicitly.
    {
        std::vector<float> a, b, c;
        auto ts = build_base_tensors(a, b, c);
        ts.push_back({"model.layers.0.mlp.experts.gate_up_proj_packed", "I32",
                      {kExperts, 2U * kExpertFf, kLatent / 8U}, make_packed(kExperts * 2U * kExpertFf, kLatent)});
        ts.push_back({"model.layers.0.mlp.experts.gate_up_proj_scale", "BF16",
                      {kExperts, 2U * kExpertFf, kLatent / 128U}, make_scales(kExperts * 2U * kExpertFf * (kLatent / 128U))});
        const auto shard = write_single(tmp.path / "half_fused", ts);
        std::string msg;
        try { (void)hy4::open_hy4_tensor_source(std::array<fs::path, 1>{shard}); }
        catch (const std::exception& e) { msg = e.what(); }
        PRC_CHECK(msg.find("incomplete fused expert bank") != std::string::npos,
                  "expected incomplete fused expert bank error, got: %s", msg.c_str());
    }

    // Case 3: Missing expert e = 2 when !has_quantization_config fails at catalog time (not just expert 0).
    {
        std::vector<float> a, b, c;
        auto ts = build_base_tensors(a, b, c);
        for (std::uint32_t e = 0; e < kExperts - 1U; ++e) {
            const std::string ex = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
            for (const auto& [pname, er, ec] : std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 3>{
                     {{"gate_proj", kExpertFf, kLatent}, {"up_proj", kExpertFf, kLatent}, {"down_proj", kLatent, kExpertFf}}}) {
                ts.push_back({ex + pname + ".weight_packed", "I32", {er, ec / 8U}, make_packed(er, ec)});
                ts.push_back({ex + pname + ".weight_scale", "BF16", {er, ec / 128U}, make_scales(er * (ec / 128U))});
            }
        }
        const auto shard = write_single(tmp.path / "missing_expert2", ts);
        bool threw = false;
        try { (void)hy4::open_hy4_tensor_source(std::array<fs::path, 1>{shard}); }
        catch (const std::exception&) { threw = true; }
        PRC_CHECK(threw, "missing expert 2 without quantization_config must fail at catalog time");
    }

    // Case 4: Unsupported dtype (I32) on engram_kv fails at catalog time (not mid-stream).
    {
        std::vector<float> a, b, c;
        auto ts = build_base_tensors(a, b, c);
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            const std::string ex = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
            for (const auto& [pname, er, ec] : std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 3>{
                     {{"gate_proj", kExpertFf, kLatent}, {"up_proj", kExpertFf, kLatent}, {"down_proj", kLatent, kExpertFf}}}) {
                ts.push_back({ex + pname + ".weight_packed", "I32", {er, ec / 8U}, make_packed(er, ec)});
                ts.push_back({ex + pname + ".weight_scale", "BF16", {er, ec / 128U}, make_scales(er * (ec / 128U))});
            }
        }
        for (auto& t : ts) {
            if (t.name == "model.layers.0.engram_layer.key_projs.1.weight") {
                t.dtype = "I32";
                t.bytes.assign(kHidden * kEngramIn * 4U, 0U);
            }
        }
        const auto shard = write_single(tmp.path / "bad_engram_dtype", ts);
        bool threw = false;
        try { (void)hy4::open_hy4_tensor_source(std::array<fs::path, 1>{shard}); }
        catch (const std::exception&) { threw = true; }
        PRC_CHECK(threw, "unsupported I32 dtype on engram_kv must fail at catalog time");
    }

    std::printf("[PASS] test_pack_checkpoint_validation_and_fp8_kv_engram\n");
}

// ---- Test 5: Read-only smoke test against real D:\models\hy4.1-flash-int4 ----
void test_real_hy41_int4_smoke(const fs::path& model_dir) {
    std::printf("[INFO] Running read-only smoke test on %s ...\n", model_dir.string().c_str());

    // 1. HF checkpoint assets & tokenizer (read-only).
    const auto assets = hy4::load_hf_checkpoint_assets(model_dir);
    PRC_CHECK(assets.model_config.num_hidden_layers == 42U, "real layers=%u", assets.model_config.num_hidden_layers);
    PRC_CHECK(assets.model_config.hidden_size == 3072U, "real hidden=%u", assets.model_config.hidden_size);
    PRC_CHECK(assets.model_config.vocab_size == 120832U, "real vocab=%u", assets.model_config.vocab_size);
    PRC_CHECK(assets.eos_token_id == 120025U, "real eos=%u", assets.eos_token_id);
    PRC_CHECK(assets.chat_dialect.suffix == ":opensource", "real dialect suffix=%s", assets.chat_dialect.suffix.c_str());
    PRC_CHECK(assets.chat_dialect.efforts == (std::vector<std::string>{"no_think", "high"}), "real dialect efforts");

    const auto tok = hy4::load_hy4_tokenizer(model_dir);
    PRC_CHECK(tok->vocab_size() == 120832U, "real tokenizer vocab=%zu", tok->vocab_size());
    PRC_CHECK(tok->eos_token() == 120025U, "real tokenizer eos=%u", tok->eos_token());
    // Golden IDs from tests/hy4_tokenizer_tests.cpp!
    PRC_CHECK(tok->encode("The world is 12", true) == (std::vector<std::uint32_t>{802, 3048, 341, 220, 757}),
              "real tokenizer encode('The world is 12') mismatch");
    PRC_CHECK(tok->encode("<think:opensource>The</think:opensource>", true) == (std::vector<std::uint32_t>{120029, 802, 120030}),
              "real tokenizer special tokens mismatch");

    // 2. Open PackTensorSource (header-only index of 132 shards; zero resident bank allocation!).
    const std::array<fs::path, 1> dir_parts{model_dir};
    const auto src = hy4::open_hy4_tensor_source(dir_parts);
    PRC_CHECK(src->kind() == hy4::TensorSourceKind::pack_checkpoint, "real source kind");
    PRC_CHECK(src->identity_tag() == "pack-int4-g128+q8_0-linears-v1", "real identity_tag");
    const auto& c = src->config();
    PRC_CHECK(c.layers == 42U && c.experts == 512U && c.engram_layers == (std::vector<std::uint32_t>{1U, 11U, 21U, 31U}),
              "real config geometry mismatch");
    PRC_CHECK(c.token_map.size() == 120818U, "real lookup_table len=%zu", c.token_map.size());
    const std::vector<std::int64_t> expected_mult{
        81853575799317LL, 39690085502883LL, 24229915018165LL,
        19457948045719LL, 44729556510419LL, 84779352922315LL,
        72974230057307LL, 21530602121221LL, 55998057243097LL,
        29128509562787LL, 16745155128523LL, 22474588302733LL,
    };
    PRC_CHECK(c.engram_mult == expected_mult, "real config engram_mult mismatch");

    // 3. Verify 4-table BF16 Engram RowReader (192 B/row) reads real rows from all 4 shards!
    const auto& et = src->engram_tables();
    PRC_CHECK(et.tables.size() == 4U, "expected 4 real Engram tables, got %zu", et.tables.size());
    PRC_CHECK(et.row_format.elements == 96U && et.row_format.scale == strix::engram::RowScale::bf16 &&
              et.row_format.bytes() == 192U, "real Engram row format must be 192B BF16");

    hy4::EngramRows hasher(c);
    const std::vector<std::uint32_t> prompt{120000U, 802U, 3048U};
    strix::engram::RowReader reader(et.tables, {.row_bytes = 192U, .threads = 4U, .direct_io = false, .payload_cache_bytes = 1ULL << 20U});
    for (std::uint32_t ord = 0; ord < 4U; ++ord) {
        std::vector<std::uint64_t> local_rows(c.engram_heads());
        hasher.at_local(prompt, 2U, ord, local_rows);
        std::vector<strix::engram::RowRequest> reqs;
        for (const auto r : local_rows) reqs.push_back({ord, r});
        std::vector<std::uint8_t> raw_rows(reqs.size() * 192U);
        reader.read(reqs, raw_rows);

        const std::string ln_name = "blk." + std::to_string(c.engram_layers[ord]) + ".engram_lookup_norm.weight";
        const auto ln = decode_f32_vec(src->read_tensor(ln_name));
        std::vector<float> normed(reqs.size() * 96U);
        strix::engram::RowPrepView pv;
        pv.form = strix::engram::RowPrepForm::head_rms_bf16;
        pv.fmt = et.row_format;
        pv.rows = raw_rows.data();
        pv.row_count = reqs.size();
        pv.out = normed.data();
        pv.norm_weight = ln.data();
        pv.heads = c.engram_heads();
        pv.eps = c.engram_norm_eps;
        strix::engram::row_prep_reference(pv);
        for (const float v : normed) PRC_CHECK(std::isfinite(v), "non-finite real engram normed value at ord=%u", ord);
    }

    // 4. Verify Layer 0 post_ffw_norm (PR-A), Layer 1 kv_b split+transpose, FP8->Q8_0, Engram gate fold.
    {
        const auto post_ffw0 = decode_f32_vec(src->read_tensor("blk.0.post_ffw_norm.weight"));
        PRC_CHECK(post_ffw0.size() == 3072U && std::isfinite(post_ffw0[0]), "L0 post_ffw_norm");

        const auto eg1 = decode_f32_vec(src->read_tensor("blk.1.engram_gate.weight"));
        PRC_CHECK(eg1.size() == 4U * 3072U && std::isfinite(eg1[0]), "L1 engram_gate");

        const auto* kb1 = src->find("blk.1.attn_k_b.weight");
        const auto* vb1 = src->find("blk.1.attn_v_b.weight");
        PRC_CHECK(kb1 && vb1 && kb1->dims == (std::vector<std::uint64_t>{192U, 512U, 32U}) &&
                  vb1->dims == (std::vector<std::uint64_t>{512U, 256U, 32U}), "L1 kv_b dims");
        std::uint64_t kb_streamed = 0U;
        src->stream_tensor("blk.1.attn_k_b.weight", [&](std::uint64_t, std::span<const std::uint8_t> ch) { kb_streamed += ch.size(); });
        PRC_CHECK(kb_streamed == kb1->byte_size, "L1 attn_k_b streamed size");

        const auto* qb1 = src->find("blk.1.attn_q_b.weight");
        PRC_CHECK(qb1 && qb1->encoding == hy4::TensorEncoding::q8_0 && qb1->lossy_transcode, "L1 FP8->Q8_0 q_b");
        std::uint64_t qb_streamed = 0U;
        src->stream_tensor("blk.1.attn_q_b.weight", [&](std::uint64_t, std::span<const std::uint8_t> ch) { qb_streamed += ch.size(); });
        PRC_CHECK(qb_streamed == qb1->byte_size, "L1 attn_q_b streamed size");
    }

    // 5. Stream Layer 1 routed gate experts (612 MiB, 512 experts, native 68 B/group) and verify:
    //    - 1 expert per chunk (1,253,376 B), zero full-bank host vector!
    //    - sub-FP16 scales (which fail Q4_0!) are preserved bit-exact in 68 B/group blocks!
    {
        const auto* ge1 = src->find("blk.1.ffn_gate_exps.weight");
        PRC_CHECK(ge1 && ge1->encoding == hy4::TensorEncoding::int4_g128 &&
                  ge1->dims == (std::vector<std::uint64_t>{1536U, 1536U, 512U}) &&
                  ge1->byte_size == 512ULL * 1536ULL * 816ULL, "L1 ffn_gate_exps descriptor");

        std::size_t chunks = 0U, max_chunk = 0U, sub_fp16_scales = 0U;
        std::uint64_t total_bytes = 0U;
        std::vector<std::uint8_t> expert0_blocks;
        src->stream_tensor("blk.1.ffn_gate_exps.weight", [&](std::uint64_t off, std::span<const std::uint8_t> ch) {
            ++chunks;
            max_chunk = std::max(max_chunk, ch.size());
            total_bytes += ch.size();
            if (off == 0U) expert0_blocks.assign(ch.begin(), ch.end());
            // Count native FP32 scales in this expert that do NOT round-trip cleanly through FP16.
            const std::size_t blocks = ch.size() / g128::kRowBlockBytes;
            for (std::size_t b = 0; b < blocks; ++b) {
                const float s = sf::u2f(g128::read_u32_le(ch.data() + b * g128::kRowBlockBytes));
                PRC_CHECK(std::isfinite(s), "non-finite real expert scale");
                std::uint16_t f16 = 0U;
                if (!g128::scale_fits_f16_exact(s, f16)) ++sub_fp16_scales;
            }
        });
        PRC_CHECK(chunks == 512U && max_chunk == 1536U * 816U && total_bytes == ge1->byte_size,
                  "L1 gate_exps streaming invariant failed: chunks=%zu max=%zu total=%llu",
                  chunks, max_chunk, static_cast<unsigned long long>(total_bytes));
        PRC_CHECK(sub_fp16_scales > 0U, "expected real L1 gate_exps to contain sub-FP16 scales (proving Q4_0 would be lossy)");

        // Cross-check expert 0 row 0 against bind_int4_g128_bank + unpack_wire_row bit-for-bit!
        w::PackCheckpoint cp;
        PRC_CHECK(bool(w::PackCheckpoint::open(model_dir.string(), cp)), "open cp");
        w::Int4G128BankView bank;
        const auto* raw_gu = cp.find("model.layers.1.mlp.experts.gate_up_proj_packed");
        PRC_CHECK(raw_gu != nullptr && bool(w::bind_int4_g128_bank(cp, *raw_gu, bank)), "bind L1 bank");
        w::PackMatrixSource exp0;
        PRC_CHECK(bool(w::pack_int4_g128_expert_rows(bank, 0U, 0U, 1536U, exp0)), "slice exp0");
        std::vector<float> exp0_ref;
        PRC_CHECK(bool(exp0.decode(exp0_ref)), "decode exp0");
        std::vector<float> row0_blocks(1536U);
        PRC_CHECK(g128::decode_row_blocks(std::span<const std::uint8_t>(expert0_blocks.data(), 816U), 1536U, row0_blocks),
                  "decode exp0 row0");
        for (std::size_t j = 0; j < 1536U; ++j) {
            PRC_CHECK(same_bits(row0_blocks[j], exp0_ref[j]), "real L1 expert 0 row 0 mismatch at col %zu", j);
        }
        std::printf("[PASS] test_real_hy41_int4_smoke (42L, 4-table 192B BF16 Engram, L1 512 experts streamed @ 1.25 MiB/chunk, %zu sub-FP16 scales preserved exact!)\n",
                    sub_fp16_scales);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        test_engram_multipliers_exact();
        test_engram_4table_bf16_reader_and_prep();
        test_gguf_tensor_source_byte_identity();
        test_pack_checkpoint_streaming_and_transforms();
        test_pack_checkpoint_validation_and_fp8_kv_engram();

        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--real-model-dir" && i + 1 < argc) {
                test_real_hy41_int4_smoke(fs::path(argv[++i]));
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 1;
    }
}
