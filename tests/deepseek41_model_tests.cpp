#include "strix/deepseek41_model.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/deepseek41_prefill_target.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"
#include "strix/weight/hybrid_rot_lut_agreement.hpp"
#include "strix/deepseek41_plan.hpp"
#include "strix/ds41_prepared_load.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/levers.hpp"

#include <bit>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void expect_invalid(const std::function<void()>& function, const std::string& message, const std::string& needle = "") {
    try {
        function();
        expect(false, message + " (no exception)");
    } catch (const std::invalid_argument& error) {
        expect(needle.empty() || std::string(error.what()).find(needle) != std::string::npos,
               message + " (wrong reason: " + error.what() + ")");
    }
}

// ---- a tiny GGUF v3 writer ----

template <typename T>
void put(std::string& bytes, T value) {
    for (std::size_t i = 0; i < sizeof(T); ++i)
        bytes.push_back(static_cast<char>((static_cast<std::uint64_t>(value) >> (i * 8U)) & 0xffU));
}
void put_text(std::string& bytes, const std::string& value) {
    put<std::uint64_t>(bytes, value.size());
    bytes.append(value);
}

struct U32 { std::uint32_t v; };
struct F32 { float v; };
struct Bool { bool v; };
struct U32Array { std::vector<std::uint64_t> v; };
struct U64Array { std::vector<std::uint64_t> v; };
struct TextArray { std::uint64_t n; };
using Value = std::variant<std::string, U32, F32, Bool, U32Array, U64Array, TextArray>;

struct Fixture {
    std::vector<std::pair<std::string, Value>> metadata;
    std::vector<strix::deepseek41::ExpectedTensor> tensors;

    void set(const std::string& key, Value value) {
        for (auto& [k, v] : metadata)
            if (k == key) {
                v = std::move(value);
                return;
            }
        metadata.emplace_back(key, std::move(value));
    }
    void erase_tensor(const std::string& name) {
        std::erase_if(tensors, [&](const auto& t) { return t.name == name; });
    }
    strix::deepseek41::ExpectedTensor& tensor(const std::string& name) {
        for (auto& t : tensors)
            if (t.name == name) return t;
        throw std::logic_error("fixture has no tensor " + name);
    }

    std::string bytes() const {
        std::string b = "GGUF";
        put<std::uint32_t>(b, 3);
        put<std::uint64_t>(b, tensors.size());
        put<std::uint64_t>(b, metadata.size() + 1);
        put_text(b, "general.alignment");
        put<std::uint32_t>(b, 4);
        put<std::uint32_t>(b, 32);
        for (const auto& [key, value] : metadata) {
            put_text(b, key);
            if (const auto* s = std::get_if<std::string>(&value)) {
                put<std::uint32_t>(b, 8);
                put_text(b, *s);
            } else if (const auto* u = std::get_if<U32>(&value)) {
                put<std::uint32_t>(b, 4);
                put<std::uint32_t>(b, u->v);
            } else if (const auto* f = std::get_if<F32>(&value)) {
                put<std::uint32_t>(b, 6);
                put<std::uint32_t>(b, std::bit_cast<std::uint32_t>(f->v));
            } else if (const auto* o = std::get_if<Bool>(&value)) {
                put<std::uint32_t>(b, 7);
                put<std::uint8_t>(b, o->v ? 1 : 0);
            } else if (const auto* a = std::get_if<U32Array>(&value)) {
                put<std::uint32_t>(b, 9);
                put<std::uint32_t>(b, 4);
                put<std::uint64_t>(b, a->v.size());
                for (const auto x : a->v) put<std::uint32_t>(b, static_cast<std::uint32_t>(x));
            } else if (const auto* a64 = std::get_if<U64Array>(&value)) {
                put<std::uint32_t>(b, 9);
                put<std::uint32_t>(b, 10);
                put<std::uint64_t>(b, a64->v.size());
                for (const auto x : a64->v) put<std::uint64_t>(b, x);
            } else {
                const auto n = std::get<TextArray>(value).n;
                put<std::uint32_t>(b, 9);
                put<std::uint32_t>(b, 8);
                put<std::uint64_t>(b, n);
                for (std::uint64_t i = 0; i < n; ++i) put_text(b, "t" + std::to_string(i));
            }
        }
        std::uint64_t offset = 0;
        for (const auto& t : tensors) {
            put_text(b, t.name);
            put<std::uint32_t>(b, static_cast<std::uint32_t>(t.dimensions.size()));
            for (const auto d : t.dimensions) put<std::uint64_t>(b, d);
            const std::uint32_t ggml_type = strix::deepseek41::canonical_type(t.type_mask);
            put<std::uint32_t>(b, ggml_type);
            put<std::uint64_t>(b, offset);
            const auto g = strix::gguf::tensor_type_geometry(ggml_type).value();
            std::uint64_t size = t.dimensions[0] / g.block_elements * g.block_bytes;
            for (std::size_t i = 1; i < t.dimensions.size(); ++i) size *= t.dimensions[i];
            offset += (size + 31U) / 32U * 32U;
        }
        while (b.size() % 32 != 0) b.push_back('\0');
        b.append(static_cast<std::size_t>(offset), '\0');
        return b;
    }
    strix::gguf::FileInfo info() const {
        const auto b = bytes();
        std::istringstream input(b, std::ios::in | std::ios::binary);
        return strix::gguf::read(input, b.size(), strix::deepseek41::reader_limits());
    }
};

// A four-layer model with every attention organisation of the real one: window only (0), ratio 2 with a gated
// compressor (KV and index source 1), ratio 1 (KV, index and candidate source 2) and a candidate user (3).
std::string small_config(const std::string& override_key = "", const std::string& override_value = "") {
    std::vector<std::pair<std::string, std::string>> t = {
        {"vocab_size", "64"}, {"hidden_size", "256"}, {"moe_intermediate_size", "256"}, {"num_hidden_layers", "4"},
        {"num_attention_heads", "4"}, {"num_key_value_heads", "1"}, {"head_dim", "64"}, {"qk_rope_head_dim", "16"},
        {"q_lora_rank", "64"}, {"o_lora_rank", "32"}, {"o_groups", "2"}, {"n_routed_experts", "4"},
        {"n_shared_experts", "1"}, {"num_experts_per_tok", "2"}, {"max_position_embeddings", "4096"},
        {"sliding_window", "8"}, {"index_n_heads", "2"}, {"index_head_dim", "32"}, {"index_topk", "4"},
        {"candidate_source_layer_id", "2"}, {"candidate_topk_blocks", "4"}, {"candidate_block_size", "2"},
        {"hc_mult", "2"}, {"hc_sinkhorn_iters", "20"}, {"num_nextn_predict_layers", "1"}, {"rope_theta", "10000"},
        {"compress_rope_theta", "160000"}, {"rms_norm_eps", "1e-20"}, {"hc_eps", "1e-06"}, {"swiglu_limit", "10.0"},
        {"routed_scaling_factor", "1.5"}, {"scoring_func", "\"sqrtsoftplus\""}, {"hidden_act", "\"silu\""},
        {"topk_method", "\"noaux_tc\""}, {"norm_topk_prob", "true"},
        {"rope_scaling",
         R"({"beta_fast":32,"beta_slow":1,"factor":16,"original_max_position_embeddings":65536,"rope_type":"yarn"})"},
        {"compress_ratios", "[0,2,1,1,0]"}, {"kv_source_layer_ids", "[1,2]"}, {"index_source_layer_ids", "[1,2,3]"},
        {"engram_layer_ids", "[0,3]"}, {"engram_num_embeddings", "[420,508]"}, {"engram_n_heads", "2"},
        {"engram_head_dim", "256"}, {"engram_max_ngram_size", "3"}, {"engram_vocab_size", "100"},
        {"engram_compressed_vocab_size", "40"}, {"engram_pad_token_id", "2"}, {"dspark_block_size", "3"},
        {"dspark_markov_rank", "32"}, {"dspark_n_routed_experts", "4"}, {"dspark_num_experts_per_tok", "2"},
        {"dspark_noise_token_id", "63"}, {"dspark_target_layer_ids", "[2,3]"}};
    std::string json =
        R"({"bos_token_id":0,"eos_token_id":1,"pad_token_id":2,"image_token_id":60,"vision_config":{"max_wh_ratio":null},"text_config":{)";
    bool first = true;
    for (auto& [k, v] : t) {
        if (k == override_key) v = override_value;
        json += (first ? "\"" : ",\"") + k + "\":" + v;
        first = false;
    }
    return json + "}}";
}

// Next unused primes above engram_vocab_size - 1 = 99, per (layer, n-gram size, head).
const std::vector<std::uint64_t> small_primes = {101, 103, 107, 109, 113, 127, 131, 137};
const std::vector<std::uint64_t> small_multipliers = {12345, 777, 31, 99991, 5, 1};

Fixture small_target() {
    Fixture f;
    const auto json = small_config();
    const auto c = strix::deepseek41::parse_config_json(json);
    f.set("general.architecture", std::string("deepseek41"));
    f.set("deepseek41.config", json);
    f.set("deepseek41.engram.encoding", std::string("e4m3_e8m0_32_row264"));
    f.set("deepseek41.engram.layer_ids", U32Array{{0, 3}});
    f.set("deepseek41.engram.rows", U32Array{{420, 508}});
    f.set("deepseek41.engram.compressed_vocab_size", U32{40});
    f.set("deepseek41.engram.pad_id", U32{2});
    std::vector<std::uint64_t> map;
    for (std::uint64_t i = 0; i < 64; ++i) map.push_back(i % 40U);
    f.set("deepseek41.engram.token_map", U32Array{map});
    f.set("deepseek41.engram.primes", U32Array{small_primes});
    f.set("deepseek41.engram.multipliers", U64Array{small_multipliers});
    f.set("tokenizer.ggml.tokens", TextArray{64});
    f.set("tokenizer.ggml.bos_token_id", U32{0});
    f.set("tokenizer.ggml.eos_token_id", U32{1});
    const std::vector<std::pair<const char*, std::uint32_t>> u = {
        {"vocab_size", 64}, {"hidden_size", 256}, {"moe_intermediate_size", 256}, {"num_hidden_layers", 4},
        {"num_attention_heads", 4}, {"num_key_value_heads", 1}, {"head_dim", 64}, {"qk_rope_head_dim", 16},
        {"q_lora_rank", 64}, {"o_lora_rank", 32}, {"o_groups", 2}, {"n_routed_experts", 4}, {"n_shared_experts", 1},
        {"num_experts_per_tok", 2}, {"max_position_embeddings", 4096}, {"sliding_window", 8}, {"index_n_heads", 2},
        {"index_head_dim", 32}, {"index_topk", 4}, {"candidate_source_layer_id", 2}, {"candidate_topk_blocks", 4},
        {"candidate_block_size", 2}, {"hc_mult", 2}, {"hc_sinkhorn_iters", 20}, {"rope_theta", 10000},
        {"compress_rope_theta", 160000}};
    for (const auto& [k, v] : u) f.set(std::string("deepseek41.") + k, U32{v});
    f.set("deepseek41.rms_norm_eps", F32{1e-20f});
    f.set("deepseek41.hc_eps", F32{1e-6f});
    f.set("deepseek41.swiglu_limit", F32{10.0f});
    f.set("deepseek41.routed_scaling_factor", F32{1.5f});
    f.set("deepseek41.rope_scaling.factor", F32{16.0f});
    f.set("deepseek41.rope_scaling.beta_fast", F32{32.0f});
    f.set("deepseek41.rope_scaling.beta_slow", F32{1.0f});
    f.set("deepseek41.rope_scaling.original_max_position_embeddings", F32{65536.0f});
    f.set("deepseek41.scoring_func", std::string("sqrtsoftplus"));
    f.set("deepseek41.hidden_act", std::string("silu"));
    f.set("deepseek41.topk_method", std::string("noaux_tc"));
    f.set("deepseek41.norm_topk_prob", Bool{true});
    f.set("deepseek41.compress_ratios", U32Array{{0, 2, 1, 1}});
    f.set("deepseek41.kv_source_layer_ids", U32Array{{1, 2}});
    f.set("deepseek41.index_source_layer_ids", U32Array{{1, 2, 3}});
    f.tensors = strix::deepseek41::expected_target_tensors(c);
    return f;
}

Fixture small_draft() {
    Fixture f;
    f.set("general.architecture", std::string("deepseek41-dspark"));
    f.set("dspark.block_size", U32{3});
    f.set("dspark.markov_rank", U32{32});
    f.set("dspark.noise_token_id", U32{63});
    f.set("dspark.target_layer_ids", U32Array{{2, 3}});
    f.set("dspark.n_routed_experts", U32{4});
    f.set("dspark.num_experts_per_tok", U32{2});
    f.tensors = strix::deepseek41::expected_draft_tensors(strix::deepseek41::parse_config_json(small_config()));
    return f;
}

void test_slim_target(const std::filesystem::path& path) {
    namespace wei = strix::weight;
    namespace hy = wei::hybrid_rot_lut;
    namespace build = wei::rot_lut::build;
    using namespace strix::deepseek41;
    auto fixture = small_target();
    std::vector<std::string> names;
    for (unsigned l = 0; l < 4; ++l)
        for (unsigned e = 0; e < 4; ++e)
            for (unsigned w = 1; w <= 3; ++w)
                names.push_back("layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".w" +
                                std::to_string(w) + ".weight");
    const std::vector<std::string_view> views(names.begin(), names.end());
    wei::Digest256 checkpoint{};
    checkpoint.bytes.fill(17);
    wei::LowbitPackWriter writer(checkpoint, path.string(), views, wei::PackVersion::checked);
    std::vector<float> weights(256 * 256, 0.125F);
    const auto matrix = build::code_plain_pair_matrix<build::PairFormat275>(weights, 256, 256);
    for (const auto& name : names)
        build::add_matrix(writer, name, "routed-expert", checkpoint, {}, build::CodedMatrix(matrix));
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    hy::Request request;
    request.pack = path.string();
    request.checkpoint = checkpoint;
    request.tier = hy::Tier::turbo;
    request.routed275 = true;
    const auto overlay = hy::Overlay::probe(strix::ds41::hybrid_rot_lut::kRoutedFamily, request);
    fixture.set("deepseek41.slim.pack", overlay.content_hex());
    fixture.set("deepseek41.slim.checkpoint", std::string(64, '1'));
    for (auto& t : fixture.tensors)
        if (t.name.ends_with("_exps.weight")) t.dimensions = {256, 1, 1};
    const auto info = fixture.info();
    expect_invalid([&] { (void)validate_target(info); }, "standalone slim target");
    expect_invalid([&] { (void)validate_batch_target(info, {}); }, "absent overlay");
    const auto model = validate_batch_target(info, overlay);
    (void)build_decode_plan(model, 0, model.config.num_hidden_layers, true, true);
    std::vector<bool> mask(model.config.num_hidden_layers, true);
    const auto prefill = validate_prefill_target(info, mask, &overlay);
    (void)build_decode_plan(prefill, 0, prefill.config.num_hidden_layers);
    expect_invalid([&] { (void)validate_prefill_target(info, mask, nullptr); }, "prefill without overlay");
    mask.back() = false;
    expect_invalid([&] { (void)validate_prefill_target(info, mask, &overlay); }, "partial prefill", "full routed bank coverage");
    mask.pop_back();
    expect_invalid([&] { (void)validate_prefill_target(info, mask, &overlay); }, "short prefill mask", "full routed bank coverage");
    // A routed-expert pack outside the GGUF (the K2 trellis pack, ds41_k2_slim.hpp) binds the slim banks instead of the overlay.
    std::uint32_t bound_layers = 0;
    const SlimRoutedBinder k2 = [&](const Config& c) {
        bound_layers = c.num_hidden_layers;
        return std::string("k2:ds41-expert-k21-v1:single:files:0123456789abcdef");
    };
    const auto k2_model = validate_routed_batch_target(info, k2);
    expect(k2_model.slim_banks == "k2:ds41-expert-k21-v1:single:files:0123456789abcdef" &&
               bound_layers == k2_model.config.num_hidden_layers, "a K2 pack binds every slim layer and records its receipt");
    expect(k2_model.manifest.layout_identity == model.manifest.layout_identity, "the K2 binder admits the same slim manifest");
    expect(model.slim_banks.empty(), "the overlay binder records no pack receipt");
    (void)build_decode_plan(k2_model, 0, k2_model.config.num_hidden_layers, true, true);
    expect_invalid([&] { (void)validate_batch_target(info, overlay, k2); }, "overlay and K2 pack", "mutually exclusive");
    const SlimRoutedBinder refusing = [](const Config&) -> std::string { throw std::invalid_argument("the pack does not bind layer 3"); };
    expect_invalid([&] { (void)validate_routed_batch_target(info, refusing); }, "K2 pack without every layer", "does not bind layer 3");
    const SlimRoutedBinder silent = [](const Config&) { return std::string(); };
    expect_invalid([&] { (void)validate_routed_batch_target(info, silent); }, "K2 pack without a receipt", "no receipt");
    const auto k2_prefill = validate_prefill_target(info, {}, nullptr, k2);
    expect(k2_prefill.slim_banks == k2_model.slim_banks, "prefill admits the slim target with the K2 pack and no mask");
    expect_invalid([&] { (void)validate_prefill_target(info, {}, &overlay, k2); }, "prefill overlay and K2 pack", "mutually exclusive");
    expect(validate_routed_batch_target(small_target().info(), k2).slim_banks.empty(), "a full target ignores the K2 binder");
    fixture.set("deepseek41.slim.pack", std::string("wrong"));
    expect_invalid([&] { (void)validate_batch_target(fixture.info(), overlay); }, "wrong pack identity");
    expect(!validate_routed_batch_target(fixture.info(), k2).slim_banks.empty(), "the K2 binder does not read the rot-lut pack identity");
}

void test_prepared_pack() {
    namespace fs = std::filesystem;
    namespace prepared = strix::ds41::prepared;
    const auto root = fs::temp_directory_path() / ("strix-ds41-prepare-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directory(root);
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code error; fs::remove_all(path, error); }
    } cleanup{root};
    test_slim_target(root / "test.rotlut-pack");
    const auto file = root / "target.gguf";
    const auto fixture = small_target();
    const auto target = strix::deepseek41::validate_target(fixture.info());
    auto bytes = fixture.bytes();
    prepared::Inventory inventory;
    for (const auto& t : target.manifest.tensors) {
        if (!t.name.ends_with("_exps.weight")) continue;
        inventory.emplace(t.name, t.byte_size / 2);
        // Each rank reads a distinct prefix byte on every expert tensor.
        bytes.at(static_cast<std::size_t>(t.absolute_offset)) = 11;
        bytes.at(static_cast<std::size_t>(t.absolute_offset + t.byte_size / 2)) = 23;
    }
    { std::ofstream out(file, std::ios::binary); out << bytes; }
    const auto parent = root / "cache";
#if defined(_WIN32)
    if (_putenv_s("STRIX_DS41_PREPARED_ROOT", parent.string().c_str()) != 0) throw std::runtime_error("could not set test cache root");
#else
    if (setenv("STRIX_DS41_PREPARED_ROOT", parent.c_str(), 1) != 0) throw std::runtime_error("could not set test cache root");
#endif
    prepared::prepare(file, {}, {}, 1, 2, false, true, 4, true);
    expect(!fs::exists(parent), "dry-run leaves an absent pack root untouched");
    const auto rejects_pack = [&](const auto& action, std::string_view reason) {
        try { action(); expect(false, "expected preparation to reject " + std::string(reason)); }
        catch (const std::runtime_error& e) {
            expect(std::string_view(e.what()).find(reason) != std::string_view::npos, "wrong preparation failure: " + std::string(e.what()));
        }
    };
    // A destination without room: the space query is the test's own, so the refusal does not depend on what any host
    // filesystem reports. Both paths must refuse before any mkdir, and ask about the nearest existing ancestor.
    const auto low = root / "low" / "pack";
    for (const bool dry_run : {true, false}) {
        fs::path asked;
        {
            const prepared::ScopedSpaceQuery full([&](const fs::path& where) {
                asked = where;
                return std::uintmax_t{1U << 20U};  // below the manifest and headroom alone
            });
            rejects_pack([&] { prepared::prepare(file, {}, low, 1, 2, false, true, 4, dry_run); }, "insufficient disk space");
        }
        expect(!fs::exists(low.parent_path()), "low disk leaves an absent pack root untouched");
        expect(!asked.empty() && fs::equivalent(asked, root), "the space check asks the nearest existing ancestor");
    }
    {
        // an unreadable answer is refused too, and a nested scope restores the outer query
        const prepared::ScopedSpaceQuery roomy([](const fs::path&) { return std::numeric_limits<std::uintmax_t>::max() / 2U; });
        {
            const prepared::ScopedSpaceQuery unknown([](const fs::path&) { return static_cast<std::uintmax_t>(-1); });
            rejects_pack([&] { prepared::prepare(file, {}, low, 1, 2, false, true, 4, true); }, "could not read available disk space");
        }
        prepared::prepare(file, {}, low, 1, 2, false, true, 4, true);  // dry run with room: admitted, nothing written
        expect(!fs::exists(low.parent_path()), "an admitted dry run writes nothing");
    }
    // the scopes are gone: the filesystem's own answer admits the same dry run
    prepared::prepare(file, {}, low, 1, 2, false, true, 4, true);
    expect(!fs::exists(low.parent_path()), "the default space query is restored");
    rejects_pack([&] { prepared::prepare(file, {}, {}, 1, 2, false, true, 1); }, "partial layer packs");
    rejects_pack([&] { prepared::prepare(file, {}, parent / "partial", 1, 2, false, true, 1); }, "partial layer packs");
    prepared::prepare(file, {}, {}, 1, 2, false, true, 4);
    const auto ns = prepared::name_space(file, {}, target, 1, 2, false, true);
    const auto dir = parent / prepared::directory_name(ns, 1, false, true);
    expect(prepared::select_directory(parent, nullptr, ns) == dir, "discovery accepts the provisioned pack");
    const prepared::Reader reader(dir, ns);
    reader.verify(inventory);
    for (const auto& [name, size] : inventory)
        reader.load(name, size, [&](prepared::Bytes part, std::uint64_t offset) {
            expect(offset == 0 && part.front() == 23, "rank-local expert bytes match the original GGUF");
        });
    const auto manifest_stamp = prepared::source_stamp(dir / "manifest");
    prepared::prepare(file, {}, {}, 1, 2, false, true, 4);
    expect(prepared::source_stamp(dir / "manifest") == manifest_stamp, "rerun verifies without writing a new manifest");
    rejects_pack([&] { prepared::prepare(file, {}, dir, 0, 2, false, true, 4); }, "namespace mismatch");

    const auto partial = root / "partial";
    prepared::prepare(file, {}, partial, 1, 2, false, true, 1);
    rejects_pack([&] { prepared::prepare(file, {}, partial, 1, 2, false, true, 4); }, "tensor inventory mismatch");

    const auto unexpected = dir / "unexpected.bin";
    { std::ofstream out(unexpected); out << 'x'; }
    rejects_pack([&] { prepared::prepare(file, {}, {}, 1, 2, false, true, 4); }, "unexpected tensor shard");
    fs::remove(unexpected);
    const auto& [last_name, last_bytes] = *inventory.rbegin();
    const auto shard = dir / (last_name + ".bin");
    expect(fs::file_size(shard) > last_bytes, "last shard has alignment padding");
    { std::fstream out(shard, std::ios::binary | std::ios::in | std::ios::out);
      out.seekp(static_cast<std::streamoff>(last_bytes)); out.put('!'); }
    rejects_pack([&] { prepared::prepare(file, {}, {}, 1, 2, false, true, 4); }, "nonzero tensor padding");
    { std::fstream out(shard, std::ios::binary | std::ios::in | std::ios::out);
      out.seekp(static_cast<std::streamoff>(last_bytes)); out.put('\0'); }
    { std::fstream out(shard, std::ios::binary | std::ios::in | std::ios::out); out.put('!'); }
    rejects_pack([&] { prepared::prepare(file, {}, {}, 1, 2, false, true, 4); }, "payload checksum mismatch");
    expect(prepared::source_stamp(dir / "manifest") == manifest_stamp && !fs::exists(dir.string() + ".incomplete"),
           "verification failure leaves the committed pack in place");
}

#include "deepseek41_real_config.inc"

strix::ModelContentIdentity identity_from_hex(std::string_view hex) {
    strix::ModelContentIdentity id;
    for (std::size_t i = 0; i < 32; ++i)
        id.bytes[i] = static_cast<std::uint8_t>(std::stoul(std::string(hex.substr(2 * i, 2)), nullptr, 16));
    return id;
}

}  // namespace

int main(int argc, char** argv) try {
    using namespace strix::deepseek41;
    if (argc == 4 && std::string_view(argv[1]) == "--slim-header") {
        namespace hy = strix::weight::hybrid_rot_lut;
        const auto info = read_file(argv[2]);
        // The entire physical manifest is checked before the mandatory overlay guard.
        expect_invalid([&] { (void)validate_batch_target(info, {}); }, "slim manifest", "requires a routed overlay");
        strix::weight::LowbitPack pack;
        if (const auto status = strix::weight::LowbitPack::inspect(argv[3], pack); !status)
            throw std::runtime_error(status.detail);
        const auto matches = [&](const char* key, const auto& digest) {
            const auto* entry = info.find_metadata(key);
            expect(entry && entry->string_value == hy::content_hex(digest), key);
        };
        matches("deepseek41.slim.pack", pack.identity());
        matches("deepseek41.slim.checkpoint", pack.checkpoint());
        std::cout << "header only: " << info.tensors.size() << " tensors, " << pack.entries().size() << " pack entries\n";
        return failures ? 1 : 0;
    }
    test_prepared_pack();

    // GGUF reader: numeric arrays are retained only on request (the default reader keeps summaries).
    {
        const auto f = small_target();
        const auto b = f.bytes();
        std::istringstream input(b, std::ios::in | std::ios::binary);
        const auto plain = strix::gguf::read(input, b.size());
        const auto* primes = plain.find_metadata("deepseek41.engram.primes");
        expect(primes != nullptr && primes->array_length == 8U && primes->unsigned_array.empty(),
               "default reader keeps array summaries only");
        const auto retained = f.info();
        expect(retained.find_metadata("deepseek41.engram.primes")->unsigned_array == small_primes,
               "deepseek41 reader retains numeric arrays");
        expect(retained.find_metadata("deepseek41.engram.multipliers")->unsigned_array == small_multipliers,
               "64-bit arrays are retained exactly");
        expect(retained.find_metadata("tokenizer.ggml.tokens")->unsigned_array.empty(), "string arrays are never retained");
    }

    // The small model validates, with the attention organisation derived from its config.
    {
        const auto model = validate_target(small_target().info());
        expect(model.manifest.tensors.size() == expected_target_tensors(model.config).size(), "small target inventory");
        expect(model.engram.rows_per_token() == 4 && model.engram.row_bytes == 264, "small Engram contract");
        const auto& L = model.layers;
        expect(L[0].compress_ratio == 0 && L[0].kv_source_layer == -1 && L[0].engram, "layer 0: window only, Engram");
        expect(L[1].kv_source && L[1].compressor_gate && L[1].index_source && !L[1].uses_candidates,
               "layer 1: gated ratio-2 source");
        expect(L[2].kv_source && !L[2].compressor_gate && L[2].candidate_source, "layer 2: ratio-1 candidate source");
        expect(!L[3].kv_source && L[3].kv_source_layer == 2 && L[3].index_source && L[3].uses_candidates,
               "layer 3: reads layer 2's KV, own indexer over the candidates");
        expect(model.manifest.file_backed_candidate_bytes == (420U + 508U) * 264U, "Engram tables are file-backed");
        expect(model.manifest.layout_identity == strix::model_manifest_layout_identity(model.manifest), "layout identity");
        const auto draft = validate_draft(small_draft().info(), model.config);
        expect(draft.manifest.tensors.size() == 2U + 25U + 4U && draft.block_size == 3, "small draft inventory");
    }

    {
        auto f = small_target();
        f.set("general.source.revision", std::string(pinned_source_revision_1214));
        expect(validate_target(f.info()).config.source_revision == pinned_source_revision_1214,
               "target keeps the declared source revision for vision admission");
    }
    // Inventory and metadata violations are rejected, naming the first one.
    expect_invalid([] { auto f = small_target(); f.erase_tensor("blk.1.attn_compressor_gate.weight"); (void)validate_target(f.info()); },
                   "missing tensor", "tensor count");
    expect_invalid([] {
        auto f = small_target();
        f.tensors.push_back({"blk.0.attn_compressor_gate.weight", {256, 64}, type_bit(1), strix::TensorRole::unknown,
                             strix::ResidencyPolicy::resident, 0});
        (void)validate_target(f.info());
    }, "extra tensor", "tensor count");
    expect_invalid([] { auto f = small_target(); f.tensor("blk.3.attn_kv.weight").name = "blk.3.attn_kv_extra.weight"; (void)validate_target(f.info()); },
                   "unknown tensor name", "unexpected tensor");
    expect_invalid([] { auto f = small_target(); f.tensor("blk.2.ffn_down_exps.weight").type_mask = type_bit(12); (void)validate_target(f.info()); },
                   "wrong storage type", "storage type");
    expect_invalid([] { auto f = small_target(); f.tensor("blk.2.attn_q_b.weight").dimensions = {64, 128}; (void)validate_target(f.info()); },
                   "wrong dimensions", "dimensions");
    expect_invalid([] { auto f = small_target(); f.set("deepseek41.hidden_size", U32{512}); (void)validate_target(f.info()); },
                   "metadata/config mismatch", "hidden_size");
    expect_invalid([] { auto f = small_target(); f.set("deepseek41.compress_ratios", U32Array{{0, 2, 1, 2}}); (void)validate_target(f.info()); },
                   "compress ratio mismatch", "compress_ratios");
    expect_invalid([] {
        auto f = small_target();
        auto p = small_primes;
        p[5] = 139;
        f.set("deepseek41.engram.primes", U32Array{p});
        (void)validate_target(f.info());
    }, "prime out of order", "prime");
    expect_invalid([] {
        auto f = small_target();
        auto m = small_multipliers;
        m[2] = 30;
        f.set("deepseek41.engram.multipliers", U64Array{m});
        (void)validate_target(f.info());
    }, "even multiplier", "multiplier");
    expect_invalid([] {
        auto f = small_target();
        f.set("deepseek41.engram.token_map", U32Array{std::vector<std::uint64_t>(64, 3)});
        (void)validate_target(f.info());
    }, "compressed vocabulary not covered", "unused");
    expect_invalid([] { auto f = small_target(); f.set("deepseek41.engram.encoding", std::string("e4m3_row256")); (void)validate_target(f.info()); },
                   "unknown Engram encoding", "encoding");
    expect_invalid([] { auto f = small_target(); f.set("general.architecture", std::string("qwen4exp")); (void)validate_target(f.info()); },
                   "wrong architecture", "architecture");
    expect_invalid([] { auto f = small_draft(); f.set("dspark.block_size", U32{5}); (void)validate_draft(f.info(), parse_config_json(small_config())); },
                   "draft metadata mismatch", "draft metadata");
    expect_invalid([] { (void)parse_config_json(small_config("kv_source_layer_ids", "[2,1,]")); }, "trailing comma in JSON");
    expect_invalid([] { (void)parse_config_json(R"({"text_config":{"a":1,"a":2}})"); }, "duplicate JSON key", "duplicate");
    expect_invalid([] { (void)parse_config_json(small_config("hidden_size", "256.5")); }, "non-integer size", "hidden_size");
    expect_invalid([] { (void)parse_config_json(small_config("hidden_size", "256.0")); }, "float-formatted integer rejected", "hidden_size");
    expect_invalid([] { (void)parse_config_json(small_config("hidden_size", "-256")); }, "negative integer rejected", "hidden_size");
    expect_invalid([] { (void)parse_config_json(small_config() + " trailing"); }, "trailing bytes in JSON");
    expect_invalid([] { (void)parse_config_json(R"({"text_config":{"a":"unterminated)"); }, "unterminated JSON string");
    expect_invalid([] { (void)parse_config_json("[]"); }, "non-object JSON root", "object");
    expect_invalid([] { (void)parse_config_json("{}"); }, "missing text_config key", "missing key text_config");
    expect_invalid([] { (void)parse_config_json(small_config("scoring_func", "123")); }, "wrong type for string field", "scoring_func");
    expect_invalid([] { (void)parse_config_json(small_config("compress_ratios", "[0,2,1,1,2]")); }, "draft stage that compresses", "draft");
    expect_invalid([] { (void)layer_attributes(parse_config_json(small_config("compress_ratios", "[0,1,2,1,0]"))); },
                   "layer reads KV of another ratio", "ratio");

    // Role-level storage-type bitmasks: canonical DS41 types preserved strictly, unsupported types rejected, multi-type masks work.
    {
        constexpr std::uint32_t kQ8_0 = 8, kQ2_K = 10, kQ4_K = 12, kQ6_K = 14, kIQ2_XXS = 16, kMXFP4 = 39;
        expect(allows_type(type_bit(kQ8_0), kQ8_0) && !allows_type(type_bit(kQ8_0), kQ4_K), "single-type mask allows exact type only");
        expect(!allows_type(0ULL, 0U) && !allows_type(~0ULL, 64U) && !allows_type(~0ULL, std::numeric_limits<std::uint32_t>::max()),
               "empty mask and out-of-range type ids (>= 64) are rejected");
        const std::uint64_t multi_mask = type_bit(kQ2_K) | type_bit(kQ4_K);
        expect(allows_type(multi_mask, kQ2_K) && allows_type(multi_mask, kQ4_K) && !allows_type(multi_mask, kQ6_K),
               "multi-type mask admits each enabled bit and rejects others");

        // Canonical DS41 target and draft type masks stay strictly narrow (no unintended widening).
        const auto c = parse_config_json(small_config());
        const auto target_exp = expected_target_tensors(c);
        const auto find_mask = [](const std::vector<ExpectedTensor>& list, std::string_view name) -> std::uint64_t {
            for (const auto& t : list)
                if (t.name == name) return t.type_mask;
            return 0ULL;
        };
        expect(find_mask(target_exp, "blk.0.attn_q_a.weight") == type_bit(kQ8_0), "attn_q_a canonical Q8_0 mask");
        expect(find_mask(target_exp, "blk.0.ffn_gate_shexp.weight") == type_bit(kQ8_0), "shared expert canonical Q8_0 mask");
        expect(find_mask(target_exp, "blk.0.ffn_gate_exps.weight") == type_bit(kIQ2_XXS), "target routed gate canonical IQ2_XXS mask");
        expect(find_mask(target_exp, "blk.0.ffn_up_exps.weight") == type_bit(kIQ2_XXS), "target routed up canonical IQ2_XXS mask");
        expect(find_mask(target_exp, "blk.0.ffn_down_exps.weight") == type_bit(kQ2_K), "target routed down canonical Q2_K mask");
        const auto draft_exp = expected_draft_tensors(c);
        expect(find_mask(draft_exp, "mtp.0.ffn_gate_exps.weight") == type_bit(kMXFP4), "draft routed gate canonical MXFP4 mask");
        expect(find_mask(draft_exp, "mtp.0.ffn_down_exps.weight") == type_bit(kMXFP4), "draft routed down canonical MXFP4 mask");

        // End-to-end validation with an unsupported type on a canonical role preserves the exact error message.
        expect_invalid([] {
            auto f = small_target();
            f.tensor("blk.0.attn_q_a.weight").type_mask = type_bit(12);
            (void)validate_target(f.info());
        }, "unsupported Q4_K on attn_q_a", "has unexpected storage type 12");

        // End-to-end multi-type role mask via validate_manifest: admits both Q2_K and Q4_K, rejects Q6_K.
        auto multi_exp = target_exp;
        for (auto& t : multi_exp)
            if (t.name == "blk.2.ffn_down_exps.weight") t.type_mask = type_bit(kQ2_K) | type_bit(kQ4_K);
        {
            auto f = small_target();  // blk.2.ffn_down_exps.weight is Q2_K (10)
            const auto m = validate_manifest(f.info(), multi_exp, "deepseek41");
            bool found = false;
            for (const auto& t : m.tensors)
                if (t.name == "blk.2.ffn_down_exps.weight") found = (t.ggml_type == kQ2_K);
            expect(found, "multi-type role mask admits Q2_K");
        }
        {
            auto f = small_target();
            f.tensor("blk.2.ffn_down_exps.weight").type_mask = type_bit(kQ4_K);
            const auto m = validate_manifest(f.info(), multi_exp, "deepseek41");
            bool found = false;
            for (const auto& t : m.tensors)
                if (t.name == "blk.2.ffn_down_exps.weight") found = (t.ggml_type == kQ4_K);
            expect(found, "multi-type role mask admits Q4_K and records actual ggml_type");
        }
        expect_invalid([&] {
            auto f = small_target();
            f.tensor("blk.2.ffn_down_exps.weight").type_mask = type_bit(kQ6_K);
            (void)validate_manifest(f.info(), multi_exp, "deepseek41");
        }, "multi-type role mask rejects Q6_K", "has unexpected storage type 14");
    }

    // The admitted model's own configuration: the full inventory and attention organisation.
    {
        const auto c = parse_config_json(real_config_json);
        const auto target = expected_target_tensors(c);
        const auto draft = expected_draft_tensors(c);
        expect(target.size() == 1046 && draft.size() == 81, "real config: 1,046 target and 81 draft tensors");
        const auto L = layer_attributes(c);
        expect(L[0].compress_ratio == 0 && L[1].engram && L[14].engram, "real config: window-only layers 0-1, Engram 1/14");
        expect(L[2].compressor_gate && L[14].compressor_gate && !L[20].compressor_gate, "real config: gated ratio-2 sources");
        expect(L[19].kv_source_layer == 14 && L[21].kv_source_layer == 20 && L[39].kv_source_layer == 20,
               "real config: KV sharing");
        expect(L[23].index_source_layer == 20 && L[24].index_source && L[24].uses_candidates && L[39].index_source_layer == 36,
               "real config: index reuse and candidates");
        expect(c.engram_max_ngram_size == 4 && c.engram_n_heads == 8, "real config: 24 Engram rows per token per layer");
        bool engram_shape = false;
        for (const auto& t : target)
            if (t.name == "blk.14.engram_embd.weight")
                engram_shape = t.dimensions == std::vector<std::uint64_t>{264, 384016682} && t.type_mask == type_bit(24) &&
                               allows_type(t.type_mask, 24) &&
                               t.residency == strix::ResidencyPolicy::file_backed_candidate;
        expect(engram_shape, "real config: Engram table shape");
    }

    // Admission is by SHA-256 and byte count of the pinned files.
    {
        const auto& pin = pinned_file(PinnedFileKind::target_q2);
        admit_file(PinnedFileKind::target_q2, pin.bytes, identity_from_hex(pin.sha256_hex));
        auto other = identity_from_hex(pin.sha256_hex);
        other.bytes[31] ^= 1U;
        expect_invalid([&] { admit_file(PinnedFileKind::target_q2, pin.bytes, other); }, "SHA-256 mismatch", "SHA-256");
        expect_invalid([&] { admit_file(PinnedFileKind::target_q2, pin.bytes - 1U, identity_from_hex(pin.sha256_hex)); },
                       "byte count mismatch", "byte count");
        expect_invalid([&] { admit_file(PinnedFileKind::draft_mxfp4, pin.bytes, identity_from_hex(pin.sha256_hex)); },
                       "the target hash does not admit the draft");
        expect(match_pinned_file(PinnedFileKind::target_q2, pin.bytes, identity_from_hex(pin.sha256_hex)) == &pin,
               "match_pinned_file recognizes the 1017 target pin");
        expect(match_pinned_file(PinnedFileKind::target_q2, pin.bytes, other) == nullptr,
               "match_pinned_file returns nullptr for non-pinned digest");
        expect(is_pinned_filename(PinnedFileKind::target_q2, pin.file_name), "is_pinned_filename matches 1017 target");
        expect(!is_pinned_filename(PinnedFileKind::target_q2, "DeepSeek-V4.1-Flash-1214-Q2.gguf"),
               "is_pinned_filename does not pin 1214 target");

        const auto& vpin = pinned_file(PinnedFileKind::vision_bf16);
        VisionConfig v1017;
        v1017.source_revision = std::string(pinned_source_revision);
        admit_vision_file(v1017, vpin.bytes, identity_from_hex(vpin.sha256_hex));
        expect_invalid([&] { admit_vision_file(v1017, vpin.bytes - 1U, identity_from_hex(vpin.sha256_hex)); },
                       "1017 vision enforces pinned byte count", "byte count");
        expect_invalid([&] { admit_vision_file(v1017, vpin.bytes, other); }, "1017 vision enforces pinned SHA-256", "SHA-256");

        VisionConfig v1214;
        v1214.source_revision = std::string(pinned_source_revision_1214);
        admit_vision_file(v1214, vpin.bytes + 4096U, other);

        VisionConfig vbad;
        vbad.source_revision = "0000";
        expect_invalid([&] { admit_vision_file(vbad, vpin.bytes, identity_from_hex(vpin.sha256_hex)); },
                       "unadmitted vision source revision rejected", "source revision");
    }

    // Optional: the real files' headers (set the paths on a node).
    if (const char* path = ::strix::levers::raw("STRIX_DEEPSEEK41_GGUF")) {
        const auto model = validate_target(read_file(path));
        expect(model.manifest.tensors.size() == 1046, "real file: 1,046 tensors validate");
        if (const char* draft = ::strix::levers::raw("STRIX_DEEPSEEK41_DRAFT_GGUF"))
            expect(validate_draft(read_file(draft), model.config).manifest.tensors.size() == 81, "real draft file: 81 tensors validate");
        std::cout << "real file headers validated\n";
    }

    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41 model tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
    return 1;
}
