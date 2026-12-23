// Causal block rows of the shared block-diffusion drafter (config is_causal) and the checkpoint config that needs
// them. Host oracle:
//   - config: the published Qwen4-35B-A3B DFlash 2 drafter config.json (embedded below, byte for byte the read keys
//     and values; argv[1] may name the file itself) is admitted by both parsers (spec::dflash::Config and the strict
//     weight::parse_block_draft_config): is_causal true, final_logit_softcapping null, no selector_softcap_mode,
//     num_target_layers null. Arithmetic neither forward implements is refused, never ignored;
//   - mask: attn_core::mask::block_causal_row_range keeps the bidirectional lower bound and ends at the row;
//   - host drafter and scalar oracle, causal: a block row depends on the rows before it only, so the rows of a
//     short block equal the same rows of a long block bit for bit (false for the bidirectional mask), and with one
//     drafter layer the last row equals the bidirectional last row bit for bit (it sees every row in both forms)
//     while an earlier row differs;
//   - is_causal false and an absent key give the same bits;
//   - split-KV window statement (the device programs' host statement): the causal row r equals row r of a
//     bidirectional block cut to r + 1 rows within the fp32 association tolerance.
#include "attn_core/masks.hpp"
#include "attn_core/split_kv_window_decode.hpp"
#include "spec/dflash/resident_plan.hpp"
#include "strix/serve/json.hpp"
#include "strix/spec/block/block_draft_reference.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/weight/block_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace dflash = strix::spec::dflash;
namespace mask = strix::attn_core::mask;
namespace ref = strix::spec::reference;
namespace skw = strix::attn_core::split_kv_window;
namespace sj = strix::serve;
namespace sw = strix::weight;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
template <class F>
void refuses(F&& f, const char* what) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception&) {
        caught = true;
    }
    check(caught, what);
}

// config.json of the published Qwen4-35B-A3B DFlash 2 drafter (81 tensors, 5 layers).
constexpr const char* kQwen4DFlash2Config = R"({
  "hidden_size": 2048, "vocab_size": 248320, "draft_vocab_size": 248320, "max_position_embeddings": 1048576,
  "initializer_range": 0.02, "num_hidden_layers": 5, "model_type": "qwen3", "tie_word_embeddings": false,
  "intermediate_size": 6144, "hidden_act": "silu", "rms_norm_eps": 1e-06, "use_gemma_norm": false,
  "num_attention_heads": 16, "attention_bias": false, "attention_dropout": 0.0, "is_causal": true,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
                  "sliding_attention"],
  "sliding_window": 2048, "use_sliding_window": true, "max_window_layers": 5, "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default",
                      "use_fope": false},
  "rope_is_neox_style": true, "is_neox_style": true, "attention_sink_bias": false, "pad_token_id": null,
  "bos_token_id": null, "eos_token_id": null, "num_key_value_heads": 2, "head_dim": 128, "block_size": 8,
  "num_target_layers": null, "has_embed_tokens": false,
  "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "num_target_layers": null,
    "mask_token_id": 248077, "mask_token": "<|MASK|>", "attention_mode": "gqa", "conv_kernel_size": 2,
    "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0,
    "final_logit_softcapping": null, "projector_type": null, "attention_sink_bias": false,
    "attention_value_scale": null},
  "architectures": ["DFlash2DraftModel"], "torch_dtype": "bfloat16",
  "specforge_artifact": {"format": "sglang", "version": 1, "converter_version": 1,
                         "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"},
  "dtype": "bfloat16"})";

// The published DFlash 2 drafter config of Inkling 2 Mini (the read keys): the bidirectional incumbent.
constexpr const char* kInklingConfig = R"({
  "architectures": ["DFlash2DraftModel"],
  "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "final_logit_softcapping": 30.0,
    "mask_token_id": 200056, "selector_rank": 256, "selector_softcap_mode": "after_correction", "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]},
  "head_dim": 128, "hidden_act": "silu", "hidden_size": 2304, "intermediate_size": 6912, "is_causal": false,
  "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 2048,
  "use_sliding_window": true, "vocab_size": 201024})";

void check_resident_config(const dflash::Config& c, const char* source) {
    const std::vector<std::uint32_t> taps{19U, 23U, 27U, 31U, 35U};
    check(c.hidden == 2048U && c.heads == 16U && c.kv_heads == 2U && c.head_dim == 128U && c.intermediate == 6144U &&
          c.layers == 5U && c.vocab == 248320U && c.block == 8U && c.window == 2048U && c.mask_token == 248077U &&
          c.target_layers == taps && c.conv_taps == 2U && c.conv_group == 16U && c.selector_rank == 256U &&
          c.selector_top_k == 16U && c.rope_theta == 1.0e7F && c.embed_scale == 1.0F, source);
    check(c.causal_block, "is_causal true is the causal block form, never the bidirectional one");
    check(c.softcap == 0.0F && !c.softcap_after_correction,
          "a null softcap is no cap and an absent mode is the published default");
    check(dflash::inventory(c).size() == 81U && c.tap_width() == 10240U, "81 tensors, a 10,240-wide tap row");
    const dflash::ResidentPlan plan(c, c.vocab, 256U, 16U, false);
    check(plan.group == 8U && plan.query_width == 2048U && plan.kv_width == 256U && plan.delta_width == 512U &&
          plan.top_k == 16U && plan.ring_slots() == 2056U && plan.max_drafts() == 7U,
          "the resident plan of the 16Q / 2KV drafter");
}

void check_strict_config(const sw::BlockDraftConfig& c, const char* source) {
    const std::vector<std::uint32_t> taps{19U, 23U, 27U, 31U, 35U};
    check(c.hidden == 2048U && c.intermediate == 6144U && c.layers == 5U && c.heads == 16U && c.kv_heads == 2U &&
          c.head_dim == 128U && c.vocab == 248320U && c.block == 8U && c.group == 16U && c.taps == 2U &&
          c.rank == 256U && c.top_k == 16U && c.window == 2048U && c.mask == 248077U && c.target_layers == taps &&
          c.theta == 1.0e7 && c.epsilon == 1e-6, source);
    check(c.causal && c.softcap == 0.0 && !c.post_softcap && c.declared_target_layers == 0U,
          "strict parser: causal, no cap, default mode, target depth left to the binding");
    check(sw::block_draft_shapes(c).size() == 81U, "strict parser: 81 tensor shapes");
    sw::validate_block_candidate_geometry(c);
    sw::validate_block_capture_layers(c, 40U);
    refuses([&] { sw::validate_block_capture_layers(c, 30U); }, "a capture id past the target depth is refused");
    refuses([&] { sw::validate_block_capture_layers(c, 0U); }, "an unknown target depth is refused");
}

void real_config(const char* path) {
    check_resident_config(dflash::Config::from_json_text(kQwen4DFlash2Config), "resident parser: embedded config");
    check_strict_config(sw::parse_block_draft_config(kQwen4DFlash2Config), "strict parser: embedded config");
    if (path != nullptr) {
        std::ifstream file(path, std::ios::binary);
        std::ostringstream text;
        text << file.rdbuf();
        check(static_cast<bool>(file) && !text.str().empty(), "the checkpoint config file is readable");
        check_resident_config(dflash::Config::from_json_text(text.str()), "resident parser: checkpoint file");
        check_strict_config(sw::parse_block_draft_config(text.str()), "strict parser: checkpoint file");
        std::printf("PASS checkpoint config file %s\n", path);
    }

    const auto inkling = dflash::Config::from_json_text(kInklingConfig);
    check(!inkling.causal_block && inkling.softcap == 30.0F && inkling.softcap_after_correction,
          "the bidirectional incumbent config is read as before");

    // Fail closed: a stated value of arithmetic no forward implements.
    const auto altered = [](const char* object, const char* key, sj::Json value) {
        auto root = sj::parse_json(kQwen4DFlash2Config);
        if (object == nullptr) {
            root.set(key, std::move(value));
        } else {
            auto inner = *root.find(object);
            inner.set(key, std::move(value));
            root.set(object, std::move(inner));
        }
        return root.dump();
    };
    for (const char* object : {static_cast<const char*>(nullptr), "dflash_config"}) {
        const auto scale = altered(object, "attention_value_scale", sj::Json(0.5));
        const auto projector = altered(object, "projector_type", sj::Json("mlp"));
        const auto sink = altered(object, "attention_sink_bias", sj::Json(true));
        for (const auto& text : {scale, projector, sink}) {
            refuses([&] { static_cast<void>(dflash::Config::from_json_text(text)); }, "resident parser fails closed");
            refuses([&] { static_cast<void>(sw::parse_block_draft_config(text)); }, "strict parser fails closed");
        }
    }
    const auto depth = altered(nullptr, "num_target_layers", sj::Json(30));
    refuses([&] { static_cast<void>(sw::parse_block_draft_config(depth)); },
            "a stated target depth below a capture id is refused");
    const auto stated = sw::parse_block_draft_config(altered(nullptr, "num_target_layers", sj::Json(40)));
    check(stated.declared_target_layers == 40U, "a stated target depth is kept");
    refuses([&] { sw::validate_block_capture_layers(stated, 36U); }, "a stated depth must be the binding's target");
    std::printf("PASS checkpoint config: both parsers, 81 tensors, causal block, fail-closed keys\n");
}

void mask_cases() {
    static_assert(mask::block_causal_row_range(100U, 8U, 0U, 2048U, true).end == 101U);
    static_assert(mask::block_causal_row_range(100U, 8U, 7U, 2048U, true).end == 108U);
    for (unsigned window : {0U, 1U, 5U, 16U, 2047U, 2048U})
        for (unsigned anchor : {0U, 1U, 7U, 124U, 2047U, 2048U, 2049U, 70001U})
            for (unsigned rows : {2U, 4U, 8U, 16U})
                for (unsigned row = 0U; row < rows; ++row)
                    for (bool row_window : {false, true}) {
                        const auto causal = mask::block_causal_row_range(anchor, rows, row, window, row_window);
                        const auto whole = row_window ? mask::block_row_range(anchor, rows, row, window)
                                                      : mask::block_range(anchor, rows, window);
                        check(causal.begin == whole.begin && causal.end == anchor + row + 1U &&
                              causal.end <= whole.end && causal.contains(anchor + row) &&
                              !causal.contains(anchor + row + 1U) &&
                              skw::row_keys(anchor, rows, row, window, row_window, true).end == causal.end &&
                              skw::row_keys(anchor, rows, row, window, row_window, false).end == whole.end,
                              "causal row range: the bidirectional lower bound, ending at the row");
                    }
    std::printf("PASS causal block mask\n");
}

// ---- host drafter (spec::dflash::Drafter) ----

std::string tiny_config(unsigned block, unsigned layers, const char* causal, unsigned conv_taps = 2U) {
    std::string text = R"({"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
      "intermediate_size": 48, "vocab_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
      "use_sliding_window": true, "sliding_window": 6, "num_hidden_layers": )" + std::to_string(layers);
    if (causal != nullptr) text += std::string(R"(, "is_causal": )") + causal;
    text += R"(, "dflash_config": {"mask_token_id": 63, "target_layer_ids": [1, 2], "conv_kernel_size": )" +
        std::to_string(conv_taps) + R"(, "conv_group_size": 8, "block_size": )" + std::to_string(block) + "}}";
    return text;
}

class TinyTarget final : public dflash::Target {
public:
    explicit TinyTarget(std::uint32_t hidden) : hidden_(hidden), table_(64U * hidden), head_(64U * hidden) {
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<float> d(-1.0F, 1.0F);
        for (auto& x : table_) x = d(rng);
        for (auto& x : head_) x = d(rng);
    }
    void embed(std::uint32_t token, std::span<float> row) override {
        for (std::uint32_t i = 0; i < hidden_; ++i) row[i] = table_[std::size_t{token} * hidden_ + i];
    }
    [[nodiscard]] std::uint32_t vocab_out() const override { return 60U; }
    void head(std::span<const float> rows, std::uint32_t count, std::span<float> logits) override {
        for (std::uint32_t r = 0; r < count; ++r)
            for (std::uint32_t v = 0; v < 60U; ++v) {
                float s = 0.0F;
                for (std::uint32_t i = 0; i < hidden_; ++i)
                    s += rows[std::size_t{r} * hidden_ + i] * head_[std::size_t{v} * hidden_ + i];
                logits[std::size_t{r} * 60U + v] = s;
            }
        head_rows.assign(rows.begin(), rows.end());
    }
    std::vector<float> head_rows;  // the normalized block rows 1 .. k of the last pass

private:
    std::uint32_t hidden_;
    std::vector<float> table_, head_;
};

// The normalized hidden rows 1 .. block - 1 of one pass after `context` committed positions.
std::vector<float> hidden_rows(const std::string& json, unsigned context, unsigned threads = 2U) {
    const auto c = dflash::Config::from_json_text(json);
    TinyTarget target(c.hidden);
    // The weights do not depend on the block size or the mask: one seed, one set.
    dflash::Drafter drafter(c, dflash::synthetic_weights(c, 11U), target, threads);
    std::vector<float> taps(std::size_t{context} * c.tap_width());
    std::mt19937_64 rng(3);
    std::normal_distribution<float> d(0.0F, 1.0F);
    for (auto& x : taps) x = d(rng);
    drafter.append_context(taps, context);
    dflash::Draft draft;
    drafter.draft(5U, c.block - 1U, draft);
    check(draft.tokens.size() == c.block - 1U, "one proposal per block row after the anchor");
    return target.head_rows;
}

bool same_bits(const float* a, const float* b, std::size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void host_drafter_cases() {
    constexpr unsigned hidden = 32U;
    for (unsigned context : {1U, 3U, 9U}) {
        // Rows of a short block against the same rows of a long block.
        const auto causal8 = hidden_rows(tiny_config(8U, 2U, "true"), context);
        const auto causal4 = hidden_rows(tiny_config(4U, 2U, "true"), context);
        const auto whole8 = hidden_rows(tiny_config(8U, 2U, "false"), context);
        const auto whole4 = hidden_rows(tiny_config(4U, 2U, "false"), context);
        check(causal8.size() == 7U * hidden && causal4.size() == 3U * hidden, "head rows of the two blocks");
        check(same_bits(causal8.data(), causal4.data(), causal4.size()),
              "causal: a block row does not depend on the rows after it (bitwise)");
        check(!same_bits(whole8.data(), whole4.data(), whole4.size()),
              "bidirectional: a block row depends on the rows after it");
        check(!same_bits(causal8.data(), whole8.data(), whole8.size()), "the two masks give different rows");

        // One layer and one-tap filters (a two-tap filter also carries row r - 1, which differs): the last row
        // sees every block row under both masks.
        const auto causal1 = hidden_rows(tiny_config(8U, 1U, "true", 1U), context);
        const auto whole1 = hidden_rows(tiny_config(8U, 1U, "false", 1U), context);
        check(same_bits(causal1.data() + 6U * hidden, whole1.data() + 6U * hidden, hidden),
              "one layer: the last causal row equals the bidirectional last row (bitwise)");
        check(!same_bits(causal1.data(), whole1.data(), hidden), "one layer: an earlier row differs");

        // is_causal false, an absent key and the worker count change no bit.
        const auto absent = hidden_rows(tiny_config(8U, 2U, nullptr), context);
        check(same_bits(absent.data(), whole8.data(), whole8.size()), "an absent is_causal is the bidirectional form");
        const auto serial = hidden_rows(tiny_config(8U, 2U, "true"), context, 1U);
        check(same_bits(serial.data(), causal8.data(), causal8.size()), "causal rows do not depend on the workers");
    }
    std::printf("PASS host drafter: causal rows, bidirectional rows, one-layer last row parity\n");
}

// ---- scalar oracle (spec::reference::forward) ----

std::string oracle_config(unsigned layers, bool causal) {
    std::string types;
    for (unsigned i = 0U; i < layers; ++i) types += std::string(i ? "," : "") + "\"sliding_attention\"";
    return R"({"hidden_size":8,"intermediate_size":12,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":4,
        "vocab_size":16,"sliding_window":16,"rms_norm_eps":0.000001,"attention_bias":false,"hidden_act":"silu",
        "dtype":"bfloat16","num_target_layers":4,"rope_parameters":{"rope_theta":10000,"rope_type":"default"},
        "dflash_config":{"block_size":8,"conv_group_size":2,"conv_kernel_size":2,"selector_rank":2,
        "selector_top_k":3,"mask_token_id":7,"target_layer_ids":[1,4],"final_logit_softcapping":30,
        "selector_softcap_mode":"after_correction"},"num_hidden_layers":)" + std::to_string(layers) +
        ",\"layer_types\":[" + types + "],\"is_causal\":" + (causal ? "true" : "false") + "}";
}

using OracleWeights = std::map<std::string, std::vector<float>>;
OracleWeights oracle_weights(const sw::BlockDraftConfig& c) {
    OracleWeights w;
    std::mt19937_64 rng(23);
    for (const auto& [name, shape] : sw::block_draft_shapes(c)) {
        std::size_t n = 1U;
        for (const auto d : shape) n *= static_cast<std::size_t>(d);
        const bool gain = shape.size() == 1U;
        std::uniform_real_distribution<float> dist(gain ? 0.75F : -0.5F, gain ? 1.25F : 0.5F);
        auto& values = w[name];
        values.resize(n);
        for (auto& x : values) x = dist(rng);
    }
    return w;
}

ref::Matrix random_matrix(std::size_t rows, std::size_t cols, std::uint64_t seed) {
    ref::Matrix m(rows, cols);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> d(0.0, 1.0);
    for (auto& x : m.data) x = d(rng);
    return m;
}

ref::Matrix first_rows(const ref::Matrix& m, std::size_t rows) {
    ref::Matrix out(rows, m.cols);
    std::copy_n(m.data.begin(), rows * m.cols, out.data.begin());
    return out;
}

bool same_rows(const ref::Matrix& a, const ref::Matrix& b, std::size_t first, std::size_t count) {
    return std::memcmp(&a.data[first * a.cols], &b.data[first * b.cols], count * a.cols * sizeof(double)) == 0;
}

void oracle_cases() {
    const auto run = [](unsigned layers, bool causal, std::size_t block_rows) {
        const auto c = sw::parse_block_draft_config(oracle_config(layers, causal));
        check(c.causal == causal, "strict parser reads is_causal");
        const auto w = oracle_weights(c);
        const ref::Weights borrow = [&w](const std::string& name) { return std::span<const float>(w.at(name)); };
        const auto features = random_matrix(5U, c.hidden * c.target_layers.size(), 31U);
        const auto noise = first_rows(random_matrix(8U, c.hidden, 37U), block_rows);
        return ref::forward(c, borrow, features, noise, 3U);
    };
    const auto causal8 = run(2U, true, 8U), causal4 = run(2U, true, 4U);
    const auto whole8 = run(2U, false, 8U), whole4 = run(2U, false, 4U);
    check(same_rows(causal8, causal4, 0U, 4U), "oracle, causal: a block row does not depend on later rows");
    check(!same_rows(whole8, whole4, 0U, 4U), "oracle, bidirectional: a block row depends on later rows");
    // The strict config fixes two-tap filters, so the parity between the masks is stated on row 0: a causal row 0
    // sees the context and itself, which is all a bidirectional block of one row sees.
    const auto whole1 = run(2U, false, 1U);
    check(same_rows(causal8, whole1, 0U, 1U), "oracle: causal row 0 is the bidirectional one-row block");
    check(!same_rows(whole8, whole1, 0U, 1U), "oracle: bidirectional row 0 of a longer block differs");

    // No cap (final_logit_softcapping null) is admitted by the selector in either mode.
    auto c = sw::parse_block_draft_config(oracle_config(1U, true));
    const auto w = oracle_weights(c);
    const ref::Weights borrow = [&w](const std::string& name) { return std::span<const float>(w.at(name)); };
    const auto hidden = random_matrix(3U, c.hidden, 41U), logits = random_matrix(3U, c.vocab, 43U);
    c.softcap = 0.0;
    for (const bool post : {false, true}) {
        c.post_softcap = post;
        const auto picked = ref::select(c, borrow, hidden, logits, 1U);
        check(picked.path.size() == 3U && picked.ids.front().size() == c.top_k, "selector without a cap");
    }
    std::printf("PASS scalar oracle: causal rows, row-0 parity between the masks, selector without a cap\n");
}

// ---- split-KV window statement ----

void split_kv_statement_cases() {
    namespace rows = strix::attn::cache_rows;
    constexpr unsigned kv_heads = 2U, group = 8U, dim = 128U, heads = kv_heads * group, width = kv_heads * dim;
    constexpr float scale_log2 = 0.08838834764831845F * 1.4426950408889634F;
    double worst = 0.0;
    for (const unsigned window : {17U, 2047U})
        for (const unsigned anchor : {1U, 124U, 2049U})
            for (const bool row_window : {false, true})
                for (const unsigned block : {8U, 16U}) {
                    const unsigned slots = window + 2U * block + 16U;
                    std::mt19937_64 rng(anchor * 131U + window + block);
                    std::normal_distribution<float> d(0.0F, 1.0F);
                    std::vector<std::uint16_t> keys(std::size_t{slots} * width), values(keys.size());
                    for (auto& x : keys) x = rows::encode(d(rng));
                    for (auto& x : values) x = rows::encode(d(rng));
                    std::vector<float> q(std::size_t{block} * heads * dim);
                    for (auto& x : q) x = d(rng);
                    std::vector<float> causal(q.size()), cut(q.size());
                    skw::HostProblem p{q.data(), keys.data(), values.data(), causal.data(), block, kv_heads, group,
                                       dim, anchor, window, slots, row_window, scale_log2};
                    p.causal = true;
                    skw::host_reference(p);
                    for (unsigned row = 0U; row < block; ++row) {
                        // The same keys as a bidirectional block of row + 1 rows shows its last row. With the
                        // per-query window the lower bound is the row's own in both; with the anchored window it
                        // is the block's.
                        skw::HostProblem b = p;
                        b.causal = false;
                        b.rows = row + 1U;
                        b.output = cut.data();
                        skw::host_reference(b);
                        for (unsigned i = 0U; i < heads * dim; ++i) {
                            const auto at = std::size_t{row} * heads * dim + i;
                            worst = std::max(worst, static_cast<double>(std::fabs(causal[at] - cut[at])));
                        }
                    }
                }
    check(worst < 2e-4, "split-KV window statement: a causal row is the last row of the cut bidirectional block");
    std::printf("PASS split-KV window statement: causal rows (worst |delta| %.3g)\n", worst);
}

void cuda_causal_block_bounds_cases() {
    for (const auto& [heads, kv_heads] : {std::pair{32U, 8U}, std::pair{16U, 2U}}) {
        for (const unsigned window : {1U, 5U, 16U, 2048U}) {
            for (const unsigned block : {6U, 8U, 12U, 16U}) {
                dflash::Config c;
                c.hidden = 2048U;
                c.intermediate = 6144U;
                c.layers = 5U;
                c.heads = heads;
                c.kv_heads = kv_heads;
                c.head_dim = 128U;
                c.vocab = 248320U;
                c.block = block;
                c.window = window;
                c.embed_scale = 1.0F;
                c.causal_block = true;
                c.target_layers = {19U, 23U, 27U, 31U, 35U};

                const dflash::ResidentPlan plan(c, c.vocab, 256U, 16U, false);
                check(plan.row_window, "causal_block always plans row_window=true");
                check(plan.attention_window() == window, "causal_block preserves inclusive window");
                check(plan.ring_slots() == window + block, "causal_block ring_slots = window + block");
                // Device-position wrapped store admission: retained_window - row_window <= max_positions - rows.
                check(plan.attention_window() - 1U <= plan.ring_slots() - block,
                      "causal_block ring fits device-position wrapped store admission");

                for (const unsigned anchor : {0U, 1U, 7U, 124U, 2047U, 2048U, 2049U, 70001U}) {
                    const auto tile = mask::block_tile_range(anchor, block, plan.attention_window(), plan.row_window);
                    check(tile.begin == mask::window_lo(anchor, window),
                          "causal block tile begin matches window_lo(anchor, window)");
                    check(tile.end == anchor + block, "causal block tile end is anchor + block");
                    check(tile.end - tile.begin <= plan.ring_slots(),
                          "causal block live key span fits ring_slots");
                    check(tile.end - tile.begin <= window + block - 1U,
                          "causal block live key span fits tight ring window + block - 1");
                    for (unsigned row = 0U; row < block; ++row) {
                        const auto r = mask::block_causal_row_range(anchor, block, row, plan.attention_window(),
                                                                    plan.row_window);
                        check(r.begin >= tile.begin && r.end <= tile.end,
                              "causal row range stays inside loaded block tile range");
                        check(r.begin <= anchor && r.end == anchor + row + 1U,
                              "causal row keeps block prefix 0..row and excludes later block rows");
                        if (window >= block) {
                            check(r.begin == mask::window_lo(anchor + row, window),
                                  "when window >= block, causal row lower bound is window_lo(anchor + row, window)");
                            if (anchor + row + 1U >= window)
                                check(r.end - r.begin == window, "full sliding window covers exactly window keys");
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS causal block window and ring bounds (B in {6,8,12,16}, GQA 4/8)\n");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        real_config(argc > 1 ? argv[1] : nullptr);
        mask_cases();
        host_drafter_cases();
        oracle_cases();
        split_kv_statement_cases();
        cuda_causal_block_bounds_cases();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::printf("PASS dflash causal block tests\n");
    return 0;
}
