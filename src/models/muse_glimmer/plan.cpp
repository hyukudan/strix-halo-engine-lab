#include "strix/models/muse_glimmer/plan.hpp"
#include "strix/serve/json.hpp"
#include "attn_core/causal_gqa_reference.hpp"
#include "attn_core/rotary_reference.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace strix::models::muse_glimmer {
namespace {
using serve::Json;
using Path = std::filesystem::path;

std::string read(const Path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(input), {}};
}

const Json& field(const Json& value, const std::string& key) {
    const auto* item = value.find(key);
    if (!item) throw std::invalid_argument("Missing " + key);
    return *item;
}

void check(bool valid, const std::string& key) {
    if (!valid) throw std::invalid_argument("Unsupported Muse checkpoint field " + key);
}

void packed(const Json& q) {
    check(field(q, "group_size").as_int() == 256 &&
          field(q, "packing_order").as_string() == "low_nibble_even_col" &&
          field(q, "quant_axis").as_int() == -1, "fractional_q4");
}
} // namespace

std::shared_ptr<const serve::BpeTokenizer> tokenizer(const Path& directory) {
    auto bpe = serve::BpeTokenizer::load_hf_byte_bpe((directory / "tokenizer.json").string(), "<|end_of_text|>");
    check(bpe->pre() == "o200k" && bpe->vocab_size() == 202048 && bpe->eos_token() == 200001 &&
          bpe->find("<|begin_of_text|>") == 200000 && bpe->find("<|eom|>") == 200007 &&
          bpe->find("<|eot|>") == 200008, "tokenizer");
    return bpe;
}

unsigned Layer::first_key(unsigned position) const {
    return attn_core::mask::window_lo(position, window);
}

void Layer::reference_row(unsigned position, std::span<float> q, std::span<float> k,
                          std::span<const float> v, std::span<const float> gate,
                          std::span<float> keys, std::span<float> values, std::span<float> output) const {
    const bool half = q.size() == 2048;
    check((half || q.size() == 4096) && k.size() == (half ? 128U : 256U) && v.size() == k.size() && gate.size() == q.size() &&
          output.size() == q.size(), "attention row");
    if (theta != 0) {
        const attn_core::RotaryReferenceRow rope(128,position,theta);
        rope.apply_leading_split_half(q,128);
        rope.apply_leading_split_half(k,128);
    }
    attn_core::causal_gqa_reference({half ? 16U : 32U,half ? 1U : 2U,128,window}, {position,q,k,v,0,{},{}}, {keys,values}, output);
    for (unsigned i = 0; i < output.size(); ++i) output[i] = gated(output[i],gate[i]);
}

Plan inspect(const Path& directory) {
    const auto config = serve::parse_json(read(directory / "config.json"));
    const auto& c = field(config, "text_config");
    check(field(c, "model_type").as_string() == "muse_glimmer_text", "model_type");
    for (const auto& [key, expected] : std::map<std::string, double>{
             {"hidden_size",6656}, {"intermediate_size",19968}, {"num_hidden_layers",52},
             {"num_attention_heads",32}, {"num_key_value_heads",2}, {"head_dim",128},
             {"vocab_size",202048}, {"sliding_window",2048}, {"rms_norm_eps",1e-5},
             {"post_norm_eps",1e-8}, {"qk_scale_factor",3.87}, {"final_logit_softcapping",20},
             {"output_multiplier",0.19611613513818404}})
        check(field(c,key).as_double() == expected, key);
    check(!field(c,"tie_word_embeddings").as_bool() && !field(c,"attention_bias").as_bool() &&
          field(c,"hidden_activation").as_string() == "silu", "text_config");
    Plan plan{};
    plan.multiplier = static_cast<float>(field(c,"output_multiplier").as_double());
    plan.cap = static_cast<float>(field(c,"final_logit_softcapping").as_double());
    const auto& types = field(c,"layer_types").as_array();
    const auto& angles = field(c,"layer_rope_theta").as_array();
    check(types.size() == 52 && angles.size() == 52, "layer schedule");
    for (unsigned i = 0; i < 52; ++i) {
        const bool full = i % 4 == 3;
        check(types[i].as_string() == (full ? "full_attention" : "sliding_attention") &&
              angles[i].as_double() == (full ? 0 : 500000), "attention schedule");
        plan.layers.push_back({full ? 0U : 2048U, static_cast<float>(angles[i].as_double())});
    }
    const auto qat = serve::parse_json(read(directory / "qat_quantization_spec.json"));
    const auto& format = field(field(qat,"weights"),"format").as_string();
    plan.nvfp4 = format == "nvfp4";
    check(plan.nvfp4 || format == "fractional_q4", format);
    const auto quant = serve::parse_json(read(directory / (plan.nvfp4 ? "hf_quant_config.json" : "packed_quant_config.json")));
    if (!plan.nvfp4) packed(field(quant,"language_model"));
    const auto index = serve::parse_json(read(directory / "model.safetensors.index.json"));
    const auto& weights = field(index,"weight_map");
    auto add = [&](const std::string& name) {
        const auto& file = field(weights,name).as_string();
        check(Path(file).filename() == Path(file) && Path(file).extension() == ".safetensors" &&
              file.find_first_of(":/\\") == std::string::npos, name);
        plan.tensors.emplace(name,file);
    };
    auto matrix = [&](const std::string& name, bool mlp = false) {
        if (plan.nvfp4) {
            const auto& q = field(field(field(quant,"quantization"),"quantized_layers"),name);
            check(field(q,"group_size").as_int() == 16 &&
                  field(q,"quant_algo").as_string() == (mlp ? "NVFP4" : "W4A16_NVFP4"), name);
            if (mlp) add(name + ".input_scale");
        }
        add(name + (plan.nvfp4 ? ".weight" : ".weight_packed"));
        add(name + ".weight_scale");
        add(name + (plan.nvfp4 ? ".weight_scale_2" : ".weight_offset"));
    };
    matrix("lm_head");
    matrix("model.language_model.embed_tokens");
    add("model.language_model.norm.weight");
    for (unsigned i = 0; i < 52; ++i) {
        const auto prefix = "model.language_model.layers." + std::to_string(i) + ".";
        for (auto role : {"input", "post_attention", "pre_feedforward", "post_feedforward"})
            add(prefix + role + "_layernorm.weight");
        for (auto role : {"q","k","v","gate","o"}) matrix(prefix + "self_attn." + role + "_proj");
        for (auto role : {"gate","up","down"}) matrix(prefix + "mlp." + role + "_proj",true);
    }
    return plan;
}

spec::dflash::Config assistant(const Path& directory, bool nvfp4) {
    const auto text = read(directory / "config.json");
    auto c = spec::dflash::Config::from_json_text(text);
    // The assistant shares the embedding and head matrices. Its selector
    // consumes unscaled projections, independent of the target logit cap.
    const auto root = serve::parse_json(text);
    const auto& draft = field(root, "dflash_config");
    for (const auto* config : {&root, &draft}) {
        for (auto key : {"input_embedding_scale", "output_multiplier"})
            if (const auto* x = config->find(key); x && !x->is_null()) check(x->as_double() == 1, key);
        if (const auto* cap = config->find("final_logit_softcapping"); cap && !cap->is_null())
            check(cap->as_double() == 0, "draft logit cap");
    }
    const auto& layers = field(root, "layer_types").as_array();
    check(layers.size() == c.layers && std::ranges::all_of(layers, [](const auto& layer) {
        return layer.as_string() == "sliding_attention";
    }), "draft attention layers");
    check(c.hidden == 6656 && c.layers == 5 && c.intermediate == 19968 && c.heads == 32 &&
          c.kv_heads == 8 && c.head_dim == 128 && c.vocab == 202048 && c.window == 2048 &&
          !c.causal_block && c.block >= 16 && c.block <= 32 && c.mask_token == 201818 && c.conv_taps == 2 &&
          c.conv_group == 16 && c.selector_rank == 256 && c.selector_top_k == 16 &&
          c.target_layers == std::vector<std::uint32_t>{1,13,25,37,49}, "DFlash-2");
    if (nvfp4) {
        const auto quant = serve::parse_json(read(directory / "hf_quant_config.json"));
        const auto& q = field(quant,"quantization");
        check(field(q,"quant_algo").as_string() == "W4A16_NVFP4" &&
              field(q,"group_size").as_int() == 16, "draft weights");
    } else packed(serve::parse_json(read(directory / "packed_quant_config.json")));
    const auto index = serve::parse_json(read(directory / "model.safetensors.index.json"));
    const auto& weights = field(index,"weight_map");
    for (const auto& entry : spec::dflash::inventory(c)) {
        const auto& name = entry.first;
        auto verify = [&](const std::string& key) {
            check(field(weights,key).as_string() == "model.safetensors",key);
        };
        if (name == "fc.weight" || name.ends_with("_proj.weight")) {
            verify(name + (nvfp4 ? "" : "_packed"));
            verify(name + "_scale");
            verify(name + (nvfp4 ? "_scale_2" : "_offset"));
        } else verify(name);
    }
    return c;
}
} // namespace strix::models::muse_glimmer
