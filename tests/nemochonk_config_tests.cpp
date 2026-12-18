#include "strix/attn/dsa_mqa_traits.hpp"
#include "strix/attn/gdp_linear_attention.hpp"
#include "strix/model_description.hpp"
#include "strix/moe/latent_bottleneck.hpp"
#include "strix/serve/json.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <unordered_set>
namespace md = strix::model_description;
using strix::serve::Json;
namespace {
void require(bool ok, const std::string &reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
Json load(const char *path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), path);
    return strix::serve::parse_json_unique(std::string(std::istreambuf_iterator<char>(in), {}));
}
const Json &field(const Json &obj, std::string_view key) {
    auto p = obj.find(key);
    require(p != nullptr, std::string(key));
    return *p;
}
void compare(const md::Value &v, const Json &j, const std::string &path) {
    if (auto table = std::get_if<md::Value::Table>(&v.data)) {
        for (auto &[key, value] : *table)
            compare(value, field(j, key), path + "." + key);
    } else if (auto s = std::get_if<std::string>(&v.data))
        require(j.as_string() == *s, path);
    else if (auto b = std::get_if<bool>(&v.data))
        require(j.as_bool() == *b, path);
    else if (auto i = std::get_if<std::int64_t>(&v.data))
        require(j.as_int() == *i, path);
    else
        require(j.as_double() == std::get<double>(v.data), path);
}
void validate(const md::ModelDescription &spec, const Json &params, const Json &index) {
    compare(spec.fields.at("params"), params, "params");
    auto &pattern = field(params, "hybrid_layer_pattern").as_string();
    auto &dsa = field(params, "dsa");
    auto number = [](const Json &object, const char *key) {
        auto value = field(object, key).as_int();
        require(value > 0 && value <= UINT32_MAX, key);
        return static_cast<unsigned>(value);
    };
    strix::attn::DsaMqaTraits attention{number(params, "n_heads"),
                                        number(params, "n_kv_heads"),
                                        number(params, "head_dim"),
                                        number(dsa, "n_heads"),
                                        number(dsa, "head_dim"),
                                        number(dsa, "topk"),
                                        field(params, "nope").as_string() == "nope",
                                        field(dsa, "fp8_indexer").as_bool(),
                                        field(dsa, "fp8_kv_cache").as_bool()};
    require(attention.valid() && attention.fp8_indexer && attention.fp8_kv_cache && attention.n_heads == 32 &&
                attention.head_dim == 256,
            "MQA contract");
    auto &gdp = field(params, "gdp");
    strix::attn::gdp::State state({number(gdp, "n_qk_heads"), number(gdp, "qk_head_dim"),
                                   number(gdp, "v_head_dim"), number(gdp, "conv_kernel_size"),
                                   number(gdp, "num_householder"),
                                   static_cast<float>(field(field(gdp, "decay"), "lower_bound").as_double()),
                                   static_cast<float>(field(params, "norm_eps").as_double())});
    require(state.recurrent().size() == 40 * 128 * 64 && number(gdp, "n_v_heads") == 40, "GDP state");
    auto &routing = field(params, "moe");
    strix::moe::latent::Contract contract{
        number(params, "dim"),
        number(routing, "expert_latent_dim"),
        number(routing, "expert_hidden_dim"),
        number(routing, "num_experts"),
        number(routing, "num_experts_per_tok"),
        static_cast<float>(field(routing, "routed_scale").as_double()),
        static_cast<float>(field(params, "norm_eps").as_double()),
        static_cast<float>(field(params, "squared_relu_tanh_clamp_scale").as_double())};
    require(contract.dim == 5632 && contract.latent == 1536 && contract.hidden == 7168 &&
                contract.experts == 512 && contract.top_k == 10 && contract.scale == 3.16f,
            "latent MoE");
    for (auto key : {"drafter.depth", "drafter.policy.default_rows", "drafter.policy.window_rows"}) {
        auto v = spec.find(key);
        require(v && std::get<std::int64_t>(v->data) == 3, key);
    }
    require(pattern.size() == 92 && field(params, "n_layers").as_int() == 92, "slots");
    std::string consumers(92, '-');
    for (std::size_t i = 0; i < pattern.size(); ++i)
        if (pattern[i] == 'E') {
            require(i > 0 && (pattern[i - 1] == 'M' || pattern[i - 1] == '*'), "orphan expert");
            consumers[i - 1] = 'E';
        }
    auto ledger = strix::attn::IndexerSharing::parse(field(dsa, "sharing").as_string(), consumers);
    require(ledger.full == 12 && ledger.shared == 24, "sharing totals");
    std::unordered_set<std::string> remaining;
    for (auto &[name, shard] : field(index, "weight_map").as_object()) {
        require(!shard.as_string().empty(), name);
        remaining.insert(name);
    }
    auto expect = [&](const std::string &prefix, const char *group) {
        auto roles = spec.find(std::string("roles.") + group);
        require(roles != nullptr, group);
        for (auto &v : std::get<md::Value::Array>(roles->data)) {
            auto name = prefix + std::get<std::string>(v.data);
            require(remaining.erase(name) == 1, "missing " + name);
        }
    };

    auto moe = [&](const std::string &prefix) {
        expect(prefix, "moe");
        for (unsigned e = 0; e < contract.experts; ++e)
            expect(prefix + "experts." + std::to_string(e) + ".", "expert");
    };
    expect("", "root");
    int standalone = 0, dense = 0, routed = 0, implicit = 0;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        auto prefix = "layers." + std::to_string(i) + ".";
        if (pattern[i] == 'E') {
            ++implicit;
            continue;
        }
        if (pattern[i] == '-') {
            ++dense;
            expect(prefix, "dense");
            continue;
        }
        expect(prefix, "attention");
        expect(prefix, "connection");
        if (ledger.owner[i] == i) {
            require(pattern[i] == '*', "anchor");
            expect(prefix, "indexer");
        } else {
            require(pattern[i] == 'M', "GDP");
            expect(prefix, "gdp");
        }
        if (consumers[i] == 'E') {
            ++routed;
            moe(prefix);
            expect(prefix, "shortcut_and_writer");
        } else
            ++standalone;
    }
    require(standalone == 16 && dense == 4 && routed == 36 && implicit == 36, "trunk taxonomy");
    auto &mtp = field(params, "mtp");
    require(field(mtp, "depth").as_int() == 3 && field(mtp, "n_layers").as_int() == 1 &&
                field(mtp, "is_moe").as_bool() && field(field(mtp, "dsa"), "sharing").is_null(),
            "MTP-3");
    expect("mtp_layers.0.", "attention");
    expect("mtp_layers.0.", "indexer");
    moe("mtp_layers.0.");
    for (int i = 0; i < 30; ++i)
        expect("vision_encoder.transformer.layers." + std::to_string(i) + ".", "vision");
    if (!remaining.empty())
        throw std::runtime_error("unexpected " + *remaining.begin());
}
} // namespace
int main(int argc, char **argv) try {
    require(argc == 4, "usage: nemochonk_config_tests MODEL.toml PARAMS.json INDEX.json");
    auto spec = md::load(argv[1]);
    auto params = load(argv[2]), index = load(argv[3]);
    validate(spec, params, index);
    auto &entries = index.find("weight_map")->as_object();
    std::cout << entries.size() << " tensor names validated\n";
    index.set("weight_map", Json(Json::Object(entries.begin() + 1, entries.end())));
    try {
        validate(spec, params, index);
    } catch (const std::runtime_error &) {
        return 0;
    }
    throw std::runtime_error("missing tensor accepted");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
