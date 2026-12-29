#pragma once

#include "strix/models/magi2/magi2_qwen_prompt.hpp"
#include "strix/weight/safetensors_index.hpp"

#include <utility>

namespace strix::magi2::qwen_text {
namespace st = weight::st_index;

struct Weight {
    std::string dtype;
    std::vector<st::U> shape;
    std::filesystem::path shard;
    st::U offset{}, bytes{}; // Absolute file offset and length for a range read.
};
using WeightMap = std::map<std::string, Weight>;

// Qwen3.5-27B residual after block 61, before final norm. Neither the
// remaining blocks nor the output, vision or draft heads participate.
inline WeightMap required_weights() {
    WeightMap result;
    std::string prefix = "model.language_model.";
    auto add = [&](const char* role, std::vector<st::U> shape, const char* dtype = "BF16") {
        result.emplace(prefix + role, Weight{dtype, std::move(shape), {}});
    };
    add("embed_tokens.weight", {248320, 5120});
    for (int i = 0; i <= qwen_capture_layer_index; ++i) {
        prefix = "model.language_model.layers." + std::to_string(i) + ".";
        add("input_layernorm.weight", {5120});
        add("post_attention_layernorm.weight", {5120});
        add("mlp.gate_proj.weight", {17408, 5120});
        add("mlp.up_proj.weight", {17408, 5120});
        add("mlp.down_proj.weight", {5120, 17408});
        if (i % 4 == 3) {
            add("self_attn.q_proj.weight", {12288, 5120});
            add("self_attn.k_proj.weight", {1024, 5120});
            add("self_attn.v_proj.weight", {1024, 5120});
            add("self_attn.o_proj.weight", {5120, 6144});
            add("self_attn.q_norm.weight", {256});
            add("self_attn.k_norm.weight", {256});
        } else {
            add("linear_attn.A_log", {48}, "F32");
            add("linear_attn.dt_bias", {48});
            add("linear_attn.conv1d.weight", {10240, 1, 4});
            add("linear_attn.in_proj_a.weight", {48, 5120});
            add("linear_attn.in_proj_b.weight", {48, 5120});
            add("linear_attn.in_proj_qkv.weight", {10240, 5120});
            add("linear_attn.in_proj_z.weight", {6144, 5120});
            add("linear_attn.norm.weight", {128}, "F32");
            add("linear_attn.out_proj.weight", {5120, 6144});
        }
    }
    return result;
}

namespace detail {
template<class ReadHeader>
WeightMap bind_weights(const st::Index& index, ReadHeader read_header) {
    auto result = required_weights();
    std::map<std::string, st::Header> headers;
    for (auto& [name, weight] : result) {
        const auto entry = index.weight_map.find(name);
        st::require(entry != index.weight_map.end(), "missing index entry: " + name);
        const auto& file = entry->second;
        st::require(file.ends_with(".safetensors") && file.find_first_of("/\\:") == std::string::npos &&
                    file.find('\0') == std::string::npos, "invalid encoder shard: " + file);
        auto [it, fresh] = headers.try_emplace(file);
        if (fresh) it->second = read_header(file);
        const auto& header = it->second;
        const auto found = header.tensors.find(name);
        st::require(found != header.tensors.end(), "missing shard tensor: " + name);
        const auto& tensor = found->second;
        st::require(tensor.dtype == weight.dtype, "wrong dtype: " + name);
        st::require(tensor.shape == weight.shape, "wrong shape: " + name);
        weight.shard = file;
        weight.offset = header.base + tensor.begin;
        weight.bytes = tensor.end - tensor.begin;
    }
    return result;
}
} // namespace detail

// Shard paths are relative to the checkpoint directory. The shared reader
// validates byte spans and file sizes without reading the tensor payloads.
inline WeightMap inspect(const std::filesystem::path& directory) {
    return detail::bind_weights(st::index(directory / "model.safetensors.index.json"),
                                [&](const auto& file) { return st::header(directory / file); });
}
} // namespace strix::magi2::qwen_text
