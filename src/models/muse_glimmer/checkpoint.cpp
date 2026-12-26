#include "strix/models/muse_glimmer/checkpoint.hpp"
#include <stdexcept>
#include <set>

namespace strix::models::muse_glimmer {
namespace {
using Specs = std::vector<weight::TensorSpec>;
void matrix(Specs& specs, bool nv, const std::string& base, std::uint64_t n, std::uint64_t k,
            bool quantize_input = false, bool draft = false) {
    specs.push_back({base + (nv ? ".weight" : ".weight_packed"), "U8", {n,k/2}});
    if (nv) {
        specs.push_back({base + ".weight_scale","F8_E4M3",{n,k/16}});
        // The target W4A16 exporter retains a length-one axis. W4A4
        // and assistant global scales are rank-zero tensors.
        if (quantize_input || draft) specs.push_back({base + ".weight_scale_2","F32",{}});
        else specs.push_back({base + ".weight_scale_2","F32",{1}});
        if (quantize_input) specs.push_back({base + ".input_scale","F32",{}});
    } else {
        specs.push_back({base + ".weight_scale","F16",{n,k/256}});
        specs.push_back({base + ".weight_offset","F16",{n,k/256}});
    }
}
} // namespace

Checkpoint target_checkpoint(const std::filesystem::path& directory, const Plan& plan) {
    Checkpoint result{directory,plan.tensors,{}};
    auto& s = result.specs;
    const bool nv = plan.nvfp4;
    matrix(s,nv,"lm_head",202048,6656);
    matrix(s,nv,"model.language_model.embed_tokens",202048,6656);
    s.push_back({"model.language_model.norm.weight","BF16",{6656}});
    for (unsigned i = 0; i < 52; ++i) {
        const auto layer = "model.language_model.layers." + std::to_string(i) + ".";
        for (auto role : {"input","post_attention","pre_feedforward","post_feedforward"})
            s.push_back({layer + role + "_layernorm.weight","BF16",{6656}});
        for (auto role : {"q","gate"}) matrix(s,nv,layer+"self_attn."+role+"_proj",4096,6656);
        for (auto role : {"k","v"}) matrix(s,nv,layer+"self_attn."+role+"_proj",256,6656);
        matrix(s,nv,layer+"self_attn.o_proj",6656,4096);
        for (auto role : {"gate","up"}) matrix(s,nv,layer+"mlp."+role+"_proj",19968,6656,true);
        matrix(s,nv,layer+"mlp.down_proj",6656,19968,true);
    }
    return result;
}

Checkpoint draft_checkpoint(const std::filesystem::path& directory, bool nv) {
    Checkpoint result{directory,{},{}};
    for (const auto& [name,shape] : spec::dflash::inventory(assistant(directory,nv))) {
        if (name == "fc.weight" || name.ends_with("_proj.weight"))
            matrix(result.specs,nv,name.substr(0,name.size()-7),shape.at(0),shape.at(1),false,true);
        else result.specs.push_back({name,"BF16",shape});
    }
    for (const auto& spec : result.specs) result.files.emplace(spec.name,"model.safetensors");
    return result;
}

weight::TensorLookup Checkpoint::open() const {
    std::set<std::string> shards;
    for (const auto& spec : specs) {
        const auto& file = files.at(spec.name);
        if (file.find_first_of(":/\\") != std::string::npos ||
            std::filesystem::path(file).extension() != ".safetensors")
            throw std::invalid_argument("Invalid shard " + file);
        shards.insert(file);
    }
    for (const auto& file : shards)
        if (!std::filesystem::is_regular_file(directory/file) || std::filesystem::file_size(directory/file) < 10)
            throw std::runtime_error("Missing or short shard " + (directory/file).string());
    weight::TensorIndex selected;
    selected.container = weight::Container::safetensors;
    selected.schema = "safetensors@1";
    for (const auto& file : shards) {
        weight::TensorIndex index;
        if (auto status = weight::load_safetensors(directory/file,index); !status)
            throw std::runtime_error(file + ": " + status.detail);
        for (auto& tensor : index.tensors) {
            const auto it = files.find(tensor.name);
            if (it == files.end()) continue;
            if (it->second != file) throw std::runtime_error("Wrong shard for " + tensor.name);
            selected.tensors.push_back(std::move(tensor));
        }
    }
    weight::TensorLookup lookup;
    if (auto status = lookup.bind(std::move(selected),{weight::Container::safetensors,"safetensors@1",specs,{}}); !status)
        throw std::runtime_error(status.detail);
    return lookup;
}
} // namespace strix::models::muse_glimmer
