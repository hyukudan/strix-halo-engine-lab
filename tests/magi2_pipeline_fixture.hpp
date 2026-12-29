#pragma once

#include "strix/models/magi2/magi2_pipeline.hpp"
#include "magi2_vae_fixtures.hpp"
#include "wfmt/gguf_test_builder.hpp"

#include <cassert>
#include <chrono>

namespace magi2_fixtures {
using namespace strix::magi2;

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("magi2-pipeline-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ModelPaths paths{root, root / "text.gguf", root, root / "ear", root / "wan", {}};

    Fixture() {
        if (!fs::create_directory(root)) throw std::runtime_error("fixture directory");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    void prepare() const {
        Builder builder;
        builder.str("general.architecture", "qwen35");
        builder.u32("qwen35.block_count", 64);
        builder.u32("qwen35.embedding_length", 5120);
        builder.tensor("test.weight", {1}, 0, 4);
        const auto data = builder.build();
        check(parse(data).metadata_count == 3, "text metadata");
        std::ofstream(paths.text_encoder, std::ios::binary) << data;
        turbo(root / "model.safetensors");
        std::ofstream(root / "model.safetensors.index.json") << R"({"metadata":{"total_size":41},"weight_map":{
            "p.weight":"d.safetensors","p.comfy_quant":"d.safetensors",
            "p.weight_scale":"d.safetensors","p.weight_scale_2":"d.safetensors"}})";
        std::string json = R"({
            "p.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
            "p.weight_scale":{"dtype":"F8_E4M3","shape":[2,1],"data_offsets":[4,6]},
            "p.comfy_quant":{"dtype":"U8","shape":[19],"data_offsets":[6,25]},
            "p.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[25,41]}})";
        while (json.size() % 8) json += ' ';
        tensors(root / "d.safetensors", json, 41);
    }
};

} // namespace magi2_fixtures
