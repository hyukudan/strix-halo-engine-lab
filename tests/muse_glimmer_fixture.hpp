#pragma once
#include "strix/models/muse_glimmer/checkpoint.hpp"
#include <fstream>
#include <chrono>

namespace muse_fixture {
inline const std::string a = "model.language_model.layers.0.self_attn.o_proj.weight_packed";
inline const std::string b = "model.language_model.layers.0.self_attn.q_proj.weight_packed";
struct Fixture {
    std::filesystem::path dir = std::filesystem::current_path() /
        ("muse-fixture-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    strix::models::muse_glimmer::Checkpoint checkpoint{dir,
        {{a,"a.safetensors"},{b,"b.safetensors"}},
        {{a,"U8",{8,32}},{b,"U8",{8,32}}}};

    Fixture() {
        if (!std::filesystem::create_directory(dir)) throw std::runtime_error("fixture directory");
        for (const auto& [name,file] : checkpoint.files) {
            const std::string header = "{\"" + name + R"(":{"dtype":"U8","shape":[8,32],"data_offsets":[0,256]},"vision":{"dtype":"U8","shape":[1024],"data_offsets":[256,1280]}})";
            std::ofstream out(dir/file,std::ios::binary);
            const std::uint64_t size = header.size();
            out.write(reinterpret_cast<const char*>(&size),8);
            out << header;
            for (int i = 0; i < 256; ++i) out.put(static_cast<char>(name == a ? i : 255-i));
            out << std::string(1024,'v');
            out.close();
            if (!out) throw std::runtime_error("fixture write");
        }
    }
    ~Fixture() {
        std::error_code ec;
        for (const auto& item : checkpoint.files) std::filesystem::remove(dir/item.second,ec);
        std::filesystem::remove(dir,ec);
    }
};
}
