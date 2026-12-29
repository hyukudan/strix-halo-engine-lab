#include "strix/models/magi2/magi2_t2v.hpp"
#include <sstream>
using namespace strix::magi2;
using namespace strix::magi2::t2v;

// Linux sparse files. No payload reads or model assets needed.
struct Shard {
    std::ostringstream header, index;
    Bytes bytes = 0;
    void add(const std::string &k, std::string_view dtype, const Shape &dims) {
        Bytes size = dtype == "F32" ? 4 : 1;
        if (bytes) {
            header << ',';
            index << ',';
        }
        index << '"' << k << "\":\"dit.safetensors\"";
        header << '"' << k << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
        for (size_t i = 0; i < dims.size(); ++i) {
            header << (i ? "," : "") << dims[i];
            size *= dims[i];
        }
        header << "],\"data_offsets\":[" << bytes << ',' << bytes + size << "]}";
        bytes += size;
    }
    void save(const fs::path &path) {
        auto json = "{" + header.str() + "}";
        while (json.size() % 8)
            json += ' ';
        Bytes n = json.size();
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.write(reinterpret_cast<const char *>(&n), 8) << json;
        out.seekp(std::streamoff(n + 8 + bytes - 1));
        out.put(0);
        out.close();
    }
};
int main() {
    if (!fs::is_empty(fs::current_path()))
        return 2;
    Shard dit_shard, vae;
    for (bool floats : {true, false})
        schema([&](const std::string &key, std::string_view type, const Shape &shape) {
            if ((type == "F32") == floats)
                dit_shard.add(key, type, shape);
        });
    if (dit_shard.bytes != tensor_bytes)
        return 1;
    dit_shard.save("dit.safetensors");
    std::ofstream("model.safetensors.index.json") << "{\"metadata\":{\"total_size\":" << tensor_bytes
                                                  << "},\"weight_map\":{" << dit_shard.index.str() << "}}";
    for (auto &[key, shape] : turbo_detail::layout())
        vae.add(key, "F32", shape);
    vae.save("turbovaed.safetensors");
    std::ofstream("magi2.json") << R"({
        "arch_config":{"moe_config":{"num_heads":16,"num_experts":256,"top_k":8,"route_scale":5.16},
        "num_layers":40,"video_in_channels":48,"audio_in_channels":64,"mhc_config":{"num_stream":4},
        "use_multimodal_rope":true},
        "evaluation_config":{"num_inference_steps":16,"shift":7,"audio_shift":3,
        "data_proxy_config":{"audio_latent_fps":43.066,"time_pos_fps":5}}})";
    std::ofstream("prompt", std::ios::binary).seekp(5120 * 4 - 1).put(0);
}
