#include "strix/models/magi2/magi2_qwen_text_weights.hpp"

#include <cassert>
#include <chrono>

namespace qt = strix::magi2::qwen_text;
namespace st = strix::weight::st_index;

int main() {
    const std::string tap = "model.language_model.layers.61.linear_attn.A_log";
    const std::string tail = "model.language_model.layers.62.input_layernorm.weight";
    const auto dir = std::filesystem::temp_directory_path() /
        ("magi2-text-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(dir)) return 1;
    const auto path = dir / "tap.safetensors";
    const auto manifest = dir / "model.safetensors.index.json";
    const std::string json = "{\"pad\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]},\"" +
        tap + "\":{\"dtype\":\"F32\",\"shape\":[48],\"data_offsets\":[8,200]}}";
    {
        std::ofstream out(path, std::ios::binary);
        for (unsigned i = 0; i < 8; ++i)
            out.put(static_cast<char>((static_cast<st::U>(json.size()) >> (8 * i)) & 255));
        out << json << std::string(200, '\0');
        std::ofstream(manifest) << "{\"weight_map\":{\"" << tap << "\":\"tap.safetensors\"}}";
    }
    auto index = st::index(manifest);
    auto header = st::header(path);
    std::filesystem::remove(path);
    std::filesystem::remove(manifest);
    std::filesystem::remove(dir);

    // Keep the large matrices metadata-only in this CPU fixture.
    st::Header rest;
    for (const auto& [name, spec] : qt::required_weights()) {
        if (name == tap) continue;
        index.weight_map.emplace(name, "rest.safetensors");
        rest.tensors.emplace(name, st::Tensor{spec.dtype, spec.shape});
    }
    index.weight_map.emplace(tail, "unused.safetensors");
    auto bind = [&] {
        return qt::detail::bind_weights(index, [&](const std::string& file) {
            assert(file == "tap.safetensors" || file == "rest.safetensors");
            return file == "tap.safetensors" ? header : rest;
        });
    };
    const auto weights = bind();
    assert(weights.size() == 824 && !weights.contains(tail));
    const auto& w = weights.at(tap);
    assert(w.shard == path.filename() && w.offset == json.size() + 16 && w.bytes == 192);
    assert(w.dtype == "F32" && w.shape == std::vector<st::U>{48});
    assert((weights.at("model.language_model.layers.59.self_attn.q_proj.weight").shape ==
            std::vector<st::U>{12288, 5120}));
    auto reject = [&](const std::string& reason) {
        try {
            (void)bind();
            assert(false);
        } catch (const std::runtime_error& error) {
            assert(error.what() == reason + tap);
        }
    };
    auto& t = header.tensors.at(tap);
    t.shape = {1, 48};
    reject("wrong shape: ");
    t.shape = {48};
    t.dtype = "BF16";
    reject("wrong dtype: ");
    header.tensors.erase(tap);
    reject("missing shard tensor: ");
    index.weight_map.erase(tap);
    reject("missing index entry: ");
}
