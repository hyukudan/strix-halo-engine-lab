#pragma once

#include "strix/weight/safetensors_index.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::magi2 {

enum class GenerationMode { T2V, I2V, R2V };

struct ModelPaths {
    std::filesystem::path magi2_dir, text_encoder, turbo_vaed, ear_vae, wan22_vae;
    std::filesystem::path config_json;
};

// Populate overrides from CLI flags. config_json selects the optional flat JSON
// object. Resolve names only, leaving file access to the staged loaders.
inline ModelPaths resolve_model_paths(GenerationMode mode, ModelPaths overrides = {}) {
    using Path = std::filesystem::path;
    auto environment = [](const char* name) -> Path {
#ifdef _MSC_VER
        wchar_t* buffer = nullptr;
        std::size_t length = 0;
        if (_wdupenv_s(&buffer, &length, Path(name).c_str()) != 0)
            throw std::runtime_error(std::string("Cannot read ") + name);
        std::unique_ptr<wchar_t, decltype(&std::free)> value(buffer, &std::free);
        if (value)
            return Path(value.get());
#else
        if (const char* value = std::getenv(name))
            return Path(value);
#endif
        return {};
    };
    if (overrides.config_json.empty())
        overrides.config_json = environment("STRIX_MAGI2_CONFIG_JSON");

    weight::st_index::Json config;
    if (!overrides.config_json.empty()) {
        std::ifstream input(overrides.config_json, std::ios::binary);
        try {
            if (!input)
                throw std::runtime_error("cannot open file");
            std::string data(std::istreambuf_iterator<char>{input}, {});
            config = weight::st_index::Parser(data).read();
            if (config.kind != '{')
                throw std::runtime_error("expected JSON object");
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("config_json " + overrides.config_json.string() +
                                     ": " + error.what());
        }
    }

    std::string missing;
    auto resolve = [&](Path& path, const char* key, const char* variable, bool required = true) {
        if (!path.empty())
            return;
        if (auto it = config.fields.find(key); it != config.fields.end()) {
            const auto& value = it->second;
            if (value.kind != '"' || value.value.find('\0') != std::string::npos)
                throw std::runtime_error(std::string("Invalid path in config_json: ") + key);
            path = Path(std::u8string(value.value.begin(), value.value.end()));
        }
        if (path.empty())
            path = environment(variable);
        if (required && path.empty())
            missing += std::string(missing.empty() ? "" : ", ") + key + " (" + variable + ")";
    };
    resolve(overrides.magi2_dir, "magi2_dir", "STRIX_MAGI2_DIR");
    resolve(overrides.text_encoder, "text_encoder", "STRIX_MAGI2_TEXT_ENCODER");
    resolve(overrides.turbo_vaed, "turbo_vaed", "STRIX_MAGI2_TURBO_VAED");
    resolve(overrides.ear_vae, "ear_vae", "STRIX_MAGI2_EAR_VAE");
    resolve(overrides.wan22_vae, "wan22_vae", "STRIX_MAGI2_WAN22_VAE", mode != GenerationMode::T2V);
    if (!missing.empty())
        throw std::runtime_error("Missing required MAGI-2 paths: " + missing);
    return overrides;
}

} // namespace strix::magi2
