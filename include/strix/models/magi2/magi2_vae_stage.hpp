#pragma once

#include "strix/models/magi2/magi2_model_paths.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace strix::magi2 {

enum class VaeCodec { Wan22, TurboVAED, Ear };

struct VaeAsset {
    VaeCodec codec;
    std::filesystem::path weights;
    std::filesystem::path audio_stats{};
};

namespace vae_detail {
namespace fs = std::filesystem;

inline fs::path file(const fs::path& path, const fs::path& relative, std::string_view role) {
    if (!path.empty() && path.native().find(fs::path::value_type{}) == fs::path::string_type::npos) {
        auto resolved = fs::is_directory(path) ? path / relative : path;
        if (fs::is_regular_file(resolved)) return resolved;
    }
    throw std::runtime_error(std::string(role) + ": expected regular checkpoint file");
}

// Inspect only the first local ZIP header and pickle prefix. Never deserialize
// checkpoint objects during admission. Sizes identify the supported exports.
inline void checkpoint(const fs::path& path, std::uintmax_t bytes, std::string_view entry) {
    std::ifstream in(path, std::ios::binary);
    std::array<unsigned char, 30> h{};
    auto invalid = [&] { throw std::runtime_error("Invalid MAGI-2 checkpoint: " + path.string()); };
    if (fs::file_size(path) != bytes || !in.read(reinterpret_cast<char*>(h.data()), 30))
        invalid();
    auto word = [&](std::size_t i) { return h[i] + 256 * h[i + 1]; };
    if (word(0) != 0x4b50 || word(2) != 0x0403 || (word(6) & 1) || word(8) != 0 ||
        static_cast<std::size_t>(word(26)) != entry.size() ||
        weight::st_index::read_bytes(in, entry.size()) != entry)
        invalid();
    in.seekg(word(28), std::ios::cur);
    if (in.get() != 0x80 || in.get() != 2) invalid();
}

inline void validate(const VaeAsset& asset) {
    using namespace weight::st_index;
    if (asset.codec == VaeCodec::Wan22) {
        checkpoint(asset.weights, 2818839170ULL, "Wan2.2_VAE/data.pkl");
    } else if (asset.codec == VaeCodec::TurboVAED) {
        const auto h = header(asset.weights);
        require(h.tensors.size() == 80 && h.size - h.base == 428491568 &&
                h.tensors.contains("decoder.conv_in.conv.weight") &&
                h.tensors.at("decoder.conv_in.conv.weight").shape == std::vector<U>{512, 48, 3, 3, 3},
                "invalid TurboVAED layout");
        for (const auto& [name, t] : h.tensors)
            require(name.starts_with("decoder.") && t.dtype == "F32" && t.begin < t.end,
                    "invalid TurboVAED tensor");
    } else {
        checkpoint(asset.weights, 591453838, "ear_vae_44k/data.pkl");
        const auto h = header(asset.audio_stats);
        require(h.tensors.size() == 2, "invalid audio latent statistics");
        for (auto key : {"mean", "std"})
            require(h.tensors.contains(key) && h.tensors.at(key).dtype == "F32" &&
                    h.tensors.at(key).shape == std::vector<U>{64}, "expected F32[64] audio statistic");
    }
}
struct Assets {
    std::optional<VaeAsset> wan;
    VaeAsset turbo;
    std::optional<VaeAsset> ear;
};

inline Assets preflight(GenerationMode mode, const ModelPaths& paths, bool audio, bool visual = true) {
    if (!video_output(mode) && mode != GenerationMode::T2I && mode != GenerationMode::I2I)
        throw std::invalid_argument("Unknown MAGI-2 generation mode");

    // Preflight metadata only. Payload residency is scoped to execute().
    std::optional<VaeAsset> wan, ear;
    if (needs_reference(mode) && (mode != GenerationMode::R2V || visual)) {
        wan = VaeAsset{VaeCodec::Wan22, file(paths.wan22_vae, "Wan2.2_VAE.pth", "Wan2.2")};
        validate(*wan);
    }
    const VaeAsset turbo{VaeCodec::TurboVAED, file(paths.turbo_vaed, "model.safetensors", "TurboVAED")};
    validate(turbo);
    if (audio && video_output(mode)) {
        if (!fs::is_directory(paths.magi2_dir))
            throw std::runtime_error("Missing MAGI-2 audio statistics directory");
        ear = VaeAsset{VaeCodec::Ear, file(paths.ear_vae, "pretrained_weight/ear_vae_44k.pyt", "EAR_VAE"),
                       file(paths.magi2_dir, "audio_latent_stats.safetensors", "audio statistics")};
        validate(*ear);
    }

    return {wan, turbo, ear};
}

template<class Binding, class Action>
void with_codec(Binding& binding, const VaeAsset& asset, Action action) {
    static_assert(noexcept(binding.release(asset.codec)));
    struct Guard {
        Binding& owner;
        VaeCodec codec;
        ~Guard() { owner.release(codec); }
    } guard{binding, asset.codec};
    binding.load(asset);
    action();
}

template<class Binding>
void execute(Binding& binding, const VaeAsset& asset) {
    with_codec(binding, asset, [&] {
        if (asset.codec == VaeCodec::Wan22) binding.encode();
        else binding.decode();
    });
}

} // namespace vae_detail

// The binding owns inputs and outputs across calls. release must tolerate
// partial loads. The denoise callback must release the DiT before returning.
template<class Binding, class Denoise>
void run_vae_stages(GenerationMode mode, const ModelPaths& paths, bool audio,
                    Binding& binding, Denoise&& denoise) {
    using namespace vae_detail;
    const auto assets = preflight(mode, paths, audio);
    if (assets.wan) execute(binding, *assets.wan);
    denoise();
    execute(binding, assets.turbo);
    if (assets.ear) execute(binding, *assets.ear);
}

} // namespace strix::magi2
