#pragma once

#include "strix/weight/gguf_metadata.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace strix::vision {

// Admission shared by GGUF image towers. Each family supplies its existing
// diagnostic function, activation, merge policy and remaining tensor schema.
struct GgufProjector {
    const gguf::FileInfo& info;
    void (&require)(bool, const std::string&);

    [[nodiscard]] const gguf::MetadataEntry& field(const std::string& key) const {
        const auto* entry = info.find_metadata(key);
        require(entry != nullptr, "missing metadata " + key);
        return *entry;
    }

    [[nodiscard]] std::uint32_t u32(const std::string& key) const {
        const auto& e = field(key);
        require(e.unsigned_value.has_value(), "metadata " + key + " must be unsigned");
        const auto value = weight::gguf_u32(&e);
        require(value.has_value(), "metadata " + key + " is out of range");
        return *value;
    }

    [[nodiscard]] float f32(const std::string& key) const {
        const auto& e = field(key);
        require(e.floating_value.has_value(), "metadata " + key + " must be a float");
        return static_cast<float>(*e.floating_value);
    }

    [[nodiscard]] bool flag(const std::string& key) const {
        const auto* e = info.find_metadata(key);
        if (!e) return false;
        require(e->boolean_value.has_value(), "metadata " + key + " must be a boolean");
        return *e->boolean_value;
    }

    enum class Channels { rgb, at_least_rgb };
    [[nodiscard]] std::array<float, 3> rgb(const std::string& key, Channels channels) const {
        const auto& e = field(key);
        const bool extra = channels == Channels::at_least_rgb;
        require(e.array_length && *e.array_length == e.floating_array.size() &&
                (extra ? *e.array_length >= 3 : *e.array_length == 3),
                "metadata " + key + " must be a float array of " + (extra ? "at least " : "") + "3 values");
        return {static_cast<float>(e.floating_array[0]), static_cast<float>(e.floating_array[1]),
                static_cast<float>(e.floating_array[2])};
    }

    void validate_type(const std::string& projector) const {
        const auto text = [&](const std::string& key) -> const std::string& {
            const auto& e = field(key);
            require(e.string_value.has_value(), "metadata " + key + " must be a string");
            return *e.string_value;
        };
        require(text("general.architecture") == "clip", "general.architecture must be clip");
        require(text("clip.projector_type") == projector, "clip.projector_type must be " + projector);
        require(flag("clip.has_vision_encoder"), "the file has no vision encoder");
        require(!flag("clip.has_audio_encoder"), "a file with an audio encoder is not supported");
    }

    template<class Config>
    void read_dimensions(Config& c) const {
        c.layers = u32("clip.vision.block_count");
        c.width = u32("clip.vision.embedding_length");
        c.heads = u32("clip.vision.attention.head_count");
        c.mlp_width = u32("clip.vision.feed_forward_length");
        c.projection = u32("clip.vision.projection_dim");
        c.patch = u32("clip.vision.patch_size");
    }

    template<class Config>
    void validate_dimensions(const Config& c) const {
        require(c.layers > 0 && c.layers <= 256, "block_count is out of range");
        require(c.heads > 0 && c.width > 0 && c.width <= 16384 && c.width % c.heads == 0,
                "width must be a multiple of the head count");
        require(c.head_dim() % 4U == 0, "head dimension must be a multiple of 4 (two rotary axes)");
        require(c.mlp_width > 0 && c.mlp_width <= 65536, "feed_forward_length is out of range");
        require(c.projection > 0 && c.projection <= 65536, "projection_dim is out of range");
        require(c.patch > 0 && c.patch <= 64, "patch_size is out of range");
        require(c.merge > 0 && c.merge <= 8, "spatial_merge_size is out of range");
    }

    [[nodiscard]] std::map<std::string, const gguf::TensorInfo*> tensors() const {
        std::map<std::string, const gguf::TensorInfo*> have;
        for (const auto& t : info.tensors) {
            require(have.emplace(t.name, &t).second, "duplicate tensor " + t.name);
            require(t.ggml_type == 0 || t.ggml_type == 1 || t.ggml_type == 30,
                    "tensor " + t.name + " must be stored as F32, F16 or BF16 (a quantized projector file is not supported)");
        }
        return have;
    }
};

} // namespace strix::vision
