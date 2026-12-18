#pragma once

#include "../src/deepseek41/vision_adapter.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder_cuda.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "strix/vision/image.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace strix::ds41::replica_serve {

// Keep the tower and its projector views alive across stateless worker requests.
struct VisionTower {
    struct Asset {
        vision::GgufWeights source;
        deepseek41::VisionModel model;
        std::string digest;
    };

    template<class Config>
    static Asset open(const std::filesystem::path& path, const Config& target) {
        // Use the family admission hook when built with the indexed checkpoint reader.
        if constexpr (requires { load_vision_asset(path, &target); }) {
            auto [source, model, digest] = load_vision_asset(path, &target);
            return {std::move(source), std::move(model), std::move(digest)};
        } else {
            if (std::filesystem::is_directory(path))
                throw std::invalid_argument("vision directory needs the indexed checkpoint reader");
            vision::GgufWeights source(path, deepseek41::vision_reader_limits());
            auto model = deepseek41::validate_vision(source.info());
            deepseek41::require_vision_matches_target(model.config, target);
            const auto sha = sha256_bytes_fast(std::span<const std::byte>(source.bytes()));
            deepseek41::admit_vision_file(model.config, source.bytes().size(), sha);
            return {std::move(source), std::move(model), model_content_identity_hex(sha)};
        }
    }

    Asset asset;
    deepseek41::VisionAdapter adapter;
    vision::EncoderWeights weights;
    vision::CudaEncoder encoder;

    VisionTower(const std::filesystem::path& path, const deepseek41::Config& target, bool tensor)
        : asset(open(path, target)), adapter(asset.model.config, asset.digest),
          encoder(adapter.config(), vision::CudaEncoderOptions{160U << 20U, tensor}) {
        adapter.bind(asset.source, weights);
        encoder.load(weights);
        for (const auto& pair : adapter.projector_linears()) encoder.prepare_linear(pair.first, pair.second);
    }

    // The sequence already includes the image span. Its exact length is checked
    // before prefill, so --chat-prompt cannot silently truncate the image.
    session::EmbedSplice project(const std::string& path, std::span<const std::uint32_t> tokens) {
        const auto id = asset.model.config.image_token_id;
        const auto first = std::find(tokens.begin(), tokens.end(), id);
        const auto end = std::find_if(first, tokens.end(), [=](auto t) { return t != id; });
        if (first == end || std::find(end, tokens.end(), id) != tokens.end())
            throw std::invalid_argument("--image requires one contiguous image token span");
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const std::streamoff n = in.tellg();
        if (n <= 0 || static_cast<std::uint64_t>(n) > vision::DecodeLimits{}.max_bytes)
            throw std::invalid_argument("cannot read image or image exceeds the decoder byte limit");
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(n));
        if (!in.seekg(0).read(reinterpret_cast<char*>(bytes.data()), n))
            throw std::invalid_argument("short image read");
        vision::PatchGrid grid;
        try {
            grid = adapter.patches(vision::decode(bytes));
        } catch (const vision::ImageError& e) {
            throw std::invalid_argument(e.what());
        }
        if (adapter.layout(grid).rows() != static_cast<std::size_t>(end - first))
            throw std::invalid_argument("image span length differs from the projected image layout");
        const auto rows = vision::encode_cached(adapter, encoder, weights, nullptr, vision::Digest{}, grid).rows;
        session::EmbedSplice out;
        out.width = rows->width;
        out.keep = rows;
        out.segments.push_back({static_cast<std::uint32_t>(first - tokens.begin()), rows->rows, rows->bf16.data(), true});
        out.validate(tokens.size(), asset.model.config.projection_size);
        return out;
    }
};

}  // namespace strix::ds41::replica_serve
