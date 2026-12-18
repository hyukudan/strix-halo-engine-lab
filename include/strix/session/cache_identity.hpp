#pragma once

#include "strix/model_content_hash.hpp"

#include <algorithm>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::session {

// File locations are local deployment details. Inside a pack the relative
// names identify the tensors, so preserve those names and hash every member.
[[nodiscard]] inline std::string cache_asset_digest(const std::filesystem::path& asset) {
    return model_content_identity_hex(std::filesystem::is_directory(asset)
        ? pack_content_identity(asset) : sha256_file_content(asset));
}

[[nodiscard]] inline ModelContentIdentity cache_text_digest(std::string_view text) {
    return sha256_bytes(std::as_bytes(std::span(text)));
}

// Freeze the same producer at peer admission and disk admission. The model
// digest covers the complete checkpoint including any embedded tokenizer.
struct CacheIdentity {
    ModelContentIdentity model;
    std::string producer;

    bool operator==(const CacheIdentity&) const = default;

    [[nodiscard]] ModelContentIdentity state_key(std::string_view layout) const {
        if (!model.valid() || producer.empty() || layout.empty())
            throw std::invalid_argument("missing cache model, producer or state layout");
        return cache_text_digest("strix-state-key-v2|" + model_content_identity_hex(model) + "|" +
                                 std::to_string(producer.size()) + ":" + producer + "|" + std::string(layout));
    }

    // Require the target's own loader record. A different file could have
    // been installed at the same path between the peer hello and the load.
    template<class Producer>
    [[nodiscard]] static CacheIdentity from_loaded(const std::filesystem::path& target,
                                                    const LoaderSnapshot& loaded, Producer producer_text) {
        const auto path = std::filesystem::absolute(target);
        const auto record = std::ranges::find(loaded, path, &LoadedFile::path);
        if (record == loaded.end()) throw ModelContentChanged("missing target loader snapshot for cache admission");
        verify_loader_snapshot(loaded);
        CacheIdentity result{sha256_file_content(path, record->identity), producer_text()};
        verify_loader_snapshot(loaded);
        return result;
    }

    void require_match(const CacheIdentity& loaded) const {
        if (loaded != *this) throw ModelContentChanged("cache producer changed during load");
    }
};

}  // namespace strix::session
