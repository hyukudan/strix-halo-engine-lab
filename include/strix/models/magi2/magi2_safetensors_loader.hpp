#pragma once

#include "strix/models/magi2/magi2_geometry.hpp"
#include "strix/models/magi2/magi2_st_index.hpp"

#include <set>
#include <span>

namespace strix::magi2::safetensors {
namespace fs = std::filesystem;
using weight::st_index::require;

// Offsets are absolute in the named shard. Packed data can start at odd
// addresses. Keep it byte-addressable even when the caller maps the file.
struct TensorView {
    fs::path file;
    std::string dtype;
    std::vector<Bytes> shape;
    Bytes offset, size;

    std::span<const std::byte> bytes(std::span<const std::byte> shard) const {
        require(offset <= shard.size() && size <= shard.size() - offset, "short shard mapping");
        return shard.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(size));
    }
};

struct Nvfp4View {
    TensorView codes, scales, secondary, comfy_quant;
    Bytes columns() const { return codes.shape.back() * 2; }
    Bytes rows() const { return codes.shape[codes.shape.size() - 2]; }
    Bytes matrices() const { return codes.shape.size() == 3 ? codes.shape.front() : 1; }
};

struct Checkpoint {
    std::map<std::string, TensorView> tensors;
    std::map<std::string, Nvfp4View> projections; // keyed by full .weight name
    std::size_t shards{}, f32{};
    Bytes payload{};
};

// Bind the conversion's four roles across the complete index, including
// scalar dense secondary scales and one secondary scale per expert.
inline Nvfp4View bind_projection(const Checkpoint& cp, const std::string& name) {
    const auto prefix = name.substr(0, name.size() - 6);
    auto get = [&](const std::string& key, const char* dtype) -> const TensorView& {
        auto it = cp.tensors.find(key);
        require(it != cp.tensors.end() && it->second.dtype == dtype, "missing or invalid " + key);
        return it->second;
    };
    Nvfp4View v{get(name, "U8"), get(name + "_scale", "F8_E4M3"),
                get(name + "_scale_2", "F32"), get(prefix + "comfy_quant", "U8")};
    auto shape = v.codes.shape;
    require((shape.size() == 2 || shape.size() == 3) && shape.back() % 8 == 0 &&
            shape.back() <= UINT64_MAX / 2, "invalid packed shape " + name);
    shape.back() /= 8;
    require(v.scales.shape == shape, "invalid block scales " + name);
    shape.resize(shape.size() - 2);
    require(v.secondary.shape == shape, "invalid secondary scales " + name);
    require(v.comfy_quant.shape.size() == 1 && v.comfy_quant.size == (shape.empty() ? 19u : 40u),
            "invalid quant record " + name);
    return v;
}

// Reads only the index and shard headers. Payload contents remain unverified.
inline Checkpoint load(const fs::path& directory) {
    const auto manifest = weight::st_index::index(directory / "model.safetensors.index.json");
    std::set<std::string> files;
    for (const auto& [key, file] : manifest.weight_map) {
        require(!key.empty() && key.find('\0') == key.npos && file.ends_with(".safetensors") &&
                file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
                    == file.npos, "invalid tensor or shard name");
        files.insert(file);
    }
    Checkpoint cp;
    cp.shards = files.size();
    for (const auto& file : files) {
        const auto path = directory / file;
        require(fs::is_regular_file(path), "missing shard " + file);
        const auto h = weight::st_index::header(path);
        require(h.base % 8 == 0, "unaligned data base " + file);
        const Bytes length = h.size - h.base;
        require(length <= UINT64_MAX - cp.payload, "payload overflow");
        cp.payload += length;
        for (const auto& [key, t] : h.tensors) {
            const auto entry = manifest.weight_map.find(key);
            require(entry != manifest.weight_map.end() && entry->second == file, "wrong shard for " + key);
            // The shared reader bounds both ends by file size minus base.
            const Bytes offset = h.base + t.begin;
            require(t.end > t.begin, "empty tensor " + key);
            if (t.dtype == "F32") {
                require(offset % 4 == 0, "unaligned float " + key);
                ++cp.f32;
            } else if (t.dtype == "U8") {
                require(key.ends_with(".weight") || key.ends_with(".comfy_quant"), "unexpected U8 " + key);
            } else {
                require(t.dtype == "F8_E4M3" && key.ends_with(".weight_scale"), "unexpected dtype " + key);
            }
            cp.tensors.emplace(key, TensorView{path, t.dtype, t.shape, offset, t.end - t.begin});
        }
    }
    require(cp.payload == manifest.total_size && cp.tensors.size() == manifest.weight_map.size(),
            "incomplete checkpoint or total_size mismatch");
    std::size_t companions = 0;
    for (const auto& [key, t] : cp.tensors) {
        if (t.dtype == "U8" && key.ends_with(".weight"))
            cp.projections.emplace(key, bind_projection(cp, key));
        else if (key.ends_with(".weight_scale") || key.ends_with(".weight_scale_2") ||
                 key.ends_with(".comfy_quant"))
            ++companions;
    }
    require(!cp.projections.empty() && companions == 3 * cp.projections.size(), "unpaired NVFP4 roles");
    return cp;
}
} // namespace strix::magi2::safetensors
