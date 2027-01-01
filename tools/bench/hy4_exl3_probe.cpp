#include "hy4/exl3_pack.hpp"
#include "strix/weight/confined_file.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/safetensors_index.hpp"

#include <iostream>
#include <set>

namespace hy4_probe {
namespace fs = std::filesystem;
namespace w = strix::weight;
using namespace strix::hy4::exl3;
using w::st_index::require;
using w::st_index::U;
using Inventory = std::map<std::string, w::RawTensor>;

Inventory inventory(const fs::path& root) {
    w::ConfinedDirectory directory(root);
    Inventory result;
    std::set<std::string> indexed;
    const auto manifest = root / "model.safetensors.index.json";
    if (fs::exists(fs::symlink_status(manifest))) {
        // PackCheckpoint validates manifest ownership, total size and every indexed header.
        w::PackCheckpoint pack;
        const auto status = w::PackCheckpoint::open(manifest.string(), pack);
        require(bool(status), status.detail);
        for (const auto& t : pack.tensors()) {
            indexed.insert(t.payload.source->shard_name());
            require(result.emplace(t.name, t).second, "duplicate key " + t.name);
        }
    }
    // Sidecars (including Engram) may live outside the weight map.
    for (const auto& entry : fs::directory_iterator(root)) {
        const auto name = entry.path().filename();
        if (name.extension() != ".safetensors" || indexed.contains(name.string())) continue;
        w::TensorIndex shard;
        const auto status = w::index_safetensors(directory.open(name), shard);
        require(bool(status), name.string() + ": " + status.detail);
        for (auto& t : shard.tensors) {
            const auto key = t.name;
            require(result.emplace(key, std::move(t)).second, "duplicate key " + key);
        }
    }
    return result;
}

bool gate(std::string_view stem) {
    constexpr std::string_view prefix = ".layers.3.mlp.experts.";
    const auto pos = stem.find(prefix);
    if (pos == stem.npos || !stem.ends_with(".gate_proj")) return false;
    stem.remove_prefix(pos + prefix.size());
    const auto dot = stem.find('.');
    return dot > 0 && stem.find_first_not_of("0123456789") == dot && stem.substr(dot) == ".gate_proj";
}

void validate(const Inventory& tensors, Pack pack) {
    bool qa = false, expert = false;
    for (const auto& [key, t] : tensors) {
        const auto stem = key.substr(0, key.rfind('.'));
        if (key.ends_with(".suh") || key.ends_with(".svh") || key.ends_with(".mul1"))
            require(tensors.contains(stem + ".trellis"), "orphan " + key);
        if (!key.ends_with(".trellis")) continue;
        const auto& d = t.extents;
        const bool q = stem.ends_with(".layers.0.self_attn.q_a_proj");
        const bool g = gate(stem);
        // Engram rows are inventory only. Their decoder has a separate contract.
        if (!q && !g && d.size() == 2 && d[0] && d[1] == Engram::row_bytes / 2 &&
            t.wire_dtype == "I16" && stem.find("engram") != stem.npos) {
            for (auto suffix : {".mul1", ".suh", ".svh"})
                require(!tensors.contains(stem + suffix), "unexpected linear companion " + stem);
            continue;
        }
        require(t.wire_dtype == "I16" && d.size() == 3 && d[0] && d[1] &&
                d[0] <= UINT64_MAX / 16 && d[1] <= UINT64_MAX / 16, "invalid linear " + key);
        bool known = false;
        for (auto rate : {Rate::k35, Rate::k4, Rate::k5, Rate::k6, Rate::k8})
            known |= d[2] == Linear{rate}.tile_words_i16();
        require(known, "invalid tile width " + key);
        if (q || g) {
            const auto spec = q ? linear(pack, Role::q_a, 0) : linear(pack, Role::expert_gate, 3);
            require(d[2] == spec->tile_words_i16(), "pack rate mismatch " + key);
            qa |= q;
            expert |= g;
        }
        auto companion = [&](const char* suffix, const char* dtype, std::vector<U> shape) {
            const auto name = stem + suffix;
            const auto it = tensors.find(name);
            require(it != tensors.end(), "missing " + name);
            require(it->second.wire_dtype == dtype && it->second.extents == shape, "invalid " + name);
        };
        companion(".suh", "F16", {16 * d[0]});
        companion(".svh", "F16", {16 * d[1]});
        companion(".mul1", "I32", {});
    }
    require(qa && expert, "need layer-0 q_a_proj and layer-3 expert gate_proj");
}

void run(const fs::path& root, Pack pack, std::ostream& out) {
    const auto tensors = inventory(root);
    validate(tensors, pack);
    for (const auto& [key, t] : tensors) {
        const auto& [source, range] = t.payload;
        std::array<std::byte, 2 * Linear{Rate::k8}.tile_words_i16()> buf{};
        const U limit = key.ends_with(".trellis") ? 2 * t.extents.back() : 32;
        const auto n = std::min(limit, range.bytes);
        require(n <= buf.size(), "sample too large " + key);
        auto bytes = std::span(buf).first(static_cast<size_t>(n));
        if (n) {
            const auto status = source->read({range.offset, n}, bytes);
            require(bool(status), key + ": " + status.detail);
        }
        if (key.ends_with(".mul1")) {
            std::uint32_t marker = 0;
            for (unsigned i = 0; i < 4; ++i)
                marker |= std::to_integer<std::uint32_t>(bytes[i]) << (8 * i);
            require(marker == Linear::mul1, "wrong marker " + key);
        }
        U digest = 14695981039346656037ULL;
        for (auto b : bytes) digest = (digest ^ std::to_integer<U>(b)) * 1099511628211ULL;
        out << key << " shard=" << source->shard_name() << " dtype=" << t.wire_dtype << " shape=[";
        for (size_t i = 0; i < t.extents.size(); ++i) out << (i ? "," : "") << t.extents[i];
        out << "] range=[" << range.offset << "," << range.offset + range.bytes
            << ") sampled=" << n << " fnv1a64=" << std::hex << digest << std::dec << '\n';
    }
}
} // namespace hy4_probe

#ifndef HY4_EXL3_PROBE_TEST
int main(int argc, char** argv) try {
    using strix::hy4::exl3::Pack;
    if (argc != 3 || (std::string_view(argv[2]) != "3.65" && std::string_view(argv[2]) != "4.18"))
        throw std::runtime_error("usage: strix-hy4-exl3-probe ROOT 3.65|4.18");
    hy4_probe::run(argv[1], std::string_view(argv[2]) == "3.65" ? Pack::bpw365 : Pack::bpw418, std::cout);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
