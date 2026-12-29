#pragma once

#include "core/sha256.hpp"
#include "h3/dist/schedule.hpp"
#include <array>
#include <cstring>
#include <filesystem>
#include <istream>
#include <span>
#include <string>
#include <vector>

namespace strix::h3::dist {

using ImageDigest = std::array<std::uint64_t, 4>;

// Mirror SafeTensors shard selection. Paths are local, payloads must agree.
inline ImageDigest image_asset_digest(const std::filesystem::path& path) {
    if (path.empty()) return {}; // embedded PDD or unused VAE
    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(path)) {
        for (const auto& entry : std::filesystem::directory_iterator(path))
            if (entry.path().extension() == ".safetensors") files.push_back(entry.path());
        if (files.empty()) throw std::runtime_error("image: missing checkpoint shards");
        std::sort(files.begin(), files.end());
    } else files.push_back(path);
    strix::core::Sha256 digest;
    for (const auto& file : files) {
        const auto hex = strix::core::sha256_file_hex(file.string());
        digest.update(hex.data(), hex.size());
    }
    const auto bytes = digest.finish();
    ImageDigest result{};
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

struct ImageExecution {
    static constexpr std::uint64_t version = 0x4833495331370005ULL;
    Split split;
    bool daemon, fast_sparse, prune_sparse_kv, dump_receipts;
    std::uint64_t split_tail, kv_policy, sigmas, fused_blocks;
    ImageDigest dit, pdd, vae;

    // Fixed-width words, never transmit struct padding. open_pair compares every
    // word before direct discovery. Bump version for fixed sampler/sparse rule changes.
    auto words(const std::array<std::uint64_t, 24>& inputs) const {
        std::array<std::uint64_t, 47> out{version, split.S, split.cut, daemon, fast_sparse,
            prune_sparse_kv, dump_receipts, split_tail, kv_policy, sigmas, fused_blocks};
        auto pos = std::copy(dit.begin(), dit.end(), out.begin() + 11);
        pos = std::copy(pdd.begin(), pdd.end(), pos);
        pos = std::copy(vae.begin(), vae.end(), pos);
        std::copy(inputs.begin(), inputs.end(), pos);
        return out;
    }
};

template<class Words, class Exchange>
void image_agree(const Words& mine, Exchange exchange) {
    auto peer = mine;
    exchange(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    if (peer != mine) throw std::runtime_error("image: pair execution or input mismatch");
}

template<class Exchange>
bool image_rows_match(std::uint32_t rows, std::uint32_t resident, Exchange exchange) {
    std::array<std::uint64_t, 2> local{rows, resident}, peer{};
    exchange(std::as_bytes(std::span(local)), std::as_writable_bytes(std::span(peer)));
    return local == peer && (!resident || resident == rows);
}

// Rank zero owns stdin. Both parsers see the same line, including malformed
// commands. Bound each transfer by the minimum image communicator capacity.
template<class Exchange>
bool image_command(std::istream& input, std::string& line, unsigned rank, Exchange exchange) {
    line.clear();
    const bool end = rank == 0 && !std::getline(input, line);
    std::array<std::uint64_t, 2> header{end, line.size()}, peer{};
    exchange(std::as_bytes(std::span(header)), std::as_writable_bytes(std::span(peer)));
    if (rank) header = peer;
    if (header[0]) return false;
    line.resize(header[1]);
    std::array<char, 1024> scratch{};
    auto data = std::span(line);
    while (!data.empty()) {
        const auto n = std::min(data.size(), scratch.size());
        auto other = std::span(scratch).first(n);
        auto part = data.first(n);
        exchange(std::as_bytes(rank ? other : part), std::as_writable_bytes(rank ? part : other));
        data = data.subspan(n);
    }
    return true;
}

} // namespace strix::h3::dist
