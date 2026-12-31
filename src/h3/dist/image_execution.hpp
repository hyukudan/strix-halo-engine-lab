#pragma once

#include "core/sha256.hpp"
#include "h3/dist/schedule.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <filesystem>
#include <istream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace strix::h3::dist {

// Match the forward pass's dense fallback for short sequences unless sparse was forced.
inline Split image_split(std::uint32_t rows, bool fast_sparse, bool sparse_explicit) {
    return fast_sparse && (sparse_explicit || rows >= 256U) ? Split::sparse(rows) : Split::of(rows);
}

using ImageDigest = std::array<std::uint64_t, 4>;

// Mirror SafeTensors shard selection. Paths are local, payloads must agree.
// Multi-shard directories are hashed across a bounded worker pool and combined
// in sorted order so the final digest is byte-for-byte identical to serial hashing.
inline ImageDigest image_asset_digest(const std::filesystem::path& path) {
    if (path.empty()) return {}; // embedded PDD or unused VAE
    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(path)) {
        for (const auto& entry : std::filesystem::directory_iterator(path))
            if (entry.path().extension() == ".safetensors") files.push_back(entry.path());
        if (files.empty()) throw std::runtime_error("image: missing checkpoint shards");
        std::sort(files.begin(), files.end());
    } else files.push_back(path);
    std::vector<std::string> hexes(files.size());
    if (files.size() == 1) {
        hexes[0] = strix::core::sha256_file_hex(files[0].string());
    } else {
        const std::size_t hw = std::thread::hardware_concurrency();
        const std::size_t workers = std::min(files.size(), std::clamp<std::size_t>(hw ? hw : 2U, 2U, 8U));
        std::atomic<std::size_t> next{0};
        std::mutex err_mu;
        std::exception_ptr first_err;
        auto worker = [&] {
            for (;;) {
                const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= files.size()) break;
                try {
                    hexes[idx] = strix::core::sha256_file_hex(files[idx].string());
                } catch (...) {
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    break;
                }
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(workers);
        struct JoinAll {
            std::vector<std::thread>& threads;
            ~JoinAll() {
                for (auto& t : threads) if (t.joinable()) t.join();
            }
        } join_all{pool};
        for (std::size_t i = 0; i < workers; ++i) pool.emplace_back(worker);
        for (auto& t : pool) t.join();
        if (first_err) std::rethrow_exception(first_err);
    }
    strix::core::Sha256 digest;
    for (const auto& hex : hexes) digest.update(hex.data(), hex.size());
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
