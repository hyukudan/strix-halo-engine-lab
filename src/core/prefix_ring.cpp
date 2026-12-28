#include "strix/exec/prefix_ring.hpp"
#include "core/sha256.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>

namespace strix::exec {
namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;
using Tokens = std::span<const std::uint32_t>;

void append(Bytes& b, std::uint64_t n) {
    for (unsigned i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>(n >> (8 * i)));
}

Bytes domain(const PrefixIdentity& id) {
    if (id.model_sha256.size() != 64 ||
        id.model_sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return {};
    Bytes b{'S','P','R',1};
    for (auto s : {&id.model_sha256, &id.tokenizer_hash, &id.numerics, &id.kv_geometry, &id.partition}) {
        if (s->empty()) return {};
        append(b, s->size());
        b.insert(b.end(), s->begin(), s->end());
    }
    return b;
}

std::vector<std::uint64_t> chains(Tokens tokens) {
    std::vector<std::uint64_t> result;
    std::uint64_t parent = 0;
    while (tokens.size() >= prefix_block_tokens) {
        parent = prefix_chain(parent, tokens.first(prefix_block_tokens));
        result.push_back(parent);
        tokens = tokens.subspan(prefix_block_tokens);
    }
    return result;
}

Bytes key(Bytes b, std::uint64_t chain, Tokens tokens) {
    b.reserve(b.size() + 16 + tokens.size_bytes());
    append(b, chain);
    append(b, tokens.size());
    for (auto t : tokens)
        for (unsigned i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(t >> (8 * i)));
    return b;
}

auto digest(View b) {
    core::Sha256 sha;
    sha.update(b.data(), b.size());
    return sha.finish();
}

bool matches(View record, View expected) {
    return record.size() >= expected.size() && std::equal(expected.begin(), expected.end(), record.begin());
}

bool unpack(View record, View expected, std::size_t n, PrefixSnapshot& output) {
    if (!matches(record, expected) || record.size() - expected.size() < 32) return false;
    auto body = record.first(record.size() - 32);
    if (!matches(record.last(32), digest(body))) return false;
    body = body.subspan(expected.size());
    PrefixSnapshot tmp;
    tmp.causal_length = n;
    for (auto section : {&tmp.kv, &tmp.engram, &tmp.drafter, &tmp.compressor, &tmp.frontier}) {
        if (body.size() < 8) return false;
        std::uint64_t length = 0;
        for (unsigned i = 0; i < 8; ++i) length |= std::uint64_t{body[i]} << (8 * i);
        body = body.subspan(8);
        if (length > body.size()) return false;
        section->assign(body.begin(), body.begin() + static_cast<std::ptrdiff_t>(length));
        body = body.subspan(length);
    }
    if (!body.empty() || tmp.kv.empty()) return false;
    output = std::move(tmp);
    return true;
}

fs::path location(const fs::path& dir, View id, std::uint64_t chain) {
    return dir / (core::sha256_hex(id.data(), id.size()) + "-" + std::to_string(chain) + ".spr");
}

// Disk is best effort. Publish only closed files, in the same directory.
void publish(const fs::path& path, View b) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) return;
    auto temp = path;
    std::random_device random;
    temp += "." + std::to_string(random()) + "." + std::to_string(random()) + ".tmp";
    std::ofstream out(temp, std::ios::binary);
    if (!out) return;
    out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    out.close();
    if (out) fs::rename(temp, path, ec);
    if (!out || ec) fs::remove(temp, ec);
}

Bytes read(const fs::path& path, std::uint64_t limit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const std::streamoff n = in.tellg();
    if (n <= 0 || static_cast<std::uint64_t>(n) > limit) return {};
    Bytes b(static_cast<std::size_t>(n));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(b.data()), n) || in.peek() != EOF) return {};
    return b;
}
}  // namespace

PrefixRing::PrefixRing(std::uint64_t bytes, fs::path dir) : budget_(bytes), directory_(std::move(dir)) {}

std::uint64_t PrefixRing::resident_bytes() const {
    std::lock_guard lock(mutex_);
    return used_;
}

bool PrefixRing::store(const PrefixIdentity& id, Tokens tokens, const PrefixSnapshot& s) {
    if (!budget_ || tokens.empty() || tokens.size() % prefix_block_tokens ||
        tokens.size() != s.causal_length || s.kv.empty()) return false;
    auto d = domain(id);
    if (d.empty()) return false;
    const auto chain = chains(tokens).back();
    if (tokens.size_bytes() > budget_ || s.kv.size() > budget_ - tokens.size_bytes()) return false;
    Entry e{chain, key(d, chain, tokens)};
    auto& b = e.record;
    const auto header = b.size();
    std::uint64_t size = header + 5 * 8 + 32;
    const auto sections = {&s.kv, &s.engram, &s.drafter, &s.compressor, &s.frontier};
    for (auto p : sections) {
        if (size > budget_ || p->size() > budget_ - size) return false;
        size += p->size();
    }
    b.reserve(size);
    for (auto p : sections) {
        append(b, p->size());
        b.insert(b.end(), p->begin(), p->end());
    }
    auto sum = digest(b);
    b.insert(b.end(), sum.begin(), sum.end());
    const auto charge = e.charge();
    if (charge > budget_) return false;
    std::lock_guard lock(mutex_);
    if (!directory_.empty()) publish(location(directory_, d, chain), b);
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        if (it->chain == chain && matches(it->record, View(b).first(header))) {
            used_ -= it->charge();
            lru_.erase(it);
            break;
        }
    }
    while (used_ > budget_ - charge) {
        used_ -= lru_.back().charge();
        lru_.pop_back();
    }
    lru_.push_front(std::move(e));
    used_ += charge;
    return true;
}

PrefixCounts PrefixRing::restore(const PrefixIdentity& id, Tokens tokens, PrefixSnapshot& output) {
    const PrefixCounts miss{0, tokens.size()};
    if (!budget_) return miss;
    auto d = domain(id);
    if (d.empty()) return miss;
    auto hashes = chains(tokens);
    std::lock_guard lock(mutex_);
    for (auto i = hashes.size(); i; --i) {
        const auto chain = hashes[i - 1];
        const auto n = i * prefix_block_tokens;
        Bytes expected;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->chain != chain) continue;
            if (expected.empty()) expected = key(d, chain, tokens.first(n));
            if (unpack(it->record, expected, n, output)) {
                lru_.splice(lru_.begin(), lru_, it);
                return {n, tokens.size() - n};
            }
        }
        if (!directory_.empty()) {
            auto record = read(location(directory_, d, chain), budget_);
            if (!record.empty() && unpack(record, key(d, chain, tokens.first(n)), n, output))
                return {n, tokens.size() - n};
        }
    }
    return miss;
}
}  // namespace strix::exec
