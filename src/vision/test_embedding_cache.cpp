// CPU unit test for src/vision/embedding_cache.hpp (pure C++20, SDK-free).
#include "embedding_cache.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strix::vision;

namespace {

ProjectedRows make_rows(unsigned rows, unsigned width, std::uint16_t fill) {
    ProjectedRows p;
    p.rows = rows;
    p.width = width;
    p.bf16.assign(std::size_t{rows} * width, fill);
    return p;
}

SpanLayout make_layout(unsigned gh, unsigned gw) {
    SpanLayout l;
    l.grid_h = gh;
    l.grid_w = gw;
    l.role.assign(std::size_t{gh} * gw, SpanLayout::Role::image);
    return l;
}

PatchGrid make_grid(unsigned rows, unsigned patch_dim, unsigned gh, unsigned gw) {
    PatchGrid g;
    g.rows = rows;
    g.patch_dim = patch_dim;
    g.grid_h = gh;
    g.grid_w = gw;
    return g;
}

std::string to_hex(const Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (std::uint8_t b : d) {
        s.push_back(kHex[b >> 4U]);
        s.push_back(kHex[b & 0x0FU]);
    }
    return s;
}

void test_sha256_vectors() {
    // FIPS 180-4 test vectors
    const std::vector<std::uint8_t> empty{};
    assert(to_hex(EmbeddingCacheKey::sha256(empty)) ==
           "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const std::string abc_s = "abc";
    const std::vector<std::uint8_t> abc(abc_s.begin(), abc_s.end());
    assert(to_hex(EmbeddingCacheKey::sha256(abc)) ==
           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Boundary: 56 bytes forces 2-block padding path
    const std::string s56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    const std::vector<std::uint8_t> v56(s56.begin(), s56.end());
    assert(to_hex(EmbeddingCacheKey::sha256(v56)) ==
           "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void test_hits_misses_and_config_invalidation() {
    EmbeddingCache cache(1024 * 1024);

    const std::vector<std::uint8_t> img_bytes = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4};

    EncoderConfig cfg1;
    cfg1.layers = 24;
    cfg1.width = 1024;
    cfg1.heads = 16;
    cfg1.mlp_width = 4096;
    cfg1.patch = 16;
    cfg1.pos = EncoderConfig::Pos::rope2d;

    EncoderConfig cfg2 = cfg1;
    cfg2.layers = 27;  // different tower depth must invalidate

    const auto key1 = EmbeddingCacheKey::make(img_bytes, cfg1, "cuda-fp16-v1");
    const auto key2 = EmbeddingCacheKey::make(img_bytes, cfg2, "cuda-fp16-v1");
    const auto key3 = EmbeddingCacheKey::make(img_bytes, cfg1, "hip-fp16-v1");
    assert(!(key1 == key2));
    assert(!(key1 == key3));

    // Initial miss
    assert(cache.get(key1) == nullptr);
    assert(cache.stats().misses == 1);
    assert(cache.stats().hits == 0);

    // Insert & hit
    auto p1 = make_rows(4, 8, 0x3C00);
    auto l1 = make_layout(2, 2);
    auto g1 = make_grid(4, 768, 2, 2);
    cache.put(key1, p1, l1, g1);

    auto hit1 = cache.get(key1);
    assert(hit1 != nullptr);
    assert(hit1->projected.rows == 4 && hit1->projected.width == 8);
    assert(hit1->projected.bf16[0] == 0x3C00);
    assert(hit1->layout.grid_h == 2 && hit1->layout.grid_w == 2);
    assert(hit1->grid.patch_dim == 768);
    assert(cache.stats().hits == 1);
    assert(cache.stats().misses == 1);

    // Config change -> miss
    assert(cache.get(key2) == nullptr);
    assert(cache.get(key3) == nullptr);
    assert(cache.stats().misses == 3);
    assert(cache.stats().hits == 1);
}

void test_exact_lru_eviction_and_budget() {
    // Each entry: ProjectedRows(2, 8) = 32 B + SpanLayout(1x2, role only) = 2 B -> 34 B total.
    const std::size_t entry_sz = 34;
    EmbeddingCache cache(entry_sz * 2);  // exact room for 2 entries

    const std::vector<std::uint8_t> bA = {1}, bB = {2}, bC = {3}, bD = {4};
    const auto kA = EmbeddingCacheKey::make(bA, "cfg");
    const auto kB = EmbeddingCacheKey::make(bB, "cfg");
    const auto kC = EmbeddingCacheKey::make(bC, "cfg");
    const auto kD = EmbeddingCacheKey::make(bD, "cfg");

    cache.put(kA, make_rows(2, 8, 10), make_layout(1, 2));
    cache.put(kB, make_rows(2, 8, 20), make_layout(1, 2));
    assert(cache.size() == 2);
    assert(cache.used_bytes() == entry_sz * 2);
    assert(cache.stats().evictions == 0);

    // Touch A so B becomes the LRU entry
    auto hitA = cache.get(kA);
    assert(hitA != nullptr && hitA->projected.bf16[0] == 10);

    // Insert C -> must evict B, keeping {C, A}
    cache.put(kC, make_rows(2, 8, 30), make_layout(1, 2));
    assert(cache.size() == 2);
    assert(cache.used_bytes() == entry_sz * 2);
    assert(cache.stats().evictions == 1);
    assert(!cache.contains(kB));
    assert(cache.contains(kA));
    assert(cache.contains(kC));

    // Insert D -> must evict A (older than C), keeping {D, C}
    cache.put(kD, make_rows(2, 8, 40), make_layout(1, 2));
    assert(cache.stats().evictions == 2);
    assert(!cache.contains(kA));
    assert(cache.contains(kC));
    assert(cache.contains(kD));

    // Oversized entry (> max_bytes) must be rejected without evicting existing entries
    const std::vector<std::uint8_t> bBig = {99};
    const auto kBig = EmbeddingCacheKey::make(bBig, "cfg");
    auto retBig = cache.put(kBig, make_rows(8, 16, 99), make_layout(2, 4));
    assert(retBig != nullptr && retBig->projected.bf16[0] == 99);
    assert(!cache.contains(kBig));
    assert(cache.stats().rejected == 1);
    assert(cache.size() == 2);
    assert(cache.contains(kC) && cache.contains(kD));

    // Lowering max_bytes evicts down to new limit
    cache.set_max_bytes(entry_sz);
    assert(cache.size() == 1);
    assert(cache.stats().evictions == 3);
    assert(!cache.contains(kC));
    assert(cache.contains(kD));

    // Erase & clear
    assert(cache.erase(kD));
    assert(cache.size() == 0 && cache.used_bytes() == 0);
    assert(!cache.erase(kD));

    cache.clear();
    assert(cache.stats().max_bytes == entry_sz);
}

void test_default_budget_and_replace() {
    EmbeddingCache cache;
    assert(cache.max_bytes() == (std::size_t{256} << 20U));

    const std::vector<std::uint8_t> img = {7, 8, 9};
    const auto key = EmbeddingCacheKey::make(img, "id");
    cache.put(key, make_rows(2, 4, 1), make_layout(1, 2));
    assert(cache.used_bytes() == 18);
    // Replace with larger entry
    cache.put(key, make_rows(4, 4, 2), make_layout(2, 2));
    assert(cache.size() == 1);
    assert(cache.used_bytes() == 36);
    auto h = cache.get(key);
    assert(h != nullptr && h->projected.bf16[0] == 2);
}

}  // namespace

int main() {
    test_sha256_vectors();
    test_hits_misses_and_config_invalidation();
    test_exact_lru_eviction_and_budget();
    test_default_budget_and_replace();
    std::puts("PASS: embedding_cache unit tests (SHA-256, hit/miss, config invalidation, LRU eviction, budget)");
    return 0;
}
