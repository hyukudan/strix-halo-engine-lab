#include "strix/core/prefix_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strix::core::PrefixCache;

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("prefix_cache_tests failed: ") + msg);
    }
}

std::vector<std::int32_t> make_seq(std::size_t n, std::int32_t base = 100) {
    std::vector<std::int32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = base + static_cast<std::int32_t>(i);
    }
    return out;
}

std::uint64_t constant_colliding_hash(std::uint64_t /*prev_hash*/,
                                      std::span<const std::uint32_t> /*block*/) noexcept {
    return 0xCAFEBABE12345678ULL;
}

void test_invalid_config() {
    bool threw = false;
    try {
        PrefixCache::Config cfg;
        cfg.block_tokens = 0;
        PrefixCache cache(cfg);
        (void)cache;
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "block_tokens == 0 should throw std::invalid_argument");
}

void test_exact_and_partial_prefix_matches() {
    PrefixCache::Config cfg;
    cfg.block_tokens = 64;
    cfg.max_entries = 16;
    PrefixCache cache(cfg);

    const auto seq = make_seq(300, 1);

    // Empty cache miss.
    auto miss = cache.lookup_longest(seq);
    check(!miss.hit() && miss.entry_id == PrefixCache::kInvalidEntryId && miss.matched_tokens == 0,
          "empty cache must miss");

    // Insert 64-token and 192-token prefixes.
    const auto ins64 = cache.insert(std::span<const std::int32_t>(seq).first(64), 1024);
    const auto ins192 = cache.insert(std::span<const std::int32_t>(seq).first(192), 3072);
    check(ins64.ok() && ins64.stored_tokens == 64 && ins64.evicted.empty(), "insert 64 failed");
    check(ins192.ok() && ins192.stored_tokens == 192 && ins192.evicted.empty(), "insert 192 failed");
    check(ins64.entry_id != ins192.entry_id, "distinct prefixes must have distinct IDs");

    // Exact match at 192.
    const auto hit192 = cache.lookup_longest(std::span<const std::int32_t>(seq).first(192));
    check(hit192.hit() && hit192.entry_id == ins192.entry_id && hit192.matched_tokens == 192,
          "exact 192 match failed");

    // Longer query (300 tokens) matches longest cached prefix (192).
    const auto hit_from_300 = cache.lookup_longest(seq);
    check(hit_from_300.hit() && hit_from_300.entry_id == ins192.entry_id &&
              hit_from_300.matched_tokens == 192,
          "partial prefix match from 300 should return 192");

    // Query diverging at token 130 (inside block 2) must fall back to 64-token prefix.
    auto diverged = seq;
    diverged[130] = -999999;
    const auto hit_div = cache.lookup_longest(diverged);
    check(hit_div.hit() && hit_div.entry_id == ins64.entry_id && hit_div.matched_tokens == 64,
          "diverged query at token 130 should match 64-token prefix");

    // Query diverging at token 63 (last token of block 0) must miss completely.
    auto diverged0 = seq;
    diverged0[63] = -888888;
    const auto miss_div0 = cache.lookup_longest(diverged0);
    check(!miss_div0.hit() && miss_div0.matched_tokens == 0,
          "diverged query in block 0 must miss");

    // Check stats.
    const auto st = cache.stats();
    check(st.hits == 3, "expected 3 hits");
    check(st.misses == 2, "expected 2 misses");
    check(st.hit_tokens == 192 + 192 + 64, "hit_tokens mismatch");
    check(st.entries == 2, "expected 2 entries");
    check(st.bytes_used == 4096, "expected 4096 bytes used");
}

void test_boundary_alignment_64_and_256() {
    // Test 256-token alignment.
    PrefixCache::Config cfg;
    cfg.block_tokens = 256;
    cfg.max_entries = 8;
    PrefixCache cache(cfg);

    check(cache.align_down(0) == 0 && cache.align_down(255) == 0 &&
              cache.align_down(256) == 256 && cache.align_down(600) == 512,
          "align_down for block=256 wrong");
    check(cache.is_aligned(0) && !cache.is_aligned(64) && cache.is_aligned(256) &&
              cache.is_aligned(512),
          "is_aligned for block=256 wrong");

    // Sub-block insert must be rejected cleanly with no entry stored.
    const auto short_seq = make_seq(255, 10);
    const auto ins_short = cache.insert(short_seq, 512);
    check(!ins_short.ok() && ins_short.stored_tokens == 0 && ins_short.evicted.empty(),
          "insert < block_tokens must fail");
    check(cache.stats().entries == 0 && cache.stats().bytes_used == 0,
          "failed short insert must not modify cache");

    // Unaligned insert of 600 tokens stores aligned 512-token prefix.
    const auto seq600 = make_seq(600, 10);
    const auto ins512 = cache.insert(seq600, 8192);
    check(ins512.ok() && ins512.stored_tokens == 512,
          "unaligned 600-token insert should store 512 tokens");
    check(cache.entry_tokens(ins512.entry_id) == 512, "entry_tokens should report 512");

    // Lookup of 511 tokens must miss (strictly <= tokens.size(), aligned to 256 -> max 256, not cached).
    const auto miss511 = cache.lookup_longest(std::span<const std::int32_t>(seq600).first(511));
    check(!miss511.hit() && miss511.matched_tokens == 0,
          "511-token query must not match 512-token entry");

    // Lookup of 512 tokens hits 512.
    const auto hit512 = cache.lookup_longest(std::span<const std::int32_t>(seq600).first(512));
    check(hit512.hit() && hit512.entry_id == ins512.entry_id && hit512.matched_tokens == 512,
          "512-token query must hit 512");

    // Lookup of 600 tokens hits 512 (aligned and <= 600).
    const auto hit600 = cache.lookup_longest(seq600);
    check(hit600.hit() && hit600.entry_id == ins512.entry_id && hit600.matched_tokens == 512 &&
              hit600.matched_tokens % 256 == 0 && hit600.matched_tokens <= seq600.size(),
          "600-token query must return aligned 512");

    // Lookup of < block_tokens misses cleanly.
    const auto miss_tiny = cache.lookup_longest(std::span<const std::int32_t>(seq600).first(64));
    check(!miss_tiny.hit() && miss_tiny.matched_tokens == 0, "sub-block lookup must miss");
}

void test_collision_guard_exact_token_verify() {
    // 1. With verify_tokens = true and a forced-collision hasher:
    {
        PrefixCache::Config cfg;
        cfg.block_tokens = 64;
        cfg.max_entries = 16;
        cfg.verify_tokens = true;
        cfg.block_hasher = &constant_colliding_hash;
        PrefixCache cache(cfg);

        const auto seq_a = make_seq(128, 1000);
        const auto seq_b = make_seq(128, 2000);
        const auto seq_c = make_seq(128, 3000);

        const auto ins_a64 = cache.insert(std::span<const std::int32_t>(seq_a).first(64), 512);
        const auto ins_b128 = cache.insert(seq_b, 1024);
        const auto ins_c64 = cache.insert(std::span<const std::int32_t>(seq_c).first(64), 512);
        check(ins_a64.ok() && ins_b128.ok() && ins_c64.ok(), "colliding inserts should succeed");
        check(ins_a64.entry_id != ins_c64.entry_id,
              "distinct prefixes with same hash must coexist as distinct entries");
        check(cache.stats().entries == 3, "all 3 colliding entries must be stored");

        // Exact lookup finds the right entry in a colliding bucket.
        const auto hit_a = cache.lookup_longest(std::span<const std::int32_t>(seq_a).first(64));
        const auto hit_c = cache.lookup_longest(std::span<const std::int32_t>(seq_c).first(64));
        check(hit_a.hit() && hit_a.entry_id == ins_a64.entry_id && hit_a.matched_tokens == 64,
              "lookup A in colliding bucket failed");
        check(hit_c.hit() && hit_c.entry_id == ins_c64.entry_id && hit_c.matched_tokens == 64,
              "lookup C in colliding bucket failed");

        // Unseen sequence colliding on hash must NOT false-hit!
        const auto unseen = make_seq(128, 9000);
        const auto miss_unseen = cache.lookup_longest(unseen);
        check(!miss_unseen.hit() && miss_unseen.matched_tokens == 0,
              "collision guard must reject unseen sequence");

        // Sequence sharing block 0 with A, but colliding with B at 128 tokens:
        // must reject the false 128-token match against B and fall back to true 64-token match A!
        auto a_plus_other = seq_a;
        for (std::size_t i = 64; i < 128; ++i) a_plus_other[i] = 777000 + static_cast<std::int32_t>(i);
        const auto hit_fallback = cache.lookup_longest(a_plus_other);
        check(hit_fallback.hit() && hit_fallback.entry_id == ins_a64.entry_id &&
                  hit_fallback.matched_tokens == 64,
              "collision at 128 must fall back to true 64-token match");
    }

    // 2. With verify_tokens = false: hash-only match (control case verifying the toggle works).
    {
        PrefixCache::Config cfg;
        cfg.block_tokens = 64;
        cfg.max_entries = 16;
        cfg.verify_tokens = false;
        cfg.block_hasher = &constant_colliding_hash;
        PrefixCache cache(cfg);

        const auto seq_a = make_seq(64, 100);
        const auto seq_b = make_seq(64, 999);
        const auto ins_a = cache.insert(seq_a, 512);
        check(ins_a.ok(), "insert with verify_tokens=false failed");

        const auto hit_b = cache.lookup_longest(seq_b);
        check(hit_b.hit() && hit_b.entry_id == ins_a.entry_id && hit_b.matched_tokens == 64,
              "verify_tokens=false should match on hash alone");
    }
}

void test_lru_eviction_by_max_entries() {
    PrefixCache::Config cfg;
    cfg.block_tokens = 64;
    cfg.max_entries = 3;
    PrefixCache cache(cfg);

    const auto s1 = make_seq(64, 100);
    const auto s2 = make_seq(64, 200);
    const auto s3 = make_seq(64, 300);
    const auto s4 = make_seq(64, 400);
    const auto s5 = make_seq(64, 500);

    const auto r1 = cache.insert(s1, 100);
    const auto r2 = cache.insert(s2, 100);
    const auto r3 = cache.insert(s3, 100);
    // LRU order (MRU -> LRU): [r3, r2, r1].
    check(r1.evicted.empty() && r2.evicted.empty() && r3.evicted.empty(),
          "no evictions expected before capacity");

    // Touch r1 -> order becomes [r1, r3, r2].
    check(cache.touch(r1.entry_id), "touch r1 should return true");
    check(!cache.touch(999999), "touch missing ID should return false");

    // Insert s4 -> must evict r2! Order becomes [r4, r1, r3].
    const auto r4 = cache.insert(s4, 100);
    check(r4.ok() && r4.evicted.size() == 1 && r4.evicted[0] == r2.entry_id,
          "expected r2 to be evicted");
    check(!cache.contains(r2.entry_id) && cache.contains(r1.entry_id) &&
              cache.contains(r3.entry_id) && cache.contains(r4.entry_id),
          "containment mismatch after r2 eviction");

    // Lookup s3 -> promotes r3 to MRU -> order becomes [r3, r4, r1].
    const auto hit3 = cache.lookup_longest(s3);
    check(hit3.hit() && hit3.entry_id == r3.entry_id, "s3 should hit");

    // Insert s5 -> must evict r1!
    const auto r5 = cache.insert(s5, 100);
    check(r5.ok() && r5.evicted.size() == 1 && r5.evicted[0] == r1.entry_id,
          "expected r1 to be evicted after lookup promoted r3");
    check(!cache.lookup_longest(s1).hit(), "evicted s1 must miss");

    const auto st = cache.stats();
    check(st.entries == 3 && st.evictions == 2 && st.bytes_used == 300,
          "stats mismatch after max_entries evictions");
}

void test_lru_eviction_by_max_bytes_and_updates() {
    PrefixCache::Config cfg;
    cfg.block_tokens = 64;
    cfg.max_entries = 16;
    cfg.max_bytes = 1000;
    PrefixCache cache(cfg);

    const auto s1 = make_seq(64, 100);
    const auto s2 = make_seq(64, 200);
    const auto s3 = make_seq(64, 300);
    const auto s4 = make_seq(64, 400);
    const auto s5 = make_seq(64, 500);

    const auto r1 = cache.insert(s1, 300);
    const auto r2 = cache.insert(s2, 300);
    const auto r3 = cache.insert(s3, 300);
    check(cache.stats().bytes_used == 900 && cache.stats().entries == 3, "initial bytes should be 900");

    // Inserting 600 bytes requires freeing at least 500 bytes -> evicts r1 (300) and r2 (300) in order!
    const auto r4 = cache.insert(s4, 600);
    check(r4.ok() && r4.evicted.size() == 2 && r4.evicted[0] == r1.entry_id &&
              r4.evicted[1] == r2.entry_id,
          "multi-entry byte eviction order wrong");
    check(cache.stats().bytes_used == 900 && cache.stats().entries == 2,
          "bytes_used should be 300 + 600 = 900");

    // Oversized insert (> max_bytes) must fail WITHOUT evicting existing entries.
    const auto r_huge = cache.insert(s5, 1001);
    check(!r_huge.ok() && r_huge.evicted.empty(), "oversized insert must fail without evictions");
    check(cache.stats().entries == 2 && cache.stats().bytes_used == 900,
          "oversized insert must leave cache intact");

    // Duplicate insert updates size_bytes in place, promotes to MRU, and evicts others if needed.
    // Currently [r4(600), r3(300)]. Re-inserting s3 with 500 bytes -> promotes r3, needs 500 + 600 > 1000 -> evicts r4!
    const auto r3_upd = cache.insert(s3, 500);
    check(r3_upd.ok() && r3_upd.updated_existing && r3_upd.entry_id == r3.entry_id,
          "duplicate insert should update existing entry in place");
    check(r3_upd.evicted.size() == 1 && r3_upd.evicted[0] == r4.entry_id,
          "growing existing entry should evict LRU peer");
    check(cache.stats().entries == 1 && cache.stats().bytes_used == 500 &&
              cache.entry_bytes(r3.entry_id) == 500,
          "stats/entry_bytes mismatch after update-in-place");
}

void test_erase_and_clear() {
    PrefixCache::Config cfg;
    cfg.block_tokens = 64;
    cfg.max_entries = 8;
    PrefixCache cache(cfg);

    const auto s1 = make_seq(64, 100);
    const auto s2 = make_seq(128, 100);

    const auto r1 = cache.insert(s1, 1000);
    const auto r2 = cache.insert(s2, 2000);
    check(cache.stats().entries == 2 && cache.stats().bytes_used == 3000, "setup failed");

    // Erase r2; r1 remains and s2 lookup falls back to r1 (64 tokens).
    check(cache.erase(r2.entry_id), "erase r2 should succeed");
    check(!cache.erase(r2.entry_id), "second erase r2 should return false");
    check(!cache.contains(r2.entry_id) && cache.contains(r1.entry_id), "contains mismatch after erase");
    check(cache.stats().entries == 1 && cache.stats().bytes_used == 1000 &&
              cache.stats().evictions == 0,
          "manual erase must not increment evictions");

    const auto hit_fallback = cache.lookup_longest(s2);
    check(hit_fallback.hit() && hit_fallback.entry_id == r1.entry_id &&
              hit_fallback.matched_tokens == 64,
          "after erasing 128-token entry, 128-token query should fall back to 64-token entry");

    // Clear removes remaining entries and zeroes live bytes/entries while preserving cumulative stats.
    cache.clear();
    check(cache.stats().entries == 0 && cache.stats().bytes_used == 0, "clear must empty cache");
    check(cache.stats().hits == 1, "clear should preserve cumulative hit stats");
    check(!cache.lookup_longest(s1).hit(), "cleared cache must miss");

    // Entry IDs stay monotonically increasing across clear().
    const auto r3 = cache.insert(s1, 500);
    check(r3.ok() && r3.entry_id > r2.entry_id, "entry IDs must be monotonic across clear");

    cache.reset_stats();
    const auto st = cache.stats();
    check(st.hits == 0 && st.misses == 0 && st.hit_tokens == 0 && st.evictions == 0 &&
              st.entries == 1 && st.bytes_used == 500,
          "reset_stats should zero counters without changing live entries/bytes");
}

void test_multi_turn_append_and_uint32_and_seed() {
    PrefixCache::Config cfg;
    cfg.block_tokens = 64;
    cfg.max_entries = 16;
    cfg.hash_seed = PrefixCache::hash_tag("nano-v1+chunkinv-attn-state-v1/b64/s16");
    PrefixCache cache(cfg);

    // Use Tekken-style std::vector<std::uint32_t>.
    std::vector<std::uint32_t> conv(150);
    std::iota(conv.begin(), conv.end(), 1000U);

    // Turn 1: 150 tokens -> miss -> commit aligned 128 tokens.
    check(!cache.lookup_longest(conv).hit(), "turn 1 must miss");
    const auto t1 = cache.insert(conv, 4096);
    check(t1.ok() && t1.stored_tokens == 128, "turn 1 should cache 128 tokens");

    // Turn 2: append assistant reply + next user message -> 290 tokens total.
    for (std::uint32_t i = 0; i < 140U; ++i) conv.push_back(5000U + i);
    const auto hit_t2 = cache.lookup_longest(conv);
    check(hit_t2.hit() && hit_t2.entry_id == t1.entry_id && hit_t2.matched_tokens == 128,
          "turn 2 must hit turn 1 at 128 tokens");
    const auto t2 = cache.insert(conv, 8192);
    check(t2.ok() && t2.stored_tokens == 256, "turn 2 should cache 256 tokens");

    // Turn 3: append more -> 400 tokens total -> hits turn 2 at 256 tokens.
    for (std::uint32_t i = 0; i < 110U; ++i) conv.push_back(9000U + i);
    const auto hit_t3 = cache.lookup_longest(conv);
    check(hit_t3.hit() && hit_t3.entry_id == t2.entry_id && hit_t3.matched_tokens == 256,
          "turn 3 must hit turn 2 at 256 tokens");

    // Branching sibling turn from turn 1 (shared first 128 tokens, different tokens after 128).
    std::vector<std::uint32_t> branch(conv.begin(), conv.begin() + 128);
    for (std::uint32_t i = 0; i < 140U; ++i) branch.push_back(77000U + i);
    const auto hit_branch = cache.lookup_longest(branch);
    check(hit_branch.hit() && hit_branch.entry_id == t1.entry_id && hit_branch.matched_tokens == 128,
          "branching turn must hit shared 128-token prefix");

    // Verify hash_tag produces distinct seeds for distinct contract tags.
    check(PrefixCache::hash_tag("v1/b64") != PrefixCache::hash_tag("v1/b256"),
          "distinct contract tags should hash distinctly");
}

}  // namespace

int main() {
    test_invalid_config();
    test_exact_and_partial_prefix_matches();
    test_boundary_alignment_64_and_256();
    test_collision_guard_exact_token_verify();
    test_lru_eviction_by_max_entries();
    test_lru_eviction_by_max_bytes_and_updates();
    test_erase_and_clear();
    test_multi_turn_append_and_uint32_and_seed();
    std::puts("PASS: strix::core::PrefixCache unit tests");
    return 0;
}
