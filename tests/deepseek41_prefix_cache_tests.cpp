#include "strix/ds41_fast_profile.hpp"
#include "strix/deepseek41_attention_host.hpp"
#include "strix/deepseek41_attention_state.hpp"
#include "strix/deepseek41_prefix_cache.hpp"
#include "strix/deepseek41_prefix_lockstep.hpp"
#include "strix/ds41_attention.hpp"
#include "strix/serve/cache_retention.hpp"
#include "strix/session/cache_identity.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <span>
#include <string>
#include <vector>

#ifdef _WIN32
namespace {
int setenv(const char* name, const char* value, int) { return _putenv_s(name, value); }
int setenv(const char* name, const wchar_t* value, int) {  // path::c_str() is wide on Windows
    return _wputenv_s(std::filesystem::path(name).wstring().c_str(), value);
}
int unsetenv(const char* name) { return _putenv_s(name, ""); }
}  // namespace
#endif

// The prefix cache on synthetic states whose every piece is a function of the prefix it covers (as a prefill's): a
// state assembled from cached blocks and a snapshot equals the state built directly (same digest), lookups find the
// longest snapshot and the deepest shared block, a different block (or a hash-colliding key) is never a hit, the budget
// evicts the least recently used snapshot and the blocks only it needed, and the prefill piece plan.
namespace {

namespace ds = strix::deepseek41;
namespace attn = strix::ds41::attn;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h * 0xff51afd7ed558ccdULL;
}

// A state of tokens[0, p) with pieces depending only on the prefix they cover.
ds::AttentionState synthetic(std::span<const std::uint32_t> tokens, std::uint32_t p) {
    std::vector<std::uint64_t> prefix(p + 1U, 0x1234U);  // prefix[i]: hash of tokens[0, i)
    for (std::uint32_t i = 0; i < p; ++i) prefix[i + 1U] = mix(prefix[i], tokens[i]);
    ds::AttentionState s;
    s.position = p;
    s.tokens.assign(tokens.begin(), tokens.begin() + p);
    s.next_token = static_cast<std::uint32_t>(prefix[p] % 129280U);
    const auto plan = attn::released_plan();
    for (std::uint32_t l = 0; l < plan.size(); ++l) {
        const auto& r = plan[l];
        ds::AttentionLayerState L;
        L.owns_kv = r.owns_kv;
        L.owns_index = r.owns_index;
        L.ratio = r.ratio;
        L.ring.resize(std::size_t{ds::AttentionHost::ring_capacity} * attn::kWindowEntryBytes);
        for (std::size_t i = 0; i < L.ring.size(); ++i) L.ring[i] = static_cast<std::uint8_t>(mix(prefix[p], l * 1000003ULL + i));
        if (r.owns_kv) {
            const std::uint32_t entries = p / r.ratio;
            L.kv.resize(std::size_t{entries} * attn::kKvEntryBytes);
            L.idx_keys.resize(std::size_t{entries} * attn::kIdxEntryBytes);
            for (std::uint32_t e = 0; e < entries; ++e) {
                const auto h = prefix[(e + 1U) * r.ratio];
                for (std::uint32_t b = 0; b < attn::kKvEntryBytes; ++b) L.kv[std::size_t{e} * attn::kKvEntryBytes + b] = static_cast<std::uint8_t>(mix(h, l * 7U + b));
                for (std::uint32_t b = 0; b < attn::kIdxEntryBytes; ++b)
                    L.idx_keys[std::size_t{e} * attn::kIdxEntryBytes + b] = static_cast<std::uint8_t>(mix(h, l * 11U + b + 999U));
            }
            if (r.ratio == 2U) {
                L.carry.assign(2U * attn::kHeadDim, 0.0F);
                L.carry_valid = p % 2U == 1U;
            }
        }
        L.topk_known = false;
        s.layers.push_back(std::move(L));
    }
    return s;
}

ds::PrefixCacheOptions ram_options(std::uint64_t budget) {
    ds::PrefixCacheOptions o;
    o.block = 256U;
    o.budget_bytes = budget;
    return o;
}

std::vector<std::uint32_t> random_tokens(std::size_t n, std::mt19937& rng) {
    std::vector<std::uint32_t> t(n);
    for (auto& x : t) x = static_cast<std::uint32_t>(rng() % 129280U);
    return t;
}

void test_roundtrip() {
    std::mt19937 rng(7);
    ds::PrefixCache cache(ram_options(0U));
    const auto a = random_tokens(1300, rng);
    expect(cache.lookup(a).resume == 0U, "empty cache misses");
    expect(cache.insert(synthetic(a, 1024U), 42U), "insert 1024");
    const auto hit = cache.lookup(a);
    expect(hit.resume == 1024U && hit.shared == 1024U && hit.logits_fnv == 42U, "hit at the last full block");
    const auto s = cache.state(a, hit.resume, hit.key);
    expect(s.digest(true) == synthetic(a, 1024U).digest(true), "assembled state == direct state (1024)");
    // a second prompt sharing 600 tokens: blocks 0..1 shared (512), no snapshot there
    auto b = a;
    b.resize(600);
    const auto tail = random_tokens(700, rng);
    b.insert(b.end(), tail.begin(), tail.end());
    const auto hb = cache.lookup(b);
    expect(hb.resume == 0U && hb.shared == 512U, "branch: no snapshot, shared 512");
    expect(cache.insert(synthetic(b, 512U), 1U), "insert at the branch point");
    expect(cache.stats().blocks == 4U, "the branch point reuses blocks 0..1");
    const auto hb2 = cache.lookup(b);
    expect(hb2.resume == 512U, "branch hit at 512");
    expect(cache.state(b, 512U, hb2.key).digest(true) == synthetic(b, 512U).digest(true), "assembled state == direct state (512)");
    expect(cache.insert(synthetic(b, 1280U), 2U), "insert b at 1280");
    expect(cache.lookup(b).resume == 1280U && cache.lookup(a).resume == 1024U, "both prompts resume at their own ends");
    expect(cache.state(b, 1280U, cache.lookup(b).key).digest(true) == synthetic(b, 1280U).digest(true), "assembled == direct (1280)");
    // a different token inside block 0 is a miss
    auto c = a;
    c[3] ^= 1U;
    expect(cache.lookup(c).resume == 0U && cache.lookup(c).shared == 0U, "a changed token misses");
    // the exact prompt length on a boundary: resume == size
    std::vector<std::uint32_t> exact(a.begin(), a.begin() + 1024);
    const auto he = cache.lookup(exact);
    expect(he.resume == 1024U && he.next_token == synthetic(a, 1024U).next_token, "full hit gives the next token");
    bool threw = false;
    try {
        (void)cache.state(c, 1024U, hit.key);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "state() refuses a prompt that does not match the key");
}

void test_canonical_bytes() {
    std::mt19937 rng(37);
    auto a = synthetic(random_tokens(512, rng), 512U), b = a;
    const auto inactive = a.position % ds::AttentionHost::ring_capacity;
    b.layers[0].ring[inactive * attn::kWindowEntryBytes] ^= 1U;
    b.layers[0].topk = {1, 2, 3}; b.layers[0].topk_known = true;
    for (auto& layer : b.layers)
        if (!layer.carry_valid) std::fill(layer.carry.begin(), layer.carry.end(), 1.0F);
    expect(ds::canonical_attention_state_bytes(a) == ds::canonical_attention_state_bytes(b), "canonical bytes ignore inactive ring, topk and invalid carry contents");
    b = a;
    const auto active = (a.position - 1U) % ds::AttentionHost::ring_capacity;
    b.layers[0].ring[active * attn::kWindowEntryBytes] ^= 1U;
    expect(ds::canonical_attention_state_bytes(a) != ds::canonical_attention_state_bytes(b), "canonical bytes detect live ring changes");
    b = a; b.tokens[0] ^= 1U;
    expect(ds::canonical_attention_state_bytes(a) != ds::canonical_attention_state_bytes(b), "canonical bytes retain tokens");
    b = a; ++b.next_token;
    expect(ds::canonical_attention_state_bytes(a) != ds::canonical_attention_state_bytes(b), "canonical bytes retain next token");
}

void test_budget() {
    std::mt19937 rng(11);
    const auto one = ds::PrefixCache::snapshot_bytes(synthetic(random_tokens(512, rng), 512U));
    ds::PrefixCache cache(ram_options(one * 2U + one / 2U));  // two snapshots of 512 fit, not three
    const auto a = random_tokens(512, rng), b = random_tokens(512, rng), c = random_tokens(512, rng);
    expect(cache.insert(synthetic(a, 512U), 0U), "a fits");
    expect(cache.insert(synthetic(b, 512U), 0U), "b fits");
    (void)cache.state(a, 512U, cache.lookup(a).key);  // a used: b is the least recently used
    expect(cache.insert(synthetic(c, 512U), 0U), "c fits after an eviction");
    expect(cache.lookup(a).resume == 512U && cache.lookup(b).resume == 0U && cache.lookup(c).resume == 512U, "LRU evicted b");
    expect(cache.lookup(b).shared == 0U, "b's blocks went with its snapshot");
    expect(cache.stats().bytes <= one * 2U + one / 2U, "within the budget");
    ds::PrefixCache tiny(ram_options(one / 2U));
    expect(!tiny.insert(synthetic(a, 512U), 0U), "a snapshot larger than the budget is refused");
    // determinism: two caches fed the same calls hold the same entries
    ds::PrefixCache x(ram_options(one * 2U)), y(ram_options(one * 2U));
    for (int i = 0; i < 6; ++i) {
        const auto t = random_tokens(768, rng);
        for (auto* q : {&x, &y}) {
            (void)q->insert(synthetic(t, 512U), 0U);
            (void)q->insert(synthetic(t, 768U), 0U);
        }
    }
    expect(x.stats().bytes == y.stats().bytes && x.stats().snapshots == y.stats().snapshots, "same calls, same cache");
}

void test_pieces() {
    using V = std::vector<std::uint32_t>;
    expect(ds::plan_prefill_pieces(0, 0, 1000, 256, 4096) == V{768, 1000}, "miss: last full block, then the tail");
    expect(ds::plan_prefill_pieces(0, 0, 1024, 256, 4096) == V{1024}, "aligned prompt: one run");
    expect(ds::plan_prefill_pieces(768, 768, 1000, 256, 4096) == V{1000}, "hit at the last full block: the tail only");
    expect(ds::plan_prefill_pieces(0, 512, 2000, 256, 4096) == V{512, 1792, 2000}, "branch point first");
    expect(ds::plan_prefill_pieces(512, 1024, 1100, 256, 4096) == V{1024, 1100}, "branch point is the last full block");
    expect(ds::plan_prefill_pieces(0, 0, 10000, 256, 4096) == V{4096, 8192, 9984, 10000}, "max_rows pieces on block boundaries");
    expect(ds::plan_prefill_pieces(1024, 0, 1024, 256, 4096).empty(), "full hit: nothing to run");
    expect(ds::plan_prefill_pieces(0, 0, 100, 256, 4096) == V{100}, "short prompt: one run");
    // two-rank row split: no piece shorter than 9 rows
    expect(ds::plan_prefill_pieces(0, 0, 1029, 256, 4096, 9) == V{768, 1029}, "a 5-row tail moves the split one block back");
    expect(ds::plan_prefill_pieces(0, 0, 1040, 256, 4096, 9) == V{1024, 1040}, "a 16-row tail keeps the last full block");
    expect(ds::plan_prefill_pieces(0, 0, 1024, 256, 4096, 9) == V{1024}, "aligned prompt: one run");
    expect(ds::plan_prefill_pieces(0, 1792, 1800, 256, 4096, 9) == V{1536, 1800}, "a shared boundary 8 rows before the end is dropped");
    expect(ds::plan_prefill_pieces(0, 0, 4100, 256, 4096, 9) == V{3840, 4100}, "max_rows split never leaves a short piece");
    expect(ds::plan_prefill_pieces(0, 0, 8197, 256, 4096, 9) == V{4096, 7936, 8197}, "max_rows piece then the last full block");
    {
        std::mt19937 rng(3);
        ds::PrefixCache cache(ram_options(0U));
        const auto t = random_tokens(1029, rng);
        (void)cache.insert(synthetic(t, 1024U), 0U);
        expect(cache.lookup(t).resume == 1024U, "min_rows 1: resume at the boundary 5 rows before the end");
        expect(cache.lookup(t, 9U).resume == 0U, "min_rows 9: that snapshot is passed over");
        std::vector<std::uint32_t> exact(t.begin(), t.begin() + 1024);
        expect(cache.lookup(exact, 9U).resume == 1024U, "min_rows 9: a full hit is still a hit");
        (void)cache.insert(synthetic(t, 768U), 0U);
        const auto sampling = cache.lookup(exact, 9U, true);
        expect(sampling.resume == 768U && sampling.shared == 1024U, "sampling leaves a tail that can produce logits");
        expect(cache.lookup(exact, 0U, true).resume == 768U, "sampling never reuses the full prompt's greedy token");
    }
    expect(ds::plan_prefill_pieces(0, 0, 8192, 256, 4096, 9, true) == V{4096, 7936, 8192}, "before_tail: one block before an aligned end");
    expect(ds::plan_prefill_pieces(0, 0, 8000, 256, 4096, 9, true) == V{4096, 7680, 7936, 8000}, "before_tail: one block before the last full block");
    expect(ds::plan_prefill_pieces(7936, 7936, 8192, 256, 4096, 9, true) == V{8192}, "before_tail: nothing before the resume point");
    // cohort resumed suffix (#1589): max_rows pieces aligned to window_rows (8), short follow-up stays one piece
    expect(ds::plan_prefill_pieces(1024, 0, 31472, 4096, 4096, 9) == V{5120, 9216, 13312, 17408, 21504, 25600, 28672, 31472},
           "resumed cohort suffix > max_rows splits into bounded aligned pieces");
    expect(ds::plan_prefill_pieces(46992, 0, 47005, 4096, 4096, 9) == V{47005},
           "resumed cohort suffix <= max_rows stays one piece");
}

namespace fs = std::filesystem;

fs::path fresh_dir(const std::string& name) {
    const auto d = fs::temp_directory_path() / ("ds41-prefix-cache-test-" + name);
    fs::remove_all(d);
    return d;
}

ds::PrefixCacheOptions disk_options(const fs::path& dir, std::uint64_t ram = 0, std::uint64_t disk = 0) {
    ds::PrefixCacheOptions o;
    o.block = 256;
    o.budget_bytes = ram;
    o.dir = dir;
    o.disk_budget_bytes = disk;
    o.model_id[0] = 7;
    return o;
}

void test_runs() {
    using V = std::vector<std::uint32_t>;
    const auto runs = [](std::uint32_t resume, std::uint32_t shared, std::uint32_t total, std::uint32_t max_rows, std::uint32_t min_rows, bool bt) {
        return ds::plan_prefill_runs(resume, shared, total, 256, max_rows, min_rows, bt);
    };
    auto r = runs(0, 0, 1000, 4096, 9, true);
    expect(r.ends == V{1000} && r.points == V{512, 768}, "miss: one run, the last full block and before-tail inside it");
    r = runs(0, 512, 2000, 4096, 9, false);
    expect(r.ends == V{2000} && r.points == V{512, 1792}, "branch point and last full block inside the run");
    r = runs(0, 0, 10000, 4096, 9, true);
    expect(r.ends == (V{4096, 8192, 10000}) && r.points == (V{9728, 9984}), "max_rows runs from resume; points inside the last");
    r = runs(9728, 9728, 16573, 2048, 9, true);
    expect(r.ends == (V{11776, 13824, 15872, 16573}) && r.points == (V{16128, 16384}), "agent turn: 4 runs instead of 6");
    r = runs(0, 0, 8192, 4096, 9, true);
    expect(r.ends == (V{4096, 8192}) && r.points == V{7936}, "aligned prompt: max_rows runs, before-tail inside the last");
    r = runs(1024, 0, 1024, 4096, 9, true);
    expect(r.ends.empty() && r.points.empty(), "full hit: nothing to run");
    r = runs(0, 0, 100, 4096, 9, true);
    expect(r.ends == V{100} && r.points.empty(), "short prompt: one run, no point");
    // reach: a point far before its run's end splits the run; extra: one more boundary (a chat's stable prefix)
    auto q = ds::plan_prefill_runs(0, 1280, 2020, 256, 2048, 9, true, 512);
    expect(q.ends == (V{1280, 2020}) && q.points == (V{1536, 1792}), "reach: the branch point 740 rows before the end splits");
    q = ds::plan_prefill_runs(0, 0, 2904, 256, 2048, 9, true, 512);
    expect(q.ends == (V{2048, 2904}) && q.points == (V{2560, 2816}), "reach: near points stay inside");
    q = ds::plan_prefill_runs(0, 0, 3000, 256, 4096, 9, false, 0, 1300);
    expect(q.ends == V{3000} && q.points == (V{1280, 2816}), "extra point (stable prefix) inside the run");
    q = ds::plan_prefill_runs(0, 0, 3000, 256, 4096, 9, false, 0, 1300, 2060);
    expect(q.ends == V{3000} && q.points == (V{1280, 2048, 2816}), "both stable and ephemeral prefix points retained");
    q = ds::select_prefix_prefill_plan(0, 0, 3000, 256, 4096, 9, true, true, false, 0, 1300, 2060);
    expect(q.ends == V{3000} && q.points == (V{1280, 2048, 2816}), "select_prefix_prefill_plan retains both stable and ephemeral marks");
    q = ds::select_prefix_prefill_plan(0, 0, 3000, 256, 4096, 9, true, true, false, 0, 1300, 1300);
    expect(q.ends == V{3000} && q.points == (V{1280, 2816}), "equal stable and ephemeral marks deduplicate");
    q = ds::plan_prefill_runs(0, 0, 3000, 256, 4096, 9, false, 512, 1300);
    expect(q.ends == (V{1280, 3000}) && q.points == V{2816}, "extra point beyond reach splits");
    q = ds::plan_prefill_runs(1536, 1536, 3000, 256, 4096, 9, false, 512, 1300);
    expect(q.ends == V{3000} && q.points == V{2816}, "extra point before the resume: none");
    for (const auto rows : {2048U, 3000U, 4096U}) {
        const auto baseline = ds::plan_prefill_pieces(0, 0, 8217, rows, rows, 9);
        const auto admitted = ds::select_prefix_prefill_plan(0, 1280, 8217, 256, rows, 9, true, true, false, 0, 1300);
        expect(admitted.ends == baseline, "default keeps OFF endpoints, including non-block-sized runs");
        expect(std::find(admitted.points.begin(), admitted.points.end(), 1280U) != admitted.points.end(), "far stable point is retained without a split");
        for (const bool inrun : {false, true}) {
            const auto denied = ds::select_prefix_prefill_plan(0, 1280, 8217, 256, rows, 9, false, inrun, true, 512, 1300);
            expect(denied.ends == baseline && denied.points.empty(), "pressure removes all cache points and legacy splits");
        }
    }
    const auto legacy = ds::select_prefix_prefill_plan(0, 1280, 3000, 256, 4096, 9, true, false, true, 0, 0);
    expect(legacy.ends == ds::plan_prefill_pieces(0, 1280, 3000, 256, 4096, 9, true), "explicit inrun OFF preserves legacy planner");
    // a point's snapshot does not know the next token: never a whole-prompt hit, a resume with rows left still is
    std::mt19937 rng(5);
    ds::PrefixCache cache(ram_options(0U));
    const auto a = random_tokens(1024, rng);
    auto s = synthetic(a, 768U);
    s.next_token = ds::kPrefixUnknownNextToken;
    expect(cache.insert(s, 0U), "insert an in-run snapshot");
    auto b = a;
    b.resize(768);
    expect(cache.lookup(b, 9).resume == 0U, "prompt == in-run snapshot: no whole-prompt hit");
    expect(cache.lookup(a, 9).resume == 768U, "longer prompt resumes at the in-run snapshot");
    expect(cache.insert(synthetic(a, 1024U), 7U) && cache.lookup(a, 9).resume == 1024U, "a run's own snapshot is a whole-prompt hit");
}

void flip_byte(const fs::path& f, std::size_t at) {
    std::fstream io(f, std::ios::in | std::ios::out | std::ios::binary);
    io.seekg(static_cast<std::streamoff>(at));
    char c = 0;
    io.read(&c, 1);
    c = static_cast<char>(c ^ 0x10);
    io.seekp(static_cast<std::streamoff>(at));
    io.write(&c, 1);
}

std::string file_name(const char* prefix, std::uint64_t key, const char* ext) {
    char name[64];
    std::snprintf(name, sizeof name, "%s-%016llx.%s", prefix, static_cast<unsigned long long>(key), ext);
    return name;
}

void test_disk() {
    std::mt19937 rng(21);
    const auto dir = fresh_dir("disk");
    const auto a = random_tokens(1300, rng);
    const auto direct1024 = synthetic(a, 1024U).digest(true), direct512 = synthetic(a, 512U).digest(true);
    {
        ds::PrefixCache cache(disk_options(dir));
        expect(cache.insert(synthetic(a, 512U), 5U), "disk: insert 512");
        expect(cache.insert(synthetic(a, 1024U), 6U), "disk: insert 1024");
        cache.flush();
        const auto st = cache.stats();
        expect(st.disk_blocks == 4U && st.disk_snapshots == 2U && st.written_files == 6U && st.write_errors == 0U, "disk: 4 block files + 2 snapshot files");
        cache.clear_ram();
        const auto hit = cache.lookup(a);
        expect(hit.resume == 1024U && hit.disk && hit.logits_fnv == 6U, "disk: hit after the RAM tier was cleared");
        const auto s = cache.state(a, hit.resume, hit.key);
        expect(s.digest(true) == direct1024, "disk: state read back == direct state");
        expect(cache.stats().disk_hits == 1U && cache.last_load().disk_files == 5U, "disk: 4 blocks + 1 snapshot read");
        const auto again = cache.lookup(a);
        expect(again.resume == 1024U && !again.disk, "disk: promoted into RAM");
    }
    {  // restart: a new cache on the directory
        ds::PrefixCache cache(disk_options(dir));
        const auto st = cache.stats();
        expect(st.scanned_files == 6U && st.ignored_files == 0U && st.disk_snapshots == 2U, "restart: 6 files, none ignored");
        const auto hit = cache.lookup(a);
        expect(hit.resume == 1024U && hit.disk && hit.next_token == synthetic(a, 1024U).next_token, "restart: hit from disk");
        expect(cache.state(a, hit.resume, hit.key).digest(true) == direct1024, "restart: state == direct");
        // a session snapshot: only the new entries (kv_from 1024)
        auto longer = a;
        longer.resize(1024);
        const auto more = random_tokens(600, rng);
        longer.insert(longer.end(), more.begin(), more.end());
        auto s1536 = synthetic(longer, 1536U);
        for (auto& L : s1536.layers)
            if (L.owns_kv) {
                L.kv.erase(L.kv.begin(), L.kv.begin() + static_cast<std::ptrdiff_t>(1024U / L.ratio * attn::kKvEntryBytes));
                L.idx_keys.erase(L.idx_keys.begin(), L.idx_keys.begin() + static_cast<std::ptrdiff_t>(1024U / L.ratio * attn::kIdxEntryBytes));
            }
        expect(cache.covered(longer, 1536U) == 1024U, "covered: 1024 in both tiers");
        expect(cache.insert(s1536, 0U, 1024U), "insert with kv_from 1024");
        cache.clear_ram();
        const auto h2 = cache.lookup(longer);
        expect(h2.resume == 1536U && cache.state(longer, 1536U, h2.key).digest(true) == synthetic(longer, 1536U).digest(true), "kv_from insert == direct");
    }
    {  // another model's files are ignored
        auto o = disk_options(fresh_dir("other"));
        {
            ds::PrefixCache x(o);
            (void)x.insert(synthetic(a, 512U), 1U);
        }
        o.model_id[0] = 8;
        ds::PrefixCache y(o);
        expect(y.stats().ignored_files == 3U && y.lookup(a).resume == 0U, "another model's files are ignored");
    }
    {  // a corrupt block file at depth 3: the snapshot at 512 survives, what hangs below block 3 is dropped
        const auto name = file_name("b", ds::prefix_key(a, 256U, 3U), "blk");
        flip_byte(dir / name, 5000U);
        ds::PrefixCache cache(disk_options(dir));
        expect(cache.stats().ignored_files >= 3U, "corrupt: the bad block and its orphans are ignored");
        const auto hit = cache.lookup(a);
        expect(hit.resume == 512U && cache.state(a, 512U, hit.key).digest(true) == direct512, "corrupt: resume at 512, state == direct");
        expect(!fs::exists(dir / name), "corrupt: the bad file is deleted");
    }
    {  // a file that goes bad after the open: load throws, forget drops the path, the cache stays usable
        ds::PrefixCache cache(disk_options(fresh_dir("late")));
        (void)cache.insert(synthetic(a, 1024U), 1U);
        cache.flush();
        cache.clear_ram();
        const auto hit = cache.lookup(a);
        flip_byte(cache.options().dir / file_name("b", ds::prefix_key(a, 256U, 2U), "blk"), 300U);
        bool threw = false;
        try {
            (void)cache.load(a, hit.resume, hit.key);
        } catch (const ds::PrefixCacheReadError&) {
            threw = true;
        }
        expect(threw, "late corruption: load throws a read error");
        cache.forget(a, hit.resume);
        expect(cache.lookup(a).resume == 0U && cache.stats().disk_blocks == 0U, "forget: the path is gone");
        expect(cache.insert(synthetic(a, 1024U), 1U), "forget: insert again");
    }
    {  // the disk budget: LRU over disk snapshots
        const auto x = random_tokens(512, rng), y = random_tokens(512, rng), z = random_tokens(512, rng);
        std::uint64_t one = 0;
        {
            ds::PrefixCache probe(disk_options(fresh_dir("probe")));
            (void)probe.insert(synthetic(x, 512U), 0U);
            one = probe.stats().disk_bytes;
        }
        ds::PrefixCache cache(disk_options(fresh_dir("budget"), 0U, one * 2U + one / 2U));
        (void)cache.insert(synthetic(x, 512U), 0U);
        (void)cache.insert(synthetic(y, 512U), 0U);
        (void)cache.state(x, 512U, cache.lookup(x).key);
        (void)cache.insert(synthetic(z, 512U), 0U);
        cache.clear_ram();
        expect(cache.lookup(x).resume == 512U && cache.lookup(y).resume == 0U && cache.lookup(z).resume == 512U, "disk LRU evicted y");
        expect(cache.stats().disk_bytes <= one * 2U + one / 2U, "disk within its budget");
        cache.flush();
        std::set<fs::path> expected;
        for (const auto* tokens : {&x, &z}) {
            expected.insert(file_name("b", ds::prefix_key(*tokens, 256U, 1U), "blk"));
            const auto leaf = ds::prefix_key(*tokens, 256U, 2U);
            expected.insert(file_name("b", leaf, "blk"));
            expected.insert(file_name("s", leaf, "snp"));
        }
        const auto settled = [&] {
            std::set<fs::path> files;
            bool temporary = false;
            for (const auto& e : fs::directory_iterator(cache.options().dir)) {
                if (!e.is_regular_file()) continue;
                if (e.path().extension() == ".tmp") temporary = true;
                else files.insert(e.path().filename());
            }
            expect(files == expected && files.size() == 6U, "only both retained chains exist after eviction");
            return !temporary;
        };
        bool clean = settled();
#ifdef _WIN32
        // Windows can briefly list a delete-pending temporary name after
        // the writer drains. Committed filenames must match on every scan.
        for (int i = 0; !clean && i < 5; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            clean = settled();
        }
#endif
        expect(clean, "no temporary files after eviction");
    }
    {  // two ranks after a restart, one lost a file: retain() leaves both with the same entries
        const auto d0 = fresh_dir("r0"), d1 = fresh_dir("r1");
        const auto t = random_tokens(1100, rng);
        for (const auto& d : {d0, d1}) {
            ds::PrefixCache c(disk_options(d));
            (void)c.insert(synthetic(t, 512U), 0U);
            (void)c.insert(synthetic(t, 1024U), 0U);
        }
        fs::remove(d1 / file_name("s", ds::prefix_key(t, 256U, 4U), "snp"));
        ds::PrefixCache c0(disk_options(d0)), c1(disk_options(d1));
        const auto i0 = c0.inventory(), i1 = c1.inventory();
        expect(i0 != i1, "retain: inventories differ before");
        (void)c0.retain(i1);
        (void)c1.retain(i0);
        expect(c0.inventory() == c1.inventory(), "retain: same inventories after");
        expect(c0.lookup(t).resume == 512U && c1.lookup(t).resume == 512U, "retain: both resume at 512");
    }
    {  // Refused persistence does not serialize/enqueue anything and still retains RAM.
        auto o = disk_options(fresh_dir("resources"));
        o.queue_budget_bytes = 1;
        ds::PrefixCache cache(o);
        expect(cache.insert(synthetic(a, 512U), 1U), "queue refusal retains RAM");
        const auto st = cache.stats();
        expect(st.disk_resource_refused == 1 && st.disk_blocks == 0 && st.queued_bytes == 0 && st.queue_peak_bytes == 0,
               "oversize payload rejected before queue reservation");
        expect(cache.lookup(a).resume == 512U, "RAM hit after persistence refusal");
    }
    {
        auto o = disk_options(fresh_dir("free-floor"));
        o.min_free_bytes = UINT64_MAX;
        ds::PrefixCache cache(o);
        expect(cache.insert(synthetic(a, 512U), 1U), "free-space refusal retains RAM");
        expect(cache.stats().disk_resource_refused == 1 && cache.stats().queued_bytes == 0, "free-space denial releases queue reservation");
    }
    {
        auto o = disk_options(fresh_dir("peer-denial"));
        unsigned calls = 0;
        o.disk_admission = [&](bool local) { expect(local, "local admission succeeds"); ++calls; return false; };
        ds::PrefixCache cache(o);
        expect(cache.insert(synthetic(a, 512U), 1U), "peer denial retains RAM");
        expect(calls == 1 && cache.inventory().empty() && cache.stats().queued_bytes == 0, "peer denial is all-or-nothing");
    }
#if defined(__unix__)
    {
        std::uint64_t one = 0;
        {
            ds::PrefixCache probe(disk_options(fresh_dir("aggregate-probe")));
            expect(probe.insert(synthetic(a, 512U), 1U), "aggregate sizing probe");
            one = probe.stats().disk_bytes;
        }
        const auto root = fresh_dir("aggregate");
        auto x = disk_options(root / "ns0"), y = disk_options(root / "ns1");
        x.quota_dir = y.quota_dir = root;
        x.aggregate_disk_budget_bytes = y.aggregate_disk_budget_bytes = one + one / 2U;
        ds::PrefixCache c0(x), c1(y);
        expect(c0.insert(synthetic(a, 512U), 1U), "first namespace fits aggregate quota");
        c0.flush();
        expect(!c0.inventory().empty(), "first namespace really persisted");
        expect(c1.insert(synthetic(a, 512U), 1U), "second namespace refusal retains RAM");
        expect(c1.inventory().empty() && c1.stats().disk_resource_refused == 1, "existing sibling files consume aggregate quota");
        bool owned = false;
        try { ds::PrefixCache duplicate(x); }
        catch (const std::runtime_error&) { owned = true; }
        expect(owned, "a second owner cannot scan or delete a live namespace");
    }
    {  // A full tier under a service-directory quota of the same size: the tier's LRU makes room before the quota is
       // checked, so new states keep persisting (the quota counts files on disk, so evicting after it refused forever).
        const auto x = random_tokens(512, rng), y = random_tokens(512, rng), z = random_tokens(512, rng);
        std::uint64_t one = 0;
        {
            ds::PrefixCache probe(disk_options(fresh_dir("full-probe")));
            expect(probe.insert(synthetic(x, 512U), 0U), "full-tier sizing probe");
            one = probe.stats().disk_bytes;
        }
        const auto root = fresh_dir("full");
        auto o = disk_options(root / "ns0", 0U, one * 2U + one / 2U);
        o.quota_dir = root;
        o.aggregate_disk_budget_bytes = one * 2U + one / 2U;
        ds::PrefixCache cache(o);
        // (one write at a time: a write in flight counts twice against the quota, as its reservation and its file)
        expect(cache.insert(synthetic(x, 512U), 0U), "full tier: x fits");
        cache.flush();
        expect(cache.insert(synthetic(y, 512U), 0U), "full tier: y fits");
        cache.flush();
        expect(cache.stats().disk_snapshots == 2U && cache.stats().disk_resource_refused == 0U, "full tier: x and y on disk");
        (void)cache.state(x, 512U, cache.lookup(x).key);
        expect(cache.insert(synthetic(z, 512U), 0U), "full tier: z inserted");
        cache.flush();
        const auto st = cache.stats();
        expect(st.disk_resource_refused == 0U, "full tier: the quota did not refuse z");
        expect(st.disk_evicted_snapshots == 1U && st.disk_bytes <= one * 2U + one / 2U, "full tier: one state evicted, within budget");
        cache.clear_ram();
        expect(cache.lookup(z).resume == 512U && cache.lookup(z).disk, "full tier: z persisted");
        expect(cache.lookup(x).resume == 512U && cache.lookup(y).resume == 0U, "full tier: the least recently used (y) went");
        std::uint64_t physical = 0;
        for (const auto& e : fs::recursive_directory_iterator(root))
            if (e.is_regular_file() && (e.path().extension() == ".blk" || e.path().extension() == ".snp")) physical += e.file_size();
        expect(physical <= one * 2U + one / 2U, "full tier: files on disk within the quota");
    }
    {  // The quota is exactly one state; no spare room for in-flight double counting.
        const auto x = random_tokens(512, rng), y = random_tokens(512, rng);
        std::uint64_t one = 0;
        {
            ds::PrefixCache probe(disk_options(fresh_dir("tight-probe")));
            expect(probe.insert(synthetic(x, 512U), 0U), "tight sizing probe");
            one = probe.stats().disk_bytes;
        }
        const auto root = fresh_dir("tight");
        auto o = disk_options(root / "ns0", 0U, one);
        o.quota_dir = root; o.aggregate_disk_budget_bytes = one;
        ds::PrefixCache cache(o);
        expect(cache.insert(synthetic(x, 512U), 0U), "tight first state");
        // Deliberately no flush: eviction must drain pending writes and deletions before reserving y.
        expect(cache.insert(synthetic(y, 512U), 0U), "tight replacement without caller flush");
        cache.flush(); cache.clear_ram();
        expect(cache.lookup(y).resume == 512U && cache.lookup(y).disk, "tight replacement persisted");
        expect(cache.lookup(x).resume == 0U && cache.stats().disk_bytes <= one, "tight old state evicted within quota");
    }
#endif
    for (const char* n : {"disk", "other", "late", "probe", "budget", "r0", "r1", "resources", "free-floor", "peer-denial", "aggregate", "aggregate-probe", "full", "full-probe", "tight", "tight-probe"}) fs::remove_all(fs::temp_directory_path() / (std::string("ds41-prefix-cache-test-") + n));
}

}  // namespace

// The whole-prompt route pin (AttentionState::prompt_route, the explicit prompt tile): every block and snapshot is
// filed under the chain of its prompt's pin. A lookup with the same pin reuses the state (a cache hit; load hands the
// pin back for the continuation), a lookup with another pin misses it (never a mixed-route state), both pins of the same
// tokens coexist without sharing a block, and pin 0 keeps the historical keys (EXACT unchanged). RAM and disk.
// forget() heals a divergence in either tier: after it the prefix is a miss in RAM and on disk, so two ranks that
// both forget a key agree again whichever tier held it (a RAM-only entry used to survive and differ on every lookup).
void test_forget_both_tiers() {
    std::mt19937 rng(41);
    const auto a = random_tokens(1024, rng);
    auto b = a;  // shares a's first block, then differs
    for (std::size_t i = 256; i < b.size(); ++i) b[i] = static_cast<std::uint32_t>(rng() % 129280U);
    const auto c = random_tokens(512, rng);  // unrelated
    {
        ds::PrefixCache cache(ram_options(0U));  // RAM tier only
        expect(cache.insert(synthetic(a, 512U), 0U) && cache.insert(synthetic(a, 768U), 0U), "forget: a stored at two boundaries");
        expect(cache.insert(synthetic(b, 512U), 0U) && cache.insert(synthetic(c, 512U), 0U), "forget: b and c stored");
        const auto before = cache.stats();
        expect(cache.lookup(a).resume == 768U && cache.lookup(b).resume == 512U, "forget: RAM hits before");
        cache.forget(a, 768U);
        const auto la = cache.lookup(a);
        expect(la.resume == 0U && la.shared == 0U && la.key == 0U, "forget: the RAM entry is gone (miss, no shared blocks)");
        const auto lb = cache.lookup(b);
        expect(lb.resume == 0U && lb.shared == 0U, "forget: what hangs below a forgotten block goes with it");
        expect(cache.lookup(c).resume == 512U, "forget: an unrelated prefix stays");
        const auto after = cache.stats();
        expect(after.ram_dropped == 3U && after.snapshots == 1U && after.blocks == 2U, "forget: three RAM snapshots dropped, c's remain");
        ds::PrefixCache only(ram_options(0U));
        expect(only.insert(synthetic(c, 512U), 0U), "forget: reference cache holds c alone");
        expect(after.bytes < before.bytes && after.bytes == only.stats().bytes, "forget: the RAM charge is released exactly");
        expect(after.evicted_snapshots == before.evicted_snapshots, "forget: not counted as an eviction");
        cache.forget(a, 768U);  // idempotent: the retry loop of a difference ends
        expect(cache.stats().ram_dropped == 3U && cache.lookup(a).resume == 0U, "forget: a second forget changes nothing");
        expect(cache.insert(synthetic(a, 768U), 0U) && cache.lookup(a).resume == 768U, "forget: the prefix can be stored again");
        const auto s = cache.state(a, 768U, cache.lookup(a).key);
        expect(s.position == 768U && s.layers.size() == synthetic(a, 768U).layers.size(), "forget: the new entry loads");
        // a position below one block names no block: nothing is forgotten
        cache.forget(a, 255U);
        expect(cache.lookup(a).resume == 768U, "forget: a position inside the first block forgets nothing");
        // another route pin is another chain
        cache.forget(a, 768U, 1U);
        expect(cache.lookup(a).resume == 768U, "forget: a different route pin leaves this one");
    }
    {
        // two "ranks": rank 0 holds a RAM entry rank 1 lacks; both forget; both miss (the difference does not repeat)
        ds::PrefixCache r0(ram_options(0U)), r1(ram_options(0U));
        expect(r0.insert(synthetic(a, 512U), 0U), "forget: rank 0 stored");
        expect(r0.lookup(a).resume != r1.lookup(a).resume, "forget: the ranks differ");
        r0.forget(a, 512U);
        r1.forget(a, 512U);
        const auto x = r0.lookup(a), y = r1.lookup(a);
        expect(x.resume == y.resume && x.shared == y.shared && x.key == y.key && x.resume == 0U, "forget: both ranks take the miss");
    }
    {
        // a state leased by a reader outlives the forget
        ds::PrefixCache cache(ram_options(0U));
        expect(cache.insert(synthetic(a, 512U), 0U), "forget: stored for the lease");
        const auto key = cache.lookup(a).key;
        const auto held = cache.load(a, 512U, key);
        cache.forget(a, 512U);
        const auto want = synthetic(a, 512U);
        bool same = held.position == want.position && held.layers.size() == want.layers.size();
        for (std::size_t l = 0; same && l < want.layers.size(); ++l)
            same = held.layers[l].ring == want.layers[l].ring && held.layers[l].kv == want.layers[l].kv;
        expect(same, "forget: a loaded state keeps its bytes");
    }
    {
        // both tiers: the entry is in RAM and on disk; forget clears both, and a restart finds nothing
        const auto dir = fs::temp_directory_path() / ("strix-ds41-forget-" + std::to_string(std::random_device{}()));
        fs::remove_all(dir);
        auto o = ram_options(0U);
        o.dir = dir;
        {
            ds::PrefixCache cache(o);
            expect(cache.insert(synthetic(a, 512U), 0U) && cache.insert(synthetic(c, 512U), 0U), "forget: stored in both tiers");
            cache.flush();
            expect(cache.stats().snapshots == 2U && cache.stats().disk_snapshots == 2U, "forget: two snapshots per tier");
            cache.forget(a, 512U);
            const auto st = cache.stats();
            expect(st.snapshots == 1U && st.disk_snapshots == 1U && st.ram_dropped == 1U && st.disk_dropped == 2U,
                   "forget: one snapshot left in each tier");
            expect(cache.lookup(a).resume == 0U && cache.lookup(a).shared == 0U, "forget: a miss in both tiers");
            expect(cache.lookup(c).resume == 512U, "forget: the other prefix stays in both tiers");
            cache.flush();
        }
        {
            ds::PrefixCache cache(o);
            expect(cache.lookup(a).resume == 0U && cache.lookup(c).resume == 512U, "forget: the files went too");
        }
        fs::remove_all(dir);
    }
}

void test_route_pin() {
    std::mt19937 rng(43);
    const auto dir = fresh_dir("route-pin");
    const auto a = random_tokens(1100, rng);
    auto tile512 = synthetic(a, 512U);
    tile512.prompt_route = 1U;
    // the same tokens computed under the other pin: other bits (a stand-in for the non-tile arithmetic)
    auto off512 = synthetic(a, 512U);
    for (auto& L : off512.layers)
        for (auto& b : L.ring) b = static_cast<std::uint8_t>(b ^ 0x5AU);
    std::uint64_t key0 = 0;
    {
        ds::PrefixCache cache(disk_options(dir));
        expect(cache.insert(tile512, 7U), "pin: insert the tile state");
        expect(cache.lookup(a).resume == 0U, "pin: a pin-0 prompt misses the tile state");
        const auto hit = cache.lookup(a, 1U, false, 1U);
        expect(hit.resume == 512U && hit.logits_fnv == 7U, "pin: a tile prompt hits the tile state");
        const auto s = cache.state(a, hit.resume, hit.key, 1U);
        expect(s.prompt_route == 1U && s.digest(true) == tile512.digest(true), "pin: the state and its pin come back");
        expect(cache.insert(off512, 8U), "pin: insert the pin-0 state of the same tokens");
        const auto h0 = cache.lookup(a);
        key0 = h0.key;
        expect(h0.resume == 512U && h0.logits_fnv == 8U && h0.key != hit.key, "pin: pin 0 hits its own state under another key");
        expect(cache.state(a, h0.resume, h0.key).digest(true) == off512.digest(true), "pin: no block shared across pins");
        expect(cache.stats().blocks == 4U && cache.stats().snapshots == 2U, "pin: two chains of 2 blocks");
        cache.flush();
    }
    {   // restart: both chains validate from the disk files, the pins still separate them
        ds::PrefixCache cache(disk_options(dir));
        expect(cache.stats().ignored_files == 0U && cache.stats().disk_snapshots == 2U && cache.stats().disk_dropped == 0U,
               "pin restart: both chains kept");
        const auto h1 = cache.lookup(a, 1U, false, 1U);
        expect(h1.resume == 512U && h1.disk && h1.logits_fnv == 7U, "pin restart: the tile chain from disk");
        const auto s1 = cache.state(a, h1.resume, h1.key, 1U);
        expect(s1.prompt_route == 1U && s1.digest(true) == tile512.digest(true), "pin restart: tile state == direct");
        const auto h0 = cache.lookup(a);
        expect(h0.resume == 512U && h0.key == key0 && h0.logits_fnv == 8U, "pin restart: pin 0 keeps its historical key");
        cache.forget(a, 512U, 1U);
        cache.clear_ram();
        expect(cache.lookup(a, 1U, false, 1U).resume == 0U && cache.lookup(a).resume == 512U, "pin: forget drops only its pin's chain");
    }
    fs::remove_all(dir);
}

void test_d1_prefix() {
    std::mt19937 rng(44);
    const auto dir = fresh_dir("d1-prefix");
    const auto tokens = random_tokens(1100, rng);
    auto a = synthetic(tokens, 512U), b = synthetic(tokens, 768U), c = synthetic(tokens, 1024U);
    a.prompt_route = b.prompt_route = c.prompt_route = ds::kPrefixD1;
    a.next_token = ds::kPrefixUnknownNextToken;
    const auto layer = std::find_if(c.layers.begin(), c.layers.end(), [](const auto& l) { return l.owns_kv; });
    expect(layer != c.layers.end(), "D1 fixture owns compressed entries");
    if (layer == c.layers.end()) return;
    {
        auto opts = disk_options(dir);
        bool peer = true;
        opts.disk_admission = [&](bool local) { return peer && local; };
        ds::PrefixCache cache(opts);
        const auto first = cache.insert_tiers(a, 0U);
        expect(first.ram && first.disk, "D1 checkpoint stored in both tiers");
        expect(cache.lookup(tokens).resume == 0U && cache.lookup(tokens, 9U, false, 1U).resume == 0U,
               "neither native nor prompt-tile prefixes alias D1");
        const auto hit = cache.lookup(tokens, 9U, false, ds::kPrefixD1);
        expect(hit.route == ds::kPrefixD1 && hit.resume == 512U && !hit.disk, "D1 suffix finds an in-run checkpoint");
        expect(cache.lookup(a.tokens, 9U, false, ds::kPrefixD1).resume == 0U, "in-run checkpoint lacks a whole-hit token");
        expect(cache.state(tokens, hit.resume, hit.key, hit.route).digest(true) == a.digest(true), "D1 RAM state round trip");
        layer->kv[0] ^= 1U;
        expect(!cache.insert(c, 9U), "different compressed bytes cannot extend the same token prefix");
        layer->kv[0] ^= 1U;
        peer = false;
        expect(!cache.insert(b, 7U), "a peer declining shared blocks also vetoes local retention");
        peer = true;
        const auto extension = cache.insert_tiers(b, 7U);
        expect(extension.ram && extension.disk, "a nonzero root can extend an existing disk chain");
        expect(cache.lookup(b.tokens, 9U, false, ds::kPrefixD1).resume == 768U &&
               cache.lookup(b.tokens, 9U, true, ds::kPrefixD1).resume == 512U, "sampling still needs a nonempty suffix");
        cache.flush();
    }
    {
        ds::PrefixCache cache(disk_options(dir));
        const auto hit = cache.lookup(tokens, 9U, false, ds::kPrefixD1);
        expect(hit.resume == 768U && hit.disk && hit.logits_fnv == 7U && cache.stats().disk_dropped == 0U,
               "D1 chain survives restart");
        layer->idx_keys[0] ^= 1U;
        expect(!cache.insert(c, 9U), "disk-only overlap checks index bytes before RAM or disk acceptance");
        layer->idx_keys[0] ^= 1U;
        const auto restored = cache.load(tokens, hit.resume, hit.key, hit.route);
        expect(restored.prompt_route == ds::kPrefixD1 && restored.digest(true) == b.digest(true),
               "failed overlap leaves the entire previously cached state intact");
        expect(cache.insert(c, 9U), "consistent extension after disk-only restore");
        cache.flush();
    }
    fs::remove_all(dir);
}

// The namespace covers the bit-relevant configuration: overlay file content, CB4, trellis pack/sites, decode identity;
// a disk tier written under one namespace is not reused under another (nor by code without a namespace).
// DAYAUDIT 1 (P0): a stored state is only reusable when the continuation from it computes what a cold run computes.
// FAST attention bf16flash-v1 (only from position 0) and FAST dense (route by the rows of each piece) do not: both are
// declined (serve keeps its prefix and session caches off); f16wmma attention and relaxed MoE do not depend on P0 or cut.
void test_continuation_decline() {
    for (const char* v : {"STRIX_DS41_FAST_PREFILL", "STRIX_DS41_FAST_ATTN", "STRIX_DS41_FAST_MOE", "STRIX_DS41_FAST_DENSE",
                          "STRIX_DS41_FAST_DENSE_MIN_ROWS"})
        unsetenv(v);
    expect(ds::prefix_continuation_decline().empty(), "decline: the exact default resumes");
    setenv("STRIX_DS41_FAST_ATTN", "1", 1);
    expect(ds::prefix_continuation_decline().empty(), "decline: f16wmma attention resumes (no P0 rule)");
    setenv("STRIX_DS41_FAST_ATTN", "2", 1);
    expect(ds::prefix_continuation_decline().find("bf16flash") != std::string::npos, "decline: bf16flash runs only from P0 = 0");
    unsetenv("STRIX_DS41_FAST_ATTN");
    setenv("STRIX_DS41_FAST_MOE", "1", 1);
    expect(ds::prefix_continuation_decline().empty(), "decline: relaxed MoE is one identity whatever the cut");
    unsetenv("STRIX_DS41_FAST_MOE");
    setenv("STRIX_DS41_FAST_DENSE", "1", 1);
    setenv("STRIX_DS41_FAST_DENSE_MIN_ROWS", "64", 1);
    const auto dense = ds::prefix_continuation_decline();
    expect(dense.find("dense") != std::string::npos && dense.find("dense_min_rows=64") != std::string::npos, "decline: FAST dense routes by piece rows");
    unsetenv("STRIX_DS41_FAST_DENSE");
    unsetenv("STRIX_DS41_FAST_DENSE_MIN_ROWS");
    setenv("STRIX_DS41_FAST_PREFILL", "1", 1);  // the profile: flash + dense
    const auto profile = ds::prefix_continuation_decline();
    expect(profile.find("bf16flash") != std::string::npos && profile.find("FAST dense") != std::string::npos, "decline: profile names both");
    setenv("STRIX_DS41_FAST_ATTN", "1", 1);
    setenv("STRIX_DS41_FAST_DENSE", "0", 1);
    expect(ds::prefix_continuation_decline().empty(), "decline: profile with f16wmma and dense off resumes");
    for (const char* v : {"STRIX_DS41_FAST_PREFILL", "STRIX_DS41_FAST_ATTN", "STRIX_DS41_FAST_DENSE"}) unsetenv(v);
    // the explicit prompt tile resumes from the prefix tier (pinned by the whole prompt); session states hold decoded
    // rows the uncached whole prompt would run on the tile: only the session tiers decline it; =0 restores everything
    expect(ds::session_continuation_decline().empty(), "decline: the exact default resumes sessions");
    setenv("STRIX_DS41_PROMPT_Q8_F16", "1", 1);
    expect(ds::prefix_continuation_decline().empty(), "decline: the prompt tile resumes from the prefix tier");
    expect(ds::session_continuation_decline().find("q8-prompt-f16-v1") != std::string::npos, "decline: prompt tile sessions declined");
    setenv("STRIX_DS41_PROMPT_Q8_F16", "0", 1);
    expect(ds::prefix_continuation_decline().empty() && ds::session_continuation_decline().empty(), "decline: tile =0 restores");
    unsetenv("STRIX_DS41_PROMPT_Q8_F16");
}

// Same bytes through 16 MiB and the same length are insufficient for a disk hit.
// The interior change is also invisible to a two-edge overlay fingerprint.
void test_complete_asset_keys() {
    const auto dir = fresh_dir("complete-keys");
    fs::create_directories(dir);
    const auto model = dir / "model.gguf", copy = dir / "copy.gguf";
    constexpr std::streamoff middle = (std::streamoff{16} << 20) + 1;
    {
        std::ofstream out(model, std::ios::binary);
        out.seekp(2 * middle);
        out.put('x');
        expect(static_cast<bool>(out), "created same-edge asset fixture");
    }
    const auto base = ds::prefix_namespace_from_env(false);
    const auto old_id = ds::prefix_model_id(model, 40U, base);
    fs::copy_file(model, copy);
    expect(old_id == ds::prefix_model_id(copy, 40U, base), "unchanged model moved to another path");
    setenv("STRIX_DS41_OVERLAY", model.c_str(), 1);
    const auto old_overlay = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_OVERLAY", copy.c_str(), 1);
    expect(old_overlay.tag == ds::prefix_namespace_from_env(false).tag, "overlay identity follows content");
    {
        std::fstream out(copy, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(middle);
        out.put('y');
        expect(static_cast<bool>(out), "modified only the interior byte");
    }
    const auto changed = ds::prefix_model_id(copy, 40U, base);
    expect(changed != old_id, "a changed tensor beyond 16 MiB invalidates the persistent model key");
    expect(old_overlay.tag != ds::prefix_namespace_from_env(false).tag, "a changed overlay interior invalidates the namespace");
    unsetenv("STRIX_DS41_OVERLAY");
    expect(ds::prefix_namespace_from_env(true).text.find("prefill=ds41-expert-tp2-i1152-v1;") != std::string::npos,
           "the served namespace labels TP prefill with its actual layout");
    {  // the trellis routed-expert pack (STRIX_DS41_K2_EXPERTS) is part of the namespace, by content of its layer directories
        const auto k2 = dir / "k2pack";
        fs::create_directories(k2 / "L0");
        { std::ofstream(k2 / "L0" / "k21.L0.safetensors", std::ios::binary) << "ab"; }
        expect(base.text.find("k2=") == std::string::npos, "no K2 pack term while the lever is off");
        setenv("STRIX_DS41_K2_EXPERTS", "1", 1);
        setenv("STRIX_DS41_K2_PACK", k2.c_str(), 1);
        const auto with_k2 = ds::prefix_namespace_from_env(false);
        expect(with_k2.text.find("k2=files:") != std::string::npos && with_k2.tag != base.tag, "a K2 pack changes the namespace");
        { std::ofstream(k2 / "L0" / "k21.L0.safetensors", std::ios::binary) << "abc"; }
        expect(ds::prefix_namespace_from_env(false).tag != with_k2.tag, "another K2 pack layer file changes the namespace");
        unsetenv("STRIX_DS41_K2_EXPERTS");
        unsetenv("STRIX_DS41_K2_PACK");
        expect(ds::prefix_namespace_from_env(false).tag == base.tag, "lever off restores the namespace");
    }
    std::mt19937 rng(31);
    const auto tokens = random_tokens(600, rng);
    auto options = disk_options(dir / "tier");
    options.model_id = old_id;
    {
        ds::PrefixCache cache(options);
        expect(cache.insert(synthetic(tokens, 512U), 1U), "write the original prefix");
    }
    {
        ds::PrefixCache cache(options);
        expect(cache.lookup(tokens).resume == 512U, "unchanged restart reuses the parent");
    }
    options.model_id = changed;
    {
        ds::PrefixCache cache(options);
        expect(cache.lookup(tokens).resume == 0U, "changed same-length asset cannot load the prior prefix");
    }
    fs::remove_all(dir);
}

void test_namespace() {
    const auto dir = fresh_dir("namespace");
    fs::create_directories(dir);
    const auto model = dir / "model.gguf", overlay = dir / "overlay.gguf", overlay2 = dir / "overlay2.gguf";
    std::ofstream(model, std::ios::binary) << std::string(4096, 'm');
    std::ofstream(overlay, std::ios::binary) << std::string(4096, 'o');
    std::ofstream(overlay2, std::ios::binary) << std::string(4095, 'o') << 'p';  // same size, other content
    for (const char* v : {"STRIX_DS41_OVERLAY", "STRIX_DS41_CB4", "STRIX_DS41_TRELLIS", "STRIX_DS41_TRELLIS_SITES", "STRIX_DS41_TRELLIS_MIX",
                          "STRIX_DS41_SHEXP_TP", "STRIX_DS41_EP_MAP", "STRIX_DS41_PREFILL_BF16_ATTN", "STRIX_DS41_PREFILL_FP16_DENSE",
                          "STRIX_DS41_FP16_CACHE", "STRIX_DS41_FP16_CACHE_READONLY", "STRIX_DS41_FAST_ATTN", "STRIX_DS41_FAST_MOE", "STRIX_DS41_FAST_I4", "STRIX_DS41_FAST_I4_SCOPE"})
        unsetenv(v);
    const auto base = ds::prefix_namespace_from_env(false);
    const auto d1 = ds::prefix_namespace_from_env(false, true);
    auto arms = strix::ds41::fast_profile::draft_arms();
    const auto draft = arms.identity();
    arms.want_half_bf16 = !arms.want_half_bf16;
    expect(arms.identity() != draft && (arms.identity().find("+half_bf16") != std::string::npos) == arms.want_half_bf16,
           "BF16 peer half has a distinct D1 identity");
    const auto previous = arms.identity();
    arms.want_full_peer_lead = !arms.want_full_peer_lead;
    expect(arms.identity() != previous, "full peer lead has a distinct D1 identity");
    expect(base.text.find("arms=") == std::string::npos &&
           (draft.empty() ? d1.text.find("arms=") == std::string::npos : d1.text.find("arms=" + draft + ";") != std::string::npos),
           "draft arms belong only to their D1 namespace");
    const auto tp_prefill = ds::prefix_namespace_for_layout(false, true);
    const auto tp_d1 = ds::prefix_namespace_for_layout(false, true, true);
    expect(tp_prefill.tag != base.tag && tp_prefill.tag != d1.tag && tp_d1.tag != tp_prefill.tag && tp_d1.tag != d1.tag,
           "independent expert TP and D1 prefill have distinct cache identities");
    expect(d1.tag != base.tag && d1.text.find("ds41-d1-prefix-v1") != std::string::npos &&
           d1.tag == ds::prefix_namespace_from_env(false, true).tag, "D1 cache namespace is deterministic and versioned");
    expect(base.text == ds::prefix_namespace_from_env(false).text && base.tag.size() == 16U, "namespace: deterministic, 16-digit tag");
    setenv("STRIX_DS41_PREFILL_BF16_ATTN", "1", 1);
    const auto bf16 = ds::prefix_namespace_from_env(false);
    expect(bf16.tag != base.tag, "namespace: BF16 attention changes cache identity");
    unsetenv("STRIX_DS41_PREFILL_BF16_ATTN");
    // the FAST levers: each its own identity, distinct from the exact one and from each other
    setenv("STRIX_DS41_FAST_ATTN", "1", 1);
    const auto fast_attn = ds::prefix_namespace_from_env(false);
    unsetenv("STRIX_DS41_FAST_ATTN");
    setenv("STRIX_DS41_FAST_MOE", "1", 1);
    const auto fast_moe = ds::prefix_namespace_from_env(false);
    unsetenv("STRIX_DS41_FAST_MOE");
    // the bounded decoder replay: its own identity per bound; "0" is off (the exact namespace)
    setenv("STRIX_DS41_DECODER_REPLAY", "128", 1);
    const auto replay128 = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_DECODER_REPLAY", "256", 1);
    const auto replay256 = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_DECODER_REPLAY", "0", 1);
    const auto replay_off = ds::prefix_namespace_from_env(false);
    unsetenv("STRIX_DS41_DECODER_REPLAY");
    expect(replay128.tag != base.tag && replay256.tag != replay128.tag && replay_off.tag == base.tag,
           "namespace: the bounded decoder replay has its own identity per bound, off keeps the exact one");
    expect(fast_attn.tag != base.tag && fast_moe.tag != base.tag && fast_attn.tag != fast_moe.tag && fast_attn.tag != bf16.tag,
           "namespace: FAST attention / MoE levers change cache identity");
    expect(ds::prefix_namespace_from_env(false).tag == base.tag, "namespace: FAST levers unset = the exact identity");
    setenv("STRIX_DS41_FAST_I4", "1", 1);
    const auto i4 = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_FAST_I4_SCOPE", "gu", 1);
    const auto i4_gu = ds::prefix_namespace_from_env(false);
    expect(i4.tag != base.tag && i4.tag != fast_moe.tag && i4_gu.tag != i4.tag,
           "namespace: direct IU4 and its scope isolate numerical state");
    unsetenv("STRIX_DS41_FAST_I4");
    unsetenv("STRIX_DS41_FAST_I4_SCOPE");
    expect(ds::prefix_namespace_from_env(false).tag == base.tag, "namespace: IU4 OFF restores exact identity");
    setenv("STRIX_DS41_PREFILL_FP16_DENSE", "1", 1);
    bool rejected = false;
    try { (void)ds::prefix_namespace_from_env(false); } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "namespace: FP16 dense requires frozen picks");
    setenv("STRIX_DS41_FP16_CACHE", dir.string().c_str(), 1);
    setenv("STRIX_DS41_FP16_CACHE_READONLY", "1", 1);
    const auto fp16 = ds::prefix_namespace_from_env(false);
    expect(fp16.tag != base.tag && fp16.tag != bf16.tag, "namespace: FP16 dense changes cache identity independently");
    unsetenv("STRIX_DS41_PREFILL_FP16_DENSE");
    unsetenv("STRIX_DS41_FP16_CACHE");
    unsetenv("STRIX_DS41_FP16_CACHE_READONLY");
    const auto tp = ds::prefix_namespace_from_env(true);
    expect(tp.tag != base.tag, "namespace: the decode identity (expert TP) changes it");
    setenv("STRIX_DS41_OVERLAY", overlay.c_str(), 1);
    const auto ov = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_CB4", "1", 1);
    const auto ov_cb4 = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_OVERLAY", overlay2.c_str(), 1);
    const auto ov2 = ds::prefix_namespace_from_env(false);
    expect(ov.tag != base.tag && ov_cb4.tag != ov.tag && ov2.tag != ov_cb4.tag, "namespace: overlay, CB4 and the overlay's content change it");
    unsetenv("STRIX_DS41_OVERLAY");
    unsetenv("STRIX_DS41_CB4");
    std::ofstream(dir / "shard.safetensors", std::ios::binary) << "pack";
    setenv("STRIX_DS41_TRELLIS", dir.c_str(), 1);
    const auto pack_only = ds::prefix_namespace_from_env(false);
    expect(pack_only.tag == base.tag, "namespace: a trellis pack without sites selects nothing (same bits)");
    setenv("STRIX_DS41_TRELLIS_SITES", "head", 1);
    const auto head = ds::prefix_namespace_from_env(false);
    setenv("STRIX_DS41_TRELLIS_SITES", "shexp,head", 1);
    const auto shexp = ds::prefix_namespace_from_env(false);
    expect(head.tag != base.tag && shexp.tag != head.tag, "namespace: trellis sites change it");
    unsetenv("STRIX_DS41_TRELLIS");
    unsetenv("STRIX_DS41_TRELLIS_SITES");

    const auto pack = dir / "pack";
    fs::create_directories(pack / "nested");
    const auto member = pack / "nested" / ".shard.safetensors";
    std::ofstream(pack / "model.safetensors.index.json")
        << R"({"weight_map":{"head":"nested/.shard.safetensors"}})";
    const auto manifest = dir / "mix.txt";
    std::ofstream(member, std::ios::binary) << "aaa";
    std::ofstream(manifest) << "head=" << pack.string() << '\n';
    setenv("STRIX_DS41_TRELLIS_MIX", manifest.c_str(), 1);
    setenv("STRIX_DS41_TRELLIS_SITES", "head", 1);
    const auto mix = ds::prefix_namespace_from_env(false);
    std::ofstream(member, std::ios::binary) << "aba";
    expect(mix.tag != ds::prefix_namespace_from_env(false).tag, "changed referenced pack, unchanged mix manifest");
    unsetenv("STRIX_DS41_TRELLIS_MIX");
    unsetenv("STRIX_DS41_TRELLIS_SITES");
    const auto target = strix::sha256_file_content(model);
    const strix::session::CacheIdentity admitted{target, "draft=" + strix::session::cache_asset_digest(overlay)};
    const strix::session::CacheIdentity peer{target, "draft=" + strix::session::cache_asset_digest(overlay2)};
    expect(peer != admitted && peer.state_key("rank=0") != admitted.state_key("rank=0") &&
           admitted.state_key("rank=0") != admitted.state_key("rank=1"), "drafter content and logical ownership enter the key");
    bool missing = false;
    try { (void)strix::session::CacheIdentity::from_loaded(model, {}, [&] { return admitted.producer; }); }
    catch (const strix::ModelContentChanged&) { missing = true; }
    admitted.require_match(admitted);
    bool different = false;
    try { admitted.require_match(peer); } catch (const strix::ModelContentChanged&) { different = true; }
    expect(different, "an asymmetric producer replacement is refused before disk admission");
    expect(missing, "a missing loader snapshot cannot authorize disk reuse");
    const auto id_base = ds::prefix_model_id(model, 40U, base), id_tp = ds::prefix_model_id(model, 40U, tp);
    expect(id_base == ds::prefix_model_id(model, 40U, base) && id_base != id_tp && id_base != ds::prefix_model_id(model, 4U, base),
           "model id: namespace and layer count are part of it");
    std::mt19937 rng(5);
    const auto a = random_tokens(600, rng);
    auto o = disk_options(dir / "tier");
    o.model_id = id_base;
    {
        ds::PrefixCache x(o);
        expect(x.insert(synthetic(a, 512U), 1U), "namespace: insert");
    }
    {
        auto other = o;
        other.model_id = id_tp;
        ds::PrefixCache y(other);
        expect(y.lookup(a).resume == 0U && y.stats().ignored_files == 3U, "namespace: files of another namespace are not reused");
    }
    {
        ds::PrefixCache x(o);  // (y deleted them, as for another model)
        expect(x.lookup(a).resume == 0U, "namespace: nothing left after the other namespace's open");
        expect(x.insert(synthetic(a, 512U), 1U), "namespace: insert again");
    }
    ds::PrefixCache z(o);
    expect(z.lookup(a).resume == 512U, "namespace: the same namespace reuses its files");
    fs::remove_all(dir);
}

// ---- two ranks, one cache each: insert and lookup in lockstep (strix/deepseek41_prefix_lockstep.hpp) ----

// One word each way per round, as BatchForward::exchange_host gives the serving ranks. A rank that waits for a peer
// that never comes is a failure here (a timeout), not a hung test.
class PairLink {
public:
    std::uint64_t exchange(unsigned rank, std::uint64_t word) {
        using namespace std::chrono_literals;
        std::unique_lock lock(mutex_);
        const auto wait = [&](auto ready, const char* what) {
            if (!ready_.wait_for(lock, 30s, [&] { return poisoned_ || ready(); }) || poisoned_)
                throw std::runtime_error(std::string("pair link: ") + (poisoned_ ? "the peer failed" : what));
        };
        wait([&] { return !word_[rank].has_value(); }, "the peer never took the previous word (hang)");
        word_[rank] = word;
        ready_.notify_all();
        wait([&] { return word_[1U - rank].has_value(); }, "the peer never answered (hang)");
        const auto got = *word_[1U - rank];
        word_[1U - rank].reset();
        ++rounds_;
        ready_.notify_all();
        return got;
    }
    void poison() {
        const std::lock_guard lock(mutex_);
        poisoned_ = true;
        ready_.notify_all();
    }
    [[nodiscard]] std::uint64_t rounds() {
        const std::lock_guard lock(mutex_);
        return rounds_ / 2U;
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::optional<std::uint64_t> word_[2];
    std::uint64_t rounds_ = 0;
    bool poisoned_ = false;
};

struct RankOutcome {
    std::uint32_t resume = 0;        // where this rank's prefill resumed
    bool disk = false;               // the hit needed the disk tier
    ds::PrefixInsertResult stored;   // what both ranks keep of the prompt's snapshot
    std::string error;               // a throw on this rank (the defect: rank 1 threw, rank 0 waited)
    friend bool operator==(const RankOutcome&, const RankOutcome&) = default;
};

// One prefill of `prompt` on one rank, in the order the serving ranks run it: lookup, rank 0's announcement, the vote,
// the settled hit, then the prompt's snapshot at its last full block inserted in lockstep.
RankOutcome rank_prefill(unsigned rank, ds::PrefixCache& cache, PairLink& link, const std::vector<std::uint32_t>& prompt,
                         strix::serve::CacheWrites writes) {
    RankOutcome out;
    auto hit = cache.lookup(prompt);
    const std::uint64_t announced[3] = {link.exchange(rank, hit.resume), link.exchange(rank, hit.shared), link.exchange(rank, hit.key)};
    const bool same = rank == 0U || ds::prefix_lookup_same(hit, static_cast<std::uint32_t>(announced[0]), static_cast<std::uint32_t>(announced[1]), announced[2]);
    bool read_ok = true;
    if (same && hit.resume != 0U) {
        try {
            const auto state = cache.load(prompt, hit.resume, hit.key);
            if (state.digest(true) != synthetic(prompt, hit.resume).digest(true)) throw std::runtime_error("a hit restored another state");
        } catch (const ds::PrefixCacheReadError&) {
            read_ok = false;
        }
    }
    const auto mine = ds::prefix_lookup_vote(read_ok, same);
    const auto peer = static_cast<std::uint32_t>(link.exchange(rank, mine));
    hit = ds::settle_prefix_lookup(cache, prompt, 0U, hit, mine, peer);
    out.resume = hit.resume;
    out.disk = hit.disk;
    const auto end = static_cast<std::uint32_t>(prompt.size() / 256U * 256U);
    if (writes.capture(end > hit.resume).publish) {
        const auto state = synthetic(prompt, end);
        out.stored = ds::lockstep_insert(cache, state, cache.insert_tiers(state, 7U), [&](std::uint64_t word) { return link.exchange(rank, word); });
    }
    return out;
}

// Both ranks prefill `prompt`; a throw on either is captured (and frees the peer), never left to hang the pair.
std::array<RankOutcome, 2> pair_prefill(std::array<ds::PrefixCache*, 2> caches, const std::vector<std::uint32_t>& prompt,
                                        strix::serve::CacheRetention policy = strix::serve::CacheRetention::server_policy) {
    const auto mask = strix::serve::CacheWrites{policy}.bit(0U);
    PairLink link;
    std::array<RankOutcome, 2> out;
    std::array<std::thread, 2> ranks;
    for (unsigned r = 0; r < 2U; ++r)
        ranks[r] = std::thread([&, r] {
            try {
                out[r] = rank_prefill(r, *caches[r], link, prompt, strix::serve::CacheWrites::from_mask(mask, 0U));
            } catch (const std::exception& e) {
                out[r].error = e.what();
                link.poison();
            }
        });
    for (auto& t : ranks) t.join();
    return out;
}

// The RAM tier's owner with an allocator the test can make fail: a host allocation one rank does not get.
std::shared_ptr<strix::PrefixStateCache> faulty_owner(const std::atomic<bool>& fail) {
    strix::PrefixStateCachePolicy policy;
    policy.host_byte_budget = UINT64_MAX;
    policy.retention = strix::PrefixCacheRetention::lru;
    return std::make_shared<strix::PrefixStateCache>(policy, [&fail](std::uint64_t n) {
        if (fail.load()) return strix::PrefixCacheBuffer{};
        return strix::PrefixCacheBuffer{std::shared_ptr<std::byte>(new std::byte[static_cast<std::size_t>(n)], std::default_delete<std::byte[]>()), n};
    });
}

void test_two_rank_lockstep() {
    std::mt19937 rng(41);
    const auto in_step = [](const std::array<RankOutcome, 2>& o, const std::string& what) {
        expect(o[0].error.empty() && o[1].error.empty(), what + ": no rank throws (" + o[0].error + o[1].error + ")");
        expect(o[0] == o[1], what + ": both ranks took the same hit and kept the same insert");
    };
    const auto same_ram = [](ds::PrefixCache& a, ds::PrefixCache& b, const std::string& what) {
        const auto x = a.stats(), y = b.stats();
        expect(x.snapshots == y.snapshots && x.blocks == y.blocks && x.bytes == y.bytes, what + ": the RAM tiers hold the same entries");
    };
    {
        // The words: an insert word is tagged, and another frame in its place is an error, not an agreement.
        expect(ds::prefix_insert_result(ds::prefix_insert_word({true, false})) == ds::PrefixInsertResult{true, false} &&
               ds::prefix_insert_result(ds::prefix_insert_word({false, true})) == ds::PrefixInsertResult{false, true}, "insert word round trip");
        for (const std::uint64_t bad : {std::uint64_t{0}, std::uint64_t{1}, ds::kPrefixInsertTag | 4U, ~std::uint64_t{0}}) {
            bool threw = false;
            try { (void)ds::prefix_insert_result(bad); } catch (const std::runtime_error&) { threw = true; }
            expect(threw, "a word that is not an insert word is a protocol error");
        }
        expect(ds::prefix_insert_agreed({true, true}, {false, true}) == ds::PrefixInsertResult{false, true}, "a tier is kept only when both stored it");
        using V = ds::PrefixLookupVerdict;
        expect(ds::prefix_lookup_verdict(0U, 0U) == V::keep && ds::prefix_lookup_verdict(ds::kPrefixVoteReadFailed, 0U) == V::forget &&
               ds::prefix_lookup_verdict(0U, ds::kPrefixVoteReadFailed) == V::forget && ds::prefix_lookup_verdict(0U, ds::kPrefixVoteDiffers) == V::drop &&
               ds::prefix_lookup_verdict(ds::kPrefixVoteReadFailed, ds::kPrefixVoteDiffers) == V::drop, "lookup verdicts");
        expect(ds::prefix_lookup_vote(true, true) == 0U && ds::prefix_lookup_vote(false, true) == ds::kPrefixVoteReadFailed &&
               ds::prefix_lookup_vote(true, false) == ds::kPrefixVoteDiffers, "lookup votes");
    }
    {
        using strix::serve::CacheRetention;
        const auto d0 = fresh_dir("veto-0"), d1 = fresh_dir("veto-1");
        auto o0 = disk_options(d0), o1 = disk_options(d1);
        o0.promote = o1.promote = false;  // the server admits writes only in lockstep
        {
            ds::PrefixCache r0(o0), r1(o1);
            const std::array<ds::PrefixCache*, 2> pair{&r0, &r1};
            const auto prompt = random_tokens(1024, rng);
            const std::vector<std::uint32_t> parent(prompt.begin(), prompt.begin() + 512);
            auto first = pair_prefill(pair, prompt, CacheRetention::no_store);
            in_step(first, "no-store cold aligned prefill");
            for (auto* c : pair)
                expect(c->stats().inserts == 0U && c->lookup(prompt).resume == 0U, "no-store leaves both tiers empty");
            in_step(pair_prefill(pair, parent), "retaining job after a veto");
            for (auto* c : pair) { c->flush(); c->clear_ram(); }
            const auto warm = pair_prefill(pair, prompt, CacheRetention::no_store);
            in_step(warm, "no-store may read a partial disk parent");
            expect(warm[0].resume == 512U && warm[0].disk, "restored original disk snapshot");
            for (auto* c : pair) {
                c->flush();
                const auto hit = c->lookup(prompt);
                expect(hit.disk && hit.resume == 512U && hit.logits_fnv == 7U && c->stats().snapshots == 0U &&
                       c->stats().disk_snapshots == 1U, "no promotion, replacement or longer snapshot on either rank");
            }
            in_step(pair_prefill(pair, prompt, CacheRetention::retain), "new owner can publish again");
            for (auto* c : pair) expect(c->lookup(prompt).resume == 1024U, "new owner keeps its own permission");
        }
        fs::remove_all(d0);
        fs::remove_all(d1);
    }
    {
        // RAM tier. Rank 1's allocator fails on demand.
        std::atomic<bool> fail{false};
        ds::PrefixCache rank0(ram_options(0U)), rank1(ram_options(0U), faulty_owner(fail));
        const std::array<ds::PrefixCache*, 2> pair{&rank0, &rank1};
        const auto a = random_tokens(600, rng), b = random_tokens(700, rng);

        auto o = pair_prefill(pair, a);
        in_step(o, "first prompt");
        expect(o[0].resume == 0U && o[0].stored == ds::PrefixInsertResult{true, false}, "first prompt: a miss, stored on both ranks");
        o = pair_prefill(pair, a);
        in_step(o, "first prompt again");
        expect(o[0].resume == 512U, "first prompt again: both ranks resume from the snapshot");

        // M1: the insert fails on rank 1 only. Before the lockstep rank 0 kept the snapshot, and the next lookup of
        // this prompt made rank 1 throw while rank 0 waited. Now neither keeps it and the prompt is a miss for both.
        fail.store(true);
        o = pair_prefill(pair, b);
        in_step(o, "one-sided insert failure");
        expect(o[0].resume == 0U && o[0].stored == ds::PrefixInsertResult{}, "one-sided insert failure: neither rank keeps the snapshot");
        expect(rank0.lookup(b).resume == 0U && rank1.lookup(b).resume == 0U, "one-sided insert failure: rank 0 withdrew its copy");
        expect(rank1.stats().refused >= 1U, "one-sided insert failure: counted as a refusal on the rank that failed");
        same_ram(rank0, rank1, "one-sided insert failure");
        o = pair_prefill(pair, b);
        in_step(o, "the prompt after the failure");
        expect(o[0].resume == 0U && o[0].stored == ds::PrefixInsertResult{}, "the prompt after the failure: a synchronized miss, service continues");
        o = pair_prefill(pair, a);
        in_step(o, "an earlier prompt while rank 1 cannot allocate");
        expect(o[0].resume == 512U, "an earlier prompt while rank 1 cannot allocate: its hit is untouched");
        fail.store(false);
        o = pair_prefill(pair, b);
        in_step(o, "after the failure cleared");
        expect(o[0].resume == 0U && o[0].stored == ds::PrefixInsertResult{true, false}, "after the failure cleared: stored on both ranks");
        o = pair_prefill(pair, b);
        in_step(o, "after the failure cleared, again");
        expect(o[0].resume == 512U, "after the failure cleared, again: both ranks hit");
        same_ram(rank0, rank1, "after the failure cleared");

        // A longer prompt of the same conversation: the failure hits the deeper snapshot, the shallower one stays.
        auto longer = b;
        const auto more = random_tokens(700, rng);
        longer.insert(longer.end(), more.begin(), more.end());
        fail.store(true);
        o = pair_prefill(pair, longer);
        in_step(o, "deeper snapshot fails on rank 1");
        expect(o[0].resume == 512U && o[0].stored == ds::PrefixInsertResult{}, "deeper snapshot fails on rank 1: resumed at 512, 1280 kept by neither");
        expect(rank0.lookup(longer).resume == 512U && rank0.lookup(longer).shared == 512U, "deeper snapshot fails on rank 1: rank 0 pruned the blocks only it needed");
        same_ram(rank0, rank1, "deeper snapshot fails on rank 1");
        fail.store(false);

        // Entries that already differ (a cache from before the lockstep, or any cause not foreseen): rank 0 holds a
        // snapshot rank 1 lacks, then the reverse, then both hold one but rank 0 a deeper one. Never a throw: both drop
        // the prompt's snapshots, take the miss, and the prompt's own insert puts them back in step.
        const auto c = random_tokens(600, rng), d = random_tokens(600, rng), e = random_tokens(1300, rng);
        expect(rank0.insert(synthetic(c, 512U), 1U) && rank1.insert(synthetic(d, 512U), 1U), "unilateral inserts");
        expect(rank0.insert(synthetic(e, 512U), 1U) && rank1.insert(synthetic(e, 512U), 1U) && rank0.insert(synthetic(e, 1024U), 1U), "a deeper unilateral insert");
        for (const auto* prompt : {&c, &d, &e}) {
            o = pair_prefill(pair, *prompt);
            in_step(o, "entries differ");
            expect(o[0].resume == 0U && o[0].stored.ram, "entries differ: a miss for both, then stored on both");
            expect(rank0.lookup(*prompt).resume == rank1.lookup(*prompt).resume && rank0.lookup(*prompt).shared == rank1.lookup(*prompt).shared &&
                   rank0.lookup(*prompt).key == rank1.lookup(*prompt).key, "entries differ: the prompt's entries are the same again");
            o = pair_prefill(pair, *prompt);
            in_step(o, "entries differ, next request");
            expect(o[0].resume == prompt->size() / 256U * 256U, "entries differ, next request: both ranks hit");
        }
        same_ram(rank0, rank1, "entries differ, every prompt served once");  // nothing one-sided is left behind
    }
    {
        // Both tiers. Rank 1 cannot allocate: the snapshot stays on disk on both ranks and in RAM on neither, so both
        // answer the next lookup with the same disk hit (rank 0 answering from RAM while rank 1 read its files was the
        // other way the ranks left the protocol).
        const auto d0 = fresh_dir("lockstep0"), d1 = fresh_dir("lockstep1");
        std::atomic<bool> fail{true};
        {
            ds::PrefixCache rank0(disk_options(d0)), rank1(disk_options(d1), faulty_owner(fail));
            const std::array<ds::PrefixCache*, 2> pair{&rank0, &rank1};
            const auto a = random_tokens(600, rng);
            auto o = pair_prefill(pair, a);
            in_step(o, "disk + RAM failure");
            expect(o[0].stored == ds::PrefixInsertResult{false, true}, "disk + RAM failure: kept on disk by both, in RAM by neither");
            rank0.flush();
            rank1.flush();
            expect(rank0.lookup(a).disk && rank1.lookup(a).disk && rank0.stats().snapshots == 0U, "disk + RAM failure: rank 0 withdrew its RAM copy");
            o = pair_prefill(pair, a);
            in_step(o, "disk + RAM failure, next request");
            expect(o[0].resume == 512U && o[0].disk, "disk + RAM failure, next request: both ranks read the disk tier");
            // A file rank 1 cannot read: both forget the path and take the miss (the existing rule, through the same vote).
            fs::remove(d1 / file_name("s", ds::prefix_key(a, 256U, 2U), "snp"));
            fail.store(false);
            o = pair_prefill(pair, a);
            in_step(o, "unreadable file on rank 1");
            expect(o[0].resume == 0U && o[0].stored == ds::PrefixInsertResult{true, true}, "unreadable file on rank 1: a miss for both, stored again in both tiers");
            o = pair_prefill(pair, a);
            in_step(o, "after the unreadable file");
            expect(o[0].resume == 512U && !o[0].disk, "after the unreadable file: both ranks hit in RAM");
            // withdraw() leaves a tier that does not hold the snapshot alone, and takes only the named tier.
            const auto s = synthetic(a, 512U);
            rank0.withdraw(s, false, true);
            rank0.flush();
            expect(rank0.lookup(a).resume == 512U && !rank0.lookup(a).disk && rank0.stats().disk_snapshots == 0U, "withdraw: the disk tier only");
            rank0.withdraw(s, true, true);
            expect(rank0.lookup(a).resume == 0U && rank0.stats().snapshots == 0U && rank0.stats().blocks == 0U, "withdraw: the RAM tier, with its blocks");
            rank0.withdraw(s, true, true);  // nothing held: nothing to do
        }
        fs::remove_all(d0);
        fs::remove_all(d1);
    }
    {
        // A rank that does throw (a real fault inside its prefill) frees its peer at once instead of leaving it waiting.
        ds::PrefixCache rank0(ram_options(0U)), rank1(ram_options(0U));
        PairLink link;
        std::string error;
        std::thread waiting([&] {
            try { (void)link.exchange(0U, 1U); } catch (const std::exception& e) { error = e.what(); }
        });
        link.poison();
        waiting.join();
        expect(error.find("the peer failed") != std::string::npos, "a failed peer ends the exchange");
    }
}

int main() {
    test_roundtrip();
    test_budget();
    test_canonical_bytes();
    test_pieces();
    test_runs();
    test_disk();
    test_forget_both_tiers();
    test_route_pin();
    test_d1_prefix();
    test_continuation_decline();
    test_complete_asset_keys();
    test_namespace();
    test_two_rank_lockstep();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("deepseek41 prefix cache tests passed\n");
    return 0;
}
