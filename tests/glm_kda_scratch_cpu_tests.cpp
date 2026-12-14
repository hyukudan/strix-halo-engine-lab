// Host lifecycle tests of the KDA shared-prep scratch owner (exec::GraphScratch + kda_prep_floats). No device: the
// allocator is a recorder, and "graphs" are cached records of the scratch address they were recorded against. The
// invariant under test: a recorded address is never replayed after the buffer holding it has been freed, whatever the
// sequence of row counts (2 -> 8 -> 2, 4 -> 8 -> 4), growth after capture, or slot reuse.
#include "glm/attn/glm_kda_prep_scratch.hpp"
#include "strix/exec/graph_scratch.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using strix::exec::GraphScratch;
using strix::glm::fast::kda_prep_floats;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

struct Log {
    std::vector<std::string> events;  // "alloc", "invalidate", "free", "quiesce" in order
    std::set<void*> live;
    std::vector<std::vector<unsigned char>> blocks;
    unsigned allocs = 0, frees = 0;
    bool fail_alloc = false;
    bool double_free = false;
};

struct RecordingAllocator {
    Log* log = nullptr;
    void* allocate(std::size_t bytes) {
        if (log->fail_alloc) throw std::runtime_error("allocator failure");
        log->blocks.emplace_back(bytes);
        void* p = log->blocks.back().data();
        log->live.insert(p);
        ++log->allocs;
        log->events.push_back("alloc");
        return p;
    }
    void release(void* p) {
        if (log->live.erase(p) == 0U) log->double_free = true;
        ++log->frees;
        log->events.push_back("free");
    }
};

// A captured graph: the scratch address and the generation its key carries. Replay checks the address is live.
struct Graph {
    void* scratch;
};
struct Owner {
    Log log;
    GraphScratch<RecordingAllocator> scratch{RecordingAllocator{&log}};
    std::map<std::pair<unsigned, std::uint64_t>, Graph> cache;  // (rows, generation) -> graph, as KdaBinding / pair keys
    unsigned stale_replays = 0, replays = 0, captures = 0;
    unsigned heads = 32;

    // Mirrors FastAttn::kda_prep_work: size, grow if needed (drain, drop graphs, bump generation, then free).
    void* prep(unsigned rows, bool recording = false) {
        const std::size_t bytes = kda_prep_floats(heads, rows) * sizeof(float);
        if (bytes > scratch.capacity()) {
            scratch.recording(recording);
            scratch.reserve(
                bytes, [&] { log.events.push_back("quiesce"); },
                [&](std::uint64_t) {
                    log.events.push_back("invalidate");
                    cache.clear();
                });
        }
        return scratch.data();
    }
    // One decode step with `rows` rows: look up (or capture) the graph for (rows, generation) and replay it.
    void step(unsigned rows) {
        void* p = prep(rows);
        const auto key = std::make_pair(rows, scratch.generation());
        auto it = cache.find(key);
        if (it == cache.end()) {
            it = cache.emplace(key, Graph{p}).first;
            ++captures;
        }
        ++replays;
        if (log.live.count(it->second.scratch) == 0U) ++stale_replays;
    }
};

std::size_t index_of(const std::vector<std::string>& v, const std::string& s, std::size_t from = 0) {
    for (std::size_t i = from; i < v.size(); ++i)
        if (v[i] == s) return i;
    return v.size();
}

void sizing() {
    // 8 rows x 32 heads x (4 * 128 + 1) floats = 525,312 B = 0.501 MiB per rank.
    check(kda_prep_floats(32, 8) * sizeof(float) == 525312U, "kda_prep_floats(32 heads, 8 rows) = 525,312 B");
    check(kda_prep_floats(32, 1) * 8U == kda_prep_floats(32, 8), "scratch scales linearly in rows");
    check(kda_prep_floats(0, 8) == 0U && kda_prep_floats(32, 0) == 0U, "zero rows or heads need no scratch");
}

void grow_2_8_2() {
    Owner o;
    o.step(2);
    void* const first = o.scratch.data();
    const auto gen0 = o.scratch.generation();
    o.step(2);
    check(o.captures == 1U && o.replays == 2U, "2 rows: captured once, replayed from the cache");
    o.step(8);  // growth after capture
    check(o.scratch.generation() == gen0 + 1U && o.scratch.data() != first, "2 -> 8 rows: new buffer, generation bumped");
    const auto inv = index_of(o.log.events, "invalidate"), fr = index_of(o.log.events, "free"), q = index_of(o.log.events, "quiesce");
    check(q < inv && inv < fr, "stream drained, graphs invalidated, and only then the old buffer freed");
    check(o.log.live.count(first) == 0U && o.log.frees == 1U, "old buffer freed exactly once");
    o.step(2);  // back to 2 rows: must re-capture against the live buffer, never replay the old one
    o.step(2);
    check(o.stale_replays == 0U, "8 -> 2 rows: no replay of a graph that holds the freed address");
    check(o.scratch.capacity() == kda_prep_floats(o.heads, 8) * sizeof(float) && o.log.allocs == 2U,
          "capacity never shrinks (no realloc for the smaller batch)");
    check(!o.log.double_free, "no double free");
}

void grow_4_8_4() {
    Owner o;
    o.step(4);
    o.step(8);
    o.step(4);
    o.step(8);
    check(o.stale_replays == 0U, "4 -> 8 -> 4 -> 8 rows: no stale replay");
    check(o.log.allocs == 2U && o.log.frees == 1U && o.scratch.generation() == 2U, "first allocation plus one growth only");
    check(o.captures == 3U, "4 rows captured twice (before and after the growth), 8 rows once");
}

void without_invalidation_the_old_graph_is_stale() {
    // The pre-fix process-global behaviour: free the old buffer, keep the cache. Proves the test detects the defect.
    Owner o;
    o.step(2);
    Graph old = o.cache.begin()->second;
    o.scratch.reserve(kda_prep_floats(o.heads, 8) * sizeof(float));  // grow with no invalidate callback
    check(o.log.live.count(old.scratch) == 0U, "growth without invalidation leaves a cached graph on a freed address (the defect)");
}

void prealloc_max() {
    Owner o;
    o.scratch.reserve(kda_prep_floats(o.heads, 8) * sizeof(float));  // FastAttn constructor
    const auto gen = o.scratch.generation();
    for (unsigned r : {2U, 8U, 2U, 5U, 1U, 8U, 4U}) o.step(r);
    check(o.scratch.generation() == gen && o.log.allocs == 1U && o.log.frees == 0U,
          "pre-sized to the admitted maximum: no growth, no free, no generation change for any row count");
    check(o.stale_replays == 0U, "pre-sized: no stale replay");
}

void slot_reuse() {
    // Slot reuse: the same row count with different slots hits the same cached graph (same scratch address, same
    // generation); the scratch is per execution object, so another owner never shares or frees it.
    Owner a, b;
    a.scratch.reserve(kda_prep_floats(a.heads, 8) * sizeof(float));
    b.scratch.reserve(kda_prep_floats(b.heads, 8) * sizeof(float));
    check(a.scratch.data() != b.scratch.data(), "two execution owners hold distinct scratch (no process-global)");
    for (unsigned i = 0; i < 6; ++i) a.step(4);
    check(a.captures == 1U && a.replays == 6U && a.stale_replays == 0U, "repeated rows reuse one graph on one address");
    a.step(8);
    b.step(8);
    b.step(2);
    check(a.stale_replays == 0U && b.stale_replays == 0U && a.log.frees == 0U && b.log.frees == 0U,
          "owners are independent after pre-sizing");
}

void refused_and_failed_growth() {
    Owner o;
    o.step(2);
    void* const keep = o.scratch.data();
    const auto gen = o.scratch.generation();
    bool refused = false;
    try {
        o.prep(8, /*recording=*/true);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(refused && o.scratch.data() == keep && o.scratch.generation() == gen && o.log.frees == 0U && !o.cache.empty(),
          "growth while a graph records is refused and changes nothing");
    o.log.fail_alloc = true;
    bool failed = false;
    try {
        o.prep(8);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    o.log.fail_alloc = false;
    check(failed && o.scratch.data() == keep && o.scratch.generation() == gen && o.log.frees == 0U && !o.cache.empty(),
          "failed allocation keeps the old buffer, generation and graphs");
    o.step(2);
    check(o.stale_replays == 0U, "the retained graph still replays a live address");
    // A throwing invalidate rolls the generation back and releases the fresh buffer.
    bool threw = false;
    try {
        o.scratch.reserve(kda_prep_floats(o.heads, 8) * sizeof(float), [] {}, [](std::uint64_t) { throw std::runtime_error("x"); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw && o.scratch.data() == keep && o.scratch.generation() == gen && o.log.live.size() == 1U,
          "failed invalidation publishes nothing and frees the replacement");
    // A throwing quiesce (a failed drain) happens before the bump: the generation stays, it never moves backwards.
    bool drain_threw = false;
    try {
        o.scratch.reserve(kda_prep_floats(o.heads, 8) * sizeof(float), [] { throw std::runtime_error("drain"); }, [](std::uint64_t) {});
    } catch (const std::runtime_error&) {
        drain_threw = true;
    }
    check(drain_threw && o.scratch.data() == keep && o.scratch.generation() == gen && o.log.live.size() == 1U,
          "failed quiesce keeps the generation (no rollback below the current value) and frees the replacement");
    Owner fresh;  // a young scratch (generation 1): a throwing quiesce must not roll it back to 0
    fresh.scratch.reserve(64);
    const auto gen1 = fresh.scratch.generation();
    try {
        fresh.scratch.reserve(128, [] { throw std::runtime_error("drain"); }, [](std::uint64_t) {});
    } catch (const std::runtime_error&) {
    }
    check(fresh.scratch.generation() == gen1 && fresh.scratch.capacity() == 64U, "failed quiesce on a young scratch keeps its generation");
    o.prep(8);  // the eager retry after a refused capture grows normally
    check(o.scratch.generation() == gen + 1U && o.log.live.size() == 1U, "eager retry grows once the recording ended");
}

void enclosing_key() {
    // Enclosing layer / pair graphs are keyed by generation (not owned by the scratch owner): after growth a key
    // taken before it can never equal a key taken after, and generations never repeat.
    Owner o;
    o.scratch.reserve(kda_prep_floats(o.heads, 2) * sizeof(float));
    std::set<std::uint64_t> seen{o.scratch.generation()};
    std::map<std::uint64_t, int> enclosing;  // generation -> enclosing graph
    enclosing[o.scratch.generation()] = 1;
    for (unsigned r : {4U, 8U}) {
        o.prep(r);
        check(seen.insert(o.scratch.generation()).second, "generation is monotone and never reused");
        check(enclosing.count(o.scratch.generation()) == 0U, "enclosing graph recorded before growth is not found after it");
    }
}

void destructor() {
    Log log;
    {
        GraphScratch<RecordingAllocator> s{RecordingAllocator{&log}};
        s.reserve(64);
        s.reserve(128);
    }
    check(log.allocs == 2U && log.frees == 2U && log.live.empty() && !log.double_free, "destructor frees the current buffer once");
}

}  // namespace

int main() {
    sizing();
    grow_2_8_2();
    grow_4_8_4();
    without_invalidation_the_old_graph_is_stale();
    prealloc_max();
    slot_reuse();
    refused_and_failed_growth();
    enclosing_key();
    destructor();
    std::printf(g_fail == 0 ? "ALL PASS\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
