#include "strix/exec/prefill_lookahead_policy.hpp"
#include "strix/exec/layer_span_prefill.hpp"
#include <sstream>
#include <memory>
#include <set>

using namespace strix::exec;
namespace {
void check(bool value) {
    if (!value)
        throw std::runtime_error("span check failed");
}
template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("accepted invalid input");
}

void sizing() {
    constexpr std::uint64_t gib = 1ULL << 30;
    SpanPlanner p;
    auto &d = p.device;
    d.budget = 96 * gib;
    d.weights = 40 * gib;
    d.drafter = d.engram = d.graph = d.floor = 2 * gib;
    d.rings = 16 * gib;
    d.kv.per_row = d.communication.per_row = gib / 4096;
    d.scratch[0].per_row = d.scratch[2].per_row = gib / 2048;
    p.host.budget = 128 * gib;
    p.host.weights = 120 * gib;
    p.host.hidden.per_row = gib / 4096;
    check(p.local(65536) == 32768);
    --p.host.budget;
    check(p.local(65536) == 28672);
    ++p.host.budget;
    --d.budget;
    check(p.local(65536) == 28672);
    p.unified = true;
    d.budget = 128 * gib;
    p.host.weights = 24 * gib;
    p.host.budget = 0;
    check(p.local(65536) == 32768 && p.local(17) == 17);
    p.host.scratch[1].per_row = gib / 2048;
    check(p.local(65536) == 32768);
    p.host.scratch[0].per_row = gib / 2048;
    check(p.local(65536) == 20480);
    p.host.scratch = {};
    auto peer = p;
    peer.device.budget -= 20 * gib;
    SpanPolicy policy{p, peer.local(65536)};
    check(policy.capacity(65536, 2) == 16384);
    check(policy.capacity(65536, 1) == 32768);
    unsigned calls = 0, released = 0;
    auto minimum = [&](unsigned n) {
        ++calls;
        return calls == 2 ? 0U : std::min(n, policy.peer_rows);
    };
    check(p.admit(65536, minimum, [](unsigned) { return true; }, [&] { ++released; }) == 8192);
    check(released == 1);
    check(!p.admit(65536, [](unsigned n) { return n; }, [](unsigned) { return false; }, [] {}));
    d.hidden.per_row = UINT64_MAX;
    check(!p.local(65536));
    p.tile = 0;
    rejects([&] { (void)p.local(1); });
}

void routing() {
    const auto mapped = [](unsigned l, unsigned e) { return l != e; };
    static_assert(LayerSpanPrefill::sweep_spare(767, 384) == 0);
    static_assert(LayerSpanPrefill::sweep_spare(768, 384) == 0);
    static_assert(LayerSpanPrefill::sweep_spare(903, 384) == 135);
    const auto kept = LayerSpanPrefill::sweep_keeps(3, 3, 9, mapped);
    check(kept[0] == std::vector<std::int32_t>{1});
    check(kept[1] == std::vector<std::int32_t>{0});
    check(kept[2] == std::vector<std::int32_t>{0});
    check(LayerSpanPrefill::sweep_keeps(3, 3, 5, mapped)[1].empty());
    check(LayerSpanPrefill::sweep_keeps(3, 3, 6, mapped)[1].empty());
    auto wide = SpanPolicy::native_file();
    check(!wide.stage_full_layer(2047, 6, 384));
    check(wide.stage_full_layer(2048, 6, 384));
    check(wide.stage_full_layer(8192, 6, 384));
    check(!wide.stage_full_layer(8192, 6, 0));
    wide.warm_manifest = "ranked";
    check(!wide.stage_full_layer(8192, 6, 384));
    std::vector<unsigned> ids;
    std::vector<float> weights;
    unsigned pieces = 0;
    LayerSpanPrefill::tiles(0, 8195, 4096, [&](unsigned first, unsigned n) {
        ++pieces;
        for (auto r = first; r < first + n; ++r) {
            ids.insert(ids.end(), {3U, r % 2});
            weights.insert(weights.end(), {0.25F, 0.75F});
        }
    });
    check(pieces == 3);
    std::array<LayerSpanPrefill::Location, 5> disk{};
    disk[0].resident = true;
    disk[1].offset = 8;
    disk[3].offset = 2;
    disk[4].volume = 1;
    auto p = LayerSpanPrefill::build(ids, weights, 2, 5, 0.9, disk);
    check(!p.dense && p.reads == std::vector<unsigned>{3, 1});
    check(p.group(2).empty() && p.group(3).size() == 8195);
    for (unsigned e = 0; e < 5; ++e) {
        unsigned prior = 0;
        for (auto v : p.group(e)) {
            const auto index = v.row * 2 + v.slot;
            check(index >= prior && ids[index] == e && weights[index] == v.weight);
            prior = index + 1;
        }
    }
    auto dense = LayerSpanPrefill::build(ids, weights, 2, 5, 0.6, disk);
    check(dense.dense && dense.reads == std::vector<unsigned>{3, 1});
    rejects([&] { (void)LayerSpanPrefill::build(ids, weights, 0, 5, 0.9); });
    rejects([&] { (void)LayerSpanPrefill::build(ids, weights, 2, 3, 0.9); });

    SpanBanks<unsigned> banks;
    std::set<std::pair<unsigned, unsigned>> fetched;
    unsigned samples = 0, joined = 0, cancelled = 0;
    auto fetch = [&](unsigned layer, unsigned e) {
        check(fetched.emplace(layer, e).second);
        return e;
    };
    for (unsigned layer : {2U, 3U})
        banks.probe(
            layer, 2048, disk, 32,
            [&](unsigned r) {
                check(r % 4 == 0);
                ++samples;
                return std::array{0U, 3U, 4U, r == 0 ? 1U : 0U};
            },
            fetch);
    for (unsigned layer : {2U, 3U})
        banks.reconcile(
            layer, p,
            [&](unsigned id, unsigned lease) {
                check(id == 3 && id == lease);
                ++joined;
            },
            fetch,
            [&](unsigned id) {
                check(id == 4);
                ++cancelled;
            });
    check(samples == 1024 && joined == 2 && cancelled == 2 && fetched.size() == 6);
}

void streaming() {
    auto policy = SpanPolicy::native_file();
    check(policy.warm_per_layer == 24);
    const auto warm = SpanJob::make(policy, 1, 8, 1, std::vector<unsigned>(1024, 3), true);
    check(warm.plan.reads == std::vector<unsigned>{3} && warm.hot.size() == 1 && warm.hot[0].expert == 3);
    const std::array<std::int32_t, 3> mru{7, 2, 1};
    check(warm.keep(mru, 0) == std::vector<std::int32_t>{7, 2, 3});
    check(warm.keep(mru, 1) == std::vector<std::int32_t>{7, 2, 1, 3});
    check(warm.keep(std::array<std::int32_t, 1>{7}, 0) == std::vector<std::int32_t>{7});
    auto busy = warm;
    busy.active = {1, 2, 3, 4, 7};
    busy.hot = {{1, 3, 10}, {1, 4, 9}, {1, 1, 8}};
    check(busy.keep_ranked(mru, 1) == std::vector<std::int32_t>{7, 3, 1});
    check(busy.keep_ranked(mru, 2) == std::vector<std::int32_t>{7, 3, 4});
    const std::array<unsigned, 6> dense{0, 1, 2, 3, 4, 5};
    check(SpanJob::make(policy, 1, 8, 1, dense, false).plan.reads.size() == 6);
    std::array<LayerSpanPrefill::Location, 8> disk{};
    disk[2].resident = true;
    disk[0].volume = 1;
    disk[1].offset = 80;
    const auto filtered = SpanJob::make(policy, 1, 8, 1, dense, false, {}, disk);
    check(filtered.active == std::vector<unsigned>(dense.begin(), dense.end()));
    check(filtered.plan.dense && filtered.plan.reads == std::vector<unsigned>{3, 4, 5, 1, 0});
    policy.warm_per_layer = 2;
    SpanStream stream(3, 8, 2, 2);
    check(stream.slots() == 10);
    std::vector<unsigned> storage(stream.slots(), 99);
    std::set<unsigned> reads, uploads;
    auto read = [&](unsigned l, unsigned id, unsigned handle) {
        check(l == 1 && reads.insert(id).second);
        storage.at(handle) = id;
    };
    auto upload = [&](unsigned id, unsigned handle) { check(storage.at(handle) == id && uploads.insert(id).second); };
    auto bulk = [&](unsigned begin, unsigned end) {
        for (auto i = begin; i < end; ++i)
            check(reads.insert(i).second && uploads.insert(i).second);
    };
    std::vector<unsigned> ids(2048, 5);
    std::fill_n(ids.begin(), 768, 3U);
    ids[1] = 0;
    std::vector<unsigned> sample(512, 5);
    std::fill_n(sample.begin(), 128, 2U);
    auto first = SpanJob::make(policy, 0, 8, 1, ids, false, sample);
    check(first.hot.empty());
    stream.predict(1, first, read);
    check(reads == std::set<unsigned>{2, 5});
    auto last = SpanJob::make(policy, 1, 8, 1, ids, true);
    stream.consume(1, last, read, upload, bulk);
    check(uploads == std::set<unsigned>{0, 3, 5} && reads.size() == 4);
    check(stream.lookup(1, 5) && storage.at(*stream.lookup(1, 5)) == 5 && stream.lookup(1, 3));
    reads.clear();
    uploads.clear();
    stream.predict(1, first, read);
    stream.consume(1, last, read, upload, bulk);
    check(reads == std::set<unsigned>{0, 2} && uploads.size() == 3);
    reads.clear();
    uploads.clear();
    stream.consume(1, SpanJob::make(policy, 1, 8, 1, std::array{0U, 1U, 2U, 3U, 4U, 5U}, false), read, upload, bulk);
    check(reads.size() == 4 && uploads.size() == 6);
    SpanStream restored(3, 8, 2, 2);
    reads.clear();
    restored.restore(stream.ranks(), [](unsigned l) { return l == 1; }, read);
    check(reads == std::set<unsigned>{3, 5});
    rejects([&] { (void)SpanJob::make(policy, 0, 8, 1, ids, false, {1, 2}); });
    rejects([] { SpanStream invalid(2, 8, 49, 1); });
}

void promotion() {
    std::vector<unsigned> ids(2048, 1);
    std::fill_n(ids.begin(), 1024, 0U);
    ids[3] = 2;
    ids.back() = 3;
    auto ranks = HotPromoter::rank(5, ids, 1, 4);
    const auto ep = HotPromoter::rank(5, ids, 1, 4, {}, 1, 2);
    check(ep.size() == 1 && ep.front().expert == 0);
    check(ranks.size() == 2 && ranks.front().expert == 1 && ranks.back().expert == 0);
    check(HotPromoter::rank(5, std::span(ids).first(1023), 1, 4).empty());
    std::vector<unsigned> many(4096);
    for (unsigned i = 0; i < many.size(); ++i)
        many[i] = i % 32;
    check(HotPromoter::rank(0, many, 1, 32).size() == 24);
    std::stringstream manifest;
    HotPromoter::save(manifest, 42, ranks);
    auto loaded = HotPromoter::load(manifest, 42, 6, 4);
    check(loaded[0].score == ranks[0].score && loaded[0].expert == 1);
    manifest.seekg(0);
    rejects([&] { (void)HotPromoter::load(manifest, 41, 6, 4); });
    check(HotPromoter::protected_floor(1) == 1 && HotPromoter::protected_floor(100) == 15);
    using Slot = HotPromoter::Slot<std::unique_ptr<int>>;
    Slot ring{std::make_unique<int>(1), ranks[0]}, victim{std::make_unique<int>(2), {6, 1, 1}};
    const auto *original = ring.handle.get();
    check(!HotPromoter::transfer(ranks[0], ring, victim));
    victim.owner.layer = 2;
    victim.protected_anchor = true;
    check(!HotPromoter::transfer(ranks[0], ring, victim));
    victim.protected_anchor = false;
    victim.owner.score = ranks[0].score;
    check(!HotPromoter::transfer(ranks[0], ring, victim));
    victim.owner.score = 1;
    check(HotPromoter::transfer(ranks[0], ring, victim));
    check(victim.handle.get() == original && victim.hits == 2 && victim.generation == 1 && *ring.handle == 2);
}
} // namespace
int main() {
    constexpr int mixed[] = {0, 1, 2, 3, 4};
    static_assert(native_prompt_width(mixed, 1, [](int id) { return id % 2 == 0; }) == 3);
    static_assert(native_prompt_width(mixed, 0, [](int id) { return id < 2; }) == 2);
    static_assert(prompt_consumer_reserve(256) == 80);
    static_assert(PrefillLookahead{80, 12}.prefix(8192, true, 8192, prompt_consumer_reserve(80), 64) == 55);
    static_assert(PrefillLookahead{80, 38}.prefix(8192, true, 8192, prompt_consumer_reserve(80), 64) == 42);
    static_assert(PrefillLookahead{256, 12}.prefix(8192, true, 8192, 80, 64) == 176);
    static_assert(PrefillLookahead{256, 12}.prefix(2328, true, 8192, 80, 64) == 37);
    static_assert(PrefillLookahead{256, 120}.budget(256, 80) == 136);
    static_assert(PrefillLookahead{256, 257}.partition() == 0);
    static_assert(PrefillLookahead{256, 0}.retry(175) == 87);
    static_assert(available_prefetch(12, 4, 24) == 8);
    const unsigned ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<unsigned> attempts;
    const auto prefix = admit_prompt_prefix(ids, {8, 2}, 6, [](unsigned id) { return id == 1; },
        [&](unsigned n) { attempts.push_back(n); return n <= 4; });
    check(prefix == 4 && attempts == std::vector<unsigned>({7, 5, 4}));
    check(!admit_prompt_prefix(ids, {8, 8}, 0, [](unsigned) { return false; },
                               [](unsigned) -> bool { throw std::logic_error("empty acquisition"); }));
    sizing();
    routing();
    promotion();
    streaming();
}
