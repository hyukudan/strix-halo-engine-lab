#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::exec {

// All entries are bytes. Mapped pages belong to host only, including on UMA.
// Each phase starts at offset zero in the same address-stable scratch arena.
// Simultaneously live buffers must be summed within their phase.
struct SpanLedger {
    using Bytes = std::uint64_t;
    struct Cost {
        Bytes fixed = 0, per_row = 0;
    };
    Bytes budget = 0;
    Bytes weights = 0, drafter = 0, engram = 0, rings = 0, graph = 0, floor = 0;
    Cost kv{}, communication{}, hidden{};
    std::array<Cost, 4> scratch{}; // attention, router, gather, combine

    bool charge(unsigned rows, Bytes &left, const SpanLedger *shared = nullptr) const {
        auto take = [&](Cost c) {
            if (left < c.fixed || (rows && c.per_row > (left - c.fixed) / rows))
                return false;
            left -= c.fixed + c.per_row * rows;
            return true;
        };
        for (const auto *ledger : {this, shared}) {
            if (!ledger)
                continue;
            for (auto v :
                 {ledger->weights, ledger->drafter, ledger->engram, ledger->rings, ledger->graph, ledger->floor})
                if (!take({v, 0}))
                    return false;
            for (auto c : {ledger->kv, ledger->communication, ledger->hidden})
                if (!take(c))
                    return false;
        }
        const auto base = left;
        auto least = base;
        for (std::size_t phase = 0; phase < scratch.size(); ++phase) {
            left = base;
            if (!take(scratch[phase]) || (shared && !take(shared->scratch[phase])))
                return false;
            least = std::min(least, left);
        }
        left = least;
        return true;
    }
};

struct SpanPlanner {
    SpanLedger device{}, host{};
    bool unified = false; // device.budget is the physical ceiling
    unsigned tile = 4096;

    bool fits(unsigned rows) const {
        auto d = device.budget, h = host.budget;
        if (unified)
            return device.charge(rows, d, &host);
        return device.charge(rows, d) && host.charge(rows, h);
    }
    unsigned local(unsigned limit) const {
        if (!tile)
            throw std::invalid_argument("zero span tile");
        if (limit < tile)
            return fits(limit) ? limit : 0;
        unsigned lo = 0, hi = limit / tile;
        while (lo < hi) {
            const unsigned mid = hi - (hi - lo) / 2;
            if (fits(mid * tile))
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo * tile;
    }
    // Both ranks use the same tile and limit. Reserve into a temporary lease,
    // releasing even successful local reservations on a collective decline.
    template <class Minimum, class Reserve, class Release>
    unsigned admit(unsigned limit, Minimum minimum, Reserve reserve, Release release) const {
        const unsigned cap = local(limit);
        unsigned rows = minimum(cap);
        if (rows > cap || (rows && rows % tile && rows != limit))
            throw std::invalid_argument("invalid peer span");
        while (rows) {
            const bool ok = reserve(rows);
            if (minimum(ok ? rows : 0U) == rows && ok)
                return rows;
            if (ok)
                release();
            rows = rows / tile / 2 * tile;
        }
        return 0;
    }
};

// Explicit session policy. Zero coverage keeps the existing provider schedule.
// Caller accounts for pinned warm storage and both banks in the ring reserve.
struct SpanPolicy {
    SpanPlanner planner{};
    unsigned peer_rows = 0;
    double dense_coverage = 0;
    unsigned warm_per_layer = 0;
    unsigned bank_width = 32;
    unsigned device_warm_slots = 0;
    std::string warm_manifest{};
    std::uint64_t manifest_identity = 0; // supplied by the session's asset binding

    static SpanPolicy native_file() {
        SpanPolicy policy;
        policy.dense_coverage = 0.75;
        policy.warm_per_layer = 24;
        return policy;
    }

    // Before routes exist, use a full hold only for wide spans averaging
    // at least one bank of visits per expert. Keep manifest updates on
    // the measured-union path. A skewed span can only cause extra reads.
    bool stage_full_layer(unsigned rows, unsigned k, unsigned experts) const {
        return dense_coverage > 0 && warm_manifest.empty() && bank_width && experts &&
               std::uint64_t{rows} * k >= std::uint64_t{experts} * bank_width;
    }

    unsigned capacity(unsigned limit, unsigned world) const {
        if (!planner.device.budget)
            return limit;
        if (world == 1)
            return planner.local(limit);
        if (world != 2 || !peer_rows || !planner.tile || (peer_rows % planner.tile && peer_rows != limit))
            throw std::invalid_argument("missing or incompatible EP span");
        return std::min(peer_rows, planner.local(limit));
    }
};

struct LayerSpanPrefill {
    struct Visit {
        unsigned row, slot;
        float weight;
    };
    struct Location {
        unsigned volume = 0;
        std::uint64_t offset = 0;
        bool resident = false;
    };
    struct Plan {
        std::vector<std::size_t> offsets;
        std::vector<Visit> visits;
        std::vector<unsigned> reads;
        bool dense = false;
        std::span<const Visit> group(unsigned e) const {
            return std::span<const Visit>(visits).subspan(offsets.at(e), offsets.at(e + 1U) - offsets.at(e));
        }
    };
    // A sequential sweep must not evict the next layers to fill the
    // current one. Keep the resident prefix in round-robin layer order,
    // leaving room for two complete holds even if they have no hits.
    static constexpr std::size_t sweep_spare(std::size_t slots, unsigned experts) {
        return slots / 2 < experts ? 0 : slots - 2ULL * experts;
    }
    template <class Resident>
    static auto sweep_keeps(unsigned layers, unsigned experts, std::size_t slots, Resident resident) {
        std::vector<std::vector<std::int32_t>> keep(layers);
        slots = sweep_spare(slots, experts);
        if (!layers || !slots) return keep;
        for (unsigned e = 0; e < experts && slots; ++e)
            for (unsigned l = 0; l < layers && slots; ++l)
                if (resident(l, e)) {
                    keep[l].push_back(static_cast<std::int32_t>(e));
                    --slots;
                }
        return keep;
    }

    template <class Body> static void tiles(unsigned from, unsigned end, unsigned width, Body &&body) {
        if (!width)
            throw std::invalid_argument("zero tile");
        while (from < end) {
            const auto n = std::min(width, end - from);
            body(from, n);
            from += n;
        }
    }
    static std::vector<unsigned> counts(std::span<const unsigned> ids, unsigned experts) {
        std::vector<unsigned> hits(experts);
        for (auto id : ids)
            ++hits.at(id);
        return hits;
    }
    static std::vector<unsigned> predictions(std::span<const unsigned> sample, unsigned experts, unsigned width) {
        return top_predictions(counts(sample, experts), width);
    }
    static std::vector<unsigned> top_predictions(std::span<const unsigned> hits, unsigned width) {
        std::vector<unsigned> order;
        for (unsigned e = 0; e < hits.size(); ++e)
            if (hits[e] >= 3)
                order.push_back(e);
        std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return hits[a] > hits[b]; });
        order.resize(std::min<std::size_t>(order.size(), std::min(width, 48U)));
        std::sort(order.begin(), order.end());
        return order;
    }
    static std::vector<unsigned> requests(std::span<const unsigned> hits, double threshold, bool &dense,
                                          std::span<const Location> disk = {}) {
        if (!(threshold > 0 && threshold <= 1) || hits.empty() || (!disk.empty() && disk.size() != hits.size()))
            throw std::invalid_argument("invalid span coverage");
        const auto active = hits.size() - static_cast<std::size_t>(std::count(hits.begin(), hits.end(), 0U));
        dense = static_cast<double>(active) >= threshold * static_cast<double>(hits.size());
        std::vector<unsigned> ids;
        for (unsigned i = 0; i < hits.size(); ++i)
            if (hits[i] && (disk.empty() || !disk[i].resident))
                ids.push_back(i);
        if (!disk.empty())
            std::stable_sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
                return std::pair{disk[a].volume, disk[a].offset} < std::pair{disk[b].volume, disk[b].offset};
            });
        return ids;
    }
    static Plan build(std::span<const unsigned> ids, std::span<const float> weights, unsigned k, unsigned experts,
                      double threshold, std::span<const Location> disk = {}) {
        if (!k || ids.size() % k || ids.size() != weights.size() || ids.size() > std::numeric_limits<unsigned>::max())
            throw std::invalid_argument("invalid route matrix");
        auto hits = counts(ids, experts);
        Plan p;
        p.reads = requests(hits, threshold, p.dense, disk);
        p.offsets.push_back(0);
        for (auto n : hits)
            p.offsets.push_back(p.offsets.back() + n);
        auto cursor = p.offsets;
        p.visits.resize(ids.size());
        for (unsigned i = 0; i < ids.size(); ++i)
            p.visits[cursor[ids[i]]++] = {i / k, i % k, weights[i]};
        return p;
    }
};

// submit returns an asynchronous lease. join upgrades a matching lease to
// demand. cancel must retire any in-flight consumer before releasing a slot.
template <class Lease> class SpanBanks {
    struct Entry {
        unsigned layer, id;
        Lease lease;
    };
    std::array<std::vector<Entry>, 2> banks;

  public:
    template <class Router, class Submit>
    void probe(unsigned next, unsigned rows, std::span<const LayerSpanPrefill::Location> disk, unsigned capacity,
               Router router, Submit submit) {
        if (rows < 1024 || !capacity)
            return;
        std::vector<unsigned> hits(disk.size());
        for (unsigned i = 0; i < 512; ++i)
            for (auto id : router(static_cast<unsigned>(std::uint64_t{i} * rows / 512)))
                ++hits.at(id);
        stage(next, disk, capacity, std::move(hits), submit);
    }
    template <class Submit>
    void stage(unsigned next, std::span<const LayerSpanPrefill::Location> disk, unsigned capacity,
               std::vector<unsigned> hits, Submit submit) {
        if (hits.size() != disk.size())
            throw std::invalid_argument("invalid sampled counts");
        auto &bank = banks[next % 2];
        if (!bank.empty())
            throw std::logic_error("live span bank");
        for (unsigned e = 0; e < hits.size(); ++e)
            if (disk[e].resident)
                hits[e] = 0;
        const auto order = LayerSpanPrefill::top_predictions(hits, capacity);
        std::fill(hits.begin(), hits.end(), 0U);
        for (auto id : order)
            hits[id] = 1;
        bool dense = false;
        bank.reserve(order.size());
        for (auto id : LayerSpanPrefill::requests(hits, 1, dense, disk))
            bank.push_back({next, id, submit(next, id)});
    }
    template <class Join, class Demand, class Cancel>
    void reconcile(unsigned layer, const LayerSpanPrefill::Plan &plan, Join join, Demand demand, Cancel cancel) {
        auto &bank = banks[layer % 2];
        for (auto id : plan.reads) {
            auto it = std::find_if(bank.begin(), bank.end(), [&](auto &e) { return e.layer == layer && e.id == id; });
            if (it == bank.end())
                demand(layer, id);
            else {
                join(id, std::move(it->lease));
                bank.erase(it);
            }
        }
        for (auto &e : bank)
            cancel(std::move(e.lease));
        bank.clear();
    }
};

struct HotPromoter {
    struct Rank {
        unsigned layer, expert;
        double score;
    };
    static std::vector<Rank> rank(unsigned layer, std::span<const unsigned> ids, unsigned k, unsigned experts,
                                  std::span<const LayerSpanPrefill::Location> disk = {}, unsigned first = 0,
                                  unsigned count = 0, unsigned limit = 24) {
        if (first > experts || count > experts - first)
            throw std::invalid_argument("invalid expert partition");
        if (!count)
            count = experts - first;
        if (!k || ids.size() % k || (!disk.empty() && disk.size() != experts))
            throw std::invalid_argument("invalid promotion window");
        const auto rows = ids.size() / k;
        if (rows < 1024)
            return {};
        auto hits = LayerSpanPrefill::counts(ids, experts);
        std::vector<double> scores(experts);
        for (std::size_t i = 0; i < ids.size(); ++i)
            scores[ids[i]] += 1 + std::exp2(-static_cast<double>(rows - 1 - i / k) / 1024);
        std::vector<Rank> out;
        for (unsigned e = first; e < first + count; ++e)
            if (hits[e] >= std::max<std::size_t>(16, rows / 128) && (disk.empty() || !disk[e].resident))
                out.push_back({layer, e - first, scores[e]});
        std::stable_sort(out.begin(), out.end(), [](auto a, auto b) { return a.score > b.score; });
        if (out.size() > limit)
            out.resize(limit);
        return out;
    }
    static unsigned protected_floor(unsigned capacity) {
        return static_cast<unsigned>((std::uint64_t{capacity} * 15 + 99) / 100);
    }
    static void save(std::ostream &out, std::uint64_t identity, std::span<const Rank> ranks) {
        out << "span-v1 " << identity << ' ' << ranks.size() << '\n';
        const auto precision = out.precision(17);
        for (auto r : ranks)
            out << r.layer << ' ' << r.expert << ' ' << r.score << '\n';
        out.precision(precision);
        if (!out)
            throw std::runtime_error("warm rank write");
    }
    static std::vector<Rank> load(std::istream &in, std::uint64_t identity, unsigned layers, unsigned experts) {
        std::string version;
        std::uint64_t key;
        std::size_t n;
        if (!(in >> version >> key >> n) || version != "span-v1" || key != identity || n > std::uint64_t{layers} * 24)
            throw std::invalid_argument("warm rank identity");
        std::vector<Rank> ranks;
        for (std::size_t i = 0; i < n; ++i) {
            Rank r{};
            if (!(in >> r.layer >> r.expert >> r.score) || r.layer >= layers || r.expert >= experts ||
                !std::isfinite(r.score) || r.score <= 0)
                throw std::invalid_argument("invalid warm rank");
            ranks.push_back(r);
        }
        std::stable_sort(ranks.begin(), ranks.end(), [](auto a, auto b) { return a.score > b.score; });
        return ranks;
    }
    template <class Handle> struct Slot {
        Handle handle;
        Rank owner{};
        unsigned generation = 0, hits = 0;
        bool protected_anchor = false;
    };
    template <class Handle> static bool transfer(Rank candidate, Slot<Handle> &ring, Slot<Handle> &victim) {
        if (victim.protected_anchor || victim.owner.layer > candidate.layer || victim.owner.score >= candidate.score ||
            ring.owner.layer != candidate.layer || ring.owner.expert != candidate.expert)
            return false;
        std::swap(ring.handle, victim.handle);
        victim.owner = candidate;
        victim.hits = 2;
        ++victim.generation;
        ring.owner = {};
        ring.hits = 0;
        ++ring.generation;
        return true;
    }
};
// A session owns one private path per model and rank. The manifest contains
// only numeric keys, never pointers, offsets or weight bytes.
struct WarmManifest {
    std::string path;
    std::uint64_t identity = 0;
    std::vector<HotPromoter::Rank> open(const SpanPolicy& policy, unsigned layers, unsigned experts) {
        if (!policy.manifest_identity || !policy.warm_per_layer || policy.warm_manifest.empty())
            throw std::invalid_argument("warm manifest requires a path, identity and capacity");
        path = policy.warm_manifest;
        identity = policy.manifest_identity;
        if (!std::filesystem::exists(path)) return {};
        std::ifstream input(path);
        return HotPromoter::load(input,identity,layers,experts);
    }
    void commit(std::span<const HotPromoter::Rank> ranks) const {
        if (path.empty()) return;
        const auto temp = path + ".tmp";
        std::ofstream out(temp);
        HotPromoter::save(out,identity,ranks);
        out.close();
        if (!out) throw std::runtime_error("warm manifest close");
        std::filesystem::rename(temp,path);
    }
};

// One job per actual layer use, including repeated uses in bounded passes.
// The loader owns the two banks. A lease is an index into a backend-owned
// pinned/registered pool, never an expert payload. Recycle waits for DMA.
struct SpanJob {
    LayerSpanPrefill::Plan plan;
    std::vector<HotPromoter::Rank> hot;
    std::vector<unsigned> sample;
    // The device union includes hits. Only reads are ordered by file.
    std::vector<unsigned> active;

    // Reserve room only for ranked promotions. Preserve the MRU floor
    // and every decode expert that also participates in this prompt.
    std::vector<std::int32_t> keep(std::span<const std::int32_t> mru, unsigned extra) const {
        std::vector<std::int32_t> result(mru.begin(), mru.end());
        auto tail = static_cast<unsigned>(mru.size());
        const auto floor = HotPromoter::protected_floor(tail);
        for (const auto& rank : hot) {
            const auto id = static_cast<std::int32_t>(rank.expert);
            if (std::find(mru.begin(), mru.end(), id) != mru.end()) continue;
            if (extra) {
                result.push_back(id);
                --extra;
                continue;
            }
            while (tail > floor && std::binary_search(active.begin(), active.end(), unsigned(mru[tail - 1]))) --tail;
            if (tail == floor) break;
            result[--tail] = id;
        }
        return result;
    }

    // A dense prompt may touch every resident. Keep the MRU floor and
    // prefer frequent recent routes over cold tail entries after their last
    // use. Active victims remain held until completion, consuming at most
    // the supplied overlap budget while the layer is executing.
    std::vector<std::int32_t> keep_ranked(std::span<const std::int32_t> mru, unsigned overlap, unsigned extra = 0) const {
        if (hot.empty()) return {mru.begin(), mru.end()};
        const auto floor = HotPromoter::protected_floor(static_cast<unsigned>(mru.size()));
        std::vector<std::int32_t> result(mru.begin(), mru.begin() + floor);
        const auto capacity = mru.size() + extra;
        auto room = overlap;
        for (auto id : mru.subspan(floor))
            if (!std::binary_search(active.begin(), active.end(), unsigned(id))) ++room;
        for (const auto& rank : hot) {
            if (result.size() == capacity) break;
            const auto id = static_cast<std::int32_t>(rank.expert);
            if (std::find(result.begin(), result.end(), id) != result.end()) continue;
            if (std::find(mru.begin(), mru.end(), id) == mru.end()) {
                if (!room) continue;
                --room;
            }
            result.push_back(id);
        }
        // Fill from participating residents first so inactive tail entries
        // budgeted as free slots above actually become available.
        for (bool used : {true, false})
            for (auto id : mru.subspan(floor)) {
                if (result.size() == capacity) return result;
                if (std::binary_search(active.begin(), active.end(), unsigned(id)) == used &&
                    std::find(result.begin(), result.end(), id) == result.end()) result.push_back(id);
            }
        return result;
    }

    // Two widths serve uploads. With landings, the remaining two can
    // cover local overlap, or one shared promotion pool plus local overlap.
    template<class Feedback>
    std::vector<std::int32_t> prompt_keep(const Feedback& feedback, unsigned layer, unsigned layers,
                                          std::span<const std::int32_t> mru, unsigned width, bool landings) {
        feedback.rank(layer, hot);
        if (!feedback.balancing()) {
            if (landings) return keep_ranked(mru, 2U * width);
            return keep(mru, width / layers + unsigned(layer < width % layers));
        }
        const unsigned extra = feedback.allocation()[layer];
        return landings ? keep_ranked(mru, width + extra, extra) : keep(mru, extra);
    }

    static SpanJob make(const SpanPolicy &policy, unsigned layer, unsigned experts, unsigned top_k,
                        std::span<const unsigned> ids, bool final, std::vector<unsigned> probe = {},
                        std::span<const LayerSpanPrefill::Location> disk = {}) {
        if (!top_k || ids.size() % top_k || (!probe.empty() && probe.size() != 512ULL * top_k))
            throw std::invalid_argument("invalid span job");
        SpanJob job;
        job.sample = std::move(probe);
        auto hits = LayerSpanPrefill::counts(ids, experts);
        job.plan.reads = LayerSpanPrefill::requests(hits, policy.dense_coverage, job.plan.dense, disk);
        for (unsigned e = 0; e < experts; ++e)
            if (hits[e]) job.active.push_back(e);
        if (final && policy.warm_per_layer) {
            job.hot = HotPromoter::rank(layer, ids, top_k, experts);
            if (job.hot.size() > policy.warm_per_layer)
                job.hot.resize(policy.warm_per_layer);
        }
        return job;
    }
};

class SpanStream {
    using Slot = HotPromoter::Slot<unsigned>;
    unsigned experts_, width_;
    std::vector<Slot> pool_;
    std::vector<std::vector<Slot>> warm_;
    SpanBanks<unsigned> banks_;

  public:
    SpanStream(unsigned layers, unsigned experts, unsigned width, unsigned warm)
        : experts_(experts), width_(width), warm_(layers) {
        if (!layers || !width || width > 48 || warm > 24 || !experts)
            throw std::invalid_argument("invalid span pool");
        pool_.resize(2 * width);
        unsigned handle = 0;
        for (auto &s : pool_)
            s.handle = handle++;
        for (auto &row : warm_) {
            row.resize(warm);
            for (auto &s : row)
                s.handle = handle++;
        }
    }
    std::size_t slots() const { return pool_.size() + warm_.size() * warm_.front().size(); }
    const unsigned *lookup(unsigned layer, unsigned id) const {
        for (const auto &s : warm_.at(layer))
            if (s.hits && s.owner.expert == id)
                return &s.handle;
        return nullptr;
    }
    std::vector<HotPromoter::Rank> ranks() const {
        std::vector<HotPromoter::Rank> out;
        for (const auto &row : warm_)
            for (const auto &s : row)
                if (s.hits && s.owner.score > 0)
                    out.push_back(s.owner);
        return out;
    }
    // Restore only model-bound keys. Mark the highest scoring fraction as
    // anchors before sorting I/O by layer and expert within the file.
    template <class Eligible, class Read>
    void restore(std::span<const HotPromoter::Rank> sorted, Eligible eligible, Read read) {
        std::vector<Slot *> order;
        for (auto r : sorted) {
            if (!eligible(r.layer) || r.expert >= experts_ || lookup(r.layer, r.expert))
                continue;
            auto &row = warm_.at(r.layer);
            auto it = std::find_if(row.begin(), row.end(), [](auto &s) { return !s.hits; });
            if (it == row.end())
                continue;
            it->owner = r;
            it->hits = 2;
            order.push_back(&*it);
        }
        const auto floor = HotPromoter::protected_floor(static_cast<unsigned>(order.size()));
        for (unsigned i = 0; i < floor; ++i)
            order[i]->protected_anchor = true;
        std::sort(order.begin(), order.end(), [](auto a, auto b) {
            return std::pair{a->owner.layer, a->owner.expert} < std::pair{b->owner.layer, b->owner.expert};
        });
        for (auto s : order)
            read(s->owner.layer, s->owner.expert, s->handle);
    }
    template <class Read> void predict(unsigned layer, const SpanJob &job, Read read) {
        if (job.sample.empty())
            return;
        std::vector<LayerSpanPrefill::Location> disk(experts_);
        for (const auto &s : warm_.at(layer))
            if (s.hits)
                disk[s.owner.expert].resident = true;
        unsigned index = (layer % 2) * width_;
        banks_.stage(layer, disk, width_, LayerSpanPrefill::counts(job.sample, experts_), [&](unsigned l, unsigned e) {
            auto &slot = pool_.at(index);
            read(l, e, slot.handle);
            return index++;
        });
    }
    // read fills a single lease, upload consumes it. bulk sweeps consecutive
    // residual IDs, avoiding duplicate reads for predicted and retained hits.
    template <class Read, class Upload, class Bulk>
    void consume(unsigned layer, const SpanJob &job, Read read, Upload upload, Bulk bulk) {
        auto &row = warm_.at(layer);
        // Upload hits before a promotion can displace any of them.
        LayerSpanPrefill::Plan cold;
        for (auto &s : row) {
            s.owner.score *= 0.5;
            if (s.hits)
                for (auto rank : job.hot)
                    if (rank.expert == s.owner.expert)
                        s.owner.score += rank.score;
        }
        for (auto id : job.plan.reads) {
            if (const auto *handle = lookup(layer, id))
                upload(id, *handle);
            else
                cold.reads.push_back(id);
        }
        auto consume_one = [&](unsigned id, unsigned index) {
            auto &slot = pool_.at(index);
            upload(id, slot.handle);
            auto it = std::find_if(job.hot.begin(), job.hot.end(), [&](auto r) { return r.expert == id; });
            if (it == job.hot.end() || row.empty())
                return;
            auto victim = std::min_element(row.begin(), row.end(), [](auto &a, auto &b) {
                if (a.protected_anchor != b.protected_anchor)
                    return !a.protected_anchor;
                return a.owner.score < b.owner.score;
            });
            slot.owner = *it;
            HotPromoter::transfer(*it, slot, *victim);
        };
        std::vector<unsigned> missing;
        banks_.reconcile(
            layer, cold, consume_one, [&](unsigned, unsigned id) { missing.push_back(id); }, [](unsigned) {});
        // All speculative leases have now been joined or retired.
        unsigned index = 0;
        auto hot = [&](unsigned id) {
            return std::any_of(job.hot.begin(), job.hot.end(), [&](auto r) { return r.expert == id; });
        };
        for (std::size_t i = 0; i < missing.size();) {
            const unsigned id = missing[i++];
            if (hot(id)) {
                const auto at = (layer % 2) * width_ + index++ % width_;
                read(layer, id, pool_[at].handle);
                consume_one(id, at);
            } else {
                unsigned end = id + 1;
                while (i < missing.size() && missing[i] == end && !hot(end)) {
                    ++end;
                    ++i;
                }
                bulk(id, end);
            }
        }
    }
};
} // namespace strix::exec
