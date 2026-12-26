#include "strix/serve/kv_virtual_runtime.hpp"
#include "strix/attn/kv_resident_view.hpp"
#include "strix/tier/io_arbiter.hpp"

#include <random>

namespace strix::serve {
namespace {
using namespace session;
using namespace tier;
using Id = std::uint32_t;
using Size = std::uint64_t;
using Bytes = std::vector<std::byte>;
namespace fs = std::filesystem;

// Exclusive namespace, removed after the transport closes.
struct Scratch {
    fs::path dir;
    explicit Scratch(const fs::path& root) {
        if (root.empty()) throw std::invalid_argument("KV overflow requires --kv-disk-dir");
        auto candidate = root / ("kv-" + std::to_string(std::random_device{}()));
        if (!fs::create_directory(candidate)) throw std::runtime_error("KV scratch collision");
        dir.swap(candidate);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove(dir / "pool.bin", ec);
        fs::remove(dir, ec);
    }
};

// The directory archives in increasing ID order. Keep the final partial
// extent for subsequent appends and zero-pad only its unwritten suffix.
class Archive final : public KvBackingFile {
    Scratch scratch;
    ExtentIo io;
    IoArbiter arbiter;
    Bytes tail, page, cache;
    Size next = extent_page, base = extent_page, cached = 0;
    bool dirty = false;

    void transfer(Size offset, std::span<std::byte> data, bool writing) {
        arbiter.enqueue({1, IoStream::KV, writing ? IoPriority::P3 : IoPriority::P0, data.size()});
        if (!arbiter.dispatch()) throw std::logic_error("KV dispatch failed");
        try {
            auto ticket = writing ? io.write(offset, data, 1) : io.read({offset, data.size()}, 1);
            if (!io.wait(ticket)) throw std::runtime_error("KV transfer cancelled");
            if (!writing) {
                std::ranges::copy(io.begin_copy(ticket), data.begin());
                io.finish_copy(ticket);
            }
        } catch (...) {
            arbiter.complete(1);
            throw;
        }
        arbiter.complete(1);
    }
public:
    Archive(const fs::path& root, Id width)
        : scratch(root), io(scratch.dir / "pool.bin", width), arbiter(1, width),
          tail(width), page(extent_page), cache(width) {}
    ExtentStats stats() const { return io.stats(); }
    void reserve(Size bytes) override {
        const Size count = 1 + (bytes - extent_page - 1) / tail.size();
        if (count > (INT64_MAX - extent_page) / tail.size())
            throw std::overflow_error("KV archive too large");
        // Extend through the same direct handle.
        transfer(count * tail.size(), page, true);
    }
    void flush() {
        if (dirty) transfer(base, tail, true);
        dirty = false;
        cached = 0;
    }
    void write(Size pos, std::span<const std::byte> src) override {
        if (!pos) {
            std::ranges::copy(src, page.begin());
            transfer(0, page, true);
            return;
        }
        if (pos != next || src.size() > tail.size() - (next - base))
            throw std::logic_error("non-sequential KV archive");
        std::ranges::copy(src, tail.data() + (next - base));
        dirty = true;
        next += src.size();
        if (next - base == tail.size()) {
            flush();
            base = next;
            std::ranges::fill(tail, std::byte{});
        }
    }
    void read(Size pos, std::span<std::byte> dst) override {
        if (!pos) {
            if (!cached) transfer(0, page, false);
            std::ranges::copy(std::span(page).first(dst.size()), dst.begin());
            return;
        }
        const Size within = (pos - extent_page) % cache.size();
        if (cached != pos - within) {
            cached = 0;
            transfer(pos - within, cache, false);
            cached = pos - within;
        }
        std::ranges::copy(std::span(cache).subspan(within, dst.size()), dst.begin());
    }
};
} // namespace

struct KvVirtualRuntime::Impl {
    KvVirtualConfig c;
    Publish publish;
    Bytes ring, hot, dma, host;
    std::vector<KvDirEntry> entries;
    std::vector<Id> owners, misses, slots;
    std::vector<bool> keep;
    BailoutMailbox mailbox{};
    std::unique_ptr<Archive> file;
    KvBlockDirectory pool;
    Stats counters{};
    Size committed = 0, end = 0;
    Id cursor = 0;
    bool failed = false;

    Impl(const KvVirtualPlan& plan, Id width, Publish fn)
        : c(plan.pool), publish(std::move(fn)), ring(plan.accounting.ring_bytes),
          hot(plan.accounting.hot_bytes), dma(plan.accounting.dma_bytes),
          host(plan.accounting.host_l2_bytes), entries(c.blocks), owners(c.hot_slots),
          misses(c.max_selected), slots(c.max_selected), keep(c.hot_slots),
          file(plan.accounting.disk_bytes ? std::make_unique<Archive>(plan.disk_dir, width) : nullptr),
          pool(c, {ring, hot, entries, owners, mailbox, misses, slots, dma, host}, file.get()) {}

    void check() const {
        if (failed) throw std::runtime_error("failed KV session");
    }
    Id reclaim() {
        while (keep[cursor]) cursor = (cursor + 1) % c.hot_slots;
        const Id slot = cursor;
        cursor = (cursor + 1) % c.hot_slots;
        if (owners[slot] != kv_no_slot) pool.evict(owners[slot]);
        return slot;
    }
    void mirror(Id slot) {
        if (publish) {
            publish(slot, pool.resident(slot));
            counters.published_bytes += c.block_bytes;
        }
    }
};

KvVirtualRuntime::KvVirtualRuntime(std::unique_ptr<Impl> p) : p_(std::move(p)) {}
KvVirtualRuntime::~KvVirtualRuntime() = default;

std::unique_ptr<KvVirtualRuntime> KvVirtualRuntime::bind(KvVirtualOptions opts, KvVirtualConfig c, Publish fn) {
    if (opts.kv_ram_gib || !opts.kv_disk_dir.empty()) opts.enabled = true;
    auto plan = resolve_virtual_kv(opts, c);
    if (!plan) return {};
    if (c.host_slots && c.host_slots < plan->pool.host_slots) {
        plan->pool.host_slots = c.host_slots;
        plan->accounting = plan_virtual_kv(plan->pool);
    }
    return std::unique_ptr<KvVirtualRuntime>(new KvVirtualRuntime(
        std::make_unique<Impl>(*plan, opts.super_extent_bytes, std::move(fn))));
}

void KvVirtualRuntime::append_provisional(std::span<const std::byte> row) {
    p_->check();
    p_->pool.append_provisional(row);
    ++p_->end;
}
void KvVirtualRuntime::truncate(Size end) {
    p_->check();
    p_->pool.truncate(end);
    p_->end = end;
}
void KvVirtualRuntime::commit(Size end) {
    auto& p = *p_;
    p.check();
    if (end < p.committed || end > p.end) throw std::invalid_argument("invalid KV commit");
    p.failed = true;
    std::fill(p.keep.begin(), p.keep.end(), false);
    for (Id id = static_cast<Id>(p.committed / 4); id < end / 4; ++id) {
        p.reclaim();
        p.pool.commit((Size(id) + 1) * 4);
        p.pool.archive(id);
        p.mirror(p.entries[id].slot);
    }
    p.pool.commit(end);
    p.committed = end;
    p.failed = false;
}
void KvVirtualRuntime::evict_all() {
    flush();
    for (Id id : p_->owners)
        if (id != kv_no_slot) p_->pool.evict(id);
}
void KvVirtualRuntime::flush() {
    p_->check();
    if (p_->file) p_->file->flush();
}
std::span<const Id> KvVirtualRuntime::gather(std::span<const Id> ids) {
    auto& p = *p_;
    p.check();
    auto view = [&] { return attn::KvResidentView::gather(ids, p.entries, p.misses, p.slots, p.mailbox, 0); };
    auto initial = view();
    std::fill(p.keep.begin(), p.keep.end(), false);
    auto needed = initial.misses.size();
    for (Id slot : initial.slots) {
        if (slot != kv_no_slot && !p.keep[slot]) {
            p.keep[slot] = true;
            ++needed;
        }
    }
    if (needed > p.c.hot_slots) throw std::length_error("KV union exceeds hot capacity");
    flush();
    p.failed = true;
    p.counters.l1 += needed - initial.misses.size();
    for (Id id : initial.misses) {
        Id slot = p.reclaim();
        p.pool.demand_fetch(id, slot);
        p.mirror(slot);
        p.keep[slot] = true;
        ++(id < p.c.host_slots ? p.counters.l2 : p.counters.l3);
    }
    p.failed = false;
    return view().slots;
}
std::span<const std::byte> KvVirtualRuntime::resident(Id slot) const {
    p_->check();
    return p_->pool.resident(slot);
}
KvVirtualRuntime::Stats KvVirtualRuntime::stats() const {
    auto result = p_->counters;
    if (p_->file) result.disk = p_->file->stats();
    return result;
}
} // namespace strix::serve
