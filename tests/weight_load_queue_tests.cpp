#include "core/weight_load_queue.hpp"
#include "core/weight_upload_batch.hpp"
#include "core/weight_slice_loader.hpp"
#include "strix/cuda/core/l2_policy.hpp"
#include "strix/cuda/core/staged_upload.hpp"

#include <array>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif
#ifdef _MSC_VER
#include <crtdbg.h>
#include <malloc.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
// The replaced operator new / delete below are a malloc / free pair; GCC reports the inlined pair as mismatched.
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
// Fault injection: while armed, allocation number `at` (and, sticky, every later one) fails, on any thread.
static std::atomic<long long> g_alloc_at{-1}, g_alloc_seen{0};
static std::atomic<bool> g_alloc_sticky{false}, g_alloc_hit{false};
void* operator new(std::size_t bytes) {
    const long long at = g_alloc_at.load();
    if (at >= 0) {
        const long long i = g_alloc_seen.fetch_add(1);
        if (i == at || (i > at && g_alloc_sticky.load())) {
            g_alloc_hit = true;
            throw std::bad_alloc();
        }
    }
    if (void* p = std::malloc(bytes != 0 ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace strix::core;

struct FailAllocation {
    FailAllocation(long long at, bool sticky) {
        g_alloc_seen = 0;
        g_alloc_hit = false;
        g_alloc_sticky = sticky;
        g_alloc_at = at;
    }
    ~FailAllocation() { g_alloc_at = -1; }
    [[nodiscard]] bool hit() const { return g_alloc_hit.load(); }
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> bool throws(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// A file in memory; `align` > 1 rejects what an unbuffered descriptor would reject.
class MemorySource final : public WeightSource {
public:
    MemorySource(std::size_t bytes, std::uint64_t align, unsigned seed) : data_(bytes), align_(align) {
        std::mt19937_64 rng(seed);
        for (auto& b : data_) b = static_cast<std::uint8_t>(rng());
    }
    std::uint64_t alignment() const override { return align_; }
    std::uint64_t read(std::uint64_t offset, std::uint64_t bytes, std::uint8_t* dst) const override {
        if (fail_at != 0 && offset >= fail_at) throw std::runtime_error("injected read failure");
        if (align_ > 1 && ((offset | bytes | reinterpret_cast<std::uintptr_t>(dst)) & (align_ - 1)) != 0)
            throw std::runtime_error("unaligned unbuffered read");
        if (offset >= data_.size()) return 0;
        const std::uint64_t n = std::min<std::uint64_t>(bytes, data_.size() - offset);
        const std::uint64_t part = short_reads && n > 8192 ? (n / 2) & ~std::uint64_t{4095} : n;  // short, still aligned
        std::memcpy(dst, data_.data() + offset, static_cast<std::size_t>(part));
        return part;
    }
    const std::uint8_t* bytes() const { return data_.data(); }
    std::size_t size() const { return data_.size(); }
    std::uint64_t fail_at = 0;
    bool short_reads = false;

private:
    std::vector<std::uint8_t> data_;
    std::uint64_t align_;
};

// "Device" memory is host memory. A copy reads its staging only when it completes (`delay` after the submit), so a
// staging buffer recycled before its event corrupts the result.
class HostUploader final : public WeightUploader {
public:
    explicit HostUploader(std::chrono::milliseconds delay = {}) : delay_(delay) {}
    std::uint8_t* allocate(std::uint64_t bytes) override {
        void* p = nullptr;
#ifdef _MSC_VER
        p = _aligned_malloc(static_cast<std::size_t>(bytes), 4096);
#else
        if (posix_memalign(&p, 4096, static_cast<std::size_t>(bytes)) != 0) p = nullptr;
#endif
        if (p == nullptr) throw std::bad_alloc();
        const std::uint64_t now = live_bytes += bytes;
        std::uint64_t peak = peak_bytes.load();
        while (now > peak && !peak_bytes.compare_exchange_weak(peak, now)) {
        }
        return static_cast<std::uint8_t*>(p);
    }
    void release(std::uint8_t* staging, std::uint64_t bytes) noexcept override {
        live_bytes -= bytes;
        {
            std::lock_guard<std::mutex> lock(m_);
            for (const auto& [token, other] : pending_)
                if (other.staging == staging) recycled = true;  // freed while a copy still reads it
        }
#ifdef _MSC_VER
        _aligned_free(staging);
#else
        std::free(staging);
#endif
    }
    Token submit(const std::uint8_t* staging, const Copy* copies, std::size_t count) override {
        std::lock_guard<std::mutex> lock(m_);
        for (const auto& [token, other] : pending_)
            if (other.staging == staging) recycled = true;  // staging reused while a copy still reads it
        Pending p;
        p.staging = staging;
        p.copies.assign(copies, copies + count);
        p.due = std::chrono::steady_clock::now() + delay_;
        pending_.emplace(next_, std::move(p));
        ++open;
        return next_++;
    }
    bool done(Token token) override {
        std::lock_guard<std::mutex> lock(m_);
        if (fail_wait && pending_.count(token) != 0) return false;
        return finish(token, false);
    }
    void wait(Token token) override {
        std::lock_guard<std::mutex> lock(m_);
        if (fail_wait && pending_.count(token) != 0) throw std::runtime_error("injected upload wait failure");
        (void)finish(token, true);
    }
    void retire(Token token) noexcept override {
        std::lock_guard<std::mutex> lock(m_);
        if (pending_.count(token) != 0) late_retire = true;  // retired before its copy completed: a queue bug
        --open;
    }
    void drain() override {
        std::lock_guard<std::mutex> lock(m_);
        ++drains;
        while (!pending_.empty()) (void)finish(pending_.begin()->first, true);
    }
    std::atomic<std::uint64_t> live_bytes{0}, peak_bytes{0};
    std::uint64_t drains = 0;
    long long open = 0;  // tokens submitted and not retired: 0 once the queue is gone
    bool late_retire = false, recycled = false;
    std::atomic<bool> fail_wait{false};  // a copy never reports done and its wait throws (drain still completes it)
    [[nodiscard]] bool clean() const { return open == 0 && !late_retire && !recycled && live_bytes == 0; }

private:
    struct Pending {
        const std::uint8_t* staging = nullptr;
        std::vector<Copy> copies;
        std::chrono::steady_clock::time_point due;
    };
    bool finish(Token token, bool block) {
        const auto it = pending_.find(token);
        if (it == pending_.end()) return true;
        if (std::chrono::steady_clock::now() < it->second.due) {
            if (!block) return false;
            std::this_thread::sleep_until(it->second.due);
        }
        for (const auto& c : it->second.copies)
            std::memcpy(c.device, it->second.staging + c.staging_offset, static_cast<std::size_t>(c.bytes));
        pending_.erase(it);
        return true;
    }
    std::mutex m_;
    std::map<Token, Pending> pending_;
    Token next_ = 1;
    std::chrono::milliseconds delay_;
};

void batch_upload() {
    HostUploader up(std::chrono::milliseconds(2));
    std::array<std::array<std::uint32_t, 4>, 12> slabs{};
    {
        WeightLoadQueue queue(up, WeightLoadOptions{2, std::uint64_t{2} << 20});
        for (unsigned i = 0; i < slabs.size(); ++i) {
            std::uint32_t* first = nullptr;
            std::uint32_t* second = nullptr;
            WeightUploadBatch batch;
            batch.append(first, 1, [i](std::uint8_t* p) { std::memcpy(p, &i, sizeof(i)); });
            batch.append(second, 3, [i](std::uint8_t* p) { std::memset(p, static_cast<int>(i + 1), 12); });
            require(batch.bytes() == 16, "batch footprint");
            auto ticket = std::move(batch).bind(slabs[i].data());
            require(first == slabs[i].data() && second == first + 1, "batch views set before submission");
            queue.submit(std::move(ticket));
        }
        queue.publish();
        require(queue.stats().upload_events == slabs.size(), "one event per batch");
    }
    for (unsigned i = 0; i < slabs.size(); ++i) {
        require(slabs[i][0] == i, "batch first value");
        for (unsigned j = 1; j < 4; ++j)
            require(slabs[i][j] == (i + 1) * 0x01010101U, "batch captured values");
    }
    require(up.clean(), "batch released all staging");
    WeightUploadBatch bad;
    std::uint8_t* bytes = nullptr;
    float* f = nullptr;
    bad.append(bytes, 1, [](std::uint8_t*) {});
    require(throws([&] { bad.append(f, 1, [](std::uint8_t*) {}); }), "batch misalignment");
    require(throws([&] { bad.append(bytes, std::size_t(-1), [](std::uint8_t*) {}); }), "batch overflow");
}

void identical_bytes(std::uint64_t align, bool short_reads, unsigned workers, std::uint64_t budget) {
    MemorySource a(std::size_t{3} << 20, align, 1), b((std::size_t{2} << 20) + 777, align, 2);
    a.short_reads = b.short_reads = short_reads;
    HostUploader up(std::chrono::milliseconds(1));
    std::mt19937_64 rng(align * 31 + workers);
    struct Want {
        std::vector<std::uint8_t> device, expect;
        std::uint64_t n1 = 0;
        WeightLoadQueue::Ticket ticket = 0;
    };
    std::vector<Want> wants(200);
    {
        WeightLoadQueue q(up, {workers, budget, nullptr, true});
        for (auto& w : wants) {
            WeightLoadManifest m;
            const MemorySource& s = rng() % 2 ? a : b;
            const std::uint64_t n1 = 1 + rng() % 200000, o1 = rng() % (s.size() - n1);
            const std::uint64_t n2 = 1 + rng() % 5000, o2 = s.size() - n2;  // the tail of the file: a short last window
            const std::uint64_t at1 = m.read(s, o1, n1), at2 = m.read(s, o2, n2);
            w.n1 = n1;
            w.expect.assign(s.bytes() + o1, s.bytes() + o1 + n1);
            w.expect.insert(w.expect.end(), s.bytes() + o2, s.bytes() + o2 + n2);
            w.device.resize(n1 + n2);
            if (rng() % 3 == 0) {  // a conversion: the first range reversed into scratch
                const std::uint64_t out = m.scratch(n1);
                m.convert([=](std::uint8_t* st) {
                    for (std::uint64_t i = 0; i < n1; ++i) st[out + i] = st[at1 + n1 - 1 - i];
                });
                std::reverse(w.expect.begin(), w.expect.begin() + static_cast<std::ptrdiff_t>(n1));
                m.upload(out, n1, w.device.data());
            } else {
                m.upload(at1, n1, w.device.data());
            }
            m.upload(at2, n2, w.device.data() + n1);
            w.ticket = q.submit(std::move(m));
        }
        q.wait(wants[7].ticket);  // the first consumer of one tensor: ready before publication
        require(wants[7].device == wants[7].expect, "a waited ticket is in device memory");
        q.publish();
        const auto st = q.stats();
        require(st.tickets == wants.size() && st.upload_events == wants.size(), "one ready event per ticket");
        require(st.peak_staging_bytes <= budget && up.peak_bytes <= budget, "resident staging stays inside the budget");
        for (auto& w : wants) {
            require(w.device == w.expect, "loaded bytes are identical");
            const std::uint64_t h = weight_hash64(w.expect.data() + w.n1, w.expect.size() - w.n1, weight_hash64(w.expect.data(), w.n1));
            require(q.hash(w.ticket) == h, "the ticket hash chains its upload ranges");
        }
    }
    require(up.drains >= 1 && !up.late_retire, "staging is retired only after its upload event");
    require(up.live_bytes == 0, "all staging returned");
}

// Budget full, mixed ticket sizes: an idle larger pooled buffer serves a small ticket instead of free + allocate.
void staging_reuse_larger() {
    MemorySource s(std::size_t{4} << 20, 4096, 5);
    for (const bool reuse : {false, true}) {
        HostUploader up;
        WeightLoadOptions o{1, std::uint64_t{3} << 20, nullptr, false};
        o.reuse_larger_staging = reuse;
        WeightLoadStats st;
        {
            WeightLoadQueue q(up, o);
            for (unsigned i = 0; i < 8; ++i) {
                const std::uint64_t n = i % 2 ? 500000 : 2500000, off = i * 4096U;  // classes 1 MiB / 3 MiB
                WeightLoadManifest m;
                const std::uint64_t at = m.read(s, off, n);
                m.hold();
                m.output(at, n);
                const auto t = q.submit(std::move(m));
                const std::uint8_t* bytes = q.take(t);
                require(std::memcmp(bytes + at, s.bytes() + off, n) == 0, "staging reuse: held bytes are identical");
                q.release(t);
            }
            st = q.stats();
        }
        require(up.live_bytes == 0, "staging reuse: all staging returned");
        require(reuse ? st.staging_allocations == 1 && st.staging_reused_larger == 4 : st.staging_allocations == 8 && st.staging_reused_larger == 0,
            reuse ? "staging reuse: one allocation, small tickets on the larger buffer" : "staging reuse off: free + allocate per class change");
    }
}

void held_in_order() {
    MemorySource s(std::size_t{4} << 20, 4096, 3);
    HostUploader up;
    const std::uint64_t budget = std::uint64_t{2} << 20;  // two 1 MiB tickets resident under eight workers
    {
        WeightLoadQueue q(up, {8, budget, nullptr, true});
        std::vector<WeightLoadQueue::Ticket> tickets;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> where;
        for (unsigned i = 0; i < 64; ++i) {
            WeightLoadManifest m;
            const std::uint64_t off = (i * 60001U) % (3U << 20), n = 500000;
            const std::uint64_t at = m.read(s, off, n);
            m.hold();
            m.output(at, n);
            where.emplace_back(off, at);
            tickets.push_back(q.submit(std::move(m)));
        }
        for (unsigned i = 0; i < 64; ++i) {
            const std::uint8_t* st = q.take(tickets[i]);
            require(std::memcmp(st + where[i].second, s.bytes() + where[i].first, 500000) == 0, "held bytes are identical");
            require(q.hash(tickets[i]) == weight_hash64(s.bytes() + where[i].first, 500000), "held ticket hash");
            if (i != 63) q.release(tickets[i]);  // the last one is still held when the queue goes away
        }
        q.publish();
        require(q.stats().peak_staging_bytes <= budget, "held tickets stay inside the budget");
        require(throws([&] { q.release(tickets[0]); }), "a double release is rejected");
    }
    require(up.live_bytes == 0, "held staging returned at destruction");
}

void failure_cancels() {
    MemorySource s(std::size_t{1} << 20, 1, 4);
    s.fail_at = 600000;
    HostUploader up;
    std::vector<std::uint8_t> dev(1000);
    WeightLoadQueue q(up, {3, std::uint64_t{8} << 20, nullptr, false});
    std::vector<WeightLoadQueue::Ticket> t;
    for (unsigned i = 0; i < 40; ++i) {
        WeightLoadManifest m;
        m.upload(m.read(s, i == 5 ? 700000 : 1000 * i, 1000), 1000, dev.data());
        t.push_back(q.submit(std::move(m)));
    }
    require(throws([&] { q.wait(t[5]); }), "the failed ticket rethrows at its consumer");
    require(throws([&] { q.publish(); }), "publication rethrows the first failure");
    WeightLoadManifest big;
    (void)big.scratch(std::uint64_t{9} << 20);
    require(throws([&] { (void)q.submit(std::move(big)); }), "a ticket larger than the budget is rejected");
    WeightLoadManifest bad;
    require(throws([&] { bad.upload(0, 1, nullptr); }), "a null destination is rejected");
}

std::vector<WeightLoadQueue::Ticket> submit_rows(WeightLoadQueue& q, const MemorySource& s, std::uint8_t* dev, unsigned count,
                                                 std::uint64_t stride, std::uint64_t bytes) {
    std::vector<WeightLoadQueue::Ticket> t;
    for (unsigned i = 0; i < count; ++i) {
        WeightLoadManifest m;
        m.upload(m.read(s, i * stride, bytes), bytes, dev + i * stride);
        t.push_back(q.submit(std::move(m)));
    }
    return t;
}

// Audit P1: an allocation failure anywhere in a load with delayed copies (queue bookkeeping included) may fail the
// load, never recycle or leak staging that a copy still reads.
void allocation_failures() {
    const MemorySource s(128 * 1024, 1, 7);
    constexpr unsigned rows = 8;
    constexpr std::uint64_t row = 10000;
    for (int sticky = 0; sticky < 2; ++sticky) {
        for (long long at = 0;; ++at) {
            std::vector<std::uint8_t> dev(s.size());
            HostUploader up(std::chrono::milliseconds(1));
            bool hit = false, published = false;
            {
                FailAllocation arm(at, sticky != 0);
                try {
                    WeightLoadQueue q(up, {3, std::uint64_t{2} << 20, nullptr, false});
                    (void)submit_rows(q, s, dev.data(), rows, row, row);
                    q.publish();
                    published = true;
                } catch (const std::exception&) {
                }
                hit = arm.hit();
            }
            require(up.clean(), "an allocation failure never recycles, leaks or frees staging in flight");
            require(hit || published, "a load without an injected failure publishes");
            if (published) require(std::memcmp(dev.data(), s.bytes(), rows * row) == 0, "published bytes are the file's");
            if (!hit) break;
        }
    }
}

// Audit P2: a worker thread that does not start is an exception, not std::terminate.
void worker_start_failure() {
    HostUploader up;
    for (long long at = 0; at <= 4; ++at) {  // the worker list, then one allocation per worker thread
        FailAllocation arm(at, false);
        const bool threw = throws([&] { WeightLoadQueue q(up, {4, std::uint64_t{2} << 20, nullptr, false}); });
        require(threw && arm.hit(), "a worker that does not start is an exception, with the started ones joined");
    }
}

// Audit P1: a throwing upload wait while a worker waits for staging (one buffer, several workers) is a propagated
// failure: the worker handles it with the queue lock held.
void failed_upload_wait() {
    const MemorySource s(std::size_t{1} << 20, 1, 9);
    std::vector<std::uint8_t> dev(s.size());
    HostUploader up(std::chrono::milliseconds(1));
    up.fail_wait = true;
    {
        WeightLoadQueue q(up, {4, std::uint64_t{1} << 20, nullptr, false});
        const auto t = submit_rows(q, s, dev.data(), 16, 4096, 4096);
        require(throws([&] { q.publish(); }), "publication rethrows the failed upload wait");
        unsigned failed = 0;
        for (const auto x : t) failed += throws([&] { q.wait(x); }) ? 1U : 0U;
        require(failed == 15, "the ticket that waited and every later one fail; the one in flight completed");
        require(std::memcmp(dev.data(), s.bytes(), 4096) == 0, "the ticket in flight was drained");
    }
    require(up.clean(), "staging and tokens are returned after a failed wait");
}

// Audit P1: cleanup after a load error does not throw (it runs in destructors) and does not wait for consumers.
void cancel_in_cleanup() {
    MemorySource s(std::size_t{1} << 20, 1, 11);
    s.fail_at = 300000;
    std::vector<std::uint8_t> dev(s.size());
    HostUploader up(std::chrono::milliseconds(1));
    {
        WeightLoadQueue q(up, {3, std::uint64_t{2} << 20, nullptr, false});
        static_assert(noexcept(q.cancel()), "cancel is the destructor-safe exit");
        struct Cleanup {
            WeightLoadQueue& q;
            ~Cleanup() { q.cancel(); }
        };
        bool caught = false;
        try {
            const Cleanup cleanup{q};
            WeightLoadManifest held;
            held.output(held.read(s, 0, 1000), 1000);
            held.hold();
            const auto h = q.submit(std::move(held));
            (void)submit_rows(q, s, dev.data(), 20, 20000, 1000);  // rows 15.. are past fail_at
            (void)q.take(h);                                       // never released: the consumer is unwinding
            q.publish();
        } catch (const std::runtime_error&) {
            caught = true;
        }
        require(caught, "the read failure reaches the caller through the cleanup");
        require(throws([&] { q.publish(); }), "a cancelled queue does not publish");
        const auto late = submit_rows(q, s, dev.data(), 1, 0, 1000);
        require(throws([&] { q.wait(late[0]); }), "a ticket submitted after the cancel fails");
    }
    require(up.clean(), "a cancelled load returns its staging");
    HostUploader up2;
    {
        WeightLoadQueue q(up2, {2, std::uint64_t{1} << 20, nullptr, false});
        WeightLoadManifest held;
        held.output(held.read(s, 0, 1000), 1000);
        held.hold();
        const auto h = q.submit(std::move(held));
        (void)q.take(h);  // holds the whole budget: the next ticket waits for staging
        const auto t = submit_rows(q, s, dev.data(), 3, 1000, 1000);
        q.cancel();
        require(throws([&] { q.wait(t[0]); }) && throws([&] { q.wait(t[2]); }), "tickets waiting for staging are cancelled");
    }
    require(up2.clean(), "held staging goes back with the queue");
}

// Audit P2: ranges become tickets by their aligned staging size, so a small budget and tiny ranges both fit.
void small_budget_ranges() {
    const MemorySource s(std::size_t{3} << 20, 4096, 13);
    constexpr std::uint64_t mib = std::uint64_t{1} << 20;
    {
        HostUploader up;
        std::vector<std::uint8_t> dev(mib);
        {
            WeightLoadQueue q(up, {2, mib, nullptr, false});
            WeightRangeTickets r(q);
            r.load(s, 32, mib, dev.data());  // window 1 MiB + 4096: more than the only size class of this budget
            r.flush();
            q.publish();
            require(q.stats().tickets == 2, "the range is cut to fit the aligned staging");
        }
        require(std::memcmp(dev.data(), s.bytes() + 32, mib) == 0 && up.peak_bytes <= mib && up.clean(), "1 MiB budget load");
    }
    {
        HostUploader up;
        constexpr unsigned count = 4000;
        std::vector<std::uint8_t> dev(count * 16);
        {
            WeightLoadQueue q(up, {3, 2 * mib, nullptr, false});
            WeightRangeTickets r(q);
            for (unsigned i = 0; i < count; ++i) r.load(s, 100 + i * 600, 16, dev.data() + i * 16);  // a page each
            r.flush();
            q.publish();
            require(q.stats().tickets > 1, "tiny ranges are grouped by staging, not by payload");
        }
        bool same = true;
        for (unsigned i = 0; i < count; ++i) same = same && std::memcmp(dev.data() + i * 16, s.bytes() + 100 + i * 600, 16) == 0;
        require(same && up.peak_bytes <= 2 * mib && up.clean(), "tiny ranges inside a 2 MiB budget");
    }
    HostUploader up;
    WeightLoadQueue small(up, {1, mib / 2, nullptr, false});
    require(throws([&] { WeightRangeTickets r(small); }), "a budget below the smallest size class is refused before loading");
    WeightLoadQueue usual(up, {1, 512 * mib, nullptr, false});
    require(WeightRangeTickets(usual).piece_bytes() == ((512 * mib / 12) & ~std::uint64_t{4095}), "usual budgets keep their piece");
    require(WeightLoadQueue::max_ticket_staging_bytes(100 * mib) == 96 * mib &&
                WeightLoadQueue::staging_class_bytes(WeightLoadQueue::max_ticket_staging_bytes(100 * mib)) <= 100 * mib,
            "the largest ticket of a budget is a size class inside it");
}
}  // namespace

// Qwen dense HIP loader (src/qwen35/hip/engine.hip Loader): GGUF tensors back to back at 32-byte aligned offsets,
// sizes from a 4-byte norm to more than the staging budget, each into its own device buffer, on an O_DIRECT-aligned
// source: every tensor lands byte-exact, neighbours sharing a page do not overwrite each other, staging stays bounded.
void gguf_tensor_ranges() {
    constexpr std::uint64_t mib = std::uint64_t{1} << 20;
    const std::vector<std::uint64_t> sizes{4, 3 * mib + 17, 64, mib, 5, 2 * mib + 4096, 4, 96, 777};
    std::uint64_t at = 4096 + 32;  // after a header
    std::vector<std::pair<std::uint64_t, std::uint64_t>> tensors;
    for (const auto n : sizes) {
        tensors.emplace_back(at, n);
        at = (at + n + 31) / 32 * 32;
    }
    const MemorySource s(static_cast<std::size_t>(at), 4096, 29);
    HostUploader up;
    std::vector<std::vector<std::uint8_t>> dev;
    for (const auto& t : tensors) dev.emplace_back(static_cast<std::size_t>(t.second), std::uint8_t{0xA5});
    {
        WeightLoadQueue q(up, {4, 2 * mib, nullptr, false});
        WeightRangeTickets r(q);
        for (std::size_t i = 0; i < tensors.size(); ++i) r.load(s, tensors[i].first, tensors[i].second, dev[i].data());
        r.flush();
        q.publish();
    }
    bool same = true;
    for (std::size_t i = 0; i < tensors.size(); ++i)
        same = same && std::memcmp(dev[i].data(), s.bytes() + tensors[i].first, static_cast<std::size_t>(tensors[i].second)) == 0;
    require(same && up.peak_bytes <= 2 * mib && up.clean(), "GGUF tensors back to back land byte-exact in their own buffers");
}

static void resident_slice_ranges() {
    namespace weight = strix::weight;
    const std::array<std::uint8_t, 6> raw{0x80, 0x3f, 0x00, 0x00, 0x60, 0x40};
    const auto source = weight::memory_source(std::as_bytes(std::span(raw)));
    weight::RawTensor gain, bias;
    gain.wire_dtype = "BF16";
    gain.payload = {source, {0U, 2U}};
    bias.wire_dtype = "F32";
    bias.payload = {source, {2U, 4U}};
    constexpr std::size_t alignment = 16;
    const auto plan = weight::ResidentSlicePlan::make({{"bias", &bias}, {"gain", &gain}}, alignment);
    alignas(alignment) std::array<std::uint8_t, 32> destination;
    destination.fill(0xff);
    HostUploader uploader(std::chrono::milliseconds(10));
    strix::core::WeightSliceLoader loader(uploader, {});
    try {
        loader.load_resident(plan, std::span(destination).subspan(1));
        throw std::runtime_error("resident loader accepted a misaligned address");
    } catch (const std::invalid_argument&) {
        require(loader.stats().upload_bytes == 0U, "misaligned resident plan queued an upload");
    }
    loader.load_resident(plan, destination);
    const auto view = weight::ResidentSlices::bind(plan, destination);
    require(view.bf16("gain").front() == 0x3f80 && view.f32("bias").front() == 3.5F &&
            destination[2] == 0xff && destination[15] == 0xff && destination[20] == 0xff &&
            loader.stats().upload_bytes == raw.size(), "resident load drains queued copies and preserves padding");
}

#if defined(__linux__) || defined(_WIN32)
static void positioned_resident_reads() {
    namespace weight = strix::weight;
    struct TempFile {
        std::filesystem::path path;
        TempFile() {
#if defined(__linux__)
            std::string pattern = (std::filesystem::temp_directory_path() / "strix-resident-read-XXXXXX").string();
            const int fd = ::mkstemp(pattern.data());
            if (fd < 0) throw std::runtime_error("could not create resident read fixture");
            ::close(fd);
            path = std::move(pattern);
#else
            const auto stamp = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            path = std::filesystem::temp_directory_path() /
                   ("strix-resident-read-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(stamp) + ".bin");
            std::ofstream touch(path, std::ios::binary | std::ios::trunc);
            if (!touch.good()) throw std::runtime_error("could not create resident read fixture");
#endif
        }
        ~TempFile() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } file;
    constexpr std::size_t mib = std::size_t{1} << 20U;
    const MemorySource expected(7U * mib + 117U, 1U, 17U);
    {
        std::ofstream out(file.path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(expected.bytes()), static_cast<std::streamsize>(expected.size()));
        out.close();
        require(out.good(), "write resident read fixture");
    }
    std::shared_ptr<const weight::Source> source;
    require(static_cast<bool>(weight::open_source_path(file.path, source)), "open file-backed resident source");
    const auto named = weight::namespace_source(source, "resident");
    const std::uint64_t align = weight::resident_source_alignment(*named);
    require(align >= 1U && align <= 4096U && (align & (align - 1U)) == 0U,
            "resident alignment is a power of two <= 4096");
    const auto mem = weight::memory_source(std::as_bytes(std::span<const std::uint8_t>(expected.bytes(), 64U)));
    require(weight::resident_source_alignment(*mem) == 1U, "memory source alignment stays 1");

    const weight::Slice slice{named, {117U, expected.size() - 117U}};
    for (const bool positioned : {false, true}) {
        std::vector<std::uint8_t> destination(static_cast<std::size_t>(slice.range.bytes));
        HostUploader uploader(std::chrono::milliseconds(2));
        {
            WeightSliceLoader loader(uploader, {4U, 3U * mib, nullptr, false}, positioned);
            loader.load(slice, destination);
            loader.ready();
            require(loader.stats().tickets > 1U, "file-backed range spans multiple staging tickets");
        }
        require(uploader.clean() &&
                std::memcmp(destination.data(), expected.bytes() + slice.range.offset, destination.size()) == 0,
                "both resident read arms deliver every byte from the same indexed file");
    }
    // Exercise aligned whole-page + unaligned tail concurrent reads via both FileSource and PositionedFile.
    {
        strix::cuda::core::PositionedFile pfile(file.path);
        require(pfile.is_open(), "positioned file opened");
        std::vector<std::thread> readers;
        std::atomic<bool> ok{true};
        for (unsigned t = 0; t < 4U; ++t) {
            readers.emplace_back([&, t] {
                const std::uint64_t off = std::uint64_t{t} * 4096U * 64U;
                const std::size_t len = 4096U * 32U;
                alignas(4096) std::array<std::uint8_t, 4096U * 32U> buf{};
                pfile.read_exact(off, len, buf.data());
                if (std::memcmp(buf.data(), expected.bytes() + off, len) != 0) ok.store(false);
                pfile.read_exact(off + 17U, 4097U, buf.data(), buf.size());
                if (std::memcmp(buf.data(), expected.bytes() + off + 17U, 4097U) != 0) ok.store(false);
                std::array<std::uint8_t, 513U> tail{};
                const std::uint64_t tail_off = expected.size() - tail.size();
                pfile.read_exact(tail_off, tail.size(), buf.data(), buf.size());
                if (std::memcmp(buf.data(), expected.bytes() + tail_off, tail.size()) != 0) ok.store(false);
                pfile.read_exact(tail_off, tail.size(), tail.data());
                if (std::memcmp(tail.data(), expected.bytes() + tail_off, tail.size()) != 0) ok.store(false);
            });
        }
        for (auto& th : readers) th.join();
        require(ok.load(), "concurrent PositionedFile aligned and tail reads match source bytes");
    }
    {
        std::ofstream append(file.path, std::ios::binary | std::ios::app);
        append.put('x');
        append.close();
        require(append.good(), "mutate the resident read fixture");
    }
    std::array<weight::Byte, 1> out{};
    require(weight::read_for_resident_load(*named, {117U, out.size()}, out).code == weight::Error::stale_source,
            "positioned staging rejects a changed file before publishing its bytes");
}
#endif

static void staged_chunk_and_l2_policy_plans() {
    const std::array<std::pair<std::uint64_t, std::size_t>, 2> ranges{{
        {513U, 4096U * 5U + 700U},
        {4096U * 10U, 4096U * 4U},
    }};
    const auto chunks = strix::cuda::core::plan_aligned_chunks(ranges, 4096U * 2U, 4096U);
    require(chunks.size() >= 4U, "aligned chunk planner splits multi-page ranges");
    std::array<std::size_t, 2> covered{0U, 0U};
    for (const auto& c : chunks) {
        require(c.range_index < ranges.size() && c.bytes > 0U && c.bytes <= 4096U * 2U, "chunk bounds valid");
        require(c.range_offset == covered[c.range_index], "chunks are contiguous without gaps");
        covered[c.range_index] += c.bytes;
        const std::uint64_t file_off = ranges[c.range_index].first + c.range_offset;
        if (c.range_offset > 0U && c.range_offset + c.bytes < ranges[c.range_index].second) {
            require((file_off & 4095U) == 0U && (c.bytes & 4095U) == 0U,
                    "interior chunks align to page boundaries for direct I/O");
        }
    }
    require(covered[0] == ranges[0].second && covered[1] == ranges[1].second, "all range bytes covered");

    namespace l2 = strix::cuda::core::l2;
    const int anchor = 0;
    require(!l2::plan_persisting_window(nullptr, 4096U, 65536U, 32768U).active, "null pointer fails closed");
    require(!l2::plan_persisting_window(&anchor, 0U, 65536U, 32768U).active, "zero bytes fails closed");
    require(!l2::plan_persisting_window(&anchor, 4096U, 0U, 32768U).active, "zero window fails closed");
    require(!l2::plan_persisting_window(&anchor, 4096U, 65536U, 0U).active, "zero persisting budget fails closed");
    const auto fit = l2::plan_persisting_window(&anchor, 16384U, 65536U, 32768U, 1.0F);
    require(fit.active && fit.bytes == 16384U && fit.hit_ratio == 1.0F, "in-budget persisting window keeps full ratio");
    const auto scaled = l2::plan_persisting_window(&anchor, 131072U, 65536U, 32768U, 1.0F);
    require(scaled.active && scaled.bytes == 65536U && scaled.hit_ratio == 0.5F,
            "oversized persisting window clamps to max_window and scales hit_ratio");
    const auto stream_plan = l2::plan_streaming_window(&anchor, 131072U, 65536U);
    require(stream_plan.active && stream_plan.bytes == 65536U && stream_plan.hit_ratio == 1.0F,
            "streaming window clamps to max_window");
}

int main() {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        require(weight_hash64("abc", 3) != weight_hash64("abd", 3) && weight_hash64("abc", 3) == weight_hash64("abc", 3), "hash");
        batch_upload();
        identical_bytes(1, false, 1, std::uint64_t{4} << 20);
        identical_bytes(1, true, 4, std::uint64_t{2} << 20);
        identical_bytes(512, false, 4, std::uint64_t{3} << 20);
        identical_bytes(4096, true, 6, std::uint64_t{1} << 20);
        held_in_order();
        staging_reuse_larger();
        failure_cancels();
        allocation_failures();
        worker_start_failure();
        failed_upload_wait();
        cancel_in_cleanup();
        small_budget_ranges();
        gguf_tensor_ranges();
        resident_slice_ranges();
#if defined(__linux__) || defined(_WIN32)
        positioned_resident_reads();
#endif
        staged_chunk_and_l2_policy_plans();
    } catch (const std::exception& e) {
        std::cerr << "weight load queue tests: " << e.what() << "\n";
        return 1;
    }
    std::cout << "weight load queue tests ok\n";
    return 0;
}
