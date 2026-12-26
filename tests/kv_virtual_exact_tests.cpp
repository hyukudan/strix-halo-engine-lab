#include "strix/attn/kv_resident_view.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix::session;
using Id = std::uint32_t;
using Bytes = std::vector<std::byte>;
static_assert(sizeof(KvDirEntry) == 16 && sizeof(BailoutMailbox) == 64);

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void refuses(auto action) {
    try {
        action();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::logic_error("expected KV refusal");
}

struct FileCloser {
    void operator()(std::FILE* f) const noexcept {
        if (f) std::fclose(f);
    }
};

std::FILE* temporary() {
#ifdef _WIN32
    std::FILE* f = nullptr;
    if (tmpfile_s(&f)) throw std::runtime_error("temporary file");
    return f;
#else
    return std::tmpfile();
#endif
}

void pressure() {
    KvVirtualConfig c{3, 16, 2, 2, 4, false, true, 1, {}, {}};
    std::byte ring[32]{}, hot[32]{}, dma[32]{}, host[16]{};
    KvDirEntry entries[3]{};
    Id owners[2]{}, misses[4]{}, slots[4]{};
    BailoutMailbox mailbox{};
    std::unique_ptr<std::FILE, FileCloser> stream(temporary());
    KvStreamFile file(stream.get());
    KvBlockDirectory pool(c, {ring, hot, entries, owners, mailbox, misses, slots, dma, host}, &file);
    for (Id i = 0; i < 12; ++i) {
        std::byte row[4]{static_cast<std::byte>(i)};
        pool.append_provisional(row);
        if (i == 3) pool.commit(4);
    }
    refuses([&] { pool.commit(12); });
    check(entries[1].state == KvState::PROVISIONAL, "entries[1].state == KvState::PROVISIONAL");
    pool.commit(8);
    refuses([&] { pool.archive(1); });
    pool.archive(0);
    pool.evict(0);
    pool.commit(12);
    const Id selected[]{2, 0, 1, 0};
    const auto view = strix::attn::KvResidentView::gather(selected, entries, misses, slots, mailbox, 1);
    check(view.misses.size() == 1 && misses[0] == 0, "view.misses.size() == 1 && misses[0] == 0");
    check(slots[1] == kv_no_slot && slots[3] == kv_no_slot, "slots[1] == kv_no_slot && slots[3] == kv_no_slot");
    check(pool.resident(slots[0])[0] == std::byte{8}, "pool.resident(slots[0])[0] == std::byte{8}");
    check(pool.resident(slots[2])[0] == std::byte{4}, "pool.resident(slots[2])[0] == std::byte{4}");
    pool.archive(1);
    pool.evict(1);
    host[0] ^= std::byte{1};
    refuses([&] { pool.demand_fetch(0, 1); });
    check(entries[0].state == KvState::COLD, "entries[0].state == KvState::COLD");
}

void exercise(bool uma, Id width) {
    constexpr Id blocks = 16;
    KvVirtualConfig c{blocks, width, 2, blocks, 32, uma, !uma, uma ? 0U : 8U, {}, {}};
    c.model_digest[0] = std::byte{42};
    c.layout_digest[0] = std::byte{17};
    Bytes ring(2 * width), hot(blocks * width), dma(2 * width), host(c.host_slots * width);
    KvDirEntry entries[blocks]{};
    Id owners[blocks]{}, misses[32]{}, slots[32]{};
    BailoutMailbox mailbox{};
    KvVirtualBuffers b{ring, hot, entries, owners, mailbox, misses, slots, dma, host};
    std::unique_ptr<std::FILE, FileCloser> stream(temporary());
    KvStreamFile file(stream.get());
    auto bad = c;
    bad.uma = !uma;
    refuses([&] { plan_virtual_kv(bad); });
    auto short_buffers = b;
    short_buffers.hot = b.hot.subspan(1);
    refuses([&] { KvBlockDirectory invalid(c, short_buffers, &file); });
    KvBlockDirectory pool(c, b, &file);
    const auto& a = pool.accounting();
    check(a.total_device_bytes == ring.size() + hot.size() + sizeof(entries) + sizeof(owners)
           + sizeof(mailbox) + sizeof(misses) + sizeof(slots), "a.total_device_bytes == ring.size() + hot.size() + sizeof(entries) + sizeof(owners)            + sizeof(mailbox) + sizeof(misses) + sizeof(slots)");
    check(a.host_l2_bytes == host.size() && a.dma_bytes == dma.size(), "a.host_l2_bytes == host.size() && a.dma_bytes == dma.size()");
    check(a.disk_bytes == 4096 + (blocks - c.host_slots) * width, "a.disk_bytes == 4096 + (blocks - c.host_slots) * width");
    Bytes initial(a.disk_bytes);
    file.read(0, initial);
    check(initial[24] == c.model_digest[0] && initial[56] == c.layout_digest[0], "initial[24] == c.model_digest[0] && initial[56] == c.layout_digest[0]");

    std::mt19937 rng(173);
    Bytes reference(hot.size());
    for (auto& x : reference) x = static_cast<std::byte>(rng() & 255U);
    auto append = [&](Id token) {
        pool.append_provisional(std::span(reference).subspan(token * (width / 4), width / 4));
    };
    append(0);
    append(1);
    pool.commit(2);
    Bytes draft(width / 4, std::byte{255});
    for (int i = 0; i < 6; ++i) pool.append_provisional(draft);
    refuses([&] { pool.append_provisional(draft); });
    refuses([&] { pool.truncate(1); });
    refuses([&] { pool.archive(0); });
    refuses([&] { pool.archive(1); });
    pool.truncate(2);
    refuses([&] { pool.commit(4); });
    check(entries[0].state == KvState::PROVISIONAL, "entries[0].state == KvState::PROVISIONAL");
    check(std::ranges::all_of(host, [](auto v) { return v == std::byte{}; }), "host must be zero after truncate");
    Bytes snapshot(initial.size());
    file.read(0, snapshot);
    check(snapshot == initial, "snapshot == initial");

    for (Id id = 0; id < blocks; ++id) {
        for (Id t = id ? id * 4 : 2; t < (id + 1) * 4; ++t) append(t);
        pool.commit((id + 1) * 4);
        check(entries[id].state == KvState::RESIDENT_DIRTY, "entries[id].state == KvState::RESIDENT_DIRTY");
        refuses([&] { pool.evict(id); });
        pool.archive(id);
        check(entries[id].state == KvState::RESIDENT_BACKED, "entries[id].state == KvState::RESIDENT_BACKED");
        pool.evict(id);
        check(entries[id].state == KvState::COLD, "entries[id].state == KvState::COLD");
        if (id < c.host_slots) {
            file.read(0, snapshot);
            check(snapshot == initial, "snapshot == initial");
        }
    }
    check(std::ranges::equal(host, std::span(reference).first(host.size())), "std::ranges::equal(host, std::span(reference).first(host.size()))");
    const auto stale = pool.begin_load(0, 3);
    check(entries[0].state == KvState::LOADING, "entries[0].state == KvState::LOADING");
    if (!pool.cancel(stale)) throw std::logic_error("cancel failed");
    const auto retry = pool.begin_load(0, 3);
    check(!pool.complete(stale, std::span(reference).first(width)) && !pool.cancel(stale), "!pool.complete(stale, std::span(reference).first(width)) && !pool.cancel(stale)");
    check(entries[0].state == KvState::LOADING, "entries[0].state == KvState::LOADING");
    if (!pool.cancel(retry)) throw std::logic_error("retry failed");

    for (const Id pos : {24U, 56U, 4096U}) {
        auto byte = std::span(snapshot).subspan(pos, 1);
        file.read(pos, byte);
        byte[0] ^= std::byte{1};
        file.write(pos, byte);
        refuses([&] { pool.demand_fetch(c.host_slots, 0); });
        check(entries[c.host_slots].state == KvState::COLD, "entries[c.host_slots].state == KvState::COLD");
        byte[0] ^= std::byte{1};
        file.write(pos, byte);
    }

    std::array<Id, blocks> order{};
    std::iota(order.begin(), order.end(), 0U);
    std::array<Id, 32> selected{};
    for (Id i = 0; i < selected.size(); ++i) selected[i] = i % blocks;
    auto gather = [&] {
        return strix::attn::KvResidentView::gather(selected, pool.entries(), misses, slots, mailbox, 7);
    };
    for (int pass = 0; pass < 24; ++pass) {
        std::shuffle(order.begin(), order.end(), rng);
        std::shuffle(selected.begin(), selected.end(), rng);
        const auto io = gather();
        check(mailbox.miss_count == blocks && mailbox.layer == 7, "mailbox.miss_count == blocks && mailbox.layer == 7");
        Id next = 0;
        for (auto id : io.misses) {
            check(id == next, "id == next");
            pool.demand_fetch(id, order[next++]);
            check(entries[id].state == KvState::RESIDENT_BACKED, "entries[id].state == KvState::RESIDENT_BACKED");
        }
        const auto ready = gather();
        check(ready.misses.empty() && mailbox.miss_count == 0, "ready.misses.empty() && mailbox.miss_count == 0");
        for (Id i = 0; i < selected.size(); ++i) {
            const auto expected = std::span(reference).subspan(selected[i] * width, width);
            check(std::ranges::equal(pool.resident(ready.slots[i]), expected), "std::ranges::equal(pool.resident(ready.slots[i]), expected)");
        }
        for (auto id : order) pool.evict(id);
    }
}
} // namespace

int main() {
    pressure();
    exercise(true, 8192);
    exercise(false, 4608);
    std::puts("KV virtual EXACT host tests passed");
}
