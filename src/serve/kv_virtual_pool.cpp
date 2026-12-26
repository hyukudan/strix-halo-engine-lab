#include "strix/session/kv_virtual_pool.hpp"
#if __has_include("strix/crc32c.hpp")
#include "strix/crc32c.hpp"
#else
#define STRIX_KV_STANDALONE_CRC32C 1
#endif

#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strix::session {
#ifdef STRIX_KV_STANDALONE_CRC32C
namespace crc32c {
constexpr std::array<std::uint32_t, 256> make_table() noexcept {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256U; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1U) ? ((c >> 1U) ^ 0x82F63B78U) : (c >> 1U);
        t[i] = c;
    }
    return t;
}
inline std::uint32_t compute(std::span<const std::byte> data) noexcept {
    static constexpr auto table = make_table();
    std::uint32_t crc = 0xFFFFFFFFU;
    for (std::byte b : data) crc = table[(crc ^ static_cast<std::uint8_t>(b)) & 0xFFU] ^ (crc >> 8U);
    return ~crc;
}
} // namespace crc32c
#endif
namespace {
using Id = std::uint32_t;
using Size = std::uint64_t;
constexpr Size page = 4096;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::size_t add(std::size_t a, Size b) {
    require(b <= std::numeric_limits<std::size_t>::max() - a, "KV capacity overflow");
    return a + static_cast<std::size_t>(b);
}

// Native-endian, session-local v1. The remainder of page zero is reserved.
// Payloads are packed, including eight 4608-byte groups per nine pages.
struct Header {
    Size magic;
    Id version, block_bytes, blocks, host_slots;
    std::array<std::byte, 32> model, layout;
    std::byte reserved[36];
    Id crc;
};
static_assert(sizeof(Header) == 128 && offsetof(Header, crc) == 124);

Header header(const KvVirtualConfig& c) {
    Header h{0x31564b5849525453ULL, 1, c.block_bytes, c.blocks, c.host_slots,
             c.model_digest, c.layout_digest, {}, 0};
    h.crc = crc32c::compute(std::as_bytes(std::span{&h, 1}).first(124));
    return h;
}

auto slice(std::span<std::byte> bytes, Id index, Id width) {
    return bytes.subspan(std::size_t(index) * width, width);
}
} // namespace

KvStreamFile::KvStreamFile(std::FILE* stream) : stream_(stream) {
    require(stream && std::setvbuf(stream, nullptr, _IONBF, 0) == 0, "KV stream setup failed");
}

void KvStreamFile::seek(Size pos) {
    require(pos <= INT64_MAX, "KV file offset overflow");
#ifdef _WIN32
    require(_fseeki64(stream_, static_cast<std::int64_t>(pos), SEEK_SET) == 0, "KV seek failed");
#else
    require(pos <= LONG_MAX && std::fseek(stream_, static_cast<long>(pos), SEEK_SET) == 0,
            "KV seek failed");
#endif
}

void KvStreamFile::reserve(Size bytes) {
    require(bytes != 0, "empty KV quota");
    seek(bytes - 1);
    require(std::fputc(0, stream_) != EOF, "KV file sizing failed");
}

void KvStreamFile::write(Size pos, std::span<const std::byte> bytes) {
    seek(pos);
    require(std::fwrite(bytes.data(), 1, bytes.size(), stream_) == bytes.size(), "KV short write");
}

void KvStreamFile::read(Size pos, std::span<std::byte> bytes) {
    seek(pos);
    require(std::fread(bytes.data(), 1, bytes.size(), stream_) == bytes.size(), "KV short read");
}

KvVirtualAccounting plan_virtual_kv(const KvVirtualConfig& c) {
    require(c.blocks && c.block_bytes && c.block_bytes % 4 == 0 && c.ring_blocks &&
            c.hot_slots && c.max_selected && c.host_slots <= c.blocks, "invalid KV geometry");
    require(c.enable_host_l2 == (c.host_slots != 0) && c.enable_host_l2 != c.uma,
            "KV L2 requires discrete memory and nonzero host capacity");
    KvVirtualAccounting a{};
    const Size width = c.block_bytes;
    a.ring_bytes = add(0, width * c.ring_blocks);
    a.hot_bytes = add(0, width * c.hot_slots);
    a.directory_bytes = add(0, Size(c.blocks) * sizeof(KvDirEntry));
    a.owner_bytes = add(0, Size(c.hot_slots) * sizeof(Id));
    a.mailbox_bytes = sizeof(BailoutMailbox);
    a.union_bytes = add(0, Size(c.max_selected) * 2 * sizeof(Id));
    for (auto bytes : {a.ring_bytes, a.hot_bytes, a.directory_bytes, a.owner_bytes,
                       a.mailbox_bytes, a.union_bytes})
        a.total_device_bytes = add(a.total_device_bytes, bytes);
    a.dma_bytes = add(0, 2 * width);
    a.host_l2_bytes = add(0, width * c.host_slots);
    const Size payload = width * (c.blocks - c.host_slots);
    if (payload) a.disk_bytes = page + (payload + page - 1) / page * page;
    return a;
}

KvBlockDirectory::KvBlockDirectory(KvVirtualConfig c, KvVirtualBuffers b, KvBackingFile* file)
    : c_(c), a_(plan_virtual_kv(c)), b_(b), file_(file), free_(c.hot_slots) {
    require(b.ring.size() == a_.ring_bytes && b.hot.size() == a_.hot_bytes &&
            b.entries.size() == c.blocks && b.owners.size() == c.hot_slots &&
            b.misses.size() == c.max_selected && b.slots.size() == c.max_selected &&
            b.dma.size() == a_.dma_bytes && b.host.size() == a_.host_l2_bytes,
            "KV reservation mismatch");
    if (a_.disk_bytes) {
        require(file_, "missing KV backing file");
        file_->reserve(a_.disk_bytes);
        const auto h = header(c);
        file_->write(0, std::as_bytes(std::span{&h, 1}));
    }
    std::ranges::fill(b.entries, KvDirEntry{});
    std::ranges::fill(b.owners, kv_no_slot);
    b.mailbox = {};
}

void KvBlockDirectory::append_provisional(std::span<const std::byte> row) {
    const Id width = c_.block_bytes / 4;
    require(row.size() == width && end_ < Size(c_.blocks) * 4 &&
            end_ - committed_ / 4 * 4 < Size(c_.ring_blocks) * 4, "KV provisional capacity");
    const auto index = static_cast<std::size_t>(end_ % (Size(c_.ring_blocks) * 4));
    std::ranges::copy(row, b_.ring.subspan(index * width, width).begin());
    ++end_;
}

void KvBlockDirectory::truncate(Size end) {
    require(end >= committed_ && end <= end_, "KV rollback crosses commit frontier");
    // Only commit creates entries. No backing operation accepts IDs >= committed_/4.
    end_ = end;
}

void KvBlockDirectory::commit(Size end) {
    require(end >= committed_ && end <= end_, "invalid KV commit");
    require(end / 4 - committed_ / 4 <= free_, "KV L1 backpressure");
    for (Id id = static_cast<Id>(committed_ / 4); id < end / 4; ++id) {
        while (b_.owners[cursor_] != kv_no_slot)
            cursor_ = (cursor_ + 1) % c_.hot_slots;
        const Id slot = cursor_;
        const auto src = slice(b_.ring, id % c_.ring_blocks, c_.block_bytes);
        std::ranges::copy(src, slice(b_.hot, slot, c_.block_bytes).begin());
        b_.owners[slot] = id;
        b_.entries[id] = {KvState::RESIDENT_DIRTY, slot, 1, 0};
        --free_;
    }
    committed_ = end;
}

KvDirEntry& KvBlockDirectory::sealed(Id id) {
    require(id < committed_ / 4, "unsealed KV block");
    return b_.entries[id];
}

std::span<const std::byte> KvBlockDirectory::resident(Id slot) const {
    require(slot < c_.hot_slots && b_.owners[slot] != kv_no_slot &&
            b_.entries[b_.owners[slot]].state != KvState::LOADING, "KV slot unavailable");
    return slice(b_.hot, slot, c_.block_bytes);
}

// Fill L2 with the chronological prefix. Only the overflow consumes disk quota.
Size KvBlockDirectory::offset(Id id) const {
    return page + Size(id - c_.host_slots) * c_.block_bytes;
}

void KvBlockDirectory::archive(Id id) {
    auto& e = sealed(id);
    require(e.state == KvState::RESIDENT_DIRTY, "KV archive requires dirty block");
    require(id < c_.host_slots || host_used_ == c_.host_slots, "KV archive host prefix first");
    auto slab = b_.dma.first(c_.block_bytes);
    std::ranges::copy(resident(e.slot), slab.begin());
    const auto crc = crc32c::compute(slab);
    if (id < c_.host_slots) {
        std::ranges::copy(slab, slice(b_.host, id, c_.block_bytes).begin());
        ++host_used_;
    } else {
        file_->write(offset(id), slab);
    }
    e.crc = crc;
    e.state = KvState::RESIDENT_BACKED;
}

void KvBlockDirectory::evict(Id id) {
    auto& e = sealed(id);
    require(e.state == KvState::RESIDENT_BACKED, "KV eviction requires backing");
    b_.owners[e.slot] = kv_no_slot;
    ++free_;
    e.slot = kv_no_slot;
    e.state = KvState::COLD;
}

KvLoad KvBlockDirectory::begin_load(Id id, Id slot) {
    auto& e = sealed(id);
    require(e.state == KvState::COLD && slot < c_.hot_slots && b_.owners[slot] == kv_no_slot,
            "KV load needs cold block and free slot");
    require(e.generation != UINT32_MAX, "KV generation exhausted");
    b_.owners[slot] = id;
    --free_;
    e.slot = slot;
    e.state = KvState::LOADING;
    return {id, slot, ++e.generation};
}

bool KvBlockDirectory::current(KvLoad t) const {
    if (t.block >= committed_ / 4) return false;
    const auto& e = b_.entries[t.block];
    return e.state == KvState::LOADING && e.generation == t.generation && e.slot == t.slot;
}

bool KvBlockDirectory::cancel(KvLoad t) {
    if (!current(t)) return false;
    auto& e = b_.entries[t.block];
    b_.owners[t.slot] = kv_no_slot;
    ++free_;
    e.slot = kv_no_slot;
    e.state = KvState::COLD;
    return true;
}

bool KvBlockDirectory::complete(KvLoad t, std::span<const std::byte> staged) {
    if (!current(t)) return false;
    auto& e = b_.entries[t.block];
    if (staged.size() != c_.block_bytes || crc32c::compute(staged) != e.crc) {
        cancel(t);
        throw std::runtime_error("KV block CRC32C mismatch");
    }
    std::ranges::copy(staged, slice(b_.hot, t.slot, c_.block_bytes).begin());
    e.state = KvState::RESIDENT_BACKED;
    return true;
}

void KvBlockDirectory::demand_fetch(Id id, Id slot) {
    const auto t = begin_load(id, slot);
    try {
        auto slab = b_.dma.last(c_.block_bytes);
        if (id < c_.host_slots) {
            std::ranges::copy(slice(b_.host, id, c_.block_bytes), slab.begin());
        } else {
            Header actual{};
            file_->read(0, std::as_writable_bytes(std::span{&actual, 1}));
            const auto expected = header(c_);
            require(std::memcmp(&actual, &expected, sizeof(Header)) == 0, "KV header mismatch");
            file_->read(offset(id), slab);
        }
        require(complete(t, slab), "stale KV demand");
    } catch (...) {
        cancel(t);
        throw;
    }
}

} // namespace strix::session
