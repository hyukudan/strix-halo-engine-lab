#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <stdexcept>

namespace strix::session {

enum class KvState : std::uint32_t { PROVISIONAL, RESIDENT_DIRTY, RESIDENT_BACKED, COLD, LOADING };
inline constexpr std::uint32_t kv_no_slot = UINT32_MAX;

struct KvDirEntry {
    KvState state = KvState::PROVISIONAL;
    std::uint32_t slot = kv_no_slot;
    std::uint32_t generation = 0;
    std::uint32_t crc = 0;
};
static_assert(sizeof(KvDirEntry) == 16);

// Single pass owner, consumed at the pass retirement edge. IDs live in union scratch.
struct alignas(64) BailoutMailbox {
    std::uint32_t miss_count, layer;
    std::uint32_t reserved[14];
};
static_assert(sizeof(BailoutMailbox) == 64);

struct KvVirtualConfig {
    std::uint32_t blocks, block_bytes, ring_blocks, hot_slots, max_selected;
    bool uma, enable_host_l2;
    std::uint32_t host_slots;
    std::array<std::byte, 32> model_digest, layout_digest;
};

struct KvVirtualAccounting {
    std::size_t ring_bytes, hot_bytes, directory_bytes, owner_bytes, mailbox_bytes, union_bytes;
    std::size_t total_device_bytes, dma_bytes, host_l2_bytes;
    std::uint64_t disk_bytes;
};

// Reserve total_device_bytes through KvCapacity before binding these disjoint,
// fixed-address spans. Index and recurrent state stay with their existing owners.
inline KvVirtualAccounting plan_virtual_kv(const KvVirtualConfig& c) {
    using Size = std::uint64_t;
    using Id = std::uint32_t;
    constexpr Size page = 4096;
    const auto require = [](bool valid, const char* message) {
        if (!valid) throw std::runtime_error(message);
    };
    const auto add = [](std::size_t total, Size bytes) {
        if (bytes > SIZE_MAX - total) throw std::runtime_error("KV capacity overflow");
        return total + static_cast<std::size_t>(bytes);
    };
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

struct KvVirtualBuffers {
    std::span<std::byte> ring, hot;
    std::span<KvDirEntry> entries;
    std::span<std::uint32_t> owners;
    BailoutMailbox& mailbox;
    std::span<std::uint32_t> misses, slots;
    std::span<std::byte> dma, host;
};

// Borrowed session-private file. Transport owns aligned subrange I/O and
// throws on short transfer. The directory is the lifetime owner of block CRCs.
struct KvBackingFile {
    virtual ~KvBackingFile() = default;
    virtual void reserve(std::uint64_t bytes) = 0;
    virtual void write(std::uint64_t offset, std::span<const std::byte>) = 0;
    virtual void read(std::uint64_t offset, std::span<std::byte>) = 0;
};

// Synchronous host adapter for a fresh, borrowed binary update stream.
class KvStreamFile final : public KvBackingFile {
public:
    explicit KvStreamFile(std::FILE* stream);
    void reserve(std::uint64_t bytes) override;
    void write(std::uint64_t offset, std::span<const std::byte>) override;
    void read(std::uint64_t offset, std::span<std::byte>) override;
private:
    void seek(std::uint64_t offset);
    std::FILE* stream_;
};

struct KvLoad {
    std::uint32_t block, slot, generation;
};

// One layer, serialized mutations between graph passes. Host reference uses
// mapped storage. A transfer completes into staging before publication to L1.
class KvBlockDirectory {
public:
    KvBlockDirectory(KvVirtualConfig, KvVirtualBuffers, KvBackingFile*);
    KvBlockDirectory(const KvBlockDirectory&) = delete;
    KvBlockDirectory& operator=(const KvBlockDirectory&) = delete;
    const KvVirtualAccounting& accounting() const { return a_; }
    std::span<const KvDirEntry> entries() const { return b_.entries; }
    std::span<const std::byte> resident(std::uint32_t slot) const;
    void append_provisional(std::span<const std::byte> row);
    void commit(std::uint64_t end_token);
    void truncate(std::uint64_t new_end_token);
    // Archive the host prefix before submitting any overflow block.
    void archive(std::uint32_t block);
    void evict(std::uint32_t block);
    KvLoad begin_load(std::uint32_t block, std::uint32_t slot);
    bool cancel(KvLoad);
    bool complete(KvLoad, std::span<const std::byte> staged);
    void demand_fetch(std::uint32_t block, std::uint32_t slot);

private:
    KvDirEntry& sealed(std::uint32_t);
    bool current(KvLoad) const;
    std::uint64_t offset(std::uint32_t) const;
    KvVirtualConfig c_;
    KvVirtualAccounting a_;
    KvVirtualBuffers b_;
    KvBackingFile* file_;
    std::uint64_t committed_ = 0, end_ = 0;
    std::uint32_t free_, cursor_ = 0, host_used_ = 0;
};

} // namespace strix::session
