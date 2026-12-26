#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>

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
KvVirtualAccounting plan_virtual_kv(const KvVirtualConfig&);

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
