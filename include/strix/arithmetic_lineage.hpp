#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace strix {

enum class ArithmeticProducer { serial_row, prefill_chunk, known_window_chunk };

struct ArithmeticRowInterval {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    ArithmeticProducer producer = ArithmeticProducer::serial_row;
    std::uint64_t numerical_plan_identity = 0;
    std::uint64_t reduction_plan_identity = 0;
    std::uint64_t state_update_identity = 0;

    friend bool operator==(const ArithmeticRowInterval&, const ArithmeticRowInterval&) = default;
};

// Lineage identity schema "STRIXLI2": FNV-1a (64-bit, little-endian words) over the
// domain word, then the six words of every interval in order, then the interval count.
// The trailing count lets the prefix digest roll forward one interval at a time.
inline constexpr std::uint64_t arithmetic_lineage_schema_domain = 0x53545249584c4932ULL;

// Value-semantic, append-mostly interval history stored as 64-interval chunks.
// Full chunks are sealed and shared between copies; the tail chunk is copied on
// write. A copy costs two shared handles, and an append costs one interval digest
// step (plus at most one tail copy when the tail is shared).
//
// Every chunk carries the running digest before and after each of its intervals.
// A chunk is certified when its intervals are well formed (contiguous from its
// entry frontier, bounded, exact recipe identities, known producer) and its digests
// are exact. While every chunk is certified and linked, the history identity,
// frontier and serial-only summary are read in O(1). Mutable element access copies
// the touched chunk and withdraws its certificate, so tampering is always seen by
// the full walk that follows; iteration is read-only.
class ArithmeticIntervalLog {
public:
    static constexpr std::size_t kChunkSize = 64U;

    struct Chunk {
        std::array<ArithmeticRowInterval, kChunkSize> items{};
        // prefix_hashes[k]: digest state before items[k]; prefix_hashes[count] after the last.
        std::array<std::uint64_t, kChunkSize + 1U> prefix_hashes{};
        std::uint64_t entry_position = 0; // frontier the first item must begin at
        std::uint64_t serial_exec_id = 0; // nonzero iff every item is one serial execution identity
        std::uint32_t count = 0;
        bool certified = false;
    };

    using value_type = ArithmeticRowInterval;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = value_type&;
    using const_reference = const value_type&;

    class const_iterator {
    public:
        using iterator_category = std::random_access_iterator_tag;
        using iterator_concept = std::random_access_iterator_tag;
        using value_type = ArithmeticRowInterval;
        using difference_type = std::ptrdiff_t;
        using pointer = const ArithmeticRowInterval*;
        using reference = const ArithmeticRowInterval&;

        const_iterator() = default;
        const_iterator(const ArithmeticIntervalLog* log, std::size_t index) noexcept : log_(log), index_(index) {}

        reference operator*() const noexcept { return (*log_)[index_]; }
        pointer operator->() const noexcept { return &(*log_)[index_]; }
        reference operator[](difference_type n) const noexcept { return *(*this + n); }
        const_iterator& operator++() noexcept { ++index_; return *this; }
        const_iterator operator++(int) noexcept { auto copy = *this; ++index_; return copy; }
        const_iterator& operator--() noexcept { --index_; return *this; }
        const_iterator operator--(int) noexcept { auto copy = *this; --index_; return copy; }
        const_iterator& operator+=(difference_type n) noexcept {
            index_ = static_cast<std::size_t>(static_cast<difference_type>(index_) + n);
            return *this;
        }
        const_iterator& operator-=(difference_type n) noexcept { return *this += -n; }
        friend const_iterator operator+(const_iterator it, difference_type n) noexcept { return it += n; }
        friend const_iterator operator+(difference_type n, const_iterator it) noexcept { return it += n; }
        friend const_iterator operator-(const_iterator it, difference_type n) noexcept { return it -= n; }
        friend difference_type operator-(const const_iterator& a, const const_iterator& b) noexcept {
            return static_cast<difference_type>(a.index_) - static_cast<difference_type>(b.index_);
        }
        friend bool operator==(const const_iterator& a, const const_iterator& b) noexcept {
            return a.index_ == b.index_;
        }
        friend std::strong_ordering operator<=>(const const_iterator& a, const const_iterator& b) noexcept {
            return a.index_ <=> b.index_;
        }
        [[nodiscard]] std::size_t index() const noexcept { return index_; }

    private:
        const ArithmeticIntervalLog* log_ = nullptr;
        std::size_t index_ = 0;
    };
    // Writes go through operator[], front() or back(), which withdraw the certificate.
    using iterator = const_iterator;

    // Summary of the whole history. `well_formed` means non-empty, contiguous from
    // zero, bounded intervals with exact recipe identities and known producers.
    struct Digest {
        std::uint64_t prefix_hash = 0;   // running digest after the last interval
        std::uint64_t frontier = 0;      // end of the last interval (meaningful when well_formed)
        std::uint64_t serial_exec_id = 0; // nonzero iff all intervals are serial rows of one identity
        bool well_formed = false;
    };

    ArithmeticIntervalLog() noexcept = default;
    ArithmeticIntervalLog(std::initializer_list<ArithmeticRowInterval> items);
    template <std::input_iterator It>
    ArithmeticIntervalLog(It first, It last) { for (; first != last; ++first) push_back(*first); }
    ArithmeticIntervalLog(const ArithmeticIntervalLog&) noexcept = default;
    // Moves leave the source empty (size 0, no chunks), like a moved-from std::vector,
    // so any later query or destruction of it is well defined.
    ArithmeticIntervalLog(ArithmeticIntervalLog&& other) noexcept
        : sealed_(std::move(other.sealed_)),
          tail_(std::move(other.tail_)),
          size_(std::exchange(other.size_, std::size_t{0})),
          sealed_count_(std::exchange(other.sealed_count_, std::size_t{0})),
          sealed_serial_exec_id_(std::exchange(other.sealed_serial_exec_id_, std::uint64_t{0})),
          sealed_certified_(std::exchange(other.sealed_certified_, true)) {}
    ArithmeticIntervalLog& operator=(const ArithmeticIntervalLog&) noexcept = default;
    ArithmeticIntervalLog& operator=(ArithmeticIntervalLog&& other) noexcept {
        if (this != &other) {
            sealed_ = std::move(other.sealed_);
            tail_ = std::move(other.tail_);
            size_ = std::exchange(other.size_, std::size_t{0});
            sealed_count_ = std::exchange(other.sealed_count_, std::size_t{0});
            sealed_serial_exec_id_ = std::exchange(other.sealed_serial_exec_id_, std::uint64_t{0});
            sealed_certified_ = std::exchange(other.sealed_certified_, true);
        }
        return *this;
    }
    ArithmeticIntervalLog& operator=(std::initializer_list<ArithmeticRowInterval> items);
    ~ArithmeticIntervalLog() = default;

    [[nodiscard]] bool empty() const noexcept { return size_ == 0U; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept {
        return ((size_ + kChunkSize - 1U) / kChunkSize) * kChunkSize;
    }
    // Chunks are allocated on demand; nothing is preallocated.
    void reserve(std::size_t) noexcept {}
    void clear() noexcept;
    void resize(std::size_t count);
    void push_back(const ArithmeticRowInterval& item);
    const_iterator insert(const_iterator position, const ArithmeticRowInterval& item);

    [[nodiscard]] const ArithmeticRowInterval& operator[](std::size_t index) const noexcept {
        const auto chunk = index / kChunkSize;
        return chunk_at(chunk).items[index % kChunkSize];
    }
    [[nodiscard]] const ArithmeticRowInterval& front() const noexcept { return (*this)[0]; }
    [[nodiscard]] const ArithmeticRowInterval& back() const noexcept { return tail_->items[tail_->count - 1U]; }
    // Mutable access: detaches the owning chunk and withdraws its certificate.
    [[nodiscard]] ArithmeticRowInterval& operator[](std::size_t index);
    [[nodiscard]] ArithmeticRowInterval& front() { return (*this)[0]; }
    [[nodiscard]] ArithmeticRowInterval& back() { return (*this)[size_ - 1U]; }

    [[nodiscard]] const_iterator begin() const noexcept { return {this, 0U}; }
    [[nodiscard]] const_iterator end() const noexcept { return {this, size_}; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return begin(); }
    [[nodiscard]] const_iterator cend() const noexcept { return end(); }

    // O(1) while certified; otherwise a walk that reuses every still-linked certified chunk.
    [[nodiscard]] Digest digest() const noexcept;
    [[nodiscard]] bool certified() const noexcept {
        return size_ != 0U && sealed_certified_ && tail_->certified;
    }
    // Recomputes digests and certificates after mutable access (no-op when certified).
    // Leaves the log uncertified when it is not well formed.
    void certify();
    // Coalesces the last interval forward to new_end (serial rows). One digest step.
    void extend_back(std::uint64_t new_end);

    [[nodiscard]] bool operator==(const ArithmeticIntervalLog& other) const noexcept;
    [[nodiscard]] std::vector<ArithmeticRowInterval> to_vector() const;

private:
    // Sealed chunks are grouped in pages of kChunkSize, so sealing copies at most one
    // page plus the page list (never every sealed chunk handle).
    struct Page { std::array<std::shared_ptr<const Chunk>, kChunkSize> chunks{}; };
    using Spine = std::vector<std::shared_ptr<const Page>>;
    [[nodiscard]] const Chunk& chunk_at(std::size_t k) const noexcept {
        return k < sealed_count_ ? *(*sealed_)[k / kChunkSize]->chunks[k % kChunkSize] : *tail_;
    }
    [[nodiscard]] std::size_t chunk_count() const noexcept { return sealed_count_ + (tail_ ? 1U : 0U); }
    Chunk& own_tail();
    Chunk& own_sealed(std::size_t k);
    void seal_tail();
    void rebuild(const std::vector<ArithmeticRowInterval>& items);

    std::shared_ptr<const Spine> sealed_; // full chunks (count == kChunkSize), immutable
    std::shared_ptr<Chunk> tail_;         // 1..kChunkSize items while size_ != 0
    std::size_t size_ = 0;
    std::size_t sealed_count_ = 0;
    std::uint64_t sealed_serial_exec_id_ = 0; // serial summary of all sealed chunks
    bool sealed_certified_ = true;            // every sealed chunk certified and linked, tail linked
};

// Serial intervals compress consecutive one-row calls with identical arithmetic.
// Prefill intervals each represent one complete canonical chunk: cuts are never
// coalesced. A recorded endpoint alone cannot stand in for the preceding history.
struct ArithmeticLineage {
    ArithmeticIntervalLog intervals;
    std::uint64_t history_identity = 0;
    bool tainted = false;
};

[[nodiscard]] std::uint64_t arithmetic_history_identity(
    std::span<const ArithmeticRowInterval> intervals) noexcept;
// O(1) for certified logs; equal to the span form over the same intervals.
[[nodiscard]] std::uint64_t arithmetic_history_identity(const ArithmeticIntervalLog& intervals) noexcept;
[[nodiscard]] bool arithmetic_lineage_valid(const ArithmeticLineage& lineage,
                                           std::uint64_t resume_position) noexcept;
[[nodiscard]] bool arithmetic_lineage_matches(const ArithmeticLineage& recorded,
                                             const ArithmeticLineage& requested,
                                             std::uint64_t resume_position) noexcept;
[[nodiscard]] bool arithmetic_lineage_serial_only(const ArithmeticLineage& lineage,
                                                 std::uint64_t execution_identity,
                                                 std::uint64_t resume_position) noexcept;

// The serial producer stages this metadata before dispatch and publishes it only
// after state completion. Unknown earlier rows remain unknown, never synthesized.
[[nodiscard]] ArithmeticLineage prepare_serial_row_lineage(
    const ArithmeticLineage& previous, std::uint64_t position,
    std::uint64_t execution_identity, std::uint64_t reduction_plan_identity);

// A known-prefix window is a distinct producer. Preserve a validated prefix,
// append one bounded chunk, and never coalesce adjacent chunk boundaries or
// synthesize unknown earlier producer history.
[[nodiscard]] ArithmeticLineage prepare_prefill_chunk_lineage(
    const ArithmeticLineage& previous, std::uint64_t begin, std::uint64_t end,
    std::uint64_t numerical_plan_identity, std::uint64_t reduction_plan_identity,
    std::uint64_t state_update_identity);

// One actually completed closed known window, distinct from tiled prefill and
// serial rows. Each call retains its full chunk boundary. Unknown prior history
// returns empty; it is never replaced by fabricated per-row frontiers.
[[nodiscard]] ArithmeticLineage prepare_known_window_chunk_lineage(
    const ArithmeticLineage& previous, std::uint64_t begin, std::uint64_t end,
    std::uint64_t numerical_plan_identity, std::uint64_t reduction_plan_identity,
    std::uint64_t state_update_identity);

} // namespace strix
