#include "strix/arithmetic_lineage.hpp"

#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strix {
namespace {
constexpr std::uint64_t fnv_offset = 14695981039346656037ULL;
constexpr std::uint64_t fnv_prime = 1099511628211ULL;

constexpr std::uint64_t hash_word(std::uint64_t hash, std::uint64_t value) noexcept {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        hash ^= (value >> shift) & 255ULL;
        hash *= fnv_prime;
    }
    return hash;
}

constexpr std::uint64_t hash_interval(std::uint64_t hash, const ArithmeticRowInterval& interval) noexcept {
    hash = hash_word(hash, interval.begin);
    hash = hash_word(hash, interval.end);
    hash = hash_word(hash, static_cast<std::uint64_t>(interval.producer));
    hash = hash_word(hash, interval.numerical_plan_identity);
    hash = hash_word(hash, interval.reduction_plan_identity);
    return hash_word(hash, interval.state_update_identity);
}

// Digest state before the first interval; the identity appends the interval count.
constexpr std::uint64_t initial_prefix_hash = hash_word(fnv_offset, arithmetic_lineage_schema_domain);

constexpr std::uint64_t finalize(std::uint64_t prefix_hash, std::size_t count) noexcept {
    return hash_word(prefix_hash, static_cast<std::uint64_t>(count));
}

bool interval_valid(const ArithmeticRowInterval& interval, std::uint64_t expected_begin) noexcept {
    return interval.begin == expected_begin && interval.end > interval.begin &&
        interval.numerical_plan_identity != 0 && interval.reduction_plan_identity != 0 &&
        interval.state_update_identity != 0 &&
        (interval.producer == ArithmeticProducer::serial_row ||
         interval.producer == ArithmeticProducer::prefill_chunk ||
         interval.producer == ArithmeticProducer::known_window_chunk);
}

std::uint64_t interval_serial(const ArithmeticRowInterval& interval) noexcept {
    return interval.producer == ArithmeticProducer::serial_row &&
            interval.numerical_plan_identity == interval.state_update_identity
        ? interval.numerical_plan_identity : 0U;
}

// Serial summary of a sequence: the shared execution identity, or zero once mixed.
std::uint64_t serial_join(bool first, std::uint64_t running, std::uint64_t next) noexcept {
    return first ? next : (running == next ? running : 0U);
}

// A sole owner may write in place; the fence orders the write after every
// release by former co-owners.
template <class T>
bool sole_owner(const std::shared_ptr<T>& handle) noexcept {
    if (handle.use_count() != 1) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}
} // namespace

ArithmeticIntervalLog::ArithmeticIntervalLog(std::initializer_list<ArithmeticRowInterval> items) {
    for (const auto& item : items) push_back(item);
}

ArithmeticIntervalLog& ArithmeticIntervalLog::operator=(std::initializer_list<ArithmeticRowInterval> items) {
    rebuild(std::vector<ArithmeticRowInterval>(items));
    return *this;
}

void ArithmeticIntervalLog::clear() noexcept {
    sealed_.reset();
    tail_.reset();
    size_ = 0;
    sealed_count_ = 0;
    sealed_serial_exec_id_ = 0;
    sealed_certified_ = true;
}

void ArithmeticIntervalLog::rebuild(const std::vector<ArithmeticRowInterval>& items) {
    ArithmeticIntervalLog fresh;
    for (const auto& item : items) fresh.push_back(item);
    *this = std::move(fresh);
}

void ArithmeticIntervalLog::resize(std::size_t count) {
    if (count == size_) return;
    auto items = to_vector();
    items.resize(count);
    rebuild(items);
}

ArithmeticIntervalLog::const_iterator ArithmeticIntervalLog::insert(
    const_iterator position, const ArithmeticRowInterval& item) {
    const auto index = position.index();
    if (index > size_) throw std::out_of_range("arithmetic interval insert position");
    auto items = to_vector();
    items.insert(items.begin() + static_cast<std::ptrdiff_t>(index), item);
    rebuild(items);
    return {this, index};
}

std::vector<ArithmeticRowInterval> ArithmeticIntervalLog::to_vector() const {
    std::vector<ArithmeticRowInterval> items;
    items.reserve(size_);
    for (std::size_t k = 0; k < chunk_count(); ++k) {
        const auto& chunk = chunk_at(k);
        items.insert(items.end(), chunk.items.begin(), chunk.items.begin() + chunk.count);
    }
    return items;
}

ArithmeticIntervalLog::Chunk& ArithmeticIntervalLog::own_tail() {
    if (!sole_owner(tail_)) tail_ = std::make_shared<Chunk>(*tail_);
    return *tail_;
}

ArithmeticIntervalLog::Chunk& ArithmeticIntervalLog::own_sealed(std::size_t k) {
    // Rare path (explicit mutation of sealed history): copy the page list, the page and the chunk.
    auto spine = std::make_shared<Spine>(*sealed_);
    auto page = std::make_shared<Page>(*(*spine)[k / kChunkSize]);
    auto chunk = std::make_shared<Chunk>(*page->chunks[k % kChunkSize]);
    auto& owned = *chunk;
    page->chunks[k % kChunkSize] = std::move(chunk);
    (*spine)[k / kChunkSize] = std::move(page);
    sealed_ = std::move(spine);
    return owned;
}

ArithmeticRowInterval& ArithmeticIntervalLog::operator[](std::size_t index) {
    if (index >= size_) throw std::out_of_range("arithmetic interval index");
    const auto k = index / kChunkSize;
    Chunk& chunk = k < sealed_count_ ? own_sealed(k) : own_tail();
    chunk.certified = false;
    if (k < sealed_count_) sealed_certified_ = false;
    return chunk.items[index % kChunkSize];
}

void ArithmeticIntervalLog::seal_tail() {
    const auto slot = sealed_count_ % kChunkSize;
    auto spine = sealed_ ? std::make_shared<Spine>(*sealed_) : std::make_shared<Spine>();
    if (slot == 0U) {
        spine->push_back(std::make_shared<Page>());
    }
    auto page = std::make_shared<Page>(*spine->back());
    page->chunks[slot] = tail_;
    spine->back() = std::move(page);
    sealed_ = std::move(spine);
    sealed_certified_ = sealed_certified_ && tail_->certified;
    sealed_serial_exec_id_ = serial_join(sealed_count_ == 0U, sealed_serial_exec_id_, tail_->serial_exec_id);
    ++sealed_count_;
    tail_.reset();
}

void ArithmeticIntervalLog::push_back(const ArithmeticRowInterval& item) {
    if (!tail_ || tail_->count == kChunkSize) {
        std::uint64_t entry_hash = initial_prefix_hash, entry_position = 0;
        if (tail_) {
            entry_hash = tail_->prefix_hashes[tail_->count];
            entry_position = tail_->items[tail_->count - 1U].end;
            seal_tail();
        }
        auto chunk = std::make_shared<Chunk>();
        chunk->prefix_hashes[0] = entry_hash;
        chunk->entry_position = entry_position;
        chunk->certified = true;
        tail_ = std::move(chunk);
    }
    auto& tail = own_tail();
    const auto c = tail.count;
    const auto expected = c == 0U ? tail.entry_position : tail.items[c - 1U].end;
    tail.items[c] = item;
    tail.prefix_hashes[c + 1U] = hash_interval(tail.prefix_hashes[c], item);
    tail.serial_exec_id = serial_join(c == 0U, tail.serial_exec_id, interval_serial(item));
    tail.certified = tail.certified && interval_valid(item, expected);
    tail.count = c + 1U;
    ++size_;
}

void ArithmeticIntervalLog::extend_back(std::uint64_t new_end) {
    if (!size_) throw std::logic_error("arithmetic interval log is empty");
    auto& tail = own_tail();
    auto& last = tail.items[tail.count - 1U];
    last.end = new_end;
    tail.prefix_hashes[tail.count] = hash_interval(tail.prefix_hashes[tail.count - 1U], last);
    tail.certified = tail.certified && new_end > last.begin;
}

ArithmeticIntervalLog::Digest ArithmeticIntervalLog::digest() const noexcept {
    Digest d;
    d.prefix_hash = initial_prefix_hash;
    if (!size_) return d;
    if (certified()) {
        const auto& tail = *tail_;
        d.prefix_hash = tail.prefix_hashes[tail.count];
        d.frontier = tail.items[tail.count - 1U].end;
        d.serial_exec_id = serial_join(sealed_count_ == 0U, sealed_serial_exec_id_, tail.serial_exec_id);
        d.well_formed = true;
        return d;
    }
    // Walk, reusing every certified chunk whose entry digest still matches.
    std::size_t k = 0;
    bool first = true, ok = true;
    std::uint64_t hash = initial_prefix_hash, next = 0, serial = 0;
    if (sealed_certified_ && sealed_count_) {
        const auto& last = chunk_at(sealed_count_ - 1U);
        hash = last.prefix_hashes[last.count];
        next = last.items[last.count - 1U].end;
        serial = sealed_serial_exec_id_;
        first = false;
        k = sealed_count_;
    }
    for (; k < chunk_count(); ++k) {
        const auto& chunk = chunk_at(k);
        if (chunk.certified && chunk.prefix_hashes[0] == hash) {
            ok = ok && chunk.entry_position == next;
            hash = chunk.prefix_hashes[chunk.count];
            next = chunk.items[chunk.count - 1U].end;
            serial = serial_join(first, serial, chunk.serial_exec_id);
            first = false;
            continue;
        }
        for (std::uint32_t i = 0; i < chunk.count; ++i) {
            const auto& item = chunk.items[i];
            ok = ok && interval_valid(item, next);
            next = item.end;
            hash = hash_interval(hash, item);
            serial = serial_join(first, serial, interval_serial(item));
            first = false;
        }
    }
    d.prefix_hash = hash;
    d.frontier = next;
    d.serial_exec_id = serial;
    d.well_formed = ok;
    return d;
}

void ArithmeticIntervalLog::certify() {
    if (!size_ || certified()) return;
    if (!sealed_certified_) {
        rebuild(to_vector()); // push_back recomputes every digest and certificate exactly
        return;
    }
    // Sealed history is intact: recompute only the tail from the sealed frontier.
    std::uint64_t hash = initial_prefix_hash, next = 0;
    if (sealed_count_) {
        const auto& last = chunk_at(sealed_count_ - 1U);
        hash = last.prefix_hashes[last.count];
        next = last.items[last.count - 1U].end;
    }
    auto& tail = own_tail();
    tail.prefix_hashes[0] = hash;
    tail.entry_position = next;
    bool ok = true;
    for (std::uint32_t i = 0; i < tail.count; ++i) {
        const auto& item = tail.items[i];
        ok = ok && interval_valid(item, next);
        next = item.end;
        tail.prefix_hashes[i + 1U] = hash_interval(tail.prefix_hashes[i], item);
        tail.serial_exec_id = serial_join(i == 0U, tail.serial_exec_id, interval_serial(item));
    }
    tail.certified = ok;
}

bool ArithmeticIntervalLog::operator==(const ArithmeticIntervalLog& other) const noexcept {
    if (size_ != other.size_) return false;
    if (!size_) return true;
    if (certified() && other.certified() &&
        tail_->prefix_hashes[tail_->count] != other.tail_->prefix_hashes[other.tail_->count]) {
        return false; // exact digests of different histories
    }
    if (sealed_ != other.sealed_) {
        for (std::size_t p = 0; p < sealed_->size(); ++p) {
            const auto& a = *(*sealed_)[p];
            const auto& b = *(*other.sealed_)[p];
            if (&a == &b) continue;
            for (std::size_t s = 0; s < kChunkSize && p * kChunkSize + s < sealed_count_; ++s) {
                if (a.chunks[s] == b.chunks[s]) continue;
                if (a.chunks[s]->items != b.chunks[s]->items) return false; // sealed chunks are full
            }
        }
    }
    if (tail_ == other.tail_) return true;
    for (std::uint32_t i = 0; i < tail_->count; ++i)
        if (!(tail_->items[i] == other.tail_->items[i])) return false;
    return true;
}

std::uint64_t arithmetic_history_identity(std::span<const ArithmeticRowInterval> intervals) noexcept {
    std::uint64_t hash = initial_prefix_hash;
    for (const auto& interval : intervals) hash = hash_interval(hash, interval);
    return finalize(hash, intervals.size());
}

std::uint64_t arithmetic_history_identity(const ArithmeticIntervalLog& intervals) noexcept {
    return finalize(intervals.digest().prefix_hash, intervals.size());
}

namespace {
// Valid lineage summary, or nullopt-like {well_formed=false}.
ArithmeticIntervalLog::Digest valid_digest(const ArithmeticLineage& lineage,
                                           std::uint64_t resume_position) noexcept {
    if (lineage.tainted || lineage.history_identity == 0 || lineage.intervals.empty()) return {};
    auto d = lineage.intervals.digest();
    d.well_formed = d.well_formed && d.frontier == resume_position &&
        finalize(d.prefix_hash, lineage.intervals.size()) == lineage.history_identity;
    return d;
}

// Shared admission of a previous lineage before one appended interval.
// Returns false for unknown history (empty, begin != 0): the caller returns empty.
bool admit_previous(const ArithmeticLineage& previous, std::uint64_t begin,
                    const char* tainted, const char* uncovered) {
    if (previous.tainted) throw std::invalid_argument(tainted);
    if (previous.history_identity == 0 && previous.intervals.empty()) return begin == 0;
    if (!arithmetic_lineage_valid(previous, begin)) throw std::invalid_argument(uncovered);
    return true;
}

ArithmeticLineage append_interval(const ArithmeticLineage& previous, const ArithmeticRowInterval& interval) {
    auto next = previous; // shares sealed history and (until written) the tail
    next.intervals.certify(); // no-op unless the caller wrote through mutable access
    next.intervals.push_back(interval);
    next.history_identity = arithmetic_history_identity(next.intervals);
    return next;
}
} // namespace

bool arithmetic_lineage_valid(const ArithmeticLineage& lineage,
                              std::uint64_t resume_position) noexcept {
    return valid_digest(lineage, resume_position).well_formed;
}

bool arithmetic_lineage_matches(const ArithmeticLineage& recorded,
                                const ArithmeticLineage& requested,
                                std::uint64_t resume_position) noexcept {
    return arithmetic_lineage_valid(recorded, resume_position) &&
        arithmetic_lineage_valid(requested, resume_position) &&
        recorded.history_identity == requested.history_identity &&
        recorded.intervals == requested.intervals;
}

bool arithmetic_lineage_serial_only(const ArithmeticLineage& lineage,
                                    std::uint64_t execution_identity,
                                    std::uint64_t resume_position) noexcept {
    const auto d = valid_digest(lineage, resume_position);
    return d.well_formed && execution_identity != 0 && d.serial_exec_id == execution_identity;
}

ArithmeticLineage prepare_prefill_chunk_lineage(
    const ArithmeticLineage& previous, std::uint64_t begin, std::uint64_t end,
    std::uint64_t numerical_plan_identity, std::uint64_t reduction_plan_identity,
    std::uint64_t state_update_identity) {
    if (end <= begin || !numerical_plan_identity || !reduction_plan_identity ||
        !state_update_identity) {
        throw std::invalid_argument("prefill lineage requires a bounded chunk and exact identities");
    }
    if (!admit_previous(previous, begin,
            "tainted arithmetic lineage requires independently valid restore",
            "prefill arithmetic lineage does not cover the current position")) {
        return {};
    }
    return append_interval(previous, {begin, end, ArithmeticProducer::prefill_chunk,
        numerical_plan_identity, reduction_plan_identity, state_update_identity});
}

ArithmeticLineage prepare_serial_row_lineage(
    const ArithmeticLineage& previous, std::uint64_t position,
    std::uint64_t execution_identity, std::uint64_t reduction_plan_identity) {
    if (execution_identity == 0 || reduction_plan_identity == 0 ||
        position == std::numeric_limits<std::uint64_t>::max()) {
        throw std::invalid_argument("serial arithmetic lineage requires bounded position and exact arithmetic identities");
    }
    if (!admit_previous(previous, position,
            "tainted arithmetic lineage requires independently valid restore",
            "serial arithmetic lineage does not cover the current position")) {
        return {}; // preserve execution, prohibit cache reuse
    }
    const ArithmeticRowInterval interval{position, position + 1, ArithmeticProducer::serial_row,
                                         execution_identity, reduction_plan_identity, execution_identity};
    if (!previous.intervals.empty()) {
        const auto& last = previous.intervals.back();
        if (last.producer == interval.producer &&
            last.numerical_plan_identity == interval.numerical_plan_identity &&
            last.reduction_plan_identity == interval.reduction_plan_identity &&
            last.state_update_identity == interval.state_update_identity) {
            auto next = previous;
            next.intervals.certify();
            next.intervals.extend_back(interval.end);
            next.history_identity = arithmetic_history_identity(next.intervals);
            return next;
        }
    }
    return append_interval(previous, interval);
}

ArithmeticLineage prepare_known_window_chunk_lineage(
    const ArithmeticLineage& previous, std::uint64_t begin, std::uint64_t end,
    std::uint64_t numerical_plan_identity, std::uint64_t reduction_plan_identity,
    std::uint64_t state_update_identity) {
    if (end <= begin || !numerical_plan_identity || !reduction_plan_identity || !state_update_identity)
        throw std::invalid_argument("known window lineage requires a bounded chunk and actual recipe identities");
    if (!admit_previous(previous, begin,
            "tainted known window lineage requires independently valid restore",
            "known window lineage does not cover its exact preceding frontier")) {
        return {};
    }
    return append_interval(previous, {begin, end, ArithmeticProducer::known_window_chunk,
        numerical_plan_identity, reduction_plan_identity, state_update_identity});
}
} // namespace strix
